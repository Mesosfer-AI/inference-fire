use fire::prelude::{DType, FireError, FireResult, NoGradGuard, Tensor};

use crate::distributed::transfer_stage_activation;
use crate::lfm3::run_rms_norm;
use crate::quant::run_quant_linear;
use crate::types::{DFlash2Model, DFlash2State};

// Projects tapped target hidden states into per-layer interleaved-RoPE DFlash2 context KV caches.
pub fn build_dflash2_conditioning(
    model: &DFlash2Model,
    state: &mut DFlash2State,
    tapped_hidden: &Tensor,
) -> FireResult<()> {
    let _ng = NoGradGuard::new();
    let num_layers = model.layers.len();
    let hidden = model.config.hidden_size;
    let n_kv = model.config.num_key_value_heads;
    let head_dim = model.config.head_dim;
    if n_kv == 0 || head_dim == 0 || !head_dim.is_multiple_of(2) {
        return Err(FireError::InvalidArgument(format!(
            "build_dflash2_conditioning: invalid n_kv={n_kv} or head_dim={head_dim}"
        )));
    }
    let tap_dim = model
        .config
        .target_layer_ids
        .len()
        .checked_mul(hidden)
        .ok_or_else(|| {
            FireError::InvalidArgument("build_dflash2_conditioning: tap_dim overflow".into())
        })?;

    let dims = tapped_hidden.dims();
    if dims.len() != 3 || dims[0] != 1 || dims[2] != tap_dim {
        return Err(FireError::ShapeMismatch(format!(
            "build_dflash2_conditioning: expected [1, T, {tap_dim}], got {dims:?}"
        )));
    }

    let pos0 = state.ctx_len;
    if state.ctx_k.is_empty() && state.ctx_v.is_empty() {
        if pos0 > 0 {
            return Err(FireError::InvalidArgument(format!(
                "build_dflash2_conditioning: ctx_len ({pos0}) > 0 with empty ctx_k/ctx_v"
            )));
        }
        state.ctx_k = vec![None; num_layers];
        state.ctx_v = vec![None; num_layers];
    } else if state.ctx_k.len() != num_layers || state.ctx_v.len() != num_layers {
        return Err(FireError::ShapeMismatch(format!(
            "build_dflash2_conditioning: state cache len ({}, {}) != num_layers ({num_layers})",
            state.ctx_k.len(),
            state.ctx_v.len()
        )));
    }
    if pos0 > 0 {
        for (l, (ck, cv)) in state.ctx_k.iter().zip(state.ctx_v.iter()).enumerate() {
            if ck.is_none() || cv.is_none() {
                return Err(FireError::InvalidArgument(format!(
                    "build_dflash2_conditioning: missing ctx_k/ctx_v at layer {l} (pos0={pos0})"
                )));
            }
        }
    }

    let t_new = dims[1];
    if t_new == 0 {
        return Ok(());
    }
    let new_ctx_len = pos0.checked_add(t_new).ok_or_else(|| {
        FireError::InvalidArgument("build_dflash2_conditioning: ctx_len overflow".into())
    })?;

    let tapped_dev = transfer_stage_activation(tapped_hidden, model.device)?;
    let tapped_f32 = if tapped_dev.dtype() == DType::F32 {
        tapped_dev
    } else {
        tapped_dev.to_dtype(DType::F32)?
    };
    let eps = model.config.norm_eps;
    let fc_out = run_quant_linear(&tapped_f32, &model.fc)?;
    let ctx_h = run_rms_norm(&fc_out, &model.hidden_norm, eps)?;

    let half = head_dim / 2;
    let theta = f64::from(model.config.rope_theta);
    if !theta.is_finite() || theta <= 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "build_dflash2_conditioning: rope_theta ({theta}) must be finite and > 0"
        )));
    }
    let inv_freq: Vec<f64> = (0..half)
        .map(|j| theta.powf(-2.0 * (j as f64) / (head_dim as f64)))
        .collect();
    let mut cos_vals = Vec::with_capacity(t_new * half);
    let mut sin_vals = Vec::with_capacity(t_new * half);
    for t in 0..t_new {
        let pos = (pos0 + t) as f64;
        for &inv in &inv_freq {
            let (s, c) = (pos * inv).sin_cos();
            cos_vals.push(c as f32);
            sin_vals.push(s as f32);
        }
    }
    let cos = Tensor::from_f32(&cos_vals, &[t_new, 1, half, 1], model.device)?;
    let sin = Tensor::from_f32(&sin_vals, &[t_new, 1, half, 1], model.device)?;

    let mut staged_k = Vec::with_capacity(num_layers);
    let mut staged_v = Vec::with_capacity(num_layers);

    for (l, layer) in model.layers.iter().enumerate() {
        let k_proj =
            run_quant_linear(&ctx_h, &layer.k_proj)?.reshape(&[1, t_new, n_kv, head_dim])?;
        let k_normed = run_rms_norm(&k_proj, &layer.k_norm, eps)?;
        let k4 = k_normed.reshape(&[t_new, n_kv, half, 2])?;
        let k0 = k4.narrow(3, 0, 1)?;
        let k1 = k4.narrow(3, 1, 1)?;
        let rk0 = k0.mul(&cos)?.sub(&k1.mul(&sin)?)?;
        let rk1 = k1.mul(&cos)?.add(&k0.mul(&sin)?)?;
        let k_rot = Tensor::cat(&[&rk0, &rk1], 3)?
            .reshape(&[1, t_new, n_kv, head_dim])?
            .permute(&[0, 2, 1, 3])?
            .contiguous()?;

        let v_rot = run_quant_linear(&ctx_h, &layer.v_proj)?
            .reshape(&[1, t_new, n_kv, head_dim])?
            .permute(&[0, 2, 1, 3])?
            .contiguous()?;

        let next_k = if pos0 > 0 {
            let prev = state.ctx_k[l].as_ref().ok_or_else(|| {
                FireError::InvalidArgument(format!(
                    "build_dflash2_conditioning: missing ctx_k[{l}] for pos0={pos0}"
                ))
            })?;
            let p_dims = prev.dims();
            if p_dims.len() != 4 || p_dims[2] < pos0 {
                return Err(FireError::ShapeMismatch(format!(
                    "build_dflash2_conditioning: ctx_k[{l}] shape {p_dims:?} shorter than pos0={pos0}"
                )));
            }
            if p_dims[2] > pos0 {
                let prev_slice = prev.narrow(2, 0, pos0)?;
                Tensor::cat(&[&prev_slice, &k_rot], 2)?
            } else {
                Tensor::cat(&[prev, &k_rot], 2)?
            }
        } else {
            k_rot
        };

        let next_v = if pos0 > 0 {
            let prev = state.ctx_v[l].as_ref().ok_or_else(|| {
                FireError::InvalidArgument(format!(
                    "build_dflash2_conditioning: missing ctx_v[{l}] for pos0={pos0}"
                ))
            })?;
            let p_dims = prev.dims();
            if p_dims.len() != 4 || p_dims[2] < pos0 {
                return Err(FireError::ShapeMismatch(format!(
                    "build_dflash2_conditioning: ctx_v[{l}] shape {p_dims:?} shorter than pos0={pos0}"
                )));
            }
            if p_dims[2] > pos0 {
                let prev_slice = prev.narrow(2, 0, pos0)?;
                Tensor::cat(&[&prev_slice, &v_rot], 2)?
            } else {
                Tensor::cat(&[prev, &v_rot], 2)?
            }
        } else {
            v_rot
        };

        staged_k.push(Some(next_k));
        staged_v.push(Some(next_v));
    }

    state.ctx_k = staged_k;
    state.ctx_v = staged_v;
    state.ctx_len = new_ctx_len;
    Ok(())
}
