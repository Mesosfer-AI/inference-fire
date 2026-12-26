use fire::prelude::{DType, FireError, FireResult, NoGradGuard, Tensor};

use crate::dflash2::run_dynamic_conv2;
use crate::distributed::transfer_stage_activation;
use crate::lfm3::{run_rms_norm, run_swiglu_mlp};
use crate::quant::run_quant_linear;
use crate::types::{DFlash2Model, DFlash2State};

// Executes one DFlash2 drafter layer with dynamic convs, bidirectional GQA over context+block, and SwiGLU.
pub fn run_dflash2_layer(
    model: &DFlash2Model,
    state: &DFlash2State,
    layer_idx: usize,
    h: &Tensor,
    pos0: usize,
) -> FireResult<Tensor> {
    let _ng = NoGradGuard::new();
    let layer = model.layers.get(layer_idx).ok_or_else(|| {
        FireError::OutOfBounds(format!(
            "run_dflash2_layer: layer_idx {layer_idx} out of bounds for {} layers",
            model.layers.len()
        ))
    })?;
    let hidden = model.config.hidden_size;
    let n_heads = model.config.num_attention_heads;
    let n_kv = model.config.num_key_value_heads;
    let head_dim = model.config.head_dim;
    let cg = model.config.conv_group_size;
    if n_kv == 0
        || !n_heads.is_multiple_of(n_kv)
        || head_dim == 0
        || !head_dim.is_multiple_of(2)
        || cg == 0
        || !hidden.is_multiple_of(cg)
    {
        return Err(FireError::InvalidArgument(format!(
            "run_dflash2_layer: invalid config (heads={n_heads}, kv={n_kv}, d={head_dim}, cg={cg})"
        )));
    }

    let h_dims = h.dims();
    if h_dims.len() != 3 || h_dims[0] != 1 || h_dims[1] == 0 || h_dims[2] != hidden {
        return Err(FireError::ShapeMismatch(format!(
            "run_dflash2_layer: expected h shape [1, M>=1, {hidden}], got {h_dims:?}"
        )));
    }
    let ctx_kv = if pos0 > 0 {
        if state.ctx_k.len() != model.layers.len() || state.ctx_v.len() != model.layers.len() {
            return Err(FireError::InvalidArgument(format!(
                "run_dflash2_layer: state cache len ({}, {}) != num_layers ({}) for pos0={pos0}",
                state.ctx_k.len(),
                state.ctx_v.len(),
                model.layers.len()
            )));
        }
        match (
            state.ctx_k[layer_idx].as_ref(),
            state.ctx_v[layer_idx].as_ref(),
        ) {
            (Some(ck), Some(cv)) => {
                if ck.dims().len() != 4
                    || cv.dims().len() != 4
                    || ck.dims()[2] < pos0
                    || cv.dims()[2] < pos0
                {
                    return Err(FireError::ShapeMismatch(format!(
                        "run_dflash2_layer: ctx cache shape {:?}/{:?} shorter than pos0={pos0}",
                        ck.dims(),
                        cv.dims()
                    )));
                }
                Some((ck, cv))
            }
            _ => {
                return Err(FireError::InvalidArgument(format!(
                    "run_dflash2_layer: missing ctx_k/ctx_v for layer {layer_idx} with pos0={pos0}"
                )));
            }
        }
    } else {
        None
    };
    let m = h_dims[1];
    let ng = hidden / cg;
    let gqa = n_heads / n_kv;
    let eps = model.config.norm_eps;

    let h_dev = transfer_stage_activation(h, model.device)?;
    let h_in = if h_dev.dtype() == DType::F32 {
        h_dev
    } else {
        h_dev.to_dtype(DType::F32)?
    };

    let x_norm = run_rms_norm(&h_in, &layer.in_norm, eps)?;
    let kc_attn = run_quant_linear(&x_norm, &layer.attn_conv_proj)?.reshape(&[1, m, 2, 2, ng])?;
    let x_attn_in = run_dynamic_conv2(&x_norm, &kc_attn, &layer.attn_conv_base, 0, cg)?;

    let half = head_dim / 2;
    let theta = f64::from(model.config.rope_theta);
    if !theta.is_finite() || theta <= 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "run_dflash2_layer: rope_theta ({theta}) must be finite and > 0"
        )));
    }
    let inv_freq: Vec<f64> = (0..half)
        .map(|j| theta.powf(-2.0 * (j as f64) / (head_dim as f64)))
        .collect();
    let mut cos_vals = Vec::with_capacity(m * half);
    let mut sin_vals = Vec::with_capacity(m * half);
    for t in 0..m {
        let pos = (pos0 + t) as f64;
        for &inv in &inv_freq {
            let (s, c) = (pos * inv).sin_cos();
            cos_vals.push(c as f32);
            sin_vals.push(s as f32);
        }
    }
    let cos = Tensor::from_f32(&cos_vals, &[m, 1, half, 1], model.device)?;
    let sin = Tensor::from_f32(&sin_vals, &[m, 1, half, 1], model.device)?;

    let apply_interleaved_rope = |t: &Tensor, heads: usize| -> FireResult<Tensor> {
        let t4 = t.reshape(&[m, heads, half, 2])?;
        let t0 = t4.narrow(3, 0, 1)?;
        let t1 = t4.narrow(3, 1, 1)?;
        let rt0 = t0.mul(&cos)?.sub(&t1.mul(&sin)?)?;
        let rt1 = t1.mul(&cos)?.add(&t0.mul(&sin)?)?;
        Tensor::cat(&[&rt0, &rt1], 3)?
            .reshape(&[1, m, heads, head_dim])?
            .permute(&[0, 2, 1, 3])?
            .contiguous()
    };

    let q_raw = run_quant_linear(&x_attn_in, &layer.q_proj)?.reshape(&[1, m, n_heads, head_dim])?;
    let q_normed = run_rms_norm(&q_raw, &layer.q_norm, eps)?;
    let q_h = apply_interleaved_rope(&q_normed, n_heads)?;

    let k_raw = run_quant_linear(&x_attn_in, &layer.k_proj)?.reshape(&[1, m, n_kv, head_dim])?;
    let k_normed = run_rms_norm(&k_raw, &layer.k_norm, eps)?;
    let k_blk = apply_interleaved_rope(&k_normed, n_kv)?;

    let v_blk = run_quant_linear(&x_attn_in, &layer.v_proj)?
        .reshape(&[1, m, n_kv, head_dim])?
        .permute(&[0, 2, 1, 3])?
        .contiguous()?;

    let (k_all, v_all) = if let Some((ck, cv)) = ctx_kv {
        let ck_s = if ck.dims()[2] > pos0 {
            ck.narrow(2, 0, pos0)?
        } else {
            ck.clone()
        };
        let cv_s = if cv.dims()[2] > pos0 {
            cv.narrow(2, 0, pos0)?
        } else {
            cv.clone()
        };
        let k_cat = Tensor::cat(&[&ck_s, &k_blk], 2)?;
        let v_cat = Tensor::cat(&[&cv_s, &v_blk], 2)?;
        (k_cat, v_cat)
    } else {
        (k_blk, v_blk)
    };

    let total_k = k_all.dims()[2];
    let (k_exp, v_exp) = if gqa == 1 {
        (k_all, v_all)
    } else {
        let ke = k_all
            .reshape(&[n_kv, 1, total_k, head_dim])?
            .expand(&[n_kv, gqa, total_k, head_dim])?
            .contiguous()?
            .reshape(&[1, n_heads, total_k, head_dim])?;
        let ve = v_all
            .reshape(&[n_kv, 1, total_k, head_dim])?
            .expand(&[n_kv, gqa, total_k, head_dim])?
            .contiguous()?
            .reshape(&[1, n_heads, total_k, head_dim])?;
        (ke, ve)
    };

    let scale = 1.0 / (head_dim as f32).sqrt();
    let scale_t = Tensor::from_f32(&[scale], &[1, 1, 1, 1], model.device)?;
    let k_t_3d = k_exp
        .transpose(2, 3)?
        .contiguous()?
        .reshape(&[n_heads, head_dim, total_k])?;
    let scores = q_h
        .reshape(&[n_heads, m, head_dim])?
        .matmul(&k_t_3d)?
        .reshape(&[1, n_heads, m, total_k])?
        .mul(&scale_t)?;
    let probs = scores.softmax(-1)?;
    let ctx = probs
        .reshape(&[n_heads, m, total_k])?
        .matmul(&v_exp.reshape(&[n_heads, total_k, head_dim])?)?
        .reshape(&[1, n_heads, m, head_dim])?
        .permute(&[0, 2, 1, 3])?
        .contiguous()?
        .reshape(&[1, m, n_heads * head_dim])?;

    let o = run_quant_linear(&ctx, &layer.o_proj)?;
    let h1 = h_in.add(&run_dynamic_conv2(
        &o,
        &kc_attn,
        &layer.attn_conv_base,
        1,
        cg,
    )?)?;

    let x_ffn = run_rms_norm(&h1, &layer.post_norm, eps)?;
    let kc_mlp = run_quant_linear(&x_ffn, &layer.mlp_conv_proj)?.reshape(&[1, m, 2, 2, ng])?;
    let x_mlp_in = run_dynamic_conv2(&x_ffn, &kc_mlp, &layer.mlp_conv_base, 0, cg)?;
    let mlp_out = run_swiglu_mlp(&x_mlp_in, &layer.w1, &layer.w3, &layer.w2)?;
    h1.add(&run_dynamic_conv2(
        &mlp_out,
        &kc_mlp,
        &layer.mlp_conv_base,
        1,
        cg,
    )?)
}
