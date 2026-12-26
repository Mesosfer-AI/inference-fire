use fire::prelude::{FireError, FireResult, Tensor};

use crate::lfm3::{apply_partial_rope, run_rms_norm};
use crate::quant::run_quant_linear;
use crate::types::{
    Lfm3AttentionWeights, Lfm3KvLayerState, QuantLinearWeight, RopeCache, VerifyTreeSpec,
};

// Executes LFM3 GQA with QK RMSNorm, partial RoPE, sliding/tree masking, and per-head gating.
#[allow(clippy::too_many_arguments)]
pub fn run_lfm3_attention(
    x: &Tensor,
    weights: &Lfm3AttentionWeights,
    rope: &RopeCache,
    state: &mut Lfm3KvLayerState,
    pos0: usize,
    sliding_window: usize,
    norm_eps: f32,
    tree: Option<&VerifyTreeSpec>,
) -> FireResult<Tensor> {
    let x_dims = x.dims();
    if x_dims.len() != 3 || x_dims[1] == 0 {
        return Err(FireError::ShapeMismatch(format!(
            "run_lfm3_attention: expected [B, T>=1, H], got {x_dims:?}"
        )));
    }
    if weights.is_sliding && sliding_window == 0 {
        return Err(FireError::InvalidArgument(
            "run_lfm3_attention: sliding_window must be > 0 for sliding attention".into(),
        ));
    }
    let (b, t, _) = (x_dims[0], x_dims[1], x_dims[2]);
    let head_dim = match weights.q_norm.dims() {
        [d] if *d > 0 => *d,
        other => {
            return Err(FireError::ShapeMismatch(format!(
                "run_lfm3_attention: expected 1D non-empty q_norm, got {other:?}"
            )));
        }
    };
    if weights.k_norm.dims() != [head_dim] {
        return Err(FireError::ShapeMismatch(format!(
            "run_lfm3_attention: k_norm shape {:?} does not match [{head_dim}]",
            weights.k_norm.dims()
        )));
    }

    let q_out = match &weights.q_proj {
        QuantLinearWeight::Int4 { out_features, .. }
        | QuantLinearWeight::DenseF32 { out_features, .. } => *out_features,
    };
    let k_out = match &weights.k_proj {
        QuantLinearWeight::Int4 { out_features, .. }
        | QuantLinearWeight::DenseF32 { out_features, .. } => *out_features,
    };
    if q_out == 0
        || k_out == 0
        || !q_out.is_multiple_of(head_dim)
        || !k_out.is_multiple_of(head_dim)
    {
        return Err(FireError::ShapeMismatch(format!(
            "run_lfm3_attention: q_out={q_out} or k_out={k_out} not divisible by head_dim={head_dim}"
        )));
    }
    let n_heads = q_out / head_dim;
    let n_kv_heads = k_out / head_dim;
    if !n_heads.is_multiple_of(n_kv_heads) {
        return Err(FireError::ShapeMismatch(format!(
            "run_lfm3_attention: n_heads={n_heads} not divisible by n_kv_heads={n_kv_heads}"
        )));
    }
    let n_rep = n_heads / n_kv_heads;

    if let Some(tr) = tree {
        if tr.depths.len() != t || tr.anc_masks.len() != t {
            return Err(FireError::ShapeMismatch(format!(
                "run_lfm3_attention: tree metadata len mismatch for T={t} (depths={}, anc_masks={})",
                tr.depths.len(),
                tr.anc_masks.len()
            )));
        }
        if t > 32 {
            return Err(FireError::InvalidArgument(format!(
                "run_lfm3_attention: tree width {t} exceeds 32-bit ancestor mask capacity"
            )));
        }
    }

    let q_proj = run_quant_linear(x, &weights.q_proj)?.reshape(&[b, t, n_heads, head_dim])?;
    let q = run_rms_norm(&q_proj, &weights.q_norm, norm_eps)?;
    let k_proj = run_quant_linear(x, &weights.k_proj)?.reshape(&[b, t, n_kv_heads, head_dim])?;
    let k = run_rms_norm(&k_proj, &weights.k_norm, norm_eps)?;
    let v = run_quant_linear(x, &weights.v_proj)?.reshape(&[b, t, n_kv_heads, head_dim])?;
    let gate = run_quant_linear(x, &weights.gate_proj)?
        .sigmoid()?
        .reshape(&[b, t, n_heads, 1])?;

    let positions: Vec<usize> = match tree {
        Some(tr) => tr.depths.iter().map(|&d| pos0 + d).collect(),
        None => (pos0..pos0 + t).collect(),
    };
    let q = apply_partial_rope(&q, rope, &positions)?;
    let k = apply_partial_rope(&k, rope, &positions)?;

    let q_bhtd = q.transpose(1, 2)?.contiguous()?;
    let k_bhtd = k.transpose(1, 2)?.contiguous()?;
    let v_bhtd = v.transpose(1, 2)?.contiguous()?;

    let (k_all, v_all) = if pos0 == 0 {
        (k_bhtd, v_bhtd)
    } else {
        let k_cached = state.k_cache.as_ref().ok_or_else(|| {
            FireError::InvalidArgument(format!(
                "run_lfm3_attention: missing k_cache for pos0={pos0}"
            ))
        })?;
        let v_cached = state.v_cache.as_ref().ok_or_else(|| {
            FireError::InvalidArgument(format!(
                "run_lfm3_attention: missing v_cache for pos0={pos0}"
            ))
        })?;
        let k_prev = k_cached.narrow(2, 0, pos0)?;
        let v_prev = v_cached.narrow(2, 0, pos0)?;
        (
            Tensor::cat(&[&k_prev, &k_bhtd], 2)?,
            Tensor::cat(&[&v_prev, &v_bhtd], 2)?,
        )
    };
    let l_total = pos0 + t;
    state.k_cache = Some(k_all.clone());
    state.v_cache = Some(v_all.clone());
    state.seq_len = l_total;

    let (k_rep, v_rep) = if n_rep == 1 {
        (k_all, v_all)
    } else {
        let rep_shape = [b, n_kv_heads, n_rep, l_total, head_dim];
        let out_shape = [b, n_heads, l_total, head_dim];
        let kr = k_all
            .unsqueeze(2)?
            .expand(&rep_shape)?
            .contiguous()?
            .reshape(&out_shape)?;
        let vr = v_all
            .unsqueeze(2)?
            .expand(&rep_shape)?
            .contiguous()?
            .reshape(&out_shape)?;
        (kr, vr)
    };

    let bh = b * n_heads;
    let scale = (head_dim as f32).powf(-0.5);
    let scale_t = Tensor::from_f32(&[scale], &[1, 1, 1, 1], x.device())?;
    let k_t_3d = k_rep
        .transpose(2, 3)?
        .contiguous()?
        .reshape(&[bh, head_dim, l_total])?;
    let scores = q_bhtd
        .reshape(&[bh, t, head_dim])?
        .matmul(&k_t_3d)?
        .reshape(&[b, n_heads, t, l_total])?
        .mul(&scale_t)?;

    let mut mask_data = Vec::with_capacity(t * l_total);
    for (m, &qpos) in positions.iter().enumerate() {
        for s in 0..pos0 {
            let allowed = !weights.is_sliding || s.saturating_add(sliding_window) > qpos;
            mask_data.push(if allowed { 0.0_f32 } else { -1.0e9_f32 });
        }
        match tree {
            Some(tr) => {
                let anc = tr.anc_masks[m];
                for (j, &depth) in tr.depths.iter().enumerate() {
                    let kpos = pos0 + depth;
                    let is_anc = ((anc >> j) & 1) != 0;
                    let in_win = !weights.is_sliding || kpos.saturating_add(sliding_window) > qpos;
                    mask_data.push(if is_anc && in_win {
                        0.0_f32
                    } else {
                        -1.0e9_f32
                    });
                }
            }
            None => {
                for j in 0..t {
                    let kpos = pos0 + j;
                    let in_win = !weights.is_sliding || kpos.saturating_add(sliding_window) > qpos;
                    mask_data.push(if j <= m && in_win {
                        0.0_f32
                    } else {
                        -1.0e9_f32
                    });
                }
            }
        }
    }
    let mask_tensor = Tensor::from_f32(&mask_data, &[1, 1, t, l_total], x.device())?;
    let attn_probs = scores.add(&mask_tensor)?.softmax(-1)?;
    let attn_out = attn_probs
        .reshape(&[bh, t, l_total])?
        .matmul(&v_rep.reshape(&[bh, l_total, head_dim])?)?
        .reshape(&[b, n_heads, t, head_dim])?
        .transpose(1, 2)?
        .contiguous()?;

    let gated = attn_out.mul(&gate)?.reshape(&[b, t, n_heads * head_dim])?;
    run_quant_linear(&gated, &weights.o_proj)
}
