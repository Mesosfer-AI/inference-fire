use fire::prelude::{FireError, FireResult, Tensor};

use crate::types::{Lfm3LayerOperator, Lfm3Model, Lfm3State};

// Commits an accepted speculative verification path into KV caches and ShortConv ring states.
pub fn rollback_lfm3_state(
    model: &Lfm3Model,
    state: &mut Lfm3State,
    pos0: usize,
    accepted_path: &[usize],
) -> FireResult<()> {
    let kept = accepted_path.len();
    if kept == 0 {
        return Err(FireError::InvalidArgument(
            "rollback_lfm3_state: accepted_path cannot be empty".into(),
        ));
    }
    if pos0 != state.seq_len {
        return Err(FireError::InvalidArgument(format!(
            "rollback_lfm3_state: pos0={pos0} does not match state.seq_len={}",
            state.seq_len
        )));
    }
    let new_seq_len = pos0.checked_add(kept).ok_or_else(|| {
        FireError::InvalidArgument("rollback_lfm3_state: new seq_len overflow".into())
    })?;

    let mut slot_i32 = Vec::with_capacity(kept);
    let mut path_i32 = Vec::with_capacity(kept);
    for &r in accepted_path {
        let slot = pos0.checked_add(r).ok_or_else(|| {
            FireError::InvalidArgument("rollback_lfm3_state: KV slot index overflow".into())
        })?;
        let slot_val = i32::try_from(slot).map_err(|_| {
            FireError::InvalidArgument(format!(
                "rollback_lfm3_state: KV slot index {slot} overflows i32"
            ))
        })?;
        let path_val = i32::try_from(r).map_err(|_| {
            FireError::InvalidArgument(format!(
                "rollback_lfm3_state: accepted index {r} overflows i32"
            ))
        })?;
        slot_i32.push(slot_val);
        path_i32.push(path_val);
    }

    for layer in &model.layers {
        match &layer.operator {
            Lfm3LayerOperator::Attention(_) => {
                let kv = state
                    .kv_layers
                    .get(layer.layer_idx)
                    .and_then(Option::as_ref)
                    .ok_or_else(|| {
                        FireError::InvalidArgument(format!(
                            "rollback_lfm3_state: missing KV state for layer {}",
                            layer.layer_idx
                        ))
                    })?;
                let k_cache = kv.k_cache.as_ref().ok_or_else(|| {
                    FireError::InvalidArgument(format!(
                        "rollback_lfm3_state: missing k_cache for layer {}",
                        layer.layer_idx
                    ))
                })?;
                let v_cache = kv.v_cache.as_ref().ok_or_else(|| {
                    FireError::InvalidArgument(format!(
                        "rollback_lfm3_state: missing v_cache for layer {}",
                        layer.layer_idx
                    ))
                })?;
                let k_dims = k_cache.dims();
                if k_dims.len() != 4 || v_cache.dims() != k_dims {
                    return Err(FireError::ShapeMismatch(format!(
                        "rollback_lfm3_state: invalid KV cache shapes {:?} vs {:?}",
                        k_dims,
                        v_cache.dims()
                    )));
                }
                let l_cur = k_dims[2];
                if kv.seq_len != l_cur {
                    return Err(FireError::ShapeMismatch(format!(
                        "rollback_lfm3_state: KV seq_len {} != cache len {l_cur} for layer {}",
                        kv.seq_len, layer.layer_idx
                    )));
                }
                if pos0 > l_cur {
                    return Err(FireError::OutOfBounds(format!(
                        "rollback_lfm3_state: pos0={pos0} exceeds KV cache len {l_cur}"
                    )));
                }
                for &r in accepted_path {
                    let slot = pos0 + r;
                    if slot >= l_cur {
                        return Err(FireError::OutOfBounds(format!(
                            "rollback_lfm3_state: KV slot {slot} out of bounds for len {l_cur}"
                        )));
                    }
                }
            }
            Lfm3LayerOperator::ShortConv(_) => {
                let conv = state
                    .conv_layers
                    .get(layer.layer_idx)
                    .and_then(Option::as_ref)
                    .ok_or_else(|| {
                        FireError::InvalidArgument(format!(
                            "rollback_lfm3_state: missing ShortConv state for layer {}",
                            layer.layer_idx
                        ))
                    })?;
                let pending = conv.pending_gated.as_ref().ok_or_else(|| {
                    FireError::InvalidArgument(format!(
                        "rollback_lfm3_state: missing pending_gated for layer {}",
                        layer.layer_idx
                    ))
                })?;
                let p_dims = pending.dims();
                let r_dims = conv.ring_state.dims();
                if p_dims.len() != 3
                    || r_dims.len() != 3
                    || p_dims[0] != r_dims[0]
                    || p_dims[1] != r_dims[1]
                {
                    return Err(FireError::ShapeMismatch(format!(
                        "rollback_lfm3_state: pending_gated {:?} incompatible with ring_state {:?}",
                        p_dims, r_dims
                    )));
                }
                let m = p_dims[2];
                for &r in accepted_path {
                    if r >= m {
                        return Err(FireError::OutOfBounds(format!(
                            "rollback_lfm3_state: accepted index {r} out of bounds for tree len {m}"
                        )));
                    }
                }
            }
        }
    }

    for layer in &model.layers {
        match &layer.operator {
            Lfm3LayerOperator::Attention(_) => {
                let kv = state
                    .kv_layers
                    .get_mut(layer.layer_idx)
                    .and_then(Option::as_mut)
                    .ok_or_else(|| {
                        FireError::InvalidArgument(format!(
                            "rollback_lfm3_state: missing KV state for layer {}",
                            layer.layer_idx
                        ))
                    })?;
                let k_cache = kv.k_cache.as_ref().ok_or_else(|| {
                    FireError::InvalidArgument(format!(
                        "rollback_lfm3_state: missing k_cache for layer {}",
                        layer.layer_idx
                    ))
                })?;
                let v_cache = kv.v_cache.as_ref().ok_or_else(|| {
                    FireError::InvalidArgument(format!(
                        "rollback_lfm3_state: missing v_cache for layer {}",
                        layer.layer_idx
                    ))
                })?;
                let k_dims = k_cache.dims();
                let (b, n_kv, l_cur, d) = (k_dims[0], k_dims[1], k_dims[2], k_dims[3]);
                let slot_idx = Tensor::from_i32(&slot_i32, &[kept], k_cache.device())?;
                let flat_feat = b * n_kv * d;
                let k_acc = k_cache
                    .permute(&[2, 0, 1, 3])?
                    .contiguous()?
                    .reshape(&[l_cur, flat_feat])?
                    .embedding(&slot_idx)?
                    .reshape(&[kept, b, n_kv, d])?
                    .permute(&[1, 2, 0, 3])?
                    .contiguous()?;
                let v_acc = v_cache
                    .permute(&[2, 0, 1, 3])?
                    .contiguous()?
                    .reshape(&[l_cur, flat_feat])?
                    .embedding(&slot_idx)?
                    .reshape(&[kept, b, n_kv, d])?
                    .permute(&[1, 2, 0, 3])?
                    .contiguous()?;
                let (k_kept, v_kept) = if pos0 > 0 {
                    (
                        Tensor::cat(&[&k_cache.narrow(2, 0, pos0)?, &k_acc], 2)?,
                        Tensor::cat(&[&v_cache.narrow(2, 0, pos0)?, &v_acc], 2)?,
                    )
                } else {
                    (k_acc, v_acc)
                };
                kv.k_cache = Some(k_kept);
                kv.v_cache = Some(v_kept);
                kv.seq_len = new_seq_len;
            }
            Lfm3LayerOperator::ShortConv(_) => {
                let conv = state
                    .conv_layers
                    .get_mut(layer.layer_idx)
                    .and_then(Option::as_mut)
                    .ok_or_else(|| {
                        FireError::InvalidArgument(format!(
                            "rollback_lfm3_state: missing ShortConv state for layer {}",
                            layer.layer_idx
                        ))
                    })?;
                let pending = conv.pending_gated.take().ok_or_else(|| {
                    FireError::InvalidArgument(format!(
                        "rollback_lfm3_state: missing pending_gated for layer {}",
                        layer.layer_idx
                    ))
                })?;
                let state_len = conv.ring_state.dims()[2];
                if state_len > 0 {
                    let p_dims = pending.dims();
                    let (b, h, m) = (p_dims[0], p_dims[1], p_dims[2]);
                    let path_idx = Tensor::from_i32(&path_i32, &[kept], pending.device())?;
                    let accepted_gated = pending
                        .permute(&[2, 0, 1])?
                        .contiguous()?
                        .reshape(&[m, b * h])?
                        .embedding(&path_idx)?
                        .reshape(&[kept, b, h])?
                        .permute(&[1, 2, 0])?
                        .contiguous()?;
                    let joined = Tensor::cat(&[&conv.ring_state, &accepted_gated], 2)?;
                    conv.ring_state = joined.narrow(2, kept, state_len)?.contiguous()?;
                }
            }
        }
    }

    state.seq_len = new_seq_len;
    Ok(())
}
