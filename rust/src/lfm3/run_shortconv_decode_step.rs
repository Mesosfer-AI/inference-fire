use fire::prelude::{FireError, FireResult, Tensor};

use crate::quant::run_quant_linear;
use crate::types::{Lfm3ShortConvLayerState, Lfm3ShortConvWeights, VerifyTreeSpec};

// Executes single-token or speculative tree-verification ShortConv on-device without CPU fallback.
pub fn run_shortconv_decode_step(
    x: &Tensor,
    weights: &Lfm3ShortConvWeights,
    state: &mut Lfm3ShortConvLayerState,
    tree: Option<&VerifyTreeSpec>,
) -> FireResult<Tensor> {
    let x_dims = x.dims();
    if x_dims.len() != 3 || x_dims[1] == 0 {
        return Err(FireError::ShapeMismatch(format!(
            "run_shortconv_decode_step: expected [B, T>=1, H], got {x_dims:?}"
        )));
    }
    let (b, t, h) = (x_dims[0], x_dims[1], x_dims[2]);
    let w_dims = weights.conv_w.dims();
    if w_dims.len() != 2 || w_dims[0] != h || w_dims[1] == 0 {
        return Err(FireError::ShapeMismatch(format!(
            "run_shortconv_decode_step: conv_w shape {w_dims:?} incompatible with hidden_size={h}"
        )));
    }
    let k_width = w_dims[1];
    let state_len = k_width - 1;
    if state.ring_state.dims() != [b, h, state_len] {
        return Err(FireError::ShapeMismatch(format!(
            "run_shortconv_decode_step: ring_state shape {:?} does not match [{b}, {h}, {state_len}]",
            state.ring_state.dims()
        )));
    }

    let bcx = run_quant_linear(x, &weights.in_proj)?;
    if bcx.dims() != [b, t, 3 * h] {
        return Err(FireError::ShapeMismatch(format!(
            "run_shortconv_decode_step: in_proj output {:?} does not match [{b}, {t}, {}]",
            bcx.dims(),
            3 * h
        )));
    }
    let b_gate = bcx.narrow(2, 0, h)?;
    let c_gate = bcx.narrow(2, h, h)?;
    let u = bcx.narrow(2, 2 * h, h)?;
    let gated = b_gate.mul(&u)?.transpose(1, 2)?.contiguous()?;

    let acc = match tree {
        None => {
            let win = Tensor::cat(&[&state.ring_state, &gated], 2)?;
            state.ring_state = win.narrow(2, t, state_len)?.contiguous()?;
            state.pending_gated = None;
            let mut sum = win
                .narrow(2, 0, t)?
                .mul(&weights.conv_w.narrow(1, 0, 1)?.reshape(&[1, h, 1])?)?;
            for k in 1..k_width {
                let slice = win.narrow(2, k, t)?;
                let wk = weights.conv_w.narrow(1, k, 1)?.reshape(&[1, h, 1])?;
                sum = sum.add(&slice.mul(&wk)?)?;
            }
            sum
        }
        Some(tr) => {
            let m = tr.tokens.len();
            if b != 1 || t != m || tr.parents.len() != m {
                return Err(FireError::ShapeMismatch(format!(
                    "run_shortconv_decode_step: tree requires B=1 and T=={}==parents.len(), got B={b}, T={t}, parents={}",
                    m,
                    tr.parents.len()
                )));
            }
            let combined_len = state_len + m;
            if i32::try_from(combined_len).is_err() {
                return Err(FireError::InvalidArgument(
                    "run_shortconv_decode_step: combined ring and tree length overflows i32".into(),
                ));
            }
            state.pending_gated = Some(gated.clone());
            let combined = Tensor::cat(&[&state.ring_state, &gated], 2)?;
            let combined_lh = combined.reshape(&[h, combined_len])?.t()?.contiguous()?;
            let mut sum_opt: Option<Tensor> = None;
            for k in 0..k_width {
                let steps_back = (k_width - 1) - k;
                let mut tap_indices = Vec::with_capacity(m);
                for node_idx in 0..m {
                    let mut cur = node_idx as i32;
                    let mut back_into_ring: i32 = -1;
                    for _ in 0..steps_back {
                        if cur >= 0 {
                            let parent = tr.parents[cur as usize];
                            if parent >= 0 {
                                if (parent as usize) >= m {
                                    return Err(FireError::OutOfBounds(format!(
                                        "run_shortconv_decode_step: parent index {parent} out of bounds for tree size {m}"
                                    )));
                                }
                                cur = parent;
                            } else {
                                cur = -1;
                                back_into_ring = 0;
                            }
                        } else {
                            back_into_ring += 1;
                        }
                    }
                    let idx = if cur >= 0 {
                        (state_len as i32) + cur
                    } else {
                        ((state_len as i32) - 1 - back_into_ring).max(0)
                    };
                    tap_indices.push(idx);
                }
                let idx_tensor = Tensor::from_i32(&tap_indices, &[m], x.device())?;
                let tap_slice = combined_lh
                    .embedding(&idx_tensor)?
                    .t()?
                    .reshape(&[1, h, m])?;
                let wk = weights.conv_w.narrow(1, k, 1)?.reshape(&[1, h, 1])?;
                let term = tap_slice.mul(&wk)?;
                sum_opt = Some(match sum_opt {
                    Some(prev) => prev.add(&term)?,
                    None => term,
                });
            }
            sum_opt.ok_or_else(|| {
                FireError::InvalidArgument("run_shortconv_decode_step: empty kernel width".into())
            })?
        }
    };

    let y = acc.transpose(1, 2)?.contiguous()?.mul(&c_gate)?;
    run_quant_linear(&y, &weights.out_proj)
}
