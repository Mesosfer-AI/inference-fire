use fire::prelude::{FireError, FireResult, Tensor};

use crate::quant::run_quant_linear;
use crate::types::{Lfm3ShortConvLayerState, Lfm3ShortConvWeights};

// Executes prefill depthwise causal ShortConv on-device and updates the layer ring buffer state.
pub fn run_shortconv_prefill(
    x: &Tensor,
    weights: &Lfm3ShortConvWeights,
    state: &mut Lfm3ShortConvLayerState,
) -> FireResult<Tensor> {
    let x_dims = x.dims();
    if x_dims.len() != 3 || x_dims[1] == 0 {
        return Err(FireError::ShapeMismatch(format!(
            "run_shortconv_prefill: expected [B, T>=1, H], got {x_dims:?}"
        )));
    }
    let (b, t, h) = (x_dims[0], x_dims[1], x_dims[2]);
    let w_dims = weights.conv_w.dims();
    if w_dims.len() != 2 || w_dims[0] != h || w_dims[1] == 0 {
        return Err(FireError::ShapeMismatch(format!(
            "run_shortconv_prefill: conv_w shape {w_dims:?} incompatible with hidden_size={h}"
        )));
    }
    let k_width = w_dims[1];
    let state_len = k_width - 1;
    if state.ring_state.dims() != [b, h, state_len] {
        return Err(FireError::ShapeMismatch(format!(
            "run_shortconv_prefill: ring_state shape {:?} does not match [{b}, {h}, {state_len}]",
            state.ring_state.dims()
        )));
    }

    let bcx = run_quant_linear(x, &weights.in_proj)?;
    if bcx.dims() != [b, t, 3 * h] {
        return Err(FireError::ShapeMismatch(format!(
            "run_shortconv_prefill: in_proj output {:?} does not match [{b}, {t}, {}]",
            bcx.dims(),
            3 * h
        )));
    }
    let b_gate = bcx.narrow(2, 0, h)?;
    let c_gate = bcx.narrow(2, h, h)?;
    let u = bcx.narrow(2, 2 * h, h)?;
    let gated = b_gate.mul(&u)?.transpose(1, 2)?.contiguous()?;

    let window_in = Tensor::cat(&[&state.ring_state, &gated], 2)?;
    state.ring_state = window_in.narrow(2, t, state_len)?.contiguous()?;
    state.pending_gated = None;

    let mut acc = window_in
        .narrow(2, 0, t)?
        .mul(&weights.conv_w.narrow(1, 0, 1)?.reshape(&[1, h, 1])?)?;
    for k in 1..k_width {
        let slice = window_in.narrow(2, k, t)?;
        let wk = weights.conv_w.narrow(1, k, 1)?.reshape(&[1, h, 1])?;
        acc = acc.add(&slice.mul(&wk)?)?;
    }

    let y = acc.transpose(1, 2)?.contiguous()?.mul(&c_gate)?;
    run_quant_linear(&y, &weights.out_proj)
}
