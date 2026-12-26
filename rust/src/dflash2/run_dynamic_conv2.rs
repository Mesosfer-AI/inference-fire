use fire::prelude::{FireError, FireResult, Tensor};

// Applies a 2-tap group-shared block-local dynamic convolution on one sublayer side (pre or post).
pub fn run_dynamic_conv2(
    x: &Tensor,
    kc: &Tensor,
    base: &Tensor,
    side: usize,
    conv_group_size: usize,
) -> FireResult<Tensor> {
    if side >= 2 {
        return Err(FireError::InvalidArgument(format!(
            "run_dynamic_conv2: side ({side}) must be 0 or 1"
        )));
    }
    if conv_group_size == 0 {
        return Err(FireError::InvalidArgument(
            "run_dynamic_conv2: conv_group_size must be > 0".into(),
        ));
    }
    let x_dims = x.dims();
    if x_dims.len() != 3 || x_dims[0] != 1 || x_dims[1] == 0 || x_dims[2] == 0 {
        return Err(FireError::ShapeMismatch(format!(
            "run_dynamic_conv2: expected x shape [1, M>=1, H>=1], got {x_dims:?}"
        )));
    }
    let (m, h) = (x_dims[1], x_dims[2]);
    if !h.is_multiple_of(conv_group_size) {
        return Err(FireError::ShapeMismatch(format!(
            "run_dynamic_conv2: hidden size {h} not divisible by conv_group_size {conv_group_size}"
        )));
    }
    let ng = h / conv_group_size;
    if kc.dims() != [1, m, 2, 2, ng] {
        return Err(FireError::ShapeMismatch(format!(
            "run_dynamic_conv2: expected kc shape [1, {m}, 2, 2, {ng}], got {:?}",
            kc.dims()
        )));
    }
    if base.dims() != [2, 2, h] {
        return Err(FireError::ShapeMismatch(format!(
            "run_dynamic_conv2: expected base shape [2, 2, {h}], got {:?}",
            base.dims()
        )));
    }

    let kc_side = kc
        .narrow(2, side, 1)?
        .contiguous()?
        .reshape(&[m * 2, ng, 1])?
        .expand(&[m * 2, ng, conv_group_size])?
        .contiguous()?
        .reshape(&[1, m, 2, h])?;
    let base_side = base.narrow(0, side, 1)?.reshape(&[1, 1, 2, h])?;
    let w_eff = kc_side.add(&base_side)?;
    let w0 = w_eff.narrow(2, 0, 1)?.contiguous()?.reshape(&[1, m, h])?;
    let w1 = w_eff.narrow(2, 1, 1)?.contiguous()?.reshape(&[1, m, h])?;

    let y0 = w0.mul(x)?;
    if m <= 1 {
        return Ok(y0);
    }
    let z0 = Tensor::zeros(&[1, 1, h], x.dtype(), x.device())?;
    let x_prev = Tensor::cat(&[&z0, &x.narrow(1, 0, m - 1)?], 1)?;
    y0.add(&w1.mul(&x_prev)?)
}
