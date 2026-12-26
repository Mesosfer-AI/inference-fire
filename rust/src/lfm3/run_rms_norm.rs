use fire::prelude::{DType, FireResult, Tensor};

// Applies FP32 Root Mean Square normalization over the last dimension via Fire rms_norm_opt.
pub fn run_rms_norm(x: &Tensor, weight: &Tensor, eps: f32) -> FireResult<Tensor> {
    let x_f32 = if x.dtype() == DType::F32 {
        x.clone()
    } else {
        x.to_dtype(DType::F32)?
    };
    if weight.dtype() == DType::F32 {
        x_f32.rms_norm_opt(Some(weight), eps)
    } else {
        let w_f32 = weight.to_dtype(DType::F32)?;
        x_f32.rms_norm_opt(Some(&w_f32), eps)
    }
}
