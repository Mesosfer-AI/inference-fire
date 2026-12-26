use fire::prelude::{DType, Device, FireError, FireResult, Tensor};

use crate::types::QuantLinearWeight;

// Dispatches quantized INT4 or dense F32 linear projections across arbitrary leading dimensions.
pub fn run_quant_linear(x: &Tensor, weight: &QuantLinearWeight) -> FireResult<Tensor> {
    match weight {
        QuantLinearWeight::Int4 {
            w_packed,
            scales,
            out_features,
            in_features,
            group_size,
        } => {
            let x_dtype = x.dtype();
            let x_dims = x.dims();
            let cpu_fast_path = if x.device() == Device::Cpu
                && w_packed.device() == Device::Cpu
                && scales.device() == Device::Cpu
                && x_dtype.is_floating_point()
                && x_dtype != DType::F64
            {
                x_dims.split_last().and_then(|(&last_dim, prefix)| {
                    if last_dim != *in_features {
                        return None;
                    }
                    prefix
                        .iter()
                        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
                        .filter(|&m| m > 0)
                        .map(|m| (m, prefix))
                })
            } else {
                None
            };
            if let Some((m, prefix)) = cpu_fast_path {
                let w_f32 = w_packed.int4_dequant(
                    scales,
                    None,
                    *out_features,
                    *in_features,
                    *group_size,
                    DType::F32,
                )?;
                let x_f32 = if x_dtype == DType::F32 {
                    x.clone()
                } else {
                    x.to_dtype(DType::F32)?
                };
                let x_2d = if x_dims.len() == 2 {
                    x_f32
                } else {
                    x_f32.reshape(&[m, *in_features])?
                };
                let y_2d = w_f32.matmul(&x_2d.t()?)?.t()?.contiguous()?;
                let y_cast = if x_dtype == DType::F32 {
                    y_2d
                } else {
                    y_2d.to_dtype(x_dtype)?
                };
                if x_dims.len() == 2 {
                    Ok(y_cast)
                } else {
                    let mut out_dims = prefix.to_vec();
                    out_dims.push(*out_features);
                    y_cast.reshape(&out_dims)
                }
            } else {
                x.int4_linear(
                    w_packed,
                    scales,
                    None,
                    None,
                    *out_features,
                    *in_features,
                    *group_size,
                )
            }
        }
        QuantLinearWeight::DenseF32 {
            weight: w,
            out_features,
            in_features,
        } => {
            let x_dims = x.dims();
            let Some(&last_dim) = x_dims.last() else {
                return Err(FireError::ShapeMismatch(
                    "run_quant_linear: input tensor must have rank >= 1".into(),
                ));
            };
            if last_dim != *in_features {
                return Err(FireError::ShapeMismatch(format!(
                    "run_quant_linear: input last dim {last_dim} does not match in_features {in_features}"
                )));
            }
            if w.dims() != [*out_features, *in_features] {
                return Err(FireError::ShapeMismatch(format!(
                    "run_quant_linear: dense weight shape {:?} does not match [{}, {}]",
                    w.dims(),
                    out_features,
                    in_features
                )));
            }
            let prefix = &x_dims[..x_dims.len() - 1];
            let m = prefix
                .iter()
                .try_fold(1usize, |acc, &d| acc.checked_mul(d))
                .ok_or_else(|| {
                    FireError::InvalidArgument(
                        "run_quant_linear: leading batch product overflow".into(),
                    )
                })?;
            let wt = w.t()?;
            let x_2d = if x_dims.len() == 2 {
                x.clone()
            } else {
                x.reshape(&[m, *in_features])?
            };
            let y_2d = x_2d.matmul(&wt)?;
            if x_dims.len() == 2 {
                Ok(y_2d)
            } else {
                let mut out_dims = prefix.to_vec();
                out_dims.push(*out_features);
                y_2d.reshape(&out_dims)
            }
        }
    }
}
