use fire::prelude::{DType, FireError, FireResult, Tensor};

use crate::types::RopeCache;

// Applies zero-tail rotate-half RoPE to a [B, T, H, D] tensor for explicit sequence positions.
pub fn apply_partial_rope(x: &Tensor, rope: &RopeCache, positions: &[usize]) -> FireResult<Tensor> {
    let dims = x.dims();
    if dims.len() != 4 {
        return Err(FireError::ShapeMismatch(format!(
            "apply_partial_rope: expected 4-D [B, T, H, D] tensor, got {dims:?}"
        )));
    }
    let t = dims[1];
    let d = dims[3];
    if t != positions.len() {
        return Err(FireError::ShapeMismatch(format!(
            "apply_partial_rope: sequence dim {t} does not match positions len {}",
            positions.len()
        )));
    }
    if d != rope.head_dim || d == 0 || !d.is_multiple_of(2) {
        return Err(FireError::ShapeMismatch(format!(
            "apply_partial_rope: head_dim {d} incompatible with rope head_dim {}",
            rope.head_dim
        )));
    }

    for &p in positions {
        if p >= rope.max_seq_len {
            return Err(FireError::OutOfBounds(format!(
                "apply_partial_rope: position {p} exceeds rope max_seq_len {}",
                rope.max_seq_len
            )));
        }
    }

    let x_f32 = if x.dtype() == DType::F32 {
        x.clone()
    } else {
        x.to_dtype(DType::F32)?
    };
    if t == 0 {
        return Ok(x_f32);
    }

    let x_dev = x_f32.device();
    let cos_dev = rope.cos.device();
    let sin_dev = rope.sin.device();
    let is_contiguous = positions
        .windows(2)
        .all(|w| w[0].checked_add(1) == Some(w[1]));
    let (cos_sel, sin_sel) = if is_contiguous {
        let p0 = positions[0];
        (
            rope.cos.narrow(0, p0, t)?.reshape(&[1, t, 1, d])?,
            rope.sin.narrow(0, p0, t)?.reshape(&[1, t, 1, d])?,
        )
    } else {
        let mut pos_i32 = Vec::with_capacity(t);
        for &p in positions {
            let p_i32 = i32::try_from(p).map_err(|_| {
                FireError::OutOfBounds(format!("apply_partial_rope: position {p} overflows i32"))
            })?;
            pos_i32.push(p_i32);
        }
        let idx_cos = Tensor::from_i32(&pos_i32, &[t], cos_dev)?;
        let cos_g = rope.cos.embedding(&idx_cos)?.reshape(&[1, t, 1, d])?;
        let sin_g = if sin_dev == cos_dev {
            rope.sin.embedding(&idx_cos)?.reshape(&[1, t, 1, d])?
        } else {
            let idx_sin = Tensor::from_i32(&pos_i32, &[t], sin_dev)?;
            rope.sin.embedding(&idx_sin)?.reshape(&[1, t, 1, d])?
        };
        (cos_g, sin_g)
    };
    let cos = if cos_dev == x_dev {
        cos_sel
    } else {
        cos_sel.to_device(x_dev)?
    };
    let sin = if sin_dev == x_dev {
        sin_sel
    } else {
        sin_sel.to_device(x_dev)?
    };

    let half = d / 2;
    let x1 = x_f32.narrow(3, 0, half)?;
    let x2 = x_f32.narrow(3, half, half)?;
    let rot_half = Tensor::cat(&[&x2.neg()?, &x1], 3)?;
    x_f32.mul(&cos)?.add(&rot_half.mul(&sin)?)
}
