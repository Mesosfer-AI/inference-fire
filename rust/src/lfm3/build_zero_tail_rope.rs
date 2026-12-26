use fire::prelude::{Device, FireError, FireResult, Tensor};

use crate::types::RopeCache;

// Builds zero-tail partial rotary cosine and sine tables of shape [max_seq_len, head_dim].
pub fn build_zero_tail_rope(
    max_seq_len: usize,
    head_dim: usize,
    rot_pairs: usize,
    theta: f32,
    device: Device,
) -> FireResult<RopeCache> {
    if max_seq_len == 0 {
        return Err(FireError::InvalidArgument(
            "build_zero_tail_rope: max_seq_len must be > 0".into(),
        ));
    }
    if head_dim == 0 || !head_dim.is_multiple_of(2) {
        return Err(FireError::InvalidArgument(format!(
            "build_zero_tail_rope: head_dim ({head_dim}) must be a positive even integer"
        )));
    }
    let half = head_dim / 2;
    if rot_pairs > half {
        return Err(FireError::InvalidArgument(format!(
            "build_zero_tail_rope: rot_pairs ({rot_pairs}) exceeds head_dim / 2 ({half})"
        )));
    }
    if !theta.is_finite() || theta <= 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "build_zero_tail_rope: theta ({theta}) must be finite and > 0"
        )));
    }
    let total = max_seq_len.checked_mul(head_dim).ok_or_else(|| {
        FireError::InvalidArgument("build_zero_tail_rope: table size overflow".into())
    })?;

    let mut inv_freq = vec![0.0f32; half];
    for (i, slot) in inv_freq.iter_mut().enumerate().take(rot_pairs) {
        *slot = theta.powf(-2.0 * (i as f32) / (head_dim as f32));
    }

    let mut cos_data = vec![0.0f32; total];
    let mut sin_data = vec![0.0f32; total];
    for pos in 0..max_seq_len {
        let pos_f = pos as f32;
        let base = pos * head_dim;
        for (i, &inv) in inv_freq.iter().enumerate() {
            let freq = if i < rot_pairs { pos_f * inv } else { 0.0 };
            let (s, c) = freq.sin_cos();
            cos_data[base + i] = c;
            cos_data[base + half + i] = c;
            sin_data[base + i] = s;
            sin_data[base + half + i] = s;
        }
    }

    let cos = Tensor::from_f32(&cos_data, &[max_seq_len, head_dim], device)?;
    let sin = Tensor::from_f32(&sin_data, &[max_seq_len, head_dim], device)?;
    Ok(RopeCache {
        cos,
        sin,
        max_seq_len,
        head_dim,
        rot_pairs,
    })
}
