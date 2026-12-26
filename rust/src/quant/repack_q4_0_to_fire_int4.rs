use fire::prelude::{DType, Device, FireError, FireResult, Tensor};

use crate::types::QuantLinearWeight;

// Repacks GGUF Q4_0 blocks losslessly into Fire U8 nibble-packed INT4 weights and F32 scales.
pub fn repack_q4_0_to_fire_int4(
    raw: &[u8],
    rows: usize,
    cols: usize,
    device: Device,
) -> FireResult<QuantLinearWeight> {
    if rows == 0 || cols == 0 || !cols.is_multiple_of(32) {
        return Err(FireError::InvalidArgument(format!(
            "repack_q4_0_to_fire_int4: rows ({rows}) and cols ({cols}) must be > 0 with cols % 32 == 0"
        )));
    }
    let blocks_per_row = cols / 32;
    let total_blocks = rows.checked_mul(blocks_per_row).ok_or_else(|| {
        FireError::InvalidArgument("repack_q4_0_to_fire_int4: block count overflow".into())
    })?;
    let expected_bytes = total_blocks.checked_mul(18).ok_or_else(|| {
        FireError::InvalidArgument("repack_q4_0_to_fire_int4: byte count overflow".into())
    })?;
    if raw.len() != expected_bytes {
        return Err(FireError::ShapeMismatch(format!(
            "repack_q4_0_to_fire_int4: expected {expected_bytes} bytes for [{rows}, {cols}], got {}",
            raw.len()
        )));
    }

    let f16_to_f32 = |h: u16| -> f32 {
        let sign = u32::from(h & 0x8000) << 16;
        let exp = u32::from((h >> 10) & 0x1F);
        let mant = u32::from(h & 0x03FF);
        if exp == 0 {
            if mant == 0 {
                f32::from_bits(sign)
            } else {
                let mut m = mant;
                let mut e: u32 = 113;
                while (m & 0x0400) == 0 {
                    m <<= 1;
                    e -= 1;
                }
                f32::from_bits(sign | (e << 23) | ((m & 0x03FF) << 13))
            }
        } else if exp == 31 {
            if mant == 0 {
                f32::from_bits(sign | 0x7F80_0000)
            } else {
                f32::from_bits(sign | 0x7F80_0000 | (mant << 13))
            }
        } else {
            f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
        }
    };

    let mut packed = vec![0u8; total_blocks * 16];
    let mut scales_f32 = vec![0.0f32; total_blocks];

    for (b, blk) in raw.as_chunks::<18>().0.iter().enumerate() {
        scales_f32[b] = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let qs = &blk[2..18];
        let mut q = [0u8; 32];
        for (j, &byte) in qs.iter().enumerate() {
            q[j] = byte & 0x0F;
            q[j + 16] = byte >> 4;
        }
        let dst = &mut packed[b * 16..(b + 1) * 16];
        for (k, slot) in dst.iter_mut().enumerate() {
            *slot = (q[2 * k] & 0x0F) | ((q[2 * k + 1] & 0x0F) << 4);
        }
    }

    let w_packed = Tensor::from_bytes(&packed, &[rows, cols / 2], DType::U8, device)?;
    let scales = Tensor::from_f32(&scales_f32, &[rows, blocks_per_row], device)?;
    Ok(QuantLinearWeight::Int4 {
        w_packed,
        scales,
        out_features: rows,
        in_features: cols,
        group_size: 32,
    })
}
