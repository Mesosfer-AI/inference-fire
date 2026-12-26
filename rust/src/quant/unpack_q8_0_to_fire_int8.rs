use fire::prelude::{Device, FireError, FireResult, Tensor};

use crate::types::Q8Codebook;

// Unpacks GGUF Q8_0 blocks losslessly into raw Fire I8 weights and block-32 F32 scales.
pub fn unpack_q8_0_to_fire_int8(
    raw: &[u8],
    rows: usize,
    cols: usize,
    device: Device,
) -> FireResult<Q8Codebook> {
    if rows == 0 || cols == 0 || !cols.is_multiple_of(32) {
        return Err(FireError::InvalidArgument(format!(
            "unpack_q8_0_to_fire_int8: rows ({rows}) and cols ({cols}) must be > 0 with cols % 32 == 0"
        )));
    }
    let blocks_per_row = cols / 32;
    let total_blocks = rows.checked_mul(blocks_per_row).ok_or_else(|| {
        FireError::InvalidArgument("unpack_q8_0_to_fire_int8: block count overflow".into())
    })?;
    let expected_bytes = total_blocks.checked_mul(34).ok_or_else(|| {
        FireError::InvalidArgument("unpack_q8_0_to_fire_int8: byte count overflow".into())
    })?;
    if raw.len() != expected_bytes {
        return Err(FireError::ShapeMismatch(format!(
            "unpack_q8_0_to_fire_int8: expected {expected_bytes} bytes for [{rows}, {cols}], got {}",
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

    let total_elems = rows.checked_mul(cols).ok_or_else(|| {
        FireError::InvalidArgument("unpack_q8_0_to_fire_int8: element count overflow".into())
    })?;
    let mut qs = vec![0i8; total_elems];
    let mut scales_f32 = vec![0.0f32; total_blocks];

    for (b, blk) in raw.as_chunks::<34>().0.iter().enumerate() {
        scales_f32[b] = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let dst = &mut qs[b * 32..(b + 1) * 32];
        for (slot, &byte) in dst.iter_mut().zip(&blk[2..34]) {
            *slot = byte as i8;
        }
    }

    let w_i8 = Tensor::from_i8(&qs, &[rows, cols], device)?;
    let scales = Tensor::from_f32(&scales_f32, &[rows, blocks_per_row], device)?;
    Ok(Q8Codebook {
        w_i8,
        scales,
        rows,
        cols,
        group_size: 32,
    })
}
