// Dequantizes GGML Q6_K 256-weight super-blocks into a flat row-major F32 buffer.
pub fn dequant_q6_k_f32(raw: &[u8], rows: usize, cols: usize) -> Result<Vec<f32>, String> {
    if rows == 0 || cols == 0 || !cols.is_multiple_of(256) {
        return Err(format!(
            "dequant_q6_k_f32: rows ({rows}) and cols ({cols}) must be > 0 with cols % 256 == 0"
        ));
    }
    let blocks_per_row = cols / 256;
    let total_blocks = rows
        .checked_mul(blocks_per_row)
        .ok_or_else(|| "dequant_q6_k_f32: block count overflow".to_owned())?;
    let expected_bytes = total_blocks
        .checked_mul(210)
        .ok_or_else(|| "dequant_q6_k_f32: byte count overflow".to_owned())?;
    if raw.len() != expected_bytes {
        return Err(format!(
            "dequant_q6_k_f32: expected {expected_bytes} bytes for [{rows}, {cols}], got {}",
            raw.len()
        ));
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

    let total_elems = rows
        .checked_mul(cols)
        .ok_or_else(|| "dequant_q6_k_f32: element count overflow".to_owned())?;
    let mut out = vec![0.0f32; total_elems];

    for (b, blk) in raw.as_chunks::<210>().0.iter().enumerate() {
        let ql = &blk[0..128];
        let qh = &blk[128..192];
        let sc = &blk[192..208];
        let d = f16_to_f32(u16::from_le_bytes([blk[208], blk[209]]));
        let blk_out_base = b * 256;

        for half in 0..2 {
            let ql_off = half * 64;
            let qh_off = half * 32;
            let sc_off = half * 8;
            let y_off = blk_out_base + half * 128;

            for l in 0..32 {
                let is = l / 16;
                let ql0 = ql[ql_off + l];
                let ql1 = ql[ql_off + l + 32];
                let qhv = qh[qh_off + l];

                let q1 = (i32::from((ql0 & 0x0F) | ((qhv & 0x03) << 4)) - 32) as f32;
                let q2 = (i32::from((ql1 & 0x0F) | (((qhv >> 2) & 0x03) << 4)) - 32) as f32;
                let q3 = (i32::from((ql0 >> 4) | (((qhv >> 4) & 0x03) << 4)) - 32) as f32;
                let q4 = (i32::from((ql1 >> 4) | (((qhv >> 6) & 0x03) << 4)) - 32) as f32;

                out[y_off + l] = d * f32::from(sc[sc_off + is] as i8) * q1;
                out[y_off + l + 32] = d * f32::from(sc[sc_off + is + 2] as i8) * q2;
                out[y_off + l + 64] = d * f32::from(sc[sc_off + is + 4] as i8) * q3;
                out[y_off + l + 96] = d * f32::from(sc[sc_off + is + 6] as i8) * q4;
            }
        }
    }

    Ok(out)
}
