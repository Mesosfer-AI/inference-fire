// Unpermutes NeoX split-half RoPE rows into interleaved even-odd pairs per attention head.
pub fn unpermute_neox_rope_rows(
    raw: &[u8],
    num_heads: usize,
    head_dim: usize,
) -> Result<Vec<u8>, String> {
    if num_heads == 0 {
        return Err("unpermute_neox_rope_rows: num_heads must be > 0".to_owned());
    }
    if head_dim == 0 || !head_dim.is_multiple_of(2) {
        return Err(format!(
            "unpermute_neox_rope_rows: head_dim ({head_dim}) must be a positive even integer"
        ));
    }
    let total_rows = num_heads
        .checked_mul(head_dim)
        .ok_or_else(|| "unpermute_neox_rope_rows: total_rows overflow".to_owned())?;
    if !raw.len().is_multiple_of(total_rows) {
        return Err(format!(
            "unpermute_neox_rope_rows: raw byte length {} is not divisible by total_rows {total_rows}",
            raw.len()
        ));
    }
    let row_bytes = raw.len() / total_rows;
    let half = head_dim / 2;
    let mut out = vec![0u8; raw.len()];

    for h in 0..num_heads {
        let head_base = h * head_dim;
        for j in 0..half {
            let src_even = (head_base + j) * row_bytes;
            let dst_even = (head_base + 2 * j) * row_bytes;
            out[dst_even..dst_even + row_bytes]
                .copy_from_slice(&raw[src_even..src_even + row_bytes]);

            let src_odd = (head_base + half + j) * row_bytes;
            let dst_odd = (head_base + 2 * j + 1) * row_bytes;
            out[dst_odd..dst_odd + row_bytes].copy_from_slice(&raw[src_odd..src_odd + row_bytes]);
        }
    }

    Ok(out)
}
