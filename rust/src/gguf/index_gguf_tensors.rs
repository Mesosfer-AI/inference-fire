use std::collections::HashMap;

use crate::types::GgufTensorInfo;

// Indexes GGUF v3 tensor descriptors, normalizes dims to C-order, and computes exact byte lengths.
pub fn index_gguf_tensors(
    bytes: &[u8],
    start_offset: usize,
    tensor_count: u64,
) -> Result<(HashMap<String, GgufTensorInfo>, usize), String> {
    if start_offset > bytes.len() {
        return Err(format!(
            "tensor index start offset {start_offset} exceeds buffer len {}",
            bytes.len()
        ));
    }

    let take = |cur: usize, len: usize| {
        let end = cur
            .checked_add(len)
            .ok_or_else(|| "GGUF tensor table cursor overflow".to_owned())?;
        if end > bytes.len() {
            return Err(format!(
                "unexpected EOF in GGUF tensor table at offset {cur} (need {len} bytes)"
            ));
        }
        Ok((&bytes[cur..end], end))
    };

    let read_u32 = |cur: usize| -> Result<(u32, usize), String> {
        let (s, next) = take(cur, 4)?;
        Ok((u32::from_le_bytes([s[0], s[1], s[2], s[3]]), next))
    };

    let read_u64 = |cur: usize| -> Result<(u64, usize), String> {
        let (s, next) = take(cur, 8)?;
        Ok((
            u64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]),
            next,
        ))
    };

    let count = usize::try_from(tensor_count)
        .map_err(|_| format!("GGUF tensor_count {tensor_count} overflows usize"))?;
    let mut cursor = start_offset;
    let mut tensors = HashMap::with_capacity(count.min(4096));

    for _ in 0..count {
        let (name_len_u64, after_name_len) = read_u64(cursor)?;
        let name_len = usize::try_from(name_len_u64)
            .map_err(|_| format!("tensor name length {name_len_u64} overflows usize"))?;
        let (name_bytes, after_name) = take(after_name_len, name_len)?;
        let name = std::str::from_utf8(name_bytes)
            .map(str::to_owned)
            .map_err(|err| format!("invalid UTF-8 tensor name: {err}"))?;

        let (n_dims_u32, after_ndims) = read_u32(after_name)?;
        let n_dims = n_dims_u32 as usize;
        if n_dims == 0 || n_dims > 8 {
            return Err(format!("invalid n_dims {n_dims} for tensor '{name}'"));
        }
        cursor = after_ndims;
        let mut dims = Vec::with_capacity(n_dims);
        for _ in 0..n_dims {
            let (dim_u64, next) = read_u64(cursor)?;
            cursor = next;
            let dim = usize::try_from(dim_u64)
                .map_err(|_| format!("dim {dim_u64} overflows usize for tensor '{name}'"))?;
            dims.push(dim);
        }

        let (ggml_type, after_type) = read_u32(cursor)?;
        let (rel_offset, after_offset) = read_u64(after_type)?;
        cursor = after_offset;

        while dims.len() > 2 && dims.last() == Some(&1) {
            dims.pop();
        }
        if dims.len() > 1 && dims[1..].iter().all(|&d| d == 1) {
            dims.truncate(1);
        }
        dims.reverse();

        let numel = dims
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| format!("element count overflow for tensor '{name}'"))?;

        let byte_len = match ggml_type {
            0 => numel.checked_mul(4),
            1 | 30 => numel.checked_mul(2),
            2 => {
                if !numel.is_multiple_of(32) {
                    return Err(format!(
                        "Q4_0 tensor '{name}' numel {numel} is not divisible by 32"
                    ));
                }
                (numel / 32).checked_mul(18)
            }
            8 => {
                if !numel.is_multiple_of(32) {
                    return Err(format!(
                        "Q8_0 tensor '{name}' numel {numel} is not divisible by 32"
                    ));
                }
                (numel / 32).checked_mul(34)
            }
            14 => {
                if !numel.is_multiple_of(256) {
                    return Err(format!(
                        "Q6_K tensor '{name}' numel {numel} is not divisible by 256"
                    ));
                }
                (numel / 256).checked_mul(210)
            }
            other => {
                return Err(format!(
                    "unsupported GGML tensor type {other} for tensor '{name}'"
                ))
            }
        }
        .ok_or_else(|| format!("byte length overflow for tensor '{name}'"))?;

        let info = GgufTensorInfo {
            name: name.clone(),
            dims,
            ggml_type,
            rel_offset,
            byte_len,
        };
        tensors.insert(name, info);
    }

    Ok((tensors, cursor))
}
