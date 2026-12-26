use std::collections::HashMap;

use crate::types::GgufValue;

// Parses GGUF v3 metadata KV pairs while skipping massive tokenizer string arrays in O(N).
pub fn parse_gguf_metadata(
    bytes: &[u8],
    start_offset: usize,
    kv_count: u64,
) -> Result<(HashMap<String, GgufValue>, usize), String> {
    if start_offset > bytes.len() {
        return Err(format!(
            "metadata start offset {start_offset} exceeds buffer len {}",
            bytes.len()
        ));
    }

    let take = |cur: usize, len: usize| {
        let end = cur
            .checked_add(len)
            .ok_or_else(|| "GGUF metadata cursor overflow".to_owned())?;
        if end > bytes.len() {
            return Err(format!(
                "unexpected EOF in GGUF metadata at offset {cur} (need {len} bytes)"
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

    let read_str = |cur: usize| -> Result<(String, usize), String> {
        let (len_u64, after_len) = read_u64(cur)?;
        let len = usize::try_from(len_u64)
            .map_err(|_| format!("GGUF string length {len_u64} overflows usize"))?;
        let (raw, next) = take(after_len, len)?;
        let text = std::str::from_utf8(raw)
            .map(str::to_owned)
            .map_err(|err| format!("invalid UTF-8 in GGUF string: {err}"))?;
        Ok((text, next))
    };

    let fixed_width = |ty: u32| -> Option<usize> {
        match ty {
            0 | 1 | 7 => Some(1),
            2 | 3 => Some(2),
            4..=6 => Some(4),
            10..=12 => Some(8),
            _ => None,
        }
    };

    let read_scalar = |cur: usize, ty: u32| -> Result<(GgufValue, usize), String> {
        match ty {
            0 => {
                let (s, next) = take(cur, 1)?;
                Ok((GgufValue::U8(s[0]), next))
            }
            1 => {
                let (s, next) = take(cur, 1)?;
                Ok((GgufValue::I8(s[0] as i8), next))
            }
            2 => {
                let (s, next) = take(cur, 2)?;
                Ok((GgufValue::U16(u16::from_le_bytes([s[0], s[1]])), next))
            }
            3 => {
                let (s, next) = take(cur, 2)?;
                Ok((GgufValue::I16(i16::from_le_bytes([s[0], s[1]])), next))
            }
            4 => {
                let (v, next) = read_u32(cur)?;
                Ok((GgufValue::U32(v), next))
            }
            5 => {
                let (s, next) = take(cur, 4)?;
                Ok((
                    GgufValue::I32(i32::from_le_bytes([s[0], s[1], s[2], s[3]])),
                    next,
                ))
            }
            6 => {
                let (s, next) = take(cur, 4)?;
                Ok((
                    GgufValue::F32(f32::from_le_bytes([s[0], s[1], s[2], s[3]])),
                    next,
                ))
            }
            7 => {
                let (s, next) = take(cur, 1)?;
                match s[0] {
                    0 => Ok((GgufValue::Bool(false), next)),
                    1 => Ok((GgufValue::Bool(true), next)),
                    other => Err(format!("invalid GGUF bool byte {other}")),
                }
            }
            8 => {
                let (s, next) = read_str(cur)?;
                Ok((GgufValue::Str(s), next))
            }
            10 => {
                let (v, next) = read_u64(cur)?;
                Ok((GgufValue::U64(v), next))
            }
            11 => {
                let (s, next) = take(cur, 8)?;
                Ok((
                    GgufValue::I64(i64::from_le_bytes([
                        s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
                    ])),
                    next,
                ))
            }
            12 => {
                let (s, next) = take(cur, 8)?;
                Ok((
                    GgufValue::F64(f64::from_le_bytes([
                        s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
                    ])),
                    next,
                ))
            }
            other => Err(format!("unsupported GGUF scalar value type {other}")),
        }
    };

    let mut cursor = start_offset;
    let mut metadata = HashMap::new();
    for _ in 0..kv_count {
        let (key, after_key) = read_str(cursor)?;
        let (val_type, after_type) = read_u32(after_key)?;
        cursor = after_type;

        let skip_key = matches!(
            key.as_str(),
            "tokenizer.ggml.tokens" | "tokenizer.ggml.merges" | "tokenizer.ggml.token_type"
        );

        if skip_key {
            let mut skip_stack: Vec<(u32, u64)> = vec![(val_type, 1)];
            while let Some((ty, rem)) = skip_stack.pop() {
                if rem == 0 {
                    continue;
                }
                if let Some(width) = fixed_width(ty) {
                    let count = usize::try_from(rem)
                        .map_err(|_| format!("GGUF skip count overflow for '{key}'"))?;
                    let skip_bytes = count
                        .checked_mul(width)
                        .ok_or_else(|| format!("GGUF skip byte overflow for '{key}'"))?;
                    let (_, next) = take(cursor, skip_bytes)?;
                    cursor = next;
                } else if ty == 8 {
                    for _ in 0..rem {
                        let (len_u64, after_len) = read_u64(cursor)?;
                        let len = usize::try_from(len_u64).map_err(|_| {
                            format!("GGUF skipped string length overflow in '{key}'")
                        })?;
                        let (_, next) = take(after_len, len)?;
                        cursor = next;
                    }
                } else if ty == 9 {
                    if rem > 1 {
                        skip_stack.push((9, rem - 1));
                    }
                    if skip_stack.len() >= 16 {
                        return Err(format!("GGUF array nesting exceeds limit for '{key}'"));
                    }
                    let (elem_ty, after_elem_ty) = read_u32(cursor)?;
                    let (count, after_count) = read_u64(after_elem_ty)?;
                    cursor = after_count;
                    skip_stack.push((elem_ty, count));
                } else {
                    return Err(format!("unsupported GGUF value type {ty} for key '{key}'"));
                }
            }
            continue;
        }

        let value = if val_type != 9 {
            let (val, next) = read_scalar(cursor, val_type)?;
            cursor = next;
            val
        } else {
            let (root_ty, after_root_ty) = read_u32(cursor)?;
            let (root_count_u64, after_root_count) = read_u64(after_root_ty)?;
            cursor = after_root_count;
            let root_count = usize::try_from(root_count_u64)
                .map_err(|_| format!("GGUF array length overflow for '{key}'"))?;
            let min_cap = root_count.min(bytes.len().saturating_sub(cursor));
            let mut frames: Vec<(u32, usize, Vec<GgufValue>)> =
                vec![(root_ty, root_count, Vec::with_capacity(min_cap))];

            loop {
                let (elem_ty, rem) = {
                    let top = frames
                        .last()
                        .ok_or_else(|| "internal GGUF array stack underflow".to_owned())?;
                    (top.0, top.1)
                };
                if rem == 0 {
                    let (_, _, items) = frames
                        .pop()
                        .ok_or_else(|| "internal GGUF array stack underflow".to_owned())?;
                    let completed = GgufValue::Array(items);
                    if let Some(parent) = frames.last_mut() {
                        parent.2.push(completed);
                    } else {
                        break completed;
                    }
                } else if elem_ty == 9 {
                    if let Some(top) = frames.last_mut() {
                        top.1 -= 1;
                    }
                    if frames.len() >= 16 {
                        return Err(format!("GGUF array nesting exceeds limit for '{key}'"));
                    }
                    let (sub_ty, after_sub_ty) = read_u32(cursor)?;
                    let (sub_count_u64, after_sub_count) = read_u64(after_sub_ty)?;
                    cursor = after_sub_count;
                    let sub_count = usize::try_from(sub_count_u64)
                        .map_err(|_| format!("GGUF nested array length overflow for '{key}'"))?;
                    let cap = sub_count.min(bytes.len().saturating_sub(cursor));
                    frames.push((sub_ty, sub_count, Vec::with_capacity(cap)));
                } else {
                    let (item, next) = read_scalar(cursor, elem_ty)?;
                    cursor = next;
                    if let Some(top) = frames.last_mut() {
                        top.1 -= 1;
                        top.2.push(item);
                    }
                }
            }
        };

        metadata.insert(key, value);
    }

    Ok((metadata, cursor))
}
