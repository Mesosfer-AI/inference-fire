use crate::types::{GgufFile, GgufTensorInfo};

// Returns a bounds-checked raw byte slice and descriptor for a named tensor in an mmap GGUF file.
pub fn load_gguf_tensor_raw<'a>(
    gguf: &'a GgufFile,
    name: &str,
) -> Result<(&'a [u8], &'a GgufTensorInfo), String> {
    let info = gguf
        .tensors
        .get(name)
        .ok_or_else(|| format!("tensor '{name}' not found in GGUF index"))?;
    let rel = usize::try_from(info.rel_offset).map_err(|_| {
        format!(
            "tensor '{name}' rel_offset {} overflows usize",
            info.rel_offset
        )
    })?;
    let start = gguf
        .data_offset
        .checked_add(rel)
        .ok_or_else(|| format!("tensor '{name}' start offset overflow"))?;
    let end = start
        .checked_add(info.byte_len)
        .ok_or_else(|| format!("tensor '{name}' end offset overflow"))?;
    if end > gguf.mmap.len() {
        return Err(format!(
            "tensor '{name}' slice [{start}..{end}] exceeds GGUF length {}",
            gguf.mmap.len()
        ));
    }
    Ok((&gguf.mmap[start..end], info))
}
