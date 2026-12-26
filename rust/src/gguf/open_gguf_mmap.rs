use std::fs::File;
use std::sync::Arc;

use memmap2::Mmap;

use crate::gguf::{index_gguf_tensors, parse_gguf_metadata, read_gguf_header};
use crate::types::{GgufFile, GgufValue};

// Memory-maps a GGUF v3 file and indexes its header, metadata, tensor table, and aligned data offset.
pub fn open_gguf_mmap(path: &str) -> Result<GgufFile, String> {
    let file =
        File::open(path).map_err(|err| format!("failed to open GGUF file '{path}': {err}"))?;
    let mmap = Arc::new(
        unsafe { Mmap::map(&file) }
            .map_err(|err| format!("failed to mmap GGUF file '{path}': {err}"))?,
    );

    let header = read_gguf_header(&mmap)?;
    let (metadata, after_meta) =
        parse_gguf_metadata(&mmap, header.after_header_offset, header.kv_count)?;
    let (tensors, after_tensors) = index_gguf_tensors(&mmap, after_meta, header.tensor_count)?;

    let alignment = match metadata.get("general.alignment") {
        None => 32usize,
        Some(GgufValue::U32(v)) => *v as usize,
        Some(GgufValue::U64(v)) => {
            usize::try_from(*v).map_err(|_| "general.alignment overflows usize".to_owned())?
        }
        Some(GgufValue::I32(v)) if *v > 0 => *v as usize,
        Some(GgufValue::I64(v)) if *v > 0 => {
            usize::try_from(*v).map_err(|_| "general.alignment overflows usize".to_owned())?
        }
        Some(other) => return Err(format!("invalid general.alignment metadata: {other:?}")),
    };
    if alignment == 0 {
        return Err("general.alignment must be > 0".to_owned());
    }

    let data_offset = after_tensors
        .div_ceil(alignment)
        .checked_mul(alignment)
        .ok_or_else(|| "GGUF data_offset alignment overflow".to_owned())?;

    if !tensors.is_empty() && data_offset > mmap.len() {
        return Err(format!(
            "GGUF data_offset {data_offset} exceeds file length {}",
            mmap.len()
        ));
    }

    Ok(GgufFile {
        mmap,
        header,
        metadata,
        tensors,
        data_offset,
    })
}
