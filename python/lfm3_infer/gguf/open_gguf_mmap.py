# Open a GGUF v3 file via read-only mmap and parse header, metadata, and tensor index.
from __future__ import annotations

import mmap
from pathlib import Path

from lfm3_infer.gguf.index_gguf_tensors import index_gguf_tensors
from lfm3_infer.gguf.parse_gguf_metadata import parse_gguf_metadata
from lfm3_infer.gguf.read_gguf_header import read_gguf_header
from lfm3_infer.types.gguf_types import GgufFile


def open_gguf_mmap(path: str) -> GgufFile:
    file_handle = Path(path).open("rb")
    mm: mmap.mmap | None = None
    try:
        mm = mmap.mmap(file_handle.fileno(), 0, access=mmap.ACCESS_READ)
        header = read_gguf_header(mm)
        metadata, after_meta = parse_gguf_metadata(mm, header.after_header_offset, header.kv_count)
        tensors, after_tensors = index_gguf_tensors(mm, after_meta, header.tensor_count)
        raw_align = metadata.get("general.alignment", 32)
        if isinstance(raw_align, bool) or not isinstance(raw_align, int) or raw_align <= 0:
            raise ValueError(f"Invalid GGUF alignment value: {raw_align!r}")
        alignment = raw_align
        data_offset = ((after_tensors + alignment - 1) // alignment) * alignment
        if tensors and data_offset > len(mm):
            raise ValueError(
                f"GGUF tensor data offset {data_offset} exceeds file size {len(mm)}"
            )
        return GgufFile(
            mmap=mm,
            header=header,
            metadata=metadata,
            tensors=tensors,
            data_offset=data_offset,
            file_handle=file_handle,
        )
    except Exception:
        if mm is not None:
            mm.close()
        file_handle.close()
        raise
