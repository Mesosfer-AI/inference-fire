# Return a zero-copy memoryview slice and descriptor for a named tensor in an mmapped GGUF file.
from __future__ import annotations

from lfm3_infer.types.gguf_types import GgufFile, GgufTensorInfo


def load_gguf_tensor_raw(gguf: GgufFile, name: str) -> tuple[memoryview, GgufTensorInfo]:
    info = gguf.tensors.get(name)
    if info is None:
        raise KeyError(f"Tensor '{name}' not found in GGUF index")
    start = gguf.data_offset + info.rel_offset
    end = start + info.byte_len
    total_len = len(gguf.mmap)
    if start < 0 or end < start or end > total_len:
        raise ValueError(
            f"Tensor '{name}' byte range [{start}:{end}] exceeds GGUF size {total_len}"
        )
    return memoryview(gguf.mmap)[start:end], info
