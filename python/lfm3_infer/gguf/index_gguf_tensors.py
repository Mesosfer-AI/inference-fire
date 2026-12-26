# Index GGUF v3 tensor descriptors with C-order normalized shapes and exact block byte lengths.
from __future__ import annotations

import math
import struct
from typing import Any

from lfm3_infer.types.gguf_types import GgufTensorInfo


def index_gguf_tensors(
    buf: Any,
    start_offset: int,
    tensor_count: int,
) -> tuple[dict[str, GgufTensorInfo], int]:
    type_layout: dict[int, tuple[int, int]] = {
        0: (1, 4),
        1: (1, 2),
        2: (32, 18),
        8: (32, 34),
        14: (256, 210),
        30: (1, 2),
    }
    tensors: dict[str, GgufTensorInfo] = {}
    pos = int(start_offset)
    total_len = len(buf)

    for _ in range(int(tensor_count)):
        if pos + 8 > total_len:
            raise ValueError(f"Truncated GGUF tensor name length at offset {pos}")
        (name_len,) = struct.unpack_from("<Q", buf, pos)
        pos += 8
        if pos + name_len + 4 > total_len:
            raise ValueError(f"Truncated GGUF tensor name at offset {pos}")
        name = bytes(buf[pos : pos + name_len]).decode("utf-8")
        pos += name_len

        (n_dims,) = struct.unpack_from("<I", buf, pos)
        pos += 4
        if n_dims == 0 or n_dims > 8:
            raise ValueError(f"Invalid n_dims {n_dims} for GGUF tensor '{name}'")
        dims_span = int(n_dims) * 8
        if pos + dims_span + 12 > total_len:
            raise ValueError(f"Truncated GGUF tensor descriptor for '{name}' at offset {pos}")
        dims = [int(d) for d in struct.unpack_from(f"<{n_dims}Q", buf, pos)]
        pos += dims_span

        ggml_type, rel_offset = struct.unpack_from("<IQ", buf, pos)
        pos += 12
        layout = type_layout.get(int(ggml_type))
        if layout is None:
            raise ValueError(f"Unsupported GGML tensor type {ggml_type} for '{name}'")

        while len(dims) > 2 and dims[-1] == 1:
            dims.pop()
        if len(dims) > 1 and all(d == 1 for d in dims[1:]):
            dims = dims[:1]
        dims.reverse()

        block_elems, block_bytes = layout
        numel = math.prod(dims)
        if block_elems > 1 and numel % block_elems != 0:
            raise ValueError(
                f"Tensor '{name}' element count {numel} is not divisible by block size {block_elems}"
            )
        byte_len = (numel // block_elems) * block_bytes

        tensors[name] = GgufTensorInfo(
            name=name,
            dims=dims,
            ggml_type=int(ggml_type),
            rel_offset=int(rel_offset),
            byte_len=int(byte_len),
        )

    return tensors, pos
