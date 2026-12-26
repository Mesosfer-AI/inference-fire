# Losslessly unpack GGML Q8_0 blocks into raw Fire I8 weights and block-32 F32 scales.
from __future__ import annotations

import fire
import numpy as np

from lfm3_infer.types.quant_types import Q8Codebook


def unpack_q8_0_to_fire_int8(
    raw: bytes | memoryview,
    rows: int,
    cols: int,
    device: str = "cpu",
) -> Q8Codebook:
    if rows <= 0 or cols <= 0 or cols % 32 != 0:
        raise ValueError(f"Q8_0 shape ({rows}, {cols}) requires positive rows and cols divisible by 32")
    n_blocks = cols // 32
    expected_bytes = rows * n_blocks * 34
    if len(raw) != expected_bytes:
        raise ValueError(f"Q8_0 byte length mismatch: got {len(raw)}, expected {expected_bytes}")

    blocks = np.frombuffer(raw, dtype=np.uint8).reshape(rows, n_blocks, 34)
    scales_np = (
        np.ascontiguousarray(blocks[:, :, :2])
        .view(np.dtype("<f2"))
        .astype(np.dtype("<f4"))
        .reshape(rows, n_blocks)
    )
    qs_np = np.ascontiguousarray(blocks[:, :, 2:]).view(np.int8).reshape(rows, cols)

    w_i8 = fire.from_bytes(qs_np.tobytes(), (rows, cols), dtype=fire.int8, device=device)
    scales = fire.from_bytes(scales_np.tobytes(), (rows, n_blocks), dtype=fire.float32, device=device)
    return Q8Codebook(
        w_i8=w_i8,
        scales=scales,
        rows=rows,
        cols=cols,
        group_size=32,
    )
