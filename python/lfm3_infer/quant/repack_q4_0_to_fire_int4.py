# Losslessly repack GGML Q4_0 blocks into Fire U8 nibble-packed weights and F32 group-32 scales.
from __future__ import annotations

import fire
import numpy as np

from lfm3_infer.types.quant_types import QuantLinearWeight


def repack_q4_0_to_fire_int4(
    raw: bytes | memoryview,
    rows: int,
    cols: int,
    device: str = "cpu",
) -> QuantLinearWeight:
    if rows <= 0 or cols <= 0 or cols % 32 != 0:
        raise ValueError(f"Q4_0 shape ({rows}, {cols}) requires positive rows and cols divisible by 32")
    n_blocks = cols // 32
    expected_bytes = rows * n_blocks * 18
    if len(raw) != expected_bytes:
        raise ValueError(f"Q4_0 byte length mismatch: got {len(raw)}, expected {expected_bytes}")

    blocks = np.frombuffer(raw, dtype=np.uint8).reshape(rows, n_blocks, 18)
    scales_np = (
        np.ascontiguousarray(blocks[:, :, :2])
        .view(np.dtype("<f2"))
        .astype(np.dtype("<f4"))
        .reshape(rows, n_blocks)
    )
    qs = blocks[:, :, 2:]
    q = np.concatenate([qs & 0x0F, qs >> 4], axis=2)
    packed_np = np.ascontiguousarray(
        (q[:, :, 0::2] | (q[:, :, 1::2] << 4)).astype(np.uint8).reshape(rows, cols // 2)
    )

    w_packed = fire.from_bytes(packed_np.tobytes(), (rows, cols // 2), dtype=fire.uint8, device=device)
    scales = fire.from_bytes(scales_np.tobytes(), (rows, n_blocks), dtype=fire.float32, device=device)
    return QuantLinearWeight(
        kind="int4",
        w_packed=w_packed,
        scales=scales,
        weight=None,
        out_features=rows,
        in_features=cols,
        group_size=32,
    )
