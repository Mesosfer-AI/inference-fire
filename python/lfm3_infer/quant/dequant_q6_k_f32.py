# Dequantize GGML block_q6_K payloads (210 bytes per 256 elements) into contiguous float32 arrays.
from __future__ import annotations

import numpy as np


def dequant_q6_k_f32(raw: bytes | memoryview, rows: int, cols: int) -> np.ndarray:
    if rows <= 0 or cols <= 0 or cols % 256 != 0:
        raise ValueError(f"Q6_K shape ({rows}, {cols}) requires positive rows and cols divisible by 256")
    n_blocks = rows * (cols // 256)
    expected_bytes = n_blocks * 210
    if len(raw) != expected_bytes:
        raise ValueError(f"Q6_K byte length mismatch: got {len(raw)}, expected {expected_bytes}")

    blocks = np.frombuffer(raw, dtype=np.uint8).reshape(n_blocks, 210)
    ql = blocks[:, :128].reshape(n_blocks, 2, 64)
    qh = blocks[:, 128:192].reshape(n_blocks, 2, 32)
    sc = (
        np.ascontiguousarray(blocks[:, 192:208])
        .view(np.int8)
        .astype(np.float32)
        .reshape(n_blocks, 2, 8)
    )
    d = (
        np.ascontiguousarray(blocks[:, 208:210])
        .view(np.dtype("<f2"))
        .astype(np.float32)
        .reshape(n_blocks, 1, 1)
    )

    ql_lo = ql[:, :, :32]
    ql_hi = ql[:, :, 32:]
    q1 = ((ql_lo & 0x0F) | (((qh >> 0) & 0x03) << 4)).astype(np.float32) - 32.0
    q2 = ((ql_hi & 0x0F) | (((qh >> 2) & 0x03) << 4)).astype(np.float32) - 32.0
    q3 = ((ql_lo >> 4) | (((qh >> 4) & 0x03) << 4)).astype(np.float32) - 32.0
    q4 = ((ql_hi >> 4) | (((qh >> 6) & 0x03) << 4)).astype(np.float32) - 32.0

    q_all = np.concatenate([q1, q2, q3, q4], axis=2)
    scales_exp = np.repeat(sc, 16, axis=2)
    out = ((d * scales_exp) * q_all).astype(np.float32, copy=False).reshape(rows, cols)
    return np.ascontiguousarray(out, dtype=np.float32)
