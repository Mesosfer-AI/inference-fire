# Unpermute NeoX split-half RoPE rows into interleaved even-odd pairs per attention head.
from __future__ import annotations

import numpy as np


def unpermute_neox_rope_rows(
    raw: bytes | memoryview,
    num_heads: int,
    head_dim: int,
) -> bytes:
    if num_heads <= 0:
        raise ValueError(f"unpermute_neox_rope_rows: num_heads must be > 0, got {num_heads}")
    if head_dim <= 0 or head_dim % 2 != 0:
        raise ValueError(
            f"unpermute_neox_rope_rows: head_dim ({head_dim}) must be a positive even integer"
        )
    total_rows = num_heads * head_dim
    if len(raw) % total_rows != 0:
        raise ValueError(
            f"unpermute_neox_rope_rows: raw byte length {len(raw)} not divisible by total_rows {total_rows}"
        )
    row_bytes = len(raw) // total_rows
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(num_heads, 2, head_dim // 2, row_bytes)
    return arr.swapaxes(1, 2).reshape(-1).tobytes()
