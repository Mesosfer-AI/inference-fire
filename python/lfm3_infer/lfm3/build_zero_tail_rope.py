# Build zero-tail partial rotary cosine and sine tables of shape [max_seq_len, head_dim].
from __future__ import annotations

import math

import fire
import numpy as np

from lfm3_infer.types.lfm3_types import RopeCache


def build_zero_tail_rope(
    max_seq_len: int,
    head_dim: int,
    rot_pairs: int,
    theta: float,
    device: str,
) -> RopeCache:
    if max_seq_len <= 0:
        raise ValueError(f"build_zero_tail_rope: max_seq_len must be > 0, got {max_seq_len}")
    if head_dim <= 0 or head_dim % 2 != 0:
        raise ValueError(f"build_zero_tail_rope: head_dim ({head_dim}) must be a positive even integer")
    half = head_dim // 2
    if rot_pairs < 0 or rot_pairs > half:
        raise ValueError(f"build_zero_tail_rope: rot_pairs ({rot_pairs}) out of range [0, {half}]")
    if not math.isfinite(theta) or theta <= 0.0:
        raise ValueError(f"build_zero_tail_rope: theta ({theta}) must be finite and > 0")

    inv_freq = np.zeros((half,), dtype=np.float32)
    if rot_pairs > 0:
        idx = np.arange(rot_pairs, dtype=np.float32)
        inv_freq[:rot_pairs] = np.float32(theta) ** (np.float32(-2.0) * idx / np.float32(head_dim))

    pos = np.arange(max_seq_len, dtype=np.float32)[:, None]
    freqs = pos * inv_freq[None, :]
    emb = np.concatenate([freqs, freqs], axis=-1)
    cos_np = np.ascontiguousarray(np.cos(emb), dtype=np.float32)
    sin_np = np.ascontiguousarray(np.sin(emb), dtype=np.float32)

    dev = str(device)
    cos = fire.from_bytes(cos_np.tobytes(), (max_seq_len, head_dim), dtype=fire.float32, device=dev)
    sin = fire.from_bytes(sin_np.tobytes(), (max_seq_len, head_dim), dtype=fire.float32, device=dev)
    return RopeCache(
        cos=cos,
        sin=sin,
        max_seq_len=max_seq_len,
        head_dim=head_dim,
        rot_pairs=rot_pairs,
    )
