# Apply zero-tail NeoX half-split RoPE to [B, T, H, D] for explicit sequence positions.
from __future__ import annotations

from typing import Any

import fire

from lfm3_infer.distributed.transfer_stage_activation import transfer_stage_activation
from lfm3_infer.types.lfm3_types import RopeCache


def apply_partial_rope(x: Any, rope: RopeCache, positions: list[int]) -> Any:
    shape = tuple(int(dim) for dim in x.shape)
    if len(shape) != 4:
        raise ValueError(f"apply_partial_rope: expected 4-D [B, T, H, D] tensor, got {shape}")
    t = shape[1]
    d = shape[3]
    if t != len(positions):
        raise ValueError(
            f"apply_partial_rope: sequence dim {t} does not match positions len {len(positions)}"
        )
    if d != rope.head_dim or d <= 0 or d % 2 != 0:
        raise ValueError(
            f"apply_partial_rope: head_dim {d} incompatible with rope head_dim {rope.head_dim}"
        )

    pos_list = [int(p) for p in positions]
    for p in pos_list:
        if p < 0 or p >= rope.max_seq_len:
            raise IndexError(
                f"apply_partial_rope: position {p} out of bounds for max_seq_len {rope.max_seq_len}"
            )

    x_f32 = x.float() if x.dtype != fire.float32 else x
    if t == 0:
        return x_f32

    is_contiguous_range = all(pos_list[i] == pos_list[0] + i for i in range(1, t))
    if is_contiguous_range:
        cos_sel = rope.cos.narrow(0, pos_list[0], t).reshape(1, t, 1, d)
        sin_sel = rope.sin.narrow(0, pos_list[0], t).reshape(1, t, 1, d)
    else:
        cos_dev = str(rope.cos.device)
        sin_dev = str(rope.sin.device)
        idx_cos = fire.tensor(pos_list, dtype=fire.int64, device=cos_dev)
        cos_sel = fire.embedding(rope.cos, idx_cos).reshape(1, t, 1, d)
        idx_sin = idx_cos if sin_dev == cos_dev else fire.tensor(pos_list, dtype=fire.int64, device=sin_dev)
        sin_sel = fire.embedding(rope.sin, idx_sin).reshape(1, t, 1, d)

    x_dev = str(x_f32.device)
    cos = transfer_stage_activation(cos_sel, x_dev)
    sin = transfer_stage_activation(sin_sel, x_dev)
    half = d // 2
    x1 = x_f32.narrow(3, 0, half)
    x2 = x_f32.narrow(3, half, half)
    rot_half = fire.cat([-x2, x1], dim=-1)
    return x_f32 * cos + rot_half * sin
