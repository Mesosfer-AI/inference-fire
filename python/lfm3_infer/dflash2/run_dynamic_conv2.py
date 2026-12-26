# Apply a 2-tap group-shared block-local dynamic convolution on one sublayer side (pre or post).
from __future__ import annotations

from typing import Any

import fire


def run_dynamic_conv2(
    x: Any,
    kc: Any,
    base: Any,
    side: int,
    conv_group_size: int,
) -> Any:
    if side not in (0, 1):
        raise ValueError(f"run_dynamic_conv2: side ({side}) must be 0 or 1")
    if conv_group_size <= 0:
        raise ValueError(f"run_dynamic_conv2: conv_group_size must be > 0, got {conv_group_size}")
    x_dims = tuple(int(d) for d in x.shape)
    if len(x_dims) != 3 or x_dims[0] != 1 or x_dims[1] <= 0 or x_dims[2] <= 0:
        raise ValueError(f"run_dynamic_conv2: expected x shape [1, M>=1, H>=1], got {x_dims}")
    m, h = x_dims[1], x_dims[2]
    if h % conv_group_size != 0:
        raise ValueError(
            f"run_dynamic_conv2: hidden size {h} not divisible by conv_group_size {conv_group_size}"
        )
    ng = h // conv_group_size
    kc_dims = tuple(int(d) for d in kc.shape)
    if kc_dims != (1, m, 2, 2, ng):
        raise ValueError(
            f"run_dynamic_conv2: expected kc shape {(1, m, 2, 2, ng)}, got {kc_dims}"
        )
    base_dims = tuple(int(d) for d in base.shape)
    if base_dims != (2, 2, h):
        raise ValueError(f"run_dynamic_conv2: expected base shape {(2, 2, h)}, got {base_dims}")

    kc_side = (
        kc.narrow(2, side, 1)
        .contiguous()
        .reshape(m * 2, ng, 1)
        .expand(m * 2, ng, conv_group_size)
        .contiguous()
        .reshape(1, m, 2, h)
    )
    base_side = base.narrow(0, side, 1).reshape(1, 1, 2, h)
    w_eff = kc_side + base_side
    w0 = w_eff.narrow(2, 0, 1).contiguous().reshape(1, m, h)
    w1 = w_eff.narrow(2, 1, 1).contiguous().reshape(1, m, h)

    y0 = w0 * x
    if m <= 1:
        return y0
    z0 = fire.zeros((1, 1, h), dtype=x.dtype, device=str(x.device))
    x_prev = fire.cat([z0, x.narrow(1, 0, m - 1)], dim=1)
    return y0 + w1 * x_prev
