# Execute prefill depthwise causal ShortConv on-device and update the layer ring buffer state.
from __future__ import annotations

from typing import Any

import fire

from lfm3_infer.quant.run_quant_linear import run_quant_linear
from lfm3_infer.types.lfm3_types import Lfm3ShortConvLayerState, Lfm3ShortConvWeights


def run_shortconv_prefill(
    x: Any,
    weights: Lfm3ShortConvWeights,
    state: Lfm3ShortConvLayerState,
) -> Any:
    x_dims = tuple(int(dim) for dim in x.shape)
    if len(x_dims) != 3 or x_dims[1] == 0:
        raise ValueError(f"run_shortconv_prefill: expected [B, T>=1, H], got {x_dims}")
    b, t, h = x_dims
    w_dims = tuple(int(dim) for dim in weights.conv_w.shape)
    if len(w_dims) != 2 or w_dims[0] != h or w_dims[1] == 0:
        raise ValueError(
            f"run_shortconv_prefill: conv_w shape {w_dims} incompatible with hidden_size={h}"
        )
    k_width = w_dims[1]
    state_len = k_width - 1
    ring_dims = tuple(int(dim) for dim in state.ring_state.shape)
    if ring_dims != (b, h, state_len):
        raise ValueError(
            f"run_shortconv_prefill: ring_state shape {ring_dims} != {(b, h, state_len)}"
        )

    bcx = run_quant_linear(x, weights.in_proj)
    if tuple(int(dim) for dim in bcx.shape) != (b, t, 3 * h):
        raise ValueError(
            f"run_shortconv_prefill: in_proj output {tuple(bcx.shape)} != {(b, t, 3 * h)}"
        )
    b_gate = bcx.narrow(2, 0, h)
    c_gate = bcx.narrow(2, h, h)
    u = bcx.narrow(2, 2 * h, h)
    gated = (b_gate * u).transpose(1, 2).contiguous()

    if state_len > 0:
        window_in = fire.cat([state.ring_state, gated], dim=2)
        state.ring_state = window_in.narrow(2, t, state_len).contiguous()
    else:
        window_in = gated
    state.pending_gated = None

    acc = window_in.narrow(2, 0, t) * weights.conv_w.narrow(1, 0, 1).reshape(1, h, 1)
    for k in range(1, k_width):
        slice_k = window_in.narrow(2, k, t)
        wk = weights.conv_w.narrow(1, k, 1).reshape(1, h, 1)
        acc = acc + slice_k * wk

    y = acc.transpose(1, 2).contiguous() * c_gate
    return run_quant_linear(y, weights.out_proj)
