# Execute single-token or tree-verification ShortConv on-device without CPU fallback.
from __future__ import annotations

from typing import Any

import fire

from lfm3_infer.quant.run_quant_linear import run_quant_linear
from lfm3_infer.types.lfm3_types import (
    Lfm3ShortConvLayerState,
    Lfm3ShortConvWeights,
    VerifyTreeSpec,
)


def run_shortconv_decode_step(
    x: Any,
    weights: Lfm3ShortConvWeights,
    state: Lfm3ShortConvLayerState,
    tree: VerifyTreeSpec | None = None,
) -> Any:
    x_dims = tuple(int(dim) for dim in x.shape)
    if len(x_dims) != 3 or x_dims[1] == 0:
        raise ValueError(f"run_shortconv_decode_step: expected [B, T>=1, H], got {x_dims}")
    b, t, h = x_dims
    w_dims = tuple(int(dim) for dim in weights.conv_w.shape)
    if len(w_dims) != 2 or w_dims[0] != h or w_dims[1] == 0:
        raise ValueError(
            f"run_shortconv_decode_step: conv_w shape {w_dims} incompatible with hidden_size={h}"
        )
    k_width = w_dims[1]
    state_len = k_width - 1
    ring_dims = tuple(int(dim) for dim in state.ring_state.shape)
    if ring_dims != (b, h, state_len):
        raise ValueError(
            f"run_shortconv_decode_step: ring_state shape {ring_dims} != {(b, h, state_len)}"
        )

    bcx = run_quant_linear(x, weights.in_proj)
    if tuple(int(dim) for dim in bcx.shape) != (b, t, 3 * h):
        raise ValueError(
            f"run_shortconv_decode_step: in_proj output {tuple(bcx.shape)} != {(b, t, 3 * h)}"
        )
    b_gate = bcx.narrow(2, 0, h)
    c_gate = bcx.narrow(2, h, h)
    u = bcx.narrow(2, 2 * h, h)
    gated = (b_gate * u).transpose(1, 2).contiguous()

    if tree is None:
        if state_len > 0:
            win = fire.cat([state.ring_state, gated], dim=2)
            state.ring_state = win.narrow(2, t, state_len).contiguous()
        else:
            win = gated
        state.pending_gated = None
        acc = win.narrow(2, 0, t) * weights.conv_w.narrow(1, 0, 1).reshape(1, h, 1)
        for k in range(1, k_width):
            slice_k = win.narrow(2, k, t)
            wk = weights.conv_w.narrow(1, k, 1).reshape(1, h, 1)
            acc = acc + slice_k * wk
    else:
        m = len(tree.tokens)
        if b != 1 or t != m or len(tree.parents) != m:
            raise ValueError(
                f"run_shortconv_decode_step: tree requires B=1 and T=={m}==len(parents), "
                f"got B={b}, T={t}, parents={len(tree.parents)}"
            )
        state.pending_gated = gated
        combined = fire.cat([state.ring_state, gated], dim=2) if state_len > 0 else gated
        combined_len = state_len + m
        combined_lh = combined.reshape(h, combined_len).t().contiguous()
        x_dev = str(x.device)
        acc = None
        for k in range(k_width):
            steps_back = (k_width - 1) - k
            tap_indices: list[int] = []
            for node_idx in range(m):
                cur = node_idx
                back_into_ring = -1
                for _ in range(steps_back):
                    if cur >= 0:
                        parent = int(tree.parents[cur])
                        if parent >= 0:
                            if parent >= m:
                                raise IndexError(
                                    f"run_shortconv_decode_step: parent {parent} out of bounds for {m}"
                                )
                            cur = parent
                        else:
                            cur = -1
                            back_into_ring = 0
                    else:
                        back_into_ring += 1
                idx_val = (state_len + cur) if cur >= 0 else max(state_len - 1 - back_into_ring, 0)
                tap_indices.append(idx_val)
            idx_t = fire.tensor(tap_indices, dtype=fire.int64, device=x_dev)
            tap_slice = fire.embedding(combined_lh, idx_t).t().contiguous().reshape(1, h, m)
            wk = weights.conv_w.narrow(1, k, 1).reshape(1, h, 1)
            term = tap_slice * wk
            acc = term if acc is None else (acc + term)

    y = acc.transpose(1, 2).contiguous() * c_gate
    return run_quant_linear(y, weights.out_proj)
