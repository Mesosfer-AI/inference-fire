# Execute LFM3 GQA with QK RMSNorm, partial RoPE, sliding/tree masking, and per-head gating.
from __future__ import annotations

import math
from typing import Any

import fire
import numpy as np

from lfm3_infer.lfm3.apply_partial_rope import apply_partial_rope
from lfm3_infer.lfm3.run_rms_norm import run_rms_norm
from lfm3_infer.quant.run_quant_linear import run_quant_linear
from lfm3_infer.types.lfm3_types import (
    Lfm3AttentionWeights,
    Lfm3KvLayerState,
    RopeCache,
    VerifyTreeSpec,
)


def run_lfm3_attention(
    x: Any,
    weights: Lfm3AttentionWeights,
    rope: RopeCache,
    state: Lfm3KvLayerState,
    pos0: int,
    sliding_window: int,
    tree: VerifyTreeSpec | None = None,
    norm_eps: float = 1e-5,
) -> Any:
    x_dims = tuple(int(dim) for dim in x.shape)
    if len(x_dims) != 3 or x_dims[1] == 0:
        raise ValueError(f"run_lfm3_attention: expected [B, T>=1, H], got {x_dims}")
    if weights.is_sliding and int(sliding_window) <= 0:
        raise ValueError(
            f"run_lfm3_attention: sliding_window must be > 0 for sliding attention, got {sliding_window}"
        )
    b, t, _ = x_dims
    q_norm_dims = tuple(int(dim) for dim in weights.q_norm.shape)
    if len(q_norm_dims) != 1 or q_norm_dims[0] <= 0:
        raise ValueError(f"run_lfm3_attention: expected 1D non-empty q_norm, got {q_norm_dims}")
    head_dim = q_norm_dims[0]
    if tuple(int(dim) for dim in weights.k_norm.shape) != (head_dim,):
        raise ValueError(
            f"run_lfm3_attention: k_norm shape {tuple(weights.k_norm.shape)} != {(head_dim,)}"
        )

    q_out = int(weights.q_proj.out_features)
    k_out = int(weights.k_proj.out_features)
    if q_out <= 0 or k_out <= 0 or q_out % head_dim != 0 or k_out % head_dim != 0:
        raise ValueError(
            f"run_lfm3_attention: q_out={q_out} or k_out={k_out} not divisible by head_dim={head_dim}"
        )
    n_heads = q_out // head_dim
    n_kv_heads = k_out // head_dim
    if n_heads % n_kv_heads != 0:
        raise ValueError(
            f"run_lfm3_attention: n_heads={n_heads} not divisible by n_kv_heads={n_kv_heads}"
        )
    n_rep = n_heads // n_kv_heads

    if tree is not None:
        if len(tree.depths) != t or len(tree.anc_masks) != t:
            raise ValueError(
                f"run_lfm3_attention: tree metadata len mismatch for T={t} "
                f"(depths={len(tree.depths)}, anc_masks={len(tree.anc_masks)})"
            )
        if t > 32:
            raise ValueError(
                f"run_lfm3_attention: tree width {t} exceeds 32-bit ancestor mask capacity"
            )

    eps = float(norm_eps)
    q_proj = run_quant_linear(x, weights.q_proj).reshape(b, t, n_heads, head_dim)
    q = run_rms_norm(q_proj, weights.q_norm, eps=eps)
    k_proj = run_quant_linear(x, weights.k_proj).reshape(b, t, n_kv_heads, head_dim)
    k = run_rms_norm(k_proj, weights.k_norm, eps=eps)
    v = run_quant_linear(x, weights.v_proj).reshape(b, t, n_kv_heads, head_dim)
    gate = fire.sigmoid(run_quant_linear(x, weights.gate_proj)).reshape(b, t, n_heads, 1)

    if tree is not None:
        positions = [pos0 + int(d) for d in tree.depths]
    else:
        positions = list(range(pos0, pos0 + t))
    q = apply_partial_rope(q, rope, positions)
    k = apply_partial_rope(k, rope, positions)

    q_bhtd = q.transpose(1, 2).contiguous()
    k_bhtd = k.transpose(1, 2).contiguous()
    v_bhtd = v.transpose(1, 2).contiguous()

    if pos0 == 0:
        k_all = k_bhtd
        v_all = v_bhtd
    else:
        if state.k_cache is None or state.v_cache is None:
            raise ValueError(f"run_lfm3_attention: missing KV cache for pos0={pos0}")
        if int(state.k_cache.shape[2]) < pos0 or int(state.v_cache.shape[2]) < pos0:
            raise ValueError(
                f"run_lfm3_attention: cached KV len {state.k_cache.shape[2]} < pos0={pos0}"
            )
        k_prev = state.k_cache.narrow(2, 0, pos0)
        v_prev = state.v_cache.narrow(2, 0, pos0)
        k_all = fire.cat([k_prev, k_bhtd], dim=2)
        v_all = fire.cat([v_prev, v_bhtd], dim=2)

    l_total = pos0 + t
    state.k_cache = k_all
    state.v_cache = v_all
    state.seq_len = l_total

    if n_rep == 1:
        k_rep = k_all
        v_rep = v_all
    else:
        k_rep = (
            k_all.unsqueeze(2)
            .expand(b, n_kv_heads, n_rep, l_total, head_dim)
            .contiguous()
            .reshape(b, n_heads, l_total, head_dim)
        )
        v_rep = (
            v_all.unsqueeze(2)
            .expand(b, n_kv_heads, n_rep, l_total, head_dim)
            .contiguous()
            .reshape(b, n_heads, l_total, head_dim)
        )

    bh = b * n_heads
    scale = 1.0 / math.sqrt(float(head_dim))
    k_t_3d = k_rep.transpose(2, 3).contiguous().reshape(bh, head_dim, l_total)
    scores = (
        q_bhtd.reshape(bh, t, head_dim)
        .matmul(k_t_3d)
        .reshape(b, n_heads, t, l_total)
        * scale
    )

    is_sliding = bool(weights.is_sliding)
    win = int(sliding_window)
    mask_np = np.full((1, 1, t, l_total), -1.0e9, dtype=np.float32)
    for m, qpos in enumerate(positions):
        if pos0 > 0:
            s0 = max(0, qpos - win + 1) if is_sliding else 0
            if s0 < pos0:
                mask_np[0, 0, m, s0:pos0] = 0.0
        if tree is not None:
            anc = int(tree.anc_masks[m])
            for j, depth in enumerate(tree.depths):
                kpos = pos0 + int(depth)
                if ((anc >> j) & 1) != 0 and ((not is_sliding) or (kpos + win > qpos)):
                    mask_np[0, 0, m, pos0 + j] = 0.0
        else:
            for j in range(m + 1):
                kpos = pos0 + j
                if (not is_sliding) or (kpos + win > qpos):
                    mask_np[0, 0, m, pos0 + j] = 0.0

    mask_t = fire.from_bytes(mask_np.tobytes(), (1, 1, t, l_total), dtype=fire.float32, device=str(x.device))
    attn_probs = fire.softmax(scores + mask_t, dim=-1)
    attn_out = (
        attn_probs.reshape(bh, t, l_total)
        .matmul(v_rep.reshape(bh, l_total, head_dim))
        .reshape(b, n_heads, t, head_dim)
        .transpose(1, 2)
        .contiguous()
    )
    gated = (attn_out * gate).reshape(b, t, n_heads * head_dim)
    return run_quant_linear(gated, weights.o_proj)
