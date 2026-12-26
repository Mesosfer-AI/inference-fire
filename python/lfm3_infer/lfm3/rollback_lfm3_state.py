# Commit an accepted speculative verification path into KV caches and ShortConv ring states.
from __future__ import annotations

from typing import Any

import fire

from lfm3_infer.types.lfm3_types import (
    Lfm3AttentionWeights,
    Lfm3KvLayerState,
    Lfm3Model,
    Lfm3ShortConvLayerState,
    Lfm3ShortConvWeights,
    Lfm3State,
)


def rollback_lfm3_state(
    model: Lfm3Model,
    state: Lfm3State,
    pos0: int,
    accepted_path: list[int],
) -> None:
    if pos0 != state.seq_len:
        raise ValueError(
            f"rollback_lfm3_state: pos0={pos0} does not match state.seq_len={state.seq_len}"
        )
    if pos0 < 0:
        raise ValueError(f"rollback_lfm3_state: pos0 must be >= 0, got {pos0}")
    kept = len(accepted_path)
    if kept == 0:
        raise ValueError("rollback_lfm3_state: accepted_path cannot be empty")

    path_vals: list[int] = []
    for r in accepted_path:
        r_int = int(r)
        if r_int < 0:
            raise IndexError(f"rollback_lfm3_state: accepted index {r_int} must be >= 0")
        path_vals.append(r_int)
    slots = [pos0 + r_int for r_int in path_vals]

    kv_plans: list[tuple[Lfm3KvLayerState, tuple[int, int, int, int]]] = []
    conv_plans: list[tuple[Lfm3ShortConvLayerState, tuple[int, int, int], int]] = []
    for layer in model.layers:
        if isinstance(layer.operator, Lfm3AttentionWeights):
            kv = (
                state.kv_layers[layer.layer_idx]
                if 0 <= layer.layer_idx < len(state.kv_layers)
                else None
            )
            if kv is None or kv.k_cache is None or kv.v_cache is None:
                raise ValueError(f"rollback_lfm3_state: missing KV cache for layer {layer.layer_idx}")
            k_dims = tuple(int(dim) for dim in kv.k_cache.shape)
            v_dims = tuple(int(dim) for dim in kv.v_cache.shape)
            if len(k_dims) != 4 or v_dims != k_dims or kv.seq_len != k_dims[2]:
                raise ValueError(
                    f"rollback_lfm3_state: invalid KV cache shapes {k_dims} vs {v_dims} "
                    f"(seq_len={kv.seq_len})"
                )
            l_cur = k_dims[2]
            if pos0 > l_cur:
                raise IndexError(f"rollback_lfm3_state: pos0={pos0} exceeds KV cache len {l_cur}")
            for slot in slots:
                if slot >= l_cur:
                    raise IndexError(
                        f"rollback_lfm3_state: KV slot {slot} out of bounds for len {l_cur}"
                    )
            kv_plans.append((kv, (k_dims[0], k_dims[1], l_cur, k_dims[3])))
        elif isinstance(layer.operator, Lfm3ShortConvWeights):
            conv = (
                state.conv_layers[layer.layer_idx]
                if 0 <= layer.layer_idx < len(state.conv_layers)
                else None
            )
            if conv is None or conv.pending_gated is None:
                raise ValueError(
                    f"rollback_lfm3_state: missing ShortConv pending_gated for layer {layer.layer_idx}"
                )
            p_dims = tuple(int(dim) for dim in conv.pending_gated.shape)
            r_dims = tuple(int(dim) for dim in conv.ring_state.shape)
            if len(p_dims) != 3 or len(r_dims) != 3 or p_dims[:2] != r_dims[:2]:
                raise ValueError(
                    f"rollback_lfm3_state: pending_gated {p_dims} incompatible with ring_state {r_dims}"
                )
            m = p_dims[2]
            for r_int in path_vals:
                if r_int >= m:
                    raise IndexError(
                        f"rollback_lfm3_state: accepted index {r_int} out of bounds for tree len {m}"
                    )
            conv_plans.append((conv, (p_dims[0], p_dims[1], m), r_dims[2]))
        else:
            raise TypeError(
                f"rollback_lfm3_state: unsupported operator type {type(layer.operator).__name__}"
            )

    kv_updates: list[tuple[Lfm3KvLayerState, Any, Any]] = []
    for kv, (b, n_kv, l_cur, d) in kv_plans:
        slot_idx = fire.tensor(slots, dtype=fire.int64, device=str(kv.k_cache.device))
        flat_feat = b * n_kv * d
        k_flat = kv.k_cache.permute(2, 0, 1, 3).contiguous().reshape(l_cur, flat_feat)
        v_flat = kv.v_cache.permute(2, 0, 1, 3).contiguous().reshape(l_cur, flat_feat)
        k_acc = (
            fire.embedding(k_flat, slot_idx)
            .reshape(kept, b, n_kv, d)
            .permute(1, 2, 0, 3)
            .contiguous()
        )
        v_acc = (
            fire.embedding(v_flat, slot_idx)
            .reshape(kept, b, n_kv, d)
            .permute(1, 2, 0, 3)
            .contiguous()
        )
        if pos0 > 0:
            new_k = fire.cat([kv.k_cache.narrow(2, 0, pos0), k_acc], dim=2)
            new_v = fire.cat([kv.v_cache.narrow(2, 0, pos0), v_acc], dim=2)
        else:
            new_k = k_acc
            new_v = v_acc
        kv_updates.append((kv, new_k, new_v))

    conv_updates: list[tuple[Lfm3ShortConvLayerState, Any | None]] = []
    for conv, (b, h, m), state_len in conv_plans:
        pending = conv.pending_gated
        if state_len > 0:
            path_idx = fire.tensor(path_vals, dtype=fire.int64, device=str(pending.device))
            p_flat = pending.permute(2, 0, 1).contiguous().reshape(m, b * h)
            accepted_gated = (
                fire.embedding(p_flat, path_idx).reshape(kept, b, h).permute(1, 2, 0).contiguous()
            )
            joined = fire.cat([conv.ring_state, accepted_gated], dim=2)
            new_ring: Any | None = joined.narrow(2, kept, state_len).contiguous()
        else:
            new_ring = None
        conv_updates.append((conv, new_ring))

    new_seq_len = pos0 + kept
    for kv, new_k, new_v in kv_updates:
        kv.k_cache = new_k
        kv.v_cache = new_v
        kv.seq_len = new_seq_len
    for conv, new_ring in conv_updates:
        conv.pending_gated = None
        if new_ring is not None:
            conv.ring_state = new_ring
    state.seq_len = new_seq_len
