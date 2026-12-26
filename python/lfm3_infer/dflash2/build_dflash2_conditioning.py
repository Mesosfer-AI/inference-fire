# Project tapped target hidden states into per-layer interleaved-RoPE DFlash2 context KV caches.
from __future__ import annotations

import math
from typing import Any

import fire
import numpy as np

from lfm3_infer.distributed.transfer_stage_activation import transfer_stage_activation
from lfm3_infer.lfm3.run_rms_norm import run_rms_norm
from lfm3_infer.quant.run_quant_linear import run_quant_linear
from lfm3_infer.types.dflash2_types import DFlash2Model, DFlash2State


def build_dflash2_conditioning(
    model: DFlash2Model,
    state: DFlash2State,
    tapped_hidden: Any,
) -> None:
    with fire.no_grad():
        cfg = model.config
        num_layers = len(model.layers)
        hidden = int(cfg.hidden_size)
        n_kv = int(cfg.num_key_value_heads)
        head_dim = int(cfg.head_dim)
        if n_kv <= 0 or head_dim <= 0 or head_dim % 2 != 0:
            raise ValueError(
                f"build_dflash2_conditioning: invalid n_kv={n_kv} or head_dim={head_dim}"
            )
        theta = float(cfg.rope_theta)
        if not math.isfinite(theta) or theta <= 0.0:
            raise ValueError(f"build_dflash2_conditioning: invalid rope_theta={theta}")
        tap_dim = len(cfg.target_layer_ids) * hidden
        dims = tuple(int(d) for d in tapped_hidden.shape)
        if len(dims) != 3 or dims[0] != 1 or dims[2] != tap_dim:
            raise ValueError(
                f"build_dflash2_conditioning: expected [1, T, {tap_dim}], got {dims}"
            )

        pos0 = int(state.ctx_len)
        if pos0 < 0:
            raise ValueError(f"build_dflash2_conditioning: state.ctx_len must be >= 0, got {pos0}")

        state_empty = len(state.ctx_k) == 0 and len(state.ctx_v) == 0
        if state_empty:
            if pos0 > 0:
                raise ValueError(
                    f"build_dflash2_conditioning: empty ctx_k/ctx_v with ctx_len={pos0}"
                )
            state.ctx_k = [None] * num_layers
            state.ctx_v = [None] * num_layers
        elif len(state.ctx_k) != num_layers or len(state.ctx_v) != num_layers:
            raise ValueError(
                f"build_dflash2_conditioning: state cache len ({len(state.ctx_k)}, "
                f"{len(state.ctx_v)}) != num_layers ({num_layers})"
            )

        if pos0 > 0:
            for layer_idx in range(num_layers):
                prev_k = state.ctx_k[layer_idx]
                prev_v = state.ctx_v[layer_idx]
                if prev_k is None or prev_v is None:
                    raise ValueError(
                        f"build_dflash2_conditioning: missing ctx_k/ctx_v for layer {layer_idx} "
                        f"with ctx_len={pos0}"
                    )
                pk_dims = tuple(int(d) for d in prev_k.shape)
                pv_dims = tuple(int(d) for d in prev_v.shape)
                if len(pk_dims) != 4 or pk_dims[2] < pos0:
                    raise ValueError(
                        f"build_dflash2_conditioning: ctx_k[{layer_idx}] shape {pk_dims} "
                        f"shorter than pos0={pos0}"
                    )
                if len(pv_dims) != 4 or pv_dims[2] < pos0:
                    raise ValueError(
                        f"build_dflash2_conditioning: ctx_v[{layer_idx}] shape {pv_dims} "
                        f"shorter than pos0={pos0}"
                    )

        t_new = dims[1]
        if t_new == 0:
            return

        dev_str = str(model.device)
        tapped_dev = transfer_stage_activation(tapped_hidden, dev_str)
        tapped_f32 = tapped_dev.float() if tapped_dev.dtype != fire.float32 else tapped_dev
        eps = float(cfg.norm_eps)
        ctx_h = run_rms_norm(run_quant_linear(tapped_f32, model.fc), model.hidden_norm, eps=eps)

        half = head_dim // 2
        inv_freq = theta ** (-2.0 * np.arange(half, dtype=np.float64) / float(head_dim))
        angles = np.arange(pos0, pos0 + t_new, dtype=np.float64)[:, None] * inv_freq[None, :]
        cos_np = np.ascontiguousarray(np.cos(angles).astype(np.float32))
        sin_np = np.ascontiguousarray(np.sin(angles).astype(np.float32))
        cos_t = fire.from_bytes(cos_np.tobytes(), (t_new, 1, half, 1), dtype=fire.float32, device=dev_str)
        sin_t = fire.from_bytes(sin_np.tobytes(), (t_new, 1, half, 1), dtype=fire.float32, device=dev_str)

        staged_k: list[Any] = []
        staged_v: list[Any] = []
        for layer_idx, layer in enumerate(model.layers):
            k_proj = run_quant_linear(ctx_h, layer.k_proj).reshape(1, t_new, n_kv, head_dim)
            k_normed = run_rms_norm(k_proj, layer.k_norm, eps=eps)
            k4 = k_normed.reshape(t_new, n_kv, half, 2)
            k0 = k4.narrow(3, 0, 1)
            k1 = k4.narrow(3, 1, 1)
            rk0 = k0 * cos_t - k1 * sin_t
            rk1 = k1 * cos_t + k0 * sin_t
            k_rot = (
                fire.cat([rk0, rk1], dim=3)
                .reshape(1, t_new, n_kv, head_dim)
                .permute(0, 2, 1, 3)
                .contiguous()
            )
            v_rot = (
                run_quant_linear(ctx_h, layer.v_proj)
                .reshape(1, t_new, n_kv, head_dim)
                .permute(0, 2, 1, 3)
                .contiguous()
            )

            if pos0 > 0:
                prev_k = state.ctx_k[layer_idx]
                prev_v = state.ctx_v[layer_idx]
                pk_dims = tuple(int(d) for d in prev_k.shape)
                pv_dims = tuple(int(d) for d in prev_v.shape)
                prev_k_slice = prev_k.narrow(2, 0, pos0) if pk_dims[2] > pos0 else prev_k
                prev_v_slice = prev_v.narrow(2, 0, pos0) if pv_dims[2] > pos0 else prev_v
                next_k = fire.cat([prev_k_slice, k_rot], dim=2)
                next_v = fire.cat([prev_v_slice, v_rot], dim=2)
            else:
                next_k = k_rot
                next_v = v_rot

            staged_k.append(next_k)
            staged_v.append(next_v)

        state.ctx_k = staged_k
        state.ctx_v = staged_v
        state.ctx_len = pos0 + t_new
