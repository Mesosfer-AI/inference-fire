# Execute one DFlash2 drafter layer with dynamic convs, bidirectional context+block GQA, and SwiGLU.
from __future__ import annotations

import math
from typing import Any

import fire
import numpy as np

from lfm3_infer.dflash2.run_dynamic_conv2 import run_dynamic_conv2
from lfm3_infer.distributed.transfer_stage_activation import transfer_stage_activation
from lfm3_infer.lfm3.run_rms_norm import run_rms_norm
from lfm3_infer.lfm3.run_swiglu_mlp import run_swiglu_mlp
from lfm3_infer.quant.run_quant_linear import run_quant_linear
from lfm3_infer.types.dflash2_types import DFlash2Model, DFlash2State


def run_dflash2_layer(
    model: DFlash2Model,
    state: DFlash2State,
    layer_idx: int,
    h: Any,
    pos0: int,
) -> Any:
    with fire.no_grad():
        if layer_idx < 0 or layer_idx >= len(model.layers):
            raise IndexError(
                f"run_dflash2_layer: layer_idx {layer_idx} out of bounds for {len(model.layers)} layers"
            )
        if pos0 < 0:
            raise ValueError(f"run_dflash2_layer: pos0 must be >= 0, got {pos0}")
        cfg = model.config
        hidden = int(cfg.hidden_size)
        hq = int(cfg.num_attention_heads)
        hkv = int(cfg.num_key_value_heads)
        head_dim = int(cfg.head_dim)
        conv_gs = int(cfg.conv_group_size)
        if hq <= 0 or hkv <= 0 or hq % hkv != 0 or head_dim <= 0 or head_dim % 2 != 0:
            raise ValueError(
                f"run_dflash2_layer: invalid attention geometry hq={hq}, hkv={hkv}, head_dim={head_dim}"
            )
        if conv_gs <= 0 or hidden % conv_gs != 0:
            raise ValueError(
                f"run_dflash2_layer: hidden_size ({hidden}) not divisible by conv_group_size ({conv_gs})"
            )
        theta = float(cfg.rope_theta)
        if not math.isfinite(theta) or theta <= 0.0:
            raise ValueError(f"run_dflash2_layer: invalid rope_theta={theta}")
        h_dims = tuple(int(d) for d in h.shape)
        if len(h_dims) != 3 or h_dims[0] != 1 or h_dims[1] <= 0 or h_dims[2] != hidden:
            raise ValueError(
                f"run_dflash2_layer: expected h shape [1, M>=1, {hidden}], got {h_dims}"
            )

        ctx_k: Any = None
        ctx_v: Any = None
        ck_dims: tuple[int, ...] = ()
        cv_dims: tuple[int, ...] = ()
        if pos0 > 0:
            if len(state.ctx_k) != len(model.layers) or len(state.ctx_v) != len(model.layers):
                raise ValueError(
                    f"run_dflash2_layer: state cache len ({len(state.ctx_k)}, "
                    f"{len(state.ctx_v)}) != num_layers ({len(model.layers)}) for pos0={pos0}"
                )
            ctx_k = state.ctx_k[layer_idx]
            ctx_v = state.ctx_v[layer_idx]
            if ctx_k is None or ctx_v is None:
                raise ValueError(
                    f"run_dflash2_layer: missing ctx_k/ctx_v for layer {layer_idx} with pos0={pos0}"
                )
            ck_dims = tuple(int(d) for d in ctx_k.shape)
            cv_dims = tuple(int(d) for d in ctx_v.shape)
            if len(ck_dims) != 4 or len(cv_dims) != 4 or ck_dims[2] < pos0 or cv_dims[2] < pos0:
                raise ValueError(
                    f"run_dflash2_layer: ctx cache shape {ck_dims}/{cv_dims} shorter than pos0={pos0}"
                )

        m = h_dims[1]
        ng = hidden // conv_gs
        half = head_dim // 2
        n_rep = hq // hkv
        eps = float(cfg.norm_eps)
        dev_str = str(model.device)
        layer = model.layers[layer_idx]

        h_in = transfer_stage_activation(h, dev_str)
        h_in = h_in.float() if h_in.dtype != fire.float32 else h_in

        h_norm = run_rms_norm(h_in, layer.in_norm, eps=eps)
        attn_kc = run_quant_linear(h_norm, layer.attn_conv_proj).reshape(1, m, 2, 2, ng)
        x_attn = run_dynamic_conv2(h_norm, attn_kc, layer.attn_conv_base, 0, conv_gs)

        q_proj = run_quant_linear(x_attn, layer.q_proj).reshape(1, m, hq, head_dim)
        q_normed = run_rms_norm(q_proj, layer.q_norm, eps=eps)
        k_proj = run_quant_linear(x_attn, layer.k_proj).reshape(1, m, hkv, head_dim)
        k_normed = run_rms_norm(k_proj, layer.k_norm, eps=eps)
        v_blk = (
            run_quant_linear(x_attn, layer.v_proj)
            .reshape(1, m, hkv, head_dim)
            .permute(0, 2, 1, 3)
            .contiguous()
        )

        inv_freq = theta ** (-2.0 * np.arange(half, dtype=np.float64) / float(head_dim))
        angles = np.arange(pos0, pos0 + m, dtype=np.float64)[:, None] * inv_freq[None, :]
        cos_np = np.ascontiguousarray(np.cos(angles).astype(np.float32))
        sin_np = np.ascontiguousarray(np.sin(angles).astype(np.float32))
        cos_t = fire.from_bytes(cos_np.tobytes(), (m, 1, half, 1), dtype=fire.float32, device=dev_str)
        sin_t = fire.from_bytes(sin_np.tobytes(), (m, 1, half, 1), dtype=fire.float32, device=dev_str)

        q4 = q_normed.reshape(m, hq, half, 2)
        q0 = q4.narrow(3, 0, 1)
        q1 = q4.narrow(3, 1, 1)
        q_rot = (
            fire.cat([q0 * cos_t - q1 * sin_t, q1 * cos_t + q0 * sin_t], dim=3)
            .reshape(1, m, hq, head_dim)
            .permute(0, 2, 1, 3)
            .contiguous()
        )

        k4 = k_normed.reshape(m, hkv, half, 2)
        k0 = k4.narrow(3, 0, 1)
        k1 = k4.narrow(3, 1, 1)
        k_rot = (
            fire.cat([k0 * cos_t - k1 * sin_t, k1 * cos_t + k0 * sin_t], dim=3)
            .reshape(1, m, hkv, head_dim)
            .permute(0, 2, 1, 3)
            .contiguous()
        )

        if pos0 > 0:
            ck_slice = ctx_k.narrow(2, 0, pos0) if ck_dims[2] > pos0 else ctx_k
            cv_slice = ctx_v.narrow(2, 0, pos0) if cv_dims[2] > pos0 else ctx_v
            k_all = fire.cat([ck_slice, k_rot], dim=2)
            v_all = fire.cat([cv_slice, v_blk], dim=2)
            total_k = pos0 + m
        else:
            k_all = k_rot
            v_all = v_blk
            total_k = m

        if n_rep == 1:
            k_rep = k_all
            v_rep = v_all
        else:
            k_rep = (
                k_all.reshape(hkv, 1, total_k, head_dim)
                .expand(hkv, n_rep, total_k, head_dim)
                .contiguous()
                .reshape(1, hq, total_k, head_dim)
            )
            v_rep = (
                v_all.reshape(hkv, 1, total_k, head_dim)
                .expand(hkv, n_rep, total_k, head_dim)
                .contiguous()
                .reshape(1, hq, total_k, head_dim)
            )

        scale = 1.0 / math.sqrt(float(head_dim))
        scores = (
            q_rot.reshape(hq, m, head_dim)
            .matmul(k_rep.reshape(hq, total_k, head_dim).transpose(1, 2).contiguous())
            * scale
        )
        probs = fire.softmax(scores, dim=-1)
        attn_out = (
            probs.matmul(v_rep.reshape(hq, total_k, head_dim))
            .reshape(1, hq, m, head_dim)
            .permute(0, 2, 1, 3)
            .contiguous()
            .reshape(1, m, hq * head_dim)
        )
        o_out = run_quant_linear(attn_out, layer.o_proj)
        h1 = h_in + run_dynamic_conv2(o_out, attn_kc, layer.attn_conv_base, 1, conv_gs)

        h1_norm = run_rms_norm(h1, layer.post_norm, eps=eps)
        mlp_kc = run_quant_linear(h1_norm, layer.mlp_conv_proj).reshape(1, m, 2, 2, ng)
        x_mlp = run_dynamic_conv2(h1_norm, mlp_kc, layer.mlp_conv_base, 0, conv_gs)
        mlp_out = run_swiglu_mlp(x_mlp, layer.w1, layer.w3, layer.w2)
        return h1 + run_dynamic_conv2(mlp_out, mlp_kc, layer.mlp_conv_base, 1, conv_gs)
