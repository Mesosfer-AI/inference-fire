# Load an LFM3 target model from mmap GGUF onto stage devices with chunked FP16 embeddings.
from __future__ import annotations

import math
from typing import Any

import fire
import numpy as np

from lfm3_infer.gguf.load_gguf_tensor_raw import load_gguf_tensor_raw
from lfm3_infer.lfm3.build_zero_tail_rope import build_zero_tail_rope
from lfm3_infer.quant.dequant_q6_k_f32 import dequant_q6_k_f32
from lfm3_infer.quant.repack_q4_0_to_fire_int4 import repack_q4_0_to_fire_int4
from lfm3_infer.types.device_types import PipelineStage
from lfm3_infer.types.gguf_types import GgufFile, Lfm3Config
from lfm3_infer.types.lfm3_types import (
    Lfm3AttentionWeights,
    Lfm3LayerWeights,
    Lfm3Model,
    Lfm3ShortConvWeights,
)
from lfm3_infer.types.quant_types import QuantLinearWeight


def load_lfm3_model(
    gguf: GgufFile,
    config: Lfm3Config,
    stages: list[PipelineStage],
    max_seq_len: int = 4096,
    tap_layers: list[int] | None = None,
) -> Lfm3Model:
    if not stages:
        raise ValueError("load_lfm3_model: stages cannot be empty")
    if len(config.layer_types) != config.num_hidden_layers:
        raise ValueError(
            f"load_lfm3_model: layer_types len {len(config.layer_types)} "
            f"does not match num_hidden_layers {config.num_hidden_layers}"
        )
    if max_seq_len <= 0:
        raise ValueError(f"load_lfm3_model: max_seq_len must be > 0, got {max_seq_len}")
    if config.head_dim <= 0 or config.head_dim % 2 != 0:
        raise ValueError(f"load_lfm3_model: head_dim ({config.head_dim}) must be positive even")
    if not math.isfinite(config.full_partial_rotary_factor) or not (
        0.0 <= config.full_partial_rotary_factor <= 1.0
    ):
        raise ValueError(
            f"load_lfm3_model: invalid full_partial_rotary_factor {config.full_partial_rotary_factor}"
        )

    resolved_taps = [] if tap_layers is None else [int(i) for i in tap_layers]
    for tap in resolved_taps:
        if tap < 0 or tap >= config.num_hidden_layers:
            raise ValueError(
                f"load_lfm3_model: tap layer {tap} out of bounds for {config.num_hidden_layers} layers"
            )

    embed_device = str(stages[0].device)
    final_device = str(stages[-1].device)
    vocab = int(config.vocab_size)
    hidden = int(config.hidden_size)
    inter = int(config.intermediate_size)
    q_dim = int(config.num_attention_heads) * int(config.head_dim)
    kv_dim = int(config.num_key_value_heads) * int(config.head_dim)
    conv_in_dim = hidden * 3

    embd_raw, embd_info = load_gguf_tensor_raw(gguf, "token_embd.weight")
    if embd_info.dims != [vocab, hidden]:
        raise ValueError(
            f"load_lfm3_model: token_embd.weight shape {embd_info.dims} != {[vocab, hidden]}"
        )
    if embd_info.ggml_type == 14:
        if hidden % 256 != 0:
            raise ValueError(f"load_lfm3_model: Q6_K hidden_size {hidden} not divisible by 256")
        row_bytes = (hidden // 256) * 210
        emb_f16 = np.empty((vocab, hidden), dtype=np.dtype("<f2"))
        for r0 in range(0, vocab, 4096):
            r1 = min(r0 + 4096, vocab)
            chunk_f32 = dequant_q6_k_f32(embd_raw[r0 * row_bytes : r1 * row_bytes], r1 - r0, hidden)
            emb_f16[r0:r1] = chunk_f32.astype(np.dtype("<f2"))
        token_embd = fire.from_numpy(emb_f16)
        if final_device.strip().lower() != "cpu":
            token_embd = token_embd.to(device=final_device)
    elif embd_info.ggml_type == 0:
        src_f32 = np.frombuffer(embd_raw, dtype=np.dtype("<f4")).reshape(vocab, hidden)
        emb_f16 = np.empty((vocab, hidden), dtype=np.dtype("<f2"))
        for r0 in range(0, vocab, 4096):
            r1 = min(r0 + 4096, vocab)
            emb_f16[r0:r1] = src_f32[r0:r1].astype(np.dtype("<f2"))
        token_embd = fire.from_numpy(emb_f16)
        if final_device.strip().lower() != "cpu":
            token_embd = token_embd.to(device=final_device)
    elif embd_info.ggml_type == 1:
        token_embd = fire.from_bytes(embd_raw, (vocab, hidden), dtype=fire.float16, device=final_device)
    else:
        raise ValueError(f"load_lfm3_model: unsupported token_embd.weight ggml_type {embd_info.ggml_type}")

    out_norm_raw, out_norm_info = load_gguf_tensor_raw(gguf, "output_norm.weight")
    if out_norm_info.dims != [hidden] or out_norm_info.ggml_type != 0:
        raise ValueError(
            f"load_lfm3_model: output_norm.weight expected F32 {[hidden]}, "
            f"got type={out_norm_info.ggml_type} dims={out_norm_info.dims}"
        )
    output_norm = fire.from_bytes(out_norm_raw, (hidden,), dtype=fire.float32, device=final_device)

    full_rot_pairs = int(round(config.full_partial_rotary_factor * config.head_dim)) // 2
    full_rope = build_zero_tail_rope(
        max_seq_len, config.head_dim, full_rot_pairs, config.full_rope_theta, embed_device
    )
    sliding_rope = build_zero_tail_rope(
        max_seq_len, config.head_dim, config.head_dim // 2, config.sliding_rope_theta, embed_device
    )

    stage_by_layer: dict[int, str] = {}
    for stage in stages:
        for idx in range(stage.layer_start, stage.layer_end):
            stage_by_layer[idx] = str(stage.device)

    layers: list[Lfm3LayerWeights] = []
    for i, layer_type in enumerate(config.layer_types):
        layer_dev = stage_by_layer.get(i)
        if layer_dev is None:
            raise ValueError(f"load_lfm3_model: no pipeline stage covers layer {i}")

        f32_specs: list[tuple[str, str, list[int]]] = [
            ("op_norm", f"blk.{i}.attn_norm.weight", [hidden]),
            ("post_op_norm", f"blk.{i}.post_attention_norm.weight", [hidden]),
            ("ffn_norm", f"blk.{i}.ffn_norm.weight", [hidden]),
            ("post_ffn_norm", f"blk.{i}.post_ffw_norm.weight", [hidden]),
        ]
        lin_specs: list[tuple[str, str, int, int]] = [
            ("w1", f"blk.{i}.ffn_gate.weight", inter, hidden),
            ("w3", f"blk.{i}.ffn_up.weight", inter, hidden),
            ("w2", f"blk.{i}.ffn_down.weight", hidden, inter),
        ]
        if layer_type == "conv":
            f32_specs.append(("conv_w", f"blk.{i}.shortconv.conv.weight", [hidden, int(config.conv_l_cache)]))
            lin_specs.extend([
                ("in_proj", f"blk.{i}.shortconv.in_proj.weight", conv_in_dim, hidden),
                ("out_proj", f"blk.{i}.shortconv.out_proj.weight", hidden, hidden),
            ])
        elif layer_type in ("full_attention", "sliding_attention"):
            f32_specs.extend([
                ("q_norm", f"blk.{i}.attn_q_norm.weight", [int(config.head_dim)]),
                ("k_norm", f"blk.{i}.attn_k_norm.weight", [int(config.head_dim)]),
            ])
            lin_specs.extend([
                ("q_proj", f"blk.{i}.attn_q.weight", q_dim, hidden),
                ("k_proj", f"blk.{i}.attn_k.weight", kv_dim, hidden),
                ("v_proj", f"blk.{i}.attn_v.weight", kv_dim, hidden),
                ("gate_proj", f"blk.{i}.attn_gate.weight", int(config.num_attention_heads), hidden),
                ("o_proj", f"blk.{i}.attn_output.weight", hidden, q_dim),
            ])
        else:
            raise ValueError(f"load_lfm3_model: unsupported layer_type '{layer_type}' at layer {i}")

        f32_tensors: dict[str, Any] = {}
        for key, tname, expected in f32_specs:
            raw, info = load_gguf_tensor_raw(gguf, tname)
            if info.dims != expected or info.ggml_type != 0:
                raise ValueError(
                    f"load_lfm3_model: tensor '{tname}' expected F32 {expected}, "
                    f"got type={info.ggml_type} dims={info.dims}"
                )
            f32_tensors[key] = fire.from_bytes(raw, tuple(expected), dtype=fire.float32, device=layer_dev)

        lin_weights: dict[str, QuantLinearWeight] = {}
        for key, tname, out_f, in_f in lin_specs:
            raw, info = load_gguf_tensor_raw(gguf, tname)
            if info.dims != [out_f, in_f]:
                raise ValueError(
                    f"load_lfm3_model: tensor '{tname}' shape {info.dims} != {[out_f, in_f]}"
                )
            if info.ggml_type == 2:
                lin_weights[key] = repack_q4_0_to_fire_int4(raw, out_f, in_f, device=layer_dev)
            elif info.ggml_type == 0:
                w_t = fire.from_bytes(raw, (out_f, in_f), dtype=fire.float32, device=layer_dev)
                lin_weights[key] = QuantLinearWeight(
                    kind="dense_f32", weight=w_t, out_features=out_f, in_features=in_f, group_size=32
                )
            else:
                raise ValueError(
                    f"load_lfm3_model: tensor '{tname}' has unsupported linear ggml_type {info.ggml_type}"
                )

        operator: Lfm3ShortConvWeights | Lfm3AttentionWeights
        if layer_type == "conv":
            operator = Lfm3ShortConvWeights(
                in_proj=lin_weights["in_proj"],
                conv_w=f32_tensors["conv_w"],
                out_proj=lin_weights["out_proj"],
            )
        else:
            operator = Lfm3AttentionWeights(
                q_proj=lin_weights["q_proj"],
                k_proj=lin_weights["k_proj"],
                v_proj=lin_weights["v_proj"],
                gate_proj=lin_weights["gate_proj"],
                o_proj=lin_weights["o_proj"],
                q_norm=f32_tensors["q_norm"],
                k_norm=f32_tensors["k_norm"],
                is_sliding=(layer_type == "sliding_attention"),
            )

        layers.append(
            Lfm3LayerWeights(
                layer_idx=i,
                device=layer_dev,
                op_norm=f32_tensors["op_norm"],
                post_op_norm=f32_tensors["post_op_norm"],
                ffn_norm=f32_tensors["ffn_norm"],
                post_ffn_norm=f32_tensors["post_ffn_norm"],
                operator=operator,
                w1=lin_weights["w1"],
                w3=lin_weights["w3"],
                w2=lin_weights["w2"],
            )
        )

    return Lfm3Model(
        config=config,
        stages=stages,
        embed_device=embed_device,
        final_device=final_device,
        token_embd=token_embd,
        output_norm=output_norm,
        layers=layers,
        full_rope=full_rope,
        sliding_rope=sliding_rope,
        tap_layers=resolved_taps,
    )
