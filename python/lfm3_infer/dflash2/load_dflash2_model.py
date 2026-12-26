# Load a DFlash2 GGUF drafter onto the target device with NeoX-to-interleaved RoPE unpermutation.
from __future__ import annotations

import math
from typing import Any

import fire

from lfm3_infer.dflash2.unpermute_neox_rope_rows import unpermute_neox_rope_rows
from lfm3_infer.gguf.load_gguf_tensor_raw import load_gguf_tensor_raw
from lfm3_infer.gguf.open_gguf_mmap import open_gguf_mmap
from lfm3_infer.quant.repack_q4_0_to_fire_int4 import repack_q4_0_to_fire_int4
from lfm3_infer.quant.unpack_q8_0_to_fire_int8 import unpack_q8_0_to_fire_int8
from lfm3_infer.types.dflash2_types import (
    DFlash2Config,
    DFlash2LayerWeights,
    DFlash2Model,
)
from lfm3_infer.types.quant_types import Q8Codebook, QuantLinearWeight


def load_dflash2_model(dflash_gguf_path: str, device: Any) -> DFlash2Model:
    gguf = open_gguf_mmap(dflash_gguf_path)
    active_view: memoryview | None = None
    try:
        meta = gguf.metadata
        arch = meta.get("general.architecture")
        if arch != "dflash":
            raise ValueError(
                f"load_dflash2_model: expected general.architecture == 'dflash', got {arch!r}"
            )

        int_specs: list[tuple[str, int | None]] = [
            ("dflash.embedding_length", None),
            ("dflash.feed_forward_length", None),
            ("dflash.block_count", None),
            ("dflash.attention.head_count", None),
            ("dflash.attention.head_count_kv", None),
            ("dflash.attention.key_length", None),
            ("dflash.block_size", None),
            ("dflash.conv_kernel_size", 2),
            ("dflash.conv_group_size", 16),
            ("dflash.selector_rank", 256),
            ("dflash.selector_top_k", 16),
            ("tokenizer.ggml.mask_token_id", 124893),
        ]
        ints: dict[str, int] = {}
        for key, default in int_specs:
            val = meta.get(key, default)
            if val is None or isinstance(val, bool) or not isinstance(val, int) or val < 0:
                raise ValueError(
                    f"load_dflash2_model: expected non-negative integer for '{key}', got {val!r}"
                )
            ints[key] = int(val)

        float_specs: list[tuple[str, float]] = [
            ("dflash.rope.freq_base", 1_000_000.0),
            ("dflash.attention.layer_norm_rms_epsilon", 1e-5),
        ]
        floats: dict[str, float] = {}
        for key, default in float_specs:
            val = meta.get(key, default)
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise ValueError(
                    f"load_dflash2_model: expected numeric value for '{key}', got {val!r}"
                )
            fval = float(val)
            if not math.isfinite(fval) or fval <= 0.0:
                raise ValueError(
                    f"load_dflash2_model: metadata '{key}' must be finite and > 0, got {fval}"
                )
            floats[key] = fval

        hidden_size = ints["dflash.embedding_length"]
        intermediate_size = ints["dflash.feed_forward_length"]
        num_hidden_layers = ints["dflash.block_count"]
        num_attention_heads = ints["dflash.attention.head_count"]
        num_key_value_heads = ints["dflash.attention.head_count_kv"]
        head_dim = ints["dflash.attention.key_length"]
        block_size = ints["dflash.block_size"]
        conv_kernel_size = ints["dflash.conv_kernel_size"]
        conv_group_size = ints["dflash.conv_group_size"]
        selector_rank = ints["dflash.selector_rank"]
        selector_top_k = ints["dflash.selector_top_k"]
        mask_token_id = ints["tokenizer.ggml.mask_token_id"]
        rope_theta = floats["dflash.rope.freq_base"]
        norm_eps = floats["dflash.attention.layer_norm_rms_epsilon"]

        if (
            hidden_size == 0
            or intermediate_size == 0
            or num_hidden_layers == 0
            or num_attention_heads == 0
            or num_key_value_heads == 0
            or num_attention_heads % num_key_value_heads != 0
        ):
            raise ValueError("load_dflash2_model: invalid layer or attention head counts")
        if head_dim == 0 or head_dim % 2 != 0:
            raise ValueError(
                f"load_dflash2_model: head_dim ({head_dim}) must be a positive even integer"
            )
        if block_size < 2 or block_size > 32:
            raise ValueError(f"load_dflash2_model: block_size ({block_size}) must be in 2..=32")
        if conv_kernel_size != 2:
            raise ValueError(
                f"load_dflash2_model: unsupported conv_kernel_size {conv_kernel_size} (expected 2)"
            )
        if conv_group_size == 0 or hidden_size % conv_group_size != 0:
            raise ValueError(
                f"load_dflash2_model: hidden_size ({hidden_size}) not divisible by "
                f"conv_group_size ({conv_group_size})"
            )
        if selector_rank == 0 or selector_rank % 32 != 0 or selector_top_k == 0:
            raise ValueError(
                f"load_dflash2_model: invalid selector_rank ({selector_rank}) or "
                f"selector_top_k ({selector_top_k})"
            )

        raw_targets = meta.get("dflash.target_layers")
        if not isinstance(raw_targets, list) or not raw_targets:
            raise ValueError(
                f"load_dflash2_model: expected non-empty array for dflash.target_layers, got {raw_targets!r}"
            )
        target_layer_ids: list[int] = []
        for item in raw_targets:
            if isinstance(item, bool) or not isinstance(item, int) or item < 1:
                raise ValueError(
                    f"load_dflash2_model: dflash.target_layers entries must be >= 1, got {item!r}"
                )
            target_layer_ids.append(int(item) - 1)

        dev_str = str(device)
        tap_dim = len(target_layer_ids) * hidden_size
        q_dim = num_attention_heads * head_dim
        kv_dim = num_key_value_heads * head_dim
        conv_proj_out = (hidden_size // conv_group_size) * 4

        global_q4_specs: list[tuple[str, str, int, int]] = [
            ("fc", "fc.weight", hidden_size, tap_dim),
            ("selector_hidden", "selector_hidden.weight", selector_rank, hidden_size),
        ]
        global_q4: dict[str, QuantLinearWeight] = {}
        for key, tname, out_f, in_f in global_q4_specs:
            raw, info = load_gguf_tensor_raw(gguf, tname)
            active_view = raw
            if info.dims != [out_f, in_f] or info.ggml_type != 2:
                raise ValueError(
                    f"load_dflash2_model: tensor '{tname}' expected Q4_0 {[out_f, in_f]}, "
                    f"got type={info.ggml_type} dims={info.dims}"
                )
            global_q4[key] = repack_q4_0_to_fire_int4(raw, out_f, in_f, device=dev_str)
            raw.release()
            active_view = None

        global_f32_specs: list[tuple[str, str, list[int]]] = [
            ("hidden_norm", "enc.output_norm.weight", [hidden_size]),
            ("final_norm", "output_norm.weight", [hidden_size]),
        ]
        global_f32: dict[str, Any] = {}
        for key, tname, expected in global_f32_specs:
            raw, info = load_gguf_tensor_raw(gguf, tname)
            active_view = raw
            if info.dims != expected or info.ggml_type != 0:
                raise ValueError(
                    f"load_dflash2_model: tensor '{tname}' expected F32 {expected}, "
                    f"got type={info.ggml_type} dims={info.dims}"
                )
            global_f32[key] = fire.from_bytes(raw, tuple(expected), dtype=fire.float32, device=dev_str)
            raw.release()
            active_view = None

        global_q8: dict[str, tuple[Q8Codebook, int]] = {}
        for key, tname in (
            ("selector_pred", "selector_predecessor.weight"),
            ("selector_succ", "selector_successor.weight"),
        ):
            raw, info = load_gguf_tensor_raw(gguf, tname)
            active_view = raw
            if len(info.dims) != 2 or info.dims[0] <= 0 or info.dims[1] != selector_rank or info.ggml_type != 8:
                raise ValueError(
                    f"load_dflash2_model: tensor '{tname}' expected Q8_0 [vocab>0, {selector_rank}], "
                    f"got type={info.ggml_type} dims={info.dims}"
                )
            rows = int(info.dims[0])
            global_q8[key] = (unpack_q8_0_to_fire_int8(raw, rows, selector_rank, device=dev_str), rows)
            raw.release()
            active_view = None

        selector_pred, vocab_size = global_q8["selector_pred"]
        selector_succ, succ_vocab = global_q8["selector_succ"]
        if succ_vocab != vocab_size:
            raise ValueError(
                f"load_dflash2_model: selector_successor rows {succ_vocab} != "
                f"selector_predecessor rows {vocab_size}"
            )

        layers: list[DFlash2LayerWeights] = []
        for i in range(num_hidden_layers):
            f32_specs: list[tuple[str, str, list[int], bool]] = [
                ("in_norm", f"blk.{i}.attn_norm.weight", [hidden_size], False),
                ("post_norm", f"blk.{i}.ffn_norm.weight", [hidden_size], False),
                ("q_norm", f"blk.{i}.attn_q_norm.weight", [head_dim], True),
                ("k_norm", f"blk.{i}.attn_k_norm.weight", [head_dim], True),
                ("attn_conv_base", f"blk.{i}.attn_conv_base", [2, 2, hidden_size], False),
                ("mlp_conv_base", f"blk.{i}.ffn_conv_base", [2, 2, hidden_size], False),
            ]
            f32_tensors: dict[str, Any] = {}
            for key, tname, expected, unperm in f32_specs:
                raw, info = load_gguf_tensor_raw(gguf, tname)
                active_view = raw
                if info.dims != expected or info.ggml_type != 0:
                    raise ValueError(
                        f"load_dflash2_model: tensor '{tname}' expected F32 {expected}, "
                        f"got type={info.ggml_type} dims={info.dims}"
                    )
                payload: bytes | memoryview = (
                    unpermute_neox_rope_rows(raw, 1, head_dim) if unperm else raw
                )
                f32_tensors[key] = fire.from_bytes(
                    payload, tuple(expected), dtype=fire.float32, device=dev_str
                )
                raw.release()
                active_view = None

            q4_specs: list[tuple[str, str, int, int, int | None]] = [
                ("q_proj", f"blk.{i}.attn_q.weight", q_dim, hidden_size, num_attention_heads),
                ("k_proj", f"blk.{i}.attn_k.weight", kv_dim, hidden_size, num_key_value_heads),
                ("v_proj", f"blk.{i}.attn_v.weight", kv_dim, hidden_size, None),
                ("o_proj", f"blk.{i}.attn_output.weight", hidden_size, q_dim, None),
                ("attn_conv_proj", f"blk.{i}.attn_conv_proj.weight", conv_proj_out, hidden_size, None),
                ("mlp_conv_proj", f"blk.{i}.ffn_conv_proj.weight", conv_proj_out, hidden_size, None),
                ("w1", f"blk.{i}.ffn_gate.weight", intermediate_size, hidden_size, None),
                ("w3", f"blk.{i}.ffn_up.weight", intermediate_size, hidden_size, None),
                ("w2", f"blk.{i}.ffn_down.weight", hidden_size, intermediate_size, None),
            ]
            q4_weights: dict[str, QuantLinearWeight] = {}
            for key, tname, out_f, in_f, unperm_heads in q4_specs:
                raw, info = load_gguf_tensor_raw(gguf, tname)
                active_view = raw
                if info.dims != [out_f, in_f] or info.ggml_type != 2:
                    raise ValueError(
                        f"load_dflash2_model: tensor '{tname}' expected Q4_0 {[out_f, in_f]}, "
                        f"got type={info.ggml_type} dims={info.dims}"
                    )
                buf: bytes | memoryview = (
                    unpermute_neox_rope_rows(raw, unperm_heads, head_dim)
                    if unperm_heads is not None
                    else raw
                )
                q4_weights[key] = repack_q4_0_to_fire_int4(buf, out_f, in_f, device=dev_str)
                raw.release()
                active_view = None

            layers.append(
                DFlash2LayerWeights(
                    in_norm=f32_tensors["in_norm"],
                    post_norm=f32_tensors["post_norm"],
                    q_proj=q4_weights["q_proj"],
                    k_proj=q4_weights["k_proj"],
                    v_proj=q4_weights["v_proj"],
                    o_proj=q4_weights["o_proj"],
                    q_norm=f32_tensors["q_norm"],
                    k_norm=f32_tensors["k_norm"],
                    attn_conv_proj=q4_weights["attn_conv_proj"],
                    attn_conv_base=f32_tensors["attn_conv_base"],
                    mlp_conv_proj=q4_weights["mlp_conv_proj"],
                    mlp_conv_base=f32_tensors["mlp_conv_base"],
                    w1=q4_weights["w1"],
                    w3=q4_weights["w3"],
                    w2=q4_weights["w2"],
                )
            )

        config = DFlash2Config(
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_hidden_layers=num_hidden_layers,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
            head_dim=head_dim,
            block_size=block_size,
            target_layer_ids=target_layer_ids,
            rope_theta=rope_theta,
            norm_eps=norm_eps,
            conv_kernel_size=conv_kernel_size,
            conv_group_size=conv_group_size,
            selector_rank=selector_rank,
            selector_top_k=selector_top_k,
            mask_token_id=mask_token_id,
            vocab_size=vocab_size,
        )
        return DFlash2Model(
            config=config,
            device=dev_str,
            fc=global_q4["fc"],
            hidden_norm=global_f32["hidden_norm"],
            final_norm=global_f32["final_norm"],
            layers=layers,
            selector_hidden=global_q4["selector_hidden"],
            selector_pred=selector_pred,
            selector_succ=selector_succ,
        )
    finally:
        if active_view is not None:
            active_view.release()
        if gguf.mmap is not None:
            gguf.mmap.close()
        if gguf.file_handle is not None:
            gguf.file_handle.close()
