# Verify DFlash2 RoPE unpermutation, GGUF loading, dynamic conv2, speculative rollback identity, and iGPU zero-fallback.
from __future__ import annotations

import struct
import tempfile
from pathlib import Path

import fire
import numpy as np

from lfm3_infer.device import detect_available_devices, query_memory_stats, synchronize_device
from lfm3_infer.dflash2 import (
    build_dflash2_conditioning,
    load_dflash2_model,
    propose_draft_block,
    run_dflash2_layer,
    run_dynamic_conv2,
    select_draft_candidates,
    unpermute_neox_rope_rows,
    verify_draft_tokens,
)
from lfm3_infer.distributed import partition_layer_stages, transfer_stage_activation
from lfm3_infer.lfm3 import build_zero_tail_rope, forward_lfm3_target, init_lfm3_state
from lfm3_infer.quant import repack_q4_0_to_fire_int4
from lfm3_infer.types import (
    DFlash2State,
    DraftProposal,
    Lfm3AttentionWeights,
    Lfm3Config,
    Lfm3LayerWeights,
    Lfm3Model,
    Lfm3ShortConvWeights,
    VerifyTreeSpec,
)


def test_dflash2_rollback_identity() -> None:
    neox_1d = struct.pack("<8f", 10.0, 20.0, 30.0, 40.0, 11.0, 21.0, 31.0, 41.0)
    expected_1d = struct.pack("<8f", 10.0, 11.0, 20.0, 21.0, 30.0, 31.0, 40.0, 41.0)
    assert unpermute_neox_rope_rows(neox_1d, 1, 8) == expected_1d

    row_bytes = 18
    raw_2d = bytes(
        (h * 64 + r * 7 + b * 3 + 5) & 0xFF
        for h in range(2)
        for r in range(8)
        for b in range(row_bytes)
    )
    got_2d = unpermute_neox_rope_rows(raw_2d, 2, 8)
    assert len(got_2d) == len(raw_2d)
    for h in range(2):
        base = h * 8
        for p in range(4):
            src_e = (base + p) * row_bytes
            dst_e = (base + 2 * p) * row_bytes
            assert got_2d[dst_e : dst_e + row_bytes] == raw_2d[src_e : src_e + row_bytes]
            src_o = (base + 4 + p) * row_bytes
            dst_o = (base + 2 * p + 1) * row_bytes
            assert got_2d[dst_o : dst_o + row_bytes] == raw_2d[src_o : src_o + row_bytes]

    for bad_raw, bad_heads, bad_dim in ((neox_1d, 0, 8), (neox_1d, 1, 7), (neox_1d[:17], 1, 8)):
        raised = False
        try:
            unpermute_neox_rope_rows(bad_raw, bad_heads, bad_dim)
        except ValueError:
            raised = True
        assert raised, f"expected ValueError for ({len(bad_raw)}, {bad_heads}, {bad_dim})"

    vocab_size = 32
    hidden_size = 64
    intermediate_size = 128
    num_target_layers = 4
    num_draft_layers = 2
    num_heads = 4
    num_kv_heads = 2
    head_dim = 16
    block_size = 8
    conv_kernel_size = 2
    conv_group_size = 16
    selector_rank = 32
    selector_top_k = 4
    mask_token_id = 2
    conv_l_cache = 7
    sliding_window = 4
    max_seq_len = 64
    q_dim = num_heads * head_dim
    kv_dim = num_kv_heads * head_dim
    conv_proj_out = (hidden_size // conv_group_size) * 4
    layer_types = ["conv", "full_attention", "sliding_attention", "conv"]
    prompt = [1, 5, 9, 13]
    q4_scales = (0x2800, 0xAA00, 0x2600, 0xA800, 0x2A00, 0xA600, 0x2400, 0xA400)
    q8_scales = (0x2800, 0x2600, 0x2A00, 0x2400)

    kv_chunks: list[bytes] = []
    for k_str, v_str in (("general.architecture", "dflash"),):
        kb = k_str.encode("utf-8")
        vb = v_str.encode("utf-8")
        kv_chunks.append(struct.pack("<Q", len(kb)) + kb + struct.pack("<IQ", 8, len(vb)) + vb)
    for k_str, v_u32 in (
        ("general.alignment", 32),
        ("dflash.block_count", num_draft_layers),
        ("dflash.embedding_length", hidden_size),
        ("dflash.feed_forward_length", intermediate_size),
        ("dflash.attention.head_count", num_heads),
        ("dflash.attention.head_count_kv", num_kv_heads),
        ("dflash.attention.key_length", head_dim),
        ("dflash.attention.value_length", head_dim),
        ("dflash.block_size", block_size),
        ("dflash.conv_kernel_size", conv_kernel_size),
        ("dflash.conv_group_size", conv_group_size),
        ("dflash.selector_rank", selector_rank),
        ("dflash.selector_top_k", selector_top_k),
        ("tokenizer.ggml.mask_token_id", mask_token_id),
    ):
        kb = k_str.encode("utf-8")
        kv_chunks.append(struct.pack("<Q", len(kb)) + kb + struct.pack("<II", 4, v_u32))
    for k_str, v_f32 in (
        ("dflash.rope.freq_base", 1_000_000.0),
        ("dflash.attention.layer_norm_rms_epsilon", 1e-5),
    ):
        kb = k_str.encode("utf-8")
        kv_chunks.append(struct.pack("<Q", len(kb)) + kb + struct.pack("<If", 6, v_f32))
    tl_key = b"dflash.target_layers"
    kv_chunks.append(struct.pack("<Q", len(tl_key)) + tl_key + struct.pack("<IIQ2i", 9, 5, 2, 2, 4))

    blk0_q_norm_neox = np.array([0.75 + i * 0.03 for i in range(head_dim)], dtype=np.float32)
    draft_tensor_specs: list[tuple[str, tuple[int, ...], int, int, int, int]] = [
        ("fc.weight", (2 * hidden_size, hidden_size), 2, hidden_size, 2 * hidden_size, 201),
        ("enc.output_norm.weight", (hidden_size,), 0, hidden_size, 1, 202),
        ("output_norm.weight", (hidden_size,), 0, hidden_size, 1, 203),
        ("selector_hidden.weight", (hidden_size, selector_rank), 2, selector_rank, hidden_size, 204),
        ("selector_predecessor.weight", (selector_rank, vocab_size), 8, vocab_size, selector_rank, 205),
        ("selector_successor.weight", (selector_rank, vocab_size), 8, vocab_size, selector_rank, 206),
    ]
    for i in range(num_draft_layers):
        s = 300 + i * 31
        draft_tensor_specs.extend(
            [
                (f"blk.{i}.attn_norm.weight", (hidden_size,), 0, hidden_size, 1, s + 1),
                (f"blk.{i}.ffn_norm.weight", (hidden_size,), 0, hidden_size, 1, s + 2),
                (f"blk.{i}.attn_q.weight", (hidden_size, q_dim), 2, q_dim, hidden_size, s + 3),
                (f"blk.{i}.attn_k.weight", (hidden_size, kv_dim), 2, kv_dim, hidden_size, s + 4),
                (f"blk.{i}.attn_v.weight", (hidden_size, kv_dim), 2, kv_dim, hidden_size, s + 5),
                (f"blk.{i}.attn_output.weight", (q_dim, hidden_size), 2, hidden_size, q_dim, s + 6),
                (f"blk.{i}.attn_q_norm.weight", (head_dim,), 0, head_dim, 1, s + 7),
                (f"blk.{i}.attn_k_norm.weight", (head_dim,), 0, head_dim, 1, s + 8),
                (f"blk.{i}.attn_conv_proj.weight", (hidden_size, conv_proj_out), 2, conv_proj_out, hidden_size, s + 9),
                (f"blk.{i}.attn_conv_base", (hidden_size, 2, 2), 0, 2 * 2 * hidden_size, 2, s),
                (f"blk.{i}.ffn_conv_proj.weight", (hidden_size, conv_proj_out), 2, conv_proj_out, hidden_size, s + 10),
                (f"blk.{i}.ffn_conv_base", (hidden_size, 2, 2), 0, 2 * 2 * hidden_size, 3, s),
                (f"blk.{i}.ffn_gate.weight", (hidden_size, intermediate_size), 2, intermediate_size, hidden_size, s + 11),
                (f"blk.{i}.ffn_up.weight", (hidden_size, intermediate_size), 2, intermediate_size, hidden_size, s + 12),
                (f"blk.{i}.ffn_down.weight", (intermediate_size, hidden_size), 2, hidden_size, intermediate_size, s + 13),
            ]
        )

    gguf_buf = bytearray()
    gguf_buf.extend(b"GGUF")
    gguf_buf.extend(struct.pack("<IQQ", 3, len(draft_tensor_specs), len(kv_chunks)))
    for chunk in kv_chunks:
        gguf_buf.extend(chunk)

    data_section = bytearray()
    for tname, gdims, gtype, rows, cols_or_mode, seed in draft_tensor_specs:
        if gtype == 2:
            bpr = cols_or_mode // 32
            payload = bytearray()
            for blk in range(rows * bpr):
                payload.extend(struct.pack("<H", q4_scales[(blk + seed) % len(q4_scales)]))
                for j in range(16):
                    q_lo = (blk * 5 + j * 3 + seed + 1) % 16
                    q_hi = (blk * 7 + j * 5 + seed * 2 + 3) % 16
                    payload.append(q_lo | (q_hi << 4))
            raw_bytes = bytes(payload)
        elif gtype == 8:
            bpr = cols_or_mode // 32
            payload = bytearray()
            for blk in range(rows * bpr):
                payload.extend(struct.pack("<H", q8_scales[(blk + seed) % len(q8_scales)]))
                for j in range(32):
                    payload.append((((blk * 11 + j * 7 + seed) % 63) - 31) & 0xFF)
            raw_bytes = bytes(payload)
        elif tname == "blk.0.attn_q_norm.weight":
            raw_bytes = blk0_q_norm_neox.tobytes()
        elif cols_or_mode == 2:
            arr = np.array(
                [
                    (0.96 if t == 0 else 0.04) + (((s_i * 7 + t * 11 + c * 3 + seed) % 13) - 6.0) * 0.015
                    for s_i in range(2)
                    for t in range(2)
                    for c in range(hidden_size)
                ],
                dtype=np.float32,
            )
            raw_bytes = arr.tobytes()
        elif cols_or_mode == 3:
            arr = np.array(
                [
                    (0.98 if t == 0 else -0.02) + (((s_i * 5 + t * 13 + c * 7 + seed) % 13) - 6.0) * 0.015
                    for s_i in range(2)
                    for t in range(2)
                    for c in range(hidden_size)
                ],
                dtype=np.float32,
            )
            raw_bytes = arr.tobytes()
        else:
            arr = np.array(
                [0.85 + (((seed * 7 + idx * 5) % 13) * 0.025) for idx in range(rows)],
                dtype=np.float32,
            )
            raw_bytes = arr.tobytes()

        rel_offset = len(data_section)
        nb = tname.encode("utf-8")
        gguf_buf.extend(struct.pack("<Q", len(nb)) + nb + struct.pack("<I", len(gdims)))
        for d in gdims:
            gguf_buf.extend(struct.pack("<Q", d))
        gguf_buf.extend(struct.pack("<IQ", gtype, rel_offset))
        data_section.extend(raw_bytes)
        pad = (32 - (len(data_section) % 32)) % 32
        data_section.extend(b"\x00" * pad)

    hpad = (32 - (len(gguf_buf) % 32)) % 32
    gguf_buf.extend(b"\x00" * hpad)
    gguf_buf.extend(data_section)

    dc_m = 4
    dc_h = 32
    dc_cg = 16
    dc_ng = dc_h // dc_cg
    x_np = np.array(
        [(((m * 17 + c * 5 + 3) % 23) - 11.0) * 0.1 for m in range(dc_m) for c in range(dc_h)],
        dtype=np.float32,
    ).reshape(1, dc_m, dc_h)
    kc_np = np.array(
        [
            (((m * 13 + s * 7 + t * 5 + g * 3 + 1) % 19) - 9.0) * 0.05
            for m in range(dc_m)
            for s in range(2)
            for t in range(2)
            for g in range(dc_ng)
        ],
        dtype=np.float32,
    ).reshape(1, dc_m, 2, 2, dc_ng)
    base_np = np.array(
        [
            (0.9 if t == 0 else 0.25) + (((s * 11 + t * 7 + c * 3) % 13) - 6.0) * 0.04
            for s in range(2)
            for t in range(2)
            for c in range(dc_h)
        ],
        dtype=np.float32,
    ).reshape(2, 2, dc_h)
    dc_x = fire.from_bytes(x_np.tobytes(), (1, dc_m, dc_h), dtype="f32", device="cpu")
    dc_kc = fire.from_bytes(kc_np.tobytes(), (1, dc_m, 2, 2, dc_ng), dtype="f32", device="cpu")
    dc_base = fire.from_bytes(base_np.tobytes(), (2, 2, dc_h), dtype="f32", device="cpu")

    for side in (0, 1):
        y_t = run_dynamic_conv2(dc_x, dc_kc, dc_base, side, dc_cg)
        assert tuple(y_t.shape) == (1, dc_m, dc_h)
        y_np = np.frombuffer(y_t.to_bytes(), dtype=np.float32).reshape(dc_m, dc_h)
        ref_y = np.zeros((dc_m, dc_h), dtype=np.float32)
        tap1_diff_sum = 0.0
        for m in range(dc_m):
            for c in range(dc_h):
                g = c // dc_cg
                w0 = float(base_np[side, 0, c] + kc_np[0, m, side, 0, g])
                w1 = float(base_np[side, 1, c] + kc_np[0, m, side, 1, g])
                cur = float(x_np[0, m, c])
                prev = 0.0 if m == 0 else float(x_np[0, m - 1, c])
                ref_y[m, c] = w0 * cur + w1 * prev
                if m == 0:
                    assert abs(float(y_np[0, c]) - w0 * cur) < 1e-5
                else:
                    tap1_diff_sum += abs(float(y_np[m, c]) - w0 * cur)
        assert float(np.max(np.abs(y_np - ref_y))) < 1e-5
        assert tap1_diff_sum > 1e-2

    emb_f32 = np.array(
        [
            (((v * 17 + d * 13 + (v * d) % 7 + 3) % 41) - 20.0) * 0.04
            for v in range(vocab_size)
            for d in range(hidden_size)
        ],
        dtype=np.float32,
    ).reshape(vocab_size, hidden_size)
    emb_f16_bytes = np.ascontiguousarray(emb_f32.astype(np.float16)).tobytes()
    output_norm_bytes = np.array(
        [0.85 + (((99 * 7 + i * 5) % 13) * 0.025) for i in range(hidden_size)],
        dtype=np.float32,
    ).tobytes()

    q4_raw_specs: dict[tuple[int, str], tuple[bytes, int, int]] = {}
    norm_raw_specs: dict[tuple[int, str], tuple[bytes, tuple[int, ...]]] = {}
    for layer_idx, layer_type in enumerate(layer_types):
        seed = (layer_idx + 1) * 17
        for norm_name, offset, length in (
            ("op_norm", 1, hidden_size),
            ("post_op_norm", 2, hidden_size),
            ("ffn_norm", 3, hidden_size),
            ("post_ffn_norm", 4, hidden_size),
        ):
            arr = np.array(
                [0.85 + ((((seed + offset) * 7 + i * 5) % 13) * 0.025) for i in range(length)],
                dtype=np.float32,
            )
            norm_raw_specs[(layer_idx, norm_name)] = (arr.tobytes(), (length,))

        linear_defs: list[tuple[str, int, int, int]] = [
            ("w1", intermediate_size, hidden_size, seed + 5),
            ("w3", intermediate_size, hidden_size, seed + 6),
            ("w2", hidden_size, intermediate_size, seed + 7),
        ]
        if layer_type == "conv":
            conv_arr = np.array(
                [
                    (((c * 7 + k * 13 + seed) % 17) - 8.0) * 0.05
                    for c in range(hidden_size)
                    for k in range(conv_l_cache)
                ],
                dtype=np.float32,
            )
            norm_raw_specs[(layer_idx, "conv_w")] = (conv_arr.tobytes(), (hidden_size, conv_l_cache))
            linear_defs.extend(
                [
                    ("in_proj", 3 * hidden_size, hidden_size, seed + 8),
                    ("out_proj", hidden_size, hidden_size, seed + 9),
                ]
            )
        else:
            for qk_name, offset in (("q_norm", 13), ("k_norm", 14)):
                arr = np.array(
                    [0.85 + ((((seed + offset) * 7 + i * 5) % 13) * 0.025) for i in range(head_dim)],
                    dtype=np.float32,
                )
                norm_raw_specs[(layer_idx, qk_name)] = (arr.tobytes(), (head_dim,))
            linear_defs.extend(
                [
                    ("q_proj", q_dim, hidden_size, seed + 8),
                    ("k_proj", kv_dim, hidden_size, seed + 9),
                    ("v_proj", kv_dim, hidden_size, seed + 10),
                    ("gate_proj", num_heads, hidden_size, seed + 11),
                    ("o_proj", hidden_size, q_dim, seed + 12),
                ]
            )
        for name, rows, cols, lseed in linear_defs:
            bpr = cols // 32
            buf = bytearray()
            for blk in range(rows * bpr):
                buf.extend(struct.pack("<H", q4_scales[(blk + lseed) % len(q4_scales)]))
                for j in range(16):
                    q_lo = (blk * 5 + j * 3 + lseed + 1) % 16
                    q_hi = (blk * 7 + j * 5 + lseed * 2 + 3) % 16
                    buf.append(q_lo | (q_hi << 4))
            q4_raw_specs[(layer_idx, name)] = (bytes(buf), rows, cols)

    available = detect_available_devices()
    assert "cpu" in available, f"detect_available_devices must include cpu, got {available!r}"
    target_devices = ["cpu", "igpu"] if "igpu" in available else ["cpu"]

    with tempfile.TemporaryDirectory(prefix="lfm3_dflash2_rollback_") as tmp_str:
        gguf_path = Path(tmp_str) / "synthetic_dflash2.gguf"
        gguf_path.write_bytes(bytes(gguf_buf))

        plain_tokens: list[int] = []
        cpu_target: Lfm3Model | None = None
        plain_state = None

        for device in target_devices:
            dflash = load_dflash2_model(str(gguf_path), device)
            assert dflash.config.target_layer_ids == [1, 3]
            assert dflash.config.vocab_size == vocab_size
            assert dflash.config.hidden_size == hidden_size
            assert dflash.config.intermediate_size == intermediate_size
            assert dflash.config.num_hidden_layers == num_draft_layers
            assert dflash.config.num_attention_heads == num_heads
            assert dflash.config.num_key_value_heads == num_kv_heads
            assert dflash.config.head_dim == head_dim
            assert dflash.config.block_size == block_size
            assert dflash.config.conv_kernel_size == conv_kernel_size
            assert dflash.config.conv_group_size == conv_group_size
            assert dflash.config.selector_rank == selector_rank
            assert dflash.config.selector_top_k == selector_top_k
            assert dflash.config.mask_token_id == mask_token_id
            assert len(dflash.layers) == num_draft_layers

            if device == "cpu":
                loaded_qn = np.frombuffer(dflash.layers[0].q_norm.to_bytes(), dtype=np.float32)
                for p in range(head_dim // 2):
                    assert abs(float(loaded_qn[2 * p]) - float(blk0_q_norm_neox[p])) < 1e-6
                    assert abs(float(loaded_qn[2 * p + 1]) - float(blk0_q_norm_neox[head_dim // 2 + p])) < 1e-6

            config = Lfm3Config(
                vocab_size=vocab_size,
                hidden_size=hidden_size,
                intermediate_size=intermediate_size,
                num_hidden_layers=num_target_layers,
                num_attention_heads=num_heads,
                num_key_value_heads=num_kv_heads,
                head_dim=head_dim,
                conv_l_cache=conv_l_cache,
                sliding_window=sliding_window,
                norm_eps=1e-5,
                full_rope_theta=1_000_000.0,
                full_partial_rotary_factor=0.5,
                sliding_rope_theta=10_000.0,
                layer_types=list(layer_types),
                bos_token_id=1,
                eos_token_id=31,
                pad_token_id=mask_token_id,
                tie_word_embeddings=True,
                use_sandwich_norm=True,
            )
            stages = partition_layer_stages(num_target_layers, [device])
            token_embd = fire.from_bytes(emb_f16_bytes, (vocab_size, hidden_size), dtype="f16", device=device)
            output_norm = fire.from_bytes(output_norm_bytes, (hidden_size,), dtype="f32", device=device)
            full_rope = build_zero_tail_rope(max_seq_len, head_dim, 4, 1_000_000.0, device)
            sliding_rope = build_zero_tail_rope(max_seq_len, head_dim, 8, 10_000.0, device)

            layers: list[Lfm3LayerWeights] = []
            for layer_idx, layer_type in enumerate(layer_types):
                op_b, op_s = norm_raw_specs[(layer_idx, "op_norm")]
                pop_b, pop_s = norm_raw_specs[(layer_idx, "post_op_norm")]
                fn_b, fn_s = norm_raw_specs[(layer_idx, "ffn_norm")]
                pfn_b, pfn_s = norm_raw_specs[(layer_idx, "post_ffn_norm")]
                w1_b, w1_r, w1_c = q4_raw_specs[(layer_idx, "w1")]
                w3_b, w3_r, w3_c = q4_raw_specs[(layer_idx, "w3")]
                w2_b, w2_r, w2_c = q4_raw_specs[(layer_idx, "w2")]
                if layer_type == "conv":
                    in_b, in_r, in_c = q4_raw_specs[(layer_idx, "in_proj")]
                    out_b, out_r, out_c = q4_raw_specs[(layer_idx, "out_proj")]
                    cw_b, cw_s = norm_raw_specs[(layer_idx, "conv_w")]
                    operator: Lfm3ShortConvWeights | Lfm3AttentionWeights = Lfm3ShortConvWeights(
                        in_proj=repack_q4_0_to_fire_int4(in_b, in_r, in_c, device=device),
                        conv_w=fire.from_bytes(cw_b, cw_s, dtype="f32", device=device),
                        out_proj=repack_q4_0_to_fire_int4(out_b, out_r, out_c, device=device),
                    )
                else:
                    q_b, q_r, q_c = q4_raw_specs[(layer_idx, "q_proj")]
                    k_b, k_r, k_c = q4_raw_specs[(layer_idx, "k_proj")]
                    v_b, v_r, v_c = q4_raw_specs[(layer_idx, "v_proj")]
                    g_b, g_r, g_c = q4_raw_specs[(layer_idx, "gate_proj")]
                    o_b, o_r, o_c = q4_raw_specs[(layer_idx, "o_proj")]
                    qn_b, qn_s = norm_raw_specs[(layer_idx, "q_norm")]
                    kn_b, kn_s = norm_raw_specs[(layer_idx, "k_norm")]
                    operator = Lfm3AttentionWeights(
                        q_proj=repack_q4_0_to_fire_int4(q_b, q_r, q_c, device=device),
                        k_proj=repack_q4_0_to_fire_int4(k_b, k_r, k_c, device=device),
                        v_proj=repack_q4_0_to_fire_int4(v_b, v_r, v_c, device=device),
                        gate_proj=repack_q4_0_to_fire_int4(g_b, g_r, g_c, device=device),
                        o_proj=repack_q4_0_to_fire_int4(o_b, o_r, o_c, device=device),
                        q_norm=fire.from_bytes(qn_b, qn_s, dtype="f32", device=device),
                        k_norm=fire.from_bytes(kn_b, kn_s, dtype="f32", device=device),
                        is_sliding=(layer_type == "sliding_attention"),
                    )
                layers.append(
                    Lfm3LayerWeights(
                        layer_idx=layer_idx,
                        device=device,
                        op_norm=fire.from_bytes(op_b, op_s, dtype="f32", device=device),
                        post_op_norm=fire.from_bytes(pop_b, pop_s, dtype="f32", device=device),
                        ffn_norm=fire.from_bytes(fn_b, fn_s, dtype="f32", device=device),
                        post_ffn_norm=fire.from_bytes(pfn_b, pfn_s, dtype="f32", device=device),
                        operator=operator,
                        w1=repack_q4_0_to_fire_int4(w1_b, w1_r, w1_c, device=device),
                        w3=repack_q4_0_to_fire_int4(w3_b, w3_r, w3_c, device=device),
                        w2=repack_q4_0_to_fire_int4(w2_b, w2_r, w2_c, device=device),
                    )
                )

            target = Lfm3Model(
                config=config,
                stages=stages,
                embed_device=device,
                final_device=device,
                token_embd=token_embd,
                output_norm=output_norm,
                layers=layers,
                full_rope=full_rope,
                sliding_rope=sliding_rope,
                tap_layers=[1, 3],
            )

            if device == "cpu":
                cpu_target = target
                plain_state = init_lfm3_state(target, 1)
                plain_pre = forward_lfm3_target(target, plain_state, prompt, None, True)
                plain_pre_logits = np.frombuffer(plain_pre.logits.to_bytes(), dtype=np.float32).reshape(4, vocab_size)
                assert np.all(np.isfinite(plain_pre_logits))
                plain_tokens = [int(np.argmax(plain_pre_logits[3]))]
                for _ in range(1, 12):
                    step_out = forward_lfm3_target(target, plain_state, [plain_tokens[-1]], None, False)
                    step_logits = np.frombuffer(step_out.logits.to_bytes(), dtype=np.float32).reshape(vocab_size)
                    assert np.all(np.isfinite(step_logits))
                    plain_tokens.append(int(np.argmax(step_logits)))
                assert len(plain_tokens) == 12

                spec_state = init_lfm3_state(target, 1)
                df_state = DFlash2State(ctx_k=[None] * len(dflash.layers), ctx_v=[None] * len(dflash.layers), ctx_len=0)
                spec_pre = forward_lfm3_target(target, spec_state, prompt, None, True)
                assert spec_pre.tapped_hidden is not None
                build_dflash2_conditioning(dflash, df_state, spec_pre.tapped_hidden)
                assert spec_state.seq_len == 4
                assert df_state.ctx_len == 4

                spec_pre_logits = np.frombuffer(spec_pre.logits.to_bytes(), dtype=np.float32).reshape(4, vocab_size)
                anchor_token = int(np.argmax(spec_pre_logits[3]))
                assert anchor_token == plain_tokens[0]

                probe_h = fire.from_bytes(
                    np.full((1, block_size, hidden_size), 0.05, dtype=np.float32).tobytes(),
                    (1, block_size, hidden_size),
                    dtype="f32",
                    device="cpu",
                )
                layer0_out = run_dflash2_layer(dflash, df_state, 0, probe_h, df_state.ctx_len)
                assert tuple(layer0_out.shape) == (1, block_size, hidden_size)
                direct_tree = select_draft_candidates(dflash, target.token_embd, layer0_out, anchor_token)
                assert len(direct_tree.tokens) == block_size
                assert direct_tree.tokens[0] == anchor_token
                assert direct_tree.parents[0] == -1
                assert direct_tree.depths[0] == 0
                assert direct_tree.anc_masks[0] == 1
                for n in range(1, block_size):
                    p = direct_tree.parents[n]
                    assert 0 <= p < n
                    assert direct_tree.depths[n] == direct_tree.depths[p] + 1
                    assert direct_tree.anc_masks[n] == (direct_tree.anc_masks[p] | (1 << n))

                spec_tokens = [anchor_token]
                history = list(prompt) + [anchor_token]

                t1, t2, t3 = plain_tokens[1], plain_tokens[2], plain_tokens[3]
                partial_parents = [-1, 0, 0, 0, 2, 2, 5, 5]
                partial_depths = [0, 1, 1, 1, 2, 2, 3, 3]
                partial_masks = [1] * block_size
                for n in range(1, block_size):
                    partial_masks[n] = partial_masks[partial_parents[n]] | (1 << n)
                partial_prop = DraftProposal(
                    tree=VerifyTreeSpec(
                        tokens=[
                            anchor_token,
                            (t1 + 1) % vocab_size,
                            t1,
                            (t1 + 2) % vocab_size,
                            (t2 + 1) % vocab_size,
                            t2,
                            (t3 + 1) % vocab_size,
                            (t3 + 2) % vocab_size,
                        ],
                        parents=partial_parents,
                        depths=partial_depths,
                        anc_masks=partial_masks,
                    ),
                    draft_ms=0.0,
                )
                res1 = verify_draft_tokens(target, spec_state, dflash, df_state, partial_prop, history, 0.0, 0, 1.0, 42)
                assert res1.accepted_draft_count == 2
                assert res1.accepted_path == [0, 2, 5]
                assert res1.accepted_tokens == [t1, t2]
                assert res1.bonus_token == t3
                assert spec_state.seq_len == 7
                assert spec_state.seq_len == df_state.ctx_len
                spec_tokens.extend(res1.accepted_tokens)
                spec_tokens.append(res1.bonus_token)
                history.extend(res1.accepted_tokens)
                history.append(res1.bonus_token)
                assert spec_tokens == plain_tokens[:4]
                anchor_token = res1.bonus_token

                t4 = plain_tokens[4]
                w_a = (t4 + 1) % vocab_size
                w_b = (t4 + 2) % vocab_size
                zero_parents = [-1, 0, 0, 1, 1, 2, 2, 3]
                zero_depths = [0, 1, 1, 2, 2, 2, 2, 3]
                zero_masks = [1] * block_size
                for n in range(1, block_size):
                    zero_masks[n] = zero_masks[zero_parents[n]] | (1 << n)
                zero_prop = DraftProposal(
                    tree=VerifyTreeSpec(
                        tokens=[anchor_token, w_a, w_b, w_a, w_b, w_a, w_b, w_a],
                        parents=zero_parents,
                        depths=zero_depths,
                        anc_masks=zero_masks,
                    ),
                    draft_ms=0.0,
                )
                res2 = verify_draft_tokens(target, spec_state, dflash, df_state, zero_prop, history, 0.0, 0, 1.0, 42)
                assert res2.accepted_draft_count == 0
                assert res2.accepted_path == [0]
                assert res2.accepted_tokens == []
                assert res2.bonus_token == t4
                assert spec_state.seq_len == 8
                assert spec_state.seq_len == df_state.ctx_len
                spec_tokens.append(res2.bonus_token)
                history.append(res2.bonus_token)
                assert spec_tokens == plain_tokens[:5]
                anchor_token = res2.bonus_token

                live_cycles = 0
                while len(spec_tokens) < 12:
                    assert live_cycles < 16, "speculative loop exceeded 16 cycles"
                    live_cycles += 1
                    prop = propose_draft_block(dflash, df_state, target.token_embd, anchor_token)
                    assert np.isfinite(prop.draft_ms) and prop.draft_ms >= 0.0
                    tr = prop.tree
                    assert len(tr.tokens) == block_size
                    assert len(tr.parents) == block_size
                    assert len(tr.depths) == block_size
                    assert len(tr.anc_masks) == block_size
                    assert tr.tokens[0] == anchor_token
                    assert tr.parents[0] == -1
                    assert tr.depths[0] == 0
                    assert tr.anc_masks[0] == 1
                    for n in range(1, block_size):
                        p = tr.parents[n]
                        assert 0 <= p < n
                        assert tr.depths[n] == tr.depths[p] + 1
                        assert tr.anc_masks[n] == (tr.anc_masks[p] | (1 << n))
                        assert 0 <= tr.tokens[n] < vocab_size

                    res = verify_draft_tokens(target, spec_state, dflash, df_state, prop, history, 0.0, 0, 1.0, 42)
                    assert np.isfinite(res.verify_ms) and res.verify_ms >= 0.0
                    assert len(res.accepted_path) == res.accepted_draft_count + 1
                    assert res.accepted_path[0] == 0
                    assert len(res.accepted_tokens) == res.accepted_draft_count
                    assert spec_state.seq_len == df_state.ctx_len
                    spec_tokens.extend(res.accepted_tokens)
                    spec_tokens.append(res.bonus_token)
                    history.extend(res.accepted_tokens)
                    history.append(res.bonus_token)
                    anchor_token = res.bonus_token

                while len(plain_tokens) < len(spec_tokens):
                    step_out = forward_lfm3_target(target, plain_state, [plain_tokens[-1]], None, False)
                    step_logits = np.frombuffer(step_out.logits.to_bytes(), dtype=np.float32).reshape(vocab_size)
                    plain_tokens.append(int(np.argmax(step_logits)))

                assert spec_tokens[:12] == plain_tokens[:12]
                assert spec_tokens == plain_tokens
                assert plain_state.seq_len == spec_state.seq_len
                assert spec_state.seq_len == df_state.ctx_len

                plain_extra = forward_lfm3_target(target, plain_state, [anchor_token], None, False)
                spec_extra = forward_lfm3_target(target, spec_state, [anchor_token], None, False)
                plain_extra_logits = np.frombuffer(plain_extra.logits.to_bytes(), dtype=np.float32).reshape(vocab_size)
                spec_extra_logits = np.frombuffer(spec_extra.logits.to_bytes(), dtype=np.float32).reshape(vocab_size)
                assert np.all(np.isfinite(plain_extra_logits)) and np.all(np.isfinite(spec_extra_logits))
                max_err = float(np.max(np.abs(spec_extra_logits - plain_extra_logits)))
                a64 = spec_extra_logits.astype(np.float64)
                b64 = plain_extra_logits.astype(np.float64)
                cos_sim = float(np.dot(a64, b64) / (np.linalg.norm(a64) * np.linalg.norm(b64)))
                assert max_err <= 5e-4, f"extra-step max_abs_err {max_err} > 5e-4"
                assert cos_sim >= 0.9999, f"extra-step cosine {cos_sim} < 0.9999"
                plain_tokens.append(int(np.argmax(plain_extra_logits)))

                st_t1 = init_lfm3_state(target, 1)
                st_d1 = DFlash2State(ctx_k=[None] * len(dflash.layers), ctx_v=[None] * len(dflash.layers), ctx_len=0)
                st_pre1 = forward_lfm3_target(target, st_t1, prompt, None, True)
                assert st_pre1.tapped_hidden is not None
                build_dflash2_conditioning(dflash, st_d1, st_pre1.tapped_hidden)
                st_prop = propose_draft_block(dflash, st_d1, target.token_embd, plain_tokens[0])

                st_t2 = init_lfm3_state(target, 1)
                st_d2 = DFlash2State(ctx_k=[None] * len(dflash.layers), ctx_v=[None] * len(dflash.layers), ctx_len=0)
                st_pre2 = forward_lfm3_target(target, st_t2, prompt, None, True)
                assert st_pre2.tapped_hidden is not None
                build_dflash2_conditioning(dflash, st_d2, st_pre2.tapped_hidden)

                st_hist = list(prompt) + [plain_tokens[0]]
                st_r1 = verify_draft_tokens(target, st_t1, dflash, st_d1, st_prop, st_hist, 0.8, 8, 1.1, 123)
                st_r2 = verify_draft_tokens(target, st_t2, dflash, st_d2, st_prop, st_hist, 0.8, 8, 1.1, 123)
                assert st_r1.accepted_tokens == st_r2.accepted_tokens
                assert st_r1.bonus_token == st_r2.bonus_token
                assert st_r1.accepted_path == st_r2.accepted_path
                assert st_r1.accepted_draft_count == st_r2.accepted_draft_count
                assert st_t1.seq_len == st_d1.ctx_len
                assert st_t2.seq_len == st_d2.ctx_len

                for bad_df in (
                    DFlash2State(ctx_k=[], ctx_v=[], ctx_len=st_d1.ctx_len),
                    DFlash2State(
                        ctx_k=[st_d1.ctx_k[0], None],
                        ctx_v=list(st_d1.ctx_v),
                        ctx_len=st_d1.ctx_len,
                    ),
                ):
                    cond_raised = False
                    try:
                        build_dflash2_conditioning(dflash, bad_df, st_pre1.tapped_hidden)
                    except ValueError:
                        cond_raised = True
                    assert cond_raised, "expected ValueError for build_dflash2_conditioning with missing ctx_k/ctx_v"

                    layer_raised = False
                    try:
                        run_dflash2_layer(dflash, bad_df, 1, probe_h, st_d1.ctx_len)
                    except ValueError:
                        layer_raised = True
                    assert layer_raised, "expected ValueError for run_dflash2_layer with missing ctx_k/ctx_v"

                prev_seq = st_t1.seq_len
                prev_kv1_seq = st_t1.kv_layers[1].seq_len if st_t1.kv_layers[1] is not None else -1
                orig_taps = list(target.tap_layers)
                try:
                    target.tap_layers = [0, 3]
                    tap_raised = False
                    try:
                        verify_draft_tokens(target, st_t1, dflash, st_d1, st_prop, st_hist, 0.0, 0, 1.0, 42)
                    except ValueError:
                        tap_raised = True
                    assert tap_raised, "expected ValueError for mismatched target.tap_layers"
                    assert st_t1.seq_len == prev_seq
                    assert st_t1.kv_layers[1] is not None and st_t1.kv_layers[1].seq_len == prev_kv1_seq
                finally:
                    target.tap_layers = orig_taps

                for bad_df in (
                    DFlash2State(ctx_k=[], ctx_v=[], ctx_len=prev_seq),
                    DFlash2State(ctx_k=[st_d1.ctx_k[0], None], ctx_v=list(st_d1.ctx_v), ctx_len=prev_seq),
                ):
                    df_raised = False
                    try:
                        verify_draft_tokens(target, st_t1, dflash, bad_df, st_prop, st_hist, 0.0, 0, 1.0, 42)
                    except ValueError:
                        df_raised = True
                    assert df_raised, "expected ValueError for malformed dflash_state in verify_draft_tokens"
                    assert st_t1.seq_len == prev_seq
                    assert st_t1.kv_layers[1] is not None and st_t1.kv_layers[1].seq_len == prev_kv1_seq
            else:
                igpu_t_state = init_lfm3_state(target, 1)
                igpu_df_state = DFlash2State(
                    ctx_k=[None] * len(dflash.layers),
                    ctx_v=[None] * len(dflash.layers),
                    ctx_len=0,
                )
                synchronize_device("igpu")
                fire.reset_execution_stats()

                igpu_pre = forward_lfm3_target(target, igpu_t_state, prompt, None, True)
                assert igpu_pre.tapped_hidden is not None
                build_dflash2_conditioning(dflash, igpu_df_state, igpu_pre.tapped_hidden)
                igpu_pre_cpu = transfer_stage_activation(igpu_pre.logits, "cpu")
                igpu_pre_logits = np.frombuffer(igpu_pre_cpu.to_bytes(), dtype=np.float32).reshape(4, vocab_size)
                igpu_anchor = int(np.argmax(igpu_pre_logits[3]))
                igpu_tokens = [igpu_anchor]
                igpu_hist = list(prompt) + [igpu_anchor]

                for _ in range(2):
                    prop = propose_draft_block(dflash, igpu_df_state, target.token_embd, igpu_anchor)
                    tr = prop.tree
                    assert len(tr.tokens) == block_size
                    assert tr.tokens[0] == igpu_anchor
                    assert tr.parents[0] == -1
                    assert tr.depths[0] == 0
                    assert tr.anc_masks[0] == 1
                    for n in range(1, block_size):
                        p = tr.parents[n]
                        assert 0 <= p < n
                        assert tr.depths[n] == tr.depths[p] + 1
                        assert tr.anc_masks[n] == (tr.anc_masks[p] | (1 << n))
                    res = verify_draft_tokens(
                        target, igpu_t_state, dflash, igpu_df_state, prop, igpu_hist, 0.0, 0, 1.0, 42
                    )
                    assert igpu_t_state.seq_len == igpu_df_state.ctx_len
                    igpu_tokens.extend(res.accepted_tokens)
                    igpu_tokens.append(res.bonus_token)
                    igpu_hist.extend(res.accepted_tokens)
                    igpu_hist.append(res.bonus_token)
                    igpu_anchor = res.bonus_token

                synchronize_device("igpu")
                igpu_mem = query_memory_stats("igpu")
                assert igpu_mem.device == "igpu"
                assert igpu_mem.cpu_fallback_ops == 0, (
                    f"expected zero cpu_fallback_ops on igpu DFlash2 prefill+draft+verify+rollback, "
                    f"got {igpu_mem.cpu_fallback_ops}"
                )

                assert cpu_target is not None and plain_state is not None
                while len(plain_tokens) < len(igpu_tokens):
                    step_out = forward_lfm3_target(cpu_target, plain_state, [plain_tokens[-1]], None, False)
                    step_logits = np.frombuffer(step_out.logits.to_bytes(), dtype=np.float32).reshape(vocab_size)
                    plain_tokens.append(int(np.argmax(step_logits)))
                assert igpu_tokens == plain_tokens[: len(igpu_tokens)]
