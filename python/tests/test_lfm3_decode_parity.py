# Verify LFM3 prefill/decode parity, tree rollback identity, and OpenCL iGPU zero-fallback execution.
from __future__ import annotations

import struct

import fire
import numpy as np

from lfm3_infer.device import detect_available_devices, query_memory_stats, synchronize_device
from lfm3_infer.distributed import partition_layer_stages, transfer_stage_activation
from lfm3_infer.lfm3 import (
    build_zero_tail_rope,
    forward_lfm3_target,
    init_lfm3_state,
    rollback_lfm3_state,
    run_lfm3_attention,
)
from lfm3_infer.quant import repack_q4_0_to_fire_int4
from lfm3_infer.types import (
    Lfm3AttentionWeights,
    Lfm3Config,
    Lfm3LayerWeights,
    Lfm3Model,
    Lfm3ShortConvWeights,
    VerifyTreeSpec,
)


def test_lfm3_decode_parity() -> None:
    vocab_size = 64
    hidden_size = 32
    intermediate_size = 64
    num_layers = 4
    num_heads = 4
    num_kv_heads = 2
    head_dim = 8
    conv_l_cache = 7
    sliding_window = 4
    max_seq_len = 32
    tap_dim = 2 * hidden_size
    layer_types = ["conv", "full_attention", "sliding_attention", "conv"]
    tokens = [1, 5, 12, 3, 27, 8, 19, 4]
    q4_scales = (0x2800, 0xAA00, 0x2600, 0xA800, 0x2A00, 0xA600, 0x2400, 0xA400)

    emb_f32 = np.array(
        [
            (((v * 11 + d * 7 + 3) % 29) - 14.0) * 0.04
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
                    ("q_proj", num_heads * head_dim, hidden_size, seed + 8),
                    ("k_proj", num_kv_heads * head_dim, hidden_size, seed + 9),
                    ("v_proj", num_kv_heads * head_dim, hidden_size, seed + 10),
                    ("gate_proj", num_heads, hidden_size, seed + 11),
                    ("o_proj", hidden_size, num_heads * head_dim, seed + 12),
                ]
            )

        for name, rows, cols, lseed in linear_defs:
            blocks_per_row = cols // 32
            buf = bytearray()
            for blk in range(rows * blocks_per_row):
                buf.extend(struct.pack("<H", q4_scales[(blk + lseed) % len(q4_scales)]))
                for j in range(16):
                    q_lo = (blk * 5 + j * 3 + lseed + 1) % 16
                    q_hi = (blk * 7 + j * 5 + lseed * 2 + 3) % 16
                    buf.append(q_lo | (q_hi << 4))
            q4_raw_specs[(layer_idx, name)] = (bytes(buf), rows, cols)

    available = detect_available_devices()
    assert "cpu" in available, f"detect_available_devices must include cpu, got {available!r}"
    target_devices = ["cpu", "igpu"] if "igpu" in available else ["cpu"]

    cpu_pre4_logits: np.ndarray | None = None
    cpu_step4_logits: np.ndarray | None = None
    cpu_tree_logits: np.ndarray | None = None
    cpu_post_rb_logits: np.ndarray | None = None
    verify_tree = VerifyTreeSpec(
        tokens=[27, 8, 9, 19],
        parents=[-1, 0, 0, 1],
        depths=[0, 1, 1, 2],
        anc_masks=[0b0001, 0b0011, 0b0101, 0b1011],
    )
    parity_checks: list[tuple[np.ndarray, np.ndarray, float, float, str]] = []

    for device in target_devices:
        config = Lfm3Config(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_hidden_layers=num_layers,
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
            eos_token_id=2,
            pad_token_id=0,
            tie_word_embeddings=True,
            use_sandwich_norm=True,
        )
        stages = partition_layer_stages(num_layers, [device])
        token_embd = fire.from_bytes(emb_f16_bytes, (vocab_size, hidden_size), dtype="f16", device=device)
        assert token_embd.dtype == fire.float16
        assert tuple(token_embd.shape) == (vocab_size, hidden_size)
        output_norm = fire.from_bytes(output_norm_bytes, (hidden_size,), dtype="f32", device=device)
        full_rope = build_zero_tail_rope(max_seq_len, head_dim, 2, 1_000_000.0, device)
        sliding_rope = build_zero_tail_rope(max_seq_len, head_dim, 4, 10_000.0, device)

        layers: list[Lfm3LayerWeights] = []
        for layer_idx, layer_type in enumerate(layer_types):
            op_norm_b, op_norm_s = norm_raw_specs[(layer_idx, "op_norm")]
            post_op_b, post_op_s = norm_raw_specs[(layer_idx, "post_op_norm")]
            ffn_norm_b, ffn_norm_s = norm_raw_specs[(layer_idx, "ffn_norm")]
            post_ffn_b, post_ffn_s = norm_raw_specs[(layer_idx, "post_ffn_norm")]
            w1_b, w1_r, w1_c = q4_raw_specs[(layer_idx, "w1")]
            w3_b, w3_r, w3_c = q4_raw_specs[(layer_idx, "w3")]
            w2_b, w2_r, w2_c = q4_raw_specs[(layer_idx, "w2")]

            if layer_type == "conv":
                in_b, in_r, in_c = q4_raw_specs[(layer_idx, "in_proj")]
                out_b, out_r, out_c = q4_raw_specs[(layer_idx, "out_proj")]
                conv_b, conv_s = norm_raw_specs[(layer_idx, "conv_w")]
                operator: Lfm3ShortConvWeights | Lfm3AttentionWeights = Lfm3ShortConvWeights(
                    in_proj=repack_q4_0_to_fire_int4(in_b, in_r, in_c, device=device),
                    conv_w=fire.from_bytes(conv_b, conv_s, dtype="f32", device=device),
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
                    op_norm=fire.from_bytes(op_norm_b, op_norm_s, dtype="f32", device=device),
                    post_op_norm=fire.from_bytes(post_op_b, post_op_s, dtype="f32", device=device),
                    ffn_norm=fire.from_bytes(ffn_norm_b, ffn_norm_s, dtype="f32", device=device),
                    post_ffn_norm=fire.from_bytes(post_ffn_b, post_ffn_s, dtype="f32", device=device),
                    operator=operator,
                    w1=repack_q4_0_to_fire_int4(w1_b, w1_r, w1_c, device=device),
                    w3=repack_q4_0_to_fire_int4(w3_b, w3_r, w3_c, device=device),
                    w2=repack_q4_0_to_fire_int4(w2_b, w2_r, w2_c, device=device),
                )
            )

        model = Lfm3Model(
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
            full_state = init_lfm3_state(model, 1)
            full_out = forward_lfm3_target(model, full_state, tokens, None, True)
            assert full_state.seq_len == 8
            assert tuple(full_out.logits.shape) == (1, 8, vocab_size)
            assert full_out.tapped_hidden is not None
            assert tuple(full_out.tapped_hidden.shape) == (1, 8, tap_dim)
            full_logits = np.frombuffer(full_out.logits.to_bytes(), dtype=np.float32).reshape(8, vocab_size)
            full_taps = np.frombuffer(full_out.tapped_hidden.to_bytes(), dtype=np.float32).reshape(8, tap_dim)
            assert np.all(np.isfinite(full_logits)), "full_logits contains NaN/Inf"
            assert np.all(np.isfinite(full_taps)), "full_taps contains NaN/Inf"

            inc_state = init_lfm3_state(model, 1)
            pre4_out = forward_lfm3_target(model, inc_state, tokens[:4], None, True)
            assert inc_state.seq_len == 4
            assert tuple(pre4_out.logits.shape) == (1, 4, vocab_size)
            assert pre4_out.tapped_hidden is not None
            assert tuple(pre4_out.tapped_hidden.shape) == (1, 4, tap_dim)
            pre4_logits = np.frombuffer(pre4_out.logits.to_bytes(), dtype=np.float32).reshape(4, vocab_size)
            pre4_taps = np.frombuffer(pre4_out.tapped_hidden.to_bytes(), dtype=np.float32).reshape(4, tap_dim)
            cpu_pre4_logits = pre4_logits.copy()
            for step in range(4):
                parity_checks.append((pre4_logits[step], full_logits[step], 1e-3, 0.9999, f"prefill-4 logits step {step}"))
                parity_checks.append((pre4_taps[step], full_taps[step], 1e-3, 0.9999, f"prefill-4 taps step {step}"))

            for step in range(4, 8):
                dec_out = forward_lfm3_target(model, inc_state, [tokens[step]], None, True)
                assert inc_state.seq_len == step + 1
                assert tuple(dec_out.logits.shape) == (1, 1, vocab_size)
                assert dec_out.tapped_hidden is not None
                assert tuple(dec_out.tapped_hidden.shape) == (1, 1, tap_dim)
                dec_logits = np.frombuffer(dec_out.logits.to_bytes(), dtype=np.float32).reshape(vocab_size)
                dec_taps = np.frombuffer(dec_out.tapped_hidden.to_bytes(), dtype=np.float32).reshape(tap_dim)
                parity_checks.append((dec_logits, full_logits[step], 1e-3, 0.9999, f"decode logits step {step}"))
                parity_checks.append((dec_taps, full_taps[step], 1e-3, 0.9999, f"decode taps step {step}"))
                if step == 4:
                    cpu_step4_logits = dec_logits.copy()

            last_only_state = init_lfm3_state(model, 1)
            last_only_out = forward_lfm3_target(model, last_only_state, tokens[:4], None, False)
            assert last_only_state.seq_len == 4
            assert tuple(last_only_out.logits.shape) == (1, 1, vocab_size)
            last_only_logits = np.frombuffer(last_only_out.logits.to_bytes(), dtype=np.float32).reshape(vocab_size)
            parity_checks.append(
                (last_only_logits, pre4_logits[3], 1e-4, 0.9999, "all_logits=False matches last prefill-4 logit")
            )

            sliding_layer = model.layers[2]
            assert isinstance(sliding_layer.operator, Lfm3AttentionWeights)
            zero_win_state = init_lfm3_state(model, 1).kv_layers[2]
            assert zero_win_state is not None
            zero_win_raised = False
            try:
                run_lfm3_attention(
                    fire.zeros((1, 1, hidden_size), dtype=fire.float32, device="cpu"),
                    sliding_layer.operator,
                    model.sliding_rope,
                    zero_win_state,
                    0,
                    0,
                )
            except ValueError:
                zero_win_raised = True
            assert zero_win_raised, "run_lfm3_attention must reject sliding_window == 0 on sliding layers"

            tree_state = init_lfm3_state(model, 1)
            forward_lfm3_target(model, tree_state, tokens[:4], None, True)
            assert tree_state.seq_len == 4
            tree_out = forward_lfm3_target(model, tree_state, verify_tree.tokens, verify_tree, True)
            assert tree_state.seq_len == 4
            assert tuple(tree_out.logits.shape) == (1, 4, vocab_size)
            assert tree_out.tapped_hidden is not None
            assert tuple(tree_out.tapped_hidden.shape) == (1, 4, tap_dim)
            tree_logits = np.frombuffer(tree_out.logits.to_bytes(), dtype=np.float32).reshape(4, vocab_size)
            tree_taps = np.frombuffer(tree_out.tapped_hidden.to_bytes(), dtype=np.float32).reshape(4, tap_dim)
            assert np.all(np.isfinite(tree_logits)), "tree_logits contains NaN/Inf"
            cpu_tree_logits = tree_logits.copy()
            for tree_row, full_pos in ((0, 4), (1, 5), (3, 6)):
                parity_checks.append((tree_logits[tree_row], full_logits[full_pos], 1e-3, 0.9999, f"tree verify logits row {tree_row} vs pos {full_pos}"))
                parity_checks.append((tree_taps[tree_row], full_taps[full_pos], 1e-3, 0.9999, f"tree verify taps row {tree_row} vs pos {full_pos}"))

            pos_mismatch_raised = False
            try:
                rollback_lfm3_state(model, tree_state, 3, [0, 1, 3])
            except ValueError:
                pos_mismatch_raised = True
            assert pos_mismatch_raised, "rollback_lfm3_state must raise ValueError when pos0 != state.seq_len"
            assert tree_state.seq_len == 4

            oob_raised = False
            try:
                rollback_lfm3_state(model, tree_state, 4, [0, 1, 99])
            except IndexError:
                oob_raised = True
            assert oob_raised, "rollback_lfm3_state must reject out-of-bounds accepted_path without mutating state"
            assert tree_state.seq_len == 4

            rollback_lfm3_state(model, tree_state, 4, [0, 1, 3])
            assert tree_state.seq_len == 7
            post_rb_out = forward_lfm3_target(model, tree_state, [tokens[7]], None, True)
            assert tree_state.seq_len == 8
            assert tuple(post_rb_out.logits.shape) == (1, 1, vocab_size)
            assert post_rb_out.tapped_hidden is not None
            post_rb_logits = np.frombuffer(post_rb_out.logits.to_bytes(), dtype=np.float32).reshape(vocab_size)
            post_rb_taps = np.frombuffer(post_rb_out.tapped_hidden.to_bytes(), dtype=np.float32).reshape(tap_dim)
            cpu_post_rb_logits = post_rb_logits.copy()
            parity_checks.append((post_rb_logits, full_logits[7], 1e-3, 0.9999, "post-rollback decode logits pos 7"))
            parity_checks.append((post_rb_taps, full_taps[7], 1e-3, 0.9999, "post-rollback decode taps pos 7"))
        else:
            igpu_state = init_lfm3_state(model, 1)
            igpu_tree_state = init_lfm3_state(model, 1)
            synchronize_device("igpu")
            fire.reset_execution_stats()
            igpu_pre_out = forward_lfm3_target(model, igpu_state, tokens[:4], None, True)
            igpu_dec_out = forward_lfm3_target(model, igpu_state, tokens[4:5], None, True)
            forward_lfm3_target(model, igpu_tree_state, tokens[:4], None, True)
            igpu_tree_out = forward_lfm3_target(
                model, igpu_tree_state, verify_tree.tokens, verify_tree, True
            )
            assert igpu_tree_state.seq_len == 4
            assert tuple(igpu_tree_out.logits.shape) == (1, 4, vocab_size)
            rollback_lfm3_state(model, igpu_tree_state, 4, [0, 1, 3])
            assert igpu_tree_state.seq_len == 7
            igpu_post_rb_out = forward_lfm3_target(model, igpu_tree_state, [tokens[7]], None, True)
            assert igpu_tree_state.seq_len == 8
            assert tuple(igpu_post_rb_out.logits.shape) == (1, 1, vocab_size)
            synchronize_device("igpu")
            igpu_mem = query_memory_stats("igpu")
            assert igpu_mem.device == "igpu"
            assert igpu_mem.cpu_fallback_ops == 0, (
                f"expected zero cpu_fallback_ops on igpu LFM3 prefill+decode+tree+rollback, "
                f"got {igpu_mem.cpu_fallback_ops}"
            )
            igpu_pre_cpu = transfer_stage_activation(igpu_pre_out.logits, "cpu")
            igpu_dec_cpu = transfer_stage_activation(igpu_dec_out.logits, "cpu")
            igpu_tree_cpu = transfer_stage_activation(igpu_tree_out.logits, "cpu")
            igpu_post_rb_cpu = transfer_stage_activation(igpu_post_rb_out.logits, "cpu")
            igpu_pre_logits = np.frombuffer(igpu_pre_cpu.to_bytes(), dtype=np.float32).reshape(4, vocab_size)
            igpu_dec_logits = np.frombuffer(igpu_dec_cpu.to_bytes(), dtype=np.float32).reshape(vocab_size)
            igpu_tree_logits = np.frombuffer(igpu_tree_cpu.to_bytes(), dtype=np.float32).reshape(4, vocab_size)
            igpu_post_rb_logits = np.frombuffer(igpu_post_rb_cpu.to_bytes(), dtype=np.float32).reshape(vocab_size)
            assert (
                cpu_pre4_logits is not None
                and cpu_step4_logits is not None
                and cpu_tree_logits is not None
                and cpu_post_rb_logits is not None
            )
            parity_checks.append((igpu_pre_logits, cpu_pre4_logits, 2e-3, 0.9995, "igpu vs cpu prefill-4 logits"))
            parity_checks.append((igpu_dec_logits, cpu_step4_logits, 2e-3, 0.9995, "igpu vs cpu decode step 4 logits"))
            parity_checks.append((igpu_tree_logits, cpu_tree_logits, 2e-3, 0.9995, "igpu vs cpu tree verify logits"))
            parity_checks.append((igpu_post_rb_logits, cpu_post_rb_logits, 2e-3, 0.9995, "igpu vs cpu post-rollback pos 7 logits"))

    for actual, expected, max_tol, min_cos, label in parity_checks:
        assert actual.shape == expected.shape, f"{label}: shape mismatch {actual.shape} vs {expected.shape}"
        assert np.all(np.isfinite(actual)), f"{label}: non-finite actual values"
        assert np.all(np.isfinite(expected)), f"{label}: non-finite expected values"
        max_err = float(np.max(np.abs(actual - expected)))
        a64 = actual.astype(np.float64).reshape(-1)
        b64 = expected.astype(np.float64).reshape(-1)
        denom = float(np.linalg.norm(a64) * np.linalg.norm(b64))
        assert denom > 0.0, f"{label}: zero vector norm"
        cos_sim = float(np.dot(a64, b64) / denom)
        assert max_err <= max_tol, f"{label}: max_abs_err {max_err} exceeded {max_tol}"
        assert cos_sim >= min_cos, f"{label}: cosine {cos_sim} below {min_cos}"
