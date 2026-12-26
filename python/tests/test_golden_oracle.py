# Verify deterministic plain vs DFlash2 golden oracle parity, iGPU zero-fallback, and snapshot export.
from __future__ import annotations

import json
import os
import struct
from pathlib import Path

import fire
import numpy as np

from lfm3_infer.device import detect_available_devices, query_memory_stats, synchronize_device
from lfm3_infer.dflash2 import (
    build_dflash2_conditioning,
    propose_draft_block,
    verify_draft_tokens,
)
from lfm3_infer.distributed import partition_layer_stages, transfer_stage_activation
from lfm3_infer.lfm3 import build_zero_tail_rope, forward_lfm3_target, init_lfm3_state
from lfm3_infer.quant import repack_q4_0_to_fire_int4, unpack_q8_0_to_fire_int8
from lfm3_infer.types import (
    DFlash2Config,
    DFlash2LayerWeights,
    DFlash2Model,
    DFlash2State,
    Lfm3AttentionWeights,
    Lfm3Config,
    Lfm3LayerWeights,
    Lfm3Model,
    Lfm3ShortConvWeights,
    Q8Codebook,
    QuantLinearWeight,
)


def test_golden_oracle() -> None:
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
    sliding_window = 6
    max_seq_len = 64
    rope_theta_full = 10_000.0
    rope_theta_sliding = 1_000.0
    dflash_rope_theta = 10_000.0
    partial_rotary_factor = 0.5
    full_rot_pairs = 4
    sliding_rot_pairs = 8
    norm_eps = 1e-5
    q_dim = num_heads * head_dim
    kv_dim = num_kv_heads * head_dim
    conv_proj_out = (hidden_size // conv_group_size) * 4
    layer_types = ["conv", "full_attention", "sliding_attention", "conv"]
    tap_layers = [1, 3]
    prompt = [1, 5, 9, 13]
    gen_tokens = 10
    q4_scales = (0x2800, 0xAA00, 0x2600, 0xA800, 0x2A00, 0xA600, 0x2400, 0xA400)
    q8_scales = (0x2800, 0x2600, 0x2A00, 0x2400)

    emb_f32 = np.array(
        [
            np.float32((((v * hidden_size + d) * 17 + (v * d) % 7 + 31) % 29) - 14) / np.float32(128.0)
            for v in range(vocab_size)
            for d in range(hidden_size)
        ],
        dtype=np.float32,
    ).reshape(vocab_size, hidden_size)
    emb_f16_bytes = np.ascontiguousarray(emb_f32.astype(np.float16)).tobytes()

    norm_specs: list[tuple[str, int, str, int, int]] = [
        ("tg", -1, "output_norm", hidden_size, 99),
        ("df", -1, "hidden_norm", hidden_size, 202),
        ("df", -1, "final_norm", hidden_size, 203),
    ]
    centered_specs: list[tuple[int, str, tuple[int, ...], int]] = []
    q4_specs: list[tuple[str, int, str, int, int, int]] = [
        ("df", -1, "fc", hidden_size, 2 * hidden_size, 201),
        ("df", -1, "selector_hidden", selector_rank, hidden_size, 204),
    ]

    for li, lt in enumerate(layer_types):
        tag = (li + 1) * 20
        norm_specs.extend(
            [
                ("tg", li, "op_norm", hidden_size, tag + 1),
                ("tg", li, "post_op_norm", hidden_size, tag + 2),
                ("tg", li, "ffn_norm", hidden_size, tag + 3),
                ("tg", li, "post_ffn_norm", hidden_size, tag + 4),
            ]
        )
        q4_specs.extend(
            [
                ("tg", li, "w1", intermediate_size, hidden_size, tag + 5),
                ("tg", li, "w3", intermediate_size, hidden_size, tag + 6),
                ("tg", li, "w2", hidden_size, intermediate_size, tag + 7),
            ]
        )
        if lt == "conv":
            q4_specs.extend(
                [
                    ("tg", li, "in_proj", 3 * hidden_size, hidden_size, tag + 8),
                    ("tg", li, "out_proj", hidden_size, hidden_size, tag + 9),
                ]
            )
            centered_specs.append((li, "conv_w", (hidden_size, conv_l_cache), tag + 10))
        else:
            q4_specs.extend(
                [
                    ("tg", li, "q_proj", q_dim, hidden_size, tag + 8),
                    ("tg", li, "k_proj", kv_dim, hidden_size, tag + 9),
                    ("tg", li, "v_proj", kv_dim, hidden_size, tag + 10),
                    ("tg", li, "gate_proj", num_heads, hidden_size, tag + 11),
                    ("tg", li, "o_proj", hidden_size, q_dim, tag + 12),
                ]
            )
            norm_specs.extend(
                [
                    ("tg", li, "q_norm", head_dim, tag + 13),
                    ("tg", li, "k_norm", head_dim, tag + 14),
                ]
            )

    for di in range(num_draft_layers):
        d_tag = 300 + di * 30
        norm_specs.extend(
            [
                ("df", di, "in_norm", hidden_size, d_tag + 1),
                ("df", di, "post_norm", hidden_size, d_tag + 2),
                ("df", di, "q_norm", head_dim, d_tag + 7),
                ("df", di, "k_norm", head_dim, d_tag + 8),
            ]
        )
        q4_specs.extend(
            [
                ("df", di, "q_proj", q_dim, hidden_size, d_tag + 3),
                ("df", di, "k_proj", kv_dim, hidden_size, d_tag + 4),
                ("df", di, "v_proj", kv_dim, hidden_size, d_tag + 5),
                ("df", di, "o_proj", hidden_size, q_dim, d_tag + 6),
                ("df", di, "attn_conv_proj", conv_proj_out, hidden_size, d_tag + 9),
                ("df", di, "mlp_conv_proj", conv_proj_out, hidden_size, d_tag + 10),
                ("df", di, "w1", intermediate_size, hidden_size, d_tag + 11),
                ("df", di, "w3", intermediate_size, hidden_size, d_tag + 12),
                ("df", di, "w2", hidden_size, intermediate_size, d_tag + 13),
            ]
        )

    norm_raw: dict[tuple[str, int, str], tuple[bytes, tuple[int, ...]]] = {}
    for kind, idx, name, length, tag in norm_specs:
        arr = np.array(
            [
                np.float32(128 + (((i * 17 + tag * 31) % 29) - 14)) / np.float32(128.0)
                for i in range(length)
            ],
            dtype=np.float32,
        )
        norm_raw[(kind, idx, name)] = (arr.tobytes(), (length,))

    conv_w_raw: dict[int, tuple[bytes, tuple[int, ...]]] = {}
    for li, _name, shape, tag in centered_specs:
        total = shape[0] * shape[1]
        arr = np.array(
            [
                np.float32((((i * 17 + tag * 31) % 29) - 14)) / np.float32(128.0)
                for i in range(total)
            ],
            dtype=np.float32,
        )
        conv_w_raw[li] = (arr.tobytes(), shape)

    conv_base_raw: dict[tuple[int, str], bytes] = {}
    for di in range(num_draft_layers):
        d_tag = 300 + di * 30
        attn_arr = np.array(
            [
                np.float32(
                    (240 if t == 0 else 16)
                    + (((((s * 2 + t) * hidden_size + c) * 17 + (d_tag + 14) * 31) % 29) - 14)
                )
                / np.float32(256.0)
                for s in range(2)
                for t in range(2)
                for c in range(hidden_size)
            ],
            dtype=np.float32,
        )
        mlp_arr = np.array(
            [
                np.float32(
                    (248 if t == 0 else -8)
                    + (((((s * 2 + t) * hidden_size + c) * 17 + (d_tag + 15) * 31) % 29) - 14)
                )
                / np.float32(256.0)
                for s in range(2)
                for t in range(2)
                for c in range(hidden_size)
            ],
            dtype=np.float32,
        )
        conv_base_raw[(di, "attn")] = attn_arr.tobytes()
        conv_base_raw[(di, "mlp")] = mlp_arr.tobytes()

    q4_raw: dict[tuple[str, int, str], tuple[bytes, int, int]] = {}
    for kind, idx, name, rows, cols, tag in q4_specs:
        bpr = cols // 32
        buf = bytearray()
        for blk in range(rows * bpr):
            buf.extend(struct.pack("<H", q4_scales[(blk + tag) % len(q4_scales)]))
            for j in range(16):
                q_lo = (blk * 5 + j * 3 + tag + 1) % 16
                q_hi = (blk * 7 + j * 5 + tag * 2 + 3) % 16
                buf.append(q_lo | (q_hi << 4))
        q4_raw[(kind, idx, name)] = (bytes(buf), rows, cols)

    q8_raw: dict[str, bytes] = {}
    for cname, tag in (("pred", 205), ("succ", 206)):
        bpr = selector_rank // 32
        buf = bytearray()
        for blk in range(vocab_size * bpr):
            buf.extend(struct.pack("<H", q8_scales[(blk + tag) % len(q8_scales)]))
            for j in range(32):
                buf.append((((blk * 11 + j * 7 + tag) % 63) - 31) & 0xFF)
        q8_raw[cname] = bytes(buf)

    available = detect_available_devices()
    assert "cpu" in available, f"detect_available_devices must include cpu, got {available!r}"
    target_devices = ["cpu", "igpu"] if "igpu" in available else ["cpu"]

    plain_tokens: list[int] = []
    dflash2_tokens: list[int] = []
    plain_final_logits: list[float] = []
    dflash2_final_logits: list[float] = []
    igpu_checked = False
    igpu_tokens: list[int] = []
    igpu_cpu_fallback_ops = 0

    for device in target_devices:
        token_embd = fire.from_bytes(emb_f16_bytes, (vocab_size, hidden_size), dtype="f16", device=device)
        out_b, out_s = norm_raw[("tg", -1, "output_norm")]
        output_norm = fire.from_bytes(out_b, out_s, dtype="f32", device=device)
        full_rope = build_zero_tail_rope(max_seq_len, head_dim, full_rot_pairs, rope_theta_full, device)
        sliding_rope = build_zero_tail_rope(
            max_seq_len, head_dim, sliding_rot_pairs, rope_theta_sliding, device
        )

        q4_dev: dict[tuple[str, int, str], QuantLinearWeight] = {}
        for key, (raw_b, rows, cols) in q4_raw.items():
            q4_dev[key] = repack_q4_0_to_fire_int4(raw_b, rows, cols, device=device)
        q8_dev: dict[str, Q8Codebook] = {
            cname: unpack_q8_0_to_fire_int8(raw_b, vocab_size, selector_rank, device=device)
            for cname, raw_b in q8_raw.items()
        }

        target_layers: list[Lfm3LayerWeights] = []
        for li, lt in enumerate(layer_types):
            op_b, op_s = norm_raw[("tg", li, "op_norm")]
            pop_b, pop_s = norm_raw[("tg", li, "post_op_norm")]
            fn_b, fn_s = norm_raw[("tg", li, "ffn_norm")]
            pfn_b, pfn_s = norm_raw[("tg", li, "post_ffn_norm")]
            if lt == "conv":
                cw_b, cw_s = conv_w_raw[li]
                operator: Lfm3ShortConvWeights | Lfm3AttentionWeights = Lfm3ShortConvWeights(
                    in_proj=q4_dev[("tg", li, "in_proj")],
                    conv_w=fire.from_bytes(cw_b, cw_s, dtype="f32", device=device),
                    out_proj=q4_dev[("tg", li, "out_proj")],
                )
            else:
                qn_b, qn_s = norm_raw[("tg", li, "q_norm")]
                kn_b, kn_s = norm_raw[("tg", li, "k_norm")]
                operator = Lfm3AttentionWeights(
                    q_proj=q4_dev[("tg", li, "q_proj")],
                    k_proj=q4_dev[("tg", li, "k_proj")],
                    v_proj=q4_dev[("tg", li, "v_proj")],
                    gate_proj=q4_dev[("tg", li, "gate_proj")],
                    o_proj=q4_dev[("tg", li, "o_proj")],
                    q_norm=fire.from_bytes(qn_b, qn_s, dtype="f32", device=device),
                    k_norm=fire.from_bytes(kn_b, kn_s, dtype="f32", device=device),
                    is_sliding=(lt == "sliding_attention"),
                )
            target_layers.append(
                Lfm3LayerWeights(
                    layer_idx=li,
                    device=device,
                    op_norm=fire.from_bytes(op_b, op_s, dtype="f32", device=device),
                    post_op_norm=fire.from_bytes(pop_b, pop_s, dtype="f32", device=device),
                    ffn_norm=fire.from_bytes(fn_b, fn_s, dtype="f32", device=device),
                    post_ffn_norm=fire.from_bytes(pfn_b, pfn_s, dtype="f32", device=device),
                    operator=operator,
                    w1=q4_dev[("tg", li, "w1")],
                    w3=q4_dev[("tg", li, "w3")],
                    w2=q4_dev[("tg", li, "w2")],
                )
            )

        target = Lfm3Model(
            config=Lfm3Config(
                vocab_size=vocab_size,
                hidden_size=hidden_size,
                intermediate_size=intermediate_size,
                num_hidden_layers=num_target_layers,
                num_attention_heads=num_heads,
                num_key_value_heads=num_kv_heads,
                head_dim=head_dim,
                conv_l_cache=conv_l_cache,
                sliding_window=sliding_window,
                norm_eps=norm_eps,
                full_rope_theta=rope_theta_full,
                full_partial_rotary_factor=partial_rotary_factor,
                sliding_rope_theta=rope_theta_sliding,
                layer_types=list(layer_types),
                bos_token_id=1,
                eos_token_id=31,
                pad_token_id=mask_token_id,
                tie_word_embeddings=True,
                use_sandwich_norm=True,
            ),
            stages=partition_layer_stages(num_target_layers, [device]),
            embed_device=device,
            final_device=device,
            token_embd=token_embd,
            output_norm=output_norm,
            layers=target_layers,
            full_rope=full_rope,
            sliding_rope=sliding_rope,
            tap_layers=list(tap_layers),
        )

        draft_layers: list[DFlash2LayerWeights] = []
        for di in range(num_draft_layers):
            in_b, in_s = norm_raw[("df", di, "in_norm")]
            post_b, post_s = norm_raw[("df", di, "post_norm")]
            qn_b, qn_s = norm_raw[("df", di, "q_norm")]
            kn_b, kn_s = norm_raw[("df", di, "k_norm")]
            draft_layers.append(
                DFlash2LayerWeights(
                    in_norm=fire.from_bytes(in_b, in_s, dtype="f32", device=device),
                    post_norm=fire.from_bytes(post_b, post_s, dtype="f32", device=device),
                    q_proj=q4_dev[("df", di, "q_proj")],
                    k_proj=q4_dev[("df", di, "k_proj")],
                    v_proj=q4_dev[("df", di, "v_proj")],
                    o_proj=q4_dev[("df", di, "o_proj")],
                    q_norm=fire.from_bytes(qn_b, qn_s, dtype="f32", device=device),
                    k_norm=fire.from_bytes(kn_b, kn_s, dtype="f32", device=device),
                    attn_conv_proj=q4_dev[("df", di, "attn_conv_proj")],
                    attn_conv_base=fire.from_bytes(
                        conv_base_raw[(di, "attn")], (2, 2, hidden_size), dtype="f32", device=device
                    ),
                    mlp_conv_proj=q4_dev[("df", di, "mlp_conv_proj")],
                    mlp_conv_base=fire.from_bytes(
                        conv_base_raw[(di, "mlp")], (2, 2, hidden_size), dtype="f32", device=device
                    ),
                    w1=q4_dev[("df", di, "w1")],
                    w3=q4_dev[("df", di, "w3")],
                    w2=q4_dev[("df", di, "w2")],
                )
            )

        hn_b, hn_s = norm_raw[("df", -1, "hidden_norm")]
        fn_b, fn_s = norm_raw[("df", -1, "final_norm")]
        dflash = DFlash2Model(
            config=DFlash2Config(
                hidden_size=hidden_size,
                intermediate_size=intermediate_size,
                num_hidden_layers=num_draft_layers,
                num_attention_heads=num_heads,
                num_key_value_heads=num_kv_heads,
                head_dim=head_dim,
                block_size=block_size,
                target_layer_ids=list(tap_layers),
                rope_theta=dflash_rope_theta,
                norm_eps=norm_eps,
                conv_kernel_size=conv_kernel_size,
                conv_group_size=conv_group_size,
                selector_rank=selector_rank,
                selector_top_k=selector_top_k,
                mask_token_id=mask_token_id,
                vocab_size=vocab_size,
            ),
            device=device,
            fc=q4_dev[("df", -1, "fc")],
            hidden_norm=fire.from_bytes(hn_b, hn_s, dtype="f32", device=device),
            final_norm=fire.from_bytes(fn_b, fn_s, dtype="f32", device=device),
            layers=draft_layers,
            selector_hidden=q4_dev[("df", -1, "selector_hidden")],
            selector_pred=q8_dev["pred"],
            selector_succ=q8_dev["succ"],
        )

        if device == "cpu":
            plain_state = init_lfm3_state(target, 1)
            plain_pre = forward_lfm3_target(target, plain_state, prompt, None, True)
            plain_pre_logits = np.frombuffer(plain_pre.logits.to_bytes(), dtype=np.float32).reshape(
                len(prompt), vocab_size
            )
            assert np.all(np.isfinite(plain_pre_logits)), "plain prefill logits contain NaN/Inf"
            plain_all = [int(np.argmax(plain_pre_logits[len(prompt) - 1]))]
            for _ in range(1, gen_tokens):
                step_out = forward_lfm3_target(target, plain_state, [plain_all[-1]], None, False)
                step_logits = np.frombuffer(step_out.logits.to_bytes(), dtype=np.float32).reshape(vocab_size)
                assert np.all(np.isfinite(step_logits)), "plain decode logits contain NaN/Inf"
                plain_all.append(int(np.argmax(step_logits)))
            assert len(plain_all) == gen_tokens
            plain_tokens = list(plain_all)

            spec_state = init_lfm3_state(target, 1)
            df_state = DFlash2State(
                ctx_k=[None] * num_draft_layers,
                ctx_v=[None] * num_draft_layers,
                ctx_len=0,
            )
            spec_pre = forward_lfm3_target(target, spec_state, prompt, None, True)
            assert spec_pre.tapped_hidden is not None
            build_dflash2_conditioning(dflash, df_state, spec_pre.tapped_hidden)
            assert spec_state.seq_len == len(prompt)
            assert df_state.ctx_len == len(prompt)
            spec_pre_logits = np.frombuffer(spec_pre.logits.to_bytes(), dtype=np.float32).reshape(
                len(prompt), vocab_size
            )
            assert np.all(np.isfinite(spec_pre_logits)), "spec prefill logits contain NaN/Inf"
            anchor_token = int(np.argmax(spec_pre_logits[len(prompt) - 1]))
            spec_all = [anchor_token]
            history = list(prompt) + [anchor_token]

            cycles = 0
            while len(spec_all) < gen_tokens:
                assert cycles < 20, "CPU DFlash2 speculative loop exceeded 20 cycles"
                cycles += 1
                prop = propose_draft_block(dflash, df_state, target.token_embd, anchor_token)
                res = verify_draft_tokens(
                    target, spec_state, dflash, df_state, prop, history, 0.0, 0, 1.0, 42
                )
                assert spec_state.seq_len == df_state.ctx_len
                spec_all.extend(res.accepted_tokens)
                spec_all.append(res.bonus_token)
                history.extend(res.accepted_tokens)
                history.append(res.bonus_token)
                anchor_token = res.bonus_token

            dflash2_tokens = list(spec_all[:gen_tokens])
            assert plain_tokens == dflash2_tokens, (
                f"greedy token mismatch: plain={plain_tokens!r} vs dflash2={dflash2_tokens!r}"
            )

            while len(plain_all) < len(spec_all):
                step_out = forward_lfm3_target(target, plain_state, [plain_all[-1]], None, False)
                step_logits = np.frombuffer(step_out.logits.to_bytes(), dtype=np.float32).reshape(vocab_size)
                assert np.all(np.isfinite(step_logits)), "plain alignment logits contain NaN/Inf"
                plain_all.append(int(np.argmax(step_logits)))
            assert plain_all == spec_all
            assert plain_state.seq_len == spec_state.seq_len
            assert spec_state.seq_len == df_state.ctx_len

            plain_extra = forward_lfm3_target(target, plain_state, [anchor_token], None, False)
            spec_extra = forward_lfm3_target(target, spec_state, [anchor_token], None, False)
            plain_extra_np = np.frombuffer(plain_extra.logits.to_bytes(), dtype=np.float32).reshape(vocab_size)
            spec_extra_np = np.frombuffer(spec_extra.logits.to_bytes(), dtype=np.float32).reshape(vocab_size)
            assert np.all(np.isfinite(plain_extra_np)), "plain_final_logits contain NaN/Inf"
            assert np.all(np.isfinite(spec_extra_np)), "dflash2_final_logits contain NaN/Inf"

            max_err = float(np.max(np.abs(spec_extra_np - plain_extra_np)))
            a64 = spec_extra_np.astype(np.float64)
            b64 = plain_extra_np.astype(np.float64)
            denom = float(np.linalg.norm(a64) * np.linalg.norm(b64))
            assert denom > 0.0, "zero norm in final logits"
            cos_sim = float(np.dot(a64, b64) / denom)
            assert max_err <= 5e-4, f"final logits max_abs_err {max_err} > 5e-4"
            assert cos_sim >= 0.9999, f"final logits cosine {cos_sim} < 0.9999"

            plain_final_logits = [float(v) for v in plain_extra_np.tolist()]
            dflash2_final_logits = [float(v) for v in spec_extra_np.tolist()]
        else:
            igpu_t_state = init_lfm3_state(target, 1)
            igpu_df_state = DFlash2State(
                ctx_k=[None] * num_draft_layers,
                ctx_v=[None] * num_draft_layers,
                ctx_len=0,
            )
            synchronize_device("igpu")
            fire.reset_execution_stats()

            igpu_pre = forward_lfm3_target(target, igpu_t_state, prompt, None, True)
            assert igpu_pre.tapped_hidden is not None
            build_dflash2_conditioning(dflash, igpu_df_state, igpu_pre.tapped_hidden)
            igpu_pre_cpu = transfer_stage_activation(igpu_pre.logits, "cpu")
            igpu_pre_logits = np.frombuffer(igpu_pre_cpu.to_bytes(), dtype=np.float32).reshape(
                len(prompt), vocab_size
            )
            assert np.all(np.isfinite(igpu_pre_logits)), "igpu prefill logits contain NaN/Inf"
            igpu_anchor = int(np.argmax(igpu_pre_logits[len(prompt) - 1]))
            igpu_all = [igpu_anchor]
            igpu_hist = list(prompt) + [igpu_anchor]

            igpu_cycles = 0
            while len(igpu_all) < gen_tokens:
                assert igpu_cycles < 20, "iGPU DFlash2 speculative loop exceeded 20 cycles"
                igpu_cycles += 1
                prop = propose_draft_block(dflash, igpu_df_state, target.token_embd, igpu_anchor)
                res = verify_draft_tokens(
                    target, igpu_t_state, dflash, igpu_df_state, prop, igpu_hist, 0.0, 0, 1.0, 42
                )
                assert igpu_t_state.seq_len == igpu_df_state.ctx_len
                igpu_all.extend(res.accepted_tokens)
                igpu_all.append(res.bonus_token)
                igpu_hist.extend(res.accepted_tokens)
                igpu_hist.append(res.bonus_token)
                igpu_anchor = res.bonus_token

            synchronize_device("igpu")
            igpu_mem = query_memory_stats("igpu")
            assert igpu_mem.device == "igpu"
            assert igpu_mem.cpu_fallback_ops == 0, (
                f"expected zero cpu_fallback_ops on igpu DFlash2 golden oracle, "
                f"got {igpu_mem.cpu_fallback_ops}"
            )
            igpu_checked = True
            igpu_tokens = list(igpu_all[:gen_tokens])
            igpu_cpu_fallback_ops = int(igpu_mem.cpu_fallback_ops)
            assert igpu_tokens == plain_tokens, (
                f"igpu token mismatch: igpu={igpu_tokens!r} vs plain={plain_tokens!r}"
            )

    oracle_out = os.environ.get("LFM3_ORACLE_OUT", "").strip()
    if oracle_out:
        out_path = Path(oracle_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "runtime": "python",
            "prompt": list(prompt),
            "plain_tokens": plain_tokens,
            "dflash2_tokens": dflash2_tokens,
            "plain_final_logits": plain_final_logits,
            "dflash2_final_logits": dflash2_final_logits,
            "igpu_checked": igpu_checked,
            "igpu_tokens": igpu_tokens,
            "igpu_cpu_fallback_ops": igpu_cpu_fallback_ops,
        }
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
