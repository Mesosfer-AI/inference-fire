# Verify CLI argument parsing, slash commands, and plain vs DFlash2 streaming turn parity.
from __future__ import annotations

import io
import json
import shutil
import struct
import tempfile
from pathlib import Path

import fire
import numpy as np

from lfm3_infer.cli import handle_slash_command, parse_cli_args, stream_assistant_turn
from lfm3_infer.distributed import partition_layer_stages
from lfm3_infer.lfm3 import build_zero_tail_rope
from lfm3_infer.quant import repack_q4_0_to_fire_int4, unpack_q8_0_to_fire_int8
from lfm3_infer.tokenizer import load_tokenizer
from lfm3_infer.types import (
    ChatSession,
    ChatTurn,
    DFlash2Config,
    DFlash2LayerWeights,
    DFlash2Model,
    Lfm3AttentionWeights,
    Lfm3Config,
    Lfm3LayerWeights,
    Lfm3Model,
    Lfm3ShortConvWeights,
    Q8Codebook,
    QuantLinearWeight,
)


def test_cli_smoke() -> None:
    defaults = parse_cli_args([])
    assert defaults.model_dir == "models"
    assert defaults.device == "auto"
    assert defaults.plain is False
    assert defaults.prompt is None
    assert defaults.max_tokens == 512
    assert abs(defaults.temperature - 0.0) <= 1e-6
    assert defaults.top_k == 0
    assert abs(defaults.repeat_penalty - 1.0) <= 1e-6
    assert defaults.enable_thinking is False
    assert defaults.tp_size == 1
    assert defaults.telemetry_out is None
    assert defaults.seed == 42

    custom = parse_cli_args(
        [
            "--model-dir",
            "custom_models",
            "--device",
            "cpu",
            "--plain",
            "--prompt",
            "hello world",
            "--max-tokens",
            "64",
            "--temp",
            "0.7",
            "--top-k",
            "20",
            "--repeat-penalty",
            "1.15",
            "--think",
            "--tp-size",
            "2",
            "--telemetry-out",
            "out/metrics.json",
            "--seed",
            "99",
        ]
    )
    assert custom.model_dir == "custom_models"
    assert custom.device == "cpu"
    assert custom.plain is True
    assert custom.prompt == "hello world"
    assert custom.max_tokens == 64
    assert abs(custom.temperature - 0.7) <= 1e-6
    assert custom.top_k == 20
    assert abs(custom.repeat_penalty - 1.15) <= 1e-6
    assert custom.enable_thinking is True
    assert custom.tp_size == 2
    assert custom.telemetry_out == "out/metrics.json"
    assert custom.seed == 99

    alias = parse_cli_args(["--think", "--no-think", "--temperature", "0.25"])
    assert alias.enable_thinking is False
    assert abs(alias.temperature - 0.25) <= 1e-6

    for bad_args in (
        ["--unknown-flag"],
        ["--max-tokens", "0"],
        ["--temp", "-0.5"],
        ["--repeat-penalty", "0"],
        ["--max-tokens"],
        ["--prompt"],
    ):
        raised = False
        try:
            parse_cli_args(bad_args)
        except ValueError:
            raised = True
        assert raised, f"expected ValueError for invalid CLI args {bad_args!r}"

    help_msg = ""
    try:
        parse_cli_args(["--help"])
    except ValueError as exc:
        help_msg = str(exc)
    assert help_msg.startswith("HELP:"), f"expected --help ValueError starting with 'HELP:', got {help_msg!r}"

    slash_session = ChatSession(args=parse_cli_args([]), history=[])
    assert slash_session.args.plain is False
    act = handle_slash_command("/plain", slash_session)
    assert act.kind == "toggle_plain"
    assert slash_session.args.plain is True
    act = handle_slash_command("/plain", slash_session)
    assert act.kind == "toggle_plain"
    assert slash_session.args.plain is False

    assert slash_session.args.enable_thinking is False
    act = handle_slash_command("/think", slash_session)
    assert act.kind == "toggle_think"
    assert slash_session.args.enable_thinking is True
    act = handle_slash_command("/think", slash_session)
    assert act.kind == "toggle_think"
    assert slash_session.args.enable_thinking is False

    slash_session.history.extend(
        [ChatTurn(role="user", content="hello"), ChatTurn(role="assistant", content="world")]
    )
    act = handle_slash_command("/reset", slash_session)
    assert act.kind == "reset"
    assert slash_session.history == []

    slash_session.history.append(ChatTurn(role="user", content="before switch"))
    act = handle_slash_command("/device cpu", slash_session)
    assert act.kind == "switch_device"
    assert act.device == "cpu"
    assert slash_session.args.device == "cpu"
    assert slash_session.history == []

    bare_dev_raised = False
    try:
        handle_slash_command("/device", slash_session)
    except ValueError:
        bare_dev_raised = True
    assert bare_dev_raised, "expected ValueError for bare '/device'"

    assert handle_slash_command("/help", slash_session).kind == "show_help"
    assert handle_slash_command("/quit", slash_session).kind == "quit"
    assert handle_slash_command("/exit", slash_session).kind == "quit"
    assert handle_slash_command("hello", slash_session).kind == "continue"

    bogus_raised = False
    try:
        handle_slash_command("/bogus", slash_session)
    except ValueError:
        bogus_raised = True
    assert bogus_raised, "expected ValueError for unknown slash command '/bogus'"

    vocab_size = 32
    hidden_size = 64
    intermediate_size = 128
    num_target_layers = 4
    num_draft_layers = 2
    num_heads = 4
    num_kv_heads = 2
    head_dim = 16
    block_size = 8
    conv_group_size = 16
    selector_rank = 32
    selector_top_k = 4
    conv_l_cache = 7
    sliding_window = 4
    max_seq_len = 64
    q_dim = num_heads * head_dim
    kv_dim = num_kv_heads * head_dim
    conv_proj_out = (hidden_size // conv_group_size) * 4
    bos_token_id = 0
    eos_token_id = 2
    pad_token_id = 6

    specials = [
        "<|startoftext|>",
        "<|im_start|>",
        "<|im_end|>",
        "<|endoftext|>",
        "<think>",
        "</think>",
        "<|pad|>",
    ]
    all_tokens = specials + ["user", "assistant", "hello", "world"] + [f"t{i}" for i in range(11, vocab_size)]
    assert len(all_tokens) == vocab_size
    tok_spec = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [
            {
                "id": idx,
                "content": tok,
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            }
            for idx, tok in enumerate(specials)
        ],
        "normalizer": None,
        "pre_tokenizer": {"type": "WhitespaceSplit"},
        "post_processor": None,
        "decoder": {"type": "Fuse"},
        "model": {
            "type": "WordLevel",
            "vocab": {tok: idx for idx, tok in enumerate(all_tokens)},
            "unk_token": "<|pad|>",
        },
    }

    q4_scales = (0x2800, 0xAA00, 0x2600, 0xA800, 0x2A00, 0xA600, 0x2400, 0xA400)
    q8_scales = (0x2800, 0x2600, 0x2A00, 0x2400)
    layer_types = ["conv", "full_attention", "sliding_attention", "conv"]

    emb_f32 = np.array(
        [
            (((v * 29 + d * 13 + (v * d * 3) % 17 + 5) % 41) - 20.0) * (0.005 if v < 7 else 0.04)
            for v in range(vocab_size)
            for d in range(hidden_size)
        ],
        dtype=np.float32,
    ).reshape(vocab_size, hidden_size)
    token_embd = fire.from_bytes(
        np.ascontiguousarray(emb_f32.astype(np.float16)).tobytes(),
        (vocab_size, hidden_size),
        dtype="f16",
        device="cpu",
    )
    output_norm = fire.from_bytes(
        np.array([0.85 + (((99 * 7 + i * 5) % 13) * 0.025) for i in range(hidden_size)], dtype=np.float32).tobytes(),
        (hidden_size,),
        dtype="f32",
        device="cpu",
    )

    q4_weights: dict[tuple[str, int, str], QuantLinearWeight] = {}
    q4_specs: list[tuple[str, int, str, int, int, int]] = [
        ("df", -1, "fc", hidden_size, 2 * hidden_size, 201),
        ("df", -1, "selector_hidden", selector_rank, hidden_size, 204),
    ]
    for li, lt in enumerate(layer_types):
        s = (li + 1) * 17
        q4_specs.extend(
            [
                ("tg", li, "w1", intermediate_size, hidden_size, s + 5),
                ("tg", li, "w3", intermediate_size, hidden_size, s + 6),
                ("tg", li, "w2", hidden_size, intermediate_size, s + 7),
            ]
        )
        if lt == "conv":
            q4_specs.extend(
                [
                    ("tg", li, "in_proj", 3 * hidden_size, hidden_size, s + 8),
                    ("tg", li, "out_proj", hidden_size, hidden_size, s + 9),
                ]
            )
        else:
            q4_specs.extend(
                [
                    ("tg", li, "q_proj", q_dim, hidden_size, s + 8),
                    ("tg", li, "k_proj", kv_dim, hidden_size, s + 9),
                    ("tg", li, "v_proj", kv_dim, hidden_size, s + 10),
                    ("tg", li, "gate_proj", num_heads, hidden_size, s + 11),
                    ("tg", li, "o_proj", hidden_size, q_dim, s + 12),
                ]
            )
    for di in range(num_draft_layers):
        s = 300 + di * 31
        q4_specs.extend(
            [
                ("df", di, "q_proj", q_dim, hidden_size, s + 3),
                ("df", di, "k_proj", kv_dim, hidden_size, s + 4),
                ("df", di, "v_proj", kv_dim, hidden_size, s + 5),
                ("df", di, "o_proj", hidden_size, q_dim, s + 6),
                ("df", di, "attn_conv_proj", conv_proj_out, hidden_size, s + 9),
                ("df", di, "mlp_conv_proj", conv_proj_out, hidden_size, s + 10),
                ("df", di, "w1", intermediate_size, hidden_size, s + 11),
                ("df", di, "w3", intermediate_size, hidden_size, s + 12),
                ("df", di, "w2", hidden_size, intermediate_size, s + 13),
            ]
        )
    for kind, idx, name, rows, cols, seed in q4_specs:
        bpr = cols // 32
        buf = bytearray()
        for blk in range(rows * bpr):
            buf.extend(struct.pack("<H", q4_scales[(blk + seed) % len(q4_scales)]))
            for j in range(16):
                q_lo = (blk * 5 + j * 3 + seed + 1) % 16
                q_hi = (blk * 7 + j * 5 + seed * 2 + 3) % 16
                buf.append(q_lo | (q_hi << 4))
        q4_weights[(kind, idx, name)] = repack_q4_0_to_fire_int4(bytes(buf), rows, cols, device="cpu")

    q8_codebooks: dict[str, Q8Codebook] = {}
    for cname, seed in (("pred", 205), ("succ", 206)):
        bpr = selector_rank // 32
        buf = bytearray()
        for blk in range(vocab_size * bpr):
            buf.extend(struct.pack("<H", q8_scales[(blk + seed) % len(q8_scales)]))
            for j in range(32):
                buf.append((((blk * 11 + j * 7 + seed) % 63) - 31) & 0xFF)
        q8_codebooks[cname] = unpack_q8_0_to_fire_int8(bytes(buf), vocab_size, selector_rank, device="cpu")

    target_layers: list[Lfm3LayerWeights] = []
    for li, lt in enumerate(layer_types):
        s = (li + 1) * 17
        norms = {
            n_name: fire.from_bytes(
                np.array([0.85 + ((((s + off) * 7 + i * 5) % 13) * 0.025) for i in range(hidden_size)], dtype=np.float32).tobytes(),
                (hidden_size,),
                dtype="f32",
                device="cpu",
            )
            for n_name, off in (("op", 1), ("pop", 2), ("fn", 3), ("pfn", 4))
        }
        if lt == "conv":
            conv_arr = np.array(
                [(((c * 7 + k * 13 + s) % 17) - 8.0) * 0.05 for c in range(hidden_size) for k in range(conv_l_cache)],
                dtype=np.float32,
            )
            operator: Lfm3ShortConvWeights | Lfm3AttentionWeights = Lfm3ShortConvWeights(
                in_proj=q4_weights[("tg", li, "in_proj")],
                conv_w=fire.from_bytes(conv_arr.tobytes(), (hidden_size, conv_l_cache), dtype="f32", device="cpu"),
                out_proj=q4_weights[("tg", li, "out_proj")],
            )
        else:
            qn = fire.from_bytes(
                np.array([0.85 + ((((s + 13) * 7 + i * 5) % 13) * 0.025) for i in range(head_dim)], dtype=np.float32).tobytes(),
                (head_dim,),
                dtype="f32",
                device="cpu",
            )
            kn = fire.from_bytes(
                np.array([0.85 + ((((s + 14) * 7 + i * 5) % 13) * 0.025) for i in range(head_dim)], dtype=np.float32).tobytes(),
                (head_dim,),
                dtype="f32",
                device="cpu",
            )
            operator = Lfm3AttentionWeights(
                q_proj=q4_weights[("tg", li, "q_proj")],
                k_proj=q4_weights[("tg", li, "k_proj")],
                v_proj=q4_weights[("tg", li, "v_proj")],
                gate_proj=q4_weights[("tg", li, "gate_proj")],
                o_proj=q4_weights[("tg", li, "o_proj")],
                q_norm=qn,
                k_norm=kn,
                is_sliding=(lt == "sliding_attention"),
            )
        target_layers.append(
            Lfm3LayerWeights(
                layer_idx=li,
                device="cpu",
                op_norm=norms["op"],
                post_op_norm=norms["pop"],
                ffn_norm=norms["fn"],
                post_ffn_norm=norms["pfn"],
                operator=operator,
                w1=q4_weights[("tg", li, "w1")],
                w3=q4_weights[("tg", li, "w3")],
                w2=q4_weights[("tg", li, "w2")],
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
            norm_eps=1e-5,
            full_rope_theta=1_000_000.0,
            full_partial_rotary_factor=0.5,
            sliding_rope_theta=10_000.0,
            layer_types=list(layer_types),
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            tie_word_embeddings=True,
            use_sandwich_norm=True,
        ),
        stages=partition_layer_stages(num_target_layers, ["cpu"]),
        embed_device="cpu",
        final_device="cpu",
        token_embd=token_embd,
        output_norm=output_norm,
        layers=target_layers,
        full_rope=build_zero_tail_rope(max_seq_len, head_dim, 4, 1_000_000.0, "cpu"),
        sliding_rope=build_zero_tail_rope(max_seq_len, head_dim, 8, 10_000.0, "cpu"),
        tap_layers=[1, 3],
    )

    draft_layers: list[DFlash2LayerWeights] = []
    for di in range(num_draft_layers):
        s = 300 + di * 31
        acb = np.array(
            [
                (0.96 if t == 0 else 0.04) + (((si * 7 + t * 11 + c * 3 + s) % 13) - 6.0) * 0.015
                for si in range(2)
                for t in range(2)
                for c in range(hidden_size)
            ],
            dtype=np.float32,
        )
        fcb = np.array(
            [
                (0.98 if t == 0 else -0.02) + (((si * 5 + t * 13 + c * 7 + s) % 13) - 6.0) * 0.015
                for si in range(2)
                for t in range(2)
                for c in range(hidden_size)
            ],
            dtype=np.float32,
        )
        draft_layers.append(
            DFlash2LayerWeights(
                in_norm=fire.from_bytes(
                    np.array([0.85 + ((((s + 1) * 7 + i * 5) % 13) * 0.025) for i in range(hidden_size)], dtype=np.float32).tobytes(),
                    (hidden_size,),
                    dtype="f32",
                    device="cpu",
                ),
                post_norm=fire.from_bytes(
                    np.array([0.85 + ((((s + 2) * 7 + i * 5) % 13) * 0.025) for i in range(hidden_size)], dtype=np.float32).tobytes(),
                    (hidden_size,),
                    dtype="f32",
                    device="cpu",
                ),
                q_proj=q4_weights[("df", di, "q_proj")],
                k_proj=q4_weights[("df", di, "k_proj")],
                v_proj=q4_weights[("df", di, "v_proj")],
                o_proj=q4_weights[("df", di, "o_proj")],
                q_norm=fire.from_bytes(
                    np.array([0.85 + ((((s + 7) * 7 + i * 5) % 13) * 0.025) for i in range(head_dim)], dtype=np.float32).tobytes(),
                    (head_dim,),
                    dtype="f32",
                    device="cpu",
                ),
                k_norm=fire.from_bytes(
                    np.array([0.85 + ((((s + 8) * 7 + i * 5) % 13) * 0.025) for i in range(head_dim)], dtype=np.float32).tobytes(),
                    (head_dim,),
                    dtype="f32",
                    device="cpu",
                ),
                attn_conv_proj=q4_weights[("df", di, "attn_conv_proj")],
                attn_conv_base=fire.from_bytes(acb.tobytes(), (2, 2, hidden_size), dtype="f32", device="cpu"),
                mlp_conv_proj=q4_weights[("df", di, "mlp_conv_proj")],
                mlp_conv_base=fire.from_bytes(fcb.tobytes(), (2, 2, hidden_size), dtype="f32", device="cpu"),
                w1=q4_weights[("df", di, "w1")],
                w3=q4_weights[("df", di, "w3")],
                w2=q4_weights[("df", di, "w2")],
            )
        )

    dflash = DFlash2Model(
        config=DFlash2Config(
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_hidden_layers=num_draft_layers,
            num_attention_heads=num_heads,
            num_key_value_heads=num_kv_heads,
            head_dim=head_dim,
            block_size=block_size,
            target_layer_ids=[1, 3],
            rope_theta=1_000_000.0,
            norm_eps=1e-5,
            conv_kernel_size=2,
            conv_group_size=conv_group_size,
            selector_rank=selector_rank,
            selector_top_k=selector_top_k,
            mask_token_id=pad_token_id,
            vocab_size=vocab_size,
        ),
        device="cpu",
        fc=q4_weights[("df", -1, "fc")],
        hidden_norm=fire.from_bytes(
            np.array([0.85 + (((202 * 7 + i * 5) % 13) * 0.025) for i in range(hidden_size)], dtype=np.float32).tobytes(),
            (hidden_size,),
            dtype="f32",
            device="cpu",
        ),
        final_norm=fire.from_bytes(
            np.array([0.85 + (((203 * 7 + i * 5) % 13) * 0.025) for i in range(hidden_size)], dtype=np.float32).tobytes(),
            (hidden_size,),
            dtype="f32",
            device="cpu",
        ),
        layers=draft_layers,
        selector_hidden=q4_weights[("df", -1, "selector_hidden")],
        selector_pred=q8_codebooks["pred"],
        selector_succ=q8_codebooks["succ"],
    )

    tmp_dir = Path(tempfile.mkdtemp(prefix="lfm3_cli_smoke_"))
    try:
        tok_path = tmp_dir / "tokenizer.json"
        tok_path.write_text(json.dumps(tok_spec), encoding="utf-8")
        tokenizer = load_tokenizer(str(tok_path))

        telemetry_path = tmp_dir / "plain_telemetry.json"
        plain_args = parse_cli_args(
            [
                "--device",
                "cpu",
                "--plain",
                "--max-tokens",
                "6",
                "--temp",
                "0.0",
                "--telemetry-out",
                str(telemetry_path),
            ]
        )
        plain_session = ChatSession(args=plain_args, history=[])
        plain_out = io.StringIO()
        plain_text, plain_summary = stream_assistant_turn(
            plain_session,
            target,
            dflash,
            tokenizer,
            "hello",
            ["cpu"],
            "cpu",
            plain_out,
        )
        plain_stream = plain_out.getvalue()
        assert "[speed]" in plain_stream, f"plain stream missing '[speed]': {plain_stream!r}"
        assert "mode=plain" in plain_stream, f"plain stream missing 'mode=plain': {plain_stream!r}"
        assert "accepted=" not in plain_stream, f"plain stream must not contain 'accepted=': {plain_stream!r}"
        assert plain_text, "plain assistant text must be non-empty"
        assert plain_text in plain_stream, (
            f"plain stream missing streamed assistant text {plain_text!r}: {plain_stream!r}"
        )
        assert plain_summary.speculative is False
        assert plain_summary.generated_tokens == 6
        assert plain_summary.draft_cycles == 0
        assert len(plain_session.history) == 2
        assert plain_session.history[0].role == "user"
        assert plain_session.history[0].content == "hello"
        assert plain_session.history[1].role == "assistant"
        assert plain_session.history[1].content == plain_text
        assert telemetry_path.is_file(), f"telemetry JSON file missing at {telemetry_path}"
        parsed_tel = json.loads(telemetry_path.read_text(encoding="utf-8"))
        assert parsed_tel["speculative"] is False
        assert parsed_tel["generated_tokens"] == plain_summary.generated_tokens

        spec_args = parse_cli_args(["--device", "cpu", "--max-tokens", "6", "--temp", "0.0"])
        spec_session = ChatSession(args=spec_args, history=[])
        spec_out = io.StringIO()
        spec_text, spec_summary = stream_assistant_turn(
            spec_session,
            target,
            dflash,
            tokenizer,
            "hello",
            ["cpu"],
            "cpu",
            spec_out,
        )
        spec_stream = spec_out.getvalue()
        assert "[speed]" in spec_stream, f"dflash2 stream missing '[speed]': {spec_stream!r}"
        assert "mode=dflash2" in spec_stream, f"dflash2 stream missing 'mode=dflash2': {spec_stream!r}"
        assert "accepted=" in spec_stream, f"dflash2 stream missing 'accepted=': {spec_stream!r}"
        assert spec_text in spec_stream, (
            f"dflash2 stream missing streamed assistant text {spec_text!r}: {spec_stream!r}"
        )
        assert spec_summary.speculative is True
        assert spec_summary.draft_cycles > 0, (
            f"expected draft_cycles > 0 in dflash2 mode, got {spec_summary.draft_cycles}"
        )
        assert spec_summary.generated_tokens == plain_summary.generated_tokens
        assert len(spec_session.history) == 2
        assert spec_session.history[0].role == "user"
        assert spec_session.history[0].content == "hello"
        assert spec_session.history[1].role == "assistant"
        assert spec_session.history[1].content == spec_text
        assert spec_text == plain_text, (
            f"greedy DFlash2 assistant text {spec_text!r} != Plain text {plain_text!r}"
        )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
