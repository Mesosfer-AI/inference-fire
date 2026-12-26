// Verifies CLI argument parsing, slash commands, and plain vs DFlash2 streaming turn parity.
use std::fs;
use std::time::{SystemTime, UNIX_EPOCH};

use fire::prelude::{DType, Device, Tensor};
use serde_json::{json, Map, Value};

use lfm3_infer::cli::{handle_slash_command, parse_cli_args, stream_assistant_turn};
use lfm3_infer::distributed::partition_layer_stages;
use lfm3_infer::lfm3::build_zero_tail_rope;
use lfm3_infer::quant::{repack_q4_0_to_fire_int4, unpack_q8_0_to_fire_int8};
use lfm3_infer::tokenizer::load_tokenizer;
use lfm3_infer::types::{
    ChatSession, ChatTurn, DFlash2Config, DFlash2LayerWeights, DFlash2Model, Lfm3AttentionWeights,
    Lfm3Config, Lfm3LayerOperator, Lfm3LayerWeights, Lfm3Model, Lfm3ShortConvWeights, Q8Codebook,
    QuantLinearWeight, SlashAction, TurnSummary,
};

#[test]
fn test_cli_smoke() {
    let to_args =
        |items: &[&str]| -> Vec<String> { items.iter().map(|item| (*item).to_owned()).collect() };

    let defaults = parse_cli_args(&[]).expect("parse_cli_args defaults failed");
    assert_eq!(defaults.model_dir, "models");
    assert_eq!(defaults.device, "auto");
    assert!(!defaults.plain);
    assert_eq!(defaults.prompt, None);
    assert_eq!(defaults.max_tokens, 512);
    assert!(defaults.temperature.abs() <= 1e-6);
    assert_eq!(defaults.top_k, 0);
    assert!((defaults.repeat_penalty - 1.0).abs() <= 1e-6);
    assert!(!defaults.enable_thinking);
    assert_eq!(defaults.tp_size, 1);
    assert_eq!(defaults.telemetry_out, None);
    assert_eq!(defaults.seed, 42);

    let custom = parse_cli_args(&to_args(&[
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
    ]))
    .expect("parse_cli_args custom flags failed");
    assert_eq!(custom.model_dir, "custom_models");
    assert_eq!(custom.device, "cpu");
    assert!(custom.plain);
    assert_eq!(custom.prompt.as_deref(), Some("hello world"));
    assert_eq!(custom.max_tokens, 64);
    assert!((custom.temperature - 0.7).abs() <= 1e-6);
    assert_eq!(custom.top_k, 20);
    assert!((custom.repeat_penalty - 1.15).abs() <= 1e-6);
    assert!(custom.enable_thinking);
    assert_eq!(custom.tp_size, 2);
    assert_eq!(custom.telemetry_out.as_deref(), Some("out/metrics.json"));
    assert_eq!(custom.seed, 99);

    let alias = parse_cli_args(&to_args(&[
        "--think",
        "--no-think",
        "--temperature",
        "0.25",
    ]))
    .expect("parse_cli_args --no-think and --temperature failed");
    assert!(!alias.enable_thinking);
    assert!((alias.temperature - 0.25).abs() <= 1e-6);

    assert!(parse_cli_args(&to_args(&["--unknown-flag"])).is_err());
    assert!(parse_cli_args(&to_args(&["--max-tokens", "0"])).is_err());
    assert!(parse_cli_args(&to_args(&["--temp", "-0.5"])).is_err());
    assert!(parse_cli_args(&to_args(&["--repeat-penalty", "0"])).is_err());
    assert!(parse_cli_args(&to_args(&["--max-tokens"])).is_err());
    assert!(parse_cli_args(&to_args(&["--prompt"])).is_err());
    let help_err =
        parse_cli_args(&to_args(&["--help"])).expect_err("--help must return HELP: error");
    assert!(
        help_err.starts_with("HELP:"),
        "expected --help message to start with 'HELP:', got: {help_err}"
    );

    let mut slash_session = ChatSession {
        args: defaults.clone(),
        history: Vec::new(),
    };
    assert!(!slash_session.args.plain);
    assert_eq!(
        handle_slash_command("/plain", &mut slash_session).expect("/plain toggle 1 failed"),
        SlashAction::TogglePlain
    );
    assert!(slash_session.args.plain);
    assert_eq!(
        handle_slash_command("/plain", &mut slash_session).expect("/plain toggle 2 failed"),
        SlashAction::TogglePlain
    );
    assert!(!slash_session.args.plain);

    assert!(!slash_session.args.enable_thinking);
    assert_eq!(
        handle_slash_command("/think", &mut slash_session).expect("/think toggle 1 failed"),
        SlashAction::ToggleThink
    );
    assert!(slash_session.args.enable_thinking);
    assert_eq!(
        handle_slash_command("/think", &mut slash_session).expect("/think toggle 2 failed"),
        SlashAction::ToggleThink
    );
    assert!(!slash_session.args.enable_thinking);

    slash_session.history.push(ChatTurn {
        role: "user".to_owned(),
        content: "hello".to_owned(),
    });
    slash_session.history.push(ChatTurn {
        role: "assistant".to_owned(),
        content: "world".to_owned(),
    });
    assert_eq!(
        handle_slash_command("/reset", &mut slash_session).expect("/reset failed"),
        SlashAction::Reset
    );
    assert!(slash_session.history.is_empty());

    slash_session.history.push(ChatTurn {
        role: "user".to_owned(),
        content: "before switch".to_owned(),
    });
    assert_eq!(
        handle_slash_command("/device cpu", &mut slash_session).expect("/device cpu failed"),
        SlashAction::SwitchDevice("cpu".to_owned())
    );
    assert_eq!(slash_session.args.device, "cpu");
    assert!(slash_session.history.is_empty());
    assert!(handle_slash_command("/device", &mut slash_session).is_err());

    assert_eq!(
        handle_slash_command("/help", &mut slash_session).expect("/help failed"),
        SlashAction::ShowHelp
    );
    assert_eq!(
        handle_slash_command("/quit", &mut slash_session).expect("/quit failed"),
        SlashAction::Quit
    );
    assert_eq!(
        handle_slash_command("/exit", &mut slash_session).expect("/exit failed"),
        SlashAction::Quit
    );
    assert_eq!(
        handle_slash_command("hello", &mut slash_session).expect("non-slash input failed"),
        SlashAction::Continue
    );
    assert!(handle_slash_command("/bogus", &mut slash_session).is_err());

    let vocab_size = 32usize;
    let hidden_size = 64usize;
    let intermediate_size = 128usize;
    let num_target_layers = 4usize;
    let num_draft_layers = 2usize;
    let num_heads = 4usize;
    let num_kv_heads = 2usize;
    let head_dim = 16usize;
    let block_size = 8usize;
    let conv_group_size = 16usize;
    let selector_rank = 32usize;
    let selector_top_k = 4usize;
    let conv_l_cache = 7usize;
    let sliding_window = 4usize;
    let max_seq_len = 64usize;
    let q_dim = num_heads * head_dim;
    let kv_dim = num_kv_heads * head_dim;
    let conv_proj_out = (hidden_size / conv_group_size) * 4;
    let bos_token_id = 0u32;
    let eos_token_id = 2u32;
    let pad_token_id = 6u32;

    let specials = [
        "<|startoftext|>",
        "<|im_start|>",
        "<|im_end|>",
        "<|endoftext|>",
        "<think>",
        "</think>",
        "<|pad|>",
    ];
    let mut all_tokens: Vec<String> = specials.iter().map(|s| (*s).to_owned()).collect();
    for word in ["user", "assistant", "hello", "world"] {
        all_tokens.push(word.to_owned());
    }
    for idx in 11..vocab_size {
        all_tokens.push(format!("t{idx}"));
    }
    assert_eq!(all_tokens.len(), vocab_size);

    let mut vocab_map = Map::new();
    for (idx, tok) in all_tokens.iter().enumerate() {
        vocab_map.insert(tok.clone(), Value::from(idx as u64));
    }
    let added_tokens: Vec<Value> = specials
        .iter()
        .enumerate()
        .map(|(idx, tok)| {
            json!({
                "id": idx,
                "content": tok,
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": true
            })
        })
        .collect();
    let tok_spec = json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added_tokens,
        "normalizer": null,
        "pre_tokenizer": { "type": "WhitespaceSplit" },
        "post_processor": null,
        "decoder": { "type": "Fuse" },
        "model": {
            "type": "WordLevel",
            "vocab": vocab_map,
            "unk_token": "<|pad|>"
        }
    });

    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system clock before UNIX_EPOCH")
        .as_nanos();
    let tmp_dir = std::env::temp_dir().join(format!(
        "lfm3_infer_cli_smoke_{}_{nonce}",
        std::process::id()
    ));
    fs::create_dir_all(&tmp_dir).expect("failed to create temp directory");
    let tok_path = tmp_dir.join("tokenizer.json");
    let tok_json = serde_json::to_string_pretty(&tok_spec).expect("serialize tokenizer json");
    fs::write(&tok_path, tok_json).expect("failed to write synthetic tokenizer.json");
    let tok_path_str = tok_path
        .to_str()
        .expect("tokenizer path must be valid UTF-8");
    let tokenizer = load_tokenizer(tok_path_str).expect("load_tokenizer failed");

    let q4_scales: [u16; 8] = [
        0x2800, 0xAA00, 0x2600, 0xA800, 0x2A00, 0xA600, 0x2400, 0xA400,
    ];
    let q8_scales: [u16; 4] = [0x2800, 0x2600, 0x2A00, 0x2400];
    let make_q4 = |rows: usize, cols: usize, seed: usize| -> QuantLinearWeight {
        let blocks_per_row = cols / 32;
        let mut raw = Vec::with_capacity(rows * blocks_per_row * 18);
        for blk in 0..(rows * blocks_per_row) {
            let d_bits = q4_scales[(blk + seed) % q4_scales.len()];
            raw.extend_from_slice(&d_bits.to_le_bytes());
            for j in 0..16usize {
                let q_lo = ((blk * 5 + j * 3 + seed + 1) % 16) as u8;
                let q_hi = ((blk * 7 + j * 5 + seed * 2 + 3) % 16) as u8;
                raw.push(q_lo | (q_hi << 4));
            }
        }
        repack_q4_0_to_fire_int4(&raw, rows, cols, Device::Cpu)
            .expect("repack_q4_0_to_fire_int4 failed")
    };
    let make_q8 = |rows: usize, cols: usize, seed: usize| -> Q8Codebook {
        let blocks_per_row = cols / 32;
        let mut raw = Vec::with_capacity(rows * blocks_per_row * 34);
        for blk in 0..(rows * blocks_per_row) {
            let d_bits = q8_scales[(blk + seed) % q8_scales.len()];
            raw.extend_from_slice(&d_bits.to_le_bytes());
            for j in 0..32usize {
                let q = ((blk * 11 + j * 7 + seed) % 63) as i8 - 31;
                raw.push(q as u8);
            }
        }
        unpack_q8_0_to_fire_int8(&raw, rows, cols, Device::Cpu)
            .expect("unpack_q8_0_to_fire_int8 failed")
    };
    let make_norm = |len: usize, seed: usize| -> Tensor {
        let vals: Vec<f32> = (0..len)
            .map(|i| 0.85 + (((seed * 7 + i * 5) % 13) as f32) * 0.025)
            .collect();
        Tensor::from_f32(&vals, &[len], Device::Cpu).expect("from_f32 norm failed")
    };

    let emb_f32: Vec<f32> = (0..(vocab_size * hidden_size))
        .map(|i| {
            let v = i / hidden_size;
            let d = i % hidden_size;
            let scale = if v < 7 { 0.005 } else { 0.04 };
            ((((v * 29 + d * 13 + (v * d * 3) % 17 + 5) % 41) as f32) - 20.0) * scale
        })
        .collect();
    let token_embd = Tensor::from_f32(&emb_f32, &[vocab_size, hidden_size], Device::Cpu)
        .expect("from_f32 token_embd failed")
        .to_dtype(DType::F16)
        .expect("token_embd to_dtype F16 failed");

    let layer_types = vec![
        "conv".to_owned(),
        "full_attention".to_owned(),
        "sliding_attention".to_owned(),
        "conv".to_owned(),
    ];
    let target_config = Lfm3Config {
        vocab_size,
        hidden_size,
        intermediate_size,
        num_hidden_layers: num_target_layers,
        num_attention_heads: num_heads,
        num_key_value_heads: num_kv_heads,
        head_dim,
        conv_l_cache,
        sliding_window,
        norm_eps: 1e-5,
        full_rope_theta: 1_000_000.0,
        full_partial_rotary_factor: 0.5,
        sliding_rope_theta: 10_000.0,
        layer_types: layer_types.clone(),
        bos_token_id,
        eos_token_id,
        pad_token_id,
        tie_word_embeddings: true,
        use_sandwich_norm: true,
    };
    let stages = partition_layer_stages(num_target_layers, &[Device::Cpu])
        .expect("partition_layer_stages failed");
    let full_rope = build_zero_tail_rope(max_seq_len, head_dim, 4, 1_000_000.0, Device::Cpu)
        .expect("build full_rope failed");
    let sliding_rope = build_zero_tail_rope(max_seq_len, head_dim, 8, 10_000.0, Device::Cpu)
        .expect("build sliding_rope failed");
    let mut target_layers = Vec::with_capacity(num_target_layers);
    for (layer_idx, layer_type) in layer_types.iter().enumerate() {
        let seed = (layer_idx + 1) * 17;
        let operator = if layer_type == "conv" {
            let mut conv_vals = Vec::with_capacity(hidden_size * conv_l_cache);
            for c in 0..hidden_size {
                for k in 0..conv_l_cache {
                    conv_vals.push(((((c * 7 + k * 13 + seed) % 17) as f32) - 8.0) * 0.05);
                }
            }
            let conv_w = Tensor::from_f32(&conv_vals, &[hidden_size, conv_l_cache], Device::Cpu)
                .expect("from_f32 conv_w failed");
            Lfm3LayerOperator::ShortConv(Lfm3ShortConvWeights {
                in_proj: make_q4(3 * hidden_size, hidden_size, seed + 8),
                conv_w,
                out_proj: make_q4(hidden_size, hidden_size, seed + 9),
            })
        } else {
            Lfm3LayerOperator::Attention(Lfm3AttentionWeights {
                q_proj: make_q4(q_dim, hidden_size, seed + 8),
                k_proj: make_q4(kv_dim, hidden_size, seed + 9),
                v_proj: make_q4(kv_dim, hidden_size, seed + 10),
                gate_proj: make_q4(num_heads, hidden_size, seed + 11),
                o_proj: make_q4(hidden_size, q_dim, seed + 12),
                q_norm: make_norm(head_dim, seed + 13),
                k_norm: make_norm(head_dim, seed + 14),
                is_sliding: layer_type == "sliding_attention",
            })
        };
        target_layers.push(Lfm3LayerWeights {
            layer_idx,
            device: Device::Cpu,
            op_norm: make_norm(hidden_size, seed + 1),
            post_op_norm: make_norm(hidden_size, seed + 2),
            ffn_norm: make_norm(hidden_size, seed + 3),
            post_ffn_norm: make_norm(hidden_size, seed + 4),
            operator,
            w1: make_q4(intermediate_size, hidden_size, seed + 5),
            w3: make_q4(intermediate_size, hidden_size, seed + 6),
            w2: make_q4(hidden_size, intermediate_size, seed + 7),
        });
    }
    let target = Lfm3Model {
        config: target_config,
        stages,
        embed_device: Device::Cpu,
        final_device: Device::Cpu,
        token_embd,
        output_norm: make_norm(hidden_size, 99),
        layers: target_layers,
        full_rope,
        sliding_rope,
        tap_layers: vec![1, 3],
    };

    let mut draft_layers = Vec::with_capacity(num_draft_layers);
    for i in 0..num_draft_layers {
        let seed = 300 + i * 31;
        let mut attn_cb = Vec::with_capacity(2 * 2 * hidden_size);
        let mut ffn_cb = Vec::with_capacity(2 * 2 * hidden_size);
        for s in 0..2usize {
            for t in 0..2usize {
                for c in 0..hidden_size {
                    let base_a = if t == 0 { 0.96 } else { 0.04 };
                    let delta_a = ((((s * 7 + t * 11 + c * 3 + seed) % 13) as f32) - 6.0) * 0.015;
                    attn_cb.push(base_a + delta_a);
                    let base_f = if t == 0 { 0.98 } else { -0.02 };
                    let delta_f = ((((s * 5 + t * 13 + c * 7 + seed) % 13) as f32) - 6.0) * 0.015;
                    ffn_cb.push(base_f + delta_f);
                }
            }
        }
        draft_layers.push(DFlash2LayerWeights {
            in_norm: make_norm(hidden_size, seed + 1),
            post_norm: make_norm(hidden_size, seed + 2),
            q_proj: make_q4(q_dim, hidden_size, seed + 3),
            k_proj: make_q4(kv_dim, hidden_size, seed + 4),
            v_proj: make_q4(kv_dim, hidden_size, seed + 5),
            o_proj: make_q4(hidden_size, q_dim, seed + 6),
            q_norm: make_norm(head_dim, seed + 7),
            k_norm: make_norm(head_dim, seed + 8),
            attn_conv_proj: make_q4(conv_proj_out, hidden_size, seed + 9),
            attn_conv_base: Tensor::from_f32(&attn_cb, &[2, 2, hidden_size], Device::Cpu)
                .expect("from_f32 attn_conv_base failed"),
            mlp_conv_proj: make_q4(conv_proj_out, hidden_size, seed + 10),
            mlp_conv_base: Tensor::from_f32(&ffn_cb, &[2, 2, hidden_size], Device::Cpu)
                .expect("from_f32 mlp_conv_base failed"),
            w1: make_q4(intermediate_size, hidden_size, seed + 11),
            w3: make_q4(intermediate_size, hidden_size, seed + 12),
            w2: make_q4(hidden_size, intermediate_size, seed + 13),
        });
    }
    let dflash = DFlash2Model {
        config: DFlash2Config {
            hidden_size,
            intermediate_size,
            num_hidden_layers: num_draft_layers,
            num_attention_heads: num_heads,
            num_key_value_heads: num_kv_heads,
            head_dim,
            block_size,
            target_layer_ids: vec![1, 3],
            rope_theta: 1_000_000.0,
            norm_eps: 1e-5,
            conv_kernel_size: 2,
            conv_group_size,
            selector_rank,
            selector_top_k,
            mask_token_id: pad_token_id,
            vocab_size,
        },
        device: Device::Cpu,
        fc: make_q4(hidden_size, 2 * hidden_size, 201),
        hidden_norm: make_norm(hidden_size, 202),
        final_norm: make_norm(hidden_size, 203),
        layers: draft_layers,
        selector_hidden: make_q4(selector_rank, hidden_size, 204),
        selector_pred: make_q8(vocab_size, selector_rank, 205),
        selector_succ: make_q8(vocab_size, selector_rank, 206),
    };

    let telemetry_path = tmp_dir.join("plain_telemetry.json");
    let telemetry_path_str = telemetry_path
        .to_str()
        .expect("telemetry path must be valid UTF-8")
        .to_owned();

    let mut plain_args = defaults.clone();
    plain_args.device = "cpu".to_owned();
    plain_args.plain = true;
    plain_args.max_tokens = 6;
    plain_args.temperature = 0.0;
    plain_args.telemetry_out = Some(telemetry_path_str);
    let mut plain_session = ChatSession {
        args: plain_args,
        history: Vec::new(),
    };
    let mut plain_buf: Vec<u8> = Vec::new();
    let (plain_text, plain_summary) = stream_assistant_turn(
        &mut plain_session,
        &target,
        Some(&dflash),
        &tokenizer,
        "hello",
        &[Device::Cpu],
        "cpu",
        &mut plain_buf,
    )
    .expect("stream_assistant_turn plain mode failed");

    let plain_stream = String::from_utf8(plain_buf).expect("plain stream must be valid UTF-8");
    assert!(
        plain_stream.contains("[speed]"),
        "plain stream missing '[speed]': {plain_stream}"
    );
    assert!(
        plain_stream.contains("mode=plain"),
        "plain stream missing 'mode=plain': {plain_stream}"
    );
    assert!(
        !plain_stream.contains("accepted="),
        "plain stream must not contain 'accepted=': {plain_stream}"
    );
    assert!(
        !plain_text.is_empty(),
        "plain assistant text must be non-empty"
    );
    assert!(
        plain_stream.contains(&plain_text),
        "plain stream missing streamed assistant text '{plain_text}': {plain_stream}"
    );
    assert!(!plain_summary.speculative);
    assert_eq!(plain_summary.generated_tokens, 6);
    assert_eq!(plain_summary.draft_cycles, 0);
    assert_eq!(plain_session.history.len(), 2);
    assert_eq!(plain_session.history[0].role, "user");
    assert_eq!(plain_session.history[0].content, "hello");
    assert_eq!(plain_session.history[1].role, "assistant");
    assert_eq!(plain_session.history[1].content, plain_text);
    assert!(
        telemetry_path.is_file(),
        "telemetry JSON file missing at {}",
        telemetry_path.display()
    );
    let raw_tel = fs::read_to_string(&telemetry_path).expect("failed to read telemetry JSON");
    let parsed_tel: TurnSummary =
        serde_json::from_str(&raw_tel).expect("failed to parse telemetry JSON");
    assert!(!parsed_tel.speculative);
    assert_eq!(parsed_tel.generated_tokens, plain_summary.generated_tokens);

    let mut spec_args = defaults;
    spec_args.device = "cpu".to_owned();
    spec_args.plain = false;
    spec_args.max_tokens = 6;
    spec_args.temperature = 0.0;
    spec_args.telemetry_out = None;
    let mut spec_session = ChatSession {
        args: spec_args,
        history: Vec::new(),
    };
    let mut spec_buf: Vec<u8> = Vec::new();
    let (spec_text, spec_summary) = stream_assistant_turn(
        &mut spec_session,
        &target,
        Some(&dflash),
        &tokenizer,
        "hello",
        &[Device::Cpu],
        "cpu",
        &mut spec_buf,
    )
    .expect("stream_assistant_turn dflash2 mode failed");

    let spec_stream = String::from_utf8(spec_buf).expect("spec stream must be valid UTF-8");
    assert!(
        spec_stream.contains("[speed]"),
        "dflash2 stream missing '[speed]': {spec_stream}"
    );
    assert!(
        spec_stream.contains("mode=dflash2"),
        "dflash2 stream missing 'mode=dflash2': {spec_stream}"
    );
    assert!(
        spec_stream.contains("accepted="),
        "dflash2 stream missing 'accepted=': {spec_stream}"
    );
    assert!(
        spec_stream.contains(&spec_text),
        "dflash2 stream missing streamed assistant text '{spec_text}': {spec_stream}"
    );
    assert!(spec_summary.speculative);
    assert!(
        spec_summary.draft_cycles > 0,
        "expected draft_cycles > 0 in dflash2 mode, got {}",
        spec_summary.draft_cycles
    );
    assert_eq!(
        spec_summary.generated_tokens,
        plain_summary.generated_tokens
    );
    assert_eq!(spec_session.history.len(), 2);
    assert_eq!(spec_session.history[0].role, "user");
    assert_eq!(spec_session.history[0].content, "hello");
    assert_eq!(spec_session.history[1].role, "assistant");
    assert_eq!(spec_session.history[1].content, spec_text);
    assert_eq!(
        spec_text, plain_text,
        "greedy DFlash2 assistant text must match Plain text exactly"
    );

    drop(tokenizer);
    fs::remove_dir_all(&tmp_dir).expect("failed to remove temp directory");
}
