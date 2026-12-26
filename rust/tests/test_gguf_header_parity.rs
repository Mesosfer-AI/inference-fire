// Verifies GGUF v3 mmap parsing, LFM3 config loading, and chat template rendering.
use std::fs;
use std::time::{SystemTime, UNIX_EPOCH};

use lfm3_infer::gguf::{load_gguf_tensor_raw, load_model_config, open_gguf_mmap};
use lfm3_infer::tokenizer::render_lfm3_chat_template;
use lfm3_infer::types::{ChatTurn, GgufValue};

#[test]
fn test_gguf_header_parity() {
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system clock before UNIX_EPOCH")
        .as_nanos();
    let tmp_dir = std::env::temp_dir().join(format!(
        "lfm3_infer_gguf_parity_{}_{nonce}",
        std::process::id()
    ));
    fs::create_dir_all(&tmp_dir).expect("failed to create temp directory");

    let gguf_path = tmp_dir.join("synthetic_v3.gguf");
    let config_path = tmp_dir.join("config.json");

    let push_str = |buf: &mut Vec<u8>, s: &str| {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    };

    let norm_vals = [1.0f32, -2.5f32, 3.25f32, 0.5f32];
    let mut norm_bytes = Vec::with_capacity(16);
    for val in norm_vals {
        norm_bytes.extend_from_slice(&val.to_le_bytes());
    }
    let w_bytes: Vec<u8> = (0u8..36u8)
        .map(|i| i.wrapping_mul(7).wrapping_add(13))
        .collect();
    let mut conv_bytes = Vec::with_capacity(64);
    for i in 0..16usize {
        let val = (i as f32) * 0.25 - 1.5;
        conv_bytes.extend_from_slice(&val.to_le_bytes());
    }

    let mut gguf_buf = Vec::new();
    gguf_buf.extend_from_slice(b"GGUF");
    gguf_buf.extend_from_slice(&3u32.to_le_bytes());
    gguf_buf.extend_from_slice(&3u64.to_le_bytes());
    gguf_buf.extend_from_slice(&3u64.to_le_bytes());

    push_str(&mut gguf_buf, "general.architecture");
    gguf_buf.extend_from_slice(&8u32.to_le_bytes());
    push_str(&mut gguf_buf, "lfm3");

    push_str(&mut gguf_buf, "general.alignment");
    gguf_buf.extend_from_slice(&4u32.to_le_bytes());
    gguf_buf.extend_from_slice(&32u32.to_le_bytes());

    push_str(&mut gguf_buf, "dflash.target_layers");
    gguf_buf.extend_from_slice(&9u32.to_le_bytes());
    gguf_buf.extend_from_slice(&5u32.to_le_bytes());
    gguf_buf.extend_from_slice(&5u64.to_le_bytes());
    for layer_idx in [3i32, 7, 11, 19, 23] {
        gguf_buf.extend_from_slice(&layer_idx.to_le_bytes());
    }

    let tensor_specs: [(&str, &[u64], u32, u64); 3] = [
        ("norm.weight", &[4], 0, 0),
        ("w.weight", &[32, 2, 1, 1], 2, 32),
        ("conv_base", &[4, 2, 2, 1], 0, 96),
    ];
    for (name, dims, ggml_type, rel_offset) in tensor_specs {
        push_str(&mut gguf_buf, name);
        gguf_buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in dims {
            gguf_buf.extend_from_slice(&d.to_le_bytes());
        }
        gguf_buf.extend_from_slice(&ggml_type.to_le_bytes());
        gguf_buf.extend_from_slice(&rel_offset.to_le_bytes());
    }

    let pad_len = (32 - (gguf_buf.len() % 32)) % 32;
    gguf_buf.resize(gguf_buf.len() + pad_len, 0u8);
    let expected_data_offset = gguf_buf.len();

    let mut data_section = vec![0u8; 160];
    data_section[0..16].copy_from_slice(&norm_bytes);
    data_section[32..68].copy_from_slice(&w_bytes);
    data_section[96..160].copy_from_slice(&conv_bytes);
    gguf_buf.extend_from_slice(&data_section);

    fs::write(&gguf_path, &gguf_buf).expect("failed to write synthetic GGUF");

    let config_json = r#"{
  "architectures": ["Lfm3ForCausalLM"],
  "vocab_size": 65536,
  "hidden_size": 512,
  "intermediate_size": 1536,
  "num_hidden_layers": 4,
  "num_attention_heads": 8,
  "num_key_value_heads": 2,
  "head_dim": 64,
  "conv_L_cache": 5,
  "sliding_window": 128,
  "norm_eps": 2e-05,
  "rope_parameters": {
    "full_attention": {
      "rope_theta": 500000.0,
      "partial_rotary_factor": 0.25,
      "rope_type": "default"
    },
    "sliding_attention": {
      "rope_theta": 20000.0,
      "rope_type": "default"
    }
  },
  "layer_types": ["conv", "full_attention", "conv", "sliding_attention"],
  "bos_token_id": 101,
  "eos_token_id": 102,
  "pad_token_id": 100,
  "tie_word_embeddings": false,
  "use_sandwich_norm": false
}"#;
    fs::write(&config_path, config_json).expect("failed to write synthetic config.json");

    {
        let gguf = open_gguf_mmap(
            gguf_path
                .to_str()
                .expect("synthetic GGUF path must be valid UTF-8"),
        )
        .expect("open_gguf_mmap failed");

        assert_eq!(gguf.header.version, 3);
        assert_eq!(gguf.header.tensor_count, 3);
        assert_eq!(gguf.header.kv_count, 3);
        assert_eq!(gguf.header.after_header_offset, 24);
        assert_eq!(gguf.data_offset, expected_data_offset);
        assert_eq!(gguf.data_offset % 32, 0);

        assert_eq!(
            gguf.metadata.get("general.architecture"),
            Some(&GgufValue::Str("lfm3".to_owned()))
        );
        assert_eq!(
            gguf.metadata.get("general.alignment"),
            Some(&GgufValue::U32(32))
        );
        assert_eq!(
            gguf.metadata.get("dflash.target_layers"),
            Some(&GgufValue::Array(vec![
                GgufValue::I32(3),
                GgufValue::I32(7),
                GgufValue::I32(11),
                GgufValue::I32(19),
                GgufValue::I32(23),
            ]))
        );

        let (raw_norm, info_norm) =
            load_gguf_tensor_raw(&gguf, "norm.weight").expect("load norm.weight failed");
        assert_eq!(info_norm.name, "norm.weight");
        assert_eq!(info_norm.dims, vec![4]);
        assert_eq!(info_norm.ggml_type, 0);
        assert_eq!(info_norm.rel_offset, 0);
        assert_eq!(info_norm.byte_len, 16);
        assert_eq!(raw_norm, norm_bytes.as_slice());

        let (raw_w, info_w) =
            load_gguf_tensor_raw(&gguf, "w.weight").expect("load w.weight failed");
        assert_eq!(info_w.name, "w.weight");
        assert_eq!(info_w.dims, vec![2, 32]);
        assert_eq!(info_w.ggml_type, 2);
        assert_eq!(info_w.rel_offset, 32);
        assert_eq!(info_w.byte_len, 36);
        assert_eq!(raw_w, w_bytes.as_slice());

        let (raw_conv, info_conv) =
            load_gguf_tensor_raw(&gguf, "conv_base").expect("load conv_base failed");
        assert_eq!(info_conv.name, "conv_base");
        assert_eq!(info_conv.dims, vec![2, 2, 4]);
        assert_eq!(info_conv.ggml_type, 0);
        assert_eq!(info_conv.rel_offset, 96);
        assert_eq!(info_conv.byte_len, 64);
        assert_eq!(raw_conv, conv_bytes.as_slice());
    }

    let cfg = load_model_config(
        config_path
            .to_str()
            .expect("synthetic config path must be valid UTF-8"),
    )
    .expect("load_model_config failed");
    assert_eq!(cfg.vocab_size, 65536);
    assert_eq!(cfg.hidden_size, 512);
    assert_eq!(cfg.intermediate_size, 1536);
    assert_eq!(cfg.num_hidden_layers, 4);
    assert_eq!(cfg.num_attention_heads, 8);
    assert_eq!(cfg.num_key_value_heads, 2);
    assert_eq!(cfg.head_dim, 64);
    assert_eq!(cfg.conv_l_cache, 5);
    assert_eq!(cfg.sliding_window, 128);
    assert!((cfg.norm_eps - 2e-5).abs() < 1e-9);
    assert!((cfg.full_rope_theta - 500_000.0).abs() < 1e-3);
    assert!((cfg.full_partial_rotary_factor - 0.25).abs() < 1e-7);
    assert!((cfg.sliding_rope_theta - 20_000.0).abs() < 1e-3);
    assert_eq!(
        cfg.layer_types,
        vec!["conv", "full_attention", "conv", "sliding_attention"]
    );
    assert_eq!(cfg.bos_token_id, 101);
    assert_eq!(cfg.eos_token_id, 102);
    assert_eq!(cfg.pad_token_id, 100);
    assert!(!cfg.tie_word_embeddings);
    assert!(!cfg.use_sandwich_norm);

    let single_turn = vec![ChatTurn {
        role: "user".to_owned(),
        content: "Hello LFM3".to_owned(),
    }];
    assert_eq!(
        render_lfm3_chat_template(&single_turn, true),
        "<|startoftext|><|im_start|>user\nHello LFM3<|im_end|>\n<|im_start|>assistant\n<think>"
    );
    assert_eq!(
        render_lfm3_chat_template(&single_turn, false),
        "<|startoftext|><|im_start|>user\nHello LFM3<|im_end|>\n<|im_start|>assistant\n<think></think>"
    );

    let multi_turn = vec![
        ChatTurn {
            role: "system".to_owned(),
            content: "Be concise.".to_owned(),
        },
        ChatTurn {
            role: "user".to_owned(),
            content: "Hi".to_owned(),
        },
        ChatTurn {
            role: "assistant".to_owned(),
            content: "Hello!".to_owned(),
        },
        ChatTurn {
            role: "user".to_owned(),
            content: "Next?".to_owned(),
        },
    ];
    assert_eq!(
        render_lfm3_chat_template(&multi_turn, true),
        "<|startoftext|><|im_start|>system\nBe concise.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think></think>Hello!<|im_end|>\n<|im_start|>user\nNext?<|im_end|>\n<|im_start|>assistant\n<think>"
    );
    assert_eq!(
        render_lfm3_chat_template(&multi_turn, false),
        "<|startoftext|><|im_start|>system\nBe concise.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think></think>Hello!<|im_end|>\n<|im_start|>user\nNext?<|im_end|>\n<|im_start|>assistant\n<think></think>"
    );

    fs::remove_dir_all(&tmp_dir).expect("failed to clean up temp test directory");
}
