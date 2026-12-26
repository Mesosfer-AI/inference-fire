// Verifies LFM3 prefill/decode parity, tree rollback identity, and OpenCL iGPU zero-fallback execution.
use fire::backend::reset_execution_stats;
use fire::prelude::{DType, Device, Tensor};

use lfm3_infer::device::{detect_available_devices, query_memory_stats, synchronize_device};
use lfm3_infer::distributed::{partition_layer_stages, transfer_stage_activation};
use lfm3_infer::lfm3::{
    build_zero_tail_rope, forward_lfm3_target, init_lfm3_state, rollback_lfm3_state,
};
use lfm3_infer::quant::repack_q4_0_to_fire_int4;
use lfm3_infer::types::{
    Lfm3AttentionWeights, Lfm3Config, Lfm3LayerOperator, Lfm3LayerWeights, Lfm3Model,
    Lfm3ShortConvWeights, QuantLinearWeight, VerifyTreeSpec,
};

#[test]
fn test_lfm3_decode_parity() {
    let vocab_size = 64usize;
    let hidden_size = 32usize;
    let intermediate_size = 64usize;
    let num_layers = 4usize;
    let num_heads = 4usize;
    let num_kv_heads = 2usize;
    let head_dim = 8usize;
    let conv_l_cache = 7usize;
    let sliding_window = 4usize;
    let max_seq_len = 32usize;
    let tap_dim = 2 * hidden_size;

    let q4_scales: [u16; 8] = [
        0x2800, 0xAA00, 0x2600, 0xA800, 0x2A00, 0xA600, 0x2400, 0xA400,
    ];
    let make_q4 = |rows: usize, cols: usize, seed: usize, device: Device| -> QuantLinearWeight {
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
        repack_q4_0_to_fire_int4(&raw, rows, cols, device).expect("repack_q4_0_to_fire_int4 failed")
    };

    let make_norm = |len: usize, seed: usize, device: Device| -> Tensor {
        let vals: Vec<f32> = (0..len)
            .map(|i| 0.85 + (((seed * 7 + i * 5) % 13) as f32) * 0.025)
            .collect();
        Tensor::from_f32(&vals, &[len], device).expect("from_f32 norm failed")
    };

    let emb_f32: Vec<f32> = (0..(vocab_size * hidden_size))
        .map(|i| {
            let v = i / hidden_size;
            let d = i % hidden_size;
            ((((v * 11 + d * 7 + 3) % 29) as f32) - 14.0) * 0.04
        })
        .collect();
    let emb_cpu_f16 = Tensor::from_f32(&emb_f32, &[vocab_size, hidden_size], Device::Cpu)
        .expect("from_f32 token_embd failed")
        .to_dtype(DType::F16)
        .expect("token_embd to_dtype F16 failed");
    assert_eq!(emb_cpu_f16.dtype(), DType::F16);
    assert_eq!(emb_cpu_f16.dims(), [vocab_size, hidden_size].as_slice());

    let build_model = |device: Device| -> Lfm3Model {
        let layer_types = vec![
            "conv".to_owned(),
            "full_attention".to_owned(),
            "sliding_attention".to_owned(),
            "conv".to_owned(),
        ];
        let config = Lfm3Config {
            vocab_size,
            hidden_size,
            intermediate_size,
            num_hidden_layers: num_layers,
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
            bos_token_id: 1,
            eos_token_id: 2,
            pad_token_id: 0,
            tie_word_embeddings: true,
            use_sandwich_norm: true,
        };
        let stages =
            partition_layer_stages(num_layers, &[device]).expect("partition_layer_stages failed");
        let token_embd = if device == Device::Cpu {
            emb_cpu_f16.clone()
        } else {
            emb_cpu_f16
                .to_device(device)
                .expect("token_embd to_device failed")
        };
        let output_norm = make_norm(hidden_size, 99, device);
        let full_rope = build_zero_tail_rope(max_seq_len, head_dim, 2, 1_000_000.0, device)
            .expect("build full_rope failed");
        let sliding_rope = build_zero_tail_rope(max_seq_len, head_dim, 4, 10_000.0, device)
            .expect("build sliding_rope failed");

        let mut layers = Vec::with_capacity(num_layers);
        for (layer_idx, layer_type) in layer_types.iter().enumerate() {
            let seed = (layer_idx + 1) * 17;
            let operator = if layer_type == "conv" {
                let mut conv_vals = Vec::with_capacity(hidden_size * conv_l_cache);
                for c in 0..hidden_size {
                    for k in 0..conv_l_cache {
                        conv_vals.push(((((c * 7 + k * 13 + seed) % 17) as f32) - 8.0) * 0.05);
                    }
                }
                let conv_w = Tensor::from_f32(&conv_vals, &[hidden_size, conv_l_cache], device)
                    .expect("from_f32 conv_w failed");
                Lfm3LayerOperator::ShortConv(Lfm3ShortConvWeights {
                    in_proj: make_q4(3 * hidden_size, hidden_size, seed + 8, device),
                    conv_w,
                    out_proj: make_q4(hidden_size, hidden_size, seed + 9, device),
                })
            } else {
                Lfm3LayerOperator::Attention(Lfm3AttentionWeights {
                    q_proj: make_q4(num_heads * head_dim, hidden_size, seed + 8, device),
                    k_proj: make_q4(num_kv_heads * head_dim, hidden_size, seed + 9, device),
                    v_proj: make_q4(num_kv_heads * head_dim, hidden_size, seed + 10, device),
                    gate_proj: make_q4(num_heads, hidden_size, seed + 11, device),
                    o_proj: make_q4(hidden_size, num_heads * head_dim, seed + 12, device),
                    q_norm: make_norm(head_dim, seed + 13, device),
                    k_norm: make_norm(head_dim, seed + 14, device),
                    is_sliding: layer_type == "sliding_attention",
                })
            };
            layers.push(Lfm3LayerWeights {
                layer_idx,
                device,
                op_norm: make_norm(hidden_size, seed + 1, device),
                post_op_norm: make_norm(hidden_size, seed + 2, device),
                ffn_norm: make_norm(hidden_size, seed + 3, device),
                post_ffn_norm: make_norm(hidden_size, seed + 4, device),
                operator,
                w1: make_q4(intermediate_size, hidden_size, seed + 5, device),
                w3: make_q4(intermediate_size, hidden_size, seed + 6, device),
                w2: make_q4(hidden_size, intermediate_size, seed + 7, device),
            });
        }

        Lfm3Model {
            config,
            stages,
            embed_device: device,
            final_device: device,
            token_embd,
            output_norm,
            layers,
            full_rope,
            sliding_rope,
            tap_layers: vec![1, 3],
        }
    };

    let assert_parity =
        |actual: &[f32], expected: &[f32], max_tol: f32, min_cos: f64, label: &str| {
            assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
            assert!(!actual.is_empty(), "{label}: empty slice");
            let mut max_err = 0.0f32;
            let mut dot = 0.0f64;
            let mut na = 0.0f64;
            let mut nb = 0.0f64;
            for (&a, &b) in actual.iter().zip(expected.iter()) {
                assert!(a.is_finite(), "{label}: non-finite actual value {a}");
                assert!(b.is_finite(), "{label}: non-finite expected value {b}");
                max_err = max_err.max((a - b).abs());
                let af = f64::from(a);
                let bf = f64::from(b);
                dot += af * bf;
                na += af * af;
                nb += bf * bf;
            }
            let denom = (na * nb).sqrt();
            assert!(denom > 0.0, "{label}: zero vector norm");
            let cos = dot / denom;
            assert!(
                max_err <= max_tol,
                "{label}: max_abs_err {max_err} exceeded {max_tol}"
            );
            assert!(cos >= min_cos, "{label}: cosine {cos} below {min_cos}");
        };

    let tokens: [u32; 8] = [1, 5, 12, 3, 27, 8, 19, 4];
    let cpu_model = build_model(Device::Cpu);

    let mut full_state = init_lfm3_state(&cpu_model, 1).expect("init full_state failed");
    let full_out = forward_lfm3_target(&cpu_model, &mut full_state, &tokens, None, true)
        .expect("full 8-token forward failed");
    assert_eq!(full_state.seq_len, 8);
    assert_eq!(full_out.logits.dims(), [1, 8, vocab_size].as_slice());
    let full_taps_tensor = full_out.tapped_hidden.expect("expected full tapped_hidden");
    assert_eq!(full_taps_tensor.dims(), [1, 8, tap_dim].as_slice());
    let full_logits = full_out
        .logits
        .to_f32_vec()
        .expect("full_logits to_f32_vec failed");
    let full_taps = full_taps_tensor
        .to_f32_vec()
        .expect("full_taps to_f32_vec failed");
    assert!(
        full_logits.iter().all(|v| v.is_finite()),
        "full_logits contains NaN/Inf"
    );
    assert!(
        full_taps.iter().all(|v| v.is_finite()),
        "full_taps contains NaN/Inf"
    );

    let mut inc_state = init_lfm3_state(&cpu_model, 1).expect("init inc_state failed");
    let pre4_out = forward_lfm3_target(&cpu_model, &mut inc_state, &tokens[..4], None, true)
        .expect("prefill-4 forward failed");
    assert_eq!(inc_state.seq_len, 4);
    assert_eq!(pre4_out.logits.dims(), [1, 4, vocab_size].as_slice());
    let pre4_taps_tensor = pre4_out
        .tapped_hidden
        .expect("expected prefill-4 tapped_hidden");
    assert_eq!(pre4_taps_tensor.dims(), [1, 4, tap_dim].as_slice());
    let pre4_logits = pre4_out
        .logits
        .to_f32_vec()
        .expect("pre4_logits to_f32_vec failed");
    let pre4_taps = pre4_taps_tensor
        .to_f32_vec()
        .expect("pre4_taps to_f32_vec failed");
    for step in 0..4usize {
        let lo = step * vocab_size;
        let to = step * tap_dim;
        assert_parity(
            &pre4_logits[lo..lo + vocab_size],
            &full_logits[lo..lo + vocab_size],
            1e-3,
            0.9999,
            &format!("prefill-4 logits step {step}"),
        );
        assert_parity(
            &pre4_taps[to..to + tap_dim],
            &full_taps[to..to + tap_dim],
            1e-3,
            0.9999,
            &format!("prefill-4 taps step {step}"),
        );
    }

    let mut last_only_state = init_lfm3_state(&cpu_model, 1).expect("init last_only_state failed");
    let last_only_out =
        forward_lfm3_target(&cpu_model, &mut last_only_state, &tokens[..4], None, false)
            .expect("all_logits=false prefill-4 forward failed");
    assert_eq!(last_only_state.seq_len, 4);
    assert_eq!(last_only_out.logits.dims(), [1, 1, vocab_size].as_slice());
    let last_only_logits = last_only_out
        .logits
        .to_f32_vec()
        .expect("last_only_logits to_f32_vec failed");
    assert_parity(
        &last_only_logits,
        &pre4_logits[3 * vocab_size..4 * vocab_size],
        1e-3,
        0.9999,
        "all_logits=false last position parity",
    );

    let mut cpu_step4_logits = Vec::new();
    for step in 4..8usize {
        let dec_out = forward_lfm3_target(
            &cpu_model,
            &mut inc_state,
            &tokens[step..step + 1],
            None,
            true,
        )
        .expect("incremental decode forward failed");
        assert_eq!(inc_state.seq_len, step + 1);
        assert_eq!(dec_out.logits.dims(), [1, 1, vocab_size].as_slice());
        let dec_taps_tensor = dec_out
            .tapped_hidden
            .expect("expected incremental decode tapped_hidden");
        assert_eq!(dec_taps_tensor.dims(), [1, 1, tap_dim].as_slice());
        let dec_logits = dec_out
            .logits
            .to_f32_vec()
            .expect("dec_logits to_f32_vec failed");
        let dec_taps = dec_taps_tensor
            .to_f32_vec()
            .expect("dec_taps to_f32_vec failed");
        let lo = step * vocab_size;
        let to = step * tap_dim;
        assert_parity(
            &dec_logits,
            &full_logits[lo..lo + vocab_size],
            1e-3,
            0.9999,
            &format!("decode logits step {step}"),
        );
        assert_parity(
            &dec_taps,
            &full_taps[to..to + tap_dim],
            1e-3,
            0.9999,
            &format!("decode taps step {step}"),
        );
        if step == 4 {
            cpu_step4_logits = dec_logits;
        }
    }

    let mut tree_state = init_lfm3_state(&cpu_model, 1).expect("init tree_state failed");
    let _pre_tree_out = forward_lfm3_target(&cpu_model, &mut tree_state, &tokens[..4], None, true)
        .expect("tree prefill-4 forward failed");
    assert_eq!(tree_state.seq_len, 4);

    let tree = VerifyTreeSpec {
        tokens: vec![27, 8, 9, 19],
        parents: vec![-1, 0, 0, 1],
        depths: vec![0, 1, 1, 2],
        anc_masks: vec![0b0001, 0b0011, 0b0101, 0b1011],
    };
    let tree_out =
        forward_lfm3_target(&cpu_model, &mut tree_state, &tree.tokens, Some(&tree), true)
            .expect("tree verify forward failed");
    assert_eq!(tree_state.seq_len, 4);
    assert_eq!(tree_out.logits.dims(), [1, 4, vocab_size].as_slice());
    let tree_taps_tensor = tree_out
        .tapped_hidden
        .expect("expected tree verify tapped_hidden");
    assert_eq!(tree_taps_tensor.dims(), [1, 4, tap_dim].as_slice());
    let tree_logits = tree_out
        .logits
        .to_f32_vec()
        .expect("tree_logits to_f32_vec failed");
    let tree_taps = tree_taps_tensor
        .to_f32_vec()
        .expect("tree_taps to_f32_vec failed");
    assert!(
        tree_logits.iter().all(|v| v.is_finite()),
        "tree_logits contains NaN/Inf"
    );
    for (tree_row, full_pos) in [(0usize, 4usize), (1, 5), (3, 6)] {
        assert_parity(
            &tree_logits[tree_row * vocab_size..(tree_row + 1) * vocab_size],
            &full_logits[full_pos * vocab_size..(full_pos + 1) * vocab_size],
            1e-3,
            0.9999,
            &format!("tree verify logits row {tree_row} vs pos {full_pos}"),
        );
        assert_parity(
            &tree_taps[tree_row * tap_dim..(tree_row + 1) * tap_dim],
            &full_taps[full_pos * tap_dim..(full_pos + 1) * tap_dim],
            1e-3,
            0.9999,
            &format!("tree verify taps row {tree_row} vs pos {full_pos}"),
        );
    }

    let bad_pos_err = rollback_lfm3_state(&cpu_model, &mut tree_state, 3, &[0, 1, 3]);
    assert!(
        bad_pos_err.is_err(),
        "rollback_lfm3_state must reject pos0 != state.seq_len"
    );
    assert_eq!(tree_state.seq_len, 4);
    let bad_oob_err = rollback_lfm3_state(&cpu_model, &mut tree_state, 4, &[0, 99]);
    assert!(
        bad_oob_err.is_err(),
        "rollback_lfm3_state must reject out-of-bounds accepted_path without mutating state"
    );
    assert_eq!(tree_state.seq_len, 4);

    rollback_lfm3_state(&cpu_model, &mut tree_state, 4, &[0, 1, 3])
        .expect("rollback_lfm3_state failed");
    assert_eq!(tree_state.seq_len, 7);

    let post_rb_out = forward_lfm3_target(&cpu_model, &mut tree_state, &tokens[7..8], None, true)
        .expect("post-rollback decode pos 7 failed");
    assert_eq!(tree_state.seq_len, 8);
    assert_eq!(post_rb_out.logits.dims(), [1, 1, vocab_size].as_slice());
    let post_rb_logits = post_rb_out
        .logits
        .to_f32_vec()
        .expect("post_rb_logits to_f32_vec failed");
    assert_parity(
        &post_rb_logits,
        &full_logits[7 * vocab_size..8 * vocab_size],
        1e-3,
        0.9999,
        "post-rollback decode logits pos 7",
    );
    let post_rb_taps = post_rb_out
        .tapped_hidden
        .expect("expected post-rollback tapped_hidden")
        .to_f32_vec()
        .expect("post_rb_taps to_f32_vec failed");
    assert_parity(
        &post_rb_taps,
        &full_taps[7 * tap_dim..8 * tap_dim],
        1e-3,
        0.9999,
        "post-rollback decode taps pos 7",
    );

    let available = detect_available_devices();
    assert!(
        available.iter().any(|dev| dev == "cpu"),
        "detect_available_devices must include cpu, got {available:?}"
    );
    if available.iter().any(|dev| dev == "igpu") {
        let igpu_model = build_model(Device::Igpu);
        let mut igpu_state = init_lfm3_state(&igpu_model, 1).expect("init igpu_state failed");
        let mut igpu_tree_state =
            init_lfm3_state(&igpu_model, 1).expect("init igpu_tree_state failed");
        synchronize_device(Device::Igpu).expect("pre-reset synchronize_device igpu failed");
        reset_execution_stats();

        let igpu_pre_out =
            forward_lfm3_target(&igpu_model, &mut igpu_state, &tokens[..4], None, true)
                .expect("igpu prefill-4 forward failed");
        let igpu_dec_out =
            forward_lfm3_target(&igpu_model, &mut igpu_state, &tokens[4..5], None, true)
                .expect("igpu decode step 4 forward failed");
        let _igpu_tree_pre =
            forward_lfm3_target(&igpu_model, &mut igpu_tree_state, &tokens[..4], None, true)
                .expect("igpu tree prefill-4 forward failed");
        let igpu_tree_out = forward_lfm3_target(
            &igpu_model,
            &mut igpu_tree_state,
            &tree.tokens,
            Some(&tree),
            true,
        )
        .expect("igpu tree verify forward failed");
        assert_eq!(igpu_tree_state.seq_len, 4);
        assert_eq!(igpu_tree_out.logits.dims(), [1, 4, vocab_size].as_slice());
        rollback_lfm3_state(&igpu_model, &mut igpu_tree_state, 4, &[0, 1, 3])
            .expect("igpu rollback_lfm3_state failed");
        assert_eq!(igpu_tree_state.seq_len, 7);
        let igpu_rb_out =
            forward_lfm3_target(&igpu_model, &mut igpu_tree_state, &tokens[7..8], None, true)
                .expect("igpu post-rollback decode pos 7 failed");
        assert_eq!(igpu_tree_state.seq_len, 8);
        assert_eq!(igpu_rb_out.logits.dims(), [1, 1, vocab_size].as_slice());

        synchronize_device(Device::Igpu).expect("synchronize_device igpu failed");
        let igpu_mem = query_memory_stats(Device::Igpu);
        assert_eq!(igpu_mem.device, "igpu");
        assert_eq!(
            igpu_mem.cpu_fallback_ops, 0,
            "expected zero cpu_fallback_ops on igpu LFM3 prefill+decode+tree+rollback, got {}",
            igpu_mem.cpu_fallback_ops
        );

        let igpu_pre_logits = transfer_stage_activation(&igpu_pre_out.logits, Device::Cpu)
            .expect("transfer igpu_pre_out logits to cpu failed")
            .to_f32_vec()
            .expect("igpu_pre_logits to_f32_vec failed");
        let igpu_dec_logits = transfer_stage_activation(&igpu_dec_out.logits, Device::Cpu)
            .expect("transfer igpu_dec_out logits to cpu failed")
            .to_f32_vec()
            .expect("igpu_dec_logits to_f32_vec failed");
        let igpu_tree_logits = transfer_stage_activation(&igpu_tree_out.logits, Device::Cpu)
            .expect("transfer igpu_tree_out logits to cpu failed")
            .to_f32_vec()
            .expect("igpu_tree_logits to_f32_vec failed");
        let igpu_rb_logits = transfer_stage_activation(&igpu_rb_out.logits, Device::Cpu)
            .expect("transfer igpu_rb_out logits to cpu failed")
            .to_f32_vec()
            .expect("igpu_rb_logits to_f32_vec failed");

        assert_parity(
            &igpu_pre_logits,
            &pre4_logits,
            2e-3,
            0.9995,
            "igpu vs cpu prefill-4 logits",
        );
        assert_parity(
            &igpu_dec_logits,
            &cpu_step4_logits,
            2e-3,
            0.9995,
            "igpu vs cpu decode step 4 logits",
        );
        assert_parity(
            &igpu_tree_logits,
            &tree_logits,
            2e-3,
            0.9995,
            "igpu vs cpu tree verify logits",
        );
        assert_parity(
            &igpu_rb_logits,
            &post_rb_logits,
            2e-3,
            0.9995,
            "igpu vs cpu post-rollback decode pos 7 logits",
        );
    }
}
