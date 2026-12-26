// Verifies plain vs DFlash2 golden oracle parity, iGPU zero-fallback, and snapshot export.
use std::env;
use std::fs;
use std::path::Path;

use fire::backend::reset_execution_stats;
use fire::prelude::{DType, Device, Tensor};
use serde_json::json;

use lfm3_infer::device::{detect_available_devices, query_memory_stats, synchronize_device};
use lfm3_infer::dflash2::{build_dflash2_conditioning, propose_draft_block, verify_draft_tokens};
use lfm3_infer::distributed::{partition_layer_stages, transfer_stage_activation};
use lfm3_infer::lfm3::{build_zero_tail_rope, forward_lfm3_target, init_lfm3_state};
use lfm3_infer::quant::{repack_q4_0_to_fire_int4, unpack_q8_0_to_fire_int8};
use lfm3_infer::types::{
    DFlash2Config, DFlash2LayerWeights, DFlash2Model, DFlash2State, Lfm3AttentionWeights,
    Lfm3Config, Lfm3LayerOperator, Lfm3LayerWeights, Lfm3Model, Lfm3ShortConvWeights, Q8Codebook,
    QuantLinearWeight,
};

#[test]
fn test_golden_oracle() {
    let vocab_size = 32usize;
    let hidden_size = 64usize;
    let intermediate_size = 128usize;
    let num_target_layers = 4usize;
    let num_draft_layers = 2usize;
    let num_heads = 4usize;
    let num_kv_heads = 2usize;
    let head_dim = 16usize;
    let block_size = 8usize;
    let conv_kernel_size = 2usize;
    let conv_group_size = 16usize;
    let selector_rank = 32usize;
    let selector_top_k = 4usize;
    let mask_token_id = 2u32;
    let conv_l_cache = 7usize;
    let sliding_window = 6usize;
    let max_seq_len = 64usize;
    let rope_theta_full = 10_000.0f32;
    let rope_theta_sliding = 1_000.0f32;
    let dflash_rope_theta = 10_000.0f32;
    let partial_rotary_factor = 0.5f32;
    let full_rot_pairs = 4usize;
    let sliding_rot_pairs = 8usize;
    let norm_eps = 1e-5f32;
    let q_dim = num_heads * head_dim;
    let kv_dim = num_kv_heads * head_dim;
    let conv_proj_out = (hidden_size / conv_group_size) * 4;
    let prompt: [u32; 4] = [1, 5, 9, 13];
    let gen_tokens = 10usize;

    let q4_scales: [u16; 8] = [
        0x2800, 0xAA00, 0x2600, 0xA800, 0x2A00, 0xA600, 0x2400, 0xA400,
    ];
    let q8_scales: [u16; 4] = [0x2800, 0x2600, 0x2A00, 0x2400];

    let make_q4 = |rows: usize, cols: usize, tag: usize, device: Device| -> QuantLinearWeight {
        let blocks_per_row = cols / 32;
        let mut raw = Vec::with_capacity(rows * blocks_per_row * 18);
        for blk in 0..(rows * blocks_per_row) {
            let d_bits = q4_scales[(blk + tag) % q4_scales.len()];
            raw.extend_from_slice(&d_bits.to_le_bytes());
            for j in 0..16usize {
                let q_lo = ((blk * 5 + j * 3 + tag + 1) % 16) as u8;
                let q_hi = ((blk * 7 + j * 5 + tag * 2 + 3) % 16) as u8;
                raw.push(q_lo | (q_hi << 4));
            }
        }
        repack_q4_0_to_fire_int4(&raw, rows, cols, device).expect("repack_q4_0_to_fire_int4 failed")
    };

    let make_q8 = |rows: usize, cols: usize, tag: usize, device: Device| -> Q8Codebook {
        let blocks_per_row = cols / 32;
        let mut raw = Vec::with_capacity(rows * blocks_per_row * 34);
        for blk in 0..(rows * blocks_per_row) {
            let d_bits = q8_scales[(blk + tag) % q8_scales.len()];
            raw.extend_from_slice(&d_bits.to_le_bytes());
            for j in 0..32usize {
                let q = ((blk * 11 + j * 7 + tag) % 63) as i8 - 31;
                raw.push(q as u8);
            }
        }
        unpack_q8_0_to_fire_int8(&raw, rows, cols, device).expect("unpack_q8_0_to_fire_int8 failed")
    };

    let make_norm = |len: usize, tag: usize, device: Device| -> Tensor {
        let vals: Vec<f32> = (0..len)
            .map(|i| {
                let k = ((i * 17 + tag * 31) % 29) as i32 - 14;
                ((128 + k) as f32) / 128.0
            })
            .collect();
        Tensor::from_f32(&vals, &[len], device).expect("from_f32 norm failed")
    };

    let emb_f32: Vec<f32> = (0..(vocab_size * hidden_size))
        .map(|idx| {
            let v = idx / hidden_size;
            let d = idx % hidden_size;
            let k = ((idx * 17 + (v * d) % 7 + 31) % 29) as i32 - 14;
            (k as f32) / 128.0
        })
        .collect();
    let emb_cpu_f16 = Tensor::from_f32(&emb_f32, &[vocab_size, hidden_size], Device::Cpu)
        .expect("from_f32 token_embd failed")
        .to_dtype(DType::F16)
        .expect("token_embd to_dtype F16 failed");

    let build_models = |device: Device| -> (Lfm3Model, DFlash2Model) {
        let layer_types = vec![
            "conv".to_owned(),
            "full_attention".to_owned(),
            "sliding_attention".to_owned(),
            "conv".to_owned(),
        ];
        let token_embd = if device == Device::Cpu {
            emb_cpu_f16.clone()
        } else {
            emb_cpu_f16
                .to_device(device)
                .expect("token_embd to_device failed")
        };
        let output_norm = make_norm(hidden_size, 99, device);
        let full_rope = build_zero_tail_rope(
            max_seq_len,
            head_dim,
            full_rot_pairs,
            rope_theta_full,
            device,
        )
        .expect("build full_rope failed");
        let sliding_rope = build_zero_tail_rope(
            max_seq_len,
            head_dim,
            sliding_rot_pairs,
            rope_theta_sliding,
            device,
        )
        .expect("build sliding_rope failed");

        let mut target_layers = Vec::with_capacity(num_target_layers);
        for (li, lt) in layer_types.iter().enumerate() {
            let tag = (li + 1) * 20;
            let operator = if lt == "conv" {
                let conv_vals: Vec<f32> = (0..(hidden_size * conv_l_cache))
                    .map(|i| {
                        let k = ((i * 17 + (tag + 10) * 31) % 29) as i32 - 14;
                        (k as f32) / 128.0
                    })
                    .collect();
                let conv_w = Tensor::from_f32(&conv_vals, &[hidden_size, conv_l_cache], device)
                    .expect("from_f32 conv_w failed");
                Lfm3LayerOperator::ShortConv(Lfm3ShortConvWeights {
                    in_proj: make_q4(3 * hidden_size, hidden_size, tag + 8, device),
                    conv_w,
                    out_proj: make_q4(hidden_size, hidden_size, tag + 9, device),
                })
            } else {
                Lfm3LayerOperator::Attention(Lfm3AttentionWeights {
                    q_proj: make_q4(q_dim, hidden_size, tag + 8, device),
                    k_proj: make_q4(kv_dim, hidden_size, tag + 9, device),
                    v_proj: make_q4(kv_dim, hidden_size, tag + 10, device),
                    gate_proj: make_q4(num_heads, hidden_size, tag + 11, device),
                    o_proj: make_q4(hidden_size, q_dim, tag + 12, device),
                    q_norm: make_norm(head_dim, tag + 13, device),
                    k_norm: make_norm(head_dim, tag + 14, device),
                    is_sliding: lt == "sliding_attention",
                })
            };
            target_layers.push(Lfm3LayerWeights {
                layer_idx: li,
                device,
                op_norm: make_norm(hidden_size, tag + 1, device),
                post_op_norm: make_norm(hidden_size, tag + 2, device),
                ffn_norm: make_norm(hidden_size, tag + 3, device),
                post_ffn_norm: make_norm(hidden_size, tag + 4, device),
                operator,
                w1: make_q4(intermediate_size, hidden_size, tag + 5, device),
                w3: make_q4(intermediate_size, hidden_size, tag + 6, device),
                w2: make_q4(hidden_size, intermediate_size, tag + 7, device),
            });
        }

        let target = Lfm3Model {
            config: Lfm3Config {
                vocab_size,
                hidden_size,
                intermediate_size,
                num_hidden_layers: num_target_layers,
                num_attention_heads: num_heads,
                num_key_value_heads: num_kv_heads,
                head_dim,
                conv_l_cache,
                sliding_window,
                norm_eps,
                full_rope_theta: rope_theta_full,
                full_partial_rotary_factor: partial_rotary_factor,
                sliding_rope_theta: rope_theta_sliding,
                layer_types,
                bos_token_id: 1,
                eos_token_id: 31,
                pad_token_id: mask_token_id,
                tie_word_embeddings: true,
                use_sandwich_norm: true,
            },
            stages: partition_layer_stages(num_target_layers, &[device])
                .expect("partition_layer_stages failed"),
            embed_device: device,
            final_device: device,
            token_embd,
            output_norm,
            layers: target_layers,
            full_rope,
            sliding_rope,
            tap_layers: vec![1, 3],
        };

        let mut draft_layers = Vec::with_capacity(num_draft_layers);
        for di in 0..num_draft_layers {
            let d_tag = 300 + di * 30;
            let mut attn_cb = Vec::with_capacity(2 * 2 * hidden_size);
            let mut mlp_cb = Vec::with_capacity(2 * 2 * hidden_size);
            for s in 0..2usize {
                for t in 0..2usize {
                    for c in 0..hidden_size {
                        let idx = (s * 2 + t) * hidden_size + c;
                        let base_a = if t == 0 { 240i32 } else { 16i32 };
                        let ka = ((idx * 17 + (d_tag + 14) * 31) % 29) as i32 - 14;
                        attn_cb.push(((base_a + ka) as f32) / 256.0);
                        let base_m = if t == 0 { 248i32 } else { -8i32 };
                        let km = ((idx * 17 + (d_tag + 15) * 31) % 29) as i32 - 14;
                        mlp_cb.push(((base_m + km) as f32) / 256.0);
                    }
                }
            }
            draft_layers.push(DFlash2LayerWeights {
                in_norm: make_norm(hidden_size, d_tag + 1, device),
                post_norm: make_norm(hidden_size, d_tag + 2, device),
                q_proj: make_q4(q_dim, hidden_size, d_tag + 3, device),
                k_proj: make_q4(kv_dim, hidden_size, d_tag + 4, device),
                v_proj: make_q4(kv_dim, hidden_size, d_tag + 5, device),
                o_proj: make_q4(hidden_size, q_dim, d_tag + 6, device),
                q_norm: make_norm(head_dim, d_tag + 7, device),
                k_norm: make_norm(head_dim, d_tag + 8, device),
                attn_conv_proj: make_q4(conv_proj_out, hidden_size, d_tag + 9, device),
                attn_conv_base: Tensor::from_f32(&attn_cb, &[2, 2, hidden_size], device)
                    .expect("from_f32 attn_conv_base failed"),
                mlp_conv_proj: make_q4(conv_proj_out, hidden_size, d_tag + 10, device),
                mlp_conv_base: Tensor::from_f32(&mlp_cb, &[2, 2, hidden_size], device)
                    .expect("from_f32 mlp_conv_base failed"),
                w1: make_q4(intermediate_size, hidden_size, d_tag + 11, device),
                w3: make_q4(intermediate_size, hidden_size, d_tag + 12, device),
                w2: make_q4(hidden_size, intermediate_size, d_tag + 13, device),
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
                rope_theta: dflash_rope_theta,
                norm_eps,
                conv_kernel_size,
                conv_group_size,
                selector_rank,
                selector_top_k,
                mask_token_id,
                vocab_size,
            },
            device,
            fc: make_q4(hidden_size, 2 * hidden_size, 201, device),
            hidden_norm: make_norm(hidden_size, 202, device),
            final_norm: make_norm(hidden_size, 203, device),
            layers: draft_layers,
            selector_hidden: make_q4(selector_rank, hidden_size, 204, device),
            selector_pred: make_q8(vocab_size, selector_rank, 205, device),
            selector_succ: make_q8(vocab_size, selector_rank, 206, device),
        };

        (target, dflash)
    };

    let argmax = |slice: &[f32]| -> u32 {
        let mut best_id = 0u32;
        let mut best_val = f32::NEG_INFINITY;
        for (i, &v) in slice.iter().enumerate() {
            assert!(v.is_finite(), "non-finite logit {v} at vocab idx {i}");
            if i == 0 || v > best_val {
                best_val = v;
                best_id = i as u32;
            }
        }
        best_id
    };

    let (cpu_target, cpu_dflash) = build_models(Device::Cpu);

    let mut plain_state = init_lfm3_state(&cpu_target, 1).expect("init plain_state failed");
    let plain_pre = forward_lfm3_target(&cpu_target, &mut plain_state, &prompt, None, true)
        .expect("plain prefill failed");
    let plain_pre_logits = plain_pre
        .logits
        .to_f32_vec()
        .expect("plain prefill logits failed");
    assert!(
        plain_pre_logits.iter().all(|v| v.is_finite()),
        "plain prefill logits contain NaN/Inf"
    );
    let last_off = (prompt.len() - 1) * vocab_size;
    let mut plain_all = vec![argmax(&plain_pre_logits[last_off..last_off + vocab_size])];
    for _ in 1..gen_tokens {
        let prev = *plain_all.last().expect("plain_all non-empty");
        let step_out = forward_lfm3_target(&cpu_target, &mut plain_state, &[prev], None, false)
            .expect("plain decode step failed");
        let step_logits = step_out
            .logits
            .to_f32_vec()
            .expect("plain step logits failed");
        plain_all.push(argmax(&step_logits));
    }
    assert_eq!(plain_all.len(), gen_tokens);
    let plain_tokens = plain_all.clone();

    let mut spec_state = init_lfm3_state(&cpu_target, 1).expect("init spec_state failed");
    let mut df_state = DFlash2State {
        ctx_k: vec![None; num_draft_layers],
        ctx_v: vec![None; num_draft_layers],
        ctx_len: 0,
    };
    let spec_pre = forward_lfm3_target(&cpu_target, &mut spec_state, &prompt, None, true)
        .expect("spec prefill failed");
    let spec_taps = spec_pre
        .tapped_hidden
        .expect("expected prefill tapped_hidden");
    build_dflash2_conditioning(&cpu_dflash, &mut df_state, &spec_taps)
        .expect("build_dflash2_conditioning prefill failed");
    assert_eq!(spec_state.seq_len, prompt.len());
    assert_eq!(df_state.ctx_len, prompt.len());
    let spec_pre_logits = spec_pre
        .logits
        .to_f32_vec()
        .expect("spec prefill logits failed");
    assert!(
        spec_pre_logits.iter().all(|v| v.is_finite()),
        "spec prefill logits contain NaN/Inf"
    );
    let mut anchor_token = argmax(&spec_pre_logits[last_off..last_off + vocab_size]);
    let mut spec_all = vec![anchor_token];
    let mut history = prompt.to_vec();
    history.push(anchor_token);

    let mut cycles = 0usize;
    while spec_all.len() < gen_tokens {
        assert!(
            cycles < 20,
            "CPU DFlash2 speculative loop exceeded 20 cycles"
        );
        cycles += 1;
        let prop =
            propose_draft_block(&cpu_dflash, &df_state, &cpu_target.token_embd, anchor_token)
                .expect("CPU propose_draft_block failed");
        let res = verify_draft_tokens(
            &cpu_target,
            &mut spec_state,
            &cpu_dflash,
            &mut df_state,
            &prop,
            &history,
            0.0,
            0,
            1.0,
            42,
        )
        .expect("CPU verify_draft_tokens failed");
        assert_eq!(spec_state.seq_len, df_state.ctx_len);
        spec_all.extend_from_slice(&res.accepted_tokens);
        spec_all.push(res.bonus_token);
        history.extend_from_slice(&res.accepted_tokens);
        history.push(res.bonus_token);
        anchor_token = res.bonus_token;
    }

    let dflash2_tokens = spec_all[..gen_tokens].to_vec();
    assert_eq!(
        plain_tokens, dflash2_tokens,
        "greedy 10-token mismatch: plain={plain_tokens:?} vs dflash2={dflash2_tokens:?}"
    );

    while plain_all.len() < spec_all.len() {
        let prev = *plain_all.last().expect("plain_all non-empty");
        let step_out = forward_lfm3_target(&cpu_target, &mut plain_state, &[prev], None, false)
            .expect("plain alignment decode step failed");
        let step_logits = step_out
            .logits
            .to_f32_vec()
            .expect("plain alignment logits failed");
        plain_all.push(argmax(&step_logits));
    }
    assert_eq!(plain_all, spec_all);
    assert_eq!(plain_state.seq_len, spec_state.seq_len);
    assert_eq!(spec_state.seq_len, df_state.ctx_len);

    let plain_extra =
        forward_lfm3_target(&cpu_target, &mut plain_state, &[anchor_token], None, false)
            .expect("plain final logits forward failed");
    let spec_extra =
        forward_lfm3_target(&cpu_target, &mut spec_state, &[anchor_token], None, false)
            .expect("spec final logits forward failed");
    let plain_final_logits = plain_extra
        .logits
        .to_f32_vec()
        .expect("plain_final_logits to_f32_vec failed");
    let dflash2_final_logits = spec_extra
        .logits
        .to_f32_vec()
        .expect("dflash2_final_logits to_f32_vec failed");
    assert_eq!(plain_final_logits.len(), vocab_size);
    assert_eq!(dflash2_final_logits.len(), vocab_size);

    let mut max_err = 0.0f32;
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&a, &b) in dflash2_final_logits.iter().zip(plain_final_logits.iter()) {
        assert!(
            a.is_finite() && b.is_finite(),
            "final logits must be finite (no NaN/Inf)"
        );
        max_err = max_err.max((a - b).abs());
        let af = f64::from(a);
        let bf = f64::from(b);
        dot += af * bf;
        na += af * af;
        nb += bf * bf;
    }
    let denom = (na * nb).sqrt();
    assert!(denom > 0.0, "zero norm in final logits");
    let cos_sim = dot / denom;
    assert!(max_err <= 5e-4, "final max_abs_err {max_err} > 5e-4");
    assert!(cos_sim >= 0.9999, "final logits cosine {cos_sim} < 0.9999");

    let available = detect_available_devices();
    assert!(
        available.iter().any(|dev| dev == "cpu"),
        "detect_available_devices must include cpu, got {available:?}"
    );
    let mut igpu_checked = false;
    let mut igpu_tokens: Vec<u32> = Vec::new();
    let mut igpu_cpu_fallback_ops = 0u64;

    if available.iter().any(|dev| dev == "igpu") {
        let (igpu_target, igpu_dflash) = build_models(Device::Igpu);
        let mut igpu_t_state = init_lfm3_state(&igpu_target, 1).expect("init igpu state failed");
        let mut igpu_df_state = DFlash2State {
            ctx_k: vec![None; num_draft_layers],
            ctx_v: vec![None; num_draft_layers],
            ctx_len: 0,
        };
        synchronize_device(Device::Igpu).expect("pre-reset synchronize_device igpu failed");
        reset_execution_stats();

        let igpu_pre = forward_lfm3_target(&igpu_target, &mut igpu_t_state, &prompt, None, true)
            .expect("igpu prefill failed");
        let igpu_taps = igpu_pre.tapped_hidden.expect("expected igpu prefill taps");
        build_dflash2_conditioning(&igpu_dflash, &mut igpu_df_state, &igpu_taps)
            .expect("igpu build_dflash2_conditioning failed");
        let igpu_pre_logits = transfer_stage_activation(&igpu_pre.logits, Device::Cpu)
            .expect("transfer igpu prefill logits failed")
            .to_f32_vec()
            .expect("igpu prefill logits to_f32_vec failed");
        assert!(
            igpu_pre_logits.iter().all(|v| v.is_finite()),
            "igpu prefill logits contain NaN/Inf"
        );
        let mut igpu_anchor = argmax(&igpu_pre_logits[last_off..last_off + vocab_size]);
        let mut igpu_all = vec![igpu_anchor];
        let mut igpu_hist = prompt.to_vec();
        igpu_hist.push(igpu_anchor);

        let mut igpu_cycles = 0usize;
        while igpu_all.len() < gen_tokens {
            assert!(
                igpu_cycles < 20,
                "iGPU DFlash2 speculative loop exceeded 20 cycles"
            );
            igpu_cycles += 1;
            let prop = propose_draft_block(
                &igpu_dflash,
                &igpu_df_state,
                &igpu_target.token_embd,
                igpu_anchor,
            )
            .expect("igpu propose_draft_block failed");
            let res = verify_draft_tokens(
                &igpu_target,
                &mut igpu_t_state,
                &igpu_dflash,
                &mut igpu_df_state,
                &prop,
                &igpu_hist,
                0.0,
                0,
                1.0,
                42,
            )
            .expect("igpu verify_draft_tokens failed");
            assert_eq!(igpu_t_state.seq_len, igpu_df_state.ctx_len);
            igpu_all.extend_from_slice(&res.accepted_tokens);
            igpu_all.push(res.bonus_token);
            igpu_hist.extend_from_slice(&res.accepted_tokens);
            igpu_hist.push(res.bonus_token);
            igpu_anchor = res.bonus_token;
        }

        synchronize_device(Device::Igpu).expect("post-run synchronize_device igpu failed");
        let igpu_mem = query_memory_stats(Device::Igpu);
        assert_eq!(igpu_mem.device, "igpu");
        assert_eq!(
            igpu_mem.cpu_fallback_ops, 0,
            "expected zero cpu_fallback_ops on igpu DFlash2 golden oracle, got {}",
            igpu_mem.cpu_fallback_ops
        );
        igpu_checked = true;
        igpu_tokens = igpu_all[..gen_tokens].to_vec();
        igpu_cpu_fallback_ops = igpu_mem.cpu_fallback_ops;
        assert_eq!(
            igpu_tokens, plain_tokens,
            "igpu token mismatch: igpu={igpu_tokens:?} vs plain={plain_tokens:?}"
        );
    }

    if let Ok(raw_out) = env::var("LFM3_ORACLE_OUT") {
        let trimmed = raw_out.trim();
        if !trimmed.is_empty() {
            let out_path = Path::new(trimmed);
            if let Some(parent) = out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
                fs::create_dir_all(parent)
                    .expect("failed to create oracle output parent directory");
            }
            let payload = json!({
                "runtime": "rust",
                "prompt": prompt,
                "plain_tokens": plain_tokens,
                "dflash2_tokens": dflash2_tokens,
                "plain_final_logits": plain_final_logits,
                "dflash2_final_logits": dflash2_final_logits,
                "igpu_checked": igpu_checked,
                "igpu_tokens": igpu_tokens,
                "igpu_cpu_fallback_ops": igpu_cpu_fallback_ops,
            });
            let json_text =
                serde_json::to_string_pretty(&payload).expect("failed to serialize oracle JSON");
            fs::write(out_path, format!("{json_text}\n")).expect("failed to write oracle JSON");
        }
    }
}
