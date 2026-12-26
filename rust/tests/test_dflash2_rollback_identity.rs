// Verifies DFlash2 RoPE unpermutation, GGUF loading, dynamic conv2, speculative rollback identity, and iGPU zero-fallback.
use std::fs;
use std::time::{SystemTime, UNIX_EPOCH};

use fire::backend::reset_execution_stats;
use fire::prelude::{DType, Device, Tensor};

use lfm3_infer::device::{detect_available_devices, query_memory_stats, synchronize_device};
use lfm3_infer::dflash2::{
    build_dflash2_conditioning, load_dflash2_model, propose_draft_block, run_dflash2_layer,
    run_dynamic_conv2, select_draft_candidates, unpermute_neox_rope_rows, verify_draft_tokens,
};
use lfm3_infer::distributed::{partition_layer_stages, transfer_stage_activation};
use lfm3_infer::lfm3::{build_zero_tail_rope, forward_lfm3_target, init_lfm3_state};
use lfm3_infer::quant::repack_q4_0_to_fire_int4;
use lfm3_infer::types::{
    DFlash2State, DraftProposal, Lfm3AttentionWeights, Lfm3Config, Lfm3LayerOperator,
    Lfm3LayerWeights, Lfm3Model, Lfm3ShortConvWeights, QuantLinearWeight, VerifyTreeSpec,
};

#[test]
fn test_dflash2_rollback_identity() {
    let neox_1d_vals: [f32; 8] = [10.0, 20.0, 30.0, 40.0, 11.0, 21.0, 31.0, 41.0];
    let expected_1d_vals: [f32; 8] = [10.0, 11.0, 20.0, 21.0, 30.0, 31.0, 40.0, 41.0];
    let mut raw_1d = Vec::with_capacity(32);
    for v in neox_1d_vals {
        raw_1d.extend_from_slice(&v.to_le_bytes());
    }
    let mut expected_1d = Vec::with_capacity(32);
    for v in expected_1d_vals {
        expected_1d.extend_from_slice(&v.to_le_bytes());
    }
    let got_1d = unpermute_neox_rope_rows(&raw_1d, 1, 8).expect("1-D unpermute failed");
    assert_eq!(got_1d, expected_1d);

    let row_bytes = 18usize;
    let mut raw_2d = Vec::with_capacity(2 * 8 * row_bytes);
    for h in 0..2usize {
        for r in 0..8usize {
            for b in 0..row_bytes {
                raw_2d.push(((h * 64 + r * 7 + b * 3 + 5) & 0xFF) as u8);
            }
        }
    }
    let got_2d = unpermute_neox_rope_rows(&raw_2d, 2, 8).expect("2-D unpermute failed");
    assert_eq!(got_2d.len(), raw_2d.len());
    for h in 0..2usize {
        let base = h * 8;
        for p in 0..4usize {
            let src_e = (base + p) * row_bytes;
            let dst_e = (base + 2 * p) * row_bytes;
            assert_eq!(
                &got_2d[dst_e..dst_e + row_bytes],
                &raw_2d[src_e..src_e + row_bytes]
            );
            let src_o = (base + 4 + p) * row_bytes;
            let dst_o = (base + 2 * p + 1) * row_bytes;
            assert_eq!(
                &got_2d[dst_o..dst_o + row_bytes],
                &raw_2d[src_o..src_o + row_bytes]
            );
        }
    }
    assert!(unpermute_neox_rope_rows(&raw_1d, 0, 8).is_err());
    assert!(unpermute_neox_rope_rows(&raw_1d, 1, 7).is_err());
    assert!(unpermute_neox_rope_rows(&raw_1d[..17], 1, 8).is_err());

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
    let sliding_window = 4usize;
    let max_seq_len = 64usize;
    let q_dim = num_heads * head_dim;
    let kv_dim = num_kv_heads * head_dim;
    let conv_proj_out = (hidden_size / conv_group_size) * 4;

    let q4_scales: [u16; 8] = [
        0x2800, 0xAA00, 0x2600, 0xA800, 0x2A00, 0xA600, 0x2400, 0xA400,
    ];
    let q8_scales: [u16; 4] = [0x2800, 0x2600, 0x2A00, 0x2400];

    let make_q4_raw = |rows: usize, cols: usize, seed: usize| -> Vec<u8> {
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
        raw
    };

    let make_q4 = |rows: usize, cols: usize, seed: usize, device: Device| -> QuantLinearWeight {
        let raw = make_q4_raw(rows, cols, seed);
        repack_q4_0_to_fire_int4(&raw, rows, cols, device).expect("repack_q4_0_to_fire_int4 failed")
    };

    let make_q8_raw = |rows: usize, cols: usize, seed: usize| -> Vec<u8> {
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
        raw
    };

    let make_f32_bytes = |vals: &[f32]| -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    };

    let make_norm_vals = |len: usize, seed: usize| -> Vec<f32> {
        (0..len)
            .map(|i| 0.85 + (((seed * 7 + i * 5) % 13) as f32) * 0.025)
            .collect()
    };

    let make_norm = |len: usize, seed: usize, device: Device| -> Tensor {
        let vals = make_norm_vals(len, seed);
        Tensor::from_f32(&vals, &[len], device).expect("from_f32 norm failed")
    };

    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system clock before UNIX_EPOCH")
        .as_nanos();
    let tmp_dir = std::env::temp_dir().join(format!(
        "lfm3_infer_dflash2_rollback_{}_{nonce}",
        std::process::id()
    ));
    fs::create_dir_all(&tmp_dir).expect("failed to create temp directory");
    let gguf_path = tmp_dir.join("synthetic_dflash2.gguf");
    let gguf_path_str = gguf_path
        .to_str()
        .expect("synthetic GGUF path must be valid UTF-8");

    let push_str = |buf: &mut Vec<u8>, s: &str| {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    };

    let mk_kv_str = |k: &str, v: &str| -> Vec<u8> {
        let mut e = Vec::new();
        push_str(&mut e, k);
        e.extend_from_slice(&8u32.to_le_bytes());
        push_str(&mut e, v);
        e
    };
    let mk_kv_u32 = |k: &str, v: u32| -> Vec<u8> {
        let mut e = Vec::new();
        push_str(&mut e, k);
        e.extend_from_slice(&4u32.to_le_bytes());
        e.extend_from_slice(&v.to_le_bytes());
        e
    };
    let mk_kv_f32 = |k: &str, v: f32| -> Vec<u8> {
        let mut e = Vec::new();
        push_str(&mut e, k);
        e.extend_from_slice(&6u32.to_le_bytes());
        e.extend_from_slice(&v.to_le_bytes());
        e
    };
    let mk_kv_i32_arr = |k: &str, vals: &[i32]| -> Vec<u8> {
        let mut e = Vec::new();
        push_str(&mut e, k);
        e.extend_from_slice(&9u32.to_le_bytes());
        e.extend_from_slice(&5u32.to_le_bytes());
        e.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for &v in vals {
            e.extend_from_slice(&v.to_le_bytes());
        }
        e
    };

    let kv_entries = [
        mk_kv_str("general.architecture", "dflash"),
        mk_kv_u32("general.alignment", 32),
        mk_kv_u32("dflash.block_count", num_draft_layers as u32),
        mk_kv_u32("dflash.embedding_length", hidden_size as u32),
        mk_kv_u32("dflash.feed_forward_length", intermediate_size as u32),
        mk_kv_u32("dflash.attention.head_count", num_heads as u32),
        mk_kv_u32("dflash.attention.head_count_kv", num_kv_heads as u32),
        mk_kv_u32("dflash.attention.key_length", head_dim as u32),
        mk_kv_u32("dflash.attention.value_length", head_dim as u32),
        mk_kv_f32("dflash.rope.freq_base", 1_000_000.0),
        mk_kv_f32("dflash.attention.layer_norm_rms_epsilon", 1e-5),
        mk_kv_u32("dflash.block_size", block_size as u32),
        mk_kv_u32("dflash.conv_kernel_size", conv_kernel_size as u32),
        mk_kv_u32("dflash.conv_group_size", conv_group_size as u32),
        mk_kv_u32("dflash.selector_rank", selector_rank as u32),
        mk_kv_u32("dflash.selector_top_k", selector_top_k as u32),
        mk_kv_i32_arr("dflash.target_layers", &[2, 4]),
        mk_kv_u32("tokenizer.ggml.mask_token_id", mask_token_id),
    ];

    let blk0_q_norm_neox: Vec<f32> = (0..head_dim).map(|i| 0.75 + (i as f32) * 0.03).collect();
    let mut tensor_entries: Vec<(String, Vec<u64>, u32, Vec<u8>)> = vec![
        (
            "fc.weight".to_owned(),
            vec![(2 * hidden_size) as u64, hidden_size as u64],
            2,
            make_q4_raw(hidden_size, 2 * hidden_size, 201),
        ),
        (
            "enc.output_norm.weight".to_owned(),
            vec![hidden_size as u64],
            0,
            make_f32_bytes(&make_norm_vals(hidden_size, 202)),
        ),
        (
            "output_norm.weight".to_owned(),
            vec![hidden_size as u64],
            0,
            make_f32_bytes(&make_norm_vals(hidden_size, 203)),
        ),
        (
            "selector_hidden.weight".to_owned(),
            vec![hidden_size as u64, selector_rank as u64],
            2,
            make_q4_raw(selector_rank, hidden_size, 204),
        ),
        (
            "selector_predecessor.weight".to_owned(),
            vec![selector_rank as u64, vocab_size as u64],
            8,
            make_q8_raw(vocab_size, selector_rank, 205),
        ),
        (
            "selector_successor.weight".to_owned(),
            vec![selector_rank as u64, vocab_size as u64],
            8,
            make_q8_raw(vocab_size, selector_rank, 206),
        ),
    ];

    for i in 0..num_draft_layers {
        let seed = 300 + i * 31;
        let qn_vals = if i == 0 {
            blk0_q_norm_neox.clone()
        } else {
            make_norm_vals(head_dim, seed + 7)
        };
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
        tensor_entries.push((
            format!("blk.{i}.attn_norm.weight"),
            vec![hidden_size as u64],
            0,
            make_f32_bytes(&make_norm_vals(hidden_size, seed + 1)),
        ));
        tensor_entries.push((
            format!("blk.{i}.ffn_norm.weight"),
            vec![hidden_size as u64],
            0,
            make_f32_bytes(&make_norm_vals(hidden_size, seed + 2)),
        ));
        tensor_entries.push((
            format!("blk.{i}.attn_q.weight"),
            vec![hidden_size as u64, q_dim as u64],
            2,
            make_q4_raw(q_dim, hidden_size, seed + 3),
        ));
        tensor_entries.push((
            format!("blk.{i}.attn_k.weight"),
            vec![hidden_size as u64, kv_dim as u64],
            2,
            make_q4_raw(kv_dim, hidden_size, seed + 4),
        ));
        tensor_entries.push((
            format!("blk.{i}.attn_v.weight"),
            vec![hidden_size as u64, kv_dim as u64],
            2,
            make_q4_raw(kv_dim, hidden_size, seed + 5),
        ));
        tensor_entries.push((
            format!("blk.{i}.attn_output.weight"),
            vec![q_dim as u64, hidden_size as u64],
            2,
            make_q4_raw(hidden_size, q_dim, seed + 6),
        ));
        tensor_entries.push((
            format!("blk.{i}.attn_q_norm.weight"),
            vec![head_dim as u64],
            0,
            make_f32_bytes(&qn_vals),
        ));
        tensor_entries.push((
            format!("blk.{i}.attn_k_norm.weight"),
            vec![head_dim as u64],
            0,
            make_f32_bytes(&make_norm_vals(head_dim, seed + 8)),
        ));
        tensor_entries.push((
            format!("blk.{i}.attn_conv_proj.weight"),
            vec![hidden_size as u64, conv_proj_out as u64],
            2,
            make_q4_raw(conv_proj_out, hidden_size, seed + 9),
        ));
        tensor_entries.push((
            format!("blk.{i}.attn_conv_base"),
            vec![hidden_size as u64, 2, 2],
            0,
            make_f32_bytes(&attn_cb),
        ));
        tensor_entries.push((
            format!("blk.{i}.ffn_conv_proj.weight"),
            vec![hidden_size as u64, conv_proj_out as u64],
            2,
            make_q4_raw(conv_proj_out, hidden_size, seed + 10),
        ));
        tensor_entries.push((
            format!("blk.{i}.ffn_conv_base"),
            vec![hidden_size as u64, 2, 2],
            0,
            make_f32_bytes(&ffn_cb),
        ));
        tensor_entries.push((
            format!("blk.{i}.ffn_gate.weight"),
            vec![hidden_size as u64, intermediate_size as u64],
            2,
            make_q4_raw(intermediate_size, hidden_size, seed + 11),
        ));
        tensor_entries.push((
            format!("blk.{i}.ffn_up.weight"),
            vec![hidden_size as u64, intermediate_size as u64],
            2,
            make_q4_raw(intermediate_size, hidden_size, seed + 12),
        ));
        tensor_entries.push((
            format!("blk.{i}.ffn_down.weight"),
            vec![intermediate_size as u64, hidden_size as u64],
            2,
            make_q4_raw(hidden_size, intermediate_size, seed + 13),
        ));
    }

    let mut gguf_buf = Vec::new();
    gguf_buf.extend_from_slice(b"GGUF");
    gguf_buf.extend_from_slice(&3u32.to_le_bytes());
    gguf_buf.extend_from_slice(&(tensor_entries.len() as u64).to_le_bytes());
    gguf_buf.extend_from_slice(&(kv_entries.len() as u64).to_le_bytes());
    for entry in &kv_entries {
        gguf_buf.extend_from_slice(entry);
    }

    let mut data_section = Vec::new();
    for (name, dims, ggml_type, payload) in &tensor_entries {
        let rel_offset = data_section.len() as u64;
        push_str(&mut gguf_buf, name);
        gguf_buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in dims {
            gguf_buf.extend_from_slice(&d.to_le_bytes());
        }
        gguf_buf.extend_from_slice(&ggml_type.to_le_bytes());
        gguf_buf.extend_from_slice(&rel_offset.to_le_bytes());
        data_section.extend_from_slice(payload);
        let aligned = data_section.len().div_ceil(32) * 32;
        data_section.resize(aligned, 0u8);
    }
    let header_aligned = gguf_buf.len().div_ceil(32) * 32;
    gguf_buf.resize(header_aligned, 0u8);
    gguf_buf.extend_from_slice(&data_section);
    fs::write(&gguf_path, &gguf_buf).expect("failed to write synthetic DFlash2 GGUF");

    let dflash_cpu =
        load_dflash2_model(gguf_path_str, Device::Cpu).expect("load_dflash2_model CPU failed");
    assert_eq!(dflash_cpu.config.target_layer_ids, [1, 3]);
    assert_eq!(dflash_cpu.config.vocab_size, vocab_size);
    assert_eq!(dflash_cpu.config.hidden_size, hidden_size);
    assert_eq!(dflash_cpu.config.intermediate_size, intermediate_size);
    assert_eq!(dflash_cpu.config.num_hidden_layers, num_draft_layers);
    assert_eq!(dflash_cpu.config.num_attention_heads, num_heads);
    assert_eq!(dflash_cpu.config.num_key_value_heads, num_kv_heads);
    assert_eq!(dflash_cpu.config.head_dim, head_dim);
    assert_eq!(dflash_cpu.config.block_size, block_size);
    assert_eq!(dflash_cpu.config.conv_kernel_size, conv_kernel_size);
    assert_eq!(dflash_cpu.config.conv_group_size, conv_group_size);
    assert_eq!(dflash_cpu.config.selector_rank, selector_rank);
    assert_eq!(dflash_cpu.config.selector_top_k, selector_top_k);
    assert_eq!(dflash_cpu.config.mask_token_id, mask_token_id);
    assert_eq!(dflash_cpu.layers.len(), num_draft_layers);
    let loaded_qn = dflash_cpu.layers[0]
        .q_norm
        .to_f32_vec()
        .expect("q_norm to_f32_vec failed");
    for p in 0..(head_dim / 2) {
        assert!((loaded_qn[2 * p] - blk0_q_norm_neox[p]).abs() < 1e-6);
        assert!((loaded_qn[2 * p + 1] - blk0_q_norm_neox[head_dim / 2 + p]).abs() < 1e-6);
    }

    let dc_m = 4usize;
    let dc_h = 32usize;
    let dc_cg = 16usize;
    let dc_ng = dc_h / dc_cg;
    let x_vals: Vec<f32> = (0..(dc_m * dc_h))
        .map(|i| {
            let m = i / dc_h;
            let c = i % dc_h;
            ((((m * 17 + c * 5 + 3) % 23) as f32) - 11.0) * 0.1
        })
        .collect();
    let mut kc_vals = Vec::with_capacity(dc_m * 2 * 2 * dc_ng);
    for m in 0..dc_m {
        for s in 0..2usize {
            for t in 0..2usize {
                for g in 0..dc_ng {
                    let v = ((((m * 13 + s * 7 + t * 5 + g * 3 + 1) % 19) as f32) - 9.0) * 0.05;
                    kc_vals.push(v);
                }
            }
        }
    }
    let mut base_vals = Vec::with_capacity(2 * 2 * dc_h);
    for s in 0..2usize {
        for t in 0..2usize {
            for c in 0..dc_h {
                let offset = if t == 0 { 0.9 } else { 0.25 };
                let v = offset + ((((s * 11 + t * 7 + c * 3) % 13) as f32) - 6.0) * 0.04;
                base_vals.push(v);
            }
        }
    }
    let dc_x = Tensor::from_f32(&x_vals, &[1, dc_m, dc_h], Device::Cpu).expect("dc_x failed");
    let dc_kc =
        Tensor::from_f32(&kc_vals, &[1, dc_m, 2, 2, dc_ng], Device::Cpu).expect("dc_kc failed");
    let dc_base = Tensor::from_f32(&base_vals, &[2, 2, dc_h], Device::Cpu).expect("dc_base failed");

    for side in 0..2usize {
        let y_t = run_dynamic_conv2(&dc_x, &dc_kc, &dc_base, side, dc_cg)
            .expect("run_dynamic_conv2 failed");
        assert_eq!(y_t.dims(), [1, dc_m, dc_h].as_slice());
        let y_vec = y_t.to_f32_vec().expect("dc_y to_f32_vec failed");
        let mut max_err = 0.0f32;
        let mut tap1_diff_sum = 0.0f32;
        for m in 0..dc_m {
            for c in 0..dc_h {
                let g = c / dc_cg;
                let w0 = base_vals[side * 2 * dc_h + c] + kc_vals[(m * 2 + side) * 2 * dc_ng + g];
                let w1 = base_vals[(side * 2 + 1) * dc_h + c]
                    + kc_vals[((m * 2 + side) * 2 + 1) * dc_ng + g];
                let cur = x_vals[m * dc_h + c];
                let prev = if m == 0 {
                    0.0
                } else {
                    x_vals[(m - 1) * dc_h + c]
                };
                let expected = w0 * cur + w1 * prev;
                let actual = y_vec[m * dc_h + c];
                let err = (actual - expected).abs();
                max_err = max_err.max(err);
                if m == 0 {
                    assert!(
                        (actual - w0 * cur).abs() < 1e-5,
                        "side {side} row 0 must have zero tap-1 contribution"
                    );
                } else {
                    tap1_diff_sum += (actual - w0 * cur).abs();
                }
            }
        }
        assert!(
            max_err < 1e-5,
            "run_dynamic_conv2 side={side} max_abs_err {max_err} >= 1e-5"
        );
        assert!(
            tap1_diff_sum > 1e-2,
            "run_dynamic_conv2 side={side} rows 1..3 tap-1 contribution unexpectedly near zero"
        );
    }

    let emb_f32: Vec<f32> = (0..(vocab_size * hidden_size))
        .map(|i| {
            let v = i / hidden_size;
            let d = i % hidden_size;
            ((((v * 17 + d * 13 + (v * d) % 7 + 3) % 41) as f32) - 20.0) * 0.04
        })
        .collect();
    let emb_cpu_f16 = Tensor::from_f32(&emb_f32, &[vocab_size, hidden_size], Device::Cpu)
        .expect("from_f32 token_embd failed")
        .to_dtype(DType::F16)
        .expect("token_embd to_dtype F16 failed");

    let build_target = |device: Device| -> Lfm3Model {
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
            bos_token_id: 1,
            eos_token_id: 31,
            pad_token_id: mask_token_id,
            tie_word_embeddings: true,
            use_sandwich_norm: true,
        };
        let stages = partition_layer_stages(num_target_layers, &[device])
            .expect("partition_layer_stages failed");
        let token_embd = if device == Device::Cpu {
            emb_cpu_f16.clone()
        } else {
            emb_cpu_f16
                .to_device(device)
                .expect("token_embd to_device failed")
        };
        let output_norm = make_norm(hidden_size, 99, device);
        let full_rope = build_zero_tail_rope(max_seq_len, head_dim, 4, 1_000_000.0, device)
            .expect("build full_rope failed");
        let sliding_rope = build_zero_tail_rope(max_seq_len, head_dim, 8, 10_000.0, device)
            .expect("build sliding_rope failed");

        let mut layers = Vec::with_capacity(num_target_layers);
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
                    q_proj: make_q4(q_dim, hidden_size, seed + 8, device),
                    k_proj: make_q4(kv_dim, hidden_size, seed + 9, device),
                    v_proj: make_q4(kv_dim, hidden_size, seed + 10, device),
                    gate_proj: make_q4(num_heads, hidden_size, seed + 11, device),
                    o_proj: make_q4(hidden_size, q_dim, seed + 12, device),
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

    let assert_parity =
        |actual: &[f32], expected: &[f32], max_tol: f32, min_cos: f64, label: &str| {
            assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
            let mut max_err = 0.0f32;
            let mut dot = 0.0f64;
            let mut na = 0.0f64;
            let mut nb = 0.0f64;
            for (&a, &b) in actual.iter().zip(expected.iter()) {
                assert!(a.is_finite() && b.is_finite(), "{label}: non-finite value");
                max_err = max_err.max((a - b).abs());
                let af = f64::from(a);
                let bf = f64::from(b);
                dot += af * bf;
                na += af * af;
                nb += bf * bf;
            }
            let denom = (na * nb).sqrt();
            assert!(denom > 0.0, "{label}: zero norm");
            let cos = dot / denom;
            assert!(
                max_err <= max_tol,
                "{label}: max_abs_err {max_err} > {max_tol}"
            );
            assert!(cos >= min_cos, "{label}: cosine {cos} < {min_cos}");
        };

    let assert_tree_valid = |tree: &VerifyTreeSpec, expected_anchor: u32, label: &str| {
        assert_eq!(tree.tokens.len(), block_size, "{label}: tokens len");
        assert_eq!(tree.parents.len(), block_size, "{label}: parents len");
        assert_eq!(tree.depths.len(), block_size, "{label}: depths len");
        assert_eq!(tree.anc_masks.len(), block_size, "{label}: anc_masks len");
        assert_eq!(tree.tokens[0], expected_anchor, "{label}: root token");
        assert_eq!(tree.parents[0], -1, "{label}: root parent");
        assert_eq!(tree.depths[0], 0, "{label}: root depth");
        assert_eq!(tree.anc_masks[0], 1, "{label}: root anc_mask");
        for n in 1..block_size {
            let p = tree.parents[n];
            assert!(
                p >= 0 && (p as usize) < n,
                "{label}: invalid parent {p} for node {n}"
            );
            let pu = p as usize;
            assert_eq!(tree.depths[n], tree.depths[pu] + 1, "{label}: depth[{n}]");
            assert_eq!(
                tree.anc_masks[n],
                tree.anc_masks[pu] | (1u32 << n),
                "{label}: anc_mask[{n}]"
            );
            assert!(
                (tree.tokens[n] as usize) < vocab_size,
                "{label}: token out of vocab"
            );
        }
    };

    let prompt: [u32; 4] = [1, 5, 9, 13];
    let cpu_target = build_target(Device::Cpu);

    let mut plain_state = init_lfm3_state(&cpu_target, 1).expect("init plain_state failed");
    let plain_pre = forward_lfm3_target(&cpu_target, &mut plain_state, &prompt, None, true)
        .expect("plain prefill failed");
    let plain_pre_logits = plain_pre
        .logits
        .to_f32_vec()
        .expect("plain pre logits failed");
    let mut plain_last_logits = plain_pre_logits[3 * vocab_size..4 * vocab_size].to_vec();
    let mut plain_tokens = vec![argmax(&plain_last_logits)];
    for _ in 1..12usize {
        let prev = *plain_tokens.last().expect("plain_tokens non-empty");
        let step_out = forward_lfm3_target(&cpu_target, &mut plain_state, &[prev], None, false)
            .expect("plain decode step failed");
        plain_last_logits = step_out
            .logits
            .to_f32_vec()
            .expect("plain step logits failed");
        plain_tokens.push(argmax(&plain_last_logits));
    }
    assert_eq!(plain_tokens.len(), 12);
    assert_eq!(plain_last_logits.len(), vocab_size);

    let mut spec_state = init_lfm3_state(&cpu_target, 1).expect("init spec_state failed");
    let mut df_state = DFlash2State {
        ctx_k: vec![None; dflash_cpu.layers.len()],
        ctx_v: vec![None; dflash_cpu.layers.len()],
        ctx_len: 0,
    };
    let spec_pre = forward_lfm3_target(&cpu_target, &mut spec_state, &prompt, None, true)
        .expect("spec prefill failed");
    let prefill_taps = spec_pre
        .tapped_hidden
        .expect("expected prefill tapped_hidden");
    build_dflash2_conditioning(&dflash_cpu, &mut df_state, &prefill_taps)
        .expect("build_dflash2_conditioning prefill failed");
    assert_eq!(spec_state.seq_len, 4);
    assert_eq!(df_state.ctx_len, 4);

    let spec_pre_logits = spec_pre
        .logits
        .to_f32_vec()
        .expect("spec pre logits failed");
    let mut anchor_token = argmax(&spec_pre_logits[3 * vocab_size..4 * vocab_size]);
    assert_eq!(anchor_token, plain_tokens[0]);

    let probe_vals: Vec<f32> = (0..(block_size * hidden_size))
        .map(|i| ((((i * 7 + 3) % 19) as f32) - 9.0) * 0.05)
        .collect();
    let probe_h = Tensor::from_f32(&probe_vals, &[1, block_size, hidden_size], Device::Cpu)
        .expect("probe_h failed");
    let layer0_out = run_dflash2_layer(&dflash_cpu, &df_state, 0, &probe_h, df_state.ctx_len)
        .expect("run_dflash2_layer failed");
    assert_eq!(layer0_out.dims(), [1, block_size, hidden_size].as_slice());
    let direct_tree = select_draft_candidates(
        &dflash_cpu,
        &cpu_target.token_embd,
        &layer0_out,
        anchor_token,
    )
    .expect("select_draft_candidates failed");
    assert_tree_valid(&direct_tree, anchor_token, "direct select_draft_candidates");

    let mut spec_tokens = vec![anchor_token];
    let mut history: Vec<u32> = prompt.to_vec();
    history.push(anchor_token);

    let vocab_u32 = vocab_size as u32;
    let t1 = plain_tokens[1];
    let t2 = plain_tokens[2];
    let t3 = plain_tokens[3];
    let w_t1_a = (t1 + 1) % vocab_u32;
    let w_t1_b = (t1 + 2) % vocab_u32;
    let w_t2 = (t2 + 1) % vocab_u32;
    let w_t3_a = (t3 + 1) % vocab_u32;
    let w_t3_b = (t3 + 2) % vocab_u32;
    let partial_parents = vec![-1, 0, 0, 0, 2, 2, 5, 5];
    let partial_depths = vec![0, 1, 1, 1, 2, 2, 3, 3];
    let mut partial_masks = vec![1u32; block_size];
    for n in 1..block_size {
        partial_masks[n] = partial_masks[partial_parents[n] as usize] | (1u32 << n);
    }
    let partial_prop = DraftProposal {
        tree: VerifyTreeSpec {
            tokens: vec![anchor_token, w_t1_a, t1, w_t1_b, w_t2, t2, w_t3_a, w_t3_b],
            parents: partial_parents,
            depths: partial_depths,
            anc_masks: partial_masks,
        },
        draft_ms: 0.0,
    };
    assert_tree_valid(&partial_prop.tree, anchor_token, "forced partial tree");

    let mut empty_pos_df = DFlash2State {
        ctx_k: Vec::new(),
        ctx_v: Vec::new(),
        ctx_len: 4,
    };
    assert!(build_dflash2_conditioning(&dflash_cpu, &mut empty_pos_df, &prefill_taps).is_err());
    assert!(run_dflash2_layer(&dflash_cpu, &empty_pos_df, 0, &probe_h, 4).is_err());

    let mut none_pos_df = DFlash2State {
        ctx_k: vec![None; dflash_cpu.layers.len()],
        ctx_v: vec![None; dflash_cpu.layers.len()],
        ctx_len: 4,
    };
    assert!(build_dflash2_conditioning(&dflash_cpu, &mut none_pos_df, &prefill_taps).is_err());
    assert!(run_dflash2_layer(&dflash_cpu, &none_pos_df, 0, &probe_h, 4).is_err());

    let mut partial_missing_df = df_state.clone();
    partial_missing_df.ctx_v[1] = None;
    let partial_cond =
        build_dflash2_conditioning(&dflash_cpu, &mut partial_missing_df, &prefill_taps);
    assert!(partial_cond.is_err());
    assert!(run_dflash2_layer(&dflash_cpu, &partial_missing_df, 1, &probe_h, 4).is_err());

    let seq_before_reject = spec_state.seq_len;
    let mut bad_tap_target = cpu_target.clone();
    bad_tap_target.tap_layers = vec![0, 3];
    let bad_tap_res = verify_draft_tokens(
        &bad_tap_target,
        &mut spec_state,
        &dflash_cpu,
        &mut df_state,
        &partial_prop,
        &history,
        0.0,
        0,
        1.0,
        42,
    );
    assert!(bad_tap_res.is_err());
    assert_eq!(spec_state.seq_len, seq_before_reject);

    let mut bad_len_df = DFlash2State {
        ctx_k: vec![df_state.ctx_k[0].clone()],
        ctx_v: vec![df_state.ctx_v[0].clone()],
        ctx_len: spec_state.seq_len,
    };
    let bad_len_res = verify_draft_tokens(
        &cpu_target,
        &mut spec_state,
        &dflash_cpu,
        &mut bad_len_df,
        &partial_prop,
        &history,
        0.0,
        0,
        1.0,
        42,
    );
    assert!(bad_len_res.is_err());
    assert_eq!(spec_state.seq_len, seq_before_reject);

    let missing_kv_res = verify_draft_tokens(
        &cpu_target,
        &mut spec_state,
        &dflash_cpu,
        &mut partial_missing_df,
        &partial_prop,
        &history,
        0.0,
        0,
        1.0,
        42,
    );
    assert!(missing_kv_res.is_err());
    assert_eq!(spec_state.seq_len, seq_before_reject);

    let res1 = verify_draft_tokens(
        &cpu_target,
        &mut spec_state,
        &dflash_cpu,
        &mut df_state,
        &partial_prop,
        &history,
        0.0,
        0,
        1.0,
        42,
    )
    .expect("cycle 1 forced partial verify failed");
    assert_eq!(res1.accepted_draft_count, 2);
    assert_eq!(res1.accepted_path, [0, 2, 5]);
    assert_eq!(res1.accepted_tokens, [t1, t2]);
    assert_eq!(res1.bonus_token, t3);
    assert_eq!(spec_state.seq_len, 7);
    assert_eq!(spec_state.seq_len, df_state.ctx_len);
    spec_tokens.extend_from_slice(&res1.accepted_tokens);
    spec_tokens.push(res1.bonus_token);
    history.extend_from_slice(&res1.accepted_tokens);
    history.push(res1.bonus_token);
    assert_eq!(spec_tokens.as_slice(), &plain_tokens[..4]);
    anchor_token = res1.bonus_token;

    let t4 = plain_tokens[4];
    let w_t4_a = (t4 + 1) % vocab_u32;
    let w_t4_b = (t4 + 2) % vocab_u32;
    let zero_parents = vec![-1, 0, 0, 1, 1, 2, 2, 3];
    let zero_depths = vec![0, 1, 1, 2, 2, 2, 2, 3];
    let mut zero_masks = vec![1u32; block_size];
    for n in 1..block_size {
        zero_masks[n] = zero_masks[zero_parents[n] as usize] | (1u32 << n);
    }
    let zero_prop = DraftProposal {
        tree: VerifyTreeSpec {
            tokens: vec![
                anchor_token,
                w_t4_a,
                w_t4_b,
                w_t4_a,
                w_t4_b,
                w_t4_a,
                w_t4_b,
                w_t4_a,
            ],
            parents: zero_parents,
            depths: zero_depths,
            anc_masks: zero_masks,
        },
        draft_ms: 0.0,
    };
    assert_tree_valid(&zero_prop.tree, anchor_token, "forced zero-accept tree");
    let res2 = verify_draft_tokens(
        &cpu_target,
        &mut spec_state,
        &dflash_cpu,
        &mut df_state,
        &zero_prop,
        &history,
        0.0,
        0,
        1.0,
        42,
    )
    .expect("cycle 2 zero-accept verify failed");
    assert_eq!(res2.accepted_draft_count, 0);
    assert_eq!(res2.accepted_path, [0]);
    assert!(res2.accepted_tokens.is_empty());
    assert_eq!(res2.bonus_token, t4);
    assert_eq!(spec_state.seq_len, 8);
    assert_eq!(spec_state.seq_len, df_state.ctx_len);
    spec_tokens.push(res2.bonus_token);
    history.push(res2.bonus_token);
    assert_eq!(spec_tokens.as_slice(), &plain_tokens[..5]);
    anchor_token = res2.bonus_token;

    let mut live_cycles = 0usize;
    while spec_tokens.len() < 12 {
        assert!(live_cycles < 16, "speculative loop exceeded 16 cycles");
        live_cycles += 1;
        let prop =
            propose_draft_block(&dflash_cpu, &df_state, &cpu_target.token_embd, anchor_token)
                .expect("live propose_draft_block failed");
        assert!(prop.draft_ms.is_finite() && prop.draft_ms >= 0.0);
        assert_tree_valid(&prop.tree, anchor_token, "live CPU draft tree");
        let res = verify_draft_tokens(
            &cpu_target,
            &mut spec_state,
            &dflash_cpu,
            &mut df_state,
            &prop,
            &history,
            0.0,
            0,
            1.0,
            42,
        )
        .expect("live verify_draft_tokens failed");
        assert!(res.verify_ms.is_finite() && res.verify_ms >= 0.0);
        assert_eq!(res.accepted_path.len(), res.accepted_draft_count + 1);
        assert_eq!(res.accepted_path[0], 0);
        assert_eq!(res.accepted_tokens.len(), res.accepted_draft_count);
        assert_eq!(spec_state.seq_len, df_state.ctx_len);
        spec_tokens.extend_from_slice(&res.accepted_tokens);
        spec_tokens.push(res.bonus_token);
        history.extend_from_slice(&res.accepted_tokens);
        history.push(res.bonus_token);
        anchor_token = res.bonus_token;
    }

    while plain_tokens.len() < spec_tokens.len() {
        let prev = *plain_tokens.last().expect("plain_tokens non-empty");
        let step_out = forward_lfm3_target(&cpu_target, &mut plain_state, &[prev], None, false)
            .expect("plain alignment decode step failed");
        let step_logits = step_out
            .logits
            .to_f32_vec()
            .expect("plain alignment logits failed");
        plain_tokens.push(argmax(&step_logits));
    }
    assert_eq!(&spec_tokens[..12], &plain_tokens[..12]);
    assert_eq!(spec_tokens, plain_tokens);
    assert_eq!(plain_state.seq_len, spec_state.seq_len);
    assert_eq!(spec_state.seq_len, df_state.ctx_len);

    let plain_extra =
        forward_lfm3_target(&cpu_target, &mut plain_state, &[anchor_token], None, false)
            .expect("plain extra token forward failed");
    let spec_extra =
        forward_lfm3_target(&cpu_target, &mut spec_state, &[anchor_token], None, false)
            .expect("spec extra token forward failed");
    let plain_extra_logits = plain_extra
        .logits
        .to_f32_vec()
        .expect("plain_extra logits failed");
    let spec_extra_logits = spec_extra
        .logits
        .to_f32_vec()
        .expect("spec_extra logits failed");
    assert_parity(
        &spec_extra_logits,
        &plain_extra_logits,
        5e-4,
        0.9999,
        "final speculative vs plain extra-step logits",
    );
    plain_tokens.push(argmax(&plain_extra_logits));

    let mut st_t1 = init_lfm3_state(&cpu_target, 1).expect("init st_t1 failed");
    let mut st_d1 = DFlash2State {
        ctx_k: vec![None; dflash_cpu.layers.len()],
        ctx_v: vec![None; dflash_cpu.layers.len()],
        ctx_len: 0,
    };
    let st_pre1 =
        forward_lfm3_target(&cpu_target, &mut st_t1, &prompt, None, true).expect("st_pre1 failed");
    build_dflash2_conditioning(
        &dflash_cpu,
        &mut st_d1,
        st_pre1.tapped_hidden.as_ref().expect("st_pre1 taps"),
    )
    .expect("st_d1 conditioning failed");
    let st_prop = propose_draft_block(&dflash_cpu, &st_d1, &cpu_target.token_embd, plain_tokens[0])
        .expect("stochastic propose_draft_block failed");

    let mut st_t2 = init_lfm3_state(&cpu_target, 1).expect("init st_t2 failed");
    let mut st_d2 = DFlash2State {
        ctx_k: vec![None; dflash_cpu.layers.len()],
        ctx_v: vec![None; dflash_cpu.layers.len()],
        ctx_len: 0,
    };
    let st_pre2 =
        forward_lfm3_target(&cpu_target, &mut st_t2, &prompt, None, true).expect("st_pre2 failed");
    build_dflash2_conditioning(
        &dflash_cpu,
        &mut st_d2,
        st_pre2.tapped_hidden.as_ref().expect("st_pre2 taps"),
    )
    .expect("st_d2 conditioning failed");

    let mut st_hist = prompt.to_vec();
    st_hist.push(plain_tokens[0]);
    let st_r1 = verify_draft_tokens(
        &cpu_target,
        &mut st_t1,
        &dflash_cpu,
        &mut st_d1,
        &st_prop,
        &st_hist,
        0.8,
        8,
        1.1,
        123,
    )
    .expect("stochastic verify run 1 failed");
    let st_r2 = verify_draft_tokens(
        &cpu_target,
        &mut st_t2,
        &dflash_cpu,
        &mut st_d2,
        &st_prop,
        &st_hist,
        0.8,
        8,
        1.1,
        123,
    )
    .expect("stochastic verify run 2 failed");
    assert_eq!(st_r1.accepted_tokens, st_r2.accepted_tokens);
    assert_eq!(st_r1.bonus_token, st_r2.bonus_token);
    assert_eq!(st_r1.accepted_path, st_r2.accepted_path);
    assert_eq!(st_r1.accepted_draft_count, st_r2.accepted_draft_count);
    assert_eq!(st_t1.seq_len, st_d1.ctx_len);
    assert_eq!(st_t2.seq_len, st_d2.ctx_len);

    let available = detect_available_devices();
    assert!(
        available.iter().any(|dev| dev == "cpu"),
        "detect_available_devices must include cpu, got {available:?}"
    );
    if available.iter().any(|dev| dev == "igpu") {
        let igpu_target = build_target(Device::Igpu);
        let igpu_dflash = load_dflash2_model(gguf_path_str, Device::Igpu)
            .expect("load_dflash2_model iGPU failed");
        let mut igpu_t_state = init_lfm3_state(&igpu_target, 1).expect("init igpu state failed");
        let mut igpu_df_state = DFlash2State {
            ctx_k: vec![None; igpu_dflash.layers.len()],
            ctx_v: vec![None; igpu_dflash.layers.len()],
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
        let mut igpu_anchor = argmax(&igpu_pre_logits[3 * vocab_size..4 * vocab_size]);
        let mut igpu_tokens = vec![igpu_anchor];
        let mut igpu_hist = prompt.to_vec();
        igpu_hist.push(igpu_anchor);

        for _ in 0..2usize {
            let prop = propose_draft_block(
                &igpu_dflash,
                &igpu_df_state,
                &igpu_target.token_embd,
                igpu_anchor,
            )
            .expect("igpu propose_draft_block failed");
            assert_tree_valid(&prop.tree, igpu_anchor, "igpu draft tree");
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
            igpu_tokens.extend_from_slice(&res.accepted_tokens);
            igpu_tokens.push(res.bonus_token);
            igpu_hist.extend_from_slice(&res.accepted_tokens);
            igpu_hist.push(res.bonus_token);
            igpu_anchor = res.bonus_token;
        }

        synchronize_device(Device::Igpu).expect("post-run synchronize_device igpu failed");
        let igpu_mem = query_memory_stats(Device::Igpu);
        assert_eq!(igpu_mem.device, "igpu");
        assert_eq!(
            igpu_mem.cpu_fallback_ops, 0,
            "expected zero cpu_fallback_ops on igpu DFlash2 prefill+draft+verify+rollback, got {}",
            igpu_mem.cpu_fallback_ops
        );

        while plain_tokens.len() < igpu_tokens.len() {
            let prev = *plain_tokens.last().expect("plain_tokens non-empty");
            let step_out = forward_lfm3_target(&cpu_target, &mut plain_state, &[prev], None, false)
                .expect("plain extend for igpu comparison failed");
            let step_logits = step_out
                .logits
                .to_f32_vec()
                .expect("plain extend logits failed");
            plain_tokens.push(argmax(&step_logits));
        }
        assert_eq!(igpu_tokens.as_slice(), &plain_tokens[..igpu_tokens.len()]);
    }

    fs::remove_dir_all(&tmp_dir).expect("failed to clean up temp test directory");
}
