use fire::prelude::{Device, Tensor};

use crate::dflash2::unpermute_neox_rope_rows;
use crate::gguf::{load_gguf_tensor_raw, open_gguf_mmap};
use crate::quant::{repack_q4_0_to_fire_int4, unpack_q8_0_to_fire_int8};
use crate::types::{
    DFlash2Config, DFlash2LayerWeights, DFlash2Model, GgufValue, Q8Codebook, QuantLinearWeight,
};

// Loads a DFlash2 GGUF drafter onto the target device with NeoX-to-interleaved RoPE unpermutation.
pub fn load_dflash2_model(dflash_gguf_path: &str, device: Device) -> Result<DFlash2Model, String> {
    let gguf = open_gguf_mmap(dflash_gguf_path)?;
    match gguf.metadata.get("general.architecture") {
        Some(GgufValue::Str(arch)) if arch == "dflash" => {}
        Some(other) => {
            return Err(format!(
                "load_dflash2_model: expected general.architecture == 'dflash', got {other:?}"
            ));
        }
        None => {
            return Err("load_dflash2_model: missing general.architecture metadata".to_owned());
        }
    }

    let parse_usize_val =
        |val: &GgufValue, key: &str| -> Result<usize, String> {
            match val {
                GgufValue::U8(v) => Ok(usize::from(*v)),
                GgufValue::U16(v) => Ok(usize::from(*v)),
                GgufValue::U32(v) => Ok(*v as usize),
                GgufValue::U64(v) => usize::try_from(*v)
                    .map_err(|_| format!("load_dflash2_model: '{key}' overflows")),
                GgufValue::I8(v) if *v >= 0 => Ok(*v as usize),
                GgufValue::I16(v) if *v >= 0 => Ok(*v as usize),
                GgufValue::I32(v) if *v >= 0 => Ok(*v as usize),
                GgufValue::I64(v) if *v >= 0 => usize::try_from(*v)
                    .map_err(|_| format!("load_dflash2_model: '{key}' overflows")),
                other => Err(format!(
                    "load_dflash2_model: expected non-negative integer for '{key}', got {other:?}"
                )),
            }
        };

    let get_usize = |key: &str, default: Option<usize>| -> Result<usize, String> {
        match gguf.metadata.get(key) {
            Some(val) => parse_usize_val(val, key),
            None => default.ok_or_else(|| format!("load_dflash2_model: missing metadata '{key}'")),
        }
    };

    let get_u32 = |key: &str, default: Option<u32>| -> Result<u32, String> {
        match gguf.metadata.get(key) {
            Some(val) => {
                let n = parse_usize_val(val, key)?;
                u32::try_from(n).map_err(|_| format!("load_dflash2_model: '{key}' overflows u32"))
            }
            None => default.ok_or_else(|| format!("load_dflash2_model: missing metadata '{key}'")),
        }
    };

    let get_f32 = |key: &str, default: Option<f32>| -> Result<f32, String> {
        let out = match gguf.metadata.get(key) {
            Some(GgufValue::F32(v)) => *v,
            Some(GgufValue::F64(v)) => *v as f32,
            Some(GgufValue::U32(v)) => *v as f32,
            Some(GgufValue::I32(v)) => *v as f32,
            Some(GgufValue::U64(v)) => *v as f32,
            Some(GgufValue::I64(v)) => *v as f32,
            Some(other) => {
                return Err(format!(
                    "load_dflash2_model: expected numeric value for '{key}', got {other:?}"
                ));
            }
            None => {
                default.ok_or_else(|| format!("load_dflash2_model: missing metadata '{key}'"))?
            }
        };
        if !out.is_finite() || out <= 0.0 {
            return Err(format!(
                "load_dflash2_model: metadata '{key}' must be finite and > 0, got {out}"
            ));
        }
        Ok(out)
    };

    let hidden_size = get_usize("dflash.embedding_length", None)?;
    let intermediate_size = get_usize("dflash.feed_forward_length", None)?;
    let num_hidden_layers = get_usize("dflash.block_count", None)?;
    let num_attention_heads = get_usize("dflash.attention.head_count", None)?;
    let num_key_value_heads = get_usize("dflash.attention.head_count_kv", None)?;
    let head_dim = get_usize("dflash.attention.key_length", None)?;
    let block_size = get_usize("dflash.block_size", None)?;
    let rope_theta = get_f32("dflash.rope.freq_base", Some(1_000_000.0))?;
    let norm_eps = get_f32("dflash.attention.layer_norm_rms_epsilon", Some(1e-5))?;
    let conv_kernel_size = get_usize("dflash.conv_kernel_size", Some(2))?;
    let conv_group_size = get_usize("dflash.conv_group_size", Some(16))?;
    let selector_rank = get_usize("dflash.selector_rank", Some(256))?;
    let selector_top_k = get_usize("dflash.selector_top_k", Some(16))?;
    let mask_token_id = get_u32("tokenizer.ggml.mask_token_id", Some(124_893))?;

    if hidden_size == 0
        || intermediate_size == 0
        || num_hidden_layers == 0
        || num_attention_heads == 0
        || num_key_value_heads == 0
        || !num_attention_heads.is_multiple_of(num_key_value_heads)
    {
        return Err("load_dflash2_model: invalid layer or attention head counts".to_owned());
    }
    if head_dim == 0 || !head_dim.is_multiple_of(2) {
        return Err(format!(
            "load_dflash2_model: head_dim ({head_dim}) must be a positive even integer"
        ));
    }
    if !(2..=32).contains(&block_size) {
        return Err(format!(
            "load_dflash2_model: block_size ({block_size}) must be in 2..=32"
        ));
    }
    if conv_kernel_size != 2 {
        return Err(format!(
            "load_dflash2_model: unsupported conv_kernel_size {conv_kernel_size} (expected 2)"
        ));
    }
    if conv_group_size == 0 || !hidden_size.is_multiple_of(conv_group_size) {
        return Err(format!(
            "load_dflash2_model: hidden_size ({hidden_size}) not divisible by conv_group_size ({conv_group_size})"
        ));
    }
    if selector_rank == 0 || !selector_rank.is_multiple_of(32) || selector_top_k == 0 {
        return Err(format!(
            "load_dflash2_model: invalid selector_rank ({selector_rank}) or selector_top_k ({selector_top_k})"
        ));
    }

    let target_layer_ids = match gguf.metadata.get("dflash.target_layers") {
        Some(GgufValue::Array(items)) if !items.is_empty() => {
            let mut ids = Vec::with_capacity(items.len());
            for item in items {
                let one_based = parse_usize_val(item, "dflash.target_layers")?;
                if one_based == 0 {
                    return Err(
                        "load_dflash2_model: dflash.target_layers entries must be >= 1".to_owned(),
                    );
                }
                ids.push(one_based - 1);
            }
            ids
        }
        other => {
            return Err(format!(
                "load_dflash2_model: expected non-empty array for dflash.target_layers, got {other:?}"
            ));
        }
    };

    let load_f32_from_raw = |raw: &[u8],
                             expected: &[usize],
                             name: &str|
     -> Result<Tensor, String> {
        let numel = expected
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| format!("load_dflash2_model: element count overflow for '{name}'"))?;
        let expected_bytes = numel
            .checked_mul(4)
            .ok_or_else(|| format!("load_dflash2_model: byte count overflow for '{name}'"))?;
        if raw.len() != expected_bytes {
            return Err(format!(
                "load_dflash2_model: F32 tensor '{name}' expected {expected_bytes} bytes, got {}",
                raw.len()
            ));
        }
        let (chunks, rem) = raw.as_chunks::<4>();
        if !rem.is_empty() {
            return Err(format!(
                "load_dflash2_model: F32 tensor '{name}' byte length not divisible by 4"
            ));
        }
        let vals: Vec<f32> = chunks.iter().map(|&b| f32::from_le_bytes(b)).collect();
        Tensor::from_f32(&vals, expected, device)
            .map_err(|err| format!("load_dflash2_model: failed to upload F32 '{name}': {err}"))
    };

    let load_f32 = |name: &str, expected: &[usize]| -> Result<Tensor, String> {
        let (raw, info) = load_gguf_tensor_raw(&gguf, name)?;
        if info.dims != expected {
            return Err(format!(
                "load_dflash2_model: tensor '{name}' shape {:?} does not match {expected:?}",
                info.dims
            ));
        }
        if info.ggml_type != 0 {
            return Err(format!(
                "load_dflash2_model: tensor '{name}' expected F32 (ggml_type 0), got {}",
                info.ggml_type
            ));
        }
        load_f32_from_raw(raw, expected, name)
    };

    let load_q4 = |name: &str,
                   out_features: usize,
                   in_features: usize,
                   unperm_heads: Option<usize>|
     -> Result<QuantLinearWeight, String> {
        let (raw, info) = load_gguf_tensor_raw(&gguf, name)?;
        if info.dims != [out_features, in_features] {
            return Err(format!(
                "load_dflash2_model: tensor '{name}' shape {:?} does not match [{out_features}, {in_features}]",
                info.dims
            ));
        }
        if info.ggml_type != 2 {
            return Err(format!(
                "load_dflash2_model: tensor '{name}' expected Q4_0 (ggml_type 2), got {}",
                info.ggml_type
            ));
        }
        if let Some(heads) = unperm_heads {
            let unperm = unpermute_neox_rope_rows(raw, heads, head_dim)?;
            repack_q4_0_to_fire_int4(&unperm, out_features, in_features, device)
                .map_err(|err| format!("load_dflash2_model: failed to repack Q4_0 '{name}': {err}"))
        } else {
            repack_q4_0_to_fire_int4(raw, out_features, in_features, device)
                .map_err(|err| format!("load_dflash2_model: failed to repack Q4_0 '{name}': {err}"))
        }
    };

    let load_q8 = |name: &str, expected_cols: usize| -> Result<(Q8Codebook, usize), String> {
        let (raw, info) = load_gguf_tensor_raw(&gguf, name)?;
        if info.dims.len() != 2 || info.dims[0] == 0 || info.dims[1] != expected_cols {
            return Err(format!(
                "load_dflash2_model: tensor '{name}' shape {:?} incompatible with [vocab>0, {expected_cols}]",
                info.dims
            ));
        }
        if info.ggml_type != 8 {
            return Err(format!(
                "load_dflash2_model: tensor '{name}' expected Q8_0 (ggml_type 8), got {}",
                info.ggml_type
            ));
        }
        let rows = info.dims[0];
        let codebook = unpack_q8_0_to_fire_int8(raw, rows, expected_cols, device)
            .map_err(|err| format!("load_dflash2_model: failed to unpack Q8_0 '{name}': {err}"))?;
        Ok((codebook, rows))
    };

    let tap_dim = target_layer_ids
        .len()
        .checked_mul(hidden_size)
        .ok_or_else(|| "load_dflash2_model: tap_dim overflow".to_owned())?;
    let q_dim = num_attention_heads
        .checked_mul(head_dim)
        .ok_or_else(|| "load_dflash2_model: q_dim overflow".to_owned())?;
    let kv_dim = num_key_value_heads
        .checked_mul(head_dim)
        .ok_or_else(|| "load_dflash2_model: kv_dim overflow".to_owned())?;
    let conv_proj_out = (hidden_size / conv_group_size)
        .checked_mul(4)
        .ok_or_else(|| "load_dflash2_model: conv_proj_out overflow".to_owned())?;

    let fc = load_q4("fc.weight", hidden_size, tap_dim, None)?;
    let hidden_norm = load_f32("enc.output_norm.weight", &[hidden_size])?;
    let final_norm = load_f32("output_norm.weight", &[hidden_size])?;
    let selector_hidden = load_q4("selector_hidden.weight", selector_rank, hidden_size, None)?;
    let (selector_pred, vocab_size) = load_q8("selector_predecessor.weight", selector_rank)?;
    let (selector_succ, succ_vocab) = load_q8("selector_successor.weight", selector_rank)?;
    if succ_vocab != vocab_size {
        return Err(format!(
            "load_dflash2_model: selector_successor rows {succ_vocab} != selector_predecessor rows {vocab_size}"
        ));
    }

    let mut layers = Vec::with_capacity(num_hidden_layers);
    for i in 0..num_hidden_layers {
        let in_norm = load_f32(&format!("blk.{i}.attn_norm.weight"), &[hidden_size])?;
        let post_norm = load_f32(&format!("blk.{i}.ffn_norm.weight"), &[hidden_size])?;
        let q_proj = load_q4(
            &format!("blk.{i}.attn_q.weight"),
            q_dim,
            hidden_size,
            Some(num_attention_heads),
        )?;
        let k_proj = load_q4(
            &format!("blk.{i}.attn_k.weight"),
            kv_dim,
            hidden_size,
            Some(num_key_value_heads),
        )?;
        let v_proj = load_q4(&format!("blk.{i}.attn_v.weight"), kv_dim, hidden_size, None)?;
        let o_proj = load_q4(
            &format!("blk.{i}.attn_output.weight"),
            hidden_size,
            q_dim,
            None,
        )?;

        let qn_name = format!("blk.{i}.attn_q_norm.weight");
        let (qn_raw, qn_info) = load_gguf_tensor_raw(&gguf, &qn_name)?;
        if qn_info.dims != [head_dim] || qn_info.ggml_type != 0 {
            return Err(format!(
                "load_dflash2_model: tensor '{qn_name}' expected F32 [{head_dim}], got type {} {:?}",
                qn_info.ggml_type, qn_info.dims
            ));
        }
        let qn_unperm = unpermute_neox_rope_rows(qn_raw, 1, head_dim)?;
        let q_norm = load_f32_from_raw(&qn_unperm, &[head_dim], &qn_name)?;

        let kn_name = format!("blk.{i}.attn_k_norm.weight");
        let (kn_raw, kn_info) = load_gguf_tensor_raw(&gguf, &kn_name)?;
        if kn_info.dims != [head_dim] || kn_info.ggml_type != 0 {
            return Err(format!(
                "load_dflash2_model: tensor '{kn_name}' expected F32 [{head_dim}], got type {} {:?}",
                kn_info.ggml_type, kn_info.dims
            ));
        }
        let kn_unperm = unpermute_neox_rope_rows(kn_raw, 1, head_dim)?;
        let k_norm = load_f32_from_raw(&kn_unperm, &[head_dim], &kn_name)?;

        let attn_conv_proj = load_q4(
            &format!("blk.{i}.attn_conv_proj.weight"),
            conv_proj_out,
            hidden_size,
            None,
        )?;
        let attn_conv_base = load_f32(&format!("blk.{i}.attn_conv_base"), &[2, 2, hidden_size])?;
        let mlp_conv_proj = load_q4(
            &format!("blk.{i}.ffn_conv_proj.weight"),
            conv_proj_out,
            hidden_size,
            None,
        )?;
        let mlp_conv_base = load_f32(&format!("blk.{i}.ffn_conv_base"), &[2, 2, hidden_size])?;

        let w1 = load_q4(
            &format!("blk.{i}.ffn_gate.weight"),
            intermediate_size,
            hidden_size,
            None,
        )?;
        let w3 = load_q4(
            &format!("blk.{i}.ffn_up.weight"),
            intermediate_size,
            hidden_size,
            None,
        )?;
        let w2 = load_q4(
            &format!("blk.{i}.ffn_down.weight"),
            hidden_size,
            intermediate_size,
            None,
        )?;

        layers.push(DFlash2LayerWeights {
            in_norm,
            post_norm,
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm,
            k_norm,
            attn_conv_proj,
            attn_conv_base,
            mlp_conv_proj,
            mlp_conv_base,
            w1,
            w3,
            w2,
        });
    }

    let config = DFlash2Config {
        hidden_size,
        intermediate_size,
        num_hidden_layers,
        num_attention_heads,
        num_key_value_heads,
        head_dim,
        block_size,
        target_layer_ids,
        rope_theta,
        norm_eps,
        conv_kernel_size,
        conv_group_size,
        selector_rank,
        selector_top_k,
        mask_token_id,
        vocab_size,
    };

    Ok(DFlash2Model {
        config,
        device,
        fc,
        hidden_norm,
        final_norm,
        layers,
        selector_hidden,
        selector_pred,
        selector_succ,
    })
}
