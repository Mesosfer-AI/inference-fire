use fire::prelude::{DType, Device, Tensor};

use crate::gguf::load_gguf_tensor_raw;
use crate::lfm3::build_zero_tail_rope;
use crate::quant::{dequant_q6_k_f32, repack_q4_0_to_fire_int4};
use crate::types::{
    GgufFile, Lfm3AttentionWeights, Lfm3Config, Lfm3LayerOperator, Lfm3LayerWeights, Lfm3Model,
    Lfm3ShortConvWeights, PipelineStage, QuantLinearWeight,
};

// Loads an LFM3 target model from mmap GGUF onto pipeline stage devices with chunked FP16 embeddings.
pub fn load_lfm3_model(
    gguf: &GgufFile,
    config: Lfm3Config,
    stages: Vec<PipelineStage>,
    max_seq_len: usize,
    tap_layers: Vec<usize>,
) -> Result<Lfm3Model, String> {
    if stages.is_empty() {
        return Err("load_lfm3_model: stages cannot be empty".to_owned());
    }
    if config.layer_types.len() != config.num_hidden_layers {
        return Err(format!(
            "load_lfm3_model: layer_types len {} does not match num_hidden_layers {}",
            config.layer_types.len(),
            config.num_hidden_layers
        ));
    }
    if max_seq_len == 0 {
        return Err("load_lfm3_model: max_seq_len must be > 0".to_owned());
    }
    if config.head_dim == 0 || !config.head_dim.is_multiple_of(2) {
        return Err(format!(
            "load_lfm3_model: head_dim ({}) must be a positive even integer",
            config.head_dim
        ));
    }
    if !config.full_partial_rotary_factor.is_finite()
        || config.full_partial_rotary_factor < 0.0
        || config.full_partial_rotary_factor > 1.0
    {
        return Err(format!(
            "load_lfm3_model: invalid full_partial_rotary_factor {}",
            config.full_partial_rotary_factor
        ));
    }
    for &tap in &tap_layers {
        if tap >= config.num_hidden_layers {
            return Err(format!(
                "load_lfm3_model: tap layer {tap} out of bounds for {} layers",
                config.num_hidden_layers
            ));
        }
    }

    let embed_device = stages[0].device;
    let final_device = stages
        .last()
        .map(|s| s.device)
        .ok_or_else(|| "load_lfm3_model: stages cannot be empty".to_owned())?;

    let f32_to_f16 = |x: f32| -> u16 {
        let bits = x.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xFF) as i32;
        let mant = bits & 0x007F_FFFF;
        if exp == 0xFF {
            return if mant == 0 {
                sign | 0x7C00
            } else {
                sign | 0x7E00 | ((mant >> 13) as u16)
            };
        }
        let half_exp = exp - 112;
        if half_exp >= 31 {
            return sign | 0x7C00;
        }
        if half_exp <= 0 {
            if half_exp < -10 {
                return sign;
            }
            let sig = mant | 0x0080_0000;
            let shift = (14 - half_exp) as u32;
            let mut h = sig >> shift;
            let half_bit = 1u32 << (shift - 1);
            let rem = sig & ((1u32 << shift) - 1);
            if rem > half_bit || (rem == half_bit && (h & 1) != 0) {
                h += 1;
            }
            return sign | (h as u16);
        }
        let mut h = ((half_exp as u32) << 10) | (mant >> 13);
        let rem = mant & 0x1FFF;
        if rem > 0x1000 || (rem == 0x1000 && (h & 1) != 0) {
            h += 1;
        }
        sign | (h as u16)
    };

    let load_f32 = |name: &str, expected: &[usize], device: Device| -> Result<Tensor, String> {
        let (raw, info) = load_gguf_tensor_raw(gguf, name)?;
        if info.dims != expected {
            return Err(format!(
                "load_lfm3_model: tensor '{name}' shape {:?} does not match {expected:?}",
                info.dims
            ));
        }
        if info.ggml_type != 0 {
            return Err(format!(
                "load_lfm3_model: tensor '{name}' expected F32 (ggml_type 0), got {}",
                info.ggml_type
            ));
        }
        Tensor::from_bytes(raw, expected, DType::F32, device)
            .map_err(|err| format!("load_lfm3_model: failed to load F32 '{name}': {err}"))
    };

    let load_linear = |name: &str,
                       out_features: usize,
                       in_features: usize,
                       device: Device|
     -> Result<QuantLinearWeight, String> {
        let (raw, info) = load_gguf_tensor_raw(gguf, name)?;
        if info.dims != [out_features, in_features] {
            return Err(format!(
                "load_lfm3_model: tensor '{name}' shape {:?} does not match [{out_features}, {in_features}]",
                info.dims
            ));
        }
        match info.ggml_type {
            2 => repack_q4_0_to_fire_int4(raw, out_features, in_features, device)
                .map_err(|err| format!("load_lfm3_model: failed to repack Q4_0 '{name}': {err}")),
            0 => {
                let weight =
                    Tensor::from_bytes(raw, &[out_features, in_features], DType::F32, device)
                        .map_err(|err| {
                            format!("load_lfm3_model: failed to load F32 '{name}': {err}")
                        })?;
                Ok(QuantLinearWeight::DenseF32 {
                    weight,
                    out_features,
                    in_features,
                })
            }
            other => Err(format!(
                "load_lfm3_model: tensor '{name}' has unsupported linear ggml_type {other}"
            )),
        }
    };

    let vocab = config.vocab_size;
    let hidden = config.hidden_size;
    let inter = config.intermediate_size;
    let q_dim = config
        .num_attention_heads
        .checked_mul(config.head_dim)
        .ok_or_else(|| "load_lfm3_model: q_dim overflow".to_owned())?;
    let kv_dim = config
        .num_key_value_heads
        .checked_mul(config.head_dim)
        .ok_or_else(|| "load_lfm3_model: kv_dim overflow".to_owned())?;
    let conv_in_dim = hidden
        .checked_mul(3)
        .ok_or_else(|| "load_lfm3_model: shortconv in_proj dim overflow".to_owned())?;

    let (embd_raw, embd_info) = load_gguf_tensor_raw(gguf, "token_embd.weight")?;
    if embd_info.dims != [vocab, hidden] {
        return Err(format!(
            "load_lfm3_model: token_embd.weight shape {:?} does not match [{vocab}, {hidden}]",
            embd_info.dims
        ));
    }
    let total_embd_elems = vocab
        .checked_mul(hidden)
        .ok_or_else(|| "load_lfm3_model: token_embd element count overflow".to_owned())?;
    let total_f16_bytes = total_embd_elems
        .checked_mul(2)
        .ok_or_else(|| "load_lfm3_model: token_embd byte count overflow".to_owned())?;

    let token_embd = match embd_info.ggml_type {
        14 => {
            if !hidden.is_multiple_of(256) {
                return Err(format!(
                    "load_lfm3_model: Q6_K token_embd.weight hidden_size {hidden} not divisible by 256"
                ));
            }
            let row_bytes = (hidden / 256)
                .checked_mul(210)
                .ok_or_else(|| "load_lfm3_model: Q6_K row byte overflow".to_owned())?;
            let mut f16_bytes = Vec::with_capacity(total_f16_bytes);
            let chunk_rows = 4096usize;
            let mut row = 0usize;
            while row < vocab {
                let take_rows = chunk_rows.min(vocab - row);
                let raw_start = row
                    .checked_mul(row_bytes)
                    .ok_or_else(|| "load_lfm3_model: Q6_K raw_start overflow".to_owned())?;
                let raw_end = (row + take_rows)
                    .checked_mul(row_bytes)
                    .ok_or_else(|| "load_lfm3_model: Q6_K raw_end overflow".to_owned())?;
                if raw_end > embd_raw.len() {
                    return Err(format!(
                        "load_lfm3_model: Q6_K token_embd.weight truncated at byte {raw_end}"
                    ));
                }
                let chunk_f32 = dequant_q6_k_f32(&embd_raw[raw_start..raw_end], take_rows, hidden)?;
                for &val in &chunk_f32 {
                    f16_bytes.extend_from_slice(&f32_to_f16(val).to_le_bytes());
                }
                row += take_rows;
            }
            Tensor::from_bytes(&f16_bytes, &[vocab, hidden], DType::F16, final_device)
                .map_err(|err| format!("load_lfm3_model: token_embd F16 upload failed: {err}"))?
        }
        0 => {
            let expected_f32_bytes = total_embd_elems
                .checked_mul(4)
                .ok_or_else(|| "load_lfm3_model: token_embd F32 byte overflow".to_owned())?;
            if embd_raw.len() != expected_f32_bytes {
                return Err(format!(
                    "load_lfm3_model: F32 token_embd.weight expected {expected_f32_bytes} bytes, got {}",
                    embd_raw.len()
                ));
            }
            let mut f16_bytes = Vec::with_capacity(total_f16_bytes);
            for bytes in embd_raw.as_chunks::<4>().0 {
                let val = f32::from_le_bytes(*bytes);
                f16_bytes.extend_from_slice(&f32_to_f16(val).to_le_bytes());
            }
            Tensor::from_bytes(&f16_bytes, &[vocab, hidden], DType::F16, final_device)
                .map_err(|err| format!("load_lfm3_model: token_embd F16 upload failed: {err}"))?
        }
        1 => Tensor::from_bytes(embd_raw, &[vocab, hidden], DType::F16, final_device)
            .map_err(|err| format!("load_lfm3_model: token_embd F16 upload failed: {err}"))?,
        other => {
            return Err(format!(
                "load_lfm3_model: unsupported token_embd.weight ggml_type {other}"
            ));
        }
    };

    let output_norm = load_f32("output_norm.weight", &[hidden], final_device)?;
    let full_rot_pairs =
        ((config.full_partial_rotary_factor * config.head_dim as f32).round() as usize) / 2;
    let full_rope = build_zero_tail_rope(
        max_seq_len,
        config.head_dim,
        full_rot_pairs,
        config.full_rope_theta,
        embed_device,
    )
    .map_err(|err| format!("load_lfm3_model: full_rope build failed: {err}"))?;
    let sliding_rope = build_zero_tail_rope(
        max_seq_len,
        config.head_dim,
        config.head_dim / 2,
        config.sliding_rope_theta,
        embed_device,
    )
    .map_err(|err| format!("load_lfm3_model: sliding_rope build failed: {err}"))?;

    let mut layers = Vec::with_capacity(config.num_hidden_layers);
    for (i, layer_type) in config.layer_types.iter().enumerate() {
        let layer_device = stages
            .iter()
            .find(|s| s.layer_start <= i && i < s.layer_end)
            .map(|s| s.device)
            .ok_or_else(|| format!("load_lfm3_model: no pipeline stage covers layer {i}"))?;

        let op_norm = load_f32(
            &format!("blk.{i}.attn_norm.weight"),
            &[hidden],
            layer_device,
        )?;
        let post_op_norm = load_f32(
            &format!("blk.{i}.post_attention_norm.weight"),
            &[hidden],
            layer_device,
        )?;
        let ffn_norm = load_f32(&format!("blk.{i}.ffn_norm.weight"), &[hidden], layer_device)?;
        let post_ffn_norm = load_f32(
            &format!("blk.{i}.post_ffw_norm.weight"),
            &[hidden],
            layer_device,
        )?;

        let w1 = load_linear(
            &format!("blk.{i}.ffn_gate.weight"),
            inter,
            hidden,
            layer_device,
        )?;
        let w3 = load_linear(
            &format!("blk.{i}.ffn_up.weight"),
            inter,
            hidden,
            layer_device,
        )?;
        let w2 = load_linear(
            &format!("blk.{i}.ffn_down.weight"),
            hidden,
            inter,
            layer_device,
        )?;

        let operator = match layer_type.as_str() {
            "conv" => {
                let in_proj = load_linear(
                    &format!("blk.{i}.shortconv.in_proj.weight"),
                    conv_in_dim,
                    hidden,
                    layer_device,
                )?;
                let conv_w = load_f32(
                    &format!("blk.{i}.shortconv.conv.weight"),
                    &[hidden, config.conv_l_cache],
                    layer_device,
                )?;
                let out_proj = load_linear(
                    &format!("blk.{i}.shortconv.out_proj.weight"),
                    hidden,
                    hidden,
                    layer_device,
                )?;
                Lfm3LayerOperator::ShortConv(Lfm3ShortConvWeights {
                    in_proj,
                    conv_w,
                    out_proj,
                })
            }
            "full_attention" | "sliding_attention" => {
                let q_proj = load_linear(
                    &format!("blk.{i}.attn_q.weight"),
                    q_dim,
                    hidden,
                    layer_device,
                )?;
                let k_proj = load_linear(
                    &format!("blk.{i}.attn_k.weight"),
                    kv_dim,
                    hidden,
                    layer_device,
                )?;
                let v_proj = load_linear(
                    &format!("blk.{i}.attn_v.weight"),
                    kv_dim,
                    hidden,
                    layer_device,
                )?;
                let gate_proj = load_linear(
                    &format!("blk.{i}.attn_gate.weight"),
                    config.num_attention_heads,
                    hidden,
                    layer_device,
                )?;
                let o_proj = load_linear(
                    &format!("blk.{i}.attn_output.weight"),
                    hidden,
                    q_dim,
                    layer_device,
                )?;
                let q_norm = load_f32(
                    &format!("blk.{i}.attn_q_norm.weight"),
                    &[config.head_dim],
                    layer_device,
                )?;
                let k_norm = load_f32(
                    &format!("blk.{i}.attn_k_norm.weight"),
                    &[config.head_dim],
                    layer_device,
                )?;
                Lfm3LayerOperator::Attention(Lfm3AttentionWeights {
                    q_proj,
                    k_proj,
                    v_proj,
                    gate_proj,
                    o_proj,
                    q_norm,
                    k_norm,
                    is_sliding: layer_type == "sliding_attention",
                })
            }
            other => {
                return Err(format!(
                    "load_lfm3_model: unsupported layer_type '{other}' at layer {i}"
                ));
            }
        };

        layers.push(Lfm3LayerWeights {
            layer_idx: i,
            device: layer_device,
            op_norm,
            post_op_norm,
            ffn_norm,
            post_ffn_norm,
            operator,
            w1,
            w3,
            w2,
        });
    }

    Ok(Lfm3Model {
        config,
        stages,
        embed_device,
        final_device,
        token_embd,
        output_norm,
        layers,
        full_rope,
        sliding_rope,
        tap_layers,
    })
}
