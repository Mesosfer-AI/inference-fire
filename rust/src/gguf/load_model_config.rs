use std::fs;

use serde_json::Value;

use crate::types::Lfm3Config;

// Parses a Hugging Face LFM3 config.json file into a validated Lfm3Config struct.
pub fn load_model_config(config_path: &str) -> Result<Lfm3Config, String> {
    let raw = fs::read_to_string(config_path)
        .map_err(|err| format!("failed to read config '{config_path}': {err}"))?;
    let root: Value = serde_json::from_str(&raw)
        .map_err(|err| format!("failed to parse JSON in '{config_path}': {err}"))?;

    let req_usize = |obj: &Value, key: &str| -> Result<usize, String> {
        let val = obj.get(key).and_then(Value::as_u64).ok_or_else(|| {
            format!("missing or invalid integer field '{key}' in '{config_path}'")
        })?;
        usize::try_from(val)
            .map_err(|_| format!("integer field '{key}' overflows usize in '{config_path}'"))
    };

    let req_u32_or_first = |obj: &Value, key: &str| -> Result<u32, String> {
        let raw_val = obj
            .get(key)
            .ok_or_else(|| format!("missing token ID field '{key}' in '{config_path}'"))?;
        let val = raw_val
            .as_u64()
            .or_else(|| {
                raw_val
                    .as_array()
                    .and_then(|arr| arr.first())
                    .and_then(Value::as_u64)
            })
            .ok_or_else(|| format!("invalid token ID field '{key}' in '{config_path}'"))?;
        u32::try_from(val)
            .map_err(|_| format!("token ID field '{key}' overflows u32 in '{config_path}'"))
    };

    let req_f32 = |obj: &Value, key: &str| -> Result<f32, String> {
        let val = obj
            .get(key)
            .and_then(Value::as_f64)
            .ok_or_else(|| format!("missing or invalid float field '{key}' in '{config_path}'"))?;
        Ok(val as f32)
    };

    let opt_bool = |obj: &Value, key: &str, default: bool| -> Result<bool, String> {
        match obj.get(key) {
            None => Ok(default),
            Some(v) => v
                .as_bool()
                .ok_or_else(|| format!("invalid boolean field '{key}' in '{config_path}'")),
        }
    };

    let vocab_size = req_usize(&root, "vocab_size")?;
    let hidden_size = req_usize(&root, "hidden_size")?;
    let intermediate_size = req_usize(&root, "intermediate_size")?;
    let num_hidden_layers = req_usize(&root, "num_hidden_layers")?;
    let num_attention_heads = req_usize(&root, "num_attention_heads")?;
    let num_key_value_heads = req_usize(&root, "num_key_value_heads")?;
    let head_dim = match root.get("head_dim") {
        Some(_) => req_usize(&root, "head_dim")?,
        None if num_attention_heads > 0 => hidden_size / num_attention_heads,
        None => {
            return Err(format!(
                "missing 'head_dim' with zero attention heads in '{config_path}'"
            ))
        }
    };
    let conv_l_cache = if root.get("conv_L_cache").is_some() {
        req_usize(&root, "conv_L_cache")?
    } else {
        req_usize(&root, "conv_l_cache")?
    };
    let sliding_window = req_usize(&root, "sliding_window")?;
    let norm_eps = if root.get("norm_eps").is_some() {
        req_f32(&root, "norm_eps")?
    } else {
        req_f32(&root, "rms_norm_eps")?
    };

    let rope_params = root
        .get("rope_parameters")
        .ok_or_else(|| format!("missing 'rope_parameters' object in '{config_path}'"))?;
    let full_rope = rope_params
        .get("full_attention")
        .ok_or_else(|| format!("missing 'rope_parameters.full_attention' in '{config_path}'"))?;
    let sliding_rope = rope_params
        .get("sliding_attention")
        .ok_or_else(|| format!("missing 'rope_parameters.sliding_attention' in '{config_path}'"))?;

    let full_rope_theta = req_f32(full_rope, "rope_theta")?;
    let full_partial_rotary_factor = req_f32(full_rope, "partial_rotary_factor")?;
    let sliding_rope_theta = req_f32(sliding_rope, "rope_theta")?;

    let layer_types_arr = root
        .get("layer_types")
        .and_then(Value::as_array)
        .ok_or_else(|| format!("missing or invalid 'layer_types' array in '{config_path}'"))?;
    let mut layer_types = Vec::with_capacity(layer_types_arr.len());
    for (idx, item) in layer_types_arr.iter().enumerate() {
        let name = item
            .as_str()
            .ok_or_else(|| format!("non-string layer_types[{idx}] in '{config_path}'"))?;
        layer_types.push(name.to_owned());
    }

    let bos_token_id = req_u32_or_first(&root, "bos_token_id")?;
    let eos_token_id = req_u32_or_first(&root, "eos_token_id")?;
    let pad_token_id = req_u32_or_first(&root, "pad_token_id")?;
    let tie_word_embeddings = opt_bool(&root, "tie_word_embeddings", true)?;
    let use_sandwich_norm = opt_bool(&root, "use_sandwich_norm", true)?;

    Ok(Lfm3Config {
        vocab_size,
        hidden_size,
        intermediate_size,
        num_hidden_layers,
        num_attention_heads,
        num_key_value_heads,
        head_dim,
        conv_l_cache,
        sliding_window,
        norm_eps,
        full_rope_theta,
        full_partial_rotary_factor,
        sliding_rope_theta,
        layer_types,
        bos_token_id,
        eos_token_id,
        pad_token_id,
        tie_word_embeddings,
        use_sandwich_norm,
    })
}
