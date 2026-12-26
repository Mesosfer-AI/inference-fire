use std::collections::HashSet;
use std::io::Write;
use std::time::Instant;

use fire::prelude::{Device, NoGradGuard, Tensor};
use tokenizers::Tokenizer;

use crate::device::synchronize_device;
use crate::dflash2::{build_dflash2_conditioning, propose_draft_block, verify_draft_tokens};
use crate::lfm3::{forward_lfm3_target, init_lfm3_state};
use crate::telemetry::{
    compute_turn_summary, export_telemetry_json, format_speed_line, record_decode_cycle,
    record_prefill_metrics, start_turn_timer,
};
use crate::tokenizer::{decode_token_chunk, encode_prompt, render_lfm3_chat_template};
use crate::types::{ChatSession, ChatTurn, DFlash2Model, DFlash2State, Lfm3Model, TurnSummary};

// Runs one streaming assistant turn with speculative or plain decoding and records telemetry.
#[allow(clippy::too_many_arguments)]
pub fn stream_assistant_turn<W: Write>(
    session: &mut ChatSession,
    target: &Lfm3Model,
    dflash: Option<&DFlash2Model>,
    tokenizer: &Tokenizer,
    user_message: &str,
    active_devices: &[Device],
    device_label: &str,
    out: &mut W,
) -> Result<(String, TurnSummary), String> {
    let _ng = NoGradGuard::new();
    let temperature = session.args.temperature;
    let top_k = session.args.top_k;
    let repeat_penalty = session.args.repeat_penalty;
    let max_tokens = session.args.max_tokens;
    let seed = session.args.seed;
    if !temperature.is_finite() || temperature < 0.0 {
        return Err(format!(
            "stream_assistant_turn: invalid temperature {temperature}"
        ));
    }
    if !repeat_penalty.is_finite() || repeat_penalty <= 0.0 {
        return Err(format!(
            "stream_assistant_turn: invalid repeat_penalty {repeat_penalty}"
        ));
    }

    let mut turns = session.history.clone();
    turns.push(ChatTurn {
        role: "user".to_string(),
        content: user_message.to_string(),
    });
    let prompt_text = render_lfm3_chat_template(&turns, session.args.enable_thinking);
    let prompt_ids = encode_prompt(tokenizer, &prompt_text)?;
    if prompt_ids.is_empty() {
        return Err("stream_assistant_turn: encoded prompt is empty".to_string());
    }

    let mut stop_ids = HashSet::new();
    stop_ids.insert(target.config.eos_token_id);
    for special in ["<|im_end|>", "<|endoftext|>"] {
        if let Ok([tok]) = encode_prompt(tokenizer, special).as_deref() {
            stop_ids.insert(*tok);
        }
    }

    let use_spec = !session.args.plain && dflash.is_some();
    let mut telemetry = start_turn_timer(active_devices, "rust", device_label, use_spec)
        .map_err(|e| e.to_string())?;
    let mut target_state = init_lfm3_state(target, 1).map_err(|e| e.to_string())?;
    let mut dflash_state = DFlash2State {
        ctx_k: Vec::new(),
        ctx_v: Vec::new(),
        ctx_len: 0,
    };

    let mut sync_devices = Vec::with_capacity(active_devices.len() + target.stages.len() + 3);
    for &dev in active_devices {
        if !sync_devices.contains(&dev) {
            sync_devices.push(dev);
        }
    }
    for stage in &target.stages {
        if !sync_devices.contains(&stage.device) {
            sync_devices.push(stage.device);
        }
    }
    for dev in [target.embed_device, target.final_device] {
        if !sync_devices.contains(&dev) {
            sync_devices.push(dev);
        }
    }
    if let Some(df) = dflash.filter(|df| use_spec && !sync_devices.contains(&df.device)) {
        sync_devices.push(df.device);
    }
    let sync_all = || -> Result<(), String> {
        for &dev in &sync_devices {
            synchronize_device(dev).map_err(|e| e.to_string())?;
        }
        Ok(())
    };

    let sample_last_logit =
        |logits: &Tensor, history: &[u32], step_pos: u64| -> Result<u32, String> {
            let l_dims = logits.dims();
            if l_dims.len() != 3 || l_dims[0] != 1 || l_dims[1] == 0 || l_dims[2] == 0 {
                return Err(format!(
                    "stream_assistant_turn: unexpected logits shape {l_dims:?}"
                ));
            }
            let rows = l_dims[1];
            let vocab = l_dims[2];
            let logits_vec = logits.to_f32_vec().map_err(|e| e.to_string())?;
            let start = (rows - 1) * vocab;
            let mut logits_row = logits_vec[start..start + vocab].to_vec();
            if repeat_penalty != 1.0 && repeat_penalty > 0.0 {
                let mut seen = HashSet::with_capacity(history.len());
                for &tok in history {
                    if (tok as usize) < vocab && seen.insert(tok) {
                        let slot = &mut logits_row[tok as usize];
                        *slot = if *slot > 0.0 {
                            *slot / repeat_penalty
                        } else {
                            *slot * repeat_penalty
                        };
                    }
                }
            }
            if temperature <= 0.0 {
                let mut pred_tok = 0u32;
                let mut best_val = f32::NEG_INFINITY;
                for (idx, &raw_v) in logits_row.iter().enumerate() {
                    let v = if raw_v.is_nan() {
                        f32::NEG_INFINITY
                    } else {
                        raw_v
                    };
                    if idx == 0 || v > best_val {
                        best_val = v;
                        pred_tok = idx as u32;
                    }
                }
                return Ok(pred_tok);
            }

            let inv_temp = 1.0 / f64::from(temperature);
            let selected: Vec<(f32, u32)> = if top_k > 0 && top_k < vocab {
                let mut pairs: Vec<(f32, u32)> = logits_row
                    .iter()
                    .enumerate()
                    .map(|(i, &v)| (if v.is_nan() { f32::NEG_INFINITY } else { v }, i as u32))
                    .collect();
                pairs.select_nth_unstable_by(top_k - 1, |a, b| {
                    b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1))
                });
                pairs.truncate(top_k);
                pairs.sort_unstable_by_key(|&(_, tok)| tok);
                pairs
            } else {
                logits_row
                    .iter()
                    .enumerate()
                    .map(|(i, &v)| (if v.is_nan() { f32::NEG_INFINITY } else { v }, i as u32))
                    .collect()
            };

            let mut max_scaled = f64::NEG_INFINITY;
            let mut fallback_tok = selected[0].1;
            for &(v, tok) in &selected {
                let sc = f64::from(v) * inv_temp;
                if sc > max_scaled {
                    max_scaled = sc;
                    fallback_tok = tok;
                }
            }
            let mut weights = Vec::with_capacity(selected.len());
            let mut z_sum = 0.0f64;
            for &(v, tok) in &selected {
                let w = if max_scaled.is_finite() {
                    (f64::from(v) * inv_temp - max_scaled).exp()
                } else {
                    1.0
                };
                z_sum += w;
                weights.push((tok, w));
            }
            let inv_z = if z_sum > 0.0 && z_sum.is_finite() {
                1.0 / z_sum
            } else {
                1.0 / (weights.len().max(1) as f64)
            };
            let dist: Vec<(u32, f64)> = weights
                .into_iter()
                .map(|(tok, w)| (tok, w * inv_z))
                .collect();

            let mut x = seed
                ^ step_pos.wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ 100u64.wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
            x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            x ^= x >> 31;
            let u = ((x >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
            let total_p: f64 = dist.iter().map(|&(_, p)| p).sum();
            let sampled = if total_p > 0.0 {
                let target_cdf = u * total_p;
                let mut acc = 0.0f64;
                let mut chosen_tok = fallback_tok;
                for &(tok, p) in &dist {
                    chosen_tok = tok;
                    acc += p;
                    if acc >= target_cdf {
                        break;
                    }
                }
                chosen_tok
            } else {
                fallback_tok
            };
            Ok(sampled)
        };

    let emit_delta = |ids: &[u32],
                      flush_incomplete: bool,
                      prev: &mut String,
                      writer: &mut W|
     -> Result<(), String> {
        if ids.is_empty() {
            return Ok(());
        }
        let decoded_now = decode_token_chunk(tokenizer, ids)?;
        if !flush_incomplete && decoded_now.ends_with('\u{FFFD}') {
            return Ok(());
        }
        let delta = if let Some(suffix) = decoded_now.strip_prefix(prev.as_str()) {
            suffix
        } else {
            let mut split = prev
                .bytes()
                .zip(decoded_now.bytes())
                .take_while(|(a, b)| a == b)
                .count();
            while split > 0 && !decoded_now.is_char_boundary(split) {
                split -= 1;
            }
            &decoded_now[split..]
        };
        if !delta.is_empty() {
            writer
                .write_all(delta.as_bytes())
                .map_err(|e| format!("stream_assistant_turn: failed to write output: {e}"))?;
            writer
                .flush()
                .map_err(|e| format!("stream_assistant_turn: failed to flush output: {e}"))?;
        }
        *prev = decoded_now;
        Ok(())
    };

    sync_all()?;
    let t_pre = Instant::now();
    let prefill = forward_lfm3_target(target, &mut target_state, &prompt_ids, None, false)
        .map_err(|e| e.to_string())?;
    let first_tok = sample_last_logit(&prefill.logits, &prompt_ids, target_state.seq_len as u64)?;
    sync_all()?;
    let prefill_ms = t_pre.elapsed().as_secs_f64() * 1000.0;

    let mut full_history = prompt_ids.clone();
    let mut generated_ids: Vec<u32> = Vec::new();
    let mut decoded_prev = String::new();
    let stopped_on_prefill = stop_ids.contains(&first_tok) || max_tokens == 0;
    if stopped_on_prefill {
        record_prefill_metrics(
            &mut telemetry,
            active_devices,
            prompt_ids.len(),
            prefill_ms,
            false,
        )
        .map_err(|e| e.to_string())?;
    } else {
        generated_ids.push(first_tok);
        full_history.push(first_tok);
        record_prefill_metrics(
            &mut telemetry,
            active_devices,
            prompt_ids.len(),
            prefill_ms,
            true,
        )
        .map_err(|e| e.to_string())?;
        emit_delta(&generated_ids, false, &mut decoded_prev, out)?;
    }

    let mut anchor = first_tok;
    if !stopped_on_prefill && generated_ids.len() < max_tokens {
        if let Some(df) = dflash.filter(|_| use_spec) {
            let tapped = prefill.tapped_hidden.as_ref().ok_or_else(|| {
                "stream_assistant_turn: speculative mode requires target tapped_hidden".to_string()
            })?;
            build_dflash2_conditioning(df, &mut dflash_state, tapped).map_err(|e| e.to_string())?;
            let mut spec_stopped = false;
            while !spec_stopped && generated_ids.len() < max_tokens {
                let proposal = propose_draft_block(df, &dflash_state, &target.token_embd, anchor)
                    .map_err(|e| e.to_string())?;
                let verify = verify_draft_tokens(
                    target,
                    &mut target_state,
                    df,
                    &mut dflash_state,
                    &proposal,
                    &full_history,
                    temperature,
                    top_k,
                    repeat_penalty,
                    seed,
                )
                .map_err(|e| e.to_string())?;
                let proposed = proposal.tree.tokens.len().saturating_sub(1);
                let mut emitted_in_cycle = 0usize;
                for tok in verify
                    .accepted_tokens
                    .iter()
                    .copied()
                    .chain(std::iter::once(verify.bonus_token))
                {
                    if stop_ids.contains(&tok) {
                        spec_stopped = true;
                        break;
                    }
                    if generated_ids.len() >= max_tokens {
                        break;
                    }
                    generated_ids.push(tok);
                    full_history.push(tok);
                    emitted_in_cycle += 1;
                    emit_delta(&generated_ids, false, &mut decoded_prev, out)?;
                }
                record_decode_cycle(
                    &mut telemetry,
                    active_devices,
                    proposal.draft_ms,
                    verify.verify_ms,
                    proposal.draft_ms + verify.verify_ms,
                    verify.accepted_draft_count,
                    proposed,
                    emitted_in_cycle,
                )
                .map_err(|e| e.to_string())?;
                anchor = verify.bonus_token;
            }
        } else {
            while generated_ids.len() < max_tokens {
                sync_all()?;
                let t_c = Instant::now();
                let step = forward_lfm3_target(target, &mut target_state, &[anchor], None, false)
                    .map_err(|e| e.to_string())?;
                let next_tok =
                    sample_last_logit(&step.logits, &full_history, target_state.seq_len as u64)?;
                sync_all()?;
                let step_ms = t_c.elapsed().as_secs_f64() * 1000.0;
                if stop_ids.contains(&next_tok) {
                    record_decode_cycle(
                        &mut telemetry,
                        active_devices,
                        0.0,
                        step_ms,
                        step_ms,
                        0,
                        0,
                        0,
                    )
                    .map_err(|e| e.to_string())?;
                    break;
                }
                generated_ids.push(next_tok);
                full_history.push(next_tok);
                emit_delta(&generated_ids, false, &mut decoded_prev, out)?;
                record_decode_cycle(
                    &mut telemetry,
                    active_devices,
                    0.0,
                    step_ms,
                    step_ms,
                    0,
                    0,
                    1,
                )
                .map_err(|e| e.to_string())?;
                anchor = next_tok;
            }
        }
    }

    emit_delta(&generated_ids, true, &mut decoded_prev, out)?;
    let summary = compute_turn_summary(&telemetry);
    let speed_line = format_speed_line(&summary);
    out.write_all(format!("\n{speed_line}\n").as_bytes())
        .map_err(|e| format!("stream_assistant_turn: failed to write speed line: {e}"))?;
    out.flush()
        .map_err(|e| format!("stream_assistant_turn: failed to flush output: {e}"))?;

    let cleaned_assistant = match decoded_prev.split_once("</think>") {
        Some((_, after)) => after.trim_start().to_string(),
        None => decoded_prev.clone(),
    };
    session.history.push(ChatTurn {
        role: "user".to_string(),
        content: user_message.to_string(),
    });
    session.history.push(ChatTurn {
        role: "assistant".to_string(),
        content: cleaned_assistant,
    });

    if let Some(path) = session.args.telemetry_out.as_deref() {
        export_telemetry_json(&summary, path)?;
    }

    Ok((decoded_prev, summary))
}
