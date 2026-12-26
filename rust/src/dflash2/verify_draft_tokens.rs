use std::collections::HashSet;
use std::time::Instant;

use fire::prelude::{DType, FireError, FireResult, NoGradGuard, Tensor};

use crate::device::synchronize_device;
use crate::dflash2::build_dflash2_conditioning;
use crate::lfm3::{forward_lfm3_target, rollback_lfm3_state};
use crate::types::{
    DFlash2Model, DFlash2State, DraftProposal, Lfm3Model, Lfm3State, VerifyCycleResult,
};

// Verifies a speculative draft tree in one target pass, rolls back state, and updates drafter context.
#[allow(clippy::too_many_arguments)]
pub fn verify_draft_tokens(
    target: &Lfm3Model,
    target_state: &mut Lfm3State,
    dflash: &DFlash2Model,
    dflash_state: &mut DFlash2State,
    proposal: &DraftProposal,
    history: &[u32],
    temperature: f32,
    top_k: usize,
    repeat_penalty: f32,
    seed: u64,
) -> FireResult<VerifyCycleResult> {
    let _ng = NoGradGuard::new();
    if target_state.seq_len != dflash_state.ctx_len {
        return Err(FireError::InvalidArgument(format!(
            "verify_draft_tokens: target seq_len ({}) != dflash ctx_len ({})",
            target_state.seq_len, dflash_state.ctx_len
        )));
    }
    let m = proposal.tree.tokens.len();
    if m == 0
        || proposal.tree.parents.len() != m
        || proposal.tree.depths.len() != m
        || proposal.tree.anc_masks.len() != m
    {
        return Err(FireError::ShapeMismatch(format!(
            "verify_draft_tokens: invalid tree lengths tokens={m}, parents={}, depths={}, anc_masks={}",
            proposal.tree.parents.len(),
            proposal.tree.depths.len(),
            proposal.tree.anc_masks.len()
        )));
    }
    if !temperature.is_finite() || temperature < 0.0 || !repeat_penalty.is_finite() {
        return Err(FireError::InvalidArgument(format!(
            "verify_draft_tokens: invalid temperature={temperature} or repeat_penalty={repeat_penalty}"
        )));
    }

    if target.tap_layers != dflash.config.target_layer_ids {
        return Err(FireError::InvalidArgument(format!(
            "verify_draft_tokens: target tap_layers ({:?}) != dflash target_layer_ids ({:?})",
            target.tap_layers, dflash.config.target_layer_ids
        )));
    }
    if target.config.hidden_size != dflash.config.hidden_size {
        return Err(FireError::InvalidArgument(format!(
            "verify_draft_tokens: target hidden_size ({}) != dflash hidden_size ({})",
            target.config.hidden_size, dflash.config.hidden_size
        )));
    }

    let pos0 = target_state.seq_len;
    let num_draft_layers = dflash.layers.len();
    let k_len = dflash_state.ctx_k.len();
    let v_len = dflash_state.ctx_v.len();
    let dflash_empty = k_len == 0 && v_len == 0;
    let dflash_valid_len = k_len == num_draft_layers && v_len == num_draft_layers;
    let dflash_len_ok = (dflash_empty && pos0 == 0) || dflash_valid_len;
    if !dflash_len_ok {
        return Err(FireError::InvalidArgument(format!(
            "verify_draft_tokens: invalid dflash_state len ({k_len}, {v_len}) for layers={num_draft_layers}, ctx_len={pos0}"
        )));
    }
    if pos0 > 0 {
        if dflash_empty {
            return Err(FireError::InvalidArgument(format!(
                "verify_draft_tokens: dflash_state ctx_k/ctx_v empty for pos0={pos0}"
            )));
        }
        let ctx_iter = dflash_state.ctx_k.iter().zip(dflash_state.ctx_v.iter());
        for (l, (ck, cv)) in ctx_iter.enumerate() {
            match (ck.as_ref(), cv.as_ref()) {
                (Some(k_t), Some(v_t)) => {
                    if k_t.dims().len() != 4
                        || v_t.dims().len() != 4
                        || k_t.dims()[2] < pos0
                        || v_t.dims()[2] < pos0
                    {
                        return Err(FireError::ShapeMismatch(format!(
                            "verify_draft_tokens: dflash_state layer {l} shape {:?}/{:?} < pos0={pos0}",
                            k_t.dims(),
                            v_t.dims()
                        )));
                    }
                }
                _ => {
                    return Err(FireError::InvalidArgument(format!(
                        "verify_draft_tokens: dflash_state missing ctx_k/ctx_v at layer {l} (pos0={pos0})"
                    )));
                }
            }
        }
    }
    let mut devices = Vec::with_capacity(target.stages.len() + 3);
    for stage in &target.stages {
        if !devices.contains(&stage.device) {
            devices.push(stage.device);
        }
    }
    for dev in [target.embed_device, target.final_device, dflash.device] {
        if !devices.contains(&dev) {
            devices.push(dev);
        }
    }
    for &dev in &devices {
        synchronize_device(dev)?;
    }
    let t0 = Instant::now();

    let verify_out = forward_lfm3_target(
        target,
        target_state,
        &proposal.tree.tokens,
        Some(&proposal.tree),
        true,
    )?;
    let l_dims = verify_out.logits.dims();
    if l_dims.len() != 3 || l_dims[0] != 1 || l_dims[1] != m || l_dims[2] == 0 {
        return Err(FireError::ShapeMismatch(format!(
            "verify_draft_tokens: unexpected logits shape {l_dims:?} for tree size {m}"
        )));
    }
    let vocab = l_dims[2];
    let logits_vec = verify_out.logits.to_f32_vec()?;

    let splitmix_u01 = |step_pos: u64, draw: u64| -> f64 {
        let mut x = seed
            ^ step_pos.wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ draw.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^= x >> 31;
        ((x >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    };

    let mut row = 0usize;
    let mut accepted_path = Vec::with_capacity(m);
    let mut accepted_tokens = Vec::with_capacity(m.saturating_sub(1));
    accepted_path.push(0);

    let bonus_token = loop {
        let mut logits_row = logits_vec[row * vocab..(row + 1) * vocab].to_vec();
        if repeat_penalty != 1.0 && repeat_penalty > 0.0 {
            let anchor = &proposal.tree.tokens[..1];
            let mut seen = HashSet::with_capacity(history.len() + accepted_tokens.len() + 1);
            for &tok in history.iter().chain(anchor).chain(accepted_tokens.iter()) {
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
            let matched = (1..m).find(|&r| {
                proposal.tree.parents[r] == row as i32
                    && proposal.tree.tokens[r] == pred_tok
                    && !accepted_path.contains(&r)
            });
            if let Some(next_row) = matched {
                row = next_row;
                accepted_path.push(next_row);
                accepted_tokens.push(pred_tok);
                continue;
            }
            break pred_tok;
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

        let step_pos = (pos0 + accepted_tokens.len() + 1) as u64;
        let mut rejected: HashSet<u32> = HashSet::new();
        let mut gone = 0.0f64;
        let mut draw = 0u64;
        let mut accepted_child: Option<(usize, u32)> = None;

        for r in 1..m {
            if proposal.tree.parents[r] != row as i32 || accepted_path.contains(&r) {
                continue;
            }
            let tok = proposal.tree.tokens[r];
            if rejected.contains(&tok) {
                continue;
            }
            let px = if top_k == 0 || top_k >= vocab {
                dist.get(tok as usize).map_or(0.0, |&(_, p)| p)
            } else {
                dist.binary_search_by_key(&tok, |&(t, _)| t)
                    .map_or(0.0, |i| dist[i].1)
            };
            let rem = 1.0 - gone;
            let accept_prob = if rem <= 0.0 {
                0.0
            } else {
                (px / rem).clamp(0.0, 1.0)
            };
            let u = splitmix_u01(step_pos, draw);
            draw += 1;
            if u < accept_prob {
                accepted_child = Some((r, tok));
                break;
            }
            rejected.insert(tok);
            gone += px;
        }

        if let Some((next_row, tok)) = accepted_child {
            row = next_row;
            accepted_path.push(next_row);
            accepted_tokens.push(tok);
            continue;
        }

        let u_bonus = splitmix_u01(step_pos, 100);
        let res_total: f64 = dist
            .iter()
            .filter(|&&(tok, _)| !rejected.contains(&tok))
            .map(|&(_, p)| p)
            .sum();
        let sampled = if res_total > 0.0 {
            let target_cdf = u_bonus * res_total;
            let mut acc = 0.0f64;
            let mut chosen_tok = fallback_tok;
            for &(tok, p) in &dist {
                if rejected.contains(&tok) {
                    continue;
                }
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
        break sampled;
    };

    let raw_taps = verify_out.tapped_hidden.as_ref().ok_or_else(|| {
        FireError::InvalidArgument(
            "verify_draft_tokens: target forward pass produced no tapped_hidden".into(),
        )
    })?;
    let tap_dims = raw_taps.dims();
    if tap_dims.len() != 3 || tap_dims[0] != 1 || tap_dims[1] != m {
        return Err(FireError::ShapeMismatch(format!(
            "verify_draft_tokens: tapped_hidden shape {tap_dims:?} incompatible with tree len {m}"
        )));
    }
    let tap_dim = tap_dims[2];
    let kept = accepted_path.len();
    let mut path_i32 = Vec::with_capacity(kept);
    for &idx in &accepted_path {
        let v = i32::try_from(idx).map_err(|_| {
            FireError::InvalidArgument(format!(
                "verify_draft_tokens: accepted_path index {idx} overflows i32"
            ))
        })?;
        path_i32.push(v);
    }

    let taps_f32 = if raw_taps.dtype() == DType::F32 {
        raw_taps.clone()
    } else {
        raw_taps.to_dtype(DType::F32)?
    };
    let path_idx = Tensor::from_i32(&path_i32, &[kept], taps_f32.device())?;
    let accepted_taps = taps_f32
        .reshape(&[m, tap_dim])?
        .embedding(&path_idx)?
        .reshape(&[1, kept, tap_dim])?;

    rollback_lfm3_state(target, target_state, pos0, &accepted_path)?;
    build_dflash2_conditioning(dflash, dflash_state, &accepted_taps)?;

    for &dev in &devices {
        synchronize_device(dev)?;
    }
    let verify_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let accepted_draft_count = accepted_tokens.len();

    Ok(VerifyCycleResult {
        accepted_tokens,
        bonus_token,
        accepted_path,
        accepted_draft_count,
        tapped_hidden: Some(accepted_taps),
        verify_ms,
    })
}
