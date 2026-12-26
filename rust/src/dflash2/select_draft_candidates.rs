use std::collections::HashMap;

use fire::prelude::{DType, Device, FireError, FireResult, NoGradGuard, Tensor};

use crate::distributed::transfer_stage_activation;
use crate::quant::run_quant_linear;
use crate::types::{DFlash2Model, Q8Codebook, VerifyTreeSpec};

// Scores top-k candidates with rank-256 Q8 codebooks and builds the best-first verification tree.
pub fn select_draft_candidates(
    model: &DFlash2Model,
    target_token_embd: &Tensor,
    h_final: &Tensor,
    anchor_token: u32,
) -> FireResult<VerifyTreeSpec> {
    let _ng = NoGradGuard::new();
    let b = model.config.block_size;
    if !(2..=32).contains(&b) {
        return Err(FireError::InvalidArgument(format!(
            "select_draft_candidates: block_size ({b}) must be in 2..=32"
        )));
    }
    let n_draft = b - 1;
    let hidden = model.config.hidden_size;
    let r = model.config.selector_rank;
    if r == 0 || !r.is_multiple_of(32) {
        return Err(FireError::InvalidArgument(format!(
            "select_draft_candidates: selector_rank ({r}) must be a positive multiple of 32"
        )));
    }
    if h_final.dims() != [1, b, hidden] {
        return Err(FireError::ShapeMismatch(format!(
            "select_draft_candidates: expected h_final [1, {b}, {hidden}], got {:?}",
            h_final.dims()
        )));
    }
    let emb_dims = target_token_embd.dims();
    if emb_dims.len() != 2 || emb_dims[0] == 0 || emb_dims[1] != hidden {
        return Err(FireError::ShapeMismatch(format!(
            "select_draft_candidates: target_token_embd {emb_dims:?} incompatible with hidden={hidden}"
        )));
    }
    let vocab = emb_dims[0];
    if (anchor_token as usize) >= vocab {
        return Err(FireError::OutOfBounds(format!(
            "select_draft_candidates: anchor_token {anchor_token} out of bounds for vocab {vocab}"
        )));
    }
    if model.selector_pred.rows != vocab
        || model.selector_pred.cols != r
        || model.selector_pred.group_size != 32
        || model.selector_succ.rows != vocab
        || model.selector_succ.cols != r
        || model.selector_succ.group_size != 32
    {
        return Err(FireError::ShapeMismatch(format!(
            "select_draft_candidates: Q8 codebooks incompatible with [{vocab}, {r}] group_size=32"
        )));
    }
    let sk = model.config.selector_top_k.min(vocab);
    if sk == 0 {
        return Err(FireError::InvalidArgument(
            "select_draft_candidates: selector_top_k must be > 0".into(),
        ));
    }

    let h_dev = transfer_stage_activation(h_final, model.device)?;
    let h_f32 = if h_dev.dtype() == DType::F32 {
        h_dev
    } else {
        h_dev.to_dtype(DType::F32)?
    };
    let h_tail = h_f32.narrow(1, 1, n_draft)?.contiguous()?;

    let embd_dev = target_token_embd.device();
    let h_for_lm = transfer_stage_activation(&h_tail, embd_dev)?;
    let dlogits = if embd_dev == Device::Cpu {
        let h_2d_f32 = h_for_lm.to_dtype(DType::F32)?.reshape(&[n_draft, hidden])?;
        let h_t = h_2d_f32.t()?;
        let mut chunks = Vec::with_capacity(vocab.div_ceil(4096));
        for r0 in (0..vocab).step_by(4096) {
            let chunk_len = (vocab - r0).min(4096);
            let w_chunk = target_token_embd
                .narrow(0, r0, chunk_len)?
                .to_dtype(DType::F32)?;
            let chunk_out = w_chunk.matmul(&h_t)?.t()?.contiguous()?;
            chunks.push(chunk_out);
        }
        let refs: Vec<&Tensor> = chunks.iter().collect();
        Tensor::cat(&refs, 1)?
    } else {
        h_for_lm
            .reshape(&[n_draft, hidden])?
            .to_dtype(target_token_embd.dtype())?
            .matmul(&target_token_embd.t()?)?
            .to_dtype(DType::F32)?
    };
    let hp = run_quant_linear(&h_tail, &model.selector_hidden)?.reshape(&[n_draft, r])?;

    let dlogits_vec = dlogits.to_f32_vec()?;
    let hp_vec = hp.to_f32_vec()?;

    let better = |a_val: f32, a_id: u32, b_val: f32, b_id: u32| -> bool {
        a_val > b_val || (a_val == b_val && a_id < b_id)
    };

    let mut cand: Vec<Vec<u32>> = Vec::with_capacity(n_draft);
    let mut cu: Vec<Vec<f32>> = Vec::with_capacity(n_draft);
    let mut cm: Vec<f32> = Vec::with_capacity(n_draft);

    for k_idx in 0..n_draft {
        let row = &dlogits_vec[k_idx * vocab..(k_idx + 1) * vocab];
        let mut top: Vec<(f32, u32)> = Vec::with_capacity(sk);
        for (v_idx, &raw_val) in row.iter().enumerate() {
            let val = if raw_val.is_nan() {
                f32::NEG_INFINITY
            } else {
                raw_val
            };
            let tok = v_idx as u32;
            if top.len() < sk {
                top.push((val, tok));
                let mut j = top.len() - 1;
                while j > 0 && better(top[j].0, top[j].1, top[j - 1].0, top[j - 1].1) {
                    top.swap(j, j - 1);
                    j -= 1;
                }
            } else if better(val, tok, top[sk - 1].0, top[sk - 1].1) {
                top[sk - 1] = (val, tok);
                let mut j = sk - 1;
                while j > 0 && better(top[j].0, top[j].1, top[j - 1].0, top[j - 1].1) {
                    top.swap(j, j - 1);
                    j -= 1;
                }
            }
        }
        let row_max = f64::from(top[0].0);
        let cm_val = if row_max.is_finite() {
            let sum_all: f64 = row
                .iter()
                .map(|&v| {
                    if v.is_nan() {
                        0.0
                    } else {
                        (f64::from(v) - row_max).exp()
                    }
                })
                .sum();
            let sum_top: f64 = top
                .iter()
                .map(|&(v, _)| (f64::from(v) - row_max).exp())
                .sum();
            (sum_top.ln() - sum_all.ln()) as f32
        } else {
            0.0f32
        };
        cand.push(top.iter().map(|&(_, id)| id).collect());
        cu.push(top.iter().map(|&(val, _)| val).collect());
        cm.push(cm_val);
    }

    let mut pred_uniq: Vec<u32> = Vec::with_capacity(1 + n_draft.saturating_sub(1) * sk);
    pred_uniq.push(anchor_token);
    for &tok in cand.iter().take(n_draft.saturating_sub(1)).flatten() {
        pred_uniq.push(tok);
    }
    pred_uniq.sort_unstable();
    pred_uniq.dedup();
    let pred_map: HashMap<u32, usize> = pred_uniq
        .iter()
        .enumerate()
        .map(|(i, &tok)| (tok, i))
        .collect();

    let mut succ_uniq: Vec<u32> = Vec::with_capacity(n_draft * sk);
    for &tok in cand.iter().flatten() {
        succ_uniq.push(tok);
    }
    succ_uniq.sort_unstable();
    succ_uniq.dedup();
    let succ_map: HashMap<u32, usize> = succ_uniq
        .iter()
        .enumerate()
        .map(|(i, &tok)| (tok, i))
        .collect();

    let gather_codebook = |cb: &Q8Codebook, uniq: &[u32]| -> FireResult<Vec<f32>> {
        let n_u = uniq.len();
        let blocks = cb.cols / 32;
        let mut rows = Vec::with_capacity(n_u);
        let mut uniq_i32 = Vec::with_capacity(n_u);
        for &id in uniq {
            rows.push(cb.w_i8.narrow(0, id as usize, 1)?);
            let id_i32 = i32::try_from(id).map_err(|_| {
                FireError::InvalidArgument(format!(
                    "select_draft_candidates: id {id} overflows i32"
                ))
            })?;
            uniq_i32.push(id_i32);
        }
        let refs: Vec<&Tensor> = rows.iter().collect();
        let q_f32 = Tensor::cat(&refs, 0)?
            .to_dtype(DType::F32)?
            .reshape(&[n_u, blocks, 32])?;
        let idx_t = Tensor::from_i32(&uniq_i32, &[n_u], cb.scales.device())?;
        let s_raw = cb.scales.embedding(&idx_t)?.reshape(&[n_u, blocks, 1])?;
        let s_f32 = transfer_stage_activation(&s_raw, cb.w_i8.device())?;
        q_f32.mul(&s_f32)?.reshape(&[n_u, cb.cols])?.to_f32_vec()
    };

    let pred_vecs = gather_codebook(&model.selector_pred, &pred_uniq)?;
    let succ_vecs = gather_codebook(&model.selector_succ, &succ_uniq)?;

    let mut lpo: Vec<Vec<Vec<f32>>> = Vec::with_capacity(n_draft);
    let mut ph = vec![0.0f64; r];
    let mut scores = vec![0.0f64; sk];

    for k_idx in 0..n_draft {
        let hp_row = &hp_vec[k_idx * r..(k_idx + 1) * r];
        let preds: &[u32] = if k_idx == 0 {
            std::slice::from_ref(&anchor_token)
        } else {
            &cand[k_idx - 1]
        };
        let mut rows_lpo = Vec::with_capacity(preds.len());
        let cm_f64 = f64::from(cm[k_idx]);
        for &pred_tok in preds {
            let p_idx = pred_map[&pred_tok];
            let p_row = &pred_vecs[p_idx * r..(p_idx + 1) * r];
            for ((dst, &pv), &hv) in ph.iter_mut().zip(p_row.iter()).zip(hp_row.iter()) {
                *dst = f64::from(pv) * f64::from(hv);
            }
            let mut s_max = f64::NEG_INFINITY;
            for ((slot, &cu_val), &succ_tok) in scores
                .iter_mut()
                .zip(cu[k_idx].iter())
                .zip(cand[k_idx].iter())
            {
                let s_idx = succ_map[&succ_tok];
                let s_row = &succ_vecs[s_idx * r..(s_idx + 1) * r];
                let dot: f64 = ph
                    .iter()
                    .zip(s_row.iter())
                    .map(|(&a, &b)| a * f64::from(b))
                    .sum();
                let sc = f64::from(cu_val) + dot;
                *slot = sc;
                if sc > s_max {
                    s_max = sc;
                }
            }
            let lse = if s_max.is_finite() {
                s_max + scores.iter().map(|&s| (s - s_max).exp()).sum::<f64>().ln()
            } else {
                0.0
            };
            let row_lpo: Vec<f32> = scores.iter().map(|&s| (s - lse + cm_f64) as f32).collect();
            rows_lpo.push(row_lpo);
        }
        lpo.push(rows_lpo);
    }

    let mut tokens = Vec::with_capacity(b);
    let mut parents = Vec::with_capacity(b);
    let mut depths = Vec::with_capacity(b);
    let mut anc_masks = Vec::with_capacity(b);
    tokens.push(anchor_token);
    parents.push(-1i32);
    depths.push(0usize);
    anc_masks.push(1u32);

    let mut frontier: Vec<(usize, usize, f32)> = Vec::with_capacity(b * sk);
    for (c, &sc) in lpo[0][0].iter().enumerate() {
        frontier.push((0, c, sc));
    }

    for n in 1..=n_draft {
        let mut best_idx: Option<usize> = None;
        let mut best_score = f32::NEG_INFINITY;
        let mut best_key = (usize::MAX, usize::MAX);
        for (idx, &(pa, pc, sc)) in frontier.iter().enumerate() {
            if !sc.is_finite() {
                continue;
            }
            let key = (pa, pc);
            if best_idx.is_none() || sc > best_score || (sc == best_score && key < best_key) {
                best_idx = Some(idx);
                best_score = sc;
                best_key = key;
            }
        }
        let chosen = best_idx.ok_or_else(|| {
            FireError::InvalidArgument(format!(
                "select_draft_candidates: exhausted finite frontier at draft node {n}"
            ))
        })?;
        frontier[chosen].2 = f32::NEG_INFINITY;
        let (pa, pc) = best_key;
        let parent_depth = depths[pa];
        let depth = parent_depth + 1;
        let parent_i32 = i32::try_from(pa).map_err(|_| {
            FireError::InvalidArgument(format!(
                "select_draft_candidates: parent {pa} overflows i32"
            ))
        })?;
        tokens.push(cand[parent_depth][pc]);
        parents.push(parent_i32);
        depths.push(depth);
        anc_masks.push(anc_masks[pa] | (1u32 << n));

        if depth < n_draft {
            for (c, &step_lpo) in lpo[depth][pc].iter().enumerate() {
                frontier.push((n, c, best_score + step_lpo));
            }
        }
    }

    Ok(VerifyTreeSpec {
        tokens,
        parents,
        depths,
        anc_masks,
    })
}
