# Score top-k candidates with rank-256 Q8 codebooks and build the best-first verification tree.
from __future__ import annotations

import math
from typing import Any

import fire
import numpy as np

from lfm3_infer.distributed.transfer_stage_activation import transfer_stage_activation
from lfm3_infer.quant.run_quant_linear import run_quant_linear
from lfm3_infer.types.dflash2_types import DFlash2Model
from lfm3_infer.types.lfm3_types import VerifyTreeSpec
from lfm3_infer.types.quant_types import Q8Codebook


def select_draft_candidates(
    model: DFlash2Model,
    target_token_embd: Any,
    h_final: Any,
    anchor_token: int,
) -> VerifyTreeSpec:
    with fire.no_grad():
        cfg = model.config
        b = int(cfg.block_size)
        if b < 2 or b > 32:
            raise ValueError(f"select_draft_candidates: block_size ({b}) must be in 2..=32")
        n_draft = b - 1
        hidden = int(cfg.hidden_size)
        r = int(cfg.selector_rank)
        if r <= 0 or r % 32 != 0:
            raise ValueError(
                f"select_draft_candidates: selector_rank ({r}) must be a positive multiple of 32"
            )
        h_dims = tuple(int(d) for d in h_final.shape)
        if h_dims != (1, b, hidden):
            raise ValueError(
                f"select_draft_candidates: expected h_final {(1, b, hidden)}, got {h_dims}"
            )
        emb_dims = tuple(int(d) for d in target_token_embd.shape)
        if len(emb_dims) != 2 or emb_dims[0] <= 0 or emb_dims[1] != hidden:
            raise ValueError(
                f"select_draft_candidates: target_token_embd {emb_dims} incompatible with hidden={hidden}"
            )
        vocab = emb_dims[0]
        anchor_id = int(anchor_token)
        if anchor_id < 0 or anchor_id >= vocab:
            raise IndexError(
                f"select_draft_candidates: anchor_token {anchor_id} out of bounds for vocab {vocab}"
            )
        if (
            model.selector_pred.rows != vocab
            or model.selector_pred.cols != r
            or model.selector_pred.group_size != 32
            or model.selector_succ.rows != vocab
            or model.selector_succ.cols != r
            or model.selector_succ.group_size != 32
        ):
            raise ValueError(
                f"select_draft_candidates: Q8 codebooks incompatible with [{vocab}, {r}] group_size=32"
            )
        sk = min(int(cfg.selector_top_k), vocab)
        if sk <= 0:
            raise ValueError("select_draft_candidates: selector_top_k must be > 0")

        h_dev = transfer_stage_activation(h_final, str(model.device))
        h_f32 = h_dev.float() if h_dev.dtype != fire.float32 else h_dev
        h_tail = h_f32.narrow(1, 1, n_draft).contiguous()

        embd_dev = str(target_token_embd.device)
        h_for_lm = transfer_stage_activation(h_tail, embd_dev).reshape(n_draft, hidden)
        if embd_dev.lower() == "cpu":
            h_f32_lm = h_for_lm if h_for_lm.dtype == fire.float32 else h_for_lm.float()
            h_t = h_f32_lm.t()
            chunks: list[Any] = []
            for r0 in range(0, vocab, 4096):
                chunk_len = min(4096, vocab - r0)
                chunks.append(
                    target_token_embd.narrow(0, r0, chunk_len).float().matmul(h_t).t().contiguous()
                )
            dlogits_t = fire.cat(chunks, dim=1)
        else:
            emb_dtype = target_token_embd.dtype
            h_cast = h_for_lm.to(dtype=emb_dtype) if h_for_lm.dtype != emb_dtype else h_for_lm
            dlogits_t = h_cast.matmul(target_token_embd.transpose(0, 1)).to(dtype=fire.float32)
        hp_t = run_quant_linear(h_tail, model.selector_hidden).reshape(n_draft, r)

        dlogits_np = np.frombuffer(
            transfer_stage_activation(dlogits_t, "cpu").contiguous().to_bytes(),
            dtype=np.float32,
        ).reshape(n_draft, vocab)
        hp_np = np.frombuffer(
            transfer_stage_activation(hp_t, "cpu").contiguous().to_bytes(),
            dtype=np.float32,
        ).reshape(n_draft, r)

        cand: list[list[int]] = []
        cu: list[np.ndarray] = []
        cm: list[float] = []
        all_arange = np.arange(vocab, dtype=np.int64)

        for k_idx in range(n_draft):
            raw_row = dlogits_np[k_idx]
            row = np.where(np.isnan(raw_row), np.float32(-np.inf), raw_row)
            if sk == vocab:
                cand_idx = all_arange
            else:
                thresh = float(np.partition(row, vocab - sk)[vocab - sk])
                cand_idx = np.flatnonzero(row >= thresh) if not math.isnan(thresh) else all_arange
                if len(cand_idx) < sk:
                    cand_idx = all_arange
            order = np.lexsort((cand_idx, -row[cand_idx].astype(np.float64)))[:sk]
            top_ids = cand_idx[order]
            top_vals = row[top_ids]
            row_max = float(top_vals[0])
            if math.isfinite(row_max):
                valid_mask = ~np.isnan(raw_row)
                sum_all = float(np.sum(np.exp(raw_row[valid_mask].astype(np.float64) - row_max)))
                sum_top = float(np.sum(np.exp(top_vals.astype(np.float64) - row_max)))
                cm_val = float(np.float32(math.log(sum_top) - math.log(sum_all)))
            else:
                cm_val = 0.0
            cand.append([int(tok) for tok in top_ids])
            cu.append(top_vals.astype(np.float64))
            cm.append(cm_val)

        pred_set: set[int] = {anchor_id}
        for k_idx in range(max(n_draft - 1, 0)):
            pred_set.update(cand[k_idx])
        pred_uniq = sorted(pred_set)
        pred_map = {tok: idx for idx, tok in enumerate(pred_uniq)}

        succ_set: set[int] = set()
        for k_idx in range(n_draft):
            succ_set.update(cand[k_idx])
        succ_uniq = sorted(succ_set)
        succ_map = {tok: idx for idx, tok in enumerate(succ_uniq)}

        codebook_vecs: dict[str, np.ndarray] = {}
        cb_items: list[tuple[str, Q8Codebook, list[int]]] = [
            ("pred", model.selector_pred, pred_uniq),
            ("succ", model.selector_succ, succ_uniq),
        ]
        for cb_name, cb, uniq_ids in cb_items:
            n_u = len(uniq_ids)
            blocks = cb.cols // 32
            q_f32 = (
                fire.cat([cb.w_i8.narrow(0, tok, 1) for tok in uniq_ids], dim=0)
                .to(dtype=fire.float32)
                .reshape(n_u, blocks, 32)
            )
            idx_t = fire.tensor(uniq_ids, dtype=fire.int64, device=str(cb.scales.device))
            s_raw = fire.embedding(cb.scales, idx_t).reshape(n_u, blocks, 1)
            s_f32 = transfer_stage_activation(s_raw, str(cb.w_i8.device))
            deq = (q_f32 * s_f32).reshape(n_u, cb.cols)
            codebook_vecs[cb_name] = np.frombuffer(
                transfer_stage_activation(deq, "cpu").contiguous().to_bytes(),
                dtype=np.float32,
            ).reshape(n_u, cb.cols)

        pred_vecs = codebook_vecs["pred"]
        succ_vecs = codebook_vecs["succ"]

        lpo: list[list[list[float]]] = []
        for k_idx in range(n_draft):
            hp_row = hp_np[k_idx].astype(np.float64)
            preds_k = [anchor_id] if k_idx == 0 else cand[k_idx - 1]
            p_indices = [pred_map[p] for p in preds_k]
            s_indices = [succ_map[s] for s in cand[k_idx]]
            p_mat = pred_vecs[p_indices].astype(np.float64)
            s_mat = succ_vecs[s_indices].astype(np.float64)
            dots = (p_mat * hp_row[None, :]) @ s_mat.T
            scores_mat = cu[k_idx][None, :] + dots
            cm_f64 = float(cm[k_idx])
            rows_lpo: list[list[float]] = []
            for pi in range(len(preds_k)):
                sc_row = scores_mat[pi]
                s_max = float(np.max(sc_row))
                if math.isfinite(s_max):
                    lse = s_max + math.log(float(np.sum(np.exp(sc_row - s_max))))
                else:
                    lse = 0.0
                rows_lpo.append([float(np.float32(float(s) - lse + cm_f64)) for s in sc_row])
            lpo.append(rows_lpo)

        tokens: list[int] = [anchor_id]
        parents: list[int] = [-1]
        depths: list[int] = [0]
        anc_masks: list[int] = [1]

        frontier: list[list[Any]] = [[0, c, float(sc)] for c, sc in enumerate(lpo[0][0])]

        for n in range(1, n_draft + 1):
            best_idx = -1
            best_score = float("-inf")
            best_key = (1 << 60, 1 << 60)
            for idx, entry in enumerate(frontier):
                pa = int(entry[0])
                pc = int(entry[1])
                sc = float(entry[2])
                if not math.isfinite(sc):
                    continue
                key = (pa, pc)
                if best_idx < 0 or sc > best_score or (sc == best_score and key < best_key):
                    best_idx = idx
                    best_score = sc
                    best_key = key
            if best_idx < 0:
                raise ValueError(
                    f"select_draft_candidates: exhausted finite frontier at draft node {n}"
                )
            frontier[best_idx][2] = float("-inf")
            pa, pc = best_key
            parent_depth = depths[pa]
            depth = parent_depth + 1
            tokens.append(cand[parent_depth][pc])
            parents.append(pa)
            depths.append(depth)
            anc_masks.append(anc_masks[pa] | (1 << n))

            if depth < n_draft:
                for c, step_lpo in enumerate(lpo[depth][pc]):
                    frontier.append([n, c, float(np.float32(best_score + step_lpo))])

        return VerifyTreeSpec(
            tokens=tokens,
            parents=parents,
            depths=depths,
            anc_masks=anc_masks,
        )
