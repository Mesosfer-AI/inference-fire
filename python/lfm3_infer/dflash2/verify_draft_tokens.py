# Verify a speculative draft tree in one target pass, roll back state, and update drafter context.
from __future__ import annotations

import math
import time
from collections.abc import Sequence

import fire
import numpy as np

from lfm3_infer.device.synchronize_device import synchronize_device
from lfm3_infer.dflash2.build_dflash2_conditioning import build_dflash2_conditioning
from lfm3_infer.distributed.transfer_stage_activation import transfer_stage_activation
from lfm3_infer.lfm3.forward_lfm3_target import forward_lfm3_target
from lfm3_infer.lfm3.rollback_lfm3_state import rollback_lfm3_state
from lfm3_infer.types.dflash2_types import (
    DFlash2Model,
    DFlash2State,
    DraftProposal,
    VerifyCycleResult,
)
from lfm3_infer.types.lfm3_types import Lfm3Model, Lfm3State


def verify_draft_tokens(
    target: Lfm3Model,
    target_state: Lfm3State,
    dflash: DFlash2Model,
    dflash_state: DFlash2State,
    proposal: DraftProposal,
    history: Sequence[int],
    temperature: float = 0.0,
    top_k: int = 0,
    repeat_penalty: float = 1.0,
    seed: int = 42,
) -> VerifyCycleResult:
    with fire.no_grad():
        if int(target_state.seq_len) != int(dflash_state.ctx_len):
            raise ValueError(
                f"verify_draft_tokens: target seq_len ({target_state.seq_len}) != "
                f"dflash ctx_len ({dflash_state.ctx_len})"
            )
        pos0 = int(target_state.seq_len)
        if pos0 < 0:
            raise ValueError(f"verify_draft_tokens: seq_len must be >= 0, got {pos0}")
        if (
            len(dflash.config.target_layer_ids) == 0
            or list(target.tap_layers) != list(dflash.config.target_layer_ids)
        ):
            raise ValueError(
                f"verify_draft_tokens: target.tap_layers ({list(target.tap_layers)}) != "
                f"dflash.config.target_layer_ids ({list(dflash.config.target_layer_ids)})"
            )
        if int(target.config.hidden_size) != int(dflash.config.hidden_size):
            raise ValueError(
                f"verify_draft_tokens: target hidden_size ({target.config.hidden_size}) != "
                f"dflash hidden_size ({dflash.config.hidden_size})"
            )
        df_theta = float(dflash.config.rope_theta)
        if not math.isfinite(df_theta) or df_theta <= 0.0:
            raise ValueError(f"verify_draft_tokens: invalid dflash rope_theta={df_theta}")
        num_df_layers = len(dflash.layers)
        df_k_len = len(dflash_state.ctx_k)
        df_v_len = len(dflash_state.ctx_v)
        df_empty = df_k_len == 0 and df_v_len == 0
        if df_empty:
            if pos0 > 0:
                raise ValueError(
                    f"verify_draft_tokens: empty dflash_state ctx_k/ctx_v with ctx_len={pos0}"
                )
        elif df_k_len != num_df_layers or df_v_len != num_df_layers:
            raise ValueError(
                f"verify_draft_tokens: dflash_state cache len ({df_k_len}, {df_v_len}) != "
                f"num_layers ({num_df_layers})"
            )
        if pos0 > 0:
            for layer_idx in range(num_df_layers):
                ck = dflash_state.ctx_k[layer_idx]
                cv = dflash_state.ctx_v[layer_idx]
                if ck is None or cv is None:
                    raise ValueError(
                        f"verify_draft_tokens: missing dflash_state ctx_k/ctx_v for layer "
                        f"{layer_idx} with ctx_len={pos0}"
                    )
                ck_dims = tuple(int(d) for d in ck.shape)
                cv_dims = tuple(int(d) for d in cv.shape)
                if len(ck_dims) != 4 or ck_dims[2] < pos0 or len(cv_dims) != 4 or cv_dims[2] < pos0:
                    raise ValueError(
                        f"verify_draft_tokens: dflash_state ctx cache shape "
                        f"{ck_dims}/{cv_dims} shorter than ctx_len={pos0}"
                    )

        tree = proposal.tree
        m = len(tree.tokens)
        if (
            m == 0
            or len(tree.parents) != m
            or len(tree.depths) != m
            or len(tree.anc_masks) != m
        ):
            raise ValueError(
                f"verify_draft_tokens: invalid tree lengths tokens={m}, "
                f"parents={len(tree.parents)}, depths={len(tree.depths)}, "
                f"anc_masks={len(tree.anc_masks)}"
            )
        temp = float(temperature)
        rep_pen = float(repeat_penalty)
        if not math.isfinite(temp) or temp < 0.0 or not math.isfinite(rep_pen):
            raise ValueError(
                f"verify_draft_tokens: invalid temperature={temp} or repeat_penalty={rep_pen}"
            )
        if int(top_k) < 0:
            raise ValueError(f"verify_draft_tokens: top_k must be >= 0, got {top_k}")
        devices: list[str] = []
        for dev_raw in (
            [str(stage.device) for stage in target.stages]
            + [str(target.embed_device), str(target.final_device), str(dflash.device)]
        ):
            if dev_raw not in devices:
                devices.append(dev_raw)
        for dev in devices:
            synchronize_device(dev)
        t0 = time.perf_counter()

        tree_tokens = [int(tok) for tok in tree.tokens]
        verify_out = forward_lfm3_target(target, target_state, tree_tokens, tree, True)
        l_dims = tuple(int(d) for d in verify_out.logits.shape)
        if len(l_dims) != 3 or l_dims[0] != 1 or l_dims[1] != m or l_dims[2] <= 0:
            raise ValueError(
                f"verify_draft_tokens: unexpected logits shape {l_dims} for tree size {m}"
            )
        vocab = l_dims[2]
        logits_np = np.frombuffer(
            transfer_stage_activation(verify_out.logits, "cpu").contiguous().to_bytes(),
            dtype=np.float32,
        ).reshape(m, vocab)

        mask64 = 0xFFFFFFFFFFFFFFFF
        inv_2p53 = 1.0 / float(1 << 53)
        seed_u64 = int(seed) & mask64
        top_k_int = int(top_k)

        row = 0
        accepted_path: list[int] = [0]
        accepted_tokens: list[int] = []
        bonus_token = 0
        all_arange = np.arange(vocab, dtype=np.int64)

        while True:
            logits_row = logits_np[row].copy()
            if rep_pen != 1.0 and rep_pen > 0.0:
                seen_pen: set[int] = set()
                for seq in (history, (tree_tokens[0],), accepted_tokens):
                    for tok_raw in seq:
                        tok = int(tok_raw)
                        if 0 <= tok < vocab and tok not in seen_pen:
                            seen_pen.add(tok)
                            v = float(logits_row[tok])
                            logits_row[tok] = np.float32(v / rep_pen if v > 0.0 else v * rep_pen)

            clean_row = np.where(np.isnan(logits_row), np.float32(-np.inf), logits_row)

            if temp <= 0.0:
                pred_tok = int(np.argmax(clean_row))
                matched_row = -1
                for r in range(1, m):
                    if (
                        int(tree.parents[r]) == row
                        and int(tree.tokens[r]) == pred_tok
                        and r not in accepted_path
                    ):
                        matched_row = r
                        break
                if matched_row >= 0:
                    row = matched_row
                    accepted_path.append(matched_row)
                    accepted_tokens.append(pred_tok)
                    continue
                bonus_token = pred_tok
                break

            inv_temp = 1.0 / temp
            if 0 < top_k_int < vocab:
                thresh = float(np.partition(clean_row, vocab - top_k_int)[vocab - top_k_int])
                cand_idx = (
                    np.flatnonzero(clean_row >= thresh) if not math.isnan(thresh) else all_arange
                )
                if len(cand_idx) < top_k_int:
                    cand_idx = all_arange
                order = np.lexsort((cand_idx, -clean_row[cand_idx].astype(np.float64)))[:top_k_int]
                sel_ids = np.sort(cand_idx[order])
                sel_vals = clean_row[sel_ids].astype(np.float64)
            else:
                sel_ids = all_arange
                sel_vals = clean_row.astype(np.float64)

            scaled = sel_vals * inv_temp
            fallback_tok = int(sel_ids[int(np.argmax(scaled))])
            max_scaled = float(np.max(scaled))
            if math.isfinite(max_scaled):
                weights = np.exp(scaled - max_scaled)
            else:
                weights = np.ones_like(scaled)
            z_sum = float(np.sum(weights))
            inv_z = (
                (1.0 / z_sum)
                if (z_sum > 0.0 and math.isfinite(z_sum))
                else (1.0 / float(max(len(weights), 1)))
            )
            probs = weights * inv_z
            top_k_lookup: dict[int, float] | None = (
                {int(tok): float(p) for tok, p in zip(sel_ids, probs)}
                if (0 < top_k_int < vocab)
                else None
            )

            step_pos = (pos0 + len(accepted_tokens) + 1) & mask64
            rejected: set[int] = set()
            gone = 0.0
            draw = 0
            accepted_child: tuple[int, int] | None = None

            for r in range(1, m):
                if int(tree.parents[r]) != row or r in accepted_path:
                    continue
                tok = int(tree.tokens[r])
                if tok in rejected:
                    continue
                if top_k_lookup is None:
                    px = float(probs[tok]) if 0 <= tok < vocab else 0.0
                else:
                    px = top_k_lookup.get(tok, 0.0)
                rem = 1.0 - gone
                accept_prob = 0.0 if rem <= 0.0 else min(max(px / rem, 0.0), 1.0)
                x = (
                    seed_u64
                    ^ ((step_pos * 0x9E3779B97F4A7C15) & mask64)
                    ^ ((draw * 0xBF58476D1CE4E5B9) & mask64)
                ) & mask64
                x = (x + 0x9E3779B97F4A7C15) & mask64
                x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & mask64
                x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & mask64
                x = (x ^ (x >> 31)) & mask64
                u = float(x >> 11) * inv_2p53
                draw += 1
                if u < accept_prob:
                    accepted_child = (r, tok)
                    break
                rejected.add(tok)
                gone += px

            if accepted_child is not None:
                row, tok = accepted_child
                accepted_path.append(row)
                accepted_tokens.append(tok)
                continue

            xb = (
                seed_u64
                ^ ((step_pos * 0x9E3779B97F4A7C15) & mask64)
                ^ ((100 * 0xBF58476D1CE4E5B9) & mask64)
            ) & mask64
            xb = (xb + 0x9E3779B97F4A7C15) & mask64
            xb = ((xb ^ (xb >> 30)) * 0xBF58476D1CE4E5B9) & mask64
            xb = ((xb ^ (xb >> 27)) * 0x94D049BB133111EB) & mask64
            xb = (xb ^ (xb >> 31)) & mask64
            u_bonus = float(xb >> 11) * inv_2p53

            keep_mask = np.ones(len(sel_ids), dtype=bool)
            if rejected:
                if top_k_lookup is None:
                    for rej_tok in rejected:
                        if 0 <= rej_tok < vocab:
                            keep_mask[rej_tok] = False
                else:
                    for idx_s, tok_s in enumerate(sel_ids):
                        if int(tok_s) in rejected:
                            keep_mask[idx_s] = False
            res_weights = np.where(keep_mask, probs, 0.0)
            res_total = float(np.sum(res_weights))
            if res_total > 0.0:
                target_cdf = u_bonus * res_total
                cdf = np.cumsum(res_weights)
                hits = np.flatnonzero(keep_mask & (cdf >= target_cdf))
                if len(hits) > 0:
                    bonus_token = int(sel_ids[int(hits[0])])
                else:
                    nz = np.flatnonzero(keep_mask)
                    bonus_token = int(sel_ids[int(nz[-1])]) if len(nz) > 0 else fallback_tok
            else:
                bonus_token = fallback_tok
            break

        raw_taps = verify_out.tapped_hidden
        if raw_taps is None:
            raise ValueError(
                "verify_draft_tokens: target forward pass produced no tapped_hidden"
            )
        tap_dims = tuple(int(d) for d in raw_taps.shape)
        if len(tap_dims) != 3 or tap_dims[0] != 1 or tap_dims[1] != m:
            raise ValueError(
                f"verify_draft_tokens: tapped_hidden shape {tap_dims} incompatible with tree len {m}"
            )
        tap_dim = tap_dims[2]
        kept = len(accepted_path)
        taps_f32 = raw_taps.float() if raw_taps.dtype != fire.float32 else raw_taps
        path_idx_t = fire.tensor(accepted_path, dtype=fire.int64, device=str(taps_f32.device))
        accepted_taps = fire.embedding(taps_f32.reshape(m, tap_dim), path_idx_t).reshape(
            1, kept, tap_dim
        )

        rollback_lfm3_state(target, target_state, pos0, accepted_path)
        build_dflash2_conditioning(dflash, dflash_state, accepted_taps)

        for dev in devices:
            synchronize_device(dev)
        verify_ms = (time.perf_counter() - t0) * 1000.0

        return VerifyCycleResult(
            accepted_tokens=accepted_tokens,
            bonus_token=bonus_token,
            accepted_path=accepted_path,
            accepted_draft_count=len(accepted_tokens),
            tapped_hidden=accepted_taps,
            verify_ms=verify_ms,
        )
