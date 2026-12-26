# Stream one LFM3 assistant turn in speculative DFlash2 or plain mode with synchronized telemetry.
from __future__ import annotations

import math
import time
from collections.abc import Sequence
from typing import Any

import fire
import numpy as np

from lfm3_infer.device.synchronize_device import synchronize_device
from lfm3_infer.dflash2.build_dflash2_conditioning import build_dflash2_conditioning
from lfm3_infer.dflash2.propose_draft_block import propose_draft_block
from lfm3_infer.dflash2.verify_draft_tokens import verify_draft_tokens
from lfm3_infer.distributed.transfer_stage_activation import transfer_stage_activation
from lfm3_infer.lfm3.forward_lfm3_target import forward_lfm3_target
from lfm3_infer.lfm3.init_lfm3_state import init_lfm3_state
from lfm3_infer.telemetry.compute_turn_summary import compute_turn_summary
from lfm3_infer.telemetry.export_telemetry_json import export_telemetry_json
from lfm3_infer.telemetry.format_speed_line import format_speed_line
from lfm3_infer.telemetry.record_decode_cycle import record_decode_cycle
from lfm3_infer.telemetry.record_prefill_metrics import record_prefill_metrics
from lfm3_infer.telemetry.start_turn_timer import start_turn_timer
from lfm3_infer.tokenizer.decode_token_chunk import decode_token_chunk
from lfm3_infer.tokenizer.encode_prompt import encode_prompt
from lfm3_infer.tokenizer.render_lfm3_chat_template import render_lfm3_chat_template
from lfm3_infer.types.cli_types import ChatSession, ChatTurn
from lfm3_infer.types.dflash2_types import DFlash2Model, DFlash2State
from lfm3_infer.types.lfm3_types import Lfm3Model
from lfm3_infer.types.telemetry_types import TurnSummary


def stream_assistant_turn(
    session: ChatSession,
    target: Lfm3Model,
    dflash: DFlash2Model | None,
    tokenizer: Any,
    user_message: str,
    active_devices: Sequence[Any],
    device_label: str,
    out: Any,
) -> tuple[str, TurnSummary]:
    if isinstance(active_devices, (str, bytes)):
        raise ValueError(
            f"stream_assistant_turn: active_devices must be a sequence, got {type(active_devices).__name__}"
        )
    max_tokens = int(session.args.max_tokens)
    if max_tokens <= 0:
        raise ValueError(f"stream_assistant_turn: max_tokens must be > 0, got {max_tokens}")
    temp = float(session.args.temperature)
    top_k_int = int(session.args.top_k)
    rep_pen = float(session.args.repeat_penalty)
    seed_int = int(session.args.seed)
    if not math.isfinite(temp) or temp < 0.0:
        raise ValueError(f"stream_assistant_turn: invalid temperature={temp}")
    if top_k_int < 0:
        raise ValueError(f"stream_assistant_turn: invalid top_k={top_k_int}")
    if not math.isfinite(rep_pen) or rep_pen <= 0.0:
        raise ValueError(f"stream_assistant_turn: invalid repeat_penalty={rep_pen}")
    if seed_int < 0:
        raise ValueError(f"stream_assistant_turn: invalid seed={seed_int}")

    turns = list(session.history) + [ChatTurn(role="user", content=user_message)]
    prompt_text = render_lfm3_chat_template(
        turns, enable_thinking=bool(session.args.enable_thinking)
    )
    prompt_ids = encode_prompt(tokenizer, prompt_text)
    if not prompt_ids:
        raise ValueError("stream_assistant_turn: encoded prompt is empty")

    stop_tokens: set[int] = {int(target.config.eos_token_id)}
    for marker in ("<|im_end|>", "<|endoftext|>"):
        try:
            marker_ids = encode_prompt(tokenizer, marker)
            if len(marker_ids) == 1:
                stop_tokens.add(int(marker_ids[0]))
        except Exception:
            pass

    use_spec = (not bool(session.args.plain)) and (dflash is not None)
    telemetry = start_turn_timer(active_devices, "python", device_label, use_spec)

    sync_devices: list[str] = []
    for dev in (
        list(active_devices)
        + [s.device for s in target.stages]
        + [target.embed_device, target.final_device]
        + ([dflash.device] if use_spec and dflash is not None else [])
    ):
        dev_str = str(dev)
        if dev_str not in sync_devices:
            sync_devices.append(dev_str)

    target_state = init_lfm3_state(target, 1)
    dflash_state = DFlash2State()
    generated_ids: list[int] = []
    history: list[int] = list(prompt_ids)
    decoded_prev = ""
    prefill_taps: Any = None
    mask64 = 0xFFFFFFFFFFFFFFFF
    inv_2p53 = 1.0 / float(1 << 53)
    seed_u64 = seed_int & mask64
    all_arange: Any = None

    with fire.no_grad():
        is_prefill = True
        enter_spec_loop = False

        while True:
            for dev in sync_devices:
                synchronize_device(dev)
            t0 = time.perf_counter()

            step_ids = prompt_ids if is_prefill else [generated_ids[-1]]
            fwd_out = forward_lfm3_target(target, target_state, step_ids, None, False)
            if is_prefill:
                prefill_taps = fwd_out.tapped_hidden

            l_dims = tuple(int(d) for d in fwd_out.logits.shape)
            if len(l_dims) != 3 or l_dims[0] != 1 or l_dims[1] <= 0 or l_dims[2] <= 0:
                raise ValueError(f"stream_assistant_turn: unexpected logits shape {l_dims}")
            vocab = l_dims[2]
            logits_row = (
                np.frombuffer(
                    transfer_stage_activation(fwd_out.logits, "cpu").contiguous().to_bytes(),
                    dtype=np.float32,
                )
                .reshape(l_dims[1], vocab)[-1]
                .copy()
            )

            if rep_pen != 1.0:
                seen_pen: set[int] = set()
                for tok_raw in history:
                    tok = int(tok_raw)
                    if 0 <= tok < vocab and tok not in seen_pen:
                        seen_pen.add(tok)
                        val = float(logits_row[tok])
                        logits_row[tok] = np.float32(val / rep_pen if val > 0.0 else val * rep_pen)

            clean_row = np.where(np.isnan(logits_row), np.float32(-np.inf), logits_row)
            if temp <= 0.0:
                next_tok = int(np.argmax(clean_row))
            else:
                if all_arange is None or len(all_arange) != vocab:
                    all_arange = np.arange(vocab, dtype=np.int64)
                inv_temp = 1.0 / temp
                if 0 < top_k_int < vocab:
                    thresh = float(np.partition(clean_row, vocab - top_k_int)[vocab - top_k_int])
                    cand_idx = (
                        np.flatnonzero(clean_row >= thresh)
                        if not math.isnan(thresh)
                        else all_arange
                    )
                    if len(cand_idx) < top_k_int:
                        cand_idx = all_arange
                    order = np.lexsort((cand_idx, -clean_row[cand_idx].astype(np.float64)))[
                        :top_k_int
                    ]
                    sel_ids = np.sort(cand_idx[order])
                    sel_vals = clean_row[sel_ids].astype(np.float64)
                else:
                    sel_ids = all_arange
                    sel_vals = clean_row.astype(np.float64)

                scaled = sel_vals * inv_temp
                fallback_tok = int(sel_ids[int(np.argmax(scaled))])
                max_scaled = float(np.max(scaled))
                weights = (
                    np.exp(scaled - max_scaled)
                    if math.isfinite(max_scaled)
                    else np.ones_like(scaled)
                )
                z_sum = float(np.sum(weights))
                inv_z = (
                    (1.0 / z_sum)
                    if (z_sum > 0.0 and math.isfinite(z_sum))
                    else (1.0 / float(max(len(weights), 1)))
                )
                probs = weights * inv_z

                step_pos = int(target_state.seq_len) & mask64
                xb = (
                    seed_u64
                    ^ ((step_pos * 0x9E3779B97F4A7C15) & mask64)
                    ^ ((100 * 0xBF58476D1CE4E5B9) & mask64)
                ) & mask64
                xb = (xb + 0x9E3779B97F4A7C15) & mask64
                xb = ((xb ^ (xb >> 30)) * 0xBF58476D1CE4E5B9) & mask64
                xb = ((xb ^ (xb >> 27)) * 0x94D049BB133111EB) & mask64
                xb = (xb ^ (xb >> 31)) & mask64
                u_sample = float(xb >> 11) * inv_2p53

                total_p = float(np.sum(probs))
                if total_p > 0.0:
                    cdf = np.cumsum(probs)
                    hits = np.flatnonzero(cdf >= u_sample * total_p)
                    next_tok = int(sel_ids[int(hits[0])]) if len(hits) > 0 else int(sel_ids[-1])
                else:
                    next_tok = fallback_tok

            for dev in sync_devices:
                synchronize_device(dev)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            stopped = next_tok in stop_tokens

            if is_prefill:
                record_prefill_metrics(
                    telemetry, active_devices, len(prompt_ids), elapsed_ms, not stopped
                )
                if stopped:
                    break
                generated_ids.append(next_tok)
                history.append(next_tok)
                decoded_now = decode_token_chunk(tokenizer, generated_ids).rstrip("\uFFFD")
                if len(decoded_now) > len(decoded_prev):
                    out.write(decoded_now[len(decoded_prev) :])
                    out.flush()
                    decoded_prev = decoded_now
                if len(generated_ids) >= max_tokens:
                    break
                if use_spec and dflash is not None:
                    enter_spec_loop = True
                    break
                is_prefill = False
            else:
                emitted = 0 if stopped else 1
                record_decode_cycle(
                    telemetry, active_devices, 0.0, elapsed_ms, elapsed_ms, 0, 0, emitted
                )
                if stopped:
                    break
                generated_ids.append(next_tok)
                history.append(next_tok)
                decoded_now = decode_token_chunk(tokenizer, generated_ids).rstrip("\uFFFD")
                if len(decoded_now) > len(decoded_prev):
                    out.write(decoded_now[len(decoded_prev) :])
                    out.flush()
                    decoded_prev = decoded_now
                if len(generated_ids) >= max_tokens:
                    break

        if enter_spec_loop and dflash is not None:
            if prefill_taps is None:
                raise ValueError(
                    "stream_assistant_turn: speculative prefill produced no tapped_hidden"
                )
            build_dflash2_conditioning(dflash, dflash_state, prefill_taps)
            anchor_token = generated_ids[-1]

            while len(generated_ids) < max_tokens:
                proposal = propose_draft_block(dflash, dflash_state, target.token_embd, anchor_token)
                proposed_count = max(len(proposal.tree.tokens) - 1, 0)
                result = verify_draft_tokens(
                    target,
                    target_state,
                    dflash,
                    dflash_state,
                    proposal,
                    history,
                    temp,
                    top_k_int,
                    rep_pen,
                    seed_u64,
                )

                cycle_tokens = [int(t) for t in result.accepted_tokens] + [int(result.bonus_token)]
                emitted_this_cycle = 0
                hit_stop = False
                for tok in cycle_tokens:
                    if tok in stop_tokens:
                        hit_stop = True
                        break
                    if len(generated_ids) >= max_tokens:
                        break
                    generated_ids.append(tok)
                    history.append(tok)
                    emitted_this_cycle += 1

                record_decode_cycle(
                    telemetry,
                    active_devices,
                    proposal.draft_ms,
                    result.verify_ms,
                    proposal.draft_ms + result.verify_ms,
                    result.accepted_draft_count,
                    proposed_count,
                    emitted_this_cycle,
                )

                if emitted_this_cycle > 0:
                    decoded_now = decode_token_chunk(tokenizer, generated_ids).rstrip("\uFFFD")
                    if len(decoded_now) > len(decoded_prev):
                        out.write(decoded_now[len(decoded_prev) :])
                        out.flush()
                        decoded_prev = decoded_now

                if hit_stop or len(generated_ids) >= max_tokens:
                    break
                anchor_token = int(result.bonus_token)

    if generated_ids:
        final_decoded = decode_token_chunk(tokenizer, generated_ids)
        if len(final_decoded) > len(decoded_prev):
            out.write(final_decoded[len(decoded_prev) :])
            out.flush()
            decoded_prev = final_decoded

    summary = compute_turn_summary(telemetry)
    out.write("\n" + format_speed_line(summary) + "\n")
    out.flush()

    clean_assistant = (
        decoded_prev.split("</think>", 1)[1].lstrip()
        if "</think>" in decoded_prev
        else decoded_prev
    )
    session.history.append(ChatTurn(role="user", content=user_message))
    session.history.append(ChatTurn(role="assistant", content=clean_assistant))

    if session.args.telemetry_out:
        export_telemetry_json(summary, session.args.telemetry_out)

    return decoded_prev, summary
