# Aggregate raw turn telemetry into throughput, latency quantiles, acceptance, and memory metrics.
from __future__ import annotations

import math

from lfm3_infer.types.telemetry_types import TurnSummary, TurnTelemetry


def compute_turn_summary(telemetry: TurnTelemetry) -> TurnSummary:
    raw_prefill_ms = float(telemetry.prefill_ms)
    ttft_ms = raw_prefill_ms if (math.isfinite(raw_prefill_ms) and raw_prefill_ms > 0.0) else 0.0
    prefill_s = ttft_ms / 1000.0
    raw_prefill_tps = (float(telemetry.prompt_tokens) / prefill_s) if prefill_s > 0.0 else 0.0
    prefill_tok_per_s = raw_prefill_tps if math.isfinite(raw_prefill_tps) else 0.0

    decode_tokens = sum(max(0, int(c.emitted_tokens)) for c in telemetry.cycles)
    raw_decode_ms = float(telemetry.decode_ms)
    decode_ms = raw_decode_ms if (math.isfinite(raw_decode_ms) and raw_decode_ms > 0.0) else 0.0
    decode_s = decode_ms / 1000.0
    raw_decode_tps = (float(decode_tokens) / decode_s) if decode_s > 0.0 else 0.0
    decode_tok_per_s = raw_decode_tps if math.isfinite(raw_decode_tps) else 0.0

    samples: list[float] = []
    for cycle in telemetry.cycles:
        emitted = int(cycle.emitted_tokens)
        if emitted <= 0:
            continue
        raw_c_ms = float(cycle.total_ms)
        c_ms = raw_c_ms if (math.isfinite(raw_c_ms) and raw_c_ms > 0.0) else 0.0
        samples.extend([c_ms / float(emitted)] * emitted)
    samples.sort()

    p50_ms_per_tok = 0.0
    p95_ms_per_tok = 0.0
    if samples:
        last = len(samples) - 1
        pos50 = 0.50 * last
        lo50 = min(int(math.floor(pos50)), last)
        hi50 = min(int(math.ceil(pos50)), last)
        frac50 = pos50 - lo50
        p50_ms_per_tok = samples[lo50] * (1.0 - frac50) + samples[hi50] * frac50

        pos95 = 0.95 * last
        lo95 = min(int(math.floor(pos95)), last)
        hi95 = min(int(math.ceil(pos95)), last)
        frac95 = pos95 - lo95
        p95_ms_per_tok = samples[lo95] * (1.0 - frac95) + samples[hi95] * frac95

    speculative = bool(telemetry.speculative)
    draft_cycles = len(telemetry.cycles) if speculative else 0
    total_accepted = sum(int(cycle.accepted_tokens) for cycle in telemetry.cycles)
    total_proposed = sum(int(cycle.proposed_tokens) for cycle in telemetry.cycles)
    mean_accepted_per_pass = (
        float(total_accepted) / float(len(telemetry.cycles))
        if (speculative and telemetry.cycles)
        else 0.0
    )
    acceptance_pct = (
        100.0 * float(total_accepted) / float(total_proposed)
        if (speculative and total_proposed > 0)
        else 0.0
    )
    cpu_fallback_ops = max(0, int(telemetry.fallback_ops_end) - int(telemetry.fallback_ops_start))
    peak_device_mb = float(telemetry.peak_device_bytes) / (1024.0 * 1024.0)
    peak_host_mb = float(telemetry.peak_host_bytes) / (1024.0 * 1024.0)

    return TurnSummary(
        runtime=str(telemetry.runtime),
        device=str(telemetry.device),
        speculative=speculative,
        prompt_tokens=int(telemetry.prompt_tokens),
        generated_tokens=int(telemetry.generated_tokens),
        ttft_ms=ttft_ms,
        prefill_tok_per_s=prefill_tok_per_s,
        decode_ms=decode_ms,
        decode_tok_per_s=decode_tok_per_s,
        p50_ms_per_tok=p50_ms_per_tok,
        p95_ms_per_tok=p95_ms_per_tok,
        draft_cycles=draft_cycles,
        mean_accepted_per_pass=mean_accepted_per_pass,
        acceptance_pct=acceptance_pct,
        cpu_fallback_ops=cpu_fallback_ops,
        peak_device_mb=peak_device_mb,
        peak_host_mb=peak_host_mb,
    )
