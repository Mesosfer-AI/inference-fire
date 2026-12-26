use crate::types::{TurnSummary, TurnTelemetry};

// Aggregates raw turn telemetry into throughput, latency quantiles, acceptance, and memory metrics.
pub fn compute_turn_summary(telemetry: &TurnTelemetry) -> TurnSummary {
    let ttft_ms = if telemetry.prefill_ms.is_finite() && telemetry.prefill_ms > 0.0 {
        telemetry.prefill_ms
    } else {
        0.0
    };
    let prefill_s = ttft_ms / 1000.0;
    let prefill_tok_per_s = if prefill_s > 0.0 {
        let r = telemetry.prompt_tokens as f64 / prefill_s;
        if r.is_finite() {
            r
        } else {
            0.0
        }
    } else {
        0.0
    };
    let decode_tokens: usize = telemetry.cycles.iter().map(|c| c.emitted_tokens).sum();
    let decode_ms = if telemetry.decode_ms.is_finite() && telemetry.decode_ms > 0.0 {
        telemetry.decode_ms
    } else {
        0.0
    };
    let decode_s = decode_ms / 1000.0;
    let decode_tok_per_s = if decode_s > 0.0 {
        let r = decode_tokens as f64 / decode_s;
        if r.is_finite() {
            r
        } else {
            0.0
        }
    } else {
        0.0
    };

    let mut samples = Vec::new();
    for cycle in &telemetry.cycles {
        if cycle.emitted_tokens == 0 {
            continue;
        }
        let c_ms = if cycle.total_ms.is_finite() && cycle.total_ms > 0.0 {
            cycle.total_ms
        } else {
            0.0
        };
        let ms_per_tok = c_ms / cycle.emitted_tokens as f64;
        samples.resize(
            samples.len().saturating_add(cycle.emitted_tokens),
            ms_per_tok,
        );
    }
    samples.sort_by(f64::total_cmp);

    let (p50_ms_per_tok, p95_ms_per_tok) = if samples.is_empty() {
        (0.0, 0.0)
    } else {
        let last = samples.len() - 1;
        let quantile = |p: f64| -> f64 {
            let pos = p * last as f64;
            let lo = (pos.floor() as usize).min(last);
            let hi = (pos.ceil() as usize).min(last);
            let frac = pos - lo as f64;
            samples[lo] * (1.0 - frac) + samples[hi] * frac
        };
        (quantile(0.50), quantile(0.95))
    };

    let draft_cycles = if telemetry.speculative {
        telemetry.cycles.len()
    } else {
        0
    };
    let total_accepted: usize = telemetry.cycles.iter().map(|c| c.accepted_tokens).sum();
    let total_proposed: usize = telemetry.cycles.iter().map(|c| c.proposed_tokens).sum();
    let mean_accepted_per_pass = if telemetry.speculative && !telemetry.cycles.is_empty() {
        total_accepted as f64 / telemetry.cycles.len() as f64
    } else {
        0.0
    };
    let acceptance_pct = if telemetry.speculative && total_proposed > 0 {
        100.0 * total_accepted as f64 / total_proposed as f64
    } else {
        0.0
    };
    let fb_end = telemetry.fallback_ops_end;
    let cpu_fallback_ops = fb_end.saturating_sub(telemetry.fallback_ops_start);
    let peak_device_mb = telemetry.peak_device_bytes as f64 / (1024.0 * 1024.0);
    let peak_host_mb = telemetry.peak_host_bytes as f64 / (1024.0 * 1024.0);

    TurnSummary {
        runtime: telemetry.runtime.clone(),
        device: telemetry.device.clone(),
        speculative: telemetry.speculative,
        prompt_tokens: telemetry.prompt_tokens,
        generated_tokens: telemetry.generated_tokens,
        ttft_ms,
        prefill_tok_per_s,
        decode_ms,
        decode_tok_per_s,
        p50_ms_per_tok,
        p95_ms_per_tok,
        draft_cycles,
        mean_accepted_per_pass,
        acceptance_pct,
        cpu_fallback_ops,
        peak_device_mb,
        peak_host_mb,
    }
}
