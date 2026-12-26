use crate::types::TurnSummary;

// Formats a single-line human-readable speed and memory benchmark summary.
pub fn format_speed_line(summary: &TurnSummary) -> String {
    if summary.speculative {
        format!(
            "[speed] runtime={} device={} mode=dflash2 ttft={:.1}ms prefill={:.1}tok/s decode={:.2}tok/s p50={:.2}ms/tok p95={:.2}ms/tok accepted={:.2}/pass ({:.1}%) fallbacks={} mem={:.1}MB/{:.1}MB",
            summary.runtime,
            summary.device,
            summary.ttft_ms,
            summary.prefill_tok_per_s,
            summary.decode_tok_per_s,
            summary.p50_ms_per_tok,
            summary.p95_ms_per_tok,
            summary.mean_accepted_per_pass,
            summary.acceptance_pct,
            summary.cpu_fallback_ops,
            summary.peak_host_mb,
            summary.peak_device_mb
        )
    } else {
        format!(
            "[speed] runtime={} device={} mode=plain ttft={:.1}ms prefill={:.1}tok/s decode={:.2}tok/s p50={:.2}ms/tok p95={:.2}ms/tok fallbacks={} mem={:.1}MB/{:.1}MB",
            summary.runtime,
            summary.device,
            summary.ttft_ms,
            summary.prefill_tok_per_s,
            summary.decode_tok_per_s,
            summary.p50_ms_per_tok,
            summary.p95_ms_per_tok,
            summary.cpu_fallback_ops,
            summary.peak_host_mb,
            summary.peak_device_mb
        )
    }
}
