# Format a single-line human-readable speed and memory benchmark summary.
from __future__ import annotations

from lfm3_infer.types.telemetry_types import TurnSummary


def format_speed_line(summary: TurnSummary) -> str:
    if summary.speculative:
        return (
            f"[speed] runtime={summary.runtime} device={summary.device} mode=dflash2 "
            f"ttft={summary.ttft_ms:.1f}ms prefill={summary.prefill_tok_per_s:.1f}tok/s "
            f"decode={summary.decode_tok_per_s:.2f}tok/s p50={summary.p50_ms_per_tok:.2f}ms/tok "
            f"p95={summary.p95_ms_per_tok:.2f}ms/tok "
            f"accepted={summary.mean_accepted_per_pass:.2f}/pass ({summary.acceptance_pct:.1f}%) "
            f"fallbacks={summary.cpu_fallback_ops} "
            f"mem={summary.peak_host_mb:.1f}MB/{summary.peak_device_mb:.1f}MB"
        )
    return (
        f"[speed] runtime={summary.runtime} device={summary.device} mode=plain "
        f"ttft={summary.ttft_ms:.1f}ms prefill={summary.prefill_tok_per_s:.1f}tok/s "
        f"decode={summary.decode_tok_per_s:.2f}tok/s p50={summary.p50_ms_per_tok:.2f}ms/tok "
        f"p95={summary.p95_ms_per_tok:.2f}ms/tok fallbacks={summary.cpu_fallback_ops} "
        f"mem={summary.peak_host_mb:.1f}MB/{summary.peak_device_mb:.1f}MB"
    )
