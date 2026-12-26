# Per-cycle and per-turn inference telemetry and benchmark summary structures.
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class CycleSample:
    draft_ms: float
    verify_ms: float
    total_ms: float
    accepted_tokens: int
    proposed_tokens: int
    emitted_tokens: int = 0


@dataclass
class TurnTelemetry:
    runtime: str = "python"
    device: str = "cpu"
    speculative: bool = True
    prompt_tokens: int = 0
    prefill_ms: float = 0.0
    generated_tokens: int = 0
    decode_ms: float = 0.0
    cycles: list[CycleSample] = field(default_factory=list)
    fallback_ops_start: int = 0
    fallback_ops_end: int = 0
    peak_device_bytes: int = 0
    peak_host_bytes: int = 0


@dataclass
class TurnSummary:
    runtime: str
    device: str
    speculative: bool
    prompt_tokens: int
    generated_tokens: int
    ttft_ms: float
    prefill_tok_per_s: float
    decode_ms: float
    decode_tok_per_s: float
    p50_ms_per_tok: float
    p95_ms_per_tok: float
    draft_cycles: int
    mean_accepted_per_pass: float
    acceptance_pct: float
    cpu_fallback_ops: int
    peak_device_mb: float
    peak_host_mb: float
