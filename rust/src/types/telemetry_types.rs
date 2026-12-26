use serde::{Deserialize, Serialize};

// Per-cycle and per-turn inference telemetry and benchmark summary structures.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CycleSample {
    pub draft_ms: f64,
    pub verify_ms: f64,
    pub total_ms: f64,
    pub accepted_tokens: usize,
    pub proposed_tokens: usize,
    pub emitted_tokens: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TurnTelemetry {
    pub runtime: String,
    pub device: String,
    pub speculative: bool,
    pub prompt_tokens: usize,
    pub prefill_ms: f64,
    pub generated_tokens: usize,
    pub decode_ms: f64,
    pub cycles: Vec<CycleSample>,
    pub fallback_ops_start: u64,
    pub fallback_ops_end: u64,
    pub peak_device_bytes: usize,
    pub peak_host_bytes: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TurnSummary {
    pub runtime: String,
    pub device: String,
    pub speculative: bool,
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub ttft_ms: f64,
    pub prefill_tok_per_s: f64,
    pub decode_ms: f64,
    pub decode_tok_per_s: f64,
    pub p50_ms_per_tok: f64,
    pub p95_ms_per_tok: f64,
    pub draft_cycles: usize,
    pub mean_accepted_per_pass: f64,
    pub acceptance_pct: f64,
    pub cpu_fallback_ops: u64,
    pub peak_device_mb: f64,
    pub peak_host_mb: f64,
}
