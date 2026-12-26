use fire::prelude::{Device, FireError, FireResult};

use crate::device::{query_memory_stats, synchronize_device};
use crate::types::TurnTelemetry;

// Synchronizes devices, refreshes memory and fallback peaks, and records prefill metrics.
pub fn record_prefill_metrics(
    telemetry: &mut TurnTelemetry,
    devices: &[Device],
    prompt_tokens: usize,
    prefill_ms: f64,
    emitted_first_token: bool,
) -> FireResult<()> {
    if !prefill_ms.is_finite() || prefill_ms < 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "record_prefill_metrics: prefill_ms must be finite and >= 0.0, got {prefill_ms}"
        )));
    }

    let mut unique_devices = Vec::with_capacity(devices.len());
    for &dev in devices {
        if !unique_devices.contains(&dev) {
            unique_devices.push(dev);
        }
    }
    for &dev in &unique_devices {
        synchronize_device(dev)?;
    }

    let host_snap = query_memory_stats(Device::Cpu);
    let host_peak = host_snap.peak_active_bytes.max(host_snap.active_bytes);
    telemetry.peak_host_bytes = telemetry.peak_host_bytes.max(host_peak);
    let mut fb = host_snap.cpu_fallback_ops;

    let mut device_peak = 0usize;
    for dev in unique_devices {
        if dev != Device::Cpu {
            let snap = query_memory_stats(dev);
            let dev_peak = snap.peak_active_bytes.max(snap.active_bytes);
            device_peak = device_peak.saturating_add(dev_peak);
            fb = fb.max(snap.cpu_fallback_ops);
        }
    }
    telemetry.peak_device_bytes = telemetry.peak_device_bytes.max(device_peak);
    telemetry.fallback_ops_end = telemetry.fallback_ops_end.max(fb);

    telemetry.prompt_tokens = prompt_tokens;
    telemetry.prefill_ms = prefill_ms;
    if emitted_first_token {
        telemetry.generated_tokens = telemetry.generated_tokens.saturating_add(1);
    }

    Ok(())
}
