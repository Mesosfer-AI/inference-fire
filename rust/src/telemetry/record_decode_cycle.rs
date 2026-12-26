use fire::prelude::{Device, FireError, FireResult};

use crate::device::{query_memory_stats, synchronize_device};
use crate::types::{CycleSample, TurnTelemetry};

// Synchronizes devices, refreshes peaks, and records one decode cycle sample.
#[allow(clippy::too_many_arguments)]
pub fn record_decode_cycle(
    telemetry: &mut TurnTelemetry,
    devices: &[Device],
    draft_ms: f64,
    verify_ms: f64,
    total_ms: f64,
    accepted_tokens: usize,
    proposed_tokens: usize,
    emitted_tokens: usize,
) -> FireResult<()> {
    if !draft_ms.is_finite() || draft_ms < 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "record_decode_cycle: draft_ms must be finite and >= 0.0, got {draft_ms}"
        )));
    }
    if !verify_ms.is_finite() || verify_ms < 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "record_decode_cycle: verify_ms must be finite and >= 0.0, got {verify_ms}"
        )));
    }
    if !total_ms.is_finite() || total_ms < 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "record_decode_cycle: total_ms must be finite and >= 0.0, got {total_ms}"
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

    telemetry.cycles.push(CycleSample {
        draft_ms,
        verify_ms,
        total_ms,
        accepted_tokens,
        proposed_tokens,
        emitted_tokens,
    });
    telemetry.decode_ms += total_ms;
    telemetry.generated_tokens = telemetry.generated_tokens.saturating_add(emitted_tokens);

    Ok(())
}
