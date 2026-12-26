use fire::prelude::{Device, FireResult};

use crate::device::{query_memory_stats, synchronize_device};
use crate::types::TurnTelemetry;

// Synchronizes devices and snapshots initial memory and fallback counters for a turn.
pub fn start_turn_timer(
    devices: &[Device],
    runtime: &str,
    device_label: &str,
    speculative: bool,
) -> FireResult<TurnTelemetry> {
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
    let peak_host_bytes = host_snap.peak_active_bytes.max(host_snap.active_bytes);
    let mut fallback_start = host_snap.cpu_fallback_ops;
    let mut peak_device_bytes = 0usize;

    for dev in unique_devices {
        if dev != Device::Cpu {
            let snap = query_memory_stats(dev);
            let dev_peak = snap.peak_active_bytes.max(snap.active_bytes);
            peak_device_bytes = peak_device_bytes.saturating_add(dev_peak);
            fallback_start = fallback_start.max(snap.cpu_fallback_ops);
        }
    }

    Ok(TurnTelemetry {
        runtime: runtime.to_string(),
        device: device_label.to_string(),
        speculative,
        prompt_tokens: 0,
        prefill_ms: 0.0,
        generated_tokens: 0,
        decode_ms: 0.0,
        cycles: Vec::new(),
        fallback_ops_start: fallback_start,
        fallback_ops_end: fallback_start,
        peak_device_bytes,
        peak_host_bytes,
    })
}
