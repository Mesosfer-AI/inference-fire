use fire::prelude::Device;

use crate::types::DeviceMemorySnapshot;

// Captures point-in-time allocator memory usage and fallback telemetry for a device.
pub fn query_memory_stats(device: Device) -> DeviceMemorySnapshot {
    let mem = fire::backend::memory_stats(device);
    let exec = fire::backend::execution_stats();
    DeviceMemorySnapshot {
        device: device.to_string(),
        active_bytes: mem.active_bytes,
        peak_active_bytes: mem.peak_active_bytes,
        pooled_bytes: mem.reserved_pooled_bytes,
        cpu_fallback_ops: exec.cpu_fallback_ops,
    }
}
