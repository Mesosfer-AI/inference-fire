// Device discovery, spec resolution, synchronization, and memory telemetry exports.
pub mod detect_available_devices;
pub mod query_memory_stats;
pub mod resolve_device_spec;
pub mod synchronize_device;

pub use detect_available_devices::detect_available_devices;
pub use query_memory_stats::query_memory_stats;
pub use resolve_device_spec::resolve_device_spec;
pub use synchronize_device::synchronize_device;
