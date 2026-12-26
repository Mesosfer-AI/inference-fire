use std::sync::Arc;

use fire::distributed::ProcessGroup;
use fire::prelude::Device;
use serde::{Deserialize, Serialize};

// Device placement, pipeline stage, memory snapshot, and tensor-parallel types.
#[derive(Debug, Clone)]
pub struct DevicePlan {
    pub devices: Vec<Device>,
    pub is_multi_gpu: bool,
    pub tp_size: usize,
}

#[derive(Debug, Clone)]
pub struct PipelineStage {
    pub stage_index: usize,
    pub device: Device,
    pub layer_start: usize,
    pub layer_end: usize,
    pub hosts_drafter: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeviceMemorySnapshot {
    pub device: String,
    pub active_bytes: usize,
    pub peak_active_bytes: usize,
    pub pooled_bytes: usize,
    pub cpu_fallback_ops: u64,
}

#[derive(Debug, Clone)]
pub struct TpContext {
    pub rank: usize,
    pub world_size: usize,
    pub group: Arc<ProcessGroup>,
    pub device: Device,
}
