use fire::prelude::Device;

use crate::types::PipelineStage;

// Partitions transformer layers evenly across available devices into contiguous pipeline stages.
pub fn partition_layer_stages(
    num_layers: usize,
    devices: &[Device],
) -> Result<Vec<PipelineStage>, String> {
    if num_layers == 0 {
        return Err("partition_layer_stages: num_layers must be > 0".to_string());
    }
    if devices.is_empty() {
        return Err("partition_layer_stages: devices cannot be empty".to_string());
    }
    let stage_count = devices.len().min(num_layers);
    let base = num_layers / stage_count;
    let rem = num_layers % stage_count;
    let mut stages = Vec::with_capacity(stage_count);
    let mut cursor = 0usize;
    for (idx, &device) in devices.iter().take(stage_count).enumerate() {
        let count = base + usize::from(idx < rem);
        let layer_start = cursor;
        let layer_end = cursor + count;
        cursor = layer_end;
        stages.push(PipelineStage {
            stage_index: idx,
            device,
            layer_start,
            layer_end,
            hosts_drafter: idx + 1 == stage_count,
        });
    }
    Ok(stages)
}
