use fire::distributed::ProcessGroup;
use fire::prelude::{Device, FireError, FireResult};

use crate::types::TpContext;

// Initializes an in-process Fire process group and binds each tensor-parallel rank to a device.
pub fn init_multi_gpu_group(devices: &[Device], tp_size: usize) -> FireResult<Vec<TpContext>> {
    if devices.is_empty() {
        return Err(FireError::InvalidArgument(
            "init_multi_gpu_group: devices slice cannot be empty".into(),
        ));
    }
    if tp_size == 0 {
        return Err(FireError::InvalidArgument(
            "init_multi_gpu_group: tp_size must be >= 1".into(),
        ));
    }
    let groups = ProcessGroup::init_inproc(tp_size)?;
    Ok(groups
        .into_iter()
        .enumerate()
        .map(|(rank, group)| TpContext {
            rank,
            world_size: tp_size,
            group,
            device: devices[rank % devices.len()],
        })
        .collect())
}
