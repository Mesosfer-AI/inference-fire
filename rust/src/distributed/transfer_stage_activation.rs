use fire::prelude::{Device, FireResult, Tensor};

// Transfers a stage activation tensor to the target device with a zero-copy fast path when resident.
pub fn transfer_stage_activation(tensor: &Tensor, target_device: Device) -> FireResult<Tensor> {
    if tensor.device() == target_device {
        Ok(tensor.clone())
    } else {
        tensor.to_device(target_device)
    }
}
