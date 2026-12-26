use fire::prelude::{Device, FireResult};

// Synchronizes all pending asynchronous compute work on the target device.
pub fn synchronize_device(device: Device) -> FireResult<()> {
    fire::backend::synchronize(device)
}
