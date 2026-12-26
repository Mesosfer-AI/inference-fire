use fire::backend::cuda::{cuda_device_count, cuda_is_available};
use fire::backend::igpu_is_available;
use fire::backend::rocm::{rocm_device_count, rocm_is_available};

// Enumerates all runtime-available compute devices in canonical Fire string form.
pub fn detect_available_devices() -> Vec<String> {
    let mut devices = vec!["cpu".to_string()];
    if igpu_is_available() {
        devices.push("igpu".to_string());
    }
    if cuda_is_available() {
        for idx in 0..cuda_device_count() {
            devices.push(format!("cuda:{idx}"));
        }
    }
    if rocm_is_available() {
        for idx in 0..rocm_device_count() {
            devices.push(format!("rocm:{idx}"));
        }
    }
    devices
}
