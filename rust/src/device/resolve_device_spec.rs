use fire::backend::cuda::{cuda_device_count, cuda_is_available};
use fire::backend::igpu_is_available;
use fire::backend::rocm::{rocm_device_count, rocm_is_available};
use fire::prelude::{Device, FireError, FireResult};

use crate::types::DevicePlan;

// Resolves a CLI device specification and tensor-parallel degree into concrete target devices.
pub fn resolve_device_spec(spec: &str, tp_size: usize) -> FireResult<DevicePlan> {
    if tp_size == 0 {
        return Err(FireError::InvalidArgument(
            "resolve_device_spec: tp_size must be >= 1".into(),
        ));
    }
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return Err(FireError::InvalidArgument(
            "resolve_device_spec: device spec is empty".into(),
        ));
    }
    let lower = trimmed.to_ascii_lowercase();
    let devices = match lower.as_str() {
        "auto" => {
            if cuda_device_count() > 1 {
                (0..cuda_device_count()).map(Device::Cuda).collect()
            } else if cuda_is_available() {
                vec![Device::Cuda(0)]
            } else if rocm_device_count() > 1 {
                (0..rocm_device_count()).map(Device::Rocm).collect()
            } else if rocm_is_available() {
                vec![Device::Rocm(0)]
            } else if igpu_is_available() {
                vec![Device::Igpu]
            } else {
                vec![Device::Cpu]
            }
        }
        "cuda:all" => {
            let count = cuda_device_count();
            if !cuda_is_available() || count == 0 {
                return Err(FireError::BackendUnavailable(
                    "resolve_device_spec: cuda:all requires an available CUDA device".into(),
                ));
            }
            (0..count).map(Device::Cuda).collect()
        }
        "rocm:all" => {
            let count = rocm_device_count();
            if !rocm_is_available() || count == 0 {
                return Err(FireError::BackendUnavailable(
                    "resolve_device_spec: rocm:all requires an available ROCm device".into(),
                ));
            }
            (0..count).map(Device::Rocm).collect()
        }
        _ => {
            let mut parsed = Vec::new();
            for raw in trimmed.split(',') {
                let token = raw.trim();
                if token.is_empty() {
                    return Err(FireError::InvalidArgument(format!(
                        "resolve_device_spec: empty device token in '{spec}'"
                    )));
                }
                parsed.push(Device::parse(token)?);
            }
            if parsed.is_empty() {
                return Err(FireError::InvalidArgument(
                    "resolve_device_spec: device list cannot be empty".into(),
                ));
            }
            parsed
        }
    };
    let is_multi_gpu = devices.len() > 1 || tp_size > 1;
    Ok(DevicePlan {
        devices,
        is_multi_gpu,
        tp_size,
    })
}
