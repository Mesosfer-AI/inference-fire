# Enumerate locally available Fire execution devices across CPU, iGPU, CUDA, and ROCm.
from __future__ import annotations

import fire


def detect_available_devices() -> list[str]:
    devices: list[str] = ["cpu"]
    if fire.igpu_is_available():
        devices.append("igpu")
    if fire.cuda_is_available():
        cuda_count = int(fire.cuda_device_count())
        for idx in range(max(cuda_count, 0)):
            devices.append(f"cuda:{idx}")
    if fire.rocm_is_available():
        rocm_count = int(fire.rocm_device_count())
        for idx in range(max(rocm_count, 0)):
            devices.append(f"rocm:{idx}")
    return devices
