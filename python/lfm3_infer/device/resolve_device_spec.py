# Parse a CLI device specification into a normalized multi-device Fire execution plan.
from __future__ import annotations

from lfm3_infer.device.detect_available_devices import detect_available_devices
from lfm3_infer.types.device_types import DevicePlan


def resolve_device_spec(spec: str, tp_size: int = 1) -> DevicePlan:
    if isinstance(tp_size, bool) or tp_size < 1:
        raise ValueError(f"tp_size must be >= 1, got {tp_size}")
    raw = spec.strip().lower()
    if not raw:
        raise ValueError("device spec must not be empty")

    if raw == "auto":
        available = detect_available_devices()
        cuda_devs = [d for d in available if d.startswith("cuda:")]
        rocm_devs = [d for d in available if d.startswith("rocm:")]
        if cuda_devs:
            devices = cuda_devs
        elif rocm_devs:
            devices = rocm_devs
        elif "igpu" in available:
            devices = ["igpu"]
        else:
            devices = ["cpu"]
    elif raw == "cuda:all":
        devices = [d for d in detect_available_devices() if d.startswith("cuda:")]
        if not devices:
            raise ValueError("cuda:all requested but no CUDA devices are available")
    elif raw == "rocm:all":
        devices = [d for d in detect_available_devices() if d.startswith("rocm:")]
        if not devices:
            raise ValueError("rocm:all requested but no ROCm devices are available")
    else:
        aliases = {
            "cpu": "cpu",
            "meta": "meta",
            "igpu": "igpu",
            "gpu": "igpu",
            "opencl": "igpu",
            "cuda": "cuda:0",
            "rocm": "rocm:0",
            "hip": "rocm:0",
        }
        devices = []
        for part in raw.split(","):
            token = part.strip()
            if not token:
                raise ValueError(f"Empty device entry in device spec: {spec!r}")
            if token in aliases:
                devices.append(aliases[token])
                continue
            prefix, sep, ord_str = token.partition(":")
            if (
                sep == ":"
                and prefix in ("cuda", "rocm")
                and ord_str.isascii()
                and ord_str.isdigit()
                and int(ord_str) < 1024
            ):
                devices.append(f"{prefix}:{int(ord_str)}")
                continue
            raise ValueError(f"Unsupported device specification: {token!r}")

    return DevicePlan(
        devices=devices,
        is_multi_gpu=len(devices) > 1 or tp_size > 1,
        tp_size=tp_size,
    )
