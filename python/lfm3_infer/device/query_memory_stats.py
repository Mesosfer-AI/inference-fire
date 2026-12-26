# Query allocator memory watermarks and backend CPU fallback counts for a Fire device.
from __future__ import annotations

import fire

from lfm3_infer.types.device_types import DeviceMemorySnapshot


def query_memory_stats(device: str) -> DeviceMemorySnapshot:
    dev_str = str(device)
    mem = fire.memory_stats(dev_str)
    exec_stats = fire.execution_stats()
    key = dev_str.strip().lower()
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
    if key in aliases:
        canonical = aliases[key]
    else:
        prefix, sep, ord_str = key.partition(":")
        if sep == ":" and prefix in ("cuda", "rocm") and ord_str.isascii() and ord_str.isdigit():
            canonical = f"{prefix}:{int(ord_str)}"
        else:
            canonical = str(mem.get("device", key))
    pooled = mem.get("reserved_pooled_bytes", mem.get("pooled_bytes", 0))
    return DeviceMemorySnapshot(
        device=canonical,
        active_bytes=int(mem.get("active_bytes", 0)),
        peak_active_bytes=int(mem.get("peak_active_bytes", 0)),
        pooled_bytes=int(pooled),
        cpu_fallback_ops=int(exec_stats.get("cpu_fallback_ops", 0)),
    )
