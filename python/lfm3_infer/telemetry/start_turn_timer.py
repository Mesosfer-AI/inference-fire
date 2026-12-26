# Synchronize devices and snapshot baseline memory and fallback counters for a turn.
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from lfm3_infer.device.query_memory_stats import query_memory_stats
from lfm3_infer.device.synchronize_device import synchronize_device
from lfm3_infer.types.telemetry_types import TurnTelemetry


def start_turn_timer(
    devices: Sequence[Any],
    runtime: str,
    device_label: str,
    speculative: bool,
) -> TurnTelemetry:
    if isinstance(devices, (str, bytes)):
        raise ValueError(
            f"start_turn_timer: devices must be a sequence of device names, got {type(devices).__name__}"
        )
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
    unique_devices: list[str] = []
    seen: set[str] = set()
    for dev in devices:
        key = str(dev).strip().lower()
        if key in aliases:
            canonical = aliases[key]
        else:
            prefix, sep, ord_str = key.partition(":")
            if sep == ":" and prefix in ("cuda", "rocm") and ord_str.isascii() and ord_str.isdigit():
                canonical = f"{prefix}:{int(ord_str)}"
            else:
                canonical = key
        if canonical not in seen:
            seen.add(canonical)
            unique_devices.append(canonical)

    for dev in unique_devices:
        synchronize_device(dev)

    host_snap = query_memory_stats("cpu")
    peak_host_bytes = int(max(host_snap.peak_active_bytes, host_snap.active_bytes))
    fallback_start = int(host_snap.cpu_fallback_ops)

    peak_device_bytes = 0
    for dev in unique_devices:
        if dev == "cpu":
            continue
        snap = query_memory_stats(dev)
        peak_device_bytes += int(max(snap.peak_active_bytes, snap.active_bytes))
        fallback_start = max(fallback_start, int(snap.cpu_fallback_ops))

    return TurnTelemetry(
        runtime=str(runtime),
        device=str(device_label),
        speculative=bool(speculative),
        fallback_ops_start=fallback_start,
        fallback_ops_end=fallback_start,
        peak_device_bytes=peak_device_bytes,
        peak_host_bytes=peak_host_bytes,
    )
