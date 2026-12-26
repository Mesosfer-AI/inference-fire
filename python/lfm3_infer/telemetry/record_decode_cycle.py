# Synchronize devices, refresh peaks, and record one speculative or plain decode cycle.
from __future__ import annotations

import math
from collections.abc import Sequence
from numbers import Integral
from typing import Any

from lfm3_infer.device.query_memory_stats import query_memory_stats
from lfm3_infer.device.synchronize_device import synchronize_device
from lfm3_infer.types.telemetry_types import CycleSample, TurnTelemetry


def record_decode_cycle(
    telemetry: TurnTelemetry,
    devices: Sequence[Any],
    draft_ms: float,
    verify_ms: float,
    total_ms: float,
    accepted_tokens: int,
    proposed_tokens: int,
    emitted_tokens: int,
) -> None:
    if isinstance(devices, (str, bytes)):
        raise ValueError(
            f"record_decode_cycle: devices must be a sequence of device names, got {type(devices).__name__}"
        )
    for name, raw_ms in (("draft_ms", draft_ms), ("verify_ms", verify_ms), ("total_ms", total_ms)):
        if isinstance(raw_ms, bool):
            raise ValueError(
                f"record_decode_cycle: {name} must be finite and >= 0.0, got {raw_ms!r}"
            )
        val_ms = float(raw_ms)
        if not math.isfinite(val_ms) or val_ms < 0.0:
            raise ValueError(
                f"record_decode_cycle: {name} must be finite and >= 0.0, got {raw_ms!r}"
            )
    for name, count in (
        ("accepted_tokens", accepted_tokens),
        ("proposed_tokens", proposed_tokens),
        ("emitted_tokens", emitted_tokens),
    ):
        if isinstance(count, bool) or not isinstance(count, Integral) or count < 0:
            raise ValueError(
                f"record_decode_cycle: {name} must be a non-negative integer, got {count!r}"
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
    host_peak = int(max(host_snap.peak_active_bytes, host_snap.active_bytes))
    fallback_now = int(host_snap.cpu_fallback_ops)

    device_peak = 0
    for dev in unique_devices:
        if dev == "cpu":
            continue
        snap = query_memory_stats(dev)
        device_peak += int(max(snap.peak_active_bytes, snap.active_bytes))
        fallback_now = max(fallback_now, int(snap.cpu_fallback_ops))

    draft_ms_f = float(draft_ms)
    verify_ms_f = float(verify_ms)
    total_ms_f = float(total_ms)
    emitted_int = int(emitted_tokens)
    sample = CycleSample(
        draft_ms=draft_ms_f,
        verify_ms=verify_ms_f,
        total_ms=total_ms_f,
        accepted_tokens=int(accepted_tokens),
        proposed_tokens=int(proposed_tokens),
        emitted_tokens=emitted_int,
    )

    telemetry.peak_host_bytes = max(int(telemetry.peak_host_bytes), host_peak)
    telemetry.peak_device_bytes = max(int(telemetry.peak_device_bytes), device_peak)
    telemetry.fallback_ops_end = max(int(telemetry.fallback_ops_end), fallback_now)
    telemetry.cycles.append(sample)
    telemetry.decode_ms += total_ms_f
    telemetry.generated_tokens += emitted_int
