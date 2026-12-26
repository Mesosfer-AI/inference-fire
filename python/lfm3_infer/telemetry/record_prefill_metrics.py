# Synchronize devices, refresh memory and fallback peaks, and record prefill metrics.
from __future__ import annotations

import math
from collections.abc import Sequence
from numbers import Integral
from typing import Any

from lfm3_infer.device.query_memory_stats import query_memory_stats
from lfm3_infer.device.synchronize_device import synchronize_device
from lfm3_infer.types.telemetry_types import TurnTelemetry


def record_prefill_metrics(
    telemetry: TurnTelemetry,
    devices: Sequence[Any],
    prompt_tokens: int,
    prefill_ms: float,
    emitted_first_token: bool = True,
) -> None:
    if isinstance(devices, (str, bytes)):
        raise ValueError(
            f"record_prefill_metrics: devices must be a sequence of device names, got {type(devices).__name__}"
        )
    if isinstance(prefill_ms, bool):
        raise ValueError(
            f"record_prefill_metrics: prefill_ms must be finite and >= 0.0, got {prefill_ms!r}"
        )
    prefill_ms_f = float(prefill_ms)
    if not math.isfinite(prefill_ms_f) or prefill_ms_f < 0.0:
        raise ValueError(
            f"record_prefill_metrics: prefill_ms must be finite and >= 0.0, got {prefill_ms!r}"
        )
    if isinstance(prompt_tokens, bool) or not isinstance(prompt_tokens, Integral) or prompt_tokens < 0:
        raise ValueError(
            f"record_prefill_metrics: prompt_tokens must be a non-negative integer, got {prompt_tokens!r}"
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

    telemetry.peak_host_bytes = max(int(telemetry.peak_host_bytes), host_peak)
    telemetry.peak_device_bytes = max(int(telemetry.peak_device_bytes), device_peak)
    telemetry.fallback_ops_end = max(int(telemetry.fallback_ops_end), fallback_now)
    telemetry.prompt_tokens = int(prompt_tokens)
    telemetry.prefill_ms = prefill_ms_f
    if emitted_first_token:
        telemetry.generated_tokens += 1
