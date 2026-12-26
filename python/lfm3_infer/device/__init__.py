# Hardware device resolution, synchronization, and memory stats barrel exports.
from __future__ import annotations

from lfm3_infer.device.detect_available_devices import detect_available_devices
from lfm3_infer.device.query_memory_stats import query_memory_stats
from lfm3_infer.device.resolve_device_spec import resolve_device_spec
from lfm3_infer.device.synchronize_device import synchronize_device

__all__ = [
    "detect_available_devices",
    "query_memory_stats",
    "resolve_device_spec",
    "synchronize_device",
]
