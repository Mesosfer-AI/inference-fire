# Device placement, pipeline stage, memory snapshot, and tensor-parallel types.
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class DevicePlan:
    devices: list[Any] = field(default_factory=list)
    is_multi_gpu: bool = False
    tp_size: int = 1


@dataclass
class PipelineStage:
    stage_index: int
    device: Any
    layer_start: int
    layer_end: int
    hosts_drafter: bool = False


@dataclass
class DeviceMemorySnapshot:
    device: str
    active_bytes: int = 0
    peak_active_bytes: int = 0
    pooled_bytes: int = 0
    cpu_fallback_ops: int = 0


@dataclass
class TpContext:
    rank: int = 0
    world_size: int = 1
    group: Any = None
    device: Any = None
