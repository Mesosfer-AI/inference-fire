# Partition decoder layers evenly across pipeline devices with DFlash2 hosted on the final stage.
from __future__ import annotations

from lfm3_infer.types.device_types import PipelineStage


def partition_layer_stages(num_layers: int, devices: list[str]) -> list[PipelineStage]:
    if isinstance(num_layers, bool) or num_layers < 1:
        raise ValueError(f"num_layers must be >= 1, got {num_layers}")
    if not devices:
        raise ValueError("devices must not be empty")
    stage_count = min(len(devices), num_layers)
    base = num_layers // stage_count
    rem = num_layers % stage_count
    stages: list[PipelineStage] = []
    cursor = 0
    for idx in range(stage_count):
        span = base + (1 if idx < rem else 0)
        layer_end = cursor + span
        stages.append(
            PipelineStage(
                stage_index=idx,
                device=devices[idx],
                layer_start=cursor,
                layer_end=layer_end,
                hosts_drafter=(idx + 1 == stage_count),
            )
        )
        cursor = layer_end
    return stages
