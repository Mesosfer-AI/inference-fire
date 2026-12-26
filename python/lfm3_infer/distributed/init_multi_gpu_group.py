# Initialize an in-process Fire distributed cluster and bind each rank to a target device.
from __future__ import annotations

import fire

from lfm3_infer.types.device_types import TpContext


def init_multi_gpu_group(devices: list[str], tp_size: int) -> list[TpContext]:
    if not devices:
        raise ValueError("devices must not be empty")
    if isinstance(tp_size, bool) or tp_size < 1:
        raise ValueError(f"tp_size must be >= 1, got {tp_size}")
    groups = fire.distributed.init_inproc_groups(tp_size)
    return [
        TpContext(
            rank=rank,
            world_size=tp_size,
            group=pg,
            device=devices[rank % len(devices)],
        )
        for rank, pg in enumerate(groups)
    ]
