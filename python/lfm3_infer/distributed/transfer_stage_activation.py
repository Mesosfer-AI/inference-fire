# Move a stage boundary activation tensor to the destination device only when devices differ.
from __future__ import annotations

from typing import Any


def transfer_stage_activation(tensor: Any, target_device: str) -> Any:
    aliases = {
        "cuda": "cuda:0",
        "rocm": "rocm:0",
        "hip": "rocm:0",
        "gpu": "igpu",
        "opencl": "igpu",
    }
    raw_target = str(target_device).strip().lower()
    target = aliases.get(raw_target, raw_target)
    current = str(tensor.device).strip().lower()
    if current == target:
        return tensor
    return tensor.to(device=target)
