# Apply FP32 Root Mean Square normalization over the last dimension via Fire rms_norm.
from __future__ import annotations

from typing import Any

import fire


def run_rms_norm(x: Any, weight: Any, eps: float = 1e-5) -> Any:
    x_f32 = x.float() if x.dtype != fire.float32 else x
    w_f32 = weight.float() if (weight is not None and weight.dtype != fire.float32) else weight
    return fire.rms_norm(x_f32, (x_f32.shape[-1],), weight=w_f32, eps=float(eps))
