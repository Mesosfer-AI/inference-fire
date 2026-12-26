# Execute a quantized SwiGLU MLP block: w2(silu(w1(x)) * w3(x)).
from __future__ import annotations

from typing import Any

import fire

from lfm3_infer.quant.run_quant_linear import run_quant_linear
from lfm3_infer.types.quant_types import QuantLinearWeight


def run_swiglu_mlp(
    x: Any,
    w1: QuantLinearWeight,
    w3: QuantLinearWeight,
    w2: QuantLinearWeight,
) -> Any:
    return run_quant_linear(fire.silu(run_quant_linear(x, w1)) * run_quant_linear(x, w3), w2)
