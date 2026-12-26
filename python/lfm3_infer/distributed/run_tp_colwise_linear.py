# Execute a column-parallel quantized linear shard and optionally all-gather along the last dim.
from __future__ import annotations

from typing import Any

import fire

from lfm3_infer.quant.run_quant_linear import run_quant_linear
from lfm3_infer.types.device_types import TpContext
from lfm3_infer.types.quant_types import QuantLinearWeight


def run_tp_colwise_linear(
    x: Any,
    shard_weight: QuantLinearWeight,
    ctx: TpContext,
    gather_output: bool = True,
) -> Any:
    local = run_quant_linear(x, shard_weight)
    if not gather_output or ctx.world_size <= 1:
        return local
    outputs = [fire.zeros_like(local) for _ in range(ctx.world_size)]
    fire.distributed.all_gather(outputs, local, group=ctx.group)
    return fire.cat(outputs, dim=-1)
