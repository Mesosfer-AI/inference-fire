# Execute a row-parallel quantized linear shard and sum partial outputs across TP ranks.
from __future__ import annotations

from typing import Any

import fire

from lfm3_infer.quant.run_quant_linear import run_quant_linear
from lfm3_infer.types.device_types import TpContext
from lfm3_infer.types.quant_types import QuantLinearWeight


def run_tp_rowwise_linear(
    x_shard: Any,
    shard_weight: QuantLinearWeight,
    ctx: TpContext,
) -> Any:
    out = run_quant_linear(x_shard, shard_weight)
    if ctx.world_size <= 1:
        return out
    fire.distributed.all_reduce(out, op=fire.distributed.ReduceOp.SUM, group=ctx.group)
    return out
