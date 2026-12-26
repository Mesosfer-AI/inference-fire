use fire::distributed::{all_reduce, DistReduceOp};
use fire::prelude::{FireResult, Tensor};

use crate::types::{QuantLinearWeight, TpContext};

// Executes a row-parallel quantized linear shard and sums outputs across TP ranks.
pub fn run_tp_rowwise_linear(
    x_shard: &Tensor,
    shard_weight: &QuantLinearWeight,
    ctx: &TpContext,
) -> FireResult<Tensor> {
    let out = crate::quant::run_quant_linear(x_shard, shard_weight)?;
    if ctx.world_size <= 1 {
        return Ok(out);
    }
    all_reduce(&ctx.group, &out, DistReduceOp::Sum, false)?.wait()?;
    Ok(out)
}
