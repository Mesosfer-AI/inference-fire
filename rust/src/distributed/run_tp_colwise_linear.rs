use fire::distributed::all_gather;
use fire::prelude::{FireError, FireResult, Tensor};

use crate::types::{QuantLinearWeight, TpContext};

// Executes a column-parallel quantized linear shard and optionally all-gathers on the last axis.
pub fn run_tp_colwise_linear(
    x: &Tensor,
    shard_weight: &QuantLinearWeight,
    ctx: &TpContext,
    gather_output: bool,
) -> FireResult<Tensor> {
    let local = crate::quant::run_quant_linear(x, shard_weight)?;
    if !gather_output || ctx.world_size <= 1 {
        return Ok(local);
    }
    let gathered: Vec<Tensor> = (0..ctx.world_size)
        .map(|_| local.zeros_like())
        .collect::<FireResult<Vec<_>>>()?;
    all_gather(&ctx.group, &gathered, &local, false)?.wait()?;
    let gathered_refs: Vec<&Tensor> = gathered.iter().collect();
    let last_dim = local.rank().checked_sub(1).ok_or_else(|| {
        FireError::ShapeMismatch("run_tp_colwise_linear: cannot gather 0-dim tensor".into())
    })? as isize;
    Tensor::cat(&gathered_refs, last_dim)
}
