use fire::prelude::{FireResult, Tensor};

use crate::quant::run_quant_linear;
use crate::types::QuantLinearWeight;

// Executes a quantized SwiGLU MLP block: w2(silu(w1(x)) * w3(x)).
pub fn run_swiglu_mlp(
    x: &Tensor,
    w1: &QuantLinearWeight,
    w3: &QuantLinearWeight,
    w2: &QuantLinearWeight,
) -> FireResult<Tensor> {
    let gate = run_quant_linear(x, w1)?.silu()?;
    let up = run_quant_linear(x, w3)?;
    let hidden = gate.mul(&up)?;
    run_quant_linear(&hidden, w2)
}
