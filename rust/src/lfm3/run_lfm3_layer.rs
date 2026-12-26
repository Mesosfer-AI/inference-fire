use fire::prelude::{FireError, FireResult, Tensor};

use crate::distributed::transfer_stage_activation;
use crate::lfm3::{
    run_lfm3_attention, run_rms_norm, run_shortconv_decode_step, run_shortconv_prefill,
    run_swiglu_mlp,
};
use crate::types::{Lfm3LayerOperator, Lfm3LayerWeights, Lfm3Model, Lfm3State, VerifyTreeSpec};

// Executes one tri-hybrid LFM3 transformer layer with optional sandwich norms and residual links.
pub fn run_lfm3_layer(
    x: &Tensor,
    layer: &Lfm3LayerWeights,
    model: &Lfm3Model,
    state: &mut Lfm3State,
    pos0: usize,
    tree: Option<&VerifyTreeSpec>,
) -> FireResult<Tensor> {
    let h = transfer_stage_activation(x, layer.device)?;
    let residual = h.clone();
    let h_in = run_rms_norm(&h, &layer.op_norm, model.config.norm_eps)?;

    let op_out = match &layer.operator {
        Lfm3LayerOperator::ShortConv(w) => {
            let conv_state = state
                .conv_layers
                .get_mut(layer.layer_idx)
                .and_then(Option::as_mut)
                .ok_or_else(|| {
                    FireError::InvalidArgument(format!(
                        "run_lfm3_layer: missing ShortConv state for layer {}",
                        layer.layer_idx
                    ))
                })?;
            if tree.is_none() && h.dims().get(1).copied().unwrap_or(0) > 1 {
                run_shortconv_prefill(&h_in, w, conv_state)?
            } else {
                run_shortconv_decode_step(&h_in, w, conv_state, tree)?
            }
        }
        Lfm3LayerOperator::Attention(w) => {
            let kv_state = state
                .kv_layers
                .get_mut(layer.layer_idx)
                .and_then(Option::as_mut)
                .ok_or_else(|| {
                    FireError::InvalidArgument(format!(
                        "run_lfm3_layer: missing KV state for layer {}",
                        layer.layer_idx
                    ))
                })?;
            let rope = if w.is_sliding {
                &model.sliding_rope
            } else {
                &model.full_rope
            };
            run_lfm3_attention(
                &h_in,
                w,
                rope,
                kv_state,
                pos0,
                model.config.sliding_window,
                model.config.norm_eps,
                tree,
            )?
        }
    };

    let h = if model.config.use_sandwich_norm {
        residual.add(&run_rms_norm(
            &op_out,
            &layer.post_op_norm,
            model.config.norm_eps,
        )?)?
    } else {
        residual.add(&op_out)?
    };

    let ffn_in = run_rms_norm(&h, &layer.ffn_norm, model.config.norm_eps)?;
    let ffn_out = run_swiglu_mlp(&ffn_in, &layer.w1, &layer.w3, &layer.w2)?;
    if model.config.use_sandwich_norm {
        h.add(&run_rms_norm(
            &ffn_out,
            &layer.post_ffn_norm,
            model.config.norm_eps,
        )?)
    } else {
        h.add(&ffn_out)
    }
}
