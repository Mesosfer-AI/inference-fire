# Execute one tri-hybrid LFM3 transformer layer with optional sandwich norms and residuals.
from __future__ import annotations

from typing import Any

from lfm3_infer.distributed.transfer_stage_activation import transfer_stage_activation
from lfm3_infer.lfm3.run_lfm3_attention import run_lfm3_attention
from lfm3_infer.lfm3.run_rms_norm import run_rms_norm
from lfm3_infer.lfm3.run_shortconv_decode_step import run_shortconv_decode_step
from lfm3_infer.lfm3.run_shortconv_prefill import run_shortconv_prefill
from lfm3_infer.lfm3.run_swiglu_mlp import run_swiglu_mlp
from lfm3_infer.types.lfm3_types import (
    Lfm3AttentionWeights,
    Lfm3LayerWeights,
    Lfm3Model,
    Lfm3ShortConvWeights,
    Lfm3State,
    VerifyTreeSpec,
)


def run_lfm3_layer(
    x: Any,
    layer: Lfm3LayerWeights,
    model: Lfm3Model,
    state: Lfm3State,
    pos0: int,
    tree: VerifyTreeSpec | None = None,
) -> Any:
    h = transfer_stage_activation(x, str(layer.device))
    eps = float(model.config.norm_eps)
    h_in = run_rms_norm(h, layer.op_norm, eps=eps)

    if isinstance(layer.operator, Lfm3ShortConvWeights):
        conv_state = state.conv_layers[layer.layer_idx] if layer.layer_idx < len(state.conv_layers) else None
        if conv_state is None:
            raise ValueError(f"run_lfm3_layer: missing ShortConv state for layer {layer.layer_idx}")
        if tree is None and int(h.shape[1]) > 1:
            op_out = run_shortconv_prefill(h_in, layer.operator, conv_state)
        else:
            op_out = run_shortconv_decode_step(h_in, layer.operator, conv_state, tree=tree)
    elif isinstance(layer.operator, Lfm3AttentionWeights):
        kv_state = state.kv_layers[layer.layer_idx] if layer.layer_idx < len(state.kv_layers) else None
        if kv_state is None:
            raise ValueError(f"run_lfm3_layer: missing KV state for layer {layer.layer_idx}")
        rope = model.sliding_rope if layer.operator.is_sliding else model.full_rope
        op_out = run_lfm3_attention(
            h_in,
            layer.operator,
            rope,
            kv_state,
            pos0,
            int(model.config.sliding_window),
            tree=tree,
            norm_eps=eps,
        )
    else:
        raise TypeError(f"run_lfm3_layer: unsupported operator type {type(layer.operator).__name__}")

    if model.config.use_sandwich_norm:
        h = h + run_rms_norm(op_out, layer.post_op_norm, eps=eps)
    else:
        h = h + op_out

    ffn_in = run_rms_norm(h, layer.ffn_norm, eps=eps)
    ffn_out = run_swiglu_mlp(ffn_in, layer.w1, layer.w3, layer.w2)
    if model.config.use_sandwich_norm:
        return h + run_rms_norm(ffn_out, layer.post_ffn_norm, eps=eps)
    return h + ffn_out
