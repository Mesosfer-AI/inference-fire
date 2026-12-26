# Dispatch quantized INT4 or dense F32 linear projections on Fire tensors.
from __future__ import annotations

import math
from typing import Any

import fire

from lfm3_infer.types.quant_types import QuantLinearWeight


def run_quant_linear(x: Any, weight: QuantLinearWeight) -> Any:
    if weight.kind == "int4":
        if weight.w_packed is None or weight.scales is None:
            raise ValueError("QuantLinearWeight(kind='int4') requires w_packed and scales tensors")
        if (
            str(x.device).lower() == "cpu"
            and str(weight.w_packed.device).lower() == "cpu"
            and str(weight.scales.device).lower() == "cpu"
            and x.dtype in (fire.float32, fire.float16, fire.bfloat16)
        ):
            shape = tuple(x.shape)
            leading = shape[:-1]
            m = math.prod(leading) if len(shape) >= 1 else 0
            if len(shape) >= 1 and shape[-1] == weight.in_features and m > 0:
                w_f32 = fire.quantization.int4_dequant(
                    weight.w_packed,
                    weight.scales,
                    None,
                    weight.out_features,
                    weight.in_features,
                    weight.group_size,
                    dtype="f32",
                )
                x_f32 = x if x.dtype == fire.float32 else x.to(dtype=fire.float32)
                x2d = x_f32.reshape(m, weight.in_features)
                y2d = w_f32.matmul(x2d.t()).t().contiguous()
                y2d = y2d if x.dtype == fire.float32 else y2d.to(dtype=x.dtype)
                return y2d.reshape(*leading, weight.out_features)
        return fire.quantization.int4_linear(
            x,
            weight.w_packed,
            weight.scales,
            None,
            None,
            weight.out_features,
            weight.in_features,
            weight.group_size,
        )
    if weight.kind == "dense_f32":
        if weight.weight is None:
            raise ValueError("QuantLinearWeight(kind='dense_f32') requires a dense weight tensor")
        shape = tuple(x.shape)
        if not shape or shape[-1] != weight.in_features:
            raise ValueError(
                f"Expected input last dim {weight.in_features} for dense_f32 linear, got {shape}"
            )
        if tuple(weight.weight.shape) != (weight.out_features, weight.in_features):
            raise ValueError(
                f"Expected dense weight shape {(weight.out_features, weight.in_features)}, "
                f"got {tuple(weight.weight.shape)}"
            )
        leading = shape[:-1]
        m = math.prod(leading)
        x2d = x.reshape(m, weight.in_features)
        out2d = x2d.matmul(weight.weight.t())
        return out2d.reshape(*leading, weight.out_features)
    raise ValueError(f"Unsupported QuantLinearWeight kind: {weight.kind!r}")
