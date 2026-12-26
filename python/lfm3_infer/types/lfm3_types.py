# LFM3 model weights, KV/ShortConv runtime states, and verification tree types.
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from lfm3_infer.types.device_types import PipelineStage
from lfm3_infer.types.gguf_types import Lfm3Config
from lfm3_infer.types.quant_types import QuantLinearWeight


@dataclass
class RopeCache:
    cos: Any
    sin: Any
    max_seq_len: int
    head_dim: int
    rot_pairs: int


@dataclass
class Lfm3ShortConvWeights:
    in_proj: QuantLinearWeight
    conv_w: Any
    out_proj: QuantLinearWeight


@dataclass
class Lfm3AttentionWeights:
    q_proj: QuantLinearWeight
    k_proj: QuantLinearWeight
    v_proj: QuantLinearWeight
    gate_proj: QuantLinearWeight
    o_proj: QuantLinearWeight
    q_norm: Any
    k_norm: Any
    is_sliding: bool = False


@dataclass
class Lfm3LayerWeights:
    layer_idx: int
    device: Any
    op_norm: Any
    post_op_norm: Any
    ffn_norm: Any
    post_ffn_norm: Any
    operator: Lfm3ShortConvWeights | Lfm3AttentionWeights
    w1: QuantLinearWeight
    w3: QuantLinearWeight
    w2: QuantLinearWeight


@dataclass
class Lfm3Model:
    config: Lfm3Config
    stages: list[PipelineStage]
    embed_device: Any
    final_device: Any
    token_embd: Any
    output_norm: Any
    layers: list[Lfm3LayerWeights]
    full_rope: RopeCache
    sliding_rope: RopeCache
    tap_layers: list[int] = field(default_factory=list)


@dataclass
class Lfm3KvLayerState:
    k_cache: Any = None
    v_cache: Any = None
    seq_len: int = 0


@dataclass
class Lfm3ShortConvLayerState:
    ring_state: Any
    pending_gated: Any = None


@dataclass
class Lfm3State:
    kv_layers: list[Lfm3KvLayerState | None] = field(default_factory=list)
    conv_layers: list[Lfm3ShortConvLayerState | None] = field(default_factory=list)
    seq_len: int = 0


@dataclass
class Lfm3ForwardOutput:
    logits: Any
    tapped_hidden: Any = None


@dataclass
class VerifyTreeSpec:
    tokens: list[int] = field(default_factory=list)
    parents: list[int] = field(default_factory=list)
    depths: list[int] = field(default_factory=list)
    anc_masks: list[int] = field(default_factory=list)
