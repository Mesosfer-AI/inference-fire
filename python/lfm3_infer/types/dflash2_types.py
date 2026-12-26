# DFlash2 drafter configuration, weights, KV context state, and verification results.
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from lfm3_infer.types.lfm3_types import VerifyTreeSpec
from lfm3_infer.types.quant_types import Q8Codebook, QuantLinearWeight


@dataclass
class DFlash2Config:
    hidden_size: int = 2048
    intermediate_size: int = 6144
    num_hidden_layers: int = 5
    num_attention_heads: int = 16
    num_key_value_heads: int = 4
    head_dim: int = 128
    block_size: int = 16
    target_layer_ids: list[int] = field(default_factory=list)
    rope_theta: float = 1_000_000.0
    norm_eps: float = 1e-5
    conv_kernel_size: int = 2
    conv_group_size: int = 16
    selector_rank: int = 256
    selector_top_k: int = 16
    mask_token_id: int = 124893
    vocab_size: int = 128000


@dataclass
class DFlash2LayerWeights:
    in_norm: Any
    post_norm: Any
    q_proj: QuantLinearWeight
    k_proj: QuantLinearWeight
    v_proj: QuantLinearWeight
    o_proj: QuantLinearWeight
    q_norm: Any
    k_norm: Any
    attn_conv_proj: QuantLinearWeight
    attn_conv_base: Any
    mlp_conv_proj: QuantLinearWeight
    mlp_conv_base: Any
    w1: QuantLinearWeight
    w3: QuantLinearWeight
    w2: QuantLinearWeight


@dataclass
class DFlash2Model:
    config: DFlash2Config
    device: Any
    fc: QuantLinearWeight
    hidden_norm: Any
    final_norm: Any
    layers: list[DFlash2LayerWeights]
    selector_hidden: QuantLinearWeight
    selector_pred: Q8Codebook
    selector_succ: Q8Codebook


@dataclass
class DFlash2State:
    ctx_k: list[Any] = field(default_factory=list)
    ctx_v: list[Any] = field(default_factory=list)
    ctx_len: int = 0


@dataclass
class DraftProposal:
    tree: VerifyTreeSpec
    draft_ms: float = 0.0


@dataclass
class VerifyCycleResult:
    accepted_tokens: list[int] = field(default_factory=list)
    bonus_token: int = 0
    accepted_path: list[int] = field(default_factory=list)
    accepted_draft_count: int = 0
    tapped_hidden: Any = None
    verify_ms: float = 0.0
