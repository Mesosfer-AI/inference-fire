use fire::prelude::{Device, Tensor};
use serde::{Deserialize, Serialize};

use crate::types::lfm3_types::VerifyTreeSpec;
use crate::types::quant_types::{Q8Codebook, QuantLinearWeight};

// DFlash2 drafter configuration, weights, KV context state, and verification results.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DFlash2Config {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub block_size: usize,
    pub target_layer_ids: Vec<usize>,
    pub rope_theta: f32,
    pub norm_eps: f32,
    pub conv_kernel_size: usize,
    pub conv_group_size: usize,
    pub selector_rank: usize,
    pub selector_top_k: usize,
    pub mask_token_id: u32,
    pub vocab_size: usize,
}

#[derive(Debug, Clone)]
pub struct DFlash2LayerWeights {
    pub in_norm: Tensor,
    pub post_norm: Tensor,
    pub q_proj: QuantLinearWeight,
    pub k_proj: QuantLinearWeight,
    pub v_proj: QuantLinearWeight,
    pub o_proj: QuantLinearWeight,
    pub q_norm: Tensor,
    pub k_norm: Tensor,
    pub attn_conv_proj: QuantLinearWeight,
    pub attn_conv_base: Tensor,
    pub mlp_conv_proj: QuantLinearWeight,
    pub mlp_conv_base: Tensor,
    pub w1: QuantLinearWeight,
    pub w3: QuantLinearWeight,
    pub w2: QuantLinearWeight,
}

#[derive(Debug, Clone)]
pub struct DFlash2Model {
    pub config: DFlash2Config,
    pub device: Device,
    pub fc: QuantLinearWeight,
    pub hidden_norm: Tensor,
    pub final_norm: Tensor,
    pub layers: Vec<DFlash2LayerWeights>,
    pub selector_hidden: QuantLinearWeight,
    pub selector_pred: Q8Codebook,
    pub selector_succ: Q8Codebook,
}

#[derive(Debug, Clone)]
pub struct DFlash2State {
    pub ctx_k: Vec<Option<Tensor>>,
    pub ctx_v: Vec<Option<Tensor>>,
    pub ctx_len: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DraftProposal {
    pub tree: VerifyTreeSpec,
    pub draft_ms: f64,
}

#[derive(Debug, Clone)]
pub struct VerifyCycleResult {
    pub accepted_tokens: Vec<u32>,
    pub bonus_token: u32,
    pub accepted_path: Vec<usize>,
    pub accepted_draft_count: usize,
    pub tapped_hidden: Option<Tensor>,
    pub verify_ms: f64,
}
