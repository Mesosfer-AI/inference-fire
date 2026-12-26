use fire::prelude::{Device, Tensor};
use serde::{Deserialize, Serialize};

use crate::types::device_types::PipelineStage;
use crate::types::gguf_types::Lfm3Config;
use crate::types::quant_types::QuantLinearWeight;

// LFM3 model weights, KV/ShortConv runtime states, and verification tree types.
#[derive(Debug, Clone)]
pub struct RopeCache {
    pub cos: Tensor,
    pub sin: Tensor,
    pub max_seq_len: usize,
    pub head_dim: usize,
    pub rot_pairs: usize,
}

#[derive(Debug, Clone)]
pub struct Lfm3ShortConvWeights {
    pub in_proj: QuantLinearWeight,
    pub conv_w: Tensor,
    pub out_proj: QuantLinearWeight,
}

#[derive(Debug, Clone)]
pub struct Lfm3AttentionWeights {
    pub q_proj: QuantLinearWeight,
    pub k_proj: QuantLinearWeight,
    pub v_proj: QuantLinearWeight,
    pub gate_proj: QuantLinearWeight,
    pub o_proj: QuantLinearWeight,
    pub q_norm: Tensor,
    pub k_norm: Tensor,
    pub is_sliding: bool,
}

#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone)]
pub enum Lfm3LayerOperator {
    ShortConv(Lfm3ShortConvWeights),
    Attention(Lfm3AttentionWeights),
}

#[derive(Debug, Clone)]
pub struct Lfm3LayerWeights {
    pub layer_idx: usize,
    pub device: Device,
    pub op_norm: Tensor,
    pub post_op_norm: Tensor,
    pub ffn_norm: Tensor,
    pub post_ffn_norm: Tensor,
    pub operator: Lfm3LayerOperator,
    pub w1: QuantLinearWeight,
    pub w3: QuantLinearWeight,
    pub w2: QuantLinearWeight,
}

#[derive(Debug, Clone)]
pub struct Lfm3Model {
    pub config: Lfm3Config,
    pub stages: Vec<PipelineStage>,
    pub embed_device: Device,
    pub final_device: Device,
    pub token_embd: Tensor,
    pub output_norm: Tensor,
    pub layers: Vec<Lfm3LayerWeights>,
    pub full_rope: RopeCache,
    pub sliding_rope: RopeCache,
    pub tap_layers: Vec<usize>,
}

#[derive(Debug, Clone)]
pub struct Lfm3KvLayerState {
    pub k_cache: Option<Tensor>,
    pub v_cache: Option<Tensor>,
    pub seq_len: usize,
}

#[derive(Debug, Clone)]
pub struct Lfm3ShortConvLayerState {
    pub ring_state: Tensor,
    pub pending_gated: Option<Tensor>,
}

#[derive(Debug, Clone)]
pub struct Lfm3State {
    pub kv_layers: Vec<Option<Lfm3KvLayerState>>,
    pub conv_layers: Vec<Option<Lfm3ShortConvLayerState>>,
    pub seq_len: usize,
}

#[derive(Debug, Clone)]
pub struct Lfm3ForwardOutput {
    pub logits: Tensor,
    pub tapped_hidden: Option<Tensor>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerifyTreeSpec {
    pub tokens: Vec<u32>,
    pub parents: Vec<i32>,
    pub depths: Vec<usize>,
    pub anc_masks: Vec<u32>,
}
