use std::collections::HashMap;
use std::sync::Arc;

use memmap2::Mmap;
use serde::{Deserialize, Serialize};

// GGUF container metadata, artifact path, and LFM3 model configuration types.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    U64(u64),
    I64(i64),
    F64(f64),
    Array(Vec<GgufValue>),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GgufHeader {
    pub version: u32,
    pub tensor_count: u64,
    pub kv_count: u64,
    pub after_header_offset: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GgufTensorInfo {
    pub name: String,
    pub dims: Vec<usize>,
    pub ggml_type: u32,
    pub rel_offset: u64,
    pub byte_len: usize,
}

#[derive(Debug, Clone)]
pub struct GgufFile {
    pub mmap: Arc<Mmap>,
    pub header: GgufHeader,
    pub metadata: HashMap<String, GgufValue>,
    pub tensors: HashMap<String, GgufTensorInfo>,
    pub data_offset: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArtifactPaths {
    pub model_dir: String,
    pub target_gguf: String,
    pub draft_gguf: String,
    pub config_json: String,
    pub tokenizer_json: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Lfm3Config {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub conv_l_cache: usize,
    pub sliding_window: usize,
    pub norm_eps: f32,
    pub full_rope_theta: f32,
    pub full_partial_rotary_factor: f32,
    pub sliding_rope_theta: f32,
    pub layer_types: Vec<String>,
    pub bos_token_id: u32,
    pub eos_token_id: u32,
    pub pad_token_id: u32,
    pub tie_word_embeddings: bool,
    pub use_sandwich_norm: bool,
}
