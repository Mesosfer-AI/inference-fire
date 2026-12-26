# GGUF container metadata, artifact path, and LFM3 model configuration types.
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class GgufHeader:
    version: int
    tensor_count: int
    kv_count: int
    after_header_offset: int


@dataclass
class GgufTensorInfo:
    name: str
    dims: list[int]
    ggml_type: int
    rel_offset: int
    byte_len: int


@dataclass
class GgufFile:
    mmap: Any
    header: GgufHeader
    metadata: dict[str, Any] = field(default_factory=dict)
    tensors: dict[str, GgufTensorInfo] = field(default_factory=dict)
    data_offset: int = 0
    file_handle: Any = None


@dataclass
class ArtifactPaths:
    model_dir: str
    target_gguf: str
    draft_gguf: str
    config_json: str
    tokenizer_json: str


@dataclass
class Lfm3Config:
    vocab_size: int = 128000
    hidden_size: int = 2048
    intermediate_size: int = 7680
    num_hidden_layers: int = 24
    num_attention_heads: int = 16
    num_key_value_heads: int = 4
    head_dim: int = 128
    conv_l_cache: int = 7
    sliding_window: int = 256
    norm_eps: float = 1e-5
    full_rope_theta: float = 1_000_000.0
    full_partial_rotary_factor: float = 0.5
    sliding_rope_theta: float = 10_000.0
    layer_types: list[str] = field(default_factory=list)
    bos_token_id: int = 124894
    eos_token_id: int = 124900
    pad_token_id: int = 124893
    tie_word_embeddings: bool = True
    use_sandwich_norm: bool = True
