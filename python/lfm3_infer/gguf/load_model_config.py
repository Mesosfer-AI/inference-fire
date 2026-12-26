# Parse Hugging Face LFM3 config.json into Lfm3Config.
from __future__ import annotations

import json
from pathlib import Path

from lfm3_infer.types.gguf_types import Lfm3Config


def load_model_config(config_path: str) -> Lfm3Config:
    raw = json.loads(Path(config_path).read_text(encoding="utf-8"))
    hidden_size = int(raw.get("hidden_size", 2048))
    num_attention_heads = int(raw.get("num_attention_heads", 16))
    rope_params = raw.get("rope_parameters") or {}
    full_rope = rope_params.get("full_attention") or {}
    sliding_rope = rope_params.get("sliding_attention") or {}
    eos_raw = raw.get("eos_token_id", 124900)
    eos_token_id = int(eos_raw[0] if isinstance(eos_raw, list) else eos_raw)

    return Lfm3Config(
        vocab_size=int(raw.get("vocab_size", 128000)),
        hidden_size=hidden_size,
        intermediate_size=int(raw.get("intermediate_size", 7680)),
        num_hidden_layers=int(raw.get("num_hidden_layers", 24)),
        num_attention_heads=num_attention_heads,
        num_key_value_heads=int(raw.get("num_key_value_heads", 4)),
        head_dim=int(raw.get("head_dim", hidden_size // num_attention_heads)),
        conv_l_cache=int(raw.get("conv_L_cache", raw.get("conv_l_cache", 7))),
        sliding_window=int(raw.get("sliding_window", 256)),
        norm_eps=float(raw.get("norm_eps", raw.get("rms_norm_eps", 1e-5))),
        full_rope_theta=float(full_rope.get("rope_theta", raw.get("full_rope_theta", 1_000_000.0))),
        full_partial_rotary_factor=float(
            full_rope.get("partial_rotary_factor", raw.get("full_partial_rotary_factor", 0.5))
        ),
        sliding_rope_theta=float(sliding_rope.get("rope_theta", raw.get("sliding_rope_theta", 10_000.0))),
        layer_types=[str(item) for item in raw.get("layer_types", [])],
        bos_token_id=int(raw.get("bos_token_id", 124894)),
        eos_token_id=eos_token_id,
        pad_token_id=int(raw.get("pad_token_id", 124893)),
        tie_word_embeddings=bool(raw.get("tie_word_embeddings", True)),
        use_sandwich_norm=bool(raw.get("use_sandwich_norm", True)),
    )
