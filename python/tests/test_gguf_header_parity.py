# Verify GGUF v3 mmap parsing, LFM3 config loading, and chat template rendering.
from __future__ import annotations

import json
import shutil
import struct
import tempfile
from pathlib import Path

from lfm3_infer.gguf import load_gguf_tensor_raw, load_model_config, open_gguf_mmap
from lfm3_infer.tokenizer import render_lfm3_chat_template
from lfm3_infer.types import ChatTurn


def test_gguf_header_parity() -> None:
    tmp_dir = Path(tempfile.mkdtemp(prefix="lfm3_gguf_parity_"))
    gguf = None
    try:
        gguf_path = tmp_dir / "synthetic_v3.gguf"
        config_path = tmp_dir / "config.json"

        norm_bytes = struct.pack("<4f", 1.0, -2.5, 3.25, 0.5)
        w_bytes = bytes((i * 7 + 13) & 0xFF for i in range(36))
        conv_bytes = struct.pack("<16f", *(i * 0.25 - 1.5 for i in range(16)))

        buf = bytearray()
        buf.extend(b"GGUF")
        buf.extend(struct.pack("<IQQ", 3, 3, 3))

        key_arch = b"general.architecture"
        val_arch = b"lfm3"
        buf.extend(struct.pack("<Q", len(key_arch)))
        buf.extend(key_arch)
        buf.extend(struct.pack("<IQ", 8, len(val_arch)))
        buf.extend(val_arch)

        key_align = b"general.alignment"
        buf.extend(struct.pack("<Q", len(key_align)))
        buf.extend(key_align)
        buf.extend(struct.pack("<II", 4, 32))

        key_layers = b"dflash.target_layers"
        buf.extend(struct.pack("<Q", len(key_layers)))
        buf.extend(key_layers)
        buf.extend(struct.pack("<IIQ5i", 9, 5, 5, 3, 7, 11, 19, 23))

        tensor_specs = (
            ("norm.weight", (4,), 0, 0),
            ("w.weight", (32, 2, 1, 1), 2, 32),
            ("conv_base", (4, 2, 2, 1), 0, 96),
        )
        for name, dims, ggml_type, rel_offset in tensor_specs:
            name_raw = name.encode("utf-8")
            buf.extend(struct.pack("<Q", len(name_raw)))
            buf.extend(name_raw)
            buf.extend(struct.pack("<I", len(dims)))
            for dim in dims:
                buf.extend(struct.pack("<Q", dim))
            buf.extend(struct.pack("<IQ", ggml_type, rel_offset))

        pad_len = (32 - (len(buf) % 32)) % 32
        buf.extend(b"\x00" * pad_len)
        expected_data_offset = len(buf)

        data_section = bytearray(160)
        data_section[0:16] = norm_bytes
        data_section[32:68] = w_bytes
        data_section[96:160] = conv_bytes
        buf.extend(data_section)
        gguf_path.write_bytes(bytes(buf))

        config_payload = {
            "architectures": ["Lfm3ForCausalLM"],
            "vocab_size": 65536,
            "hidden_size": 512,
            "intermediate_size": 1536,
            "num_hidden_layers": 4,
            "num_attention_heads": 8,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "conv_L_cache": 5,
            "sliding_window": 128,
            "norm_eps": 2e-5,
            "rope_parameters": {
                "full_attention": {
                    "rope_theta": 500000.0,
                    "partial_rotary_factor": 0.25,
                    "rope_type": "default",
                },
                "sliding_attention": {
                    "rope_theta": 20000.0,
                    "rope_type": "default",
                },
            },
            "layer_types": ["conv", "full_attention", "conv", "sliding_attention"],
            "bos_token_id": 101,
            "eos_token_id": 102,
            "pad_token_id": 100,
            "tie_word_embeddings": False,
            "use_sandwich_norm": False,
        }
        config_path.write_text(json.dumps(config_payload), encoding="utf-8")

        gguf = open_gguf_mmap(str(gguf_path))
        assert gguf.header.version == 3
        assert gguf.header.tensor_count == 3
        assert gguf.header.kv_count == 3
        assert gguf.header.after_header_offset == 24
        assert gguf.data_offset == expected_data_offset
        assert gguf.data_offset % 32 == 0
        assert gguf.metadata["general.architecture"] == "lfm3"
        assert gguf.metadata["general.alignment"] == 32
        assert gguf.metadata["dflash.target_layers"] == [3, 7, 11, 19, 23]

        expected_tensors = (
            ("norm.weight", [4], 0, 0, norm_bytes),
            ("w.weight", [2, 32], 2, 32, w_bytes),
            ("conv_base", [2, 2, 4], 0, 96, conv_bytes),
        )
        for name, expected_dims, expected_type, expected_rel, expected_bytes in expected_tensors:
            raw_view, info = load_gguf_tensor_raw(gguf, name)
            raw_bytes = bytes(raw_view)
            if isinstance(raw_view, memoryview):
                raw_view.release()
            assert info.name == name
            assert info.dims == expected_dims
            assert info.ggml_type == expected_type
            assert info.rel_offset == expected_rel
            assert info.byte_len == len(expected_bytes)
            assert raw_bytes == expected_bytes

        cfg = load_model_config(str(config_path))
        assert cfg.vocab_size == 65536
        assert cfg.hidden_size == 512
        assert cfg.intermediate_size == 1536
        assert cfg.num_hidden_layers == 4
        assert cfg.num_attention_heads == 8
        assert cfg.num_key_value_heads == 2
        assert cfg.head_dim == 64
        assert cfg.conv_l_cache == 5
        assert cfg.sliding_window == 128
        assert abs(cfg.norm_eps - 2e-5) < 1e-9
        assert abs(cfg.full_rope_theta - 500000.0) < 1e-3
        assert abs(cfg.full_partial_rotary_factor - 0.25) < 1e-7
        assert abs(cfg.sliding_rope_theta - 20000.0) < 1e-3
        assert cfg.layer_types == ["conv", "full_attention", "conv", "sliding_attention"]
        assert cfg.bos_token_id == 101
        assert cfg.eos_token_id == 102
        assert cfg.pad_token_id == 100
        assert cfg.tie_word_embeddings is False
        assert cfg.use_sandwich_norm is False

        single_turn = [ChatTurn(role="user", content="Hello LFM3")]
        assert (
            render_lfm3_chat_template(single_turn, True)
            == "<|startoftext|><|im_start|>user\nHello LFM3<|im_end|>\n<|im_start|>assistant\n<think>"
        )
        assert (
            render_lfm3_chat_template(single_turn, False)
            == "<|startoftext|><|im_start|>user\nHello LFM3<|im_end|>\n<|im_start|>assistant\n<think></think>"
        )

        multi_turn = [
            ChatTurn(role="system", content="Be concise."),
            ChatTurn(role="user", content="Hi"),
            ChatTurn(role="assistant", content="Hello!"),
            ChatTurn(role="user", content="Next?"),
        ]
        assert (
            render_lfm3_chat_template(multi_turn, True)
            == "<|startoftext|><|im_start|>system\nBe concise.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think></think>Hello!<|im_end|>\n<|im_start|>user\nNext?<|im_end|>\n<|im_start|>assistant\n<think>"
        )
        assert (
            render_lfm3_chat_template(multi_turn, False)
            == "<|startoftext|><|im_start|>system\nBe concise.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think></think>Hello!<|im_end|>\n<|im_start|>user\nNext?<|im_end|>\n<|im_start|>assistant\n<think></think>"
        )
    finally:
        if gguf is not None:
            if gguf.mmap is not None and hasattr(gguf.mmap, "close"):
                gguf.mmap.close()
            if gguf.file_handle is not None and hasattr(gguf.file_handle, "close"):
                gguf.file_handle.close()
        shutil.rmtree(tmp_dir, ignore_errors=False)
