# Encode a rendered prompt string into token IDs without injecting extra special tokens.
from __future__ import annotations

from typing import Any


def encode_prompt(tokenizer: Any, text: str) -> list[int]:
    tok = (
        tokenizer.compile()
        if not hasattr(tokenizer, "encode") and hasattr(tokenizer, "compile")
        else tokenizer
    )
    return [int(tid) for tid in tok.encode(text, add_special_tokens=False).ids]
