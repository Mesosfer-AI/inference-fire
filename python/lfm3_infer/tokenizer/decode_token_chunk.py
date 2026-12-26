# Decode a token ID chunk to UTF-8 text while preserving special tokens.
from __future__ import annotations

from typing import Any


def decode_token_chunk(tokenizer: Any, token_ids: list[int]) -> str:
    tok = (
        tokenizer.compile()
        if not hasattr(tokenizer, "decode") and hasattr(tokenizer, "compile")
        else tokenizer
    )
    return str(tok.decode(token_ids, skip_special_tokens=False))
