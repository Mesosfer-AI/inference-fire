# Load a Hugging Face tokenizer.json file and compile it when required by tokenizers 1.x.
from __future__ import annotations

from typing import Any

from tokenizers import Tokenizer


def load_tokenizer(tokenizer_json_path: str) -> Any:
    tok = Tokenizer.from_file(str(tokenizer_json_path))
    if not hasattr(tok, "encode") and hasattr(tok, "compile"):
        return tok.compile()
    return tok
