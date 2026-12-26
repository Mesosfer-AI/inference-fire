# Render multi-turn chat history using Liquid AI LFM3 ChatML prompt formatting.
from __future__ import annotations

from lfm3_infer.types.cli_types import ChatTurn


def render_lfm3_chat_template(history: list[ChatTurn], enable_thinking: bool = True) -> str:
    parts: list[str] = ["<|startoftext|>"]
    for turn in history:
        parts.append(f"<|im_start|>{turn.role}\n")
        if turn.role == "assistant" and "</think>" not in turn.content:
            parts.append("<think></think>")
        parts.append(f"{turn.content}<|im_end|>\n")
    parts.append("<|im_start|>assistant\n")
    parts.append("<think>" if enable_thinking else "<think></think>")
    return "".join(parts)
