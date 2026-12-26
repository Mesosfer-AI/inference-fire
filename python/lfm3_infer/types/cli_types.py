# CLI argument, chat history turn, slash command, and session state types.
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class CliArgs:
    model_dir: str = ""
    device: str = "auto"
    plain: bool = False
    prompt: str | None = None
    max_tokens: int = 512
    temperature: float = 0.0
    top_k: int = 0
    repeat_penalty: float = 1.0
    enable_thinking: bool = False
    tp_size: int = 1
    telemetry_out: str | None = None
    seed: int = 42


@dataclass
class ChatTurn:
    role: str
    content: str


@dataclass
class SlashAction:
    kind: str
    device: str | None = None


@dataclass
class ChatSession:
    args: CliArgs
    history: list[ChatTurn] = field(default_factory=list)
