# Parse interactive slash commands and mutate ChatSession state accordingly.
from __future__ import annotations

from lfm3_infer.types.cli_types import ChatSession, SlashAction


def handle_slash_command(line: str, session: ChatSession) -> SlashAction:
    trimmed = line.strip()
    if not trimmed.startswith("/"):
        return SlashAction(kind="continue")

    parts = trimmed.split()
    cmd = parts[0]

    if cmd == "/reset":
        if len(parts) != 1:
            raise ValueError("/reset does not take arguments")
        session.history.clear()
        return SlashAction(kind="reset")

    if cmd == "/plain":
        if len(parts) != 1:
            raise ValueError("/plain does not take arguments")
        session.args.plain = not session.args.plain
        return SlashAction(kind="toggle_plain")

    if cmd == "/think":
        if len(parts) != 1:
            raise ValueError("/think does not take arguments")
        session.args.enable_thinking = not session.args.enable_thinking
        return SlashAction(kind="toggle_think")

    if cmd == "/device":
        if len(parts) != 2 or not parts[1]:
            raise ValueError("Usage: /device <spec>")
        spec = parts[1]
        session.args.device = spec
        session.history.clear()
        return SlashAction(kind="switch_device", device=spec)

    if cmd in ("/quit", "/exit"):
        if len(parts) != 1:
            raise ValueError(f"{cmd} does not take arguments")
        return SlashAction(kind="quit")

    if cmd == "/help":
        if len(parts) != 1:
            raise ValueError("/help does not take arguments")
        return SlashAction(kind="show_help")

    raise ValueError(f"Unknown slash command: {parts[0]!r}")
