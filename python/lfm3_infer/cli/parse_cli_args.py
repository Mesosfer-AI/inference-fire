# Parse command-line flags for the LFM3 streaming chat CLI into validated CliArgs.
from __future__ import annotations

import math
import sys
from collections.abc import Sequence

from lfm3_infer.types.cli_types import CliArgs


def parse_cli_args(argv: Sequence[str] | None = None) -> CliArgs:
    if argv is None:
        tokens = list(sys.argv[1:])
    else:
        if isinstance(argv, (str, bytes)):
            raise ValueError(
                f"parse_cli_args: argv must be a sequence of strings, got {type(argv).__name__}"
            )
        tokens = [str(item) for item in argv]

    usage = (
        "Usage: python -m lfm3_infer [OPTIONS]\n"
        "\n"
        "Options:\n"
        "  --model-dir <PATH>          Directory containing GGUF, config.json, and tokenizer.json (default: models)\n"
        "  --device <SPEC>             Device spec: auto, cpu, igpu, cuda:0, rocm:0, cuda:0,cuda:1 (default: auto)\n"
        "  --plain                     Disable DFlash2 speculative decoding (plain autoregressive mode)\n"
        "  --prompt <TEXT>             Run a single prompt and exit\n"
        "  --max-tokens <N>            Maximum tokens to generate per turn, > 0 (default: 512)\n"
        "  --temp, --temperature <F>   Sampling temperature >= 0.0; 0.0 is greedy (default: 0.0)\n"
        "  --top-k <N>                 Top-k sampling cutoff >= 0; 0 disables top-k (default: 0)\n"
        "  --repeat-penalty <F>        Repetition penalty > 0.0; 1.0 disables penalty (default: 1.0)\n"
        "  --think                     Enable <think> reasoning prefix in chat template\n"
        "  --no-think                  Disable <think> reasoning prefix (default)\n"
        "  --tp-size <N>               Tensor-parallel world size >= 1 (default: 1)\n"
        "  --telemetry-out <PATH>      Write JSON turn telemetry summary to PATH\n"
        "  --seed <N>                  Deterministic sampling seed >= 0 (default: 42)\n"
        "  -h, --help                  Show this help message and exit"
    )

    model_dir = "models"
    device = "auto"
    plain = False
    prompt: str | None = None
    max_tokens = 512
    temperature = 0.0
    top_k = 0
    repeat_penalty = 1.0
    enable_thinking = False
    tp_size = 1
    telemetry_out: str | None = None
    seed = 42

    value_flags = {
        "--model-dir",
        "--device",
        "--prompt",
        "--max-tokens",
        "--temp",
        "--temperature",
        "--top-k",
        "--repeat-penalty",
        "--tp-size",
        "--telemetry-out",
        "--seed",
    }
    bool_flags = {"--plain", "--think", "--no-think", "-h", "--help"}

    idx = 0
    total = len(tokens)
    while idx < total:
        raw = tokens[idx]
        idx += 1
        has_eq = raw.startswith("--") and "=" in raw
        if has_eq:
            flag, eq_val = raw.split("=", 1)
        else:
            flag, eq_val = raw, None

        if flag in bool_flags:
            if has_eq:
                raise ValueError(f"Flag {flag!r} does not accept a value")
            if flag in ("-h", "--help"):
                raise ValueError(f"HELP: {usage}")
            if flag == "--plain":
                plain = True
            elif flag == "--think":
                enable_thinking = True
            else:
                enable_thinking = False
            continue

        if flag not in value_flags:
            raise ValueError(f"Unknown argument: {raw!r}")

        if has_eq:
            val = eq_val if eq_val is not None else ""
        else:
            if idx >= total:
                raise ValueError(f"Missing value for {flag}")
            val = tokens[idx]
            idx += 1

        if flag == "--model-dir":
            trimmed = val.strip()
            if not trimmed:
                raise ValueError("--model-dir must not be empty")
            model_dir = trimmed
        elif flag == "--device":
            trimmed = val.strip()
            if not trimmed:
                raise ValueError("--device must not be empty")
            device = trimmed
        elif flag == "--prompt":
            prompt = val
        elif flag == "--max-tokens":
            try:
                parsed_int = int(val)
            except ValueError as exc:
                raise ValueError(f"Invalid integer for --max-tokens: {val!r}") from exc
            if parsed_int <= 0:
                raise ValueError(f"--max-tokens must be > 0, got {parsed_int}")
            max_tokens = parsed_int
        elif flag in ("--temp", "--temperature"):
            try:
                parsed_float = float(val)
            except ValueError as exc:
                raise ValueError(f"Invalid float for {flag}: {val!r}") from exc
            if not math.isfinite(parsed_float) or parsed_float < 0.0:
                raise ValueError(f"{flag} must be finite and >= 0.0, got {val!r}")
            temperature = parsed_float
        elif flag == "--top-k":
            try:
                parsed_int = int(val)
            except ValueError as exc:
                raise ValueError(f"Invalid integer for --top-k: {val!r}") from exc
            if parsed_int < 0:
                raise ValueError(f"--top-k must be >= 0, got {parsed_int}")
            top_k = parsed_int
        elif flag == "--repeat-penalty":
            try:
                parsed_float = float(val)
            except ValueError as exc:
                raise ValueError(f"Invalid float for --repeat-penalty: {val!r}") from exc
            if not math.isfinite(parsed_float) or parsed_float <= 0.0:
                raise ValueError(f"--repeat-penalty must be finite and > 0.0, got {val!r}")
            repeat_penalty = parsed_float
        elif flag == "--tp-size":
            try:
                parsed_int = int(val)
            except ValueError as exc:
                raise ValueError(f"Invalid integer for --tp-size: {val!r}") from exc
            if parsed_int < 1:
                raise ValueError(f"--tp-size must be >= 1, got {parsed_int}")
            tp_size = parsed_int
        elif flag == "--telemetry-out":
            trimmed = val.strip()
            if not trimmed:
                raise ValueError("--telemetry-out must not be empty")
            telemetry_out = trimmed
        elif flag == "--seed":
            try:
                parsed_int = int(val)
            except ValueError as exc:
                raise ValueError(f"Invalid integer for --seed: {val!r}") from exc
            if parsed_int < 0 or parsed_int > 0xFFFFFFFFFFFFFFFF:
                raise ValueError(f"--seed must be in 0..2^64-1, got {parsed_int}")
            seed = parsed_int

    return CliArgs(
        model_dir=model_dir,
        device=device,
        plain=plain,
        prompt=prompt,
        max_tokens=max_tokens,
        temperature=temperature,
        top_k=top_k,
        repeat_penalty=repeat_penalty,
        enable_thinking=enable_thinking,
        tp_size=tp_size,
        telemetry_out=telemetry_out,
        seed=seed,
    )
