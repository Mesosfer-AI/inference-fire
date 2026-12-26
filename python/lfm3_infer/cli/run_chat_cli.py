# Run single-shot or interactive streaming LFM3 chat CLI with slash commands and device switching.
from __future__ import annotations

import sys
import traceback
from collections.abc import Sequence

from lfm3_infer.cli.handle_slash_command import handle_slash_command
from lfm3_infer.cli.parse_cli_args import parse_cli_args
from lfm3_infer.cli.stream_assistant_turn import stream_assistant_turn
from lfm3_infer.device.resolve_device_spec import resolve_device_spec
from lfm3_infer.dflash2.load_dflash2_model import load_dflash2_model
from lfm3_infer.distributed.partition_layer_stages import partition_layer_stages
from lfm3_infer.gguf.download_hf_artifacts import download_hf_artifacts
from lfm3_infer.gguf.load_model_config import load_model_config
from lfm3_infer.gguf.open_gguf_mmap import open_gguf_mmap
from lfm3_infer.lfm3.load_lfm3_model import load_lfm3_model
from lfm3_infer.tokenizer.load_tokenizer import load_tokenizer
from lfm3_infer.types.cli_types import ChatSession
from lfm3_infer.types.dflash2_types import DFlash2Model
from lfm3_infer.types.lfm3_types import Lfm3Model


def run_chat_cli(argv: Sequence[str] | None = None) -> int:
    try:
        args = parse_cli_args(argv)
    except ValueError as exc:
        msg = str(exc)
        if msg.startswith("HELP:"):
            sys.stdout.write(msg[5:].lstrip().rstrip("\n") + "\n")
            sys.stdout.flush()
            return 0
        raise

    artifacts = download_hf_artifacts(args.model_dir)
    config = load_model_config(artifacts.config_json)
    tokenizer = load_tokenizer(artifacts.tokenizer_json)
    session = ChatSession(args=args, history=[])
    max_seq_len = max(8192, int(config.sliding_window) * 2, int(args.max_tokens) + 4096)

    target: Lfm3Model | None = None
    dflash: DFlash2Model | None = None
    active_devices: list[str] = []
    device_label = ""
    final_device = "cpu"
    active_device_spec = session.args.device
    prev_history = list(session.history)
    need_reload = True
    first_load = True
    show_banner = True

    slash_help = (
        "Commands:\n"
        "  /reset          Clear conversation history\n"
        "  /plain          Toggle plain vs DFlash2 speculative decoding\n"
        "  /think          Toggle <think> reasoning prefix\n"
        "  /device <spec>  Switch execution device and reload models\n"
        "  /help           Show available slash commands\n"
        "  /quit, /exit    Exit the chat CLI\n"
    )

    while True:
        if need_reload:
            try:
                plan = resolve_device_spec(session.args.device, tp_size=session.args.tp_size)
                next_devices = [str(dev) for dev in plan.devices]
                next_stages = partition_layer_stages(config.num_hidden_layers, next_devices)
                drafter_stage = next((st for st in next_stages if st.hosts_drafter), next_stages[-1])
                next_final = str(drafter_stage.device)
                next_dflash: DFlash2Model | None = None
                tap_layers: list[int] = []
                if not session.args.plain:
                    next_dflash = load_dflash2_model(artifacts.draft_gguf, next_final)
                    tap_layers = list(next_dflash.config.target_layer_ids)
                target_gguf = open_gguf_mmap(artifacts.target_gguf)
                try:
                    next_target = load_lfm3_model(
                        target_gguf,
                        config,
                        next_stages,
                        max_seq_len=max_seq_len,
                        tap_layers=tap_layers,
                    )
                except BaseException as load_exc:
                    traceback.clear_frames(load_exc.__traceback__)
                    raise
                finally:
                    try:
                        if target_gguf.mmap is not None:
                            target_gguf.mmap.close()
                    finally:
                        if target_gguf.file_handle is not None:
                            target_gguf.file_handle.close()
                target = next_target
                dflash = next_dflash
                active_devices = next_devices
                device_label = ",".join(active_devices)
                final_device = next_final
                active_device_spec = session.args.device
                need_reload = False
                if not first_load:
                    sys.stdout.write(f"[device] switched to {device_label}\n")
                    sys.stdout.flush()
                first_load = False
            except Exception as exc:
                if first_load:
                    raise
                session.args.device = active_device_spec
                session.history = prev_history
                need_reload = False
                sys.stderr.write(f"error switching device: {exc}\n")
                sys.stderr.flush()
                continue

        if target is None:
            raise RuntimeError("run_chat_cli: target model failed to initialize")

        if session.args.prompt is not None:
            stream_assistant_turn(
                session,
                target,
                dflash,
                tokenizer,
                session.args.prompt,
                active_devices,
                device_label,
                sys.stdout,
            )
            return 0

        if show_banner:
            mode_str = "plain" if session.args.plain else "dflash2"
            think_str = "on" if session.args.enable_thinking else "off"
            sys.stdout.write(
                f"lfm3-infer ready (device={device_label}, mode={mode_str}, think={think_str}). "
                "Type /help for commands.\n"
            )
            sys.stdout.flush()
            show_banner = False

        if sys.stdin.isatty():
            sys.stdout.write("> ")
            sys.stdout.flush()
        try:
            raw_line = sys.stdin.readline()
        except KeyboardInterrupt:
            sys.stdout.write("\n")
            sys.stdout.flush()
            return 0
        if raw_line == "":
            break

        line = raw_line.strip()
        if not line:
            continue

        prev_history = list(session.history)
        try:
            action = handle_slash_command(line, session)
        except ValueError as exc:
            sys.stderr.write(f"error: {exc}\n")
            sys.stderr.flush()
            continue

        if action.kind == "quit":
            return 0
        if action.kind == "show_help":
            sys.stdout.write(slash_help)
            sys.stdout.flush()
            continue
        if action.kind == "reset":
            sys.stdout.write("[reset] conversation history cleared\n")
            sys.stdout.flush()
            continue
        if action.kind == "toggle_think":
            state_str = "on" if session.args.enable_thinking else "off"
            sys.stdout.write(f"[think] {state_str}\n")
            sys.stdout.flush()
            continue
        if action.kind == "toggle_plain":
            if not session.args.plain:
                if dflash is None:
                    try:
                        loaded = load_dflash2_model(artifacts.draft_gguf, final_device)
                        if any(
                            tid < 0 or tid >= target.config.num_hidden_layers
                            for tid in loaded.config.target_layer_ids
                        ):
                            raise ValueError(
                                f"dflash2 target_layer_ids {loaded.config.target_layer_ids} "
                                f"out of bounds for {target.config.num_hidden_layers} layers"
                            )
                        dflash = loaded
                    except Exception as exc:
                        session.args.plain = True
                        sys.stderr.write(f"error loading DFlash2 drafter: {exc}\n")
                        sys.stderr.flush()
                        continue
                target.tap_layers = list(dflash.config.target_layer_ids)
                sys.stdout.write("[mode] dflash2\n")
            else:
                target.tap_layers = []
                sys.stdout.write("[mode] plain\n")
            sys.stdout.flush()
            continue
        if action.kind == "switch_device":
            need_reload = True
            continue

        try:
            stream_assistant_turn(
                session,
                target,
                dflash,
                tokenizer,
                line,
                active_devices,
                device_label,
                sys.stdout,
            )
        except Exception as exc:
            sys.stderr.write(f"error: {exc}\n")
            sys.stderr.flush()

    return 0
