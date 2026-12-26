# Serialize a turn summary as pretty JSON and atomically replace the destination file.
from __future__ import annotations

import dataclasses
import json
import os
import uuid

from lfm3_infer.types.telemetry_types import TurnSummary


def export_telemetry_json(summary: TurnSummary, path: str) -> None:
    if not isinstance(path, (str, os.PathLike)):
        raise ValueError(
            f"export_telemetry_json: output path must be a string, got {type(path).__name__}"
        )
    trimmed = str(os.fspath(path)).strip()
    if not trimmed:
        raise ValueError("export_telemetry_json: output path cannot be empty")
    parent = os.path.dirname(trimmed)
    if parent:
        os.makedirs(parent, exist_ok=True)
    payload = json.dumps(dataclasses.asdict(summary), indent=2, allow_nan=False) + "\n"
    tmp_path = f"{trimmed}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    try:
        with open(tmp_path, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, trimmed)
    except BaseException:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise
