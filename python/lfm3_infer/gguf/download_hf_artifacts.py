# Atomically download missing LFM3 target, DFlash2 drafter, config, and tokenizer files from Hugging Face.
from __future__ import annotations

import os
from pathlib import Path
import urllib.error
import urllib.parse
import urllib.request

from lfm3_infer.types.gguf_types import ArtifactPaths


def download_hf_artifacts(model_dir: str) -> ArtifactPaths:
    root = Path(model_dir)
    root.mkdir(parents=True, exist_ok=True)
    specs = (
        ("config.json", "https://huggingface.co/LiquidAI/LFM3-1.7B/resolve/main/config.json"),
        ("tokenizer.json", "https://huggingface.co/LiquidAI/LFM3-1.7B/resolve/main/tokenizer.json"),
        (
            "LFM3-1.7B-QAD-Q4_0.gguf",
            "https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/resolve/main/LFM3-1.7B-QAD-Q4_0.gguf",
        ),
        (
            "LFM3-1.7B-DFlash2-Q4_0.gguf",
            "https://huggingface.co/LiquidAI/LFM3-1.7B-DFlash2-GGUF/resolve/main/LFM3-1.7B-DFlash2-Q4_0.gguf",
        ),
    )
    token = (os.environ.get("HF_TOKEN") or "").strip() or (
        os.environ.get("HUGGING_FACE_HUB_TOKEN") or ""
    ).strip()
    base_headers = {"User-Agent": "lfm3-infer/0.1.0"}
    if token:
        base_headers["Authorization"] = f"Bearer {token}"

    opener = urllib.request.OpenerDirector()
    for handler in (
        urllib.request.ProxyHandler(),
        urllib.request.UnknownHandler(),
        urllib.request.HTTPHandler(),
        urllib.request.HTTPSHandler(),
        urllib.request.HTTPDefaultErrorHandler(),
        urllib.request.HTTPErrorProcessor(),
    ):
        opener.add_handler(handler)

    for filename, url in specs:
        dest = root / filename
        if dest.is_file() and dest.stat().st_size > 0:
            continue
        part = root / f"{filename}.{os.getpid()}.part"
        cur_url = url
        req_headers = dict(base_headers)
        resp = None
        try:
            for _ in range(11):
                req = urllib.request.Request(cur_url, headers=req_headers)
                try:
                    resp = opener.open(req)
                    break
                except urllib.error.HTTPError as exc:
                    status = exc.code
                    location = (
                        (exc.headers.get("Location") or "").strip()
                        if exc.headers is not None
                        else ""
                    )
                    if status not in (301, 302, 303, 307, 308) or not location:
                        raise
                    exc.close()
                    next_url = urllib.parse.urljoin(cur_url, location)
                    cur_parts = urllib.parse.urlparse(cur_url)
                    next_parts = urllib.parse.urlparse(next_url)
                    if next_parts.scheme.lower() not in ("http", "https"):
                        raise RuntimeError(
                            f"Unsupported redirect scheme '{next_parts.scheme}' for {filename}"
                        ) from exc
                    if (
                        next_parts.scheme.lower() != cur_parts.scheme.lower()
                        or next_parts.netloc.lower() != cur_parts.netloc.lower()
                    ):
                        req_headers.pop("Authorization", None)
                    cur_url = next_url
            if resp is None:
                raise RuntimeError(f"Too many redirects while downloading {filename}")

            with resp:
                raw_len = resp.headers.get("Content-Length") if resp.headers is not None else None
                expected_len: int | None = None
                if raw_len is not None:
                    try:
                        expected_len = int(raw_len.strip())
                    except ValueError as exc:
                        raise RuntimeError(
                            f"Invalid Content-Length header {raw_len!r} for {filename}"
                        ) from exc
                    if expected_len <= 0:
                        raise RuntimeError(
                            f"Invalid Content-Length {expected_len} for {filename}"
                        )
                written = 0
                with part.open("wb") as out:
                    while True:
                        chunk = resp.read(1024 * 1024)
                        if not chunk:
                            break
                        out.write(chunk)
                        written += len(chunk)
                    if written <= 0:
                        raise RuntimeError(f"Downloaded empty artifact for {filename}")
                    if expected_len is not None and written != expected_len:
                        raise RuntimeError(
                            f"Incomplete download for {filename}: expected {expected_len} bytes, got {written}"
                        )
                    out.flush()
                    os.fsync(out.fileno())
            os.replace(part, dest)
        except Exception:
            part.unlink(missing_ok=True)
            raise

    return ArtifactPaths(
        model_dir=str(root),
        target_gguf=str(root / "LFM3-1.7B-QAD-Q4_0.gguf"),
        draft_gguf=str(root / "LFM3-1.7B-DFlash2-Q4_0.gguf"),
        config_json=str(root / "config.json"),
        tokenizer_json=str(root / "tokenizer.json"),
    )
