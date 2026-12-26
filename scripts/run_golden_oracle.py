# Execute Rust and Python golden oracle tests and verify cross-runtime parity.
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Run Python and Rust golden oracle tests sequentially and compare parity."
    )
    parser.add_argument(
        "--out-dir",
        default=str(repo_root / "benchmarks"),
        help="Directory for oracle outputs and golden_oracle_parity.json.",
    )
    parser.add_argument(
        "--release",
        action="store_true",
        help="Pass --release when running Rust cargo test.",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    py_oracle_path = out_dir / "oracle_python.json"
    rs_oracle_path = out_dir / "oracle_rust.json"
    parity_path = out_dir / "golden_oracle_parity.json"

    for stale in (py_oracle_path, rs_oracle_path):
        if stale.exists():
            stale.unlink()

    win_venv = repo_root / "python" / ".venv" / "Scripts" / "python.exe"
    posix_venv = repo_root / "python" / ".venv" / "bin" / "python"
    if win_venv.is_file():
        py_exe = win_venv
    elif posix_venv.is_file():
        py_exe = posix_venv
    else:
        py_exe = Path(sys.executable)

    py_test_path = repo_root / "python" / "tests" / "test_golden_oracle.py"
    rs_manifest_path = repo_root / "rust" / "Cargo.toml"
    py_cmd = [str(py_exe), "-m", "pytest", str(py_test_path), "-v"]
    rs_cmd = ["cargo", "test"]
    if args.release:
        rs_cmd.append("--release")
    rs_cmd.extend(
        [
            "--manifest-path",
            str(rs_manifest_path),
            "--test",
            "test_golden_oracle",
            "--",
            "--nocapture",
        ]
    )

    errors: list[str] = []

    py_env = os.environ.copy()
    py_env["LFM3_ORACLE_OUT"] = str(py_oracle_path)
    try:
        py_proc = subprocess.run(py_cmd, env=py_env, cwd=str(repo_root), check=False)
        py_rc = int(py_proc.returncode)
    except OSError as exc:
        py_rc = 1
        errors.append(f"failed to run Python oracle pytest: {exc}")
    if py_rc != 0:
        errors.append(f"Python golden oracle pytest exited with code {py_rc}")

    rs_env = os.environ.copy()
    rs_env["LFM3_ORACLE_OUT"] = str(rs_oracle_path)
    try:
        rs_proc = subprocess.run(rs_cmd, env=rs_env, cwd=str(repo_root), check=False)
        rs_rc = int(rs_proc.returncode)
    except OSError as exc:
        rs_rc = 1
        errors.append(f"failed to run Rust oracle cargo test: {exc}")
    if rs_rc != 0:
        errors.append(f"Rust golden oracle cargo test exited with code {rs_rc}")

    py_data: dict[str, Any] | None = None
    rs_data: dict[str, Any] | None = None
    for label, path in (("python", py_oracle_path), ("rust", rs_oracle_path)):
        if not path.is_file():
            errors.append(f"missing {label} oracle output file: {path}")
            continue
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"failed to parse {label} oracle JSON ({path}): {exc}")
            continue
        if not isinstance(loaded, dict):
            errors.append(f"{label} oracle JSON must be an object, got {type(loaded).__name__}")
            continue
        if label == "python":
            py_data = loaded
        else:
            rs_data = loaded

    min_cosine = 0.9995
    max_abs_err_limit = 5e-4

    plain_tokens_match = False
    dflash2_tokens_match = False
    plain_vs_dflash2_match = False
    plain_tokens_count = 0
    dflash2_tokens_count = 0
    plain_logits_finite = False
    plain_logits_cosine: float | None = None
    plain_logits_max_abs_err: float | None = None
    dflash2_logits_finite = False
    dflash2_logits_cosine: float | None = None
    dflash2_logits_max_abs_err: float | None = None
    igpu_checked = False
    igpu_tokens_match: bool | None = None
    igpu_zero_fallback = False
    rs_igpu_fb: int | None = None
    py_igpu_fb: int | None = None

    if rs_data is not None and py_data is not None:
        rs_plain = rs_data.get("plain_tokens")
        py_plain = py_data.get("plain_tokens")
        rs_dflash = rs_data.get("dflash2_tokens")
        py_dflash = py_data.get("dflash2_tokens")

        plain_valid = (
            isinstance(rs_plain, list)
            and isinstance(py_plain, list)
            and len(rs_plain) > 0
            and len(py_plain) > 0
            and all(isinstance(t, int) and not isinstance(t, bool) for t in rs_plain)
            and all(isinstance(t, int) and not isinstance(t, bool) for t in py_plain)
        )
        dflash_valid = (
            isinstance(rs_dflash, list)
            and isinstance(py_dflash, list)
            and len(rs_dflash) > 0
            and len(py_dflash) > 0
            and all(isinstance(t, int) and not isinstance(t, bool) for t in rs_dflash)
            and all(isinstance(t, int) and not isinstance(t, bool) for t in py_dflash)
        )
        if not plain_valid:
            errors.append("plain_tokens must be a non-empty list of integers in both oracle files")
        else:
            plain_tokens_count = len(rs_plain)
            plain_tokens_match = rs_plain == py_plain
            if not plain_tokens_match:
                errors.append(
                    f"plain_tokens mismatch: rust({len(rs_plain)}) != python({len(py_plain)})"
                )
        if not dflash_valid:
            errors.append("dflash2_tokens must be a non-empty list of integers in both oracle files")
        else:
            dflash2_tokens_count = len(rs_dflash)
            dflash2_tokens_match = rs_dflash == py_dflash
            if not dflash2_tokens_match:
                errors.append(
                    f"dflash2_tokens mismatch: rust({len(rs_dflash)}) != python({len(py_dflash)})"
                )
        if plain_valid and dflash_valid:
            plain_vs_dflash2_match = (rs_plain == rs_dflash) and (py_plain == py_dflash)
            if not plain_vs_dflash2_match:
                errors.append("plain_tokens != dflash2_tokens in Rust or Python oracle output")

        for mode_name, logit_key in (
            ("plain", "plain_final_logits"),
            ("dflash2", "dflash2_final_logits"),
        ):
            rs_logits = rs_data.get(logit_key)
            py_logits = py_data.get(logit_key)
            if not isinstance(rs_logits, list) or not isinstance(py_logits, list):
                errors.append(f"{logit_key} must be a list of floats in both oracle files")
                continue
            if len(rs_logits) == 0 or len(rs_logits) != len(py_logits):
                errors.append(
                    f"{logit_key} length mismatch or empty: rust={len(rs_logits)}, python={len(py_logits)}"
                )
                continue
            all_finite = True
            dot = 0.0
            norm_rs_sq = 0.0
            norm_py_sq = 0.0
            max_err = 0.0
            for idx, (rv_raw, pv_raw) in enumerate(zip(rs_logits, py_logits)):
                if (
                    isinstance(rv_raw, bool)
                    or isinstance(pv_raw, bool)
                    or not isinstance(rv_raw, (int, float))
                    or not isinstance(pv_raw, (int, float))
                ):
                    all_finite = False
                    errors.append(f"{logit_key}[{idx}] contains non-numeric value")
                    break
                rv = float(rv_raw)
                pv = float(pv_raw)
                if not (math.isfinite(rv) and math.isfinite(pv)):
                    all_finite = False
                    errors.append(f"{logit_key}[{idx}] contains non-finite value (NaN/Inf)")
                    break
                dot += rv * pv
                norm_rs_sq += rv * rv
                norm_py_sq += pv * pv
                diff = abs(rv - pv)
                if diff > max_err:
                    max_err = diff
            if not all_finite:
                continue
            if norm_rs_sq <= 0.0 or norm_py_sq <= 0.0:
                errors.append(f"{logit_key} has zero L2 norm")
                continue
            denom = math.sqrt(norm_rs_sq) * math.sqrt(norm_py_sq)
            if denom <= 0.0 or not (
                math.isfinite(denom) and math.isfinite(dot) and math.isfinite(max_err)
            ):
                errors.append(f"{logit_key} cosine or max_abs_err is non-finite")
                continue
            cos_val = dot / denom
            if not (math.isfinite(cos_val) and math.isfinite(max_err)):
                errors.append(f"{logit_key} cosine or max_abs_err is non-finite")
                continue
            cos_val = max(-1.0, min(1.0, cos_val))
            if mode_name == "plain":
                plain_logits_finite = True
                plain_logits_cosine = cos_val
                plain_logits_max_abs_err = max_err
            else:
                dflash2_logits_finite = True
                dflash2_logits_cosine = cos_val
                dflash2_logits_max_abs_err = max_err
            if cos_val < min_cosine:
                errors.append(f"{logit_key} cosine {cos_val:.6f} < {min_cosine}")
            if max_err > max_abs_err_limit:
                errors.append(f"{logit_key} max_abs_err {max_err:.6e} > {max_abs_err_limit:.1e}")

        if "igpu_cpu_fallback_ops" not in rs_data:
            errors.append("missing rust igpu_cpu_fallback_ops")
        else:
            rs_fb_raw = rs_data["igpu_cpu_fallback_ops"]
            if isinstance(rs_fb_raw, int) and not isinstance(rs_fb_raw, bool) and rs_fb_raw >= 0:
                rs_igpu_fb = rs_fb_raw
            else:
                errors.append(f"invalid rust igpu_cpu_fallback_ops: {rs_fb_raw!r}")
        if "igpu_cpu_fallback_ops" not in py_data:
            errors.append("missing python igpu_cpu_fallback_ops")
        else:
            py_fb_raw = py_data["igpu_cpu_fallback_ops"]
            if isinstance(py_fb_raw, int) and not isinstance(py_fb_raw, bool) and py_fb_raw >= 0:
                py_igpu_fb = py_fb_raw
            else:
                errors.append(f"invalid python igpu_cpu_fallback_ops: {py_fb_raw!r}")
        igpu_zero_fallback = rs_igpu_fb == 0 and py_igpu_fb == 0
        if (rs_igpu_fb is not None and rs_igpu_fb != 0) or (
            py_igpu_fb is not None and py_igpu_fb != 0
        ):
            errors.append(
                f"non-zero iGPU CPU fallbacks: rust={rs_igpu_fb}, python={py_igpu_fb}"
            )

        igpu_token_keys = ("igpu_tokens", "igpu_plain_tokens", "igpu_dflash2_tokens")
        rs_has_igpu = bool(rs_data.get("igpu_checked")) or bool(rs_data.get("has_igpu")) or any(
            isinstance(rs_data.get(k), list) and len(rs_data.get(k)) > 0 for k in igpu_token_keys
        )
        py_has_igpu = bool(py_data.get("igpu_checked")) or bool(py_data.get("has_igpu")) or any(
            isinstance(py_data.get(k), list) and len(py_data.get(k)) > 0 for k in igpu_token_keys
        )
        if rs_has_igpu != py_has_igpu:
            igpu_checked = True
            igpu_tokens_match = False
            errors.append(
                f"asymmetric iGPU detection: rust={rs_has_igpu}, python={py_has_igpu}"
            )
        elif rs_has_igpu and py_has_igpu:
            igpu_checked = True
            matched_keys = 0
            all_igpu_match = True
            for k in igpu_token_keys:
                rv_toks = rs_data.get(k)
                pv_toks = py_data.get(k)
                if rv_toks is None and pv_toks is None:
                    continue
                matched_keys += 1
                valid_pair = (
                    isinstance(rv_toks, list)
                    and isinstance(pv_toks, list)
                    and len(rv_toks) > 0
                    and len(pv_toks) > 0
                    and all(isinstance(t, int) and not isinstance(t, bool) for t in rv_toks)
                    and all(isinstance(t, int) and not isinstance(t, bool) for t in pv_toks)
                )
                if not valid_pair or rv_toks != pv_toks:
                    all_igpu_match = False
                    errors.append(f"iGPU token mismatch on key {k!r}")
                if valid_pair and k == "igpu_tokens" and plain_valid:
                    if rv_toks != rs_plain:
                        all_igpu_match = False
                        errors.append("Rust igpu_tokens != plain_tokens")
                    if pv_toks != py_plain:
                        all_igpu_match = False
                        errors.append("Python igpu_tokens != plain_tokens")
            if (
                isinstance(rs_data.get("igpu_plain_tokens"), list)
                and isinstance(rs_data.get("igpu_dflash2_tokens"), list)
                and rs_data["igpu_plain_tokens"] != rs_data["igpu_dflash2_tokens"]
            ):
                all_igpu_match = False
                errors.append("Rust iGPU plain_tokens != dflash2_tokens")
            if (
                isinstance(py_data.get("igpu_plain_tokens"), list)
                and isinstance(py_data.get("igpu_dflash2_tokens"), list)
                and py_data["igpu_plain_tokens"] != py_data["igpu_dflash2_tokens"]
            ):
                all_igpu_match = False
                errors.append("Python iGPU plain_tokens != dflash2_tokens")
            if matched_keys == 0:
                all_igpu_match = False
                errors.append("both runtimes reported iGPU checked but emitted no iGPU token lists")
            igpu_tokens_match = all_igpu_match

    passed = (
        len(errors) == 0
        and py_rc == 0
        and rs_rc == 0
        and plain_tokens_match
        and dflash2_tokens_match
        and plain_vs_dflash2_match
        and plain_logits_finite
        and dflash2_logits_finite
        and plain_logits_cosine is not None
        and plain_logits_max_abs_err is not None
        and dflash2_logits_cosine is not None
        and dflash2_logits_max_abs_err is not None
        and plain_logits_cosine >= min_cosine
        and plain_logits_max_abs_err <= max_abs_err_limit
        and dflash2_logits_cosine >= min_cosine
        and dflash2_logits_max_abs_err <= max_abs_err_limit
        and igpu_zero_fallback
        and (igpu_tokens_match is not False)
    )

    report: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "release": bool(args.release),
        "rust_oracle_path": str(rs_oracle_path),
        "python_oracle_path": str(py_oracle_path),
        "rust_exit_code": rs_rc,
        "python_exit_code": py_rc,
        "plain_tokens_count": plain_tokens_count,
        "dflash2_tokens_count": dflash2_tokens_count,
        "plain_tokens_match": plain_tokens_match,
        "dflash2_tokens_match": dflash2_tokens_match,
        "plain_vs_dflash2_match": plain_vs_dflash2_match,
        "plain_logits_finite": plain_logits_finite,
        "plain_logits_cosine": plain_logits_cosine,
        "plain_logits_max_abs_err": plain_logits_max_abs_err,
        "dflash2_logits_finite": dflash2_logits_finite,
        "dflash2_logits_cosine": dflash2_logits_cosine,
        "dflash2_logits_max_abs_err": dflash2_logits_max_abs_err,
        "igpu_checked": igpu_checked,
        "igpu_tokens_match": igpu_tokens_match,
        "igpu_zero_fallback": igpu_zero_fallback,
        "rust_igpu_cpu_fallback_ops": rs_igpu_fb,
        "python_igpu_cpu_fallback_ops": py_igpu_fb,
        "thresholds": {
            "min_cosine": min_cosine,
            "max_abs_err": max_abs_err_limit,
        },
        "errors": errors,
        "passed": passed,
    }

    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    tmp_path = parity_path.with_name(f"{parity_path.name}.{os.getpid()}.tmp")
    tmp_path.write_text(payload, encoding="utf-8", newline="\n")
    os.replace(tmp_path, parity_path)

    status = "PASS" if passed else "FAIL"
    p_cos = f"{plain_logits_cosine:.6f}" if plain_logits_cosine is not None else "n/a"
    p_err = f"{plain_logits_max_abs_err:.2e}" if plain_logits_max_abs_err is not None else "n/a"
    d_cos = f"{dflash2_logits_cosine:.6f}" if dflash2_logits_cosine is not None else "n/a"
    d_err = f"{dflash2_logits_max_abs_err:.2e}" if dflash2_logits_max_abs_err is not None else "n/a"
    print(
        f"GOLDEN ORACLE {status}: plain_tok={plain_tokens_match} dflash2_tok={dflash2_tokens_match} "
        f"plain_vs_dflash2={plain_vs_dflash2_match} plain_cos={p_cos} plain_err={p_err} "
        f"dflash2_cos={d_cos} dflash2_err={d_err} igpu_zero_fb={igpu_zero_fallback} "
        f"igpu_tok={igpu_tokens_match} report={parity_path}"
    )
    for err in errors:
        print(f"  ERROR: {err}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
