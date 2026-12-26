# Aggregate validated TurnSummary benchmark JSONs and responses into JSON and Markdown reports.
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Aggregate TurnSummary JSON runs into latest_benchmark.json and BENCHMARK-REPORT.md."
    )
    parser.add_argument(
        "--bench-dir",
        default=str(repo_root / "benchmarks"),
        help="Directory containing TurnSummary *.json and optional *.txt response files.",
    )
    parser.add_argument(
        "--prompt",
        default="Explain what speculative decoding is in two short sentences.",
        help="Benchmark prompt recorded in the output report.",
    )
    parser.add_argument(
        "--oracle-json",
        default=None,
        help="Optional path to golden_oracle_parity.json.",
    )
    parser.add_argument(
        "--out-json",
        default=None,
        help="Output path for aggregated JSON report (default: <bench-dir>/latest_benchmark.json).",
    )
    parser.add_argument(
        "--out-md",
        default=None,
        help="Output path for Markdown report (default: <bench-dir>/BENCHMARK-REPORT.md).",
    )
    args = parser.parse_args()

    bench_dir = Path(args.bench_dir).resolve()
    if not bench_dir.is_dir():
        print(f"BENCHMARK RECORD FAIL: benchmark directory not found: {bench_dir}", file=sys.stderr)
        return 1

    out_json = Path(args.out_json).resolve() if args.out_json else (bench_dir / "latest_benchmark.json")
    out_md = Path(args.out_md).resolve() if args.out_md else (bench_dir / "BENCHMARK-REPORT.md")

    oracle_path: Path | None = None
    oracle_summary: dict[str, Any] | None = None
    if args.oracle_json:
        oracle_path = Path(args.oracle_json).resolve()
        if not oracle_path.is_file():
            print(f"BENCHMARK RECORD FAIL: --oracle-json not found: {oracle_path}", file=sys.stderr)
            return 1
    else:
        default_oracle = bench_dir / "golden_oracle_parity.json"
        if default_oracle.is_file():
            oracle_path = default_oracle.resolve()

    if oracle_path is not None:
        try:
            loaded_oracle = json.loads(
                oracle_path.read_text(encoding="utf-8"),
                parse_constant=lambda c: (_ for _ in ()).throw(
                    ValueError(f"non-standard JSON constant: {c}")
                ),
            )
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            print(f"BENCHMARK RECORD FAIL: invalid oracle JSON ({oracle_path}): {exc}", file=sys.stderr)
            return 1
        if not isinstance(loaded_oracle, dict):
            print(f"BENCHMARK RECORD FAIL: oracle JSON must be an object ({oracle_path})", file=sys.stderr)
            return 1
        oracle_summary = loaded_oracle

    required_str_keys = ("runtime", "device")
    required_int_keys = ("prompt_tokens", "generated_tokens", "draft_cycles", "cpu_fallback_ops")
    required_float_keys = (
        "ttft_ms",
        "prefill_tok_per_s",
        "decode_ms",
        "decode_tok_per_s",
        "p50_ms_per_tok",
        "p95_ms_per_tok",
        "mean_accepted_per_pass",
        "acceptance_pct",
        "peak_device_mb",
        "peak_host_mb",
    )
    expected_keys = set(required_str_keys) | {"speculative"} | set(required_int_keys) | set(
        required_float_keys
    )
    excluded_names = {"latest_benchmark.json", "golden_oracle_parity.json", "parity_report.json"}

    runs: list[dict[str, Any]] = []
    validation_errors: list[str] = []
    seen_slots: dict[tuple[str, str, str], str] = {}

    for json_path in sorted(bench_dir.glob("*.json")):
        if json_path.name in excluded_names or json_path.name.startswith("oracle_"):
            continue
        resolved = json_path.resolve()
        if resolved == out_json or (oracle_path is not None and resolved == oracle_path):
            continue
        try:
            raw = json.loads(json_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            validation_errors.append(f"{json_path.name}: failed to parse JSON: {exc}")
            continue
        if not isinstance(raw, dict):
            validation_errors.append(f"{json_path.name}: JSON root must be an object")
            continue

        raw_keys = set(raw.keys())
        missing = sorted(expected_keys - raw_keys)
        extra = sorted(raw_keys - expected_keys)
        if missing or extra:
            validation_errors.append(
                f"{json_path.name}: TurnSummary schema mismatch (missing={missing}, extra={extra})"
            )
            continue

        file_errs: list[str] = []
        for sk in required_str_keys:
            if not isinstance(raw[sk], str) or not raw[sk].strip():
                file_errs.append(f"invalid string {sk!r}")
        if not isinstance(raw["speculative"], bool):
            file_errs.append("invalid bool 'speculative'")
        for ik in required_int_keys:
            if isinstance(raw[ik], bool) or not isinstance(raw[ik], int) or raw[ik] < 0:
                file_errs.append(f"invalid int {ik!r}={raw[ik]!r}")
        for fk in required_float_keys:
            fv = raw[fk]
            if (
                isinstance(fv, bool)
                or not isinstance(fv, (int, float))
                or not math.isfinite(float(fv))
                or float(fv) < 0.0
            ):
                file_errs.append(f"invalid float {fk!r}={fv!r}")
        if file_errs:
            validation_errors.append(f"{json_path.name}: " + "; ".join(file_errs))
            continue

        response_file: str | None = None
        response_text: str | None = None
        txt_path = json_path.with_suffix(".txt")
        if txt_path.is_file():
            response_file = txt_path.name
            raw_txt = txt_path.read_text(encoding="utf-8", errors="replace")
            lines = raw_txt.replace("\r\n", "\n").splitlines()
            while lines and (not lines[-1].strip() or lines[-1].lstrip().startswith("[speed]")):
                lines.pop()
            response_text = "\n".join(lines).strip()

        run_entry: dict[str, Any] = {
            "file": json_path.name,
            "runtime": raw["runtime"].strip(),
            "device": raw["device"].strip(),
            "speculative": bool(raw["speculative"]),
            "mode": "dflash2" if raw["speculative"] else "plain",
            "prompt_tokens": int(raw["prompt_tokens"]),
            "generated_tokens": int(raw["generated_tokens"]),
            "ttft_ms": float(raw["ttft_ms"]),
            "prefill_tok_per_s": float(raw["prefill_tok_per_s"]),
            "decode_ms": float(raw["decode_ms"]),
            "decode_tok_per_s": float(raw["decode_tok_per_s"]),
            "p50_ms_per_tok": float(raw["p50_ms_per_tok"]),
            "p95_ms_per_tok": float(raw["p95_ms_per_tok"]),
            "draft_cycles": int(raw["draft_cycles"]),
            "mean_accepted_per_pass": float(raw["mean_accepted_per_pass"]),
            "acceptance_pct": float(raw["acceptance_pct"]),
            "cpu_fallback_ops": int(raw["cpu_fallback_ops"]),
            "peak_device_mb": float(raw["peak_device_mb"]),
            "peak_host_mb": float(raw["peak_host_mb"]),
            "response_file": response_file,
            "response_text": response_text,
        }
        slot_key = (
            run_entry["runtime"].lower(),
            run_entry["device"].lower(),
            run_entry["mode"],
        )
        if slot_key in seen_slots:
            validation_errors.append(
                f"{json_path.name}: duplicate (runtime, device, mode) "
                f"({run_entry['runtime']!r}, {run_entry['device']!r}, {run_entry['mode']!r}) "
                f"already defined in {seen_slots[slot_key]}"
            )
            continue
        seen_slots[slot_key] = json_path.name
        runs.append(run_entry)

    if validation_errors:
        for err in validation_errors:
            print(f"BENCHMARK RECORD FAIL: {err}", file=sys.stderr)
        return 1
    if not runs:
        print(f"BENCHMARK RECORD FAIL: no TurnSummary JSON files found in {bench_dir}", file=sys.stderr)
        return 1

    runs_sorted = [
        item[1]
        for item in sorted(
            (
                (r["device"].lower(), r["runtime"].lower(), 1 if r["speculative"] else 0, r["file"], idx),
                r,
            )
            for idx, r in enumerate(runs)
        )
    ]

    grouped: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
    for r in runs_sorted:
        pair_key = (r["runtime"], r["device"])
        grouped.setdefault(pair_key, {})[r["mode"]] = r

    speedups: list[dict[str, Any]] = []
    for (rt_name, dev_name) in sorted(grouped.keys()):
        modes = grouped[(rt_name, dev_name)]
        if "plain" not in modes or "dflash2" not in modes:
            continue
        plain_r = modes["plain"]
        spec_r = modes["dflash2"]
        plain_tps = plain_r["decode_tok_per_s"]
        spec_tps = spec_r["decode_tok_per_s"]
        decode_speedup = (spec_tps / plain_tps) if plain_tps > 0.0 else None
        text_parity: bool | None = None
        if plain_r["response_text"] is not None and spec_r["response_text"] is not None:
            text_parity = bool(plain_r["response_text"]) and (
                plain_r["response_text"] == spec_r["response_text"]
            )
        speedups.append(
            {
                "runtime": rt_name,
                "device": dev_name,
                "plain_file": plain_r["file"],
                "dflash2_file": spec_r["file"],
                "plain_decode_tok_per_s": plain_tps,
                "dflash2_decode_tok_per_s": spec_tps,
                "decode_speedup": decode_speedup,
                "plain_ttft_ms": plain_r["ttft_ms"],
                "dflash2_ttft_ms": spec_r["ttft_ms"],
                "mean_accepted_per_pass": spec_r["mean_accepted_per_pass"],
                "acceptance_pct": spec_r["acceptance_pct"],
                "plain_cpu_fallback_ops": plain_r["cpu_fallback_ops"],
                "dflash2_cpu_fallback_ops": spec_r["cpu_fallback_ops"],
                "text_parity": text_parity,
            }
        )

    timestamp_utc = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    report: dict[str, Any] = {
        "timestamp_utc": timestamp_utc,
        "bench_dir": str(bench_dir),
        "prompt": args.prompt,
        "run_count": len(runs_sorted),
        "runs": runs_sorted,
        "speedups": speedups,
        "golden_oracle": oracle_summary,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    json_payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    tmp_json = out_json.with_name(f"{out_json.name}.{os.getpid()}.tmp")
    tmp_json.write_text(json_payload, encoding="utf-8", newline="\n")
    os.replace(tmp_json, out_json)

    prompt_md = args.prompt.replace("`", "'").replace("\r\n", " ").replace("\n", " ")
    md_lines: list[str] = [
        "# LFM3-1.7B + DFlash2 Benchmark Report",
        "",
        f"- **Generated (UTC):** `{timestamp_utc}`",
        f"- **Prompt:** `{prompt_md}`",
        f"- **Runs Recorded:** `{len(runs_sorted)}`",
        f"- **Paired Speedups:** `{len(speedups)}`",
        "",
        "## Per-Run Telemetry",
        "",
        "| Runtime | Device | Mode | Prompt Tok | Gen Tok | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | P50 (ms/tok) | P95 (ms/tok) | Accepted/Pass | Accept % | Fallbacks | Peak Host/Dev (MB) |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in runs_sorted:
        rt_cell = r["runtime"].replace("|", "\\|").replace("\n", " ")
        dev_cell = r["device"].replace("|", "\\|").replace("\n", " ")
        acc_cell = f"{r['mean_accepted_per_pass']:.2f}" if r["speculative"] else "n/a"
        pct_cell = f"{r['acceptance_pct']:.1f}%" if r["speculative"] else "n/a"
        md_lines.append(
            f"| {rt_cell} | {dev_cell} | {r['mode']} | {r['prompt_tokens']} | {r['generated_tokens']} | "
            f"{r['ttft_ms']:.2f} | {r['prefill_tok_per_s']:.2f} | {r['decode_tok_per_s']:.2f} | "
            f"{r['p50_ms_per_tok']:.2f} | {r['p95_ms_per_tok']:.2f} | {acc_cell} | {pct_cell} | "
            f"{r['cpu_fallback_ops']} | {r['peak_host_mb']:.1f} / {r['peak_device_mb']:.1f} |"
        )

    md_lines.extend(["", "## Speculative Speedup (DFlash2 vs Plain)", ""])
    if speedups:
        md_lines.extend(
            [
                "| Runtime | Device | Plain Decode (tok/s) | DFlash2 Decode (tok/s) | Speedup | Accepted/Pass | Accept % | Text Parity | Fallbacks (Plain/DFlash2) |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |",
            ]
        )
        for sp in speedups:
            rt_cell = sp["runtime"].replace("|", "\\|").replace("\n", " ")
            dev_cell = sp["device"].replace("|", "\\|").replace("\n", " ")
            sp_str = f"{sp['decode_speedup']:.2f}x" if sp["decode_speedup"] is not None else "n/a"
            par_str = (
                "exact"
                if sp["text_parity"] is True
                else ("MISMATCH" if sp["text_parity"] is False else "n/a")
            )
            md_lines.append(
                f"| {rt_cell} | {dev_cell} | {sp['plain_decode_tok_per_s']:.2f} | "
                f"{sp['dflash2_decode_tok_per_s']:.2f} | {sp_str} | "
                f"{sp['mean_accepted_per_pass']:.2f} | {sp['acceptance_pct']:.1f}% | "
                f"{par_str} | {sp['plain_cpu_fallback_ops']} / {sp['dflash2_cpu_fallback_ops']} |"
            )
    else:
        md_lines.append("_No complete plain + dflash2 pairs found for any (runtime, device)._")

    if oracle_summary is not None:
        md_lines.extend(["", "## Golden Oracle Parity", ""])
        p_cos = oracle_summary.get("plain_logits_cosine")
        p_err = oracle_summary.get("plain_logits_max_abs_err")
        d_cos = oracle_summary.get("dflash2_logits_cosine")
        d_err = oracle_summary.get("dflash2_logits_max_abs_err")
        p_cos_s = (
            f"{float(p_cos):.6f}"
            if isinstance(p_cos, (int, float)) and not isinstance(p_cos, bool)
            else "n/a"
        )
        p_err_s = (
            f"{float(p_err):.2e}"
            if isinstance(p_err, (int, float)) and not isinstance(p_err, bool)
            else "n/a"
        )
        d_cos_s = (
            f"{float(d_cos):.6f}"
            if isinstance(d_cos, (int, float)) and not isinstance(d_cos, bool)
            else "n/a"
        )
        d_err_s = (
            f"{float(d_err):.2e}"
            if isinstance(d_err, (int, float)) and not isinstance(d_err, bool)
            else "n/a"
        )
        md_lines.extend(
            [
                "| Metric | Value |",
                "| --- | --- |",
                f"| Passed | `{oracle_summary.get('passed')}` |",
                f"| Plain Tokens Match | `{oracle_summary.get('plain_tokens_match')}` |",
                f"| DFlash2 Tokens Match | `{oracle_summary.get('dflash2_tokens_match')}` |",
                f"| Plain vs DFlash2 Match | `{oracle_summary.get('plain_vs_dflash2_match')}` |",
                f"| Plain Logits Cosine | `{p_cos_s}` |",
                f"| Plain Logits Max Abs Err | `{p_err_s}` |",
                f"| DFlash2 Logits Cosine | `{d_cos_s}` |",
                f"| DFlash2 Logits Max Abs Err | `{d_err_s}` |",
                f"| iGPU Zero Fallback | `{oracle_summary.get('igpu_zero_fallback')}` |",
                f"| iGPU Tokens Match | `{oracle_summary.get('igpu_tokens_match')}` |",
            ]
        )

    runs_with_text = [r for r in runs_sorted if r["response_text"] is not None]
    if runs_with_text:
        md_lines.extend(["", "## Captured Responses", ""])
        for r in runs_with_text:
            safe_resp = r["response_text"].replace("```", "` ` `")
            md_lines.extend(
                [
                    f"### {r['runtime']} / {r['device']} / {r['mode']} (`{r['response_file']}`)",
                    "",
                    "```text",
                    safe_resp,
                    "```",
                    "",
                ]
            )

    out_md.parent.mkdir(parents=True, exist_ok=True)
    md_payload = "\n".join(md_lines).rstrip() + "\n"
    tmp_md = out_md.with_name(f"{out_md.name}.{os.getpid()}.tmp")
    tmp_md.write_text(md_payload, encoding="utf-8", newline="\n")
    os.replace(tmp_md, out_md)

    print(
        f"BENCHMARK RECORDED: runs={len(runs_sorted)} speedups={len(speedups)} "
        f"oracle={'included' if oracle_summary is not None else 'none'} "
        f"json={out_json} md={out_md}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
