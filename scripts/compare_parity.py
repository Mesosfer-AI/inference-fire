# Verify oracle logit parity and live CLI plain-vs-DFlash2 and cross-runtime text parity.
from __future__ import annotations

import argparse
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compare oracle JSON parity and/or live CLI plain vs DFlash2 parity."
    )
    parser.add_argument("--rust", default=None, help="Path to Rust golden oracle JSON.")
    parser.add_argument("--python", default=None, help="Path to Python golden oracle JSON.")
    parser.add_argument(
        "--inputs",
        nargs="+",
        default=None,
        help="One or more JSON paths or labeled name=path pairs (oracle or TurnSummary JSONs).",
    )
    parser.add_argument(
        "--case",
        action="append",
        default=None,
        help="Repeatable live CLI case: <label>=<plain_txt>|<dflash2_txt>|<plain_json>|<dflash2_json>.",
    )
    parser.add_argument(
        "--min-accepted",
        type=float,
        default=1.0,
        help="Minimum mean_accepted_per_pass required for speculative DFlash2 runs (default: 1.0).",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Optional output path for JSON parity summary report.",
    )
    args = parser.parse_args()

    errors: list[str] = []
    if not math.isfinite(args.min_accepted) or args.min_accepted < 0.0:
        print(f"PARITY FAIL: --min-accepted must be finite and >= 0.0, got {args.min_accepted!r}")
        return 1
    if not args.rust and not args.python and not args.inputs and not args.case:
        print("PARITY FAIL: provide --rust/--python, --inputs, and/or --case")
        return 1
    if bool(args.rust) != bool(args.python):
        errors.append("both --rust and --python must be provided together")

    min_cosine = 0.9995
    max_abs_err_limit = 5e-4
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
    all_summary_keys = set(required_str_keys) | {"speculative"} | set(required_int_keys) | set(
        required_float_keys
    )

    rust_oracle_path: Path | None = Path(args.rust) if args.rust else None
    python_oracle_path: Path | None = Path(args.python) if args.python else None
    oracle_pair_labels = ("rust", "python")
    input_reports: list[dict[str, Any]] = []
    case_reports: list[dict[str, Any]] = []
    device_text_entries: dict[str, list[dict[str, str]]] = {}
    checks_executed = 0

    if args.inputs:
        loaded_inputs: list[tuple[str, Path, dict[str, Any]]] = []
        for raw_item in args.inputs:
            if "=" in raw_item:
                lbl_part, path_part = raw_item.split("=", 1)
                lbl = lbl_part.strip()
                pth_str = path_part.strip()
                if not lbl or not pth_str:
                    errors.append(f"invalid --inputs entry {raw_item!r}")
                    continue
                pth = Path(pth_str)
            else:
                pth = Path(raw_item.strip())
                lbl = pth.stem
            if not pth.is_file():
                errors.append(f"input file not found ({lbl}): {pth}")
                continue
            try:
                parsed_obj = json.loads(pth.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                errors.append(f"failed to parse input JSON ({lbl}, {pth}): {exc}")
                continue
            if not isinstance(parsed_obj, dict):
                errors.append(f"input JSON ({lbl}) must be an object")
                continue
            loaded_inputs.append((lbl, pth, parsed_obj))

        is_two_oracles = (
            len(loaded_inputs) == 2
            and rust_oracle_path is None
            and python_oracle_path is None
            and all(
                "plain_tokens" in item[2] and "dflash2_tokens" in item[2]
                for item in loaded_inputs
            )
        )
        if is_two_oracles:
            first, second = loaded_inputs[0], loaded_inputs[1]
            first_is_py = "python" in first[0].lower() or first[2].get("runtime") == "python"
            second_is_rs = "rust" in second[0].lower() or second[2].get("runtime") == "rust"
            if first_is_py and second_is_rs:
                rust_oracle_path = second[1]
                python_oracle_path = first[1]
                oracle_pair_labels = (second[0], first[0])
            else:
                rust_oracle_path = first[1]
                python_oracle_path = second[1]
                oracle_pair_labels = (first[0], second[0])
        else:
            telemetry_by_pair: dict[tuple[str, str], dict[str, tuple[str, str]]] = {}
            for lbl, pth, obj in loaded_inputs:
                checks_executed += 1
                item_errors: list[str] = []
                if "plain_tokens" in obj and "dflash2_tokens" in obj:
                    p_toks = obj.get("plain_tokens")
                    d_toks = obj.get("dflash2_tokens")
                    p_toks_ok = (
                        isinstance(p_toks, list)
                        and len(p_toks) > 0
                        and all(isinstance(t, int) and not isinstance(t, bool) for t in p_toks)
                    )
                    d_toks_ok = (
                        isinstance(d_toks, list)
                        and len(d_toks) > 0
                        and all(isinstance(t, int) and not isinstance(t, bool) for t in d_toks)
                    )
                    if not p_toks_ok:
                        item_errors.append("plain_tokens missing, empty, or non-integer")
                    if not d_toks_ok:
                        item_errors.append("dflash2_tokens missing, empty, or non-integer")
                    if p_toks_ok and d_toks_ok and p_toks != d_toks:
                        item_errors.append("plain_tokens != dflash2_tokens")

                    if "igpu_cpu_fallback_ops" not in obj:
                        item_errors.append("missing igpu_cpu_fallback_ops")
                        item_igpu_zero_fb = False
                    else:
                        fb_raw = obj["igpu_cpu_fallback_ops"]
                        item_igpu_zero_fb = (
                            isinstance(fb_raw, int)
                            and not isinstance(fb_raw, bool)
                            and fb_raw == 0
                        )
                        if not item_igpu_zero_fb:
                            item_errors.append(
                                f"invalid or non-zero igpu_cpu_fallback_ops={fb_raw!r}"
                            )

                    item_cos: float | None = None
                    item_merr: float | None = None
                    p_logits = obj.get("plain_final_logits")
                    d_logits = obj.get("dflash2_final_logits")
                    if (
                        not isinstance(p_logits, list)
                        or not isinstance(d_logits, list)
                        or len(p_logits) == 0
                        or len(p_logits) != len(d_logits)
                    ):
                        item_errors.append(
                            "plain_final_logits / dflash2_final_logits missing, empty, or length mismatch"
                        )
                    else:
                        dot = 0.0
                        na = 0.0
                        nb = 0.0
                        merr = 0.0
                        finite_ok = True
                        for pv_raw, dv_raw in zip(p_logits, d_logits):
                            if (
                                isinstance(pv_raw, bool)
                                or isinstance(dv_raw, bool)
                                or not isinstance(pv_raw, (int, float))
                                or not isinstance(dv_raw, (int, float))
                            ):
                                finite_ok = False
                                break
                            pv = float(pv_raw)
                            dv = float(dv_raw)
                            if not (math.isfinite(pv) and math.isfinite(dv)):
                                finite_ok = False
                                break
                            dot += pv * dv
                            na += pv * pv
                            nb += dv * dv
                            df = abs(pv - dv)
                            if df > merr:
                                merr = df
                        if not finite_ok or na <= 0.0 or nb <= 0.0:
                            item_errors.append(
                                "plain_final_logits / dflash2_final_logits contains non-finite values or zero norm"
                            )
                        else:
                            denom = math.sqrt(na) * math.sqrt(nb)
                            if denom <= 0.0 or not (
                                math.isfinite(denom)
                                and math.isfinite(dot)
                                and math.isfinite(merr)
                            ):
                                item_errors.append(
                                    "plain_final_logits / dflash2_final_logits cosine or max_abs_err is non-finite"
                                )
                            else:
                                raw_cos = dot / denom
                                if not (math.isfinite(raw_cos) and math.isfinite(merr)):
                                    item_errors.append(
                                        "plain_final_logits / dflash2_final_logits cosine or max_abs_err is non-finite"
                                    )
                                else:
                                    cval = max(-1.0, min(1.0, raw_cos))
                                    item_cos = cval
                                    item_merr = merr
                                    if cval < min_cosine:
                                        item_errors.append(
                                            f"plain vs dflash2 logits cosine {cval:.6f} < {min_cosine}"
                                        )
                                    if merr > max_abs_err_limit:
                                        item_errors.append(
                                            f"plain vs dflash2 logits max_abs_err {merr:.6e} > {max_abs_err_limit:.1e}"
                                        )

                    has_igpu = (
                        bool(obj.get("igpu_checked"))
                        or bool(obj.get("has_igpu"))
                        or (
                            isinstance(obj.get("igpu_tokens"), list)
                            and len(obj.get("igpu_tokens")) > 0
                        )
                    )
                    if has_igpu:
                        ig_toks = obj.get("igpu_tokens")
                        ig_ok = (
                            isinstance(ig_toks, list)
                            and len(ig_toks) > 0
                            and all(
                                isinstance(t, int) and not isinstance(t, bool) for t in ig_toks
                            )
                        )
                        if not ig_ok:
                            item_errors.append(
                                "igpu_tokens missing, empty, or non-integer when iGPU is checked"
                            )
                        elif p_toks_ok and ig_toks != p_toks:
                            item_errors.append("igpu_tokens != plain_tokens")

                    for e in item_errors:
                        errors.append(f"input[{lbl}]: {e}")
                    input_reports.append(
                        {
                            "label": lbl,
                            "path": str(pth),
                            "kind": "oracle",
                            "logits_cosine": item_cos,
                            "logits_max_abs_err": item_merr,
                            "igpu_zero_fallback": item_igpu_zero_fb,
                            "passed": len(item_errors) == 0,
                            "errors": item_errors,
                        }
                    )
                    continue

                missing = sorted(all_summary_keys - set(obj.keys()))
                if missing:
                    item_errors.append(f"missing TurnSummary keys: {missing}")
                for sk in required_str_keys:
                    if sk in obj and (not isinstance(obj[sk], str) or not obj[sk].strip()):
                        item_errors.append(f"invalid string field {sk!r}")
                if "speculative" in obj and not isinstance(obj["speculative"], bool):
                    item_errors.append("invalid bool field 'speculative'")
                for ik in required_int_keys:
                    if ik in obj and (
                        isinstance(obj[ik], bool) or not isinstance(obj[ik], int) or obj[ik] < 0
                    ):
                        item_errors.append(f"invalid int field {ik!r}: {obj[ik]!r}")
                for fk in required_float_keys:
                    if fk in obj:
                        fv = obj[fk]
                        if (
                            isinstance(fv, bool)
                            or not isinstance(fv, (int, float))
                            or not math.isfinite(float(fv))
                            or float(fv) < 0.0
                        ):
                            item_errors.append(f"non-finite or negative float field {fk!r}: {fv!r}")
                dev_str = str(obj.get("device", "")).strip().lower()
                rt_str = str(obj.get("runtime", "")).strip().lower()
                if dev_str and dev_str != "cpu" and obj.get("cpu_fallback_ops", 0) != 0:
                    item_errors.append(
                        f"cpu_fallback_ops={obj.get('cpu_fallback_ops')} on non-cpu device {dev_str!r}"
                    )
                if obj.get("speculative") is True:
                    acc = obj.get("mean_accepted_per_pass")
                    if (
                        isinstance(acc, bool)
                        or not isinstance(acc, (int, float))
                        or not math.isfinite(float(acc))
                        or float(acc) < args.min_accepted
                    ):
                        item_errors.append(
                            f"mean_accepted_per_pass={acc!r} < min_accepted={args.min_accepted}"
                        )
                sib_txt = pth.with_suffix(".txt")
                if sib_txt.is_file():
                    raw_t = sib_txt.read_text(encoding="utf-8", errors="replace")
                    t_lines = raw_t.replace("\r\n", "\n").splitlines()
                    while t_lines and (
                        not t_lines[-1].strip() or t_lines[-1].lstrip().startswith("[speed]")
                    ):
                        t_lines.pop()
                    clean_t = "\n".join(t_lines).strip()
                    if (
                        not clean_t
                        or "\uFFFD" in clean_t
                        or "\x00" in clean_t
                        or not any(ch.isalnum() for ch in clean_t)
                    ):
                        item_errors.append(f"empty or incoherent text in {sib_txt}")
                    elif dev_str and rt_str and isinstance(obj.get("speculative"), bool):
                        mode_key = "dflash2" if obj["speculative"] else "plain"
                        telemetry_by_pair.setdefault((rt_str, dev_str), {})[mode_key] = (
                            lbl,
                            clean_t,
                        )
                        device_text_entries.setdefault(dev_str, []).append(
                            {"label": lbl, "runtime": rt_str, "plain_text": clean_t, "dflash2_text": clean_t}
                        )
                for e in item_errors:
                    errors.append(f"input[{lbl}]: {e}")
                input_reports.append(
                    {
                        "label": lbl,
                        "path": str(pth),
                        "kind": "turn_summary",
                        "runtime": obj.get("runtime"),
                        "device": obj.get("device"),
                        "speculative": obj.get("speculative"),
                        "passed": len(item_errors) == 0,
                        "errors": item_errors,
                    }
                )
            for (rt_k, dev_k), modes in sorted(telemetry_by_pair.items()):
                if "plain" in modes and "dflash2" in modes:
                    if modes["plain"][1] != modes["dflash2"][1]:
                        errors.append(
                            f"inputs text mismatch for ({rt_k}, {dev_k}): "
                            f"{modes['plain'][0]} != {modes['dflash2'][0]}"
                        )

    oracle_report: dict[str, Any] | None = None
    if rust_oracle_path is not None and python_oracle_path is not None:
        checks_executed += 1
        oracle_errors: list[str] = []
        rs_obj: dict[str, Any] | None = None
        py_obj: dict[str, Any] | None = None
        for slot, (tag, opath) in enumerate(
            (
                (oracle_pair_labels[0], rust_oracle_path),
                (oracle_pair_labels[1], python_oracle_path),
            )
        ):
            if not opath.is_file():
                oracle_errors.append(f"oracle file not found ({tag}): {opath}")
                continue
            try:
                loaded_o = json.loads(opath.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                oracle_errors.append(f"failed to parse oracle JSON ({tag}): {exc}")
                continue
            if not isinstance(loaded_o, dict):
                oracle_errors.append(f"oracle JSON ({tag}) must be an object")
                continue
            if slot == 0:
                rs_obj = loaded_o
            else:
                py_obj = loaded_o

        o_plain_match = False
        o_dflash_match = False
        o_pvd_match = False
        o_plain_cos: float | None = None
        o_plain_err: float | None = None
        o_dflash_cos: float | None = None
        o_dflash_err: float | None = None
        o_igpu_checked = False
        o_igpu_zero_fb = False
        o_igpu_tok_match: bool | None = None

        if rs_obj is not None and py_obj is not None:
            rp = rs_obj.get("plain_tokens")
            pp = py_obj.get("plain_tokens")
            rd = rs_obj.get("dflash2_tokens")
            pd = py_obj.get("dflash2_tokens")
            p_ok = (
                isinstance(rp, list)
                and isinstance(pp, list)
                and len(rp) > 0
                and len(pp) > 0
                and all(isinstance(t, int) and not isinstance(t, bool) for t in rp)
                and all(isinstance(t, int) and not isinstance(t, bool) for t in pp)
            )
            d_ok = (
                isinstance(rd, list)
                and isinstance(pd, list)
                and len(rd) > 0
                and len(pd) > 0
                and all(isinstance(t, int) and not isinstance(t, bool) for t in rd)
                and all(isinstance(t, int) and not isinstance(t, bool) for t in pd)
            )
            if not p_ok:
                oracle_errors.append("plain_tokens missing, empty, or non-integer")
            else:
                o_plain_match = rp == pp
                if not o_plain_match:
                    oracle_errors.append("oracle plain_tokens mismatch")
            if not d_ok:
                oracle_errors.append("dflash2_tokens missing, empty, or non-integer")
            else:
                o_dflash_match = rd == pd
                if not o_dflash_match:
                    oracle_errors.append("oracle dflash2_tokens mismatch")
            if p_ok and d_ok:
                o_pvd_match = (rp == rd) and (pp == pd)
                if not o_pvd_match:
                    oracle_errors.append("oracle plain_tokens != dflash2_tokens")

            for mode_name, lkey in (
                ("plain", "plain_final_logits"),
                ("dflash2", "dflash2_final_logits"),
            ):
                rl = rs_obj.get(lkey)
                pl = py_obj.get(lkey)
                if not isinstance(rl, list) or not isinstance(pl, list) or len(rl) == 0 or len(rl) != len(pl):
                    oracle_errors.append(f"{lkey} missing, empty, or length mismatch")
                    continue
                dot = 0.0
                na = 0.0
                nb = 0.0
                merr = 0.0
                finite_ok = True
                for rv_raw, pv_raw in zip(rl, pl):
                    if (
                        isinstance(rv_raw, bool)
                        or isinstance(pv_raw, bool)
                        or not isinstance(rv_raw, (int, float))
                        or not isinstance(pv_raw, (int, float))
                    ):
                        finite_ok = False
                        break
                    rv = float(rv_raw)
                    pv = float(pv_raw)
                    if not (math.isfinite(rv) and math.isfinite(pv)):
                        finite_ok = False
                        break
                    dot += rv * pv
                    na += rv * rv
                    nb += pv * pv
                    df = abs(rv - pv)
                    if df > merr:
                        merr = df
                if not finite_ok or na <= 0.0 or nb <= 0.0:
                    oracle_errors.append(f"{lkey} contains non-finite values or zero norm")
                    continue
                denom = math.sqrt(na) * math.sqrt(nb)
                if denom <= 0.0 or not (
                    math.isfinite(denom) and math.isfinite(dot) and math.isfinite(merr)
                ):
                    oracle_errors.append(f"{lkey} cosine or max_abs_err is non-finite")
                    continue
                raw_cos = dot / denom
                if not (math.isfinite(raw_cos) and math.isfinite(merr)):
                    oracle_errors.append(f"{lkey} cosine or max_abs_err is non-finite")
                    continue
                cval = max(-1.0, min(1.0, raw_cos))
                if mode_name == "plain":
                    o_plain_cos = cval
                    o_plain_err = merr
                else:
                    o_dflash_cos = cval
                    o_dflash_err = merr
                if cval < min_cosine:
                    oracle_errors.append(f"{lkey} cosine {cval:.6f} < {min_cosine}")
                if merr > max_abs_err_limit:
                    oracle_errors.append(f"{lkey} max_abs_err {merr:.6e} > {max_abs_err_limit:.1e}")

            rfb_present = "igpu_cpu_fallback_ops" in rs_obj
            pfb_present = "igpu_cpu_fallback_ops" in py_obj
            rfb = rs_obj.get("igpu_cpu_fallback_ops")
            pfb = py_obj.get("igpu_cpu_fallback_ops")
            rfb_ok = (
                rfb_present
                and isinstance(rfb, int)
                and not isinstance(rfb, bool)
                and rfb == 0
            )
            pfb_ok = (
                pfb_present
                and isinstance(pfb, int)
                and not isinstance(pfb, bool)
                and pfb == 0
            )
            o_igpu_zero_fb = rfb_ok and pfb_ok
            if not rfb_present:
                oracle_errors.append("missing rust igpu_cpu_fallback_ops")
            elif not rfb_ok:
                oracle_errors.append(f"invalid or non-zero rust igpu_cpu_fallback_ops: {rfb!r}")
            if not pfb_present:
                oracle_errors.append("missing python igpu_cpu_fallback_ops")
            elif not pfb_ok:
                oracle_errors.append(f"invalid or non-zero python igpu_cpu_fallback_ops: {pfb!r}")

            igpu_keys = ("igpu_tokens", "igpu_plain_tokens", "igpu_dflash2_tokens")
            r_igpu = bool(rs_obj.get("igpu_checked")) or bool(rs_obj.get("has_igpu")) or any(
                isinstance(rs_obj.get(k), list) and len(rs_obj.get(k)) > 0 for k in igpu_keys
            )
            p_igpu = bool(py_obj.get("igpu_checked")) or bool(py_obj.get("has_igpu")) or any(
                isinstance(py_obj.get(k), list) and len(py_obj.get(k)) > 0 for k in igpu_keys
            )
            if r_igpu != p_igpu:
                o_igpu_checked = True
                o_igpu_tok_match = False
                oracle_errors.append(
                    f"asymmetric iGPU detection: rust={r_igpu}, python={p_igpu}"
                )
            elif r_igpu and p_igpu:
                o_igpu_checked = True
                igpu_ok = True
                seen_k = 0
                for k in igpu_keys:
                    rtk = rs_obj.get(k)
                    ptk = py_obj.get(k)
                    if rtk is None and ptk is None:
                        continue
                    seen_k += 1
                    valid_pair = (
                        isinstance(rtk, list)
                        and isinstance(ptk, list)
                        and len(rtk) > 0
                        and len(ptk) > 0
                        and all(isinstance(t, int) and not isinstance(t, bool) for t in rtk)
                        and all(isinstance(t, int) and not isinstance(t, bool) for t in ptk)
                    )
                    if not valid_pair or rtk != ptk:
                        igpu_ok = False
                        oracle_errors.append(f"iGPU token mismatch on {k!r}")
                    if valid_pair and k == "igpu_tokens" and p_ok:
                        if rtk != rp:
                            igpu_ok = False
                            oracle_errors.append("Rust igpu_tokens != plain_tokens")
                        if ptk != pp:
                            igpu_ok = False
                            oracle_errors.append("Python igpu_tokens != plain_tokens")
                if (
                    isinstance(rs_obj.get("igpu_plain_tokens"), list)
                    and isinstance(rs_obj.get("igpu_dflash2_tokens"), list)
                    and rs_obj["igpu_plain_tokens"] != rs_obj["igpu_dflash2_tokens"]
                ):
                    igpu_ok = False
                    oracle_errors.append("Rust iGPU plain_tokens != dflash2_tokens")
                if (
                    isinstance(py_obj.get("igpu_plain_tokens"), list)
                    and isinstance(py_obj.get("igpu_dflash2_tokens"), list)
                    and py_obj["igpu_plain_tokens"] != py_obj["igpu_dflash2_tokens"]
                ):
                    igpu_ok = False
                    oracle_errors.append("Python iGPU plain_tokens != dflash2_tokens")
                if seen_k == 0:
                    igpu_ok = False
                    oracle_errors.append("iGPU checked on both runtimes without token lists")
                o_igpu_tok_match = igpu_ok

        for e in oracle_errors:
            errors.append(f"oracle: {e}")
        oracle_report = {
            "rust_path": str(rust_oracle_path),
            "python_path": str(python_oracle_path),
            "plain_tokens_match": o_plain_match,
            "dflash2_tokens_match": o_dflash_match,
            "plain_vs_dflash2_match": o_pvd_match,
            "plain_logits_cosine": o_plain_cos,
            "plain_logits_max_abs_err": o_plain_err,
            "dflash2_logits_cosine": o_dflash_cos,
            "dflash2_logits_max_abs_err": o_dflash_err,
            "igpu_checked": o_igpu_checked,
            "igpu_zero_fallback": o_igpu_zero_fb,
            "igpu_tokens_match": o_igpu_tok_match,
            "errors": oracle_errors,
            "passed": len(oracle_errors) == 0,
        }

    if args.case:
        for raw_case in args.case:
            checks_executed += 1
            if "=" not in raw_case:
                errors.append(f"invalid --case format (missing '='): {raw_case!r}")
                continue
            label_raw, rest_raw = raw_case.split("=", 1)
            label = label_raw.strip()
            parts = [p.strip() for p in rest_raw.split("|")]
            if not label or len(parts) != 4 or any(not p for p in parts):
                errors.append(
                    f"invalid --case {raw_case!r}: expected <label>=<plain_txt>|<dflash2_txt>|<plain_json>|<dflash2_json>"
                )
                continue
            p_txt_path, d_txt_path, p_json_path, d_json_path = (Path(p) for p in parts)
            c_errors: list[str] = []

            cleaned_texts: dict[str, str] = {}
            for kind, tpath in (("plain", p_txt_path), ("dflash2", d_txt_path)):
                if not tpath.is_file():
                    c_errors.append(f"missing {kind} text file: {tpath}")
                    continue
                raw_txt = tpath.read_text(encoding="utf-8", errors="replace")
                lines = raw_txt.replace("\r\n", "\n").splitlines()
                while lines and (not lines[-1].strip() or lines[-1].lstrip().startswith("[speed]")):
                    lines.pop()
                cleaned = "\n".join(lines).strip()
                cleaned_texts[kind] = cleaned
                if (
                    not cleaned
                    or "\uFFFD" in cleaned
                    or "\x00" in cleaned
                    or not any(ch.isalnum() for ch in cleaned)
                ):
                    c_errors.append(f"{kind} text is empty or incoherent ({tpath})")

            text_identical = (
                "plain" in cleaned_texts
                and "dflash2" in cleaned_texts
                and cleaned_texts["plain"] == cleaned_texts["dflash2"]
            )
            if "plain" in cleaned_texts and "dflash2" in cleaned_texts and not text_identical:
                c_errors.append("plain text != dflash2 text")

            loaded_tel: dict[str, dict[str, Any]] = {}
            for kind, jpath in (("plain", p_json_path), ("dflash2", d_json_path)):
                if not jpath.is_file():
                    c_errors.append(f"missing {kind} telemetry JSON: {jpath}")
                    continue
                try:
                    tobj = json.loads(jpath.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError) as exc:
                    c_errors.append(f"failed to parse {kind} telemetry JSON: {exc}")
                    continue
                if not isinstance(tobj, dict):
                    c_errors.append(f"{kind} telemetry JSON must be an object")
                    continue
                loaded_tel[kind] = tobj
                missing = sorted(all_summary_keys - set(tobj.keys()))
                if missing:
                    c_errors.append(f"{kind} telemetry missing keys: {missing}")
                for sk in required_str_keys:
                    if sk in tobj and (not isinstance(tobj[sk], str) or not tobj[sk].strip()):
                        c_errors.append(f"{kind} telemetry invalid string {sk!r}")
                if "speculative" in tobj and not isinstance(tobj["speculative"], bool):
                    c_errors.append(f"{kind} telemetry invalid bool 'speculative'")
                for ik in required_int_keys:
                    if ik in tobj and (
                        isinstance(tobj[ik], bool)
                        or not isinstance(tobj[ik], int)
                        or tobj[ik] < 0
                    ):
                        c_errors.append(f"{kind} telemetry invalid int {ik!r}: {tobj[ik]!r}")
                for fk in required_float_keys:
                    if fk in tobj:
                        fv = tobj[fk]
                        if (
                            isinstance(fv, bool)
                            or not isinstance(fv, (int, float))
                            or not math.isfinite(float(fv))
                            or float(fv) < 0.0
                        ):
                            c_errors.append(f"{kind} telemetry non-finite/negative {fk!r}: {fv!r}")
                dev_norm = str(tobj.get("device", "")).strip().lower()
                if dev_norm and dev_norm != "cpu" and tobj.get("cpu_fallback_ops", 0) != 0:
                    c_errors.append(
                        f"{kind} cpu_fallback_ops={tobj.get('cpu_fallback_ops')} on device {dev_norm!r}"
                    )

            c_runtime = ""
            c_device = ""
            mean_acc: float | None = None
            if "plain" in loaded_tel and "dflash2" in loaded_tel:
                p_tel = loaded_tel["plain"]
                d_tel = loaded_tel["dflash2"]
                if p_tel.get("speculative") is not False:
                    c_errors.append("plain telemetry must have speculative=false")
                if d_tel.get("speculative") is not True:
                    c_errors.append("dflash2 telemetry must have speculative=true")
                p_dev = str(p_tel.get("device", "")).strip().lower()
                d_dev = str(d_tel.get("device", "")).strip().lower()
                p_rt = str(p_tel.get("runtime", "")).strip().lower()
                d_rt = str(d_tel.get("runtime", "")).strip().lower()
                if p_dev != d_dev:
                    c_errors.append(f"device mismatch within case: plain={p_dev!r} vs dflash2={d_dev!r}")
                if p_rt != d_rt:
                    c_errors.append(f"runtime mismatch within case: plain={p_rt!r} vs dflash2={d_rt!r}")
                c_device = p_dev or d_dev
                c_runtime = p_rt or d_rt
                acc_raw = d_tel.get("mean_accepted_per_pass")
                if (
                    not isinstance(acc_raw, bool)
                    and isinstance(acc_raw, (int, float))
                    and math.isfinite(float(acc_raw))
                ):
                    mean_acc = float(acc_raw)
                    if mean_acc < args.min_accepted:
                        c_errors.append(
                            f"mean_accepted_per_pass={mean_acc:.3f} < min_accepted={args.min_accepted:.3f}"
                        )
                else:
                    c_errors.append(f"invalid dflash2 mean_accepted_per_pass: {acc_raw!r}")

            if c_device and "plain" in cleaned_texts and "dflash2" in cleaned_texts:
                device_text_entries.setdefault(c_device, []).append(
                    {
                        "label": label,
                        "runtime": c_runtime or label,
                        "plain_text": cleaned_texts["plain"],
                        "dflash2_text": cleaned_texts["dflash2"],
                    }
                )

            for e in c_errors:
                errors.append(f"case[{label}]: {e}")
            case_reports.append(
                {
                    "label": label,
                    "runtime": c_runtime,
                    "device": c_device,
                    "text_identical": text_identical,
                    "mean_accepted_per_pass": mean_acc,
                    "plain_cpu_fallback_ops": loaded_tel.get("plain", {}).get("cpu_fallback_ops"),
                    "dflash2_cpu_fallback_ops": loaded_tel.get("dflash2", {}).get("cpu_fallback_ops"),
                    "errors": c_errors,
                    "passed": len(c_errors) == 0,
                }
            )

    cross_device_reports: list[dict[str, Any]] = []
    for dev_key, entries in sorted(device_text_entries.items()):
        if len(entries) < 2:
            continue
        ref = entries[0]
        mismatches: list[str] = []
        for other in entries[1:]:
            if other["plain_text"] != ref["plain_text"] or other["dflash2_text"] != ref["dflash2_text"]:
                msg = (
                    f"device {dev_key!r} cross-case text mismatch: "
                    f"{ref['label']} ({ref['runtime']}) != {other['label']} ({other['runtime']})"
                )
                mismatches.append(msg)
                errors.append(msg)
        cross_device_reports.append(
            {
                "device": dev_key,
                "cases": [e["label"] for e in entries],
                "runtimes": [e["runtime"] for e in entries],
                "text_equal": len(mismatches) == 0,
                "mismatches": mismatches,
            }
        )

    passed = len(errors) == 0 and checks_executed > 0
    summary: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "min_accepted": float(args.min_accepted),
        "oracle": oracle_report,
        "cases": case_reports,
        "inputs": input_reports,
        "cross_device_checks": cross_device_reports,
        "errors": errors,
        "passed": passed,
    }

    if args.out:
        out_path = Path(args.out).resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(summary, indent=2, allow_nan=False) + "\n"
        tmp_path = out_path.with_name(f"{out_path.name}.{os.getpid()}.tmp")
        tmp_path.write_text(payload, encoding="utf-8", newline="\n")
        os.replace(tmp_path, out_path)

    status = "PARITY PASS" if passed else "PARITY FAIL"
    print(
        f"{status}: oracle={'checked' if oracle_report else 'skipped'} "
        f"cases={len(case_reports)} inputs={len(input_reports)} "
        f"cross_device={len(cross_device_reports)} errors={len(errors)}"
    )
    if oracle_report is not None:
        p_cos = (
            f"{oracle_report['plain_logits_cosine']:.6f}"
            if oracle_report["plain_logits_cosine"] is not None
            else "n/a"
        )
        d_cos = (
            f"{oracle_report['dflash2_logits_cosine']:.6f}"
            if oracle_report["dflash2_logits_cosine"] is not None
            else "n/a"
        )
        print(
            f"  oracle: passed={oracle_report['passed']} plain_tok={oracle_report['plain_tokens_match']} "
            f"dflash2_tok={oracle_report['dflash2_tokens_match']} plain_cos={p_cos} dflash2_cos={d_cos} "
            f"igpu_zero_fb={oracle_report['igpu_zero_fallback']}"
        )
    for crep in case_reports:
        acc_str = (
            f"{crep['mean_accepted_per_pass']:.2f}"
            if crep["mean_accepted_per_pass"] is not None
            else "n/a"
        )
        print(
            f"  case[{crep['label']}]: passed={crep['passed']} device={crep['device']} "
            f"runtime={crep['runtime']} text_eq={crep['text_identical']} accepted={acc_str}"
        )
    for xrep in cross_device_reports:
        print(
            f"  cross_device[{xrep['device']}]: text_equal={xrep['text_equal']} "
            f"cases={xrep['cases']}"
        )
    for err in errors:
        print(f"  ERROR: {err}")

    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
