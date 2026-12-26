# Verify synchronized telemetry timers, percentile math, speed formatting, JSON export, and iGPU zero-fallback.
from __future__ import annotations

import dataclasses
import json
import math
import shutil
import tempfile
from pathlib import Path

import fire

from lfm3_infer.device import detect_available_devices
from lfm3_infer.telemetry import (
    compute_turn_summary,
    export_telemetry_json,
    format_speed_line,
    record_decode_cycle,
    record_prefill_metrics,
    start_turn_timer,
)
from lfm3_infer.types.telemetry_types import TurnSummary


def test_telemetry_metrics() -> None:
    available = detect_available_devices()
    assert "cpu" in available, f"detect_available_devices must include cpu, got {available!r}"
    has_igpu = "igpu" in available

    spec_tel = start_turn_timer(["cpu"], "python", "cpu", True)
    record_prefill_metrics(spec_tel, ["cpu"], 20, 50.0, True)
    record_decode_cycle(spec_tel, ["cpu"], 10.0, 20.0, 30.0, 2, 15, 3)
    record_decode_cycle(spec_tel, ["cpu"], 12.0, 28.0, 40.0, 3, 15, 4)
    record_decode_cycle(spec_tel, ["cpu"], 10.0, 30.0, 40.0, 0, 15, 1)

    spec_summary = compute_turn_summary(spec_tel)
    assert spec_summary.runtime == "python"
    assert spec_summary.device == "cpu"
    assert spec_summary.speculative is True
    assert spec_summary.prompt_tokens == 20
    assert spec_summary.generated_tokens == 9
    assert math.isfinite(spec_summary.ttft_ms) and abs(spec_summary.ttft_ms - 50.0) <= 1e-6
    assert (
        math.isfinite(spec_summary.prefill_tok_per_s)
        and abs(spec_summary.prefill_tok_per_s - 400.0) <= 1e-6
    )
    assert math.isfinite(spec_summary.decode_ms) and abs(spec_summary.decode_ms - 110.0) <= 1e-6
    assert (
        math.isfinite(spec_summary.decode_tok_per_s)
        and abs(spec_summary.decode_tok_per_s - (8.0 / 0.110)) <= 1e-6
    )
    assert (
        math.isfinite(spec_summary.p50_ms_per_tok)
        and abs(spec_summary.p50_ms_per_tok - 10.0) <= 1e-6
    )
    expected_p95 = 10.0 * 0.35 + 40.0 * 0.65
    assert (
        math.isfinite(spec_summary.p95_ms_per_tok)
        and abs(spec_summary.p95_ms_per_tok - expected_p95) <= 1e-6
    )
    assert spec_summary.draft_cycles == 3
    assert (
        math.isfinite(spec_summary.mean_accepted_per_pass)
        and abs(spec_summary.mean_accepted_per_pass - (5.0 / 3.0)) <= 1e-6
    )
    assert (
        math.isfinite(spec_summary.acceptance_pct)
        and abs(spec_summary.acceptance_pct - (100.0 * 5.0 / 45.0)) <= 1e-6
    )
    assert math.isfinite(spec_summary.peak_device_mb) and spec_summary.peak_device_mb >= 0.0
    assert math.isfinite(spec_summary.peak_host_mb) and spec_summary.peak_host_mb >= 0.0

    spec_line = format_speed_line(spec_summary)
    expected_spec_mem = (
        f"mem={spec_summary.peak_host_mb:.1f}MB/{spec_summary.peak_device_mb:.1f}MB"
    )
    for expected_piece in (
        "[speed]",
        "mode=dflash2",
        "ttft=50.0ms",
        "prefill=400.0tok/s",
        "decode=72.73tok/s",
        "p50=10.00ms/tok",
        "p95=29.50ms/tok",
        "accepted=1.67/pass (11.1%)",
        f"fallbacks={spec_summary.cpu_fallback_ops}",
        expected_spec_mem,
    ):
        assert expected_piece in spec_line, (
            f"speculative speed line missing {expected_piece!r}: {spec_line!r}"
        )

    det_spec_summary = TurnSummary(
        runtime="python",
        device="igpu",
        speculative=True,
        prompt_tokens=20,
        generated_tokens=9,
        ttft_ms=50.0,
        prefill_tok_per_s=400.0,
        decode_ms=110.0,
        decode_tok_per_s=72.73,
        p50_ms_per_tok=10.0,
        p95_ms_per_tok=29.5,
        draft_cycles=3,
        mean_accepted_per_pass=1.67,
        acceptance_pct=11.1,
        cpu_fallback_ops=0,
        peak_device_mb=1024.7,
        peak_host_mb=256.4,
    )
    expected_det_spec_line = (
        "[speed] runtime=python device=igpu mode=dflash2 "
        "ttft=50.0ms prefill=400.0tok/s decode=72.73tok/s "
        "p50=10.00ms/tok p95=29.50ms/tok accepted=1.67/pass (11.1%) "
        "fallbacks=0 mem=256.4MB/1024.7MB"
    )
    det_spec_line = format_speed_line(det_spec_summary)
    assert det_spec_line == expected_det_spec_line, (
        f"deterministic speculative speed line mismatch: {det_spec_line!r} != {expected_det_spec_line!r}"
    )

    det_plain_summary = TurnSummary(
        runtime="python",
        device="igpu",
        speculative=False,
        prompt_tokens=10,
        generated_tokens=3,
        ttft_ms=25.0,
        prefill_tok_per_s=400.0,
        decode_ms=30.0,
        decode_tok_per_s=66.67,
        p50_ms_per_tok=15.0,
        p95_ms_per_tok=17.7,
        draft_cycles=0,
        mean_accepted_per_pass=0.0,
        acceptance_pct=0.0,
        cpu_fallback_ops=2,
        peak_device_mb=1024.7,
        peak_host_mb=256.4,
    )
    expected_det_plain_line = (
        "[speed] runtime=python device=igpu mode=plain "
        "ttft=25.0ms prefill=400.0tok/s decode=66.67tok/s "
        "p50=15.00ms/tok p95=17.70ms/tok fallbacks=2 mem=256.4MB/1024.7MB"
    )
    det_plain_line = format_speed_line(det_plain_summary)
    assert det_plain_line == expected_det_plain_line, (
        f"deterministic plain speed line mismatch: {det_plain_line!r} != {expected_det_plain_line!r}"
    )

    tmp_root = Path(tempfile.mkdtemp(prefix="lfm3_telemetry_"))
    try:
        json_path = tmp_root / "nested" / "dir" / "turn_summary.json"
        export_telemetry_json(spec_summary, str(json_path))
        assert json_path.is_file(), f"exported JSON file missing at {json_path}"
        assert not list(json_path.parent.glob("*.tmp")), (
            f"leftover temp files after initial export: {list(json_path.parent.iterdir())!r}"
        )
        parsed = json.loads(json_path.read_text(encoding="utf-8"))

        export_telemetry_json(det_plain_summary, str(json_path))
        assert json_path.is_file(), f"overwritten JSON file missing at {json_path}"
        remaining_names = sorted(p.name for p in json_path.parent.iterdir())
        assert remaining_names == [json_path.name], (
            f"unexpected files left after JSON overwrite: {remaining_names!r}"
        )
        overwritten = json.loads(json_path.read_text(encoding="utf-8"))
        assert overwritten["speculative"] is False
        assert overwritten["prompt_tokens"] == 10
        assert overwritten["cpu_fallback_ops"] == 2
        assert abs(float(overwritten["peak_host_mb"]) - 256.4) <= 1e-6
        assert abs(float(overwritten["peak_device_mb"]) - 1024.7) <= 1e-6

        nan_summary = dataclasses.replace(det_spec_summary, ttft_ms=float("nan"))
        nan_path = tmp_root / "nested" / "dir" / "nan_summary.json"
        nan_raised = False
        try:
            export_telemetry_json(nan_summary, str(nan_path))
        except ValueError:
            nan_raised = True
        assert nan_raised, "expected ValueError when exporting TurnSummary containing NaN"
        assert not nan_path.exists(), f"NaN export must not create target file {nan_path}"
        assert not list(nan_path.parent.glob("*.tmp")), (
            f"leftover temp files after failed NaN export: {list(nan_path.parent.iterdir())!r}"
        )
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)

    expected_keys = (
        "runtime",
        "device",
        "speculative",
        "prompt_tokens",
        "generated_tokens",
        "ttft_ms",
        "prefill_tok_per_s",
        "decode_ms",
        "decode_tok_per_s",
        "p50_ms_per_tok",
        "p95_ms_per_tok",
        "draft_cycles",
        "mean_accepted_per_pass",
        "acceptance_pct",
        "cpu_fallback_ops",
        "peak_device_mb",
        "peak_host_mb",
    )
    assert isinstance(parsed, dict)
    assert len(parsed) == len(expected_keys), f"expected 17 JSON keys, got {list(parsed.keys())!r}"
    for key in expected_keys:
        assert key in parsed, f"exported JSON missing key {key!r}"

    assert parsed["runtime"] == spec_summary.runtime
    assert parsed["device"] == spec_summary.device
    assert parsed["speculative"] is spec_summary.speculative
    assert parsed["prompt_tokens"] == spec_summary.prompt_tokens
    assert parsed["generated_tokens"] == spec_summary.generated_tokens
    assert parsed["draft_cycles"] == spec_summary.draft_cycles
    assert parsed["cpu_fallback_ops"] == spec_summary.cpu_fallback_ops
    for float_key in (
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
    ):
        expected_val = float(getattr(spec_summary, float_key))
        actual_val = float(parsed[float_key])
        assert math.isfinite(actual_val) and abs(actual_val - expected_val) <= 1e-6, (
            f"JSON round-trip mismatch for {float_key}: {actual_val} vs {expected_val}"
        )

    plain_tel = start_turn_timer(["cpu"], "python", "cpu", False)
    record_prefill_metrics(plain_tel, ["cpu"], 10, 25.0, True)
    record_decode_cycle(plain_tel, ["cpu"], 0.0, 12.0, 12.0, 0, 0, 1)
    record_decode_cycle(plain_tel, ["cpu"], 0.0, 18.0, 18.0, 0, 0, 1)

    plain_summary = compute_turn_summary(plain_tel)
    assert plain_summary.speculative is False
    assert plain_summary.prompt_tokens == 10
    assert plain_summary.generated_tokens == 3
    assert math.isfinite(plain_summary.ttft_ms) and abs(plain_summary.ttft_ms - 25.0) <= 1e-6
    assert (
        math.isfinite(plain_summary.prefill_tok_per_s)
        and abs(plain_summary.prefill_tok_per_s - 400.0) <= 1e-6
    )
    assert math.isfinite(plain_summary.decode_ms) and abs(plain_summary.decode_ms - 30.0) <= 1e-6
    assert (
        math.isfinite(plain_summary.decode_tok_per_s)
        and abs(plain_summary.decode_tok_per_s - (2.0 / 0.030)) <= 1e-6
    )
    assert (
        math.isfinite(plain_summary.p50_ms_per_tok)
        and abs(plain_summary.p50_ms_per_tok - 15.0) <= 1e-6
    )
    assert (
        math.isfinite(plain_summary.p95_ms_per_tok)
        and abs(plain_summary.p95_ms_per_tok - 17.7) <= 1e-6
    )
    assert plain_summary.draft_cycles == 0
    assert plain_summary.mean_accepted_per_pass == 0.0
    assert plain_summary.acceptance_pct == 0.0

    plain_line = format_speed_line(plain_summary)
    expected_plain_mem = (
        f"mem={plain_summary.peak_host_mb:.1f}MB/{plain_summary.peak_device_mb:.1f}MB"
    )
    assert "[speed]" in plain_line, f"plain speed line missing '[speed]': {plain_line!r}"
    assert "mode=plain" in plain_line, f"plain speed line missing 'mode=plain': {plain_line!r}"
    assert expected_plain_mem in plain_line, (
        f"plain speed line missing exact {expected_plain_mem!r}: {plain_line!r}"
    )
    assert "accepted=" not in plain_line, (
        f"plain speed line must not contain 'accepted=': {plain_line!r}"
    )

    no_first_tel = start_turn_timer(["cpu"], "python", "cpu", True)
    record_prefill_metrics(no_first_tel, ["cpu"], 16, 40.0, False)
    record_decode_cycle(no_first_tel, ["cpu"], 5.0, 15.0, 20.0, 0, 15, 1)
    no_first_summary = compute_turn_summary(no_first_tel)
    assert no_first_summary.generated_tokens == 1
    assert (
        math.isfinite(no_first_summary.decode_tok_per_s)
        and no_first_summary.decode_tok_per_s > 0.0
        and abs(no_first_summary.decode_tok_per_s - 50.0) <= 1e-6
    ), f"expected exact decode_tok_per_s=50.0, got {no_first_summary.decode_tok_per_s}"
    assert abs(no_first_summary.p50_ms_per_tok - 20.0) <= 1e-6
    assert abs(no_first_summary.p95_ms_per_tok - 20.0) <= 1e-6

    capped_tel = start_turn_timer(["cpu"], "python", "cpu", True)
    record_prefill_metrics(capped_tel, ["cpu"], 12, 20.0, True)
    record_decode_cycle(capped_tel, ["cpu"], 4.0, 16.0, 20.0, 3, 15, 2)
    record_decode_cycle(capped_tel, ["cpu"], 10.0, 30.0, 40.0, 0, 15, 1)
    assert capped_tel.cycles[0].emitted_tokens == 2
    assert capped_tel.cycles[1].emitted_tokens == 1
    capped_summary = compute_turn_summary(capped_tel)
    assert capped_summary.generated_tokens == 4
    assert abs(capped_summary.decode_tok_per_s - 50.0) <= 1e-6
    assert abs(capped_summary.p50_ms_per_tok - 10.0) <= 1e-6, (
        f"capped cycle p50 expected 10.0, got {capped_summary.p50_ms_per_tok}"
    )
    assert abs(capped_summary.p95_ms_per_tok - 37.0) <= 1e-6, (
        f"capped cycle p95 expected 37.0, got {capped_summary.p95_ms_per_tok}"
    )

    subnormal_tel = start_turn_timer(["cpu"], "python", "cpu", True)
    record_prefill_metrics(subnormal_tel, ["cpu"], 10, 1e-320, True)
    record_decode_cycle(subnormal_tel, ["cpu"], 0.0, 0.0, 1e-307, 0, 0, 1)
    record_decode_cycle(subnormal_tel, ["cpu"], 0.0, 0.0, 0.0, 0, 0, 0)
    subnormal_summary = compute_turn_summary(subnormal_tel)
    assert math.isfinite(subnormal_summary.prefill_tok_per_s)
    assert subnormal_summary.prefill_tok_per_s == 0.0
    assert math.isfinite(subnormal_summary.decode_tok_per_s)
    assert subnormal_summary.decode_tok_per_s == 0.0
    assert math.isfinite(subnormal_summary.p50_ms_per_tok)
    assert math.isfinite(subnormal_summary.p95_ms_per_tok)

    empty_tel = start_turn_timer(["cpu"], "python", "cpu", True)
    empty_summary = compute_turn_summary(empty_tel)
    assert empty_summary.prompt_tokens == 0
    assert empty_summary.generated_tokens == 0
    assert empty_summary.draft_cycles == 0
    for zero_field in (
        "ttft_ms",
        "prefill_tok_per_s",
        "decode_ms",
        "decode_tok_per_s",
        "p50_ms_per_tok",
        "p95_ms_per_tok",
        "mean_accepted_per_pass",
        "acceptance_pct",
    ):
        val = float(getattr(empty_summary, zero_field))
        assert math.isfinite(val) and val == 0.0, f"empty {zero_field} expected 0.0, got {val}"

    zero_dur_tel = start_turn_timer(["cpu"], "python", "cpu", True)
    record_prefill_metrics(zero_dur_tel, ["cpu"], 10, 0.0, True)
    record_decode_cycle(zero_dur_tel, ["cpu"], 0.0, 0.0, 0.0, 0, 0, 1)
    zero_dur_summary = compute_turn_summary(zero_dur_tel)
    for zero_field in (
        "ttft_ms",
        "prefill_tok_per_s",
        "decode_ms",
        "decode_tok_per_s",
        "p50_ms_per_tok",
        "p95_ms_per_tok",
        "mean_accepted_per_pass",
        "acceptance_pct",
    ):
        val = float(getattr(zero_dur_summary, zero_field))
        assert math.isfinite(val) and val == 0.0, f"zero_dur {zero_field} expected 0.0, got {val}"

    err_tel = start_turn_timer(["cpu"], "python", "cpu", True)
    for bad_ms in (-1.0, float("nan")):
        prefill_raised = False
        try:
            record_prefill_metrics(err_tel, ["cpu"], 10, bad_ms, False)
        except ValueError:
            prefill_raised = True
        assert prefill_raised, f"expected ValueError for prefill_ms={bad_ms!r}"

        decode_raised = False
        try:
            record_decode_cycle(err_tel, ["cpu"], 0.0, 0.0, bad_ms, 0, 0, 1)
        except ValueError:
            decode_raised = True
        assert decode_raised, f"expected ValueError for total_ms={bad_ms!r}"

    empty_path_raised = False
    try:
        export_telemetry_json(spec_summary, "")
    except ValueError:
        empty_path_raised = True
    assert empty_path_raised, "expected ValueError for empty JSON export path"

    for bad_devices in ("cpu", b"cpu"):
        start_str_raised = False
        try:
            start_turn_timer(bad_devices, "python", "cpu", True)
        except ValueError:
            start_str_raised = True
        assert start_str_raised, f"expected ValueError for start_turn_timer devices={bad_devices!r}"

        prefill_str_raised = False
        try:
            record_prefill_metrics(err_tel, bad_devices, 10, 5.0, False)
        except ValueError:
            prefill_str_raised = True
        assert prefill_str_raised, (
            f"expected ValueError for record_prefill_metrics devices={bad_devices!r}"
        )

        decode_str_raised = False
        try:
            record_decode_cycle(err_tel, bad_devices, 0.0, 1.0, 1.0, 0, 0, 1)
        except ValueError:
            decode_str_raised = True
        assert decode_str_raised, (
            f"expected ValueError for record_decode_cycle devices={bad_devices!r}"
        )

    if has_igpu:
        fire.reset_execution_stats()
        igpu_tel = start_turn_timer(["igpu"], "python", "igpu", True)
        record_prefill_metrics(igpu_tel, ["igpu"], 20, 50.0, True)
        record_decode_cycle(igpu_tel, ["igpu"], 10.0, 20.0, 30.0, 2, 15, 3)
        record_decode_cycle(igpu_tel, ["igpu"], 12.0, 28.0, 40.0, 3, 15, 4)
        record_decode_cycle(igpu_tel, ["igpu"], 10.0, 30.0, 40.0, 0, 15, 1)

        igpu_summary = compute_turn_summary(igpu_tel)
        assert igpu_summary.device == "igpu"
        assert igpu_summary.cpu_fallback_ops == 0, (
            f"expected zero cpu_fallback_ops on igpu telemetry turn, "
            f"got {igpu_summary.cpu_fallback_ops}"
        )
        assert math.isfinite(igpu_summary.ttft_ms) and abs(igpu_summary.ttft_ms - 50.0) <= 1e-6
        assert (
            math.isfinite(igpu_summary.prefill_tok_per_s)
            and abs(igpu_summary.prefill_tok_per_s - 400.0) <= 1e-6
        )
        assert igpu_summary.generated_tokens == 9
        assert math.isfinite(igpu_summary.decode_ms) and abs(igpu_summary.decode_ms - 110.0) <= 1e-6
        assert (
            math.isfinite(igpu_summary.decode_tok_per_s)
            and abs(igpu_summary.decode_tok_per_s - (8.0 / 0.110)) <= 1e-6
        )
        assert (
            math.isfinite(igpu_summary.p50_ms_per_tok)
            and abs(igpu_summary.p50_ms_per_tok - 10.0) <= 1e-6
        )
        assert (
            math.isfinite(igpu_summary.p95_ms_per_tok)
            and abs(igpu_summary.p95_ms_per_tok - expected_p95) <= 1e-6
        )
        assert igpu_summary.draft_cycles == 3
        assert (
            math.isfinite(igpu_summary.mean_accepted_per_pass)
            and abs(igpu_summary.mean_accepted_per_pass - (5.0 / 3.0)) <= 1e-6
        )
        assert (
            math.isfinite(igpu_summary.acceptance_pct)
            and abs(igpu_summary.acceptance_pct - (100.0 * 5.0 / 45.0)) <= 1e-6
        )
        assert math.isfinite(igpu_summary.peak_device_mb) and igpu_summary.peak_device_mb >= 0.0
        assert math.isfinite(igpu_summary.peak_host_mb) and igpu_summary.peak_host_mb >= 0.0

        igpu_line = format_speed_line(igpu_summary)
        assert "fallbacks=0" in igpu_line, (
            f"igpu speed line missing 'fallbacks=0': {igpu_line!r}"
        )
