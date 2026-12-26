// Verifies synchronized telemetry timers, percentile math, speed formatting, JSON export, and iGPU zero-fallback.
use std::fs;
use std::time::{SystemTime, UNIX_EPOCH};

use fire::backend::reset_execution_stats;
use fire::prelude::Device;
use serde_json::Value;

use lfm3_infer::device::detect_available_devices;
use lfm3_infer::telemetry::{
    compute_turn_summary, export_telemetry_json, format_speed_line, record_decode_cycle,
    record_prefill_metrics, start_turn_timer,
};
use lfm3_infer::types::TurnSummary;

#[test]
fn test_telemetry_metrics() {
    let assert_close = |actual: f64, expected: f64, label: &str| {
        assert!(
            actual.is_finite(),
            "{label}: expected finite value near {expected}, got {actual}"
        );
        assert!(
            (actual - expected).abs() <= 1e-6,
            "{label}: actual {actual} differs from expected {expected}"
        );
    };

    let available = detect_available_devices();
    assert!(
        available.iter().any(|dev| dev == "cpu"),
        "detect_available_devices must include cpu, got {available:?}"
    );
    let has_igpu = available.iter().any(|dev| dev == "igpu");

    let expected_decode_tps = 8.0 / 0.110;
    let expected_p95 = 10.0 * 0.35 + 40.0 * 0.65;
    let expected_mean_acc = 5.0 / 3.0;
    let expected_acc_pct = 100.0 * 5.0 / 45.0;

    let mut spec_tel = start_turn_timer(&[Device::Cpu], "rust", "cpu", true)
        .expect("start_turn_timer speculative cpu failed");
    record_prefill_metrics(&mut spec_tel, &[Device::Cpu], 20, 50.0, true)
        .expect("record_prefill_metrics speculative cpu failed");
    record_decode_cycle(&mut spec_tel, &[Device::Cpu], 10.0, 20.0, 30.0, 2, 15, 3)
        .expect("record_decode_cycle speculative 1 failed");
    record_decode_cycle(&mut spec_tel, &[Device::Cpu], 12.0, 28.0, 40.0, 3, 15, 4)
        .expect("record_decode_cycle speculative 2 failed");
    record_decode_cycle(&mut spec_tel, &[Device::Cpu], 10.0, 30.0, 40.0, 0, 15, 1)
        .expect("record_decode_cycle speculative 3 failed");

    let spec_summary = compute_turn_summary(&spec_tel);
    assert_eq!(spec_summary.runtime, "rust");
    assert_eq!(spec_summary.device, "cpu");
    assert!(spec_summary.speculative);
    assert_eq!(spec_summary.prompt_tokens, 20);
    assert_eq!(spec_summary.generated_tokens, 9);
    assert_close(spec_summary.ttft_ms, 50.0, "spec ttft_ms");
    assert_close(
        spec_summary.prefill_tok_per_s,
        400.0,
        "spec prefill_tok_per_s",
    );
    assert_close(spec_summary.decode_ms, 110.0, "spec decode_ms");
    assert_close(
        spec_summary.decode_tok_per_s,
        expected_decode_tps,
        "spec decode_tok_per_s",
    );
    assert_close(spec_summary.p50_ms_per_tok, 10.0, "spec p50_ms_per_tok");
    assert_close(
        spec_summary.p95_ms_per_tok,
        expected_p95,
        "spec p95_ms_per_tok",
    );
    assert_eq!(spec_summary.draft_cycles, 3);
    assert_close(
        spec_summary.mean_accepted_per_pass,
        expected_mean_acc,
        "spec mean_accepted_per_pass",
    );
    assert_close(
        spec_summary.acceptance_pct,
        expected_acc_pct,
        "spec acceptance_pct",
    );
    assert!(spec_summary.peak_device_mb.is_finite() && spec_summary.peak_device_mb >= 0.0);
    assert!(spec_summary.peak_host_mb.is_finite() && spec_summary.peak_host_mb >= 0.0);

    let spec_line = format_speed_line(&spec_summary);
    for expected_piece in [
        "[speed]",
        "mode=dflash2",
        "ttft=50.0ms",
        "prefill=400.0tok/s",
        "decode=72.73tok/s",
        "p50=10.00ms/tok",
        "p95=29.50ms/tok",
        "accepted=1.67/pass (11.1%)",
        "fallbacks=",
        "mem=",
    ] {
        assert!(
            spec_line.contains(expected_piece),
            "speculative speed line missing '{expected_piece}': {spec_line}"
        );
    }
    let expected_spec_mem = format!(
        "mem={:.1}MB/{:.1}MB",
        spec_summary.peak_host_mb, spec_summary.peak_device_mb
    );
    assert!(
        spec_line.ends_with(&expected_spec_mem),
        "speculative speed line missing exact '{expected_spec_mem}': {spec_line}"
    );

    let det_spec_summary = TurnSummary {
        runtime: "rust".to_string(),
        device: "igpu".to_string(),
        speculative: true,
        prompt_tokens: 20,
        generated_tokens: 9,
        ttft_ms: 50.0,
        prefill_tok_per_s: 400.0,
        decode_ms: 110.0,
        decode_tok_per_s: 72.73,
        p50_ms_per_tok: 10.0,
        p95_ms_per_tok: 29.5,
        draft_cycles: 3,
        mean_accepted_per_pass: 1.67,
        acceptance_pct: 11.1,
        cpu_fallback_ops: 0,
        peak_device_mb: 1024.7,
        peak_host_mb: 256.4,
    };
    assert_eq!(
        format_speed_line(&det_spec_summary),
        "[speed] runtime=rust device=igpu mode=dflash2 ttft=50.0ms prefill=400.0tok/s decode=72.73tok/s p50=10.00ms/tok p95=29.50ms/tok accepted=1.67/pass (11.1%) fallbacks=0 mem=256.4MB/1024.7MB"
    );

    let det_plain_summary = TurnSummary {
        speculative: false,
        draft_cycles: 0,
        mean_accepted_per_pass: 0.0,
        acceptance_pct: 0.0,
        ..det_spec_summary.clone()
    };
    assert_eq!(
        format_speed_line(&det_plain_summary),
        "[speed] runtime=rust device=igpu mode=plain ttft=50.0ms prefill=400.0tok/s decode=72.73tok/s p50=10.00ms/tok p95=29.50ms/tok fallbacks=0 mem=256.4MB/1024.7MB"
    );

    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system clock before UNIX_EPOCH")
        .as_nanos();
    let tmp_root = std::env::temp_dir().join(format!(
        "lfm3_infer_telemetry_{}_{nonce}",
        std::process::id()
    ));
    let json_path = tmp_root
        .join("nested")
        .join("dir")
        .join("turn_summary.json");
    let json_path_str = json_path
        .to_str()
        .expect("telemetry json temp path must be valid UTF-8");
    export_telemetry_json(&spec_summary, json_path_str).expect("export_telemetry_json failed");
    assert!(
        json_path.is_file(),
        "exported JSON file missing at {}",
        json_path.display()
    );
    let raw_json = fs::read_to_string(&json_path).expect("failed to read exported JSON");

    export_telemetry_json(&det_plain_summary, json_path_str)
        .expect("export_telemetry_json overwrite failed");
    let overwritten_raw =
        fs::read_to_string(&json_path).expect("failed to read overwritten exported JSON");
    let overwritten: TurnSummary = serde_json::from_str(&overwritten_raw)
        .expect("failed to deserialize overwritten TurnSummary");
    assert!(!overwritten.speculative);
    assert_eq!(overwritten.device, "igpu");
    assert_close(overwritten.peak_host_mb, 256.4, "overwritten peak_host_mb");
    assert_close(
        overwritten.peak_device_mb,
        1024.7,
        "overwritten peak_device_mb",
    );

    let json_dir = json_path
        .parent()
        .expect("exported JSON path must have a parent directory");
    let dir_entries: Vec<String> = fs::read_dir(json_dir)
        .expect("failed to read exported JSON directory")
        .map(|entry| {
            entry
                .expect("failed to read directory entry")
                .file_name()
                .to_string_lossy()
                .into_owned()
        })
        .collect();
    assert!(
        !dir_entries.iter().any(|name| name.ends_with(".tmp")),
        "unexpected .tmp file remaining after export_telemetry_json: {dir_entries:?}"
    );
    assert!(
        dir_entries.len() == 1 && dir_entries[0] == "turn_summary.json",
        "expected only turn_summary.json in export directory, got {dir_entries:?}"
    );

    let nan_summary = TurnSummary {
        ttft_ms: f64::NAN,
        ..det_spec_summary.clone()
    };
    let nan_json_path = tmp_root.join("nan_summary.json");
    let nan_json_path_str = nan_json_path
        .to_str()
        .expect("nan telemetry json temp path must be valid UTF-8");
    assert!(
        export_telemetry_json(&nan_summary, nan_json_path_str).is_err(),
        "export_telemetry_json must reject TurnSummary containing NaN"
    );
    assert!(
        !nan_json_path.exists(),
        "rejected NaN summary must not create output file"
    );

    let inf_summary = TurnSummary {
        decode_tok_per_s: f64::INFINITY,
        ..det_spec_summary
    };
    assert!(
        export_telemetry_json(&inf_summary, nan_json_path_str).is_err(),
        "export_telemetry_json must reject TurnSummary containing INFINITY"
    );

    fs::remove_dir_all(&tmp_root).expect("failed to remove telemetry temp directory");

    let parsed_val: Value =
        serde_json::from_str(&raw_json).expect("exported telemetry is not valid JSON");
    let obj = parsed_val
        .as_object()
        .expect("exported telemetry JSON root must be an object");
    let expected_keys = [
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
    ];
    assert_eq!(
        obj.len(),
        expected_keys.len(),
        "expected 17 TurnSummary JSON keys, got {obj:?}"
    );
    for key in expected_keys {
        assert!(obj.contains_key(key), "exported JSON missing key '{key}'");
    }

    let roundtrip: TurnSummary =
        serde_json::from_str(&raw_json).expect("failed to deserialize TurnSummary from JSON");
    assert_eq!(roundtrip.runtime, spec_summary.runtime);
    assert_eq!(roundtrip.device, spec_summary.device);
    assert_eq!(roundtrip.speculative, spec_summary.speculative);
    assert_eq!(roundtrip.prompt_tokens, spec_summary.prompt_tokens);
    assert_eq!(roundtrip.generated_tokens, spec_summary.generated_tokens);
    assert_close(roundtrip.ttft_ms, spec_summary.ttft_ms, "json ttft_ms");
    assert_close(
        roundtrip.prefill_tok_per_s,
        spec_summary.prefill_tok_per_s,
        "json prefill_tok_per_s",
    );
    assert_close(
        roundtrip.decode_ms,
        spec_summary.decode_ms,
        "json decode_ms",
    );
    assert_close(
        roundtrip.decode_tok_per_s,
        spec_summary.decode_tok_per_s,
        "json decode_tok_per_s",
    );
    assert_close(
        roundtrip.p50_ms_per_tok,
        spec_summary.p50_ms_per_tok,
        "json p50_ms_per_tok",
    );
    assert_close(
        roundtrip.p95_ms_per_tok,
        spec_summary.p95_ms_per_tok,
        "json p95_ms_per_tok",
    );
    assert_eq!(roundtrip.draft_cycles, spec_summary.draft_cycles);
    assert_close(
        roundtrip.mean_accepted_per_pass,
        spec_summary.mean_accepted_per_pass,
        "json mean_accepted_per_pass",
    );
    assert_close(
        roundtrip.acceptance_pct,
        spec_summary.acceptance_pct,
        "json acceptance_pct",
    );
    assert_eq!(roundtrip.cpu_fallback_ops, spec_summary.cpu_fallback_ops);
    assert_close(
        roundtrip.peak_device_mb,
        spec_summary.peak_device_mb,
        "json peak_device_mb",
    );
    assert_close(
        roundtrip.peak_host_mb,
        spec_summary.peak_host_mb,
        "json peak_host_mb",
    );

    let mut plain_tel = start_turn_timer(&[Device::Cpu], "rust", "cpu", false)
        .expect("start_turn_timer plain cpu failed");
    record_prefill_metrics(&mut plain_tel, &[Device::Cpu], 10, 25.0, true)
        .expect("record_prefill_metrics plain cpu failed");
    record_decode_cycle(&mut plain_tel, &[Device::Cpu], 0.0, 12.0, 12.0, 0, 0, 1)
        .expect("record_decode_cycle plain 1 failed");
    record_decode_cycle(&mut plain_tel, &[Device::Cpu], 0.0, 18.0, 18.0, 0, 0, 1)
        .expect("record_decode_cycle plain 2 failed");

    let plain_summary = compute_turn_summary(&plain_tel);
    assert!(!plain_summary.speculative);
    assert_eq!(plain_summary.prompt_tokens, 10);
    assert_eq!(plain_summary.generated_tokens, 3);
    assert_close(plain_summary.ttft_ms, 25.0, "plain ttft_ms");
    assert_close(
        plain_summary.prefill_tok_per_s,
        400.0,
        "plain prefill_tok_per_s",
    );
    assert_close(plain_summary.decode_ms, 30.0, "plain decode_ms");
    assert_close(
        plain_summary.decode_tok_per_s,
        2.0 / 0.030,
        "plain decode_tok_per_s",
    );
    assert_close(plain_summary.p50_ms_per_tok, 15.0, "plain p50_ms_per_tok");
    assert_close(plain_summary.p95_ms_per_tok, 17.7, "plain p95_ms_per_tok");
    assert_eq!(plain_summary.draft_cycles, 0);
    assert_close(
        plain_summary.mean_accepted_per_pass,
        0.0,
        "plain mean_accepted_per_pass",
    );
    assert_close(plain_summary.acceptance_pct, 0.0, "plain acceptance_pct");

    let plain_line = format_speed_line(&plain_summary);
    assert!(
        plain_line.contains("[speed]"),
        "plain speed line missing '[speed]': {plain_line}"
    );
    assert!(
        plain_line.contains("mode=plain"),
        "plain speed line missing 'mode=plain': {plain_line}"
    );
    assert!(
        !plain_line.contains("accepted="),
        "plain speed line must not contain 'accepted=': {plain_line}"
    );
    let expected_plain_mem = format!(
        "mem={:.1}MB/{:.1}MB",
        plain_summary.peak_host_mb, plain_summary.peak_device_mb
    );
    assert!(
        plain_line.ends_with(&expected_plain_mem),
        "plain speed line missing exact '{expected_plain_mem}': {plain_line}"
    );

    let mut no_prefill_emit_tel = start_turn_timer(&[Device::Cpu], "rust", "cpu", false)
        .expect("start_turn_timer no-prefill-emit failed");
    record_prefill_metrics(&mut no_prefill_emit_tel, &[Device::Cpu], 10, 25.0, false)
        .expect("record_prefill_metrics emitted_first_token=false failed");
    record_decode_cycle(
        &mut no_prefill_emit_tel,
        &[Device::Cpu],
        0.0,
        20.0,
        20.0,
        0,
        0,
        1,
    )
    .expect("record_decode_cycle single-token failed");
    let no_prefill_emit_summary = compute_turn_summary(&no_prefill_emit_tel);
    assert_eq!(no_prefill_emit_tel.cycles[0].emitted_tokens, 1);
    assert_eq!(no_prefill_emit_summary.generated_tokens, 1);
    assert_close(
        no_prefill_emit_summary.decode_ms,
        20.0,
        "no_prefill_emit decode_ms",
    );
    assert!(
        no_prefill_emit_summary.decode_tok_per_s > 0.0,
        "expected decode_tok_per_s > 0.0 when emitted_first_token=false"
    );
    assert_close(
        no_prefill_emit_summary.decode_tok_per_s,
        50.0,
        "no_prefill_emit decode_tok_per_s",
    );
    assert_close(
        no_prefill_emit_summary.p50_ms_per_tok,
        20.0,
        "no_prefill_emit p50_ms_per_tok",
    );
    assert_close(
        no_prefill_emit_summary.p95_ms_per_tok,
        20.0,
        "no_prefill_emit p95_ms_per_tok",
    );

    let mut capped_tel = start_turn_timer(&[Device::Cpu], "rust", "cpu", true)
        .expect("start_turn_timer capped failed");
    record_prefill_metrics(&mut capped_tel, &[Device::Cpu], 16, 40.0, true)
        .expect("record_prefill_metrics capped failed");
    record_decode_cycle(&mut capped_tel, &[Device::Cpu], 5.0, 15.0, 20.0, 3, 15, 2)
        .expect("record_decode_cycle capped 1 failed");
    record_decode_cycle(&mut capped_tel, &[Device::Cpu], 10.0, 30.0, 40.0, 0, 15, 1)
        .expect("record_decode_cycle capped 2 failed");
    let capped_summary = compute_turn_summary(&capped_tel);
    assert_eq!(capped_tel.cycles[0].emitted_tokens, 2);
    assert_eq!(capped_summary.generated_tokens, 4);
    assert_close(capped_summary.decode_ms, 60.0, "capped decode_ms");
    assert_close(
        capped_summary.decode_tok_per_s,
        3.0 / 0.060,
        "capped decode_tok_per_s",
    );
    assert_close(capped_summary.p50_ms_per_tok, 10.0, "capped p50_ms_per_tok");
    assert_close(
        capped_summary.p95_ms_per_tok,
        10.0 * 0.1 + 40.0 * 0.9,
        "capped p95_ms_per_tok",
    );

    let mut subnormal_tel = start_turn_timer(&[Device::Cpu], "rust", "cpu", false)
        .expect("start_turn_timer subnormal failed");
    record_prefill_metrics(
        &mut subnormal_tel,
        &[Device::Cpu],
        10,
        f64::MIN_POSITIVE,
        false,
    )
    .expect("record_prefill_metrics subnormal failed");
    record_decode_cycle(
        &mut subnormal_tel,
        &[Device::Cpu],
        0.0,
        f64::from_bits(1),
        f64::from_bits(1),
        0,
        0,
        1,
    )
    .expect("record_decode_cycle subnormal failed");
    let subnormal_summary = compute_turn_summary(&subnormal_tel);
    assert_close(
        subnormal_summary.prefill_tok_per_s,
        0.0,
        "subnormal prefill_tok_per_s",
    );
    assert_close(
        subnormal_summary.decode_tok_per_s,
        0.0,
        "subnormal decode_tok_per_s",
    );

    let empty_tel = start_turn_timer(&[Device::Cpu], "rust", "cpu", true)
        .expect("start_turn_timer empty failed");
    let empty_summary = compute_turn_summary(&empty_tel);
    assert_eq!(empty_summary.prompt_tokens, 0);
    assert_eq!(empty_summary.generated_tokens, 0);
    assert_eq!(empty_summary.draft_cycles, 0);
    assert_close(empty_summary.ttft_ms, 0.0, "empty ttft_ms");
    assert_close(
        empty_summary.prefill_tok_per_s,
        0.0,
        "empty prefill_tok_per_s",
    );
    assert_close(empty_summary.decode_ms, 0.0, "empty decode_ms");
    assert_close(
        empty_summary.decode_tok_per_s,
        0.0,
        "empty decode_tok_per_s",
    );
    assert_close(empty_summary.p50_ms_per_tok, 0.0, "empty p50_ms_per_tok");
    assert_close(empty_summary.p95_ms_per_tok, 0.0, "empty p95_ms_per_tok");
    assert_close(
        empty_summary.mean_accepted_per_pass,
        0.0,
        "empty mean_accepted_per_pass",
    );
    assert_close(empty_summary.acceptance_pct, 0.0, "empty acceptance_pct");

    let mut zero_dur_tel = start_turn_timer(&[Device::Cpu], "rust", "cpu", true)
        .expect("start_turn_timer zero-duration failed");
    record_prefill_metrics(&mut zero_dur_tel, &[Device::Cpu], 10, 0.0, true)
        .expect("record_prefill_metrics zero-duration failed");
    record_decode_cycle(&mut zero_dur_tel, &[Device::Cpu], 0.0, 0.0, 0.0, 0, 0, 1)
        .expect("record_decode_cycle zero-duration failed");
    let zero_dur_summary = compute_turn_summary(&zero_dur_tel);
    assert_close(zero_dur_summary.ttft_ms, 0.0, "zero_dur ttft_ms");
    assert_close(
        zero_dur_summary.prefill_tok_per_s,
        0.0,
        "zero_dur prefill_tok_per_s",
    );
    assert_close(zero_dur_summary.decode_ms, 0.0, "zero_dur decode_ms");
    assert_close(
        zero_dur_summary.decode_tok_per_s,
        0.0,
        "zero_dur decode_tok_per_s",
    );
    assert_close(
        zero_dur_summary.p50_ms_per_tok,
        0.0,
        "zero_dur p50_ms_per_tok",
    );
    assert_close(
        zero_dur_summary.p95_ms_per_tok,
        0.0,
        "zero_dur p95_ms_per_tok",
    );
    assert_close(
        zero_dur_summary.mean_accepted_per_pass,
        0.0,
        "zero_dur mean_accepted_per_pass",
    );
    assert_close(
        zero_dur_summary.acceptance_pct,
        0.0,
        "zero_dur acceptance_pct",
    );

    let mut err_tel = start_turn_timer(&[Device::Cpu], "rust", "cpu", true)
        .expect("start_turn_timer invalid-input failed");
    assert!(
        record_prefill_metrics(&mut err_tel, &[Device::Cpu], 10, -1.0, false).is_err(),
        "negative prefill_ms must return Err"
    );
    assert!(
        record_prefill_metrics(&mut err_tel, &[Device::Cpu], 10, f64::NAN, false).is_err(),
        "NaN prefill_ms must return Err"
    );
    assert!(
        record_decode_cycle(&mut err_tel, &[Device::Cpu], 0.0, 0.0, -1.0, 0, 0, 1).is_err(),
        "negative total_ms must return Err"
    );
    assert!(
        record_decode_cycle(&mut err_tel, &[Device::Cpu], 0.0, 0.0, f64::NAN, 0, 0, 1).is_err(),
        "NaN total_ms must return Err"
    );
    assert!(
        export_telemetry_json(&spec_summary, "").is_err(),
        "empty JSON export path must return Err"
    );

    if has_igpu {
        reset_execution_stats();
        let mut igpu_tel = start_turn_timer(&[Device::Igpu], "rust", "igpu", true)
            .expect("start_turn_timer igpu failed");
        record_prefill_metrics(&mut igpu_tel, &[Device::Igpu], 20, 50.0, true)
            .expect("record_prefill_metrics igpu failed");
        record_decode_cycle(&mut igpu_tel, &[Device::Igpu], 10.0, 20.0, 30.0, 2, 15, 3)
            .expect("record_decode_cycle igpu 1 failed");
        record_decode_cycle(&mut igpu_tel, &[Device::Igpu], 12.0, 28.0, 40.0, 3, 15, 4)
            .expect("record_decode_cycle igpu 2 failed");
        record_decode_cycle(&mut igpu_tel, &[Device::Igpu], 10.0, 30.0, 40.0, 0, 15, 1)
            .expect("record_decode_cycle igpu 3 failed");

        let igpu_summary = compute_turn_summary(&igpu_tel);
        assert_eq!(igpu_summary.device, "igpu");
        assert_eq!(
            igpu_summary.cpu_fallback_ops, 0,
            "expected zero cpu_fallback_ops on igpu telemetry turn, got {}",
            igpu_summary.cpu_fallback_ops
        );
        assert_close(igpu_summary.ttft_ms, 50.0, "igpu ttft_ms");
        assert_close(
            igpu_summary.prefill_tok_per_s,
            400.0,
            "igpu prefill_tok_per_s",
        );
        assert_eq!(igpu_summary.generated_tokens, 9);
        assert_close(igpu_summary.decode_ms, 110.0, "igpu decode_ms");
        assert_close(
            igpu_summary.decode_tok_per_s,
            expected_decode_tps,
            "igpu decode_tok_per_s",
        );
        assert_close(igpu_summary.p50_ms_per_tok, 10.0, "igpu p50_ms_per_tok");
        assert_close(
            igpu_summary.p95_ms_per_tok,
            expected_p95,
            "igpu p95_ms_per_tok",
        );
        assert_eq!(igpu_summary.draft_cycles, 3);
        assert_close(
            igpu_summary.mean_accepted_per_pass,
            expected_mean_acc,
            "igpu mean_accepted_per_pass",
        );
        assert_close(
            igpu_summary.acceptance_pct,
            expected_acc_pct,
            "igpu acceptance_pct",
        );
        assert!(igpu_summary.peak_device_mb.is_finite() && igpu_summary.peak_device_mb >= 0.0);
        assert!(igpu_summary.peak_host_mb.is_finite() && igpu_summary.peak_host_mb >= 0.0);

        let igpu_line = format_speed_line(&igpu_summary);
        assert!(
            igpu_line.contains("fallbacks=0"),
            "igpu speed line missing 'fallbacks=0': {igpu_line}"
        );
        let expected_igpu_mem = format!(
            "mem={:.1}MB/{:.1}MB",
            igpu_summary.peak_host_mb, igpu_summary.peak_device_mb
        );
        assert!(
            igpu_line.ends_with(&expected_igpu_mem),
            "igpu speed line missing exact '{expected_igpu_mem}': {igpu_line}"
        );
    }
}
