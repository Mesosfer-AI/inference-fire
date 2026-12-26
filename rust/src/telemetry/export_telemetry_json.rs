use std::fs::{self, File};
use std::io::{ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::types::TurnSummary;

static TEMP_FILE_NONCE: AtomicU64 = AtomicU64::new(0);

// Serializes a turn summary as pretty JSON and writes it atomically to disk.
pub fn export_telemetry_json(summary: &TurnSummary, path: &str) -> Result<(), String> {
    let trimmed = path.trim();
    if trimmed.is_empty() {
        return Err("export_telemetry_json: output path cannot be empty".to_string());
    }
    let float_fields = [
        ("ttft_ms", summary.ttft_ms),
        ("prefill_tok_per_s", summary.prefill_tok_per_s),
        ("decode_ms", summary.decode_ms),
        ("decode_tok_per_s", summary.decode_tok_per_s),
        ("p50_ms_per_tok", summary.p50_ms_per_tok),
        ("p95_ms_per_tok", summary.p95_ms_per_tok),
        ("mean_accepted_per_pass", summary.mean_accepted_per_pass),
        ("acceptance_pct", summary.acceptance_pct),
        ("peak_device_mb", summary.peak_device_mb),
        ("peak_host_mb", summary.peak_host_mb),
    ];
    for (field, value) in float_fields {
        if !value.is_finite() {
            return Err(format!(
                "export_telemetry_json: field '{field}' must be finite, got {value}"
            ));
        }
    }
    let dest = Path::new(trimmed);
    if let Some(parent) = dest.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent).map_err(|err| {
            format!(
                "export_telemetry_json: failed to create parent directory '{}': {err}",
                parent.display()
            )
        })?;
    }

    let mut payload = serde_json::to_string_pretty(summary)
        .map_err(|err| format!("export_telemetry_json: failed to serialize telemetry: {err}"))?;
    payload.push('\n');

    let pid = std::process::id();
    let nonce = TEMP_FILE_NONCE.fetch_add(1, Ordering::Relaxed);
    let temp_path = PathBuf::from(format!("{trimmed}.{pid}.{nonce}.tmp"));
    let write_result = File::create(&temp_path)
        .map_err(|err| {
            format!(
                "export_telemetry_json: failed to create temp file '{}': {err}",
                temp_path.display()
            )
        })
        .and_then(|mut file| {
            file.write_all(payload.as_bytes()).map_err(|err| {
                format!(
                    "export_telemetry_json: failed to write temp file '{}': {err}",
                    temp_path.display()
                )
            })?;
            file.sync_all().map_err(|err| {
                format!(
                    "export_telemetry_json: failed to sync temp file '{}': {err}",
                    temp_path.display()
                )
            })
        });

    if let Err(err) = write_result {
        let _ = fs::remove_file(&temp_path);
        return Err(err);
    }

    if let Err(rename_err) = fs::rename(&temp_path, dest) {
        let retry_after_remove = matches!(
            rename_err.kind(),
            ErrorKind::AlreadyExists | ErrorKind::PermissionDenied
        );
        if retry_after_remove && dest.exists() {
            if let Err(remove_err) = fs::remove_file(dest) {
                let _ = fs::remove_file(&temp_path);
                return Err(format!(
                    "export_telemetry_json: failed to replace existing '{}': {remove_err}",
                    dest.display()
                ));
            }
            if let Err(retry_err) = fs::rename(&temp_path, dest) {
                let _ = fs::remove_file(&temp_path);
                return Err(format!(
                    "export_telemetry_json: failed to rename '{}' to '{}': {retry_err}",
                    temp_path.display(),
                    dest.display()
                ));
            }
        } else {
            let _ = fs::remove_file(&temp_path);
            return Err(format!(
                "export_telemetry_json: failed to rename '{}' to '{}': {rename_err}",
                temp_path.display(),
                dest.display()
            ));
        }
    }

    Ok(())
}
