use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::Path;

use crate::types::ArtifactPaths;

// Downloads missing LFM3 target, DFlash2 drafter, config, and tokenizer artifacts atomically.
pub fn download_hf_artifacts(model_dir: &str) -> Result<ArtifactPaths, String> {
    let dir = Path::new(model_dir);
    fs::create_dir_all(dir)
        .map_err(|err| format!("failed to create model dir '{model_dir}': {err}"))?;

    let specs = [
        (
            "config.json",
            "https://huggingface.co/LiquidAI/LFM3-1.7B/resolve/main/config.json",
        ),
        (
            "tokenizer.json",
            "https://huggingface.co/LiquidAI/LFM3-1.7B/resolve/main/tokenizer.json",
        ),
        (
            "LFM3-1.7B-QAD-Q4_0.gguf",
            "https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/resolve/main/LFM3-1.7B-QAD-Q4_0.gguf",
        ),
        (
            "LFM3-1.7B-DFlash2-Q4_0.gguf",
            "https://huggingface.co/LiquidAI/LFM3-1.7B-DFlash2-GGUF/resolve/main/LFM3-1.7B-DFlash2-Q4_0.gguf",
        ),
    ];

    let hf_token = std::env::var("HF_TOKEN")
        .ok()
        .map(|tok| tok.trim().to_owned())
        .filter(|tok| !tok.is_empty());

    for (filename, url) in specs {
        let dest = dir.join(filename);
        let ready = fs::metadata(&dest)
            .map(|meta| meta.is_file() && meta.len() > 0)
            .unwrap_or(false);
        if ready {
            continue;
        }

        let mut req = ureq::get(url);
        if let Some(token) = hf_token.as_deref() {
            req = req.set("Authorization", &format!("Bearer {token}"));
        }
        let resp = req
            .call()
            .map_err(|err| format!("failed to download '{url}': {err}"))?;
        let expected_len = resp
            .header("Content-Length")
            .and_then(|raw| raw.trim().parse::<u64>().ok());

        let part_path = dir.join(format!("{filename}.part"));
        let write_result = (|| -> Result<u64, String> {
            let file = File::create(&part_path)
                .map_err(|err| format!("failed to create '{}': {err}", part_path.display()))?;
            let mut writer = BufWriter::new(file);
            let mut reader = resp.into_reader();
            let copied = io::copy(&mut reader, &mut writer)
                .map_err(|err| format!("failed streaming '{url}': {err}"))?;
            writer
                .flush()
                .map_err(|err| format!("failed flushing '{}': {err}", part_path.display()))?;
            let inner = writer
                .into_inner()
                .map_err(|err| format!("failed finalizing '{}': {err}", part_path.display()))?;
            inner
                .sync_all()
                .map_err(|err| format!("failed syncing '{}': {err}", part_path.display()))?;
            Ok(copied)
        })();

        let copied = match write_result {
            Ok(bytes) => bytes,
            Err(err) => {
                let _ = fs::remove_file(&part_path);
                return Err(err);
            }
        };

        if copied == 0 || expected_len.is_some_and(|len| copied != len) {
            let _ = fs::remove_file(&part_path);
            return Err(format!(
                "incomplete download for '{filename}': wrote {copied} bytes (expected {expected_len:?})"
            ));
        }

        if dest.exists() {
            fs::remove_file(&dest)
                .map_err(|err| format!("failed removing empty '{}': {err}", dest.display()))?;
        }
        fs::rename(&part_path, &dest).map_err(|err| {
            let _ = fs::remove_file(&part_path);
            format!(
                "failed renaming '{}' to '{}': {err}",
                part_path.display(),
                dest.display()
            )
        })?;
    }

    Ok(ArtifactPaths {
        model_dir: dir.to_string_lossy().into_owned(),
        config_json: dir.join("config.json").to_string_lossy().into_owned(),
        tokenizer_json: dir.join("tokenizer.json").to_string_lossy().into_owned(),
        target_gguf: dir
            .join("LFM3-1.7B-QAD-Q4_0.gguf")
            .to_string_lossy()
            .into_owned(),
        draft_gguf: dir
            .join("LFM3-1.7B-DFlash2-Q4_0.gguf")
            .to_string_lossy()
            .into_owned(),
    })
}
