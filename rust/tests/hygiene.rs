use std::fs;
use std::path::Path;
use std::process::Command;

// Enforces repository hygiene via Python checker and Cargo manifest verification.
#[test]
fn enforce_repository_hygiene() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let cargo_toml_path = manifest_dir.join("Cargo.toml");
    let cargo_toml = fs::read_to_string(&cargo_toml_path)
        .unwrap_or_else(|err| panic!("failed to read {}: {err}", cargo_toml_path.display()));
    assert!(
        cargo_toml.contains(r#"fire-ai = "0.2.0-beta.6""#),
        "Cargo.toml must pin fire-ai = \"0.2.0-beta.6\""
    );
    let forbidden = ["torch", "candle", "burn", "ort", "llama_cpp"];
    for line in cargo_toml.lines() {
        let code = line.split('#').next().unwrap_or("").trim();
        if code.is_empty() || code.starts_with('[') {
            continue;
        }
        let normalized = code.to_ascii_lowercase().replace('-', "_");
        for token in normalized.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_')) {
            if token.is_empty() {
                continue;
            }
            for crate_name in forbidden {
                assert!(
                    token != crate_name && !token.starts_with(&format!("{crate_name}_")),
                    "Cargo.toml contains forbidden dependency token '{token}'"
                );
            }
        }
    }
    let script_path = manifest_dir
        .join("..")
        .join("scripts")
        .join("check_hygiene.py");
    let output = Command::new("python")
        .arg(&script_path)
        .output()
        .or_else(|_| Command::new("python3").arg(&script_path).output())
        .unwrap_or_else(|err| panic!("failed to run {}: {err}", script_path.display()));
    assert!(
        output.status.success(),
        "check_hygiene.py failed with status {:?}\nstdout:\n{}\nstderr:\n{}",
        output.status.code(),
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}
