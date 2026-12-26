use crate::types::CliArgs;

// Parses and validates command-line arguments into a typed CliArgs configuration.
pub fn parse_cli_args(args: &[String]) -> Result<CliArgs, String> {
    let usage = "Usage: lfm3-infer [OPTIONS]\n\
\n\
Options:\n\
  --model-dir <DIR>       Model artifacts directory (default: models)\n\
  --device <SPEC>         Device spec: auto, cpu, igpu, cuda:0, cuda:all, rocm:all, or comma list (default: auto)\n\
  --plain                 Disable DFlash2 speculative decoding\n\
  --prompt <TEXT>         Run a single non-interactive prompt and exit\n\
  --max-tokens <N>        Maximum generated tokens per turn, > 0 (default: 512)\n\
  --temp <F>              Sampling temperature, >= 0.0 (alias: --temperature, default: 0.0)\n\
  --top-k <K>             Top-k sampling cutoff, 0 disables (default: 0)\n\
  --repeat-penalty <F>    Repetition penalty, > 0.0 (default: 1.0)\n\
  --think                 Enable <think> reasoning mode\n\
  --no-think              Disable <think> reasoning mode (default)\n\
  --tp-size <N>           Tensor-parallel degree, >= 1 (default: 1)\n\
  --telemetry-out <PATH>  Export turn telemetry JSON to PATH\n\
  --seed <N>              Deterministic sampling seed (default: 42)\n\
  -h, --help              Show this help message";

    let mut parsed = CliArgs {
        model_dir: "models".to_string(),
        device: "auto".to_string(),
        plain: false,
        prompt: None,
        max_tokens: 512,
        temperature: 0.0,
        top_k: 0,
        repeat_penalty: 1.0,
        enable_thinking: false,
        tp_size: 1,
        telemetry_out: None,
        seed: 42,
    };

    let take_val =
        |flag_name: &str, inline: Option<&str>, idx: &mut usize| -> Result<String, String> {
            if let Some(val) = inline {
                return Ok(val.to_string());
            }
            *idx += 1;
            args.get(*idx)
                .cloned()
                .ok_or_else(|| format!("missing value for {flag_name}"))
        };

    let mut i = 0usize;
    while i < args.len() {
        let raw = args[i].as_str();
        let (flag, inline_val) = if raw.starts_with("--") {
            match raw.split_once('=') {
                Some((key, val)) => (key, Some(val)),
                None => (raw, None),
            }
        } else {
            (raw, None)
        };

        match flag {
            "-h" | "--help" => {
                if inline_val.is_some() {
                    return Err(format!("flag '{flag}' does not take a value"));
                }
                return Err(format!("HELP:{usage}"));
            }
            "--model-dir" => {
                let raw_val = take_val(flag, inline_val, &mut i)?;
                let trimmed = raw_val.trim();
                if trimmed.is_empty() {
                    return Err("--model-dir requires a non-empty directory".to_string());
                }
                parsed.model_dir = trimmed.to_string();
            }
            "--device" => {
                let raw_val = take_val(flag, inline_val, &mut i)?;
                let trimmed = raw_val.trim();
                if trimmed.is_empty() {
                    return Err("--device requires a non-empty device spec".to_string());
                }
                parsed.device = trimmed.to_string();
            }
            "--plain" => {
                if inline_val.is_some() {
                    return Err("flag '--plain' does not take a value".to_string());
                }
                parsed.plain = true;
            }
            "--prompt" => {
                let raw_val = take_val(flag, inline_val, &mut i)?;
                parsed.prompt = Some(raw_val);
            }
            "--max-tokens" => {
                let raw_val = take_val(flag, inline_val, &mut i)?;
                let val = raw_val
                    .parse::<usize>()
                    .map_err(|_| format!("invalid integer for --max-tokens: '{raw_val}'"))?;
                if val == 0 {
                    return Err("--max-tokens must be > 0".to_string());
                }
                parsed.max_tokens = val;
            }
            "--temp" | "--temperature" => {
                let raw_val = take_val(flag, inline_val, &mut i)?;
                let val = raw_val
                    .parse::<f32>()
                    .map_err(|_| format!("invalid float for {flag}: '{raw_val}'"))?;
                if !val.is_finite() || val < 0.0 {
                    return Err(format!("{flag} must be finite and >= 0.0, got '{raw_val}'"));
                }
                parsed.temperature = val;
            }
            "--top-k" => {
                let raw_val = take_val(flag, inline_val, &mut i)?;
                let val = raw_val
                    .parse::<usize>()
                    .map_err(|_| format!("invalid integer for --top-k: '{raw_val}'"))?;
                parsed.top_k = val;
            }
            "--repeat-penalty" => {
                let raw_val = take_val(flag, inline_val, &mut i)?;
                let val = raw_val
                    .parse::<f32>()
                    .map_err(|_| format!("invalid float for --repeat-penalty: '{raw_val}'"))?;
                if !val.is_finite() || val <= 0.0 {
                    return Err(format!(
                        "--repeat-penalty must be finite and > 0.0, got '{raw_val}'"
                    ));
                }
                parsed.repeat_penalty = val;
            }
            "--think" => {
                if inline_val.is_some() {
                    return Err("flag '--think' does not take a value".to_string());
                }
                parsed.enable_thinking = true;
            }
            "--no-think" => {
                if inline_val.is_some() {
                    return Err("flag '--no-think' does not take a value".to_string());
                }
                parsed.enable_thinking = false;
            }
            "--tp-size" => {
                let raw_val = take_val(flag, inline_val, &mut i)?;
                let val = raw_val
                    .parse::<usize>()
                    .map_err(|_| format!("invalid integer for --tp-size: '{raw_val}'"))?;
                if val == 0 {
                    return Err("--tp-size must be >= 1".to_string());
                }
                parsed.tp_size = val;
            }
            "--telemetry-out" => {
                let raw_val = take_val(flag, inline_val, &mut i)?;
                let trimmed = raw_val.trim();
                if trimmed.is_empty() {
                    return Err("--telemetry-out requires a non-empty path".to_string());
                }
                parsed.telemetry_out = Some(trimmed.to_string());
            }
            "--seed" => {
                let raw_val = take_val(flag, inline_val, &mut i)?;
                let val = raw_val
                    .parse::<u64>()
                    .map_err(|_| format!("invalid integer for --seed: '{raw_val}'"))?;
                parsed.seed = val;
            }
            _ => {
                return Err(format!("unknown argument '{raw}'; pass --help for usage"));
            }
        }
        i += 1;
    }

    Ok(parsed)
}
