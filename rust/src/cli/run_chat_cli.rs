use std::io::{self, BufRead, Write};

use crate::cli::{handle_slash_command, parse_cli_args, stream_assistant_turn};
use crate::device::resolve_device_spec;
use crate::dflash2::load_dflash2_model;
use crate::distributed::partition_layer_stages;
use crate::gguf::{download_hf_artifacts, load_model_config, open_gguf_mmap};
use crate::lfm3::load_lfm3_model;
use crate::tokenizer::load_tokenizer;
use crate::types::{ChatSession, SlashAction};

// Runs the single-prompt or interactive streaming chat CLI lifecycle.
pub fn run_chat_cli(argv: &[String]) -> Result<(), String> {
    let args = match parse_cli_args(argv) {
        Ok(parsed) => parsed,
        Err(msg) => {
            if let Some(help) = msg.strip_prefix("HELP:") {
                println!("{}", help.trim_start());
                return Ok(());
            }
            return Err(msg);
        }
    };

    let artifacts = download_hf_artifacts(&args.model_dir)?;
    let config = load_model_config(&artifacts.config_json)?;
    let tokenizer = load_tokenizer(&artifacts.tokenizer_json)?;
    let max_seq_len = 8192usize
        .max(config.sliding_window.saturating_mul(2))
        .max(args.max_tokens.saturating_add(4096));

    let load_runtime = |device_spec: &str, tp_size: usize, want_dflash: bool| {
        let plan = resolve_device_spec(device_spec, tp_size).map_err(|e| e.to_string())?;
        let stages = partition_layer_stages(config.num_hidden_layers, &plan.devices)?;
        let drafter_device = stages
            .iter()
            .find(|s| s.hosts_drafter)
            .or_else(|| stages.last())
            .map(|s| s.device)
            .ok_or_else(|| "run_chat_cli: pipeline stages are empty".to_string())?;
        let dflash = if want_dflash {
            Some(load_dflash2_model(&artifacts.draft_gguf, drafter_device)?)
        } else {
            None
        };
        let tap_layers = dflash
            .as_ref()
            .map_or_else(Vec::new, |df| df.config.target_layer_ids.clone());
        let target_gguf = open_gguf_mmap(&artifacts.target_gguf)?;
        let target = load_lfm3_model(
            &target_gguf,
            config.clone(),
            stages,
            max_seq_len,
            tap_layers,
        )?;
        drop(target_gguf);
        let device_label = plan
            .devices
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(",");
        Ok::<_, String>((plan.devices, device_label, target, dflash))
    };

    let (mut active_devices, mut device_label, mut target, mut dflash) =
        load_runtime(&args.device, args.tp_size, !args.plain)?;
    let mut session = ChatSession {
        args,
        history: Vec::new(),
    };

    if let Some(prompt) = session.args.prompt.clone() {
        let mut stdout = io::stdout().lock();
        stream_assistant_turn(
            &mut session,
            &target,
            dflash.as_ref(),
            &tokenizer,
            &prompt,
            &active_devices,
            &device_label,
            &mut stdout,
        )?;
        return Ok(());
    }

    let initial_mode = if session.args.plain || dflash.is_none() {
        "plain"
    } else {
        "dflash2"
    };
    println!("lfm3-infer ready (device={device_label}, mode={initial_mode}). Type /help or /quit.");

    let stdin = io::stdin();
    let mut reader = stdin.lock();
    let mut line = String::new();
    loop {
        {
            let mut stdout = io::stdout().lock();
            stdout
                .write_all(b"> ")
                .and_then(|()| stdout.flush())
                .map_err(|e| format!("failed to write prompt: {e}"))?;
        }
        line.clear();
        let read_bytes = reader
            .read_line(&mut line)
            .map_err(|e| format!("failed to read stdin: {e}"))?;
        if read_bytes == 0 {
            break;
        }
        let prev_state = if line.trim_start().starts_with("/device") {
            Some((session.args.device.clone(), session.history.clone()))
        } else {
            None
        };
        let action = match handle_slash_command(&line, &mut session) {
            Ok(act) => act,
            Err(err) => {
                eprintln!("error: {err}");
                continue;
            }
        };
        match action {
            SlashAction::Quit => break,
            SlashAction::ShowHelp => {
                println!(
                    "Commands:\n  \
                     /reset          Clear conversation history\n  \
                     /plain          Toggle speculative decoding (dflash2 / plain)\n  \
                     /think          Toggle <think> reasoning mode\n  \
                     /device <spec>  Switch target device(s) and reset history\n  \
                     /help           Show this command list\n  \
                     /quit, /exit    Exit the chat CLI"
                );
            }
            SlashAction::Reset => {
                println!("[session reset]");
            }
            SlashAction::TogglePlain => {
                if session.args.plain {
                    target.tap_layers.clear();
                } else if let Some(df) = dflash.as_ref() {
                    target.tap_layers = df.config.target_layer_ids.clone();
                } else {
                    match load_dflash2_model(&artifacts.draft_gguf, target.final_device) {
                        Ok(loaded) => {
                            let valid_taps = loaded
                                .config
                                .target_layer_ids
                                .iter()
                                .all(|&id| id < target.config.num_hidden_layers);
                            if valid_taps {
                                target.tap_layers = loaded.config.target_layer_ids.clone();
                                dflash = Some(loaded);
                            } else {
                                session.args.plain = true;
                                eprintln!(
                                    "error: dflash2 target_layer_ids {:?} exceed {} target layers",
                                    loaded.config.target_layer_ids, target.config.num_hidden_layers
                                );
                            }
                        }
                        Err(err) => {
                            session.args.plain = true;
                            eprintln!("error: failed to load dflash2 drafter: {err}");
                        }
                    }
                }
                let mode = if session.args.plain || dflash.is_none() {
                    "plain"
                } else {
                    "dflash2"
                };
                println!("[mode: {mode}]");
            }
            SlashAction::ToggleThink => {
                let state = if session.args.enable_thinking {
                    "on"
                } else {
                    "off"
                };
                println!("[think: {state}]");
            }
            SlashAction::SwitchDevice(new_spec) => {
                match load_runtime(&new_spec, session.args.tp_size, !session.args.plain) {
                    Ok((devs, label, new_target, new_dflash)) => {
                        active_devices = devs;
                        device_label = label;
                        target = new_target;
                        dflash = new_dflash;
                        println!("[device: {device_label}]");
                    }
                    Err(err) => {
                        if let Some((prev_dev, prev_hist)) = prev_state {
                            session.args.device = prev_dev;
                            session.history = prev_hist;
                        }
                        eprintln!("error: {err}");
                    }
                }
            }
            SlashAction::Continue => {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let mut stdout = io::stdout().lock();
                if let Err(err) = stream_assistant_turn(
                    &mut session,
                    &target,
                    dflash.as_ref(),
                    &tokenizer,
                    trimmed,
                    &active_devices,
                    &device_label,
                    &mut stdout,
                ) {
                    drop(stdout);
                    eprintln!("error: {err}");
                }
            }
        }
    }

    Ok(())
}
