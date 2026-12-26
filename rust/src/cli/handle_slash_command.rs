use crate::types::{ChatSession, SlashAction};

// Parses and dispatches interactive slash commands against the active chat session.
pub fn handle_slash_command(line: &str, session: &mut ChatSession) -> Result<SlashAction, String> {
    let trimmed = line.trim();
    if !trimmed.starts_with('/') {
        return Ok(SlashAction::Continue);
    }
    let parts: Vec<&str> = trimmed.split_whitespace().collect();
    let cmd = parts[0];
    match cmd {
        "/reset" => {
            if parts.len() != 1 {
                return Err("slash command '/reset' takes no arguments".to_string());
            }
            session.history.clear();
            Ok(SlashAction::Reset)
        }
        "/plain" => {
            if parts.len() != 1 {
                return Err("slash command '/plain' takes no arguments".to_string());
            }
            session.args.plain = !session.args.plain;
            Ok(SlashAction::TogglePlain)
        }
        "/think" => {
            if parts.len() != 1 {
                return Err("slash command '/think' takes no arguments".to_string());
            }
            session.args.enable_thinking = !session.args.enable_thinking;
            Ok(SlashAction::ToggleThink)
        }
        "/device" => {
            if parts.len() != 2 {
                return Err("usage: /device <spec>".to_string());
            }
            let spec = parts[1].to_string();
            session.args.device = spec.clone();
            session.history.clear();
            Ok(SlashAction::SwitchDevice(spec))
        }
        "/quit" | "/exit" => {
            if parts.len() != 1 {
                return Err(format!("slash command '{cmd}' takes no arguments"));
            }
            Ok(SlashAction::Quit)
        }
        "/help" => {
            if parts.len() != 1 {
                return Err("slash command '/help' takes no arguments".to_string());
            }
            Ok(SlashAction::ShowHelp)
        }
        _ => Err(format!(
            "unknown slash command '{cmd}'; type /help for commands"
        )),
    }
}
