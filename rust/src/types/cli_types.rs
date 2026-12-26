use serde::{Deserialize, Serialize};

// CLI argument, chat history turn, slash command, and session state types.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CliArgs {
    pub model_dir: String,
    pub device: String,
    pub plain: bool,
    pub prompt: Option<String>,
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_k: usize,
    pub repeat_penalty: f32,
    pub enable_thinking: bool,
    pub tp_size: usize,
    pub telemetry_out: Option<String>,
    pub seed: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatTurn {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum SlashAction {
    Continue,
    Reset,
    TogglePlain,
    ToggleThink,
    SwitchDevice(String),
    Quit,
    ShowHelp,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatSession {
    pub args: CliArgs,
    pub history: Vec<ChatTurn>,
}
