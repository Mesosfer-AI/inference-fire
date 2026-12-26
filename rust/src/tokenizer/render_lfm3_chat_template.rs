use crate::types::ChatTurn;

// Renders multi-turn chat history using Liquid AI's exact LFM3 prompt template.
pub fn render_lfm3_chat_template(history: &[ChatTurn], enable_thinking: bool) -> String {
    let mut out = String::from("<|startoftext|>");
    for turn in history {
        out.push_str("<|im_start|>");
        out.push_str(&turn.role);
        out.push('\n');
        if turn.role == "assistant" && !turn.content.contains("</think>") {
            out.push_str("<think></think>");
        }
        out.push_str(&turn.content);
        out.push_str("<|im_end|>\n");
    }
    out.push_str("<|im_start|>assistant\n");
    if enable_thinking {
        out.push_str("<think>");
    } else {
        out.push_str("<think></think>");
    }
    out
}
