use tokenizers::Tokenizer;

// Encodes prompt text into token IDs without injecting extra special tokens.
pub fn encode_prompt(tokenizer: &Tokenizer, text: &str) -> Result<Vec<u32>, String> {
    let encoding = tokenizer
        .encode(text, false)
        .map_err(|err| format!("failed to encode prompt: {err}"))?;
    Ok(encoding.get_ids().to_vec())
}
