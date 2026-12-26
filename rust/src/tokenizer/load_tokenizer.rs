use tokenizers::Tokenizer;

// Loads a Hugging Face tokenizer.json file from disk.
pub fn load_tokenizer(tokenizer_json_path: &str) -> Result<Tokenizer, String> {
    Tokenizer::from_file(tokenizer_json_path)
        .map_err(|err| format!("failed to load tokenizer '{tokenizer_json_path}': {err}"))
}
