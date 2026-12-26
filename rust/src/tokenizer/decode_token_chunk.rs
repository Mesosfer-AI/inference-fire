use tokenizers::Tokenizer;

// Decodes a token ID slice into UTF-8 text while preserving special tokens.
pub fn decode_token_chunk(tokenizer: &Tokenizer, token_ids: &[u32]) -> Result<String, String> {
    tokenizer
        .decode(token_ids, false)
        .map_err(|err| format!("failed to decode token chunk: {err}"))
}
