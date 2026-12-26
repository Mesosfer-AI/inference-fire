use crate::types::GgufHeader;

// Validates and parses the 24-byte GGUF v3 binary header.
pub fn read_gguf_header(bytes: &[u8]) -> Result<GgufHeader, String> {
    if bytes.len() < 24 {
        return Err(format!(
            "GGUF buffer too short for header: {} bytes (need >= 24)",
            bytes.len()
        ));
    }
    if &bytes[0..4] != b"GGUF" {
        return Err(format!("invalid GGUF magic bytes: {:?}", &bytes[0..4]));
    }
    let version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    if version != 3 {
        return Err(format!("unsupported GGUF version {version} (expected 3)"));
    }
    let tensor_count = u64::from_le_bytes([
        bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
    ]);
    let kv_count = u64::from_le_bytes([
        bytes[16], bytes[17], bytes[18], bytes[19], bytes[20], bytes[21], bytes[22], bytes[23],
    ]);
    Ok(GgufHeader {
        version,
        tensor_count,
        kv_count,
        after_header_offset: 24,
    })
}
