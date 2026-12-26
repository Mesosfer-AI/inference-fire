# Validate GGUF v3 magic header and unpack tensor and metadata counts.
from __future__ import annotations

import struct
from typing import Any

from lfm3_infer.types.gguf_types import GgufHeader


def read_gguf_header(buf: Any) -> GgufHeader:
    if len(buf) < 24:
        raise ValueError(f"GGUF buffer too short for 24-byte header: {len(buf)} bytes")
    magic = bytes(buf[0:4])
    if magic != b"GGUF":
        raise ValueError(f"Invalid GGUF magic bytes: {magic!r}")
    version, tensor_count, kv_count = struct.unpack_from("<IQQ", buf, 4)
    if version != 3:
        raise ValueError(f"Unsupported GGUF version {version}; expected 3")
    return GgufHeader(
        version=int(version),
        tensor_count=int(tensor_count),
        kv_count=int(kv_count),
        after_header_offset=24,
    )
