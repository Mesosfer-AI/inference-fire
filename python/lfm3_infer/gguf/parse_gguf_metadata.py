# Iteratively parse GGUF v3 KV metadata while skipping gigantic tokenizer array allocations.
from __future__ import annotations

import struct
from typing import Any


def parse_gguf_metadata(buf: Any, start_offset: int, kv_count: int) -> tuple[dict[str, Any], int]:
    scalar_specs: dict[int, tuple[str, int]] = {
        0: ("B", 1),
        1: ("b", 1),
        2: ("H", 2),
        3: ("h", 2),
        4: ("I", 4),
        5: ("i", 4),
        6: ("f", 4),
        7: ("B", 1),
        10: ("Q", 8),
        11: ("q", 8),
        12: ("d", 8),
    }
    skip_keys = {"tokenizer.ggml.tokens", "tokenizer.ggml.merges", "tokenizer.ggml.token_type"}
    metadata: dict[str, Any] = {}
    pos = int(start_offset)
    total_len = len(buf)

    for _ in range(int(kv_count)):
        if pos + 8 > total_len:
            raise ValueError(f"Truncated GGUF metadata key length at offset {pos}")
        (key_len,) = struct.unpack_from("<Q", buf, pos)
        pos += 8
        if pos + key_len + 4 > total_len:
            raise ValueError(f"Truncated GGUF metadata key payload at offset {pos}")
        key = bytes(buf[pos : pos + key_len]).decode("utf-8")
        pos += key_len
        (val_type,) = struct.unpack_from("<I", buf, pos)
        pos += 4

        skip = key in skip_keys
        root_holder: list[Any] = []
        stack: list[list[Any]] = [[int(val_type), 1, None if skip else root_holder]]

        while stack:
            frame = stack[-1]
            if frame[1] == 0:
                stack.pop()
                continue
            cur_type = int(frame[0])
            rem = int(frame[1])
            dst = frame[2]
            if cur_type in scalar_specs:
                fmt, size = scalar_specs[cur_type]
                byte_span = rem * size
                if pos + byte_span > total_len:
                    raise ValueError(f"Truncated GGUF scalar metadata at offset {pos}")
                if dst is not None:
                    vals = struct.unpack_from(f"<{rem}{fmt}", buf, pos)
                    if cur_type == 7:
                        for v in vals:
                            if v not in (0, 1):
                                raise ValueError(f"Invalid GGUF bool byte {v} for key '{key}'")
                            dst.append(v == 1)
                    else:
                        dst.extend(vals)
                pos += byte_span
                frame[1] = 0
            elif cur_type == 8:
                for _ in range(rem):
                    if pos + 8 > total_len:
                        raise ValueError(f"Truncated GGUF string length at offset {pos}")
                    (slen,) = struct.unpack_from("<Q", buf, pos)
                    pos += 8
                    if pos + slen > total_len:
                        raise ValueError(f"Truncated GGUF string bytes at offset {pos}")
                    if dst is not None:
                        dst.append(bytes(buf[pos : pos + slen]).decode("utf-8", errors="replace"))
                    pos += slen
                frame[1] = 0
            elif cur_type == 9:
                frame[1] = rem - 1
                if len(stack) >= 16:
                    raise ValueError(f"GGUF array nesting exceeds limit for key '{key}'")
                if pos + 12 > total_len:
                    raise ValueError(f"Truncated GGUF array header at offset {pos}")
                elem_type, arr_len = struct.unpack_from("<IQ", buf, pos)
                pos += 12
                if elem_type not in scalar_specs and elem_type not in (8, 9):
                    raise ValueError(f"Unsupported GGUF array element type {elem_type} for key '{key}'")
                if dst is not None:
                    child: list[Any] = []
                    dst.append(child)
                    stack.append([int(elem_type), int(arr_len), child])
                else:
                    stack.append([int(elem_type), int(arr_len), None])
            else:
                raise ValueError(f"Unsupported GGUF metadata type {cur_type} for key '{key}'")

        if not skip:
            metadata[key] = root_holder[0]

    return metadata, pos
