# Pure data types for Fire INT4 quantized linear weights and raw Q8_0 codebooks.
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class QuantLinearWeight:
    kind: str
    w_packed: Any = None
    scales: Any = None
    weight: Any = None
    out_features: int = 0
    in_features: int = 0
    group_size: int = 32


@dataclass
class Q8Codebook:
    w_i8: Any
    scales: Any
    rows: int
    cols: int
    group_size: int = 32
