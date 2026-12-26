# Allocate fresh per-layer ShortConv ring buffers and empty attention KV states on stage devices.
from __future__ import annotations

import fire

from lfm3_infer.types.lfm3_types import (
    Lfm3KvLayerState,
    Lfm3Model,
    Lfm3ShortConvLayerState,
    Lfm3ShortConvWeights,
    Lfm3State,
)


def init_lfm3_state(model: Lfm3Model, batch_size: int = 1) -> Lfm3State:
    if isinstance(batch_size, bool) or batch_size <= 0:
        raise ValueError(f"init_lfm3_state: batch_size must be > 0, got {batch_size}")
    ring_len = max(int(model.config.conv_l_cache) - 1, 0)
    kv_layers: list[Lfm3KvLayerState | None] = []
    conv_layers: list[Lfm3ShortConvLayerState | None] = []

    for layer in model.layers:
        if isinstance(layer.operator, Lfm3ShortConvWeights):
            ring_state = fire.zeros(
                (batch_size, int(model.config.hidden_size), ring_len),
                dtype=fire.float32,
                device=str(layer.device),
            )
            conv_layers.append(Lfm3ShortConvLayerState(ring_state=ring_state, pending_gated=None))
            kv_layers.append(None)
        else:
            kv_layers.append(Lfm3KvLayerState(k_cache=None, v_cache=None, seq_len=0))
            conv_layers.append(None)

    return Lfm3State(kv_layers=kv_layers, conv_layers=conv_layers, seq_len=0)
