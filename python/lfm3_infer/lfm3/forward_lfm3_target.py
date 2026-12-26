# Run a full LFM3 target forward pass with hidden taps and tied FP16 embedding LM head logits.
from __future__ import annotations

from typing import Any

import fire

from lfm3_infer.distributed.transfer_stage_activation import transfer_stage_activation
from lfm3_infer.lfm3.run_lfm3_layer import run_lfm3_layer
from lfm3_infer.lfm3.run_rms_norm import run_rms_norm
from lfm3_infer.types.lfm3_types import (
    Lfm3ForwardOutput,
    Lfm3Model,
    Lfm3State,
    VerifyTreeSpec,
)


def forward_lfm3_target(
    model: Lfm3Model,
    state: Lfm3State,
    token_ids: list[int],
    tree: VerifyTreeSpec | None = None,
    all_logits: bool = False,
) -> Lfm3ForwardOutput:
    t_len = len(token_ids)
    if t_len == 0:
        raise ValueError("forward_lfm3_target: token_ids cannot be empty")
    if tree is not None and len(tree.tokens) != t_len:
        raise ValueError(
            f"forward_lfm3_target: token_ids len {t_len} does not match tree len {len(tree.tokens)}"
        )

    emb_dims = tuple(int(dim) for dim in model.token_embd.shape)
    if len(emb_dims) != 2 or emb_dims[1] != int(model.config.hidden_size):
        raise ValueError(
            f"forward_lfm3_target: token_embd shape {emb_dims} incompatible with "
            f"hidden_size={model.config.hidden_size}"
        )
    vocab_size, hidden_size = emb_dims

    ids_int: list[int] = []
    for tid in token_ids:
        ival = int(tid)
        if ival < 0 or ival >= vocab_size:
            raise IndexError(
                f"forward_lfm3_target: token id {ival} out of bounds for vocab_size={vocab_size}"
            )
        ids_int.append(ival)

    with fire.inference_mode():
        pos0 = int(state.seq_len)
        emb_device = str(model.token_embd.device)
        final_device = str(model.final_device)
        ids_2d = fire.tensor([ids_int], dtype=fire.int64, device=emb_device)
        x = fire.embedding(model.token_embd, ids_2d).float()

        tap_slots: list[Any] = [None] * len(model.tap_layers)
        for layer in model.layers:
            x = run_lfm3_layer(x, layer, model, state, pos0, tree=tree)
            for slot_idx, tap_idx in enumerate(model.tap_layers):
                if tap_idx == layer.layer_idx:
                    tap_slots[slot_idx] = transfer_stage_activation(x, final_device)

        if tree is None:
            state.seq_len = pos0 + t_len

        tapped_hidden: Any = None
        if model.tap_layers:
            for slot_idx, slot in enumerate(tap_slots):
                if slot is None:
                    raise ValueError(
                        f"forward_lfm3_target: tap layer {model.tap_layers[slot_idx]} missing"
                    )
            tapped_hidden = fire.cat(tap_slots, dim=2)

        x_final = transfer_stage_activation(x, final_device)
        x_slice = (
            x_final
            if (all_logits or tree is not None)
            else x_final.narrow(1, t_len - 1, 1).contiguous()
        )
        rows = int(x_slice.shape[1])
        x_norm = run_rms_norm(x_slice, model.output_norm, eps=float(model.config.norm_eps))
        x_head = transfer_stage_activation(x_norm, emb_device)
        if str(emb_device).lower() == "cpu":
            x_2d = (x_head if x_head.dtype == fire.float32 else x_head.float()).reshape(
                rows, hidden_size
            )
            x_t = x_2d.t()
            chunks: list[Any] = []
            for r0 in range(0, vocab_size, 4096):
                chunk_len = min(4096, vocab_size - r0)
                chunks.append(
                    model.token_embd.narrow(0, r0, chunk_len).float().matmul(x_t).t().contiguous()
                )
            logits = fire.cat(chunks, dim=1).reshape(1, rows, vocab_size)
        else:
            emb_dtype = model.token_embd.dtype
            x_f16 = x_head.to(dtype=emb_dtype) if x_head.dtype != emb_dtype else x_head
            logits = (
                x_f16.reshape(rows, hidden_size)
                .matmul(model.token_embd.t())
                .reshape(1, rows, vocab_size)
                .float()
            )
        logits = transfer_stage_activation(logits, final_device)
        return Lfm3ForwardOutput(logits=logits, tapped_hidden=tapped_hidden)
