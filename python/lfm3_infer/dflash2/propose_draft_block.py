# Run the 5-layer DFlash2 block-16 drafter and candidate selector to propose a verification tree.
from __future__ import annotations

import time
from typing import Any

import fire

from lfm3_infer.device.synchronize_device import synchronize_device
from lfm3_infer.dflash2.run_dflash2_layer import run_dflash2_layer
from lfm3_infer.dflash2.select_draft_candidates import select_draft_candidates
from lfm3_infer.distributed.transfer_stage_activation import transfer_stage_activation
from lfm3_infer.lfm3.run_rms_norm import run_rms_norm
from lfm3_infer.types.dflash2_types import DFlash2Model, DFlash2State, DraftProposal


def propose_draft_block(
    model: DFlash2Model,
    state: DFlash2State,
    target_token_embd: Any,
    anchor_token: int,
) -> DraftProposal:
    with fire.no_grad():
        cfg = model.config
        block_size = int(cfg.block_size)
        if block_size < 2 or block_size > 32:
            raise ValueError(f"propose_draft_block: block_size ({block_size}) must be in 2..=32")
        emb_dims = tuple(int(d) for d in target_token_embd.shape)
        if len(emb_dims) != 2 or emb_dims[0] <= 0 or emb_dims[1] != int(cfg.hidden_size):
            raise ValueError(
                f"propose_draft_block: target_token_embd shape {emb_dims} incompatible with "
                f"hidden_size={cfg.hidden_size}"
            )
        vocab = emb_dims[0]
        anchor_id = int(anchor_token)
        mask_id = int(cfg.mask_token_id)
        if anchor_id < 0 or anchor_id >= vocab:
            raise IndexError(
                f"propose_draft_block: anchor_token {anchor_id} out of bounds for vocab={vocab}"
            )
        if mask_id < 0 or mask_id >= vocab:
            raise IndexError(
                f"propose_draft_block: mask_token_id {mask_id} out of bounds for vocab={vocab}"
            )
        pos0 = int(state.ctx_len)
        if pos0 < 0:
            raise ValueError(f"propose_draft_block: state.ctx_len must be >= 0, got {pos0}")

        dev_str = str(model.device)
        emb_dev = str(target_token_embd.device)
        synchronize_device(dev_str)
        if emb_dev != dev_str:
            synchronize_device(emb_dev)
        t0 = time.perf_counter()

        block_ids = [anchor_id] + [mask_id] * (block_size - 1)
        idx_t = fire.tensor([block_ids], dtype=fire.int64, device=emb_dev)
        h = fire.embedding(target_token_embd, idx_t).to(dtype=fire.float32)
        h = transfer_stage_activation(h, dev_str)

        for layer_idx in range(len(model.layers)):
            h = run_dflash2_layer(model, state, layer_idx, h, pos0)

        h_final = run_rms_norm(h, model.final_norm, eps=float(cfg.norm_eps))
        tree = select_draft_candidates(model, target_token_embd, h_final, anchor_id)

        synchronize_device(dev_str)
        if emb_dev != dev_str:
            synchronize_device(emb_dev)
        draft_ms = (time.perf_counter() - t0) * 1000.0
        return DraftProposal(tree=tree, draft_ms=draft_ms)
