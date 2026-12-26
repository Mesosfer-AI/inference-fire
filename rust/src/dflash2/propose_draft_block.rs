use std::time::Instant;

use fire::prelude::{DType, FireError, FireResult, NoGradGuard, Tensor};

use crate::device::synchronize_device;
use crate::dflash2::{run_dflash2_layer, select_draft_candidates};
use crate::distributed::transfer_stage_activation;
use crate::lfm3::run_rms_norm;
use crate::types::{DFlash2Model, DFlash2State, DraftProposal};

// Runs the 5-layer DFlash2 drafter over an anchor-plus-mask block and returns a timed tree proposal.
pub fn propose_draft_block(
    model: &DFlash2Model,
    state: &DFlash2State,
    target_token_embd: &Tensor,
    anchor_token: u32,
) -> FireResult<DraftProposal> {
    let _ng = NoGradGuard::new();
    let block_size = model.config.block_size;
    if block_size < 2 {
        return Err(FireError::InvalidArgument(format!(
            "propose_draft_block: block_size ({block_size}) must be >= 2"
        )));
    }
    let hidden = model.config.hidden_size;
    let emb_dims = target_token_embd.dims();
    if emb_dims.len() != 2 || emb_dims[0] == 0 || emb_dims[1] != hidden {
        return Err(FireError::ShapeMismatch(format!(
            "propose_draft_block: target_token_embd {emb_dims:?} incompatible with hidden={hidden}"
        )));
    }
    let vocab = emb_dims[0];
    let mask_token_id = model.config.mask_token_id;
    if (anchor_token as usize) >= vocab {
        return Err(FireError::OutOfBounds(format!(
            "propose_draft_block: anchor_token {anchor_token} out of bounds for vocab {vocab}"
        )));
    }
    if (mask_token_id as usize) >= vocab {
        return Err(FireError::OutOfBounds(format!(
            "propose_draft_block: mask_token_id {mask_token_id} out of bounds for vocab {vocab}"
        )));
    }
    let anchor_i32 = i32::try_from(anchor_token).map_err(|_| {
        FireError::InvalidArgument(format!(
            "propose_draft_block: anchor_token {anchor_token} overflows i32"
        ))
    })?;
    let mask_i32 = i32::try_from(mask_token_id).map_err(|_| {
        FireError::InvalidArgument(format!(
            "propose_draft_block: mask_token_id {mask_token_id} overflows i32"
        ))
    })?;

    let emb_dev = target_token_embd.device();
    synchronize_device(model.device)?;
    if emb_dev != model.device {
        synchronize_device(emb_dev)?;
    }
    let t0 = Instant::now();

    let mut block_ids = Vec::with_capacity(block_size);
    block_ids.push(anchor_i32);
    block_ids.resize(block_size, mask_i32);

    let idx = Tensor::from_i32(&block_ids, &[1, block_size], emb_dev)?;
    let emb = target_token_embd.embedding(&idx)?.to_dtype(DType::F32)?;
    let mut h = transfer_stage_activation(&emb, model.device)?.reshape(&[1, block_size, hidden])?;

    for layer_idx in 0..model.layers.len() {
        h = run_dflash2_layer(model, state, layer_idx, &h, state.ctx_len)?;
    }

    let h_final = run_rms_norm(&h, &model.final_norm, model.config.norm_eps)?;
    let tree = select_draft_candidates(model, target_token_embd, &h_final, anchor_token)?;

    synchronize_device(model.device)?;
    if emb_dev != model.device {
        synchronize_device(emb_dev)?;
    }
    let draft_ms = t0.elapsed().as_secs_f64() * 1000.0;

    Ok(DraftProposal { tree, draft_ms })
}
