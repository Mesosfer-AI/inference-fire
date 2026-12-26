use fire::prelude::{DType, Device, FireError, FireResult, NoGradGuard, Tensor};

use crate::distributed::transfer_stage_activation;
use crate::lfm3::{run_lfm3_layer, run_rms_norm};
use crate::types::{Lfm3ForwardOutput, Lfm3Model, Lfm3State, VerifyTreeSpec};

// Runs a full LFM3 forward pass with multi-layer hidden taps and tied embedding LM head logits.
pub fn forward_lfm3_target(
    model: &Lfm3Model,
    state: &mut Lfm3State,
    token_ids: &[u32],
    tree: Option<&VerifyTreeSpec>,
    all_logits: bool,
) -> FireResult<Lfm3ForwardOutput> {
    let _guard = NoGradGuard::new();
    let t_len = token_ids.len();
    if t_len == 0 {
        return Err(FireError::InvalidArgument(
            "forward_lfm3_target: token_ids cannot be empty".into(),
        ));
    }
    if let Some(tr) = tree {
        if tr.tokens.len() != t_len {
            return Err(FireError::ShapeMismatch(format!(
                "forward_lfm3_target: token_ids len {t_len} does not match tree len {}",
                tr.tokens.len()
            )));
        }
    }

    let emb_dims = model.token_embd.dims();
    if emb_dims.len() != 2 || emb_dims[1] != model.config.hidden_size {
        return Err(FireError::ShapeMismatch(format!(
            "forward_lfm3_target: token_embd shape {emb_dims:?} incompatible with hidden_size={}",
            model.config.hidden_size
        )));
    }
    let vocab_size = emb_dims[0];
    let hidden_size = emb_dims[1];

    let mut ids_i32 = Vec::with_capacity(t_len);
    for &tid in token_ids {
        if (tid as usize) >= vocab_size {
            return Err(FireError::OutOfBounds(format!(
                "forward_lfm3_target: token id {tid} out of bounds for vocab_size={vocab_size}"
            )));
        }
        let val = i32::try_from(tid).map_err(|_| {
            FireError::InvalidArgument(format!("forward_lfm3_target: token id {tid} overflows i32"))
        })?;
        ids_i32.push(val);
    }

    let pos0 = state.seq_len;
    let emb_device = model.token_embd.device();
    let idx = Tensor::from_i32(&ids_i32, &[1, t_len], emb_device)?;
    let mut x = model.token_embd.embedding(&idx)?.to_dtype(DType::F32)?;

    let mut tap_slots: Vec<Option<Tensor>> = vec![None; model.tap_layers.len()];
    for layer in &model.layers {
        x = run_lfm3_layer(&x, layer, model, state, pos0, tree)?;
        for (slot_idx, &tap_idx) in model.tap_layers.iter().enumerate() {
            if tap_idx == layer.layer_idx {
                tap_slots[slot_idx] = Some(transfer_stage_activation(&x, model.final_device)?);
            }
        }
    }

    if tree.is_none() {
        state.seq_len = pos0 + t_len;
    }

    let tapped_hidden = if model.tap_layers.is_empty() {
        None
    } else {
        let mut collected = Vec::with_capacity(tap_slots.len());
        for (slot_idx, slot) in tap_slots.into_iter().enumerate() {
            let tap = slot.ok_or_else(|| {
                FireError::InvalidArgument(format!(
                    "forward_lfm3_target: tap layer {} missing from model layers",
                    model.tap_layers[slot_idx]
                ))
            })?;
            collected.push(tap);
        }
        let refs: Vec<&Tensor> = collected.iter().collect();
        Some(Tensor::cat(&refs, 2)?)
    };

    let x_final = transfer_stage_activation(&x, model.final_device)?;
    let x_slice = if all_logits || tree.is_some() {
        x_final
    } else {
        x_final.narrow(1, t_len - 1, 1)?.contiguous()?
    };
    let rows = x_slice.dims()[1];
    let x_norm = run_rms_norm(&x_slice, &model.output_norm, model.config.norm_eps)?;
    let x_head = transfer_stage_activation(&x_norm, emb_device)?;
    let logits = if emb_device == Device::Cpu {
        let x_2d_f32 = x_head.to_dtype(DType::F32)?.reshape(&[rows, hidden_size])?;
        let x_t = x_2d_f32.t()?;
        let mut chunks = Vec::with_capacity(vocab_size.div_ceil(4096));
        for r0 in (0..vocab_size).step_by(4096) {
            let chunk_len = (vocab_size - r0).min(4096);
            let w_chunk = model
                .token_embd
                .narrow(0, r0, chunk_len)?
                .to_dtype(DType::F32)?;
            let chunk_out = w_chunk.matmul(&x_t)?.t()?.contiguous()?;
            chunks.push(chunk_out);
        }
        let refs: Vec<&Tensor> = chunks.iter().collect();
        Tensor::cat(&refs, 1)?.reshape(&[1, rows, vocab_size])?
    } else {
        let x_cast = x_head.to_dtype(model.token_embd.dtype())?;
        x_cast
            .reshape(&[rows, hidden_size])?
            .matmul(&model.token_embd.t()?)?
            .reshape(&[1, rows, vocab_size])?
            .to_dtype(DType::F32)?
    };
    let logits = transfer_stage_activation(&logits, model.final_device)?;

    Ok(Lfm3ForwardOutput {
        logits,
        tapped_hidden,
    })
}
