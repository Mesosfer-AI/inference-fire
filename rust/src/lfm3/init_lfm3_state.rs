use fire::prelude::{DType, FireError, FireResult, Tensor};

use crate::types::{
    Lfm3KvLayerState, Lfm3LayerOperator, Lfm3Model, Lfm3ShortConvLayerState, Lfm3State,
};

// Allocates fresh per-layer ShortConv ring buffers and empty attention KV states on each stage device.
pub fn init_lfm3_state(model: &Lfm3Model, batch_size: usize) -> FireResult<Lfm3State> {
    if batch_size == 0 {
        return Err(FireError::InvalidArgument(
            "init_lfm3_state: batch_size must be > 0".into(),
        ));
    }
    let ring_len = model.config.conv_l_cache.saturating_sub(1);
    let mut kv_layers = Vec::with_capacity(model.layers.len());
    let mut conv_layers = Vec::with_capacity(model.layers.len());

    for layer in &model.layers {
        match layer.operator {
            Lfm3LayerOperator::ShortConv(_) => {
                let ring_state = Tensor::zeros(
                    &[batch_size, model.config.hidden_size, ring_len],
                    DType::F32,
                    layer.device,
                )?;
                conv_layers.push(Some(Lfm3ShortConvLayerState {
                    ring_state,
                    pending_gated: None,
                }));
                kv_layers.push(None);
            }
            Lfm3LayerOperator::Attention(_) => {
                kv_layers.push(Some(Lfm3KvLayerState {
                    k_cache: None,
                    v_cache: None,
                    seq_len: 0,
                }));
                conv_layers.push(None);
            }
        }
    }

    Ok(Lfm3State {
        kv_layers,
        conv_layers,
        seq_len: 0,
    })
}
