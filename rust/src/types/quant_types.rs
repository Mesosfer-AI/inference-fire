use fire::prelude::Tensor;

// Quantized linear weight and Q8 codebook tensor storage types.
#[derive(Debug, Clone)]
pub enum QuantLinearWeight {
    Int4 {
        w_packed: Tensor,
        scales: Tensor,
        out_features: usize,
        in_features: usize,
        group_size: usize,
    },
    DenseF32 {
        weight: Tensor,
        out_features: usize,
        in_features: usize,
    },
}

#[derive(Debug, Clone)]
pub struct Q8Codebook {
    pub w_i8: Tensor,
    pub scales: Tensor,
    pub rows: usize,
    pub cols: usize,
    pub group_size: usize,
}
