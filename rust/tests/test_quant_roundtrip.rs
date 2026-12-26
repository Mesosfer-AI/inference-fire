// Verifies lossless Q4_0 repacking, Q8_0 unpacking, Q6_K dequantization, and quantized linear math.
use fire::prelude::{DType, Device, Tensor};

use lfm3_infer::quant::{
    dequant_q6_k_f32, repack_q4_0_to_fire_int4, run_quant_linear, unpack_q8_0_to_fire_int8,
};
use lfm3_infer::types::QuantLinearWeight;

#[test]
fn test_quant_roundtrip() {
    let q4_rows = 4usize;
    let q4_cols = 64usize;
    let q4_scales: [(u16, f32); 8] = [
        (0x3400, 0.25),
        (0x3800, 0.5),
        (0xB000, -0.125),
        (0x3C00, 1.0),
        (0xB800, -0.5),
        (0x3A00, 0.75),
        (0xB400, -0.25),
        (0x3000, 0.125),
    ];
    let mut q4_raw = Vec::with_capacity(q4_scales.len() * 18);
    let mut q4_ref = vec![0.0f32; q4_rows * q4_cols];
    for (b, &(d_bits, d_f32)) in q4_scales.iter().enumerate() {
        q4_raw.extend_from_slice(&d_bits.to_le_bytes());
        let blk_base = b * 32;
        for j in 0..16usize {
            let q_lo = ((b * 3 + j) % 16) as u8;
            let q_hi = ((b * 5 + j * 2 + 7) % 16) as u8;
            q4_raw.push(q_lo | (q_hi << 4));
            q4_ref[blk_base + j] = (f32::from(q_lo) - 8.0) * d_f32;
            q4_ref[blk_base + 16 + j] = (f32::from(q_hi) - 8.0) * d_f32;
        }
    }

    let q4_weight = repack_q4_0_to_fire_int4(&q4_raw, q4_rows, q4_cols, Device::Cpu)
        .expect("repack_q4_0_to_fire_int4 failed");
    match &q4_weight {
        QuantLinearWeight::Int4 {
            w_packed,
            scales,
            out_features,
            in_features,
            group_size,
        } => {
            assert_eq!(*out_features, q4_rows);
            assert_eq!(*in_features, q4_cols);
            assert_eq!(*group_size, 32);
            assert_eq!(w_packed.dims(), [q4_rows, q4_cols / 2].as_slice());
            assert_eq!(w_packed.dtype(), DType::U8);
            assert_eq!(scales.dims(), [q4_rows, q4_cols / 32].as_slice());
            assert_eq!(scales.dtype(), DType::F32);

            let dq = w_packed
                .int4_dequant(
                    scales,
                    None,
                    *out_features,
                    *in_features,
                    *group_size,
                    DType::F32,
                )
                .expect("int4_dequant failed");
            assert_eq!(dq.dims(), [q4_rows, q4_cols].as_slice());
            let dq_vals = dq.to_f32_vec().expect("dq to_f32_vec failed");
            let max_dq_err = dq_vals
                .iter()
                .zip(q4_ref.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_dq_err <= 1e-6,
                "Q4_0 dequant max_abs_err {max_dq_err} exceeded 1e-6"
            );
        }
        other => panic!("expected QuantLinearWeight::Int4, got {other:?}"),
    }

    let x_data: Vec<f32> = (0..(2 * 3 * q4_cols))
        .map(|i| (((i * 13 + 5) % 19) as f32 - 9.0) * 0.125)
        .collect();
    let x = Tensor::from_f32(&x_data, &[2, 3, q4_cols], Device::Cpu).expect("from_f32 x failed");
    let y_q4 = run_quant_linear(&x, &q4_weight).expect("run_quant_linear failed");
    assert_eq!(y_q4.dims(), [2, 3, q4_rows].as_slice());

    let w_ref_t =
        Tensor::from_f32(&q4_ref, &[q4_rows, q4_cols], Device::Cpu).expect("from_f32 w_ref failed");
    let y_ref = x
        .matmul(&w_ref_t.transpose(0, 1).expect("transpose failed"))
        .expect("dense matmul failed");
    let y_q4_vals = y_q4.to_f32_vec().expect("y_q4 to_f32_vec failed");
    let y_ref_vals = y_ref.to_f32_vec().expect("y_ref to_f32_vec failed");
    let max_lin_err = y_q4_vals
        .iter()
        .zip(y_ref_vals.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_lin_err <= 1e-5,
        "run_quant_linear max_abs_err {max_lin_err} exceeded 1e-5"
    );

    let q8_rows = 3usize;
    let q8_cols = 64usize;
    let q8_scales: [(u16, f32); 6] = [
        (0x3400, 0.25),
        (0xB800, -0.5),
        (0x3000, 0.125),
        (0x3C00, 1.0),
        (0xB400, -0.25),
        (0x3A00, 0.75),
    ];
    let mut q8_raw = Vec::with_capacity(q8_scales.len() * 34);
    let mut q8_ref = Vec::with_capacity(q8_rows * q8_cols);
    for (b, &(d_bits, d_f32)) in q8_scales.iter().enumerate() {
        q8_raw.extend_from_slice(&d_bits.to_le_bytes());
        for k in 0..32usize {
            let qv = (((b * 17 + k * 7) % 251) as i32 - 125) as i8;
            q8_raw.push(qv as u8);
            q8_ref.push(f32::from(qv) * d_f32);
        }
    }

    let q8_cb = unpack_q8_0_to_fire_int8(&q8_raw, q8_rows, q8_cols, Device::Cpu)
        .expect("unpack_q8_0_to_fire_int8 failed");
    assert_eq!(q8_cb.rows, q8_rows);
    assert_eq!(q8_cb.cols, q8_cols);
    assert_eq!(q8_cb.group_size, 32);
    assert_eq!(q8_cb.w_i8.dims(), [q8_rows, q8_cols].as_slice());
    assert_eq!(q8_cb.w_i8.dtype(), DType::I8);
    assert_eq!(q8_cb.scales.dims(), [q8_rows, q8_cols / 32].as_slice());
    assert_eq!(q8_cb.scales.dtype(), DType::F32);

    let q8_w_f32 = q8_cb
        .w_i8
        .to_dtype(DType::F32)
        .expect("q8 to_dtype failed")
        .reshape(&[q8_rows, q8_cols / 32, 32])
        .expect("q8 reshape failed");
    let q8_s_exp = q8_cb
        .scales
        .unsqueeze(2)
        .expect("q8 scales unsqueeze failed");
    let q8_recon = q8_w_f32
        .mul(&q8_s_exp)
        .expect("q8 mul failed")
        .reshape(&[q8_rows, q8_cols])
        .expect("q8 recon reshape failed");
    let q8_recon_vals = q8_recon.to_f32_vec().expect("q8 recon to_f32_vec failed");
    let max_q8_err = q8_recon_vals
        .iter()
        .zip(q8_ref.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_q8_err <= 1e-6,
        "Q8_0 reconstruction max_abs_err {max_q8_err} exceeded 1e-6"
    );

    let mut q6_raw = vec![0u8; 210];
    for (i, slot) in q6_raw[0..128].iter_mut().enumerate() {
        *slot = ((i * 11 + 5) & 0xFF) as u8;
    }
    for (i, slot) in q6_raw[128..192].iter_mut().enumerate() {
        *slot = ((i * 29 + 3) & 0xFF) as u8;
    }
    for (i, slot) in q6_raw[192..208].iter_mut().enumerate() {
        *slot = ((i as i8) * 3 - 22) as u8;
    }
    q6_raw[208..210].copy_from_slice(&0x3800u16.to_le_bytes());

    let d_q6 = 0.5f32;
    let mut q6_ref = vec![0.0f32; 256];
    let ql = &q6_raw[0..128];
    let qh = &q6_raw[128..192];
    let sc = &q6_raw[192..208];
    for half in 0..2usize {
        let ql_off = half * 64;
        let qh_off = half * 32;
        let sc_off = half * 8;
        let y_off = half * 128;
        for l in 0..32usize {
            let is = l / 16;
            let ql0 = ql[ql_off + l];
            let ql1 = ql[ql_off + l + 32];
            let qhv = qh[qh_off + l];
            let q1 = (i32::from((ql0 & 0x0F) | ((qhv & 0x03) << 4)) - 32) as f32;
            let q2 = (i32::from((ql1 & 0x0F) | (((qhv >> 2) & 0x03) << 4)) - 32) as f32;
            let q3 = (i32::from((ql0 >> 4) | (((qhv >> 4) & 0x03) << 4)) - 32) as f32;
            let q4 = (i32::from((ql1 >> 4) | (((qhv >> 6) & 0x03) << 4)) - 32) as f32;
            q6_ref[y_off + l] = d_q6 * f32::from(sc[sc_off + is] as i8) * q1;
            q6_ref[y_off + l + 32] = d_q6 * f32::from(sc[sc_off + is + 2] as i8) * q2;
            q6_ref[y_off + l + 64] = d_q6 * f32::from(sc[sc_off + is + 4] as i8) * q3;
            q6_ref[y_off + l + 96] = d_q6 * f32::from(sc[sc_off + is + 6] as i8) * q4;
        }
    }

    let q6_out = dequant_q6_k_f32(&q6_raw, 1, 256).expect("dequant_q6_k_f32 failed");
    assert_eq!(q6_out.len(), 256);
    let max_q6_err = q6_out
        .iter()
        .zip(q6_ref.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_q6_err <= 1e-6,
        "Q6_K dequant max_abs_err {max_q6_err} exceeded 1e-6"
    );
}
