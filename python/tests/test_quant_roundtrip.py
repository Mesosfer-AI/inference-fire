# Verify lossless Q4_0 repacking, Q8_0 unpacking, Q6_K dequantization, and quantized linear math.
from __future__ import annotations

import struct

import fire
import numpy as np

from lfm3_infer.quant import (
    dequant_q6_k_f32,
    repack_q4_0_to_fire_int4,
    run_quant_linear,
    unpack_q8_0_to_fire_int8,
)


def test_quant_roundtrip() -> None:
    q4_rows = 4
    q4_cols = 64
    q4_scales = (
        (0x3400, 0.25),
        (0x3800, 0.5),
        (0xB000, -0.125),
        (0x3C00, 1.0),
        (0xB800, -0.5),
        (0x3A00, 0.75),
        (0xB400, -0.25),
        (0x3000, 0.125),
    )
    q4_raw = bytearray()
    q4_ref = np.zeros((q4_rows * q4_cols,), dtype=np.float32)
    for b, (d_bits, d_val) in enumerate(q4_scales):
        q4_raw.extend(struct.pack("<H", d_bits))
        blk_base = b * 32
        for j in range(16):
            q_lo = (b * 3 + j) % 16
            q_hi = (b * 5 + j * 2 + 7) % 16
            q4_raw.append(q_lo | (q_hi << 4))
            q4_ref[blk_base + j] = (float(q_lo) - 8.0) * d_val
            q4_ref[blk_base + 16 + j] = (float(q_hi) - 8.0) * d_val
    q4_ref_2d = q4_ref.reshape(q4_rows, q4_cols)

    q4_weight = repack_q4_0_to_fire_int4(bytes(q4_raw), q4_rows, q4_cols, device="cpu")
    assert q4_weight.kind == "int4"
    assert q4_weight.out_features == q4_rows
    assert q4_weight.in_features == q4_cols
    assert q4_weight.group_size == 32
    assert q4_weight.w_packed.shape == (q4_rows, q4_cols // 2)
    assert q4_weight.w_packed.dtype == fire.uint8
    assert q4_weight.scales.shape == (q4_rows, q4_cols // 32)
    assert q4_weight.scales.dtype == fire.float32

    dq = fire.quantization.int4_dequant(
        q4_weight.w_packed,
        q4_weight.scales,
        None,
        q4_weight.out_features,
        q4_weight.in_features,
        q4_weight.group_size,
        dtype="f32",
    )
    assert dq.shape == (q4_rows, q4_cols)
    dq_np = np.frombuffer(dq.to_bytes(), dtype=np.float32).reshape(q4_rows, q4_cols)
    max_dq_err = float(np.max(np.abs(dq_np - q4_ref_2d)))
    assert max_dq_err <= 1e-6, f"Q4_0 dequant max_abs_err {max_dq_err} exceeded 1e-6"

    x_np = np.array(
        [(((i * 13 + 5) % 19) - 9.0) * 0.125 for i in range(2 * 3 * q4_cols)],
        dtype=np.float32,
    ).reshape(2, 3, q4_cols)
    x = fire.from_bytes(x_np.tobytes(), (2, 3, q4_cols), dtype="f32", device="cpu")
    y_q4 = run_quant_linear(x, q4_weight)
    assert y_q4.shape == (2, 3, q4_rows)
    y_q4_np = np.frombuffer(y_q4.to_bytes(), dtype=np.float32).reshape(2, 3, q4_rows)
    y_ref_np = x_np @ q4_ref_2d.T
    max_lin_err = float(np.max(np.abs(y_q4_np - y_ref_np)))
    assert max_lin_err <= 1e-5, f"run_quant_linear max_abs_err {max_lin_err} exceeded 1e-5"

    q8_rows = 3
    q8_cols = 64
    q8_scales = (
        (0x3400, 0.25),
        (0xB800, -0.5),
        (0x3000, 0.125),
        (0x3C00, 1.0),
        (0xB400, -0.25),
        (0x3A00, 0.75),
    )
    q8_raw = bytearray()
    q8_ref = np.zeros((q8_rows * q8_cols,), dtype=np.float32)
    for b, (d_bits, d_val) in enumerate(q8_scales):
        q8_raw.extend(struct.pack("<H", d_bits))
        blk_base = b * 32
        for k in range(32):
            qv = ((b * 17 + k * 7) % 251) - 125
            q8_raw.append(qv & 0xFF)
            q8_ref[blk_base + k] = float(qv) * d_val
    q8_ref_2d = q8_ref.reshape(q8_rows, q8_cols)

    q8_cb = unpack_q8_0_to_fire_int8(bytes(q8_raw), q8_rows, q8_cols, device="cpu")
    assert q8_cb.rows == q8_rows
    assert q8_cb.cols == q8_cols
    assert q8_cb.group_size == 32
    assert q8_cb.w_i8.shape == (q8_rows, q8_cols)
    assert q8_cb.w_i8.dtype == fire.int8
    assert q8_cb.scales.shape == (q8_rows, q8_cols // 32)
    assert q8_cb.scales.dtype == fire.float32

    q8_recon = (
        q8_cb.w_i8.to(dtype="f32").reshape(q8_rows, q8_cols // 32, 32)
        * q8_cb.scales.unsqueeze(2)
    ).reshape(q8_rows, q8_cols)
    q8_recon_np = np.frombuffer(q8_recon.to_bytes(), dtype=np.float32).reshape(q8_rows, q8_cols)
    max_q8_err = float(np.max(np.abs(q8_recon_np - q8_ref_2d)))
    assert max_q8_err <= 1e-6, f"Q8_0 reconstruction max_abs_err {max_q8_err} exceeded 1e-6"

    q6_raw = bytearray(210)
    for i in range(128):
        q6_raw[i] = (i * 11 + 5) & 0xFF
    for i in range(64):
        q6_raw[128 + i] = (i * 29 + 3) & 0xFF
    for i in range(16):
        q6_raw[192 + i] = (i * 3 - 22) & 0xFF
    q6_raw[208:210] = struct.pack("<H", 0x3800)

    d_q6 = 0.5
    q6_ref = np.zeros((256,), dtype=np.float32)
    ql = q6_raw[0:128]
    qh = q6_raw[128:192]
    sc = [struct.unpack("<b", bytes([b]))[0] for b in q6_raw[192:208]]
    for half in range(2):
        ql_off = half * 64
        qh_off = half * 32
        sc_off = half * 8
        y_off = half * 128
        for l in range(32):
            is_idx = l // 16
            ql0 = ql[ql_off + l]
            ql1 = ql[ql_off + l + 32]
            qhv = qh[qh_off + l]
            q1 = float(((ql0 & 0x0F) | ((qhv & 0x03) << 4)) - 32)
            q2 = float(((ql1 & 0x0F) | (((qhv >> 2) & 0x03) << 4)) - 32)
            q3 = float(((ql0 >> 4) | (((qhv >> 4) & 0x03) << 4)) - 32)
            q4 = float(((ql1 >> 4) | (((qhv >> 6) & 0x03) << 4)) - 32)
            q6_ref[y_off + l] = d_q6 * float(sc[sc_off + is_idx]) * q1
            q6_ref[y_off + l + 32] = d_q6 * float(sc[sc_off + is_idx + 2]) * q2
            q6_ref[y_off + l + 64] = d_q6 * float(sc[sc_off + is_idx + 4]) * q3
            q6_ref[y_off + l + 96] = d_q6 * float(sc[sc_off + is_idx + 6]) * q4

    q6_out = dequant_q6_k_f32(bytes(q6_raw), 1, 256)
    q6_arr = np.asarray(q6_out, dtype=np.float32).reshape(-1)
    assert q6_arr.shape == (256,)
    max_q6_err = float(np.max(np.abs(q6_arr - q6_ref)))
    assert max_q6_err <= 1e-6, f"Q6_K dequant max_abs_err {max_q6_err} exceeded 1e-6"
