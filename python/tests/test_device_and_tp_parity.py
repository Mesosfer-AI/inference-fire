# Verify device discovery, spec resolution, stage partitioning, activation transfer, and 2-rank TP parity.
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import struct

import fire
import numpy as np

from lfm3_infer.device import (
    detect_available_devices,
    query_memory_stats,
    resolve_device_spec,
    synchronize_device,
)
from lfm3_infer.distributed import (
    init_multi_gpu_group,
    partition_layer_stages,
    run_tp_colwise_linear,
    run_tp_rowwise_linear,
    transfer_stage_activation,
)
from lfm3_infer.quant import repack_q4_0_to_fire_int4, run_quant_linear


def test_device_and_tp_parity() -> None:
    available = detect_available_devices()
    assert "cpu" in available, f"detect_available_devices must include cpu, got {available!r}"
    has_igpu = "igpu" in available

    cpu_plan = resolve_device_spec("cpu", 1)
    assert [str(d) for d in cpu_plan.devices] == ["cpu"]
    assert cpu_plan.is_multi_gpu is False
    assert cpu_plan.tp_size == 1

    auto_plan = resolve_device_spec("auto", 1)
    assert len(auto_plan.devices) >= 1
    assert auto_plan.is_multi_gpu is (len(auto_plan.devices) > 1)
    assert auto_plan.tp_size == 1
    assert all(str(d) in available for d in auto_plan.devices)

    multi_plan = resolve_device_spec("cuda:0,cuda:1", 2)
    assert [str(d) for d in multi_plan.devices] == ["cuda:0", "cuda:1"]
    assert multi_plan.is_multi_gpu is True
    assert multi_plan.tp_size == 2

    synchronize_device("cpu")
    cpu_mem = query_memory_stats("cpu")
    assert cpu_mem.device == "cpu"
    assert cpu_mem.active_bytes >= 0
    assert cpu_mem.peak_active_bytes >= cpu_mem.active_bytes
    assert cpu_mem.pooled_bytes >= 0
    assert cpu_mem.cpu_fallback_ops >= 0

    stage_devices = ["cuda:0", "cuda:1", "cuda:2"]
    stages = partition_layer_stages(24, stage_devices)
    assert len(stages) == 3
    for idx, (stage, (start, end)) in enumerate(zip(stages, ((0, 8), (8, 16), (16, 24)))):
        assert stage.stage_index == idx
        assert str(stage.device) == stage_devices[idx]
        assert stage.layer_start == start
        assert stage.layer_end == end
        assert stage.hosts_drafter is (idx == 2)

    act_np = np.array([i * 0.375 - 2.0 for i in range(12)], dtype=np.float32).reshape(2, 6)
    act_cpu = fire.from_bytes(act_np.tobytes(), (2, 6), dtype="f32", device="cpu")
    if has_igpu:
        act_igpu = transfer_stage_activation(act_cpu, "igpu")
        assert str(act_igpu.device) == "igpu"
        act_roundtrip = transfer_stage_activation(act_igpu, "cpu")
        assert str(act_roundtrip.device) == "cpu"
    else:
        act_roundtrip = transfer_stage_activation(act_cpu, "cpu")
        assert str(act_roundtrip.device) == "cpu"
    assert tuple(act_roundtrip.shape) == (2, 6)
    act_out_np = np.frombuffer(act_roundtrip.to_bytes(), dtype=np.float32).reshape(2, 6)
    max_act_err = float(np.max(np.abs(act_out_np - act_np)))
    assert max_act_err <= 1e-6, f"transfer_stage_activation max_abs_err {max_act_err} exceeded 1e-6"

    scales_f16 = (0x3400, 0x3800, 0xB000, 0x3C00, 0xB800, 0x3A00, 0xB400, 0x3000)

    w1_raw_buf = bytearray()
    for blk in range(8 * 2):
        w1_raw_buf.extend(struct.pack("<H", scales_f16[blk % len(scales_f16)]))
        for j in range(16):
            q_lo = (blk * 3 + j + 1) % 16
            q_hi = (blk * 5 + j * 2 + 7) % 16
            w1_raw_buf.append(q_lo | (q_hi << 4))
    w1_raw = bytes(w1_raw_buf)

    w2_raw_buf = bytearray()
    for blk in range(6 * 2):
        w2_raw_buf.extend(struct.pack("<H", scales_f16[(blk + 3) % len(scales_f16)]))
        for j in range(16):
            q_lo = (blk * 7 + j + 1) % 16
            q_hi = (blk * 11 + j * 2 + 7) % 16
            w2_raw_buf.append(q_lo | (q_hi << 4))
    w2_raw = bytes(w2_raw_buf)

    x_np = np.array(
        [(((i * 13 + 5) % 19) - 9.0) * 0.125 for i in range(2 * 64)],
        dtype=np.float32,
    ).reshape(2, 64)
    x = fire.from_bytes(x_np.tobytes(), (2, 64), dtype="f32", device="cpu")

    w1_full = repack_q4_0_to_fire_int4(w1_raw, 8, 64, device="cpu")
    w2_full = repack_q4_0_to_fire_int4(w2_raw, 6, 64, device="cpu")
    y1_ref = run_quant_linear(x, w1_full)
    y2_ref = run_quant_linear(x, w2_full)
    y1_ref_np = np.frombuffer(y1_ref.to_bytes(), dtype=np.float32).reshape(2, 8)
    y2_ref_np = np.frombuffer(y2_ref.to_bytes(), dtype=np.float32).reshape(2, 6)

    if has_igpu:
        w1_igpu = repack_q4_0_to_fire_int4(w1_raw, 8, 64, device="igpu")
        x_igpu = transfer_stage_activation(x, "igpu")
        fire.reset_execution_stats()
        y_igpu = run_quant_linear(x_igpu, w1_igpu)
        synchronize_device("igpu")
        igpu_mem = query_memory_stats("igpu")
        assert igpu_mem.device == "igpu"
        assert igpu_mem.cpu_fallback_ops == 0, (
            f"expected zero cpu_fallback_ops for igpu int4_linear, got {igpu_mem.cpu_fallback_ops}"
        )
        y_igpu_cpu = transfer_stage_activation(y_igpu, "cpu")
        y_igpu_np = np.frombuffer(y_igpu_cpu.to_bytes(), dtype=np.float32).reshape(2, 8)
        max_igpu_err = float(np.max(np.abs(y_igpu_np - y1_ref_np)))
        assert max_igpu_err <= 1e-4, f"igpu int4_linear parity max_abs_err {max_igpu_err} exceeded 1e-4"

    w1_bytes_per_row = 2 * 18
    w1_shards = [
        repack_q4_0_to_fire_int4(w1_raw[0 : 4 * w1_bytes_per_row], 4, 64, device="cpu"),
        repack_q4_0_to_fire_int4(
            w1_raw[4 * w1_bytes_per_row : 8 * w1_bytes_per_row], 4, 64, device="cpu"
        ),
    ]

    w2_shard0_buf = bytearray()
    w2_shard1_buf = bytearray()
    for row in range(6):
        base = row * 36
        w2_shard0_buf.extend(w2_raw[base : base + 18])
        w2_shard1_buf.extend(w2_raw[base + 18 : base + 36])
    w2_shards = [
        repack_q4_0_to_fire_int4(bytes(w2_shard0_buf), 6, 32, device="cpu"),
        repack_q4_0_to_fire_int4(bytes(w2_shard1_buf), 6, 32, device="cpu"),
    ]

    x_shards = [
        x.narrow(1, 0, 32).contiguous(),
        x.narrow(1, 32, 32).contiguous(),
    ]

    contexts = init_multi_gpu_group(["cpu", "cpu"], 2)
    assert len(contexts) == 2
    for rank, ctx in enumerate(contexts):
        assert ctx.rank == rank
        assert ctx.world_size == 2
        assert str(ctx.device) == "cpu"

    with ThreadPoolExecutor(max_workers=2) as pool:
        col_futs = [
            pool.submit(run_tp_colwise_linear, x, w1_shards[r], contexts[r], True)
            for r in range(2)
        ]
        col_outs = [fut.result() for fut in col_futs]
        row_futs = [
            pool.submit(run_tp_rowwise_linear, x_shards[r], w2_shards[r], contexts[r])
            for r in range(2)
        ]
        row_outs = [fut.result() for fut in row_futs]
        local_futs = [
            pool.submit(run_tp_colwise_linear, x, w1_shards[r], contexts[r], False)
            for r in range(2)
        ]
        local_outs = [fut.result() for fut in local_futs]

    for rank in range(2):
        assert tuple(local_outs[rank].shape) == (2, 4)
        assert tuple(col_outs[rank].shape) == (2, 8)
        assert tuple(row_outs[rank].shape) == (2, 6)
        local_np = np.frombuffer(local_outs[rank].to_bytes(), dtype=np.float32).reshape(2, 4)
        col_np = np.frombuffer(col_outs[rank].to_bytes(), dtype=np.float32).reshape(2, 8)
        row_np = np.frombuffer(row_outs[rank].to_bytes(), dtype=np.float32).reshape(2, 6)
        local_err = float(np.max(np.abs(local_np - y1_ref_np[:, rank * 4 : (rank + 1) * 4])))
        col_err = float(np.max(np.abs(col_np - y1_ref_np)))
        row_err = float(np.max(np.abs(row_np - y2_ref_np)))
        assert local_err <= 1e-4, f"rank {rank} TP colwise ungathered max_abs_err {local_err} exceeded 1e-4"
        assert col_err <= 1e-4, f"rank {rank} TP colwise max_abs_err {col_err} exceeded 1e-4"
        assert row_err <= 1e-4, f"rank {rank} TP rowwise max_abs_err {row_err} exceeded 1e-4"
