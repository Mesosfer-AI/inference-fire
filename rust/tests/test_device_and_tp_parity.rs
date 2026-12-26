// Verifies device discovery, spec resolution, stage partitioning, activation transfer, and 2-rank TP parity.
use std::thread;

use fire::backend::reset_execution_stats;
use fire::prelude::{Device, Tensor};

use lfm3_infer::device::{
    detect_available_devices, query_memory_stats, resolve_device_spec, synchronize_device,
};
use lfm3_infer::distributed::{
    init_multi_gpu_group, partition_layer_stages, run_tp_colwise_linear, run_tp_rowwise_linear,
    transfer_stage_activation,
};
use lfm3_infer::quant::{repack_q4_0_to_fire_int4, run_quant_linear};

#[test]
fn test_device_and_tp_parity() {
    let available = detect_available_devices();
    assert!(
        available.iter().any(|dev| dev == "cpu"),
        "detect_available_devices must include cpu, got {available:?}"
    );
    let has_igpu = available.iter().any(|dev| dev == "igpu");

    let cpu_plan = resolve_device_spec("cpu", 1).expect("resolve_device_spec cpu failed");
    assert_eq!(cpu_plan.devices, vec![Device::Cpu]);
    assert!(!cpu_plan.is_multi_gpu);
    assert_eq!(cpu_plan.tp_size, 1);

    let auto_plan = resolve_device_spec("auto", 1).expect("resolve_device_spec auto failed");
    assert!(!auto_plan.devices.is_empty());
    assert_eq!(auto_plan.is_multi_gpu, auto_plan.devices.len() > 1);
    assert_eq!(auto_plan.tp_size, 1);
    for dev in &auto_plan.devices {
        assert!(
            available.contains(&dev.to_string()),
            "auto device {dev} missing from available devices {available:?}"
        );
    }

    let multi_plan =
        resolve_device_spec("cuda:0,cuda:1", 2).expect("resolve_device_spec multi failed");
    assert_eq!(multi_plan.devices, vec![Device::Cuda(0), Device::Cuda(1)]);
    assert!(multi_plan.is_multi_gpu);
    assert_eq!(multi_plan.tp_size, 2);

    synchronize_device(Device::Cpu).expect("synchronize_device cpu failed");
    let cpu_mem = query_memory_stats(Device::Cpu);
    assert_eq!(cpu_mem.device, "cpu");
    assert!(cpu_mem.peak_active_bytes >= cpu_mem.active_bytes);

    let stage_devices = [Device::Cuda(0), Device::Cuda(1), Device::Cuda(2)];
    let stages = partition_layer_stages(24, &stage_devices).expect("partition_layer_stages failed");
    assert_eq!(stages.len(), 3);
    let expected_bounds = [(0usize, 8usize), (8, 16), (16, 24)];
    for (idx, (stage, &(start, end))) in stages.iter().zip(expected_bounds.iter()).enumerate() {
        assert_eq!(stage.stage_index, idx);
        assert_eq!(stage.device, stage_devices[idx]);
        assert_eq!(stage.layer_start, start);
        assert_eq!(stage.layer_end, end);
        assert_eq!(stage.hosts_drafter, idx == 2);
    }

    let act_vals: Vec<f32> = (0..12).map(|i| (i as f32) * 0.375 - 2.0).collect();
    let act_cpu = Tensor::from_f32(&act_vals, &[2, 6], Device::Cpu).expect("from_f32 act failed");
    let act_roundtrip = if has_igpu {
        let act_igpu =
            transfer_stage_activation(&act_cpu, Device::Igpu).expect("transfer cpu->igpu failed");
        assert_eq!(act_igpu.device(), Device::Igpu);
        let act_back =
            transfer_stage_activation(&act_igpu, Device::Cpu).expect("transfer igpu->cpu failed");
        assert_eq!(act_back.device(), Device::Cpu);
        act_back
    } else {
        let act_same =
            transfer_stage_activation(&act_cpu, Device::Cpu).expect("transfer cpu->cpu failed");
        assert_eq!(act_same.device(), Device::Cpu);
        act_same
    };
    assert_eq!(act_roundtrip.dims(), [2, 6].as_slice());
    let act_out_vals = act_roundtrip
        .to_f32_vec()
        .expect("act_roundtrip to_f32_vec failed");
    let max_act_err = act_out_vals
        .iter()
        .zip(act_vals.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_act_err <= 1e-6,
        "transfer_stage_activation max_abs_err {max_act_err} exceeded 1e-6"
    );

    let scales_f16: [u16; 8] = [
        0x3400, 0x3800, 0xB000, 0x3C00, 0xB800, 0x3A00, 0xB400, 0x3000,
    ];
    let build_q4 =
        |rows: usize, cols: usize, scale_off: usize, mul_lo: usize, mul_hi: usize| -> Vec<u8> {
            let blocks_per_row = cols / 32;
            let mut raw = Vec::with_capacity(rows * blocks_per_row * 18);
            for blk in 0..(rows * blocks_per_row) {
                let d_bits = scales_f16[(blk + scale_off) % scales_f16.len()];
                raw.extend_from_slice(&d_bits.to_le_bytes());
                for j in 0..16usize {
                    let q_lo = ((blk * mul_lo + j + 1) % 16) as u8;
                    let q_hi = ((blk * mul_hi + j * 2 + 7) % 16) as u8;
                    raw.push(q_lo | (q_hi << 4));
                }
            }
            raw
        };

    let w1_raw = build_q4(8, 64, 0, 3, 5);
    let w2_raw = build_q4(6, 64, 3, 7, 11);
    let x_data: Vec<f32> = (0..(2 * 64))
        .map(|i| (((i * 13 + 5) % 19) as f32 - 9.0) * 0.125)
        .collect();
    let x = Tensor::from_f32(&x_data, &[2, 64], Device::Cpu).expect("from_f32 x failed");

    let w1_full =
        repack_q4_0_to_fire_int4(&w1_raw, 8, 64, Device::Cpu).expect("repack w1_full failed");
    let w2_full =
        repack_q4_0_to_fire_int4(&w2_raw, 6, 64, Device::Cpu).expect("repack w2_full failed");
    let y1_ref = run_quant_linear(&x, &w1_full).expect("run_quant_linear w1_full failed");
    let y2_ref = run_quant_linear(&x, &w2_full).expect("run_quant_linear w2_full failed");
    let y1_ref_vals = y1_ref.to_f32_vec().expect("y1_ref to_f32_vec failed");
    let y2_ref_vals = y2_ref.to_f32_vec().expect("y2_ref to_f32_vec failed");

    if has_igpu {
        let w1_igpu =
            repack_q4_0_to_fire_int4(&w1_raw, 8, 64, Device::Igpu).expect("repack w1_igpu failed");
        let x_igpu = transfer_stage_activation(&x, Device::Igpu).expect("transfer x->igpu failed");
        reset_execution_stats();
        let y_igpu = run_quant_linear(&x_igpu, &w1_igpu).expect("int4_linear on igpu failed");
        synchronize_device(Device::Igpu).expect("synchronize_device igpu failed");
        let igpu_mem = query_memory_stats(Device::Igpu);
        assert_eq!(igpu_mem.device, "igpu");
        assert_eq!(
            igpu_mem.cpu_fallback_ops, 0,
            "expected zero cpu_fallback_ops for igpu int4_linear, got {}",
            igpu_mem.cpu_fallback_ops
        );
        let y_igpu_cpu =
            transfer_stage_activation(&y_igpu, Device::Cpu).expect("transfer y_igpu->cpu failed");
        let y_igpu_vals = y_igpu_cpu
            .to_f32_vec()
            .expect("y_igpu_cpu to_f32_vec failed");
        let max_igpu_err = y_igpu_vals
            .iter()
            .zip(y1_ref_vals.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_igpu_err <= 1e-4,
            "igpu int4_linear parity max_abs_err {max_igpu_err} exceeded 1e-4"
        );
    }

    let w1_bytes_per_row = 2 * 18;
    let w1_shard0 = repack_q4_0_to_fire_int4(&w1_raw[0..4 * w1_bytes_per_row], 4, 64, Device::Cpu)
        .expect("repack w1_shard0 failed");
    let w1_shard1 = repack_q4_0_to_fire_int4(
        &w1_raw[4 * w1_bytes_per_row..8 * w1_bytes_per_row],
        4,
        64,
        Device::Cpu,
    )
    .expect("repack w1_shard1 failed");

    let mut w2_shard0_raw = Vec::with_capacity(6 * 18);
    let mut w2_shard1_raw = Vec::with_capacity(6 * 18);
    for row in 0..6usize {
        let base = row * 36;
        w2_shard0_raw.extend_from_slice(&w2_raw[base..base + 18]);
        w2_shard1_raw.extend_from_slice(&w2_raw[base + 18..base + 36]);
    }
    let w2_shard0 = repack_q4_0_to_fire_int4(&w2_shard0_raw, 6, 32, Device::Cpu)
        .expect("repack w2_shard0 failed");
    let w2_shard1 = repack_q4_0_to_fire_int4(&w2_shard1_raw, 6, 32, Device::Cpu)
        .expect("repack w2_shard1 failed");

    let x_shard0 = x
        .narrow(1, 0, 32)
        .expect("narrow x_shard0 failed")
        .contiguous()
        .expect("contiguous x_shard0 failed");
    let x_shard1 = x
        .narrow(1, 32, 32)
        .expect("narrow x_shard1 failed")
        .contiguous()
        .expect("contiguous x_shard1 failed");

    let contexts =
        init_multi_gpu_group(&[Device::Cpu, Device::Cpu], 2).expect("init_multi_gpu_group failed");
    assert_eq!(contexts.len(), 2);
    for (rank, ctx) in contexts.iter().enumerate() {
        assert_eq!(ctx.rank, rank);
        assert_eq!(ctx.world_size, 2);
        assert_eq!(ctx.device, Device::Cpu);
    }

    let w1_shards = [w1_shard0, w1_shard1];
    let w2_shards = [w2_shard0, w2_shard1];
    let x_shards = [x_shard0, x_shard1];
    let mut handles = Vec::with_capacity(2);
    for ((ctx, w1_shard), (w2_shard, x_shard)) in contexts
        .into_iter()
        .zip(w1_shards)
        .zip(w2_shards.into_iter().zip(x_shards))
    {
        let x_rank = x.clone();
        handles.push(thread::spawn(move || {
            let local_out = run_tp_colwise_linear(&x_rank, &w1_shard, &ctx, false)
                .expect("run_tp_colwise_linear local failed");
            let col_out = run_tp_colwise_linear(&x_rank, &w1_shard, &ctx, true)
                .expect("run_tp_colwise_linear gathered failed");
            let row_out = run_tp_rowwise_linear(&x_shard, &w2_shard, &ctx)
                .expect("run_tp_rowwise_linear failed");
            (
                local_out.dims().to_vec(),
                local_out.to_f32_vec().expect("local_out to_f32_vec failed"),
                col_out.dims().to_vec(),
                col_out.to_f32_vec().expect("col_out to_f32_vec failed"),
                row_out.dims().to_vec(),
                row_out.to_f32_vec().expect("row_out to_f32_vec failed"),
            )
        }));
    }

    for (rank, handle) in handles.into_iter().enumerate() {
        let (local_dims, local_vals, col_dims, col_vals, row_dims, row_vals) =
            handle.join().expect("TP rank thread panicked");
        assert_eq!(local_dims, vec![2, 4]);
        assert_eq!(col_dims, vec![2, 8]);
        assert_eq!(row_dims, vec![2, 6]);
        let mut local_err = 0.0f32;
        for row in 0..2usize {
            let ref_off = row * 8 + rank * 4;
            let loc_off = row * 4;
            for c in 0..4usize {
                let diff = (local_vals[loc_off + c] - y1_ref_vals[ref_off + c]).abs();
                local_err = local_err.max(diff);
            }
        }
        assert!(
            local_err <= 1e-4,
            "rank {rank} TP colwise ungathered max_abs_err {local_err} exceeded 1e-4"
        );
        let col_err = col_vals
            .iter()
            .zip(y1_ref_vals.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            col_err <= 1e-4,
            "rank {rank} TP colwise max_abs_err {col_err} exceeded 1e-4"
        );
        let row_err = row_vals
            .iter()
            .zip(y2_ref_vals.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            row_err <= 1e-4,
            "rank {rank} TP rowwise max_abs_err {row_err} exceeded 1e-4"
        );
    }
}
