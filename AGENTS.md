# AGENTS.md — `lfm3-infer` Engineering & Agent Guidelines

`lfm3-infer` (`C:\Users\Lenovo\Documents\projects\research-pretrain\lfm3-infer`) is a standalone speculative inference engine for Liquid AI's tri-hybrid `LFM3-1.7B` target model paired with the `LFM3-1.7B-DFlash2` block-16 drafter. It delivers dual-runtime Rust and Python parity built exclusively on published `fire-ai` releases, with zero-expansion quantized execution (~1.4 GB combined footprint) across CPU, OpenCL 3.0 iGPU, CUDA, ROCm, and multi-GPU topologies.

## 1. Project Identity & Target Models

### Dual Parity Runtimes (Published Fire Releases Only)

- **Rust runtime** (`rust/Cargo.toml`): depends on `fire-ai = "0.2.0-beta.6"` from crates.io (`use fire::*;`, `use fire::prelude::*;`).
- **Python runtime** (`python/pyproject.toml`): depends on `fire-ai == 0.2.0b6` from PyPI (`pip install --pre fire-ai`, `import fire`).
- Both runtimes expose identical CLI flags, slash commands, telemetry metrics, and bit-aligned / numerically equivalent token generation outputs.

### Paired Liquid AI GGUF Artifacts

1. **Target Model — `LiquidAI/LFM3-1.7B-GGUF` (`LFM3-1.7B-QAD-Q4_0.gguf`)**
   - **Architecture:** 1.73B tri-hybrid causal LM, `hidden_size = 2048`, `24` decoder layers:
     - `13` width-7 gated `Lfm3ShortConv` layers (`conv_L_cache = 7`, `in_proj` `3 x 2048`, depthwise `conv` width `7`, `out_proj`).
     - `11` GQA `Lfm3Attention` layers (`16Q / 4KV`, `head_dim = 128`), all 11 applying `QK-RMSNorm` and the per-head sigmoid output gate (`attn_gate`); only RoPE and attention window differ across the two subsets:
       - `6` `full_attention` layers (full context window, `rope_theta = 1e6`, zero-tail `partial_rotary_factor = 0.5` yielding `32` rotated pairs).
       - `5` `sliding_attention` layers (`window = 256`, `rope_theta = 1e4`, full RoPE).
   - **Norms & MLP:** Sandwich RMSNorms (`operator_norm`, `post_operator_norm`, `ffn_norm`, `post_ffn_norm`, `norm_eps = 1e-5`) and SwiGLU MLP (`intermediate_size = 7680`, `w1` / `w3` / `w2`).
   - **Embeddings & Special Tokens:** Tied `128,000`-vocab `token_embd` / `lm_head`; `bos_token_id = 124894`, `eos_token_id = 124900`, `pad_token_id = 124893`.
   - **Companion Assets:** `tokenizer.json` and `config.json` fetched from `LiquidAI/LFM3-1.7B`.

2. **Speculative Drafter — `LiquidAI/LFM3-1.7B-DFlash2-GGUF` (`LFM3-1.7B-DFlash2-Q4_0.gguf`)**
   - **Architecture:** 338.8M `DFlash2DraftLfm3` drafter with `5` full-attention GQA (`16Q / 4KV`) + SwiGLU (`intermediate_size = 6144`) layers wrapped in 2-tap group-16 block-local dynamic convolutions (`attention_conv`, `mlp_conv`).
   - **Target Conditioning:** Linear projection `fc [2048, 10240]` + `enc.output_norm` consuming concatenated Target hidden states tapped at 0-based layers `[2, 6, 10, 18, 22]` (stored 1-based in GGUF `dflash.target_layers`).
   - **Candidate Selector:** Rank-256 `candidate_selector` (`selector_hidden` `Q4_0` `256 x 2048`, `selector_predecessor` and `selector_successor` `Q8_0` `128000 x 256`, `selector_top_k = 16`).
   - **RoPE Unpermutation & Drafting:** Interleaved RoPE unpermuted at load time from NeoX GGUF rows on `attn_q`, `attn_k`, `attn_q_norm`, and `attn_k_norm`. Drafts in `block_size = 16` windows (1 verified anchor token + 15 `<|pad|>` `124893` masked slots) while sharing Target `token_embd` and `lm_head` at runtime.

### Zero-Expansion Quantized Execution

- GGUF `Q4_0` blocks (32 weights: 1 `f16` delta + 16 packed nibble bytes ordered `(j, j + 16)`) are repacked losslessly at load time into Fire's native `U8` packed `(2j, 2j + 1)` layout + `F32` group-32 scales for `Tensor::int4_linear` / `fire.quantization.int4_linear` (`zeros = None`, `group_size = 32`).
- GGUF `Q8_0` selector codebooks unpack losslessly via `unpack_q8_0_to_fire_int8` (`<= 1e-6`, ~36 MB per codebook) into raw Fire tensors — `I8 [rows, cols]` quantized weights + block-32 `F32 [rows, cols / 32]` scales — executed via Fire tensor row-gather and block-scaled contraction across CPU, OpenCL 3.0 iGPU, CUDA, and ROCm (not Fire `Int8Linear`, which in `0.2.0-beta.6` / `0.2.0b6` is per-output-channel `[out_f]` with no raw `(w_q, scales)` constructor and is lossy for block-32 `Q8_0`). Rare `Q6_K` tensors dequantize cleanly to `F32` only when required.
- Combined Target + Drafter memory stays near ~1.4 GB, fitting comfortably inside 8 GB host RAM on CPU or OpenCL 3.0 iGPU while scaling cleanly to discrete CUDA, ROCm, and multi-GPU nodes.

## 2. Five Non-Negotiable Engineering & Agent Rules

### Rule 1 — Mandatory Fire Framework

- 100% of tensor allocations, quantized linear ops (`int4_linear`, raw `I8` + block-32 `F32` row-gather and block-scaled contraction), norms, activations, attention, device transfers, and multi-GPU collectives MUST execute through `fire-ai` (`0.2.0-beta.6` crates.io / `0.2.0b6` PyPI).
- Zero `torch`, `candle`, `burn`, `ort`, `onnxruntime`, or `llama.cpp` / `llama_cpp` dependencies anywhere in runtime, build, or test code.

### Rule 2 — Strict Modularity (`1 Function = 1 File`)

- Every operational `.rs` and `.py` source file — and every test file — MUST contain **at most 1 function** (`<= 1` `fn` in Rust, `<= 1` `def` in Python). Never place two functions in the same file.
- Pure data types (`struct`, `enum`, `@dataclass` with zero methods) live exclusively under `types/` and MUST contain `0` functions.
- Barrel index files (`mod.rs`, `lib.rs`, `__init__.py`) contain only module declarations and `pub use` / `__all__` re-exports (`0` functions).
- Multi-method `impl` blocks and stateful classes with methods are prohibited; all operations are free functions (`1 fn = 1 file`) grouped by domain subdirectory.

### Rule 3 — High Readability & Strict 1-Line Comment Cap

- All identifiers, comments, logs, commits, and documentation MUST be concise, plain English with shallow nesting (`<= 2` levels where practical) and descriptive names.
- Every source file is capped at **at most 1 single-line comment (or 1-line docstring)** explaining non-obvious intent.
- Zero multi-line comments (`/* ... */`), zero multi-line docstrings, and zero decorative ASCII banner/divider comments.

### Rule 4 — Strict Orchestrator -> Single-Scope Implementer -> Fresh-Memory Reviewer Protocol

- The main agent acts **exclusively as Orchestrator**: planning, dispatching disjoint single-scope subagents, and running sequential integration builds, hygiene checks, and test suites. The Orchestrator never directly edits implementation files.
- **1 Subagent = 1 Scope:** Each Implementer Subagent owns one isolated task with strictly disjoint file paths and never runs concurrent workspace `cargo` or `git` commands.
- **Mandatory Fresh-Memory Review:** Immediately after every Implementer Subagent completes, the Orchestrator MUST launch a brand-new **Fresh-Memory Reviewer Subagent** (never reusing the implementer or a prior reviewer conversation) to audit correctness, Fire API compliance, `1-function-1-file`, and `<= 1` comment-line limits.
- Every `CRITICAL` and `MEDIUM` review finding MUST be fixed by a new single-scope Implementer Subagent and re-verified by a new Fresh-Memory Reviewer Subagent until zero `CRITICAL` / `MEDIUM` findings remain.

### Rule 5 — Mandatory Subagent Debugging

- Any compile error, hygiene failure, test failure, runtime crash, `cpu_fallback_ops > 0` GPU regression, or numerical parity mismatch MUST be delegated to a dedicated single-scope **Debugger Subagent** to isolate the root cause.
- Fixes proceed through a single-scope Implementer Subagent followed by a Fresh-Memory Reviewer Subagent and sequential Orchestrator verification.

### Deterministic Hygiene Gate

Both `scripts/check_hygiene.py` (Python AST + Rust token scanner) and `rust/tests/hygiene.rs` (Cargo integration test) enforce Rules 1–3 mechanically across all `.rs` and `.py` files and MUST exit `0` before any phase completes:

- Fail if any non-barrel, non-type `.rs` or `.py` file defines `> 1` function (`fn` / `def`), or if any barrel (`mod.rs`, `lib.rs`, `__init__.py`) or `types/` file defines `> 0` functions.
- Fail if any file contains `> 1` comment line, any block/multi-line comment, any multi-line docstring, or any decorative ASCII divider banner.
- Fail if any forbidden non-Fire tensor import or dependency (`torch`, `candle`, `burn`, `llama_cpp`, `llama.cpp`, `onnxruntime`, `ort`) appears in source files, `Cargo.toml`, or `pyproject.toml`.

## 3. Architecture Diagrams

### Diagram 1 — End-to-End System & Dual-Runtime Architecture

```mermaid
flowchart LR
    HF["HF GGUF Store (LFM3-1.7B + DFlash2)"] --> Reader["GGUF v3 mmap Reader + Q4_0/Q8_0 Repacker"]
    Reader --> RustRT["Rust Engine (crates.io fire-ai 0.2.0-beta.6)"]
    Reader --> PyRT["Python Engine (PyPI fire-ai 0.2.0b6)"]
    RustRT --> Core["LFM3-1.7B Target + DFlash2 Drafter"]
    PyRT --> Core
    Core --> Telemetry["Synchronized Telemetry Tracker"]
    Telemetry --> CLI["Streaming Chat CLI"]
```

### Diagram 2 — LFM3 Tri-Hybrid Target + DFlash2 Block-16 Speculative Decoding & Rollback Loop

```mermaid
sequenceDiagram
    participant CLI as Chat CLI
    participant Tok as Tokenizer
    participant Target as LFM3-1.7B Target
    participant Draft as DFlash2 Drafter
    participant State as KV and ShortConv State
    participant Tel as Telemetry

    CLI->>Tok: Render chat template and encode prompt
    Tok->>Target: Prompt token IDs
    Target->>State: Prefill 24 tri-hybrid layers and store KV + width-7 ShortConv state
    Target->>Draft: Hidden state taps at 0-based layers 2, 6, 10, 18, 22
    Target->>Tel: Record TTFT and prefill tok/s
    loop Until EOS or max tokens
        Draft->>Draft: Conditioning fc + enc.output_norm and 5 dynamic-conv GQA layers
        Draft->>Draft: Rank-256 candidate selector top-16 over 1 anchor + 15 pad slots
        Draft->>Target: 16-token draft block
        Target->>Target: Single-pass 16-token verification forward
        Target->>State: Commit accepted prefix and rollback rejected KV + ShortConv tail
        Target->>Draft: Updated anchor token and refreshed hidden state taps
        Target->>Tel: Record draft ms, verify ms, accepted count, and decode tok/s
        Target->>CLI: Stream newly verified UTF-8 tokens
    end
    Tel->>CLI: Emit turn speed summary and memory provenance
```

### Diagram 3 — Hardware Execution Topology (CPU, Single-GPU, Multi-GPU)

```mermaid
flowchart TD
    Router["Device Spec Resolver (--device)"] --> CPU["CPU Execution (Device::Cpu)"]
    Router --> SingleGPU["Single-GPU Execution"]
    Router --> MultiGPU["Multi-GPU Execution"]

    SingleGPU --> IGPU["OpenCL 3.0 iGPU (Device::Igpu)"]
    SingleGPU --> CUDA0["CUDA Single GPU (Device::Cuda(0))"]
    SingleGPU --> ROCM0["ROCm Single GPU (Device::Rocm(0))"]

    MultiGPU --> PP["Pipeline Parallelism (0-method PipelineStage struct across cuda:0..N-1 or rocm:0..N-1)"]
    MultiGPU --> TP["Tensor Parallelism (fire::distributed::ProcessGroup)"]

    PP --> PPStages["partition_layer_stages (24 Target Layers) + transfer_stage_activation"]
    PPStages --> PPDraft["DFlash2 Co-Located on Final Stage"]

    TP --> TPCol["Colwise Quant Linear Shard"]
    TPCol --> TPRow["Rowwise Quant Linear + all_reduce"]
```

Multi-GPU pipeline parallelism uses a 0-method `PipelineStage` data struct in `types/device_types` paired with free functions `partition_layer_stages` and `transfer_stage_activation` (backed by Fire device transfers / `fire::distributed::ProcessGroup`), explicitly not `fire::distributed::PipelineStage<M: Module>` (whose `Module` trait requires 3 methods and stateless training `forward`, conflicting with Rule 2).

### Diagram 4 — Synchronized Decoder Telemetry & Throughput Tracking Pipeline

```mermaid
flowchart LR
    Fence["Device Fence Sync (synchronize_device)"] --> Prefill["Prefill Timer (TTFT, prefill tok/s)"]
    Prefill --> Cycle["Speculative Cycle Timer (Draft ms, Verify ms, decode tok/s, P50/P95 ms/tok, accepted/pass, acceptance %)"]
    Cycle --> Prov["Provenance Collector (cpu_fallback_ops, peak RAM/VRAM)"]
    Prov --> Output["CLI Turn Summary + Optional JSON Export"]
```

## 4. Modular `1-Function-1-File` Directory Blueprint

```text
lfm3-infer/
├── AGENTS.md
├── FEATURE-MAP.md
├── scripts/
│   ├── check_hygiene.py
│   ├── run_golden_oracle.py
│   ├── compare_parity.py
│   └── record_benchmark.py
├── rust/
│   ├── Cargo.toml                           # fire-ai = "0.2.0-beta.6" (crates.io)
│   ├── tests/                               # 1 test fn per file alongside hygiene.rs
│   │   ├── hygiene.rs
│   │   ├── test_gguf_header_parity.rs
│   │   ├── test_quant_roundtrip.rs
│   │   ├── test_device_and_tp_parity.rs
│   │   ├── test_lfm3_decode_parity.rs
│   │   ├── test_dflash2_rollback_identity.rs
│   │   ├── test_telemetry_metrics.rs
│   │   ├── test_cli_smoke.rs
│   │   └── test_golden_oracle.rs
│   └── src/
│       ├── lib.rs                           # 0 fn: module declarations & pub use
│       ├── main.rs                          # 1 fn: CLI entrypoint calling run_chat_cli
│       ├── types/                           # 0 fn: pure structs & enums only
│       │   ├── mod.rs
│       │   ├── gguf_types.rs
│       │   ├── quant_types.rs
│       │   ├── device_types.rs
│       │   ├── lfm3_types.rs
│       │   ├── dflash2_types.rs
│       │   ├── telemetry_types.rs
│       │   └── cli_types.rs
│       ├── gguf/
│       │   ├── mod.rs
│       │   ├── download_hf_artifacts.rs
│       │   ├── load_model_config.rs
│       │   ├── open_gguf_mmap.rs
│       │   ├── read_gguf_header.rs
│       │   ├── parse_gguf_metadata.rs
│       │   ├── index_gguf_tensors.rs
│       │   └── load_gguf_tensor_raw.rs
│       ├── quant/
│       │   ├── mod.rs
│       │   ├── repack_q4_0_to_fire_int4.rs
│       │   ├── unpack_q8_0_to_fire_int8.rs
│       │   ├── dequant_q6_k_f32.rs
│       │   └── run_quant_linear.rs
│       ├── tokenizer/
│       │   ├── mod.rs
│       │   ├── load_tokenizer.rs
│       │   ├── encode_prompt.rs
│       │   ├── decode_token_chunk.rs
│       │   └── render_lfm3_chat_template.rs
│       ├── device/
│       │   ├── mod.rs
│       │   ├── resolve_device_spec.rs
│       │   ├── synchronize_device.rs
│       │   ├── detect_available_devices.rs
│       │   └── query_memory_stats.rs
│       ├── distributed/
│       │   ├── mod.rs
│       │   ├── init_multi_gpu_group.rs
│       │   ├── partition_layer_stages.rs
│       │   ├── transfer_stage_activation.rs
│       │   ├── run_tp_colwise_linear.rs
│       │   └── run_tp_rowwise_linear.rs
│       ├── lfm3/
│       │   ├── mod.rs
│       │   ├── load_lfm3_model.rs
│       │   ├── init_lfm3_state.rs
│       │   ├── build_zero_tail_rope.rs
│       │   ├── apply_partial_rope.rs
│       │   ├── run_rms_norm.rs
│       │   ├── run_shortconv_prefill.rs
│       │   ├── run_shortconv_decode_step.rs
│       │   ├── run_lfm3_attention.rs
│       │   ├── run_swiglu_mlp.rs
│       │   ├── run_lfm3_layer.rs
│       │   ├── forward_lfm3_target.rs
│       │   └── rollback_lfm3_state.rs
│       ├── dflash2/
│       │   ├── mod.rs
│       │   ├── load_dflash2_model.rs
│       │   ├── unpermute_neox_rope_rows.rs
│       │   ├── build_dflash2_conditioning.rs
│       │   ├── run_dynamic_conv2.rs
│       │   ├── run_dflash2_layer.rs
│       │   ├── select_draft_candidates.rs
│       │   ├── propose_draft_block.rs
│       │   └── verify_draft_tokens.rs
│       ├── telemetry/
│       │   ├── mod.rs
│       │   ├── start_turn_timer.rs
│       │   ├── record_prefill_metrics.rs
│       │   ├── record_decode_cycle.rs
│       │   ├── compute_turn_summary.rs
│       │   ├── format_speed_line.rs
│       │   └── export_telemetry_json.rs
│       └── cli/
│           ├── mod.rs
│           ├── parse_cli_args.rs
│           ├── handle_slash_command.rs
│           ├── stream_assistant_turn.rs
│           └── run_chat_cli.rs
└── python/
    ├── pyproject.toml                       # fire-ai == 0.2.0b6 (PyPI)
    ├── tests/                               # 1 test def per file for pytest
    │   ├── test_gguf_header_parity.py
    │   ├── test_quant_roundtrip.py
    │   ├── test_device_and_tp_parity.py
    │   ├── test_lfm3_decode_parity.py
    │   ├── test_dflash2_rollback_identity.py
    │   ├── test_telemetry_metrics.py
    │   ├── test_cli_smoke.py
    │   └── test_golden_oracle.py
    └── lfm3_infer/
        ├── __init__.py                      # 0 def: __all__ re-exports only
        ├── __main__.py                      # 1 def: CLI entrypoint calling run_chat_cli
        ├── types/                           # 0 def: pure @dataclass definitions only
        │   ├── __init__.py
        │   ├── gguf_types.py
        │   ├── quant_types.py
        │   ├── device_types.py
        │   ├── lfm3_types.py
        │   ├── dflash2_types.py
        │   ├── telemetry_types.py
        │   └── cli_types.py
        ├── gguf/
        │   ├── __init__.py
        │   ├── download_hf_artifacts.py
        │   ├── load_model_config.py
        │   ├── open_gguf_mmap.py
        │   ├── read_gguf_header.py
        │   ├── parse_gguf_metadata.py
        │   ├── index_gguf_tensors.py
        │   └── load_gguf_tensor_raw.py
        ├── quant/
        │   ├── __init__.py
        │   ├── repack_q4_0_to_fire_int4.py
        │   ├── unpack_q8_0_to_fire_int8.py
        │   ├── dequant_q6_k_f32.py
        │   └── run_quant_linear.py
        ├── tokenizer/
        │   ├── __init__.py
        │   ├── load_tokenizer.py
        │   ├── encode_prompt.py
        │   ├── decode_token_chunk.py
        │   └── render_lfm3_chat_template.py
        ├── device/
        │   ├── __init__.py
        │   ├── resolve_device_spec.py
        │   ├── synchronize_device.py
        │   ├── detect_available_devices.py
        │   └── query_memory_stats.py
        ├── distributed/
        │   ├── __init__.py
        │   ├── init_multi_gpu_group.py
        │   ├── partition_layer_stages.py
        │   ├── transfer_stage_activation.py
        │   ├── run_tp_colwise_linear.py
        │   └── run_tp_rowwise_linear.py
        ├── lfm3/
        │   ├── __init__.py
        │   ├── load_lfm3_model.py
        │   ├── init_lfm3_state.py
        │   ├── build_zero_tail_rope.py
        │   ├── apply_partial_rope.py
        │   ├── run_rms_norm.py
        │   ├── run_shortconv_prefill.py
        │   ├── run_shortconv_decode_step.py
        │   ├── run_lfm3_attention.py
        │   ├── run_swiglu_mlp.py
        │   ├── run_lfm3_layer.py
        │   ├── forward_lfm3_target.py
        │   └── rollback_lfm3_state.py
        ├── dflash2/
        │   ├── __init__.py
        │   ├── load_dflash2_model.py
        │   ├── unpermute_neox_rope_rows.py
        │   ├── build_dflash2_conditioning.py
        │   ├── run_dynamic_conv2.py
        │   ├── run_dflash2_layer.py
        │   ├── select_draft_candidates.py
        │   ├── propose_draft_block.py
        │   └── verify_draft_tokens.py
        ├── telemetry/
        │   ├── __init__.py
        │   ├── start_turn_timer.py
        │   ├── record_prefill_metrics.py
        │   ├── record_decode_cycle.py
        │   ├── compute_turn_summary.py
        │   ├── format_speed_line.py
        │   └── export_telemetry_json.py
        └── cli/
            ├── __init__.py
            ├── parse_cli_args.py
            ├── handle_slash_command.py
            ├── stream_assistant_turn.py
            └── run_chat_cli.py
```

## 5. Phased Subagent Implementation Plan (Phases 0–7)

Every phase executes via strictly disjoint single-scope Implementer Subagents, immediate Fresh-Memory Reviewer Subagent audits, and sequential Orchestrator verification gates (`scripts/check_hygiene.py`, `cargo test`, `pytest`).

### Phase 0 — Workspace Scaffolding, `FEATURE-MAP.md` & Deterministic Hygiene Gate

- **Deliverables:** `rust/Cargo.toml` (`fire-ai = "0.2.0-beta.6"`), `python/pyproject.toml` (`fire-ai == 0.2.0b6`), `FEATURE-MAP.md`, `scripts/check_hygiene.py`, `rust/tests/hygiene.rs`, and empty barrel/types skeletons.
- **Single-Scope Packets:** Packet 0A (`rust/` manifest + `rust/tests/hygiene.rs`), Packet 0B (`python/` manifest + `scripts/check_hygiene.py`), Packet 0C (`FEATURE-MAP.md` + `types/` definitions).
- **Verification Gate:** `python scripts/check_hygiene.py` exits `0`; `cargo test --manifest-path rust/Cargo.toml --test hygiene` exits `0`; verified `fire-ai` resolution from crates.io and PyPI.

### Phase 1 — HF Downloader, GGUF v3 `mmap` Reader & Lossless Quantization Repackers

- **Deliverables:** Artifact downloader and config loader (`download_hf_artifacts`, `load_model_config`) for `LFM3-1.7B-QAD-Q4_0.gguf`, `LFM3-1.7B-DFlash2-Q4_0.gguf`, `tokenizer.json`, and `config.json`; `gguf/` reader modules; `quant/` lossless `Q4_0 -> Fire U8+F32 int4_linear`, `Q8_0 -> raw Fire I8 [rows, cols] + block-32 F32 [rows, cols / 32]` via `unpack_q8_0_to_fire_int8` (executed with Fire tensor row-gather and block-scaled contraction, ~36 MB per codebook, portable across CPU/iGPU/CUDA/ROCm), and `Q6_K -> F32` repackers; `tokenizer/` modules.
- **Single-Scope Packets:** Disjoint per-function packets across `rust/src/{gguf,quant,tokenizer}/` and `python/lfm3_infer/{gguf,quant,tokenizer}/` plus 1-function unit test files.
- **Verification Gate:** Header/metadata/tensor count parity on real GGUF files; lossless `Q4_0`/`Q8_0` round-trip reconstruction error `<= 1e-6` vs reference block math; peak load RAM verified within ~1.4 GB budget; hygiene gate passes.

### Phase 2 — Device & Multi-GPU Execution Layer

- **Deliverables:** `device/` (`cpu`, `igpu`, `cuda:0`, `rocm:0` resolution, device fence synchronization, memory/provenance queries) and `distributed/` (Multi-GPU pipeline parallelism using a 0-method `PipelineStage` data struct in `types/device_types` paired with free functions `partition_layer_stages` and `transfer_stage_activation` backed by Fire device transfers / `fire::distributed::ProcessGroup` — explicitly NOT `fire::distributed::PipelineStage<M: Module>`, whose `Module` trait requires 3 methods and stateless training `forward` — sharding 24 Target layers across `cuda:0..N-1` or `rocm:0..N-1` with DFlash2 on the final stage, plus `fire::distributed::ProcessGroup` Colwise/Rowwise Tensor Parallelism with `all_reduce`).
- **Single-Scope Packets:** Disjoint per-function packets for `device/` and `distributed/` in both Rust and Python, plus deterministic mock/single-device and multi-GPU unit tests.
- **Verification Gate:** Device selection and fence sync pass on all detected local backends; `cpu_fallback_ops == 0` verified on GPU paths; TP Colwise/Rowwise parity matches unsharded matmul within `1e-4`; hygiene gate passes.

### Phase 3 — `LFM3-1.7B` Target Engine (Tri-Hybrid Decode)

- **Deliverables:** Full 24-layer `lfm3/` stack: `load_lfm3_model` assembler, `13` width-7 `Lfm3ShortConv` layers, `11` GQA `Lfm3Attention` layers all applying `QK-RMSNorm` and per-head sigmoid `attn_gate` (`6` `full_attention` with full window, zero-tail `partial_rotary_factor = 0.5`, `rope_theta = 1e6`; `5` `sliding_attention` with `window = 256`, full RoPE, `rope_theta = 1e4`), sandwich RMSNorms (`1e-5`), SwiGLU (`7680`), hidden-state tap recorder at 0-based layers `[2, 6, 10, 18, 22]`, and plain autoregressive decode.
- **Single-Scope Packets:** One implementer per `lfm3/` function (`load_lfm3_model`, `init_lfm3_state`, `build_zero_tail_rope`, `apply_partial_rope`, `run_rms_norm`, `run_shortconv_prefill`, `run_shortconv_decode_step`, `run_lfm3_attention`, `run_swiglu_mlp`, `run_lfm3_layer`, `forward_lfm3_target`, `rollback_lfm3_state`) across Rust and Python.
- **Verification Gate:** Prefill vs incremental decode logit parity (`max_abs_err <= 1e-3`, `cos >= 0.9999`), zero NaN/Inf across 128+ generated tokens, `cpu_fallback_ops == 0` on GPU, and hygiene gate passes.

### Phase 4 — `LFM3-1.7B-DFlash2` Speculative Drafter & Rollback Engine

- **Deliverables:** `dflash2/` modules: `load_dflash2_model` assembler, load-time NeoX-to-interleaved RoPE unpermutation (`attn_q`, `attn_k`, `attn_q_norm`, `attn_k_norm`), `fc [2048, 10240]` + `enc.output_norm` conditioning, 2-tap group-16 dynamic convolutions (`attention_conv`, `mlp_conv`), 5-layer GQA + SwiGLU (`6144`) drafter, rank-256 `candidate_selector` (`top_k = 16`), block-16 proposal (`1` anchor + `15` `<|pad|>` `124893`), single-pass Target verification, and exact KV + width-7 ShortConv state rollback.
- **Single-Scope Packets:** One implementer per `dflash2/` function across Rust and Python plus rollback correctness tests.
- **Verification Gate:** Greedy speculative decoding produces **token-for-token identical** sequences to plain `LFM3-1.7B` decoding across multi-turn prompts; rollback restores exact KV cache lengths and ShortConv ring buffers; average `accepted/pass > 1.0`; hygiene gate passes.

### Phase 5 — Synchronized Decoder Speed & Token/s Telemetry Tracker

- **Deliverables:** `telemetry/` modules capturing synchronized TTFT, `prefill tok/s`, per-cycle Draft ms, Verify ms, `decode tok/s`, P50/P95 `ms/tok`, `accepted/pass`, acceptance percentage, `cpu_fallback_ops`, peak host RAM / device VRAM, and optional JSON export (`export_telemetry_json`).
- **Single-Scope Packets:** One implementer per `telemetry/` function in Rust and Python plus deterministic timing/percentile tests.
- **Verification Gate:** GPU timers call `synchronize_device` at every measurement boundary; percentile and acceptance math pass exact unit checks; JSON schema matches identically between Rust and Python; hygiene gate passes.

### Phase 6 — Minimal Streaming Chat CLI

- **Deliverables:** `cli/` modules providing interactive streaming chat and one-shot `--prompt` execution with slash commands `/reset`, `/plain`, `/think`, `/device`, `/quit`, live UTF-8 token streaming, and per-turn telemetry summaries.
- **Single-Scope Packets:** One implementer per `cli/` function (`parse_cli_args`, `handle_slash_command`, `stream_assistant_turn`, `run_chat_cli`) in Rust and Python plus CLI smoke tests.
- **Verification Gate:** Both `cargo run --release --manifest-path rust/Cargo.toml -- --prompt "..."` and `python -m lfm3_infer --prompt "..."` stream coherent completions, honor all slash commands, emit formatted speed lines, and pass `FEATURE-MAP.md` runtime checks and hygiene gates.

### Phase 7 — Cross-Runtime Golden Oracle Parity & Hardware Certification

- **Deliverables:** End-to-end golden oracle test suite (`rust/tests/test_golden_oracle.rs`, `python/tests/test_golden_oracle.py`, `scripts/run_golden_oracle.py`, `scripts/compare_parity.py`, `scripts/record_benchmark.py`) verifying crates.io Rust vs PyPI Python logit/token equivalence, Plain vs DFlash2 exact greedy identity, and hardware certification across CPU, OpenCL 3.0 iGPU, CUDA, ROCm, and multi-GPU (Pipeline + Tensor Parallel) configurations.
- **Single-Scope Packets:** Golden prompt runner (Rust `rust/tests/test_golden_oracle.rs`), golden prompt runner (Python `scripts/run_golden_oracle.py` + `python/tests/test_golden_oracle.py`), parity comparator (`scripts/compare_parity.py`), and hardware benchmark report recorder (`scripts/record_benchmark.py`).
- **Verification Gate:** Zero token drift between Rust and Python greedy runs, logit cosine similarity `>= 0.9995`, Plain vs DFlash2 exact token identity, `0` NaN/Inf events, `cpu_fallback_ops == 0` on GPU targets, peak combined memory within budget, and `scripts/check_hygiene.py` + `rust/tests/hygiene.rs` exit `0`.
