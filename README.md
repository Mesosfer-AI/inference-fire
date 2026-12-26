# inference-fire (`lfm3-infer`)

Standalone dual-runtime speculative inference engine for Liquid AI's tri-hybrid `LFM3-1.7B` target model paired with the `LFM3-1.7B-DFlash2` block-16 drafter, built exclusively on published `fire-ai` releases with zero PyTorch, Candle, Burn, ONNX Runtime (`ort`), or `llama.cpp` dependencies.

- **Rust runtime:** `fire-ai = "0.2.0-beta.6"` ([crates.io](https://crates.io/crates/fire-ai))
- **Python runtime:** `fire-ai == 0.2.0b6` ([PyPI](https://pypi.org/project/fire-ai/))
- **Combined quantized footprint:** ~1.4 GB (`Q4_0` repacked losslessly for Fire `int4_linear`; `Q8_0` selector codebooks unpacked losslessly to raw `I8` + block-32 `F32` scales)

## Core Features

- **Multi-Backend Execution:** Runs across CPU (`cpu`), single accelerators (`igpu` via OpenCL 3.0, `cuda:0`, `rocm:0`, or `auto`), and multi-GPU topologies (`cuda:0,cuda:1`, `cuda:all`, `rocm:all`) with `cpu_fallback_ops == 0` on GPU targets.
- **Multi-GPU Parallelism:** Partitions the 24 `LFM3-1.7B` decoder layers across `PipelineStage` devices (placing `LFM3-1.7B-DFlash2` on the final stage) and supports `ProcessGroup` Tensor Parallelism (`--tp-size <N>`).
- **Dual-Runtime Parity CLI:** Identical Rust and Python streaming chat CLIs with interactive slash commands (`/reset`, `/plain`, `/think`, `/device <spec>`, `/help`, `/quit` or `/exit`) and greedy token parity between Plain and DFlash2 speculative decoding.
- **Synchronized Telemetry:** Device-fenced TTFT, prefill `tok/s`, decode `tok/s`, P50/P95 `ms/tok`, accepted tokens/pass, acceptance %, `cpu_fallback_ops`, peak host/device memory (MB), and JSON export via `--telemetry-out`.
- **Strict Modularity:** Enforced `1-function = 1-file` architecture (`169` checked files, `0` violations), pure data types under `types/`, zero-function barrels, single-line comment cap, and zero non-Fire ML dependencies.

## Quickstart

On the first run, either CLI automatically downloads and caches the required Liquid AI Hugging Face artifacts into `--model-dir` (default `models/`):

- `LiquidAI/LFM3-1.7B-GGUF`: `LFM3-1.7B-QAD-Q4_0.gguf`
- `LiquidAI/LFM3-1.7B-DFlash2-GGUF`: `LFM3-1.7B-DFlash2-Q4_0.gguf`
- `LiquidAI/LFM3-1.7B`: `config.json`, `tokenizer.json`

Set `HF_TOKEN` (optional) if downloading through an authenticated Hugging Face session. Repeat runs reuse local cached files.

### Python Runtime

```bash
python -m venv python/.venv
# Windows PowerShell: python\.venv\Scripts\Activate.ps1
# Linux / macOS:      source python/.venv/bin/activate

pip install --pre "fire-ai==0.2.0b6"
pip install -e "python[dev]"

# Interactive streaming chat (DFlash2 speculative decoding on auto-detected device)
python -m lfm3_infer

# Single-turn prompt with explicit device and JSON telemetry export
python -m lfm3_infer --device igpu --prompt "Explain speculative decoding in two short sentences." --max-tokens 64 --telemetry-out telemetry.json
```

### Rust Runtime

```bash
cargo build --release --manifest-path rust/Cargo.toml

# Interactive streaming chat
cargo run --release --manifest-path rust/Cargo.toml --

# Single-turn prompt with explicit device and JSON telemetry export
cargo run --release --manifest-path rust/Cargo.toml -- --device igpu --prompt "Explain speculative decoding in two short sentences." --max-tokens 64 --telemetry-out telemetry.json
```

### Common CLI Flags & Slash Commands

- **Flags:** `--model-dir <DIR>`, `--device <SPEC>` (`auto`, `cpu`, `igpu`, `cuda:0`, `rocm:0`, `cuda:0,cuda:1`), `--plain`, `--prompt <TEXT>`, `--max-tokens <N>`, `--temp <F>`, `--top-k <K>`, `--repeat-penalty <F>`, `--think` / `--no-think`, `--tp-size <N>`, `--telemetry-out <PATH>`, `--seed <N>`.
- **Interactive commands:** `/reset` (clear history and caches), `/plain` (toggle DFlash2 speculative mode), `/think` (toggle `<think>` prompt mode), `/device <spec>` (switch device and reset caches), `/help`, `/quit`.

## Verification & Hygiene

```bash
# Enforce 1-function = 1-file modularity, comment cap, and Fire-only dependencies
python scripts/check_hygiene.py

# Python unit, CLI, GGUF, quantization, TP, and golden oracle tests
pytest python/tests

# Rust release test suite (hygiene, GGUF, kernels, CLI, TP, golden oracle)
cargo test --release --manifest-path rust/Cargo.toml

# End-to-end Rust vs Python golden oracle parity check
python scripts/run_golden_oracle.py --release
```

See [FEATURE-MAP.md](FEATURE-MAP.md) for the full verification matrix, [benchmarks/COLAB-L4-CUDA-BENCHMARK.md](benchmarks/COLAB-L4-CUDA-BENCHMARK.md) for the live Google Colab NVIDIA L4 CUDA report, and [benchmarks/BENCHMARK-REPORT.md](benchmarks/BENCHMARK-REPORT.md) for local CPU/iGPU captured outputs.

## Google Colab NVIDIA L4 (`cuda:0`) Verified Benchmark

Recorded `2026-12-26T03:22:03Z` on commit `67f6830` using Google Colab NVIDIA L4 (`23,034 MiB` VRAM, `sm_89`, Driver `580.82.07`, CUDA `13.0`, 12 vCPU Intel Xeon @ 2.20 GHz, 52 GiB RAM, Python `3.13.18`) in an isolated `uv` environment (`torch_present: False`, PyPI `fire-ai==0.2.0b6`, crates.io `fire-ai = "0.2.0-beta.6"`, zero `FIRE_*` env vars, auto-discovered `['cpu', 'igpu', 'cuda:0']`). Prompt: `"Explain what speculative decoding is in two short sentences."` (`22` prompt tokens, `64` generated tokens, `--device cuda:0 --temp 0 --repeat-penalty 1.0 --no-think --max-tokens 64`). Full report and captured output: [benchmarks/COLAB-L4-CUDA-BENCHMARK.md](benchmarks/COLAB-L4-CUDA-BENCHMARK.md).

- **Automated Verification:** `check_hygiene.py` (`169` files, `0` violations), `pytest python/tests -v` (`8 passed`), `cargo test --release` (`9/9 passed`), `run_golden_oracle.py --release` (`GOLDEN ORACLE PASS`, `cos=1.000000`, `max_abs_err=9.54e-07`, `igpu_zero_fb=True`), `compare_parity.py --min-accepted 1.5` (`PARITY PASS: cases=2 cross_device=1 errors=0`, 100% character-identical 64-token output across all 4 runs).

### Speculative Speedup & Runtime Telemetry (`cuda:0`)

| Runtime | Device | Plain Decode (tok/s) | DFlash2 Decode (tok/s) | Speedup | Accepted/Pass | Accept % | Text Parity | Fallbacks (Plain/DFlash2) | Peak Host/Dev MB (Plain / DFlash2) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| python | cuda:0 | 8.53 | 8.77 | 1.03x | 3.11 | 20.7% | exact | 0 / 0 | 0.5 / 1398.6 vs 7.8 / 1649.4 |
| rust | cuda:0 | 8.70 | 9.75 | 1.12x | 3.11 | 20.7% | exact | 0 / 0 | 0.0 / 1398.3 vs 0.0 / 1647.0 |

### Per-Run Latency Summary (`cuda:0`)

| Runtime | Device | Mode | Gen Tok | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | P50 (ms/tok) | P95 (ms/tok) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| python | cuda:0 | plain | 64 | 527.40 | 41.71 | 8.53 | 116.85 | 117.44 |
| python | cuda:0 | dflash2 | 64 | 519.38 | 42.36 | 8.77 | 99.34 | 197.69 |
| rust | cuda:0 | plain | 64 | 543.28 | 40.49 | 8.70 | 114.85 | 115.34 |
| rust | cuda:0 | dflash2 | 64 | 541.70 | 40.61 | 9.75 | 89.54 | 178.89 |

## Verified Local Benchmark & Golden Oracle

Recorded `2026-12-25T19:45:52.788461Z` on prompt `"Explain what speculative decoding is in two short sentences."` (`22` prompt tokens; `16` generated tokens on `cpu`, `32` generated tokens on `igpu`).

### Speculative Speedup & Runtime Telemetry

| Runtime | Device | Plain Decode (tok/s) | DFlash2 Decode (tok/s) | Speedup | Accepted/Pass | Accept % | Text Parity | Fallbacks (Plain/DFlash2) | Peak Host/Dev MB (Plain / DFlash2) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| python | cpu | 0.08 | 0.17 | 2.16x | 2.75 | 18.3% | exact | 0 / 0 | 955.8 / 0.0 vs 1217.9 / 0.0 |
| rust | cpu | 0.08 | 0.16 | 2.06x | 2.75 | 18.3% | exact | 0 / 0 | 1456.1 / 0.0 vs 1717.8 / 0.0 |
| python | igpu | 0.54 | 0.21 | 0.38x | 2.56 | 17.0% | exact | 0 / 0 | 0.5 / 1396.3 vs 7.8 / 1645.8 |
| rust | igpu | 0.53 | 0.21 | 0.40x | 2.56 | 17.0% | exact | 0 / 0 | 0.0 / 1396.1 vs 0.0 / 1645.1 |

### Per-Run Latency Summary

| Runtime | Device | Mode | Gen Tok | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | P50 (ms/tok) | P95 (ms/tok) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| python | cpu | plain | 16 | 18278.04 | 1.20 | 0.08 | 12333.47 | 13114.38 |
| python | cpu | dflash2 | 16 | 17538.47 | 1.25 | 0.17 | 5421.41 | 11372.14 |
| rust | cpu | plain | 16 | 17445.28 | 1.26 | 0.08 | 12555.86 | 12815.02 |
| rust | cpu | dflash2 | 16 | 18086.26 | 1.22 | 0.16 | 5815.33 | 12479.56 |
| python | igpu | plain | 32 | 19771.93 | 1.11 | 0.54 | 1837.23 | 1883.63 |
| python | igpu | dflash2 | 32 | 19908.88 | 1.11 | 0.21 | 4197.11 | 8170.00 |
| rust | igpu | plain | 32 | 18741.96 | 1.17 | 0.53 | 1844.50 | 1948.30 |
| rust | igpu | dflash2 | 32 | 18858.62 | 1.17 | 0.21 | 4076.16 | 8126.55 |

### Golden Oracle Parity

| Metric | Value |
| --- | --- |
| Passed | `True` |
| Plain Tokens Match | `True` |
| DFlash2 Tokens Match | `True` |
| Plain vs DFlash2 Match | `True` |
| Plain Logits Cosine | `1.000000` |
| Plain Logits Max Abs Err | `7.75e-07` |
| DFlash2 Logits Cosine | `1.000000` |
| DFlash2 Logits Max Abs Err | `7.75e-07` |
| iGPU Zero Fallback | `True` |
| iGPU Tokens Match | `True` |
