# LFM3-1.7B + DFlash2 Google Colab NVIDIA L4 (`cuda:0`) Benchmark Report

- **Commit:** `67f6830`
- **Recorded (UTC):** `2026-12-26T03:22:03Z`
- **Prompt:** `Explain what speculative decoding is in two short sentences.`
- **CLI Flags:** `--device cuda:0 --temp 0 --repeat-penalty 1.0 --no-think --max-tokens 64`
- **Runs Recorded:** `4` (`python` + `rust`, `plain` + `dflash2`)
- **Paired Speedups:** `2`

## Environment & Zero-PyTorch Isolation

| Property | Value |
| --- | --- |
| Platform | Google Colab |
| GPU | NVIDIA L4 (`23,034 MiB` VRAM, `sm_89`) |
| NVIDIA Driver / CUDA | Driver `580.82.07` / CUDA `13.0` |
| CPU | 12 vCPU Intel Xeon @ 2.20 GHz |
| Host RAM | `52 GiB` |
| Python | `3.13.18` |
| Isolation | Isolated `uv` virtual environment (`torch_present: False`) |
| Python Runtime Package | PyPI `fire-ai==0.2.0b6` |
| Rust Runtime Crate | crates.io `fire-ai = "0.2.0-beta.6"` |
| `FIRE_*` Env Vars | None (zero tuning overrides) |
| Auto-Discovered Devices | `['cpu', 'igpu', 'cuda:0']` |

## Automated Verification Suites

| Suite / Command | Result |
| --- | --- |
| `scripts/check_hygiene.py` | `HYGIENE OK: checked 169 files (0 violations)` |
| `pytest python/tests -v` | `8 passed in 4.42s` |
| `cargo test --release` | `9/9 passed` |
| `scripts/run_golden_oracle.py --release` | `GOLDEN ORACLE PASS` (`plain_cos=1.000000`, `plain_err=9.54e-07`, `dflash2_cos=1.000000`, `dflash2_err=9.54e-07`, `igpu_zero_fb=True`, `igpu_tok=True`) |
| `scripts/compare_parity.py --min-accepted 1.5` | `PARITY PASS: cases=2 cross_device=1 errors=0` (`py_cuda` `text_eq=True`, `rs_cuda` `text_eq=True`, `cross_device[cuda:0]` `text_equal=True`) |

## Per-Run Telemetry

| Runtime | Device | Mode | Prompt Tok | Gen Tok | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | P50 (ms/tok) | P95 (ms/tok) | Accepted/Pass | Accept % | Fallbacks | Peak Host/Dev (MB) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| python | cuda:0 | plain | 22 | 64 | 527.40 | 41.71 | 8.53 | 116.85 | 117.44 | n/a | n/a | 0 | 0.5 / 1398.6 |
| python | cuda:0 | dflash2 | 22 | 64 | 519.38 | 42.36 | 8.77 | 99.34 | 197.69 | 3.11 | 20.7% | 0 | 7.8 / 1649.4 |
| rust | cuda:0 | plain | 22 | 64 | 543.28 | 40.49 | 8.70 | 114.85 | 115.34 | n/a | n/a | 0 | 0.0 / 1398.3 |
| rust | cuda:0 | dflash2 | 22 | 64 | 541.70 | 40.61 | 9.75 | 89.54 | 178.89 | 3.11 | 20.7% | 0 | 0.0 / 1647.0 |

## Speculative Speedup (DFlash2 vs Plain)

| Runtime | Device | Plain Decode (tok/s) | DFlash2 Decode (tok/s) | Speedup | Plain P50 (ms/tok) | DFlash2 P50 (ms/tok) | Accepted/Pass | Accept % | Text Parity | Fallbacks (Plain/DFlash2) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| python | cuda:0 | 8.53 | 8.77 | 1.03x | 116.85 | 99.34 | 3.11 | 20.7% | exact | 0 / 0 |
| rust | cuda:0 | 8.70 | 9.75 | 1.12x | 114.85 | 89.54 | 3.11 | 20.7% | exact | 0 / 0 |

## Golden Oracle Parity

| Metric | Value |
| --- | --- |
| Golden Oracle Status | `GOLDEN ORACLE PASS` |
| Plain Logits Cosine | `1.000000` |
| Plain Logits Max Abs Err | `9.54e-07` |
| DFlash2 Logits Cosine | `1.000000` |
| DFlash2 Logits Max Abs Err | `9.54e-07` |
| iGPU Zero Fallback | `True` |
| iGPU Tokens Match | `True` |
| CUDA Parity Suite (`--min-accepted 1.5`) | `PARITY PASS: cases=2 cross_device=1 errors=0` |
| Python `cuda:0` Plain vs DFlash2 (`py_cuda`) | `text_eq=True` |
| Rust `cuda:0` Plain vs DFlash2 (`rs_cuda`) | `text_eq=True` |
| Cross-Runtime `cuda:0` (`cross_device[cuda:0]`) | `text_equal=True` |

## Captured Response

All 4 runs (`python/cuda:0/plain`, `python/cuda:0/dflash2`, `rust/cuda:0/plain`, `rust/cuda:0/dflash2`) produced 100% character-identical 64-token output:

```text
Speculative decoding uses a small, fast model to guess the next few tokens, then the larger model verifies and corrects them in parallel, speeding up generation. It trades a small chance of error for much faster output by leveraging parallel verification.</think>Speculative decoding uses a small, fast model
```
