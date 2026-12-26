# LFM3-1.7B + DFlash2 Benchmark Report

- **Generated (UTC):** `2026-12-25T19:45:52.788461Z`
- **Prompt:** `Explain what speculative decoding is in two short sentences.`
- **Runs Recorded:** `8`
- **Paired Speedups:** `4`

## Per-Run Telemetry

| Runtime | Device | Mode | Prompt Tok | Gen Tok | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | P50 (ms/tok) | P95 (ms/tok) | Accepted/Pass | Accept % | Fallbacks | Peak Host/Dev (MB) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| python | cpu | plain | 22 | 16 | 18278.04 | 1.20 | 0.08 | 12333.47 | 13114.38 | n/a | n/a | 0 | 955.8 / 0.0 |
| python | cpu | dflash2 | 22 | 16 | 17538.47 | 1.25 | 0.17 | 5421.41 | 11372.14 | 2.75 | 18.3% | 0 | 1217.9 / 0.0 |
| rust | cpu | plain | 22 | 16 | 17445.28 | 1.26 | 0.08 | 12555.86 | 12815.02 | n/a | n/a | 0 | 1456.1 / 0.0 |
| rust | cpu | dflash2 | 22 | 16 | 18086.26 | 1.22 | 0.16 | 5815.33 | 12479.56 | 2.75 | 18.3% | 0 | 1717.8 / 0.0 |
| python | igpu | plain | 22 | 32 | 19771.93 | 1.11 | 0.54 | 1837.23 | 1883.63 | n/a | n/a | 0 | 0.5 / 1396.3 |
| python | igpu | dflash2 | 22 | 32 | 19908.88 | 1.11 | 0.21 | 4197.11 | 8170.00 | 2.56 | 17.0% | 0 | 7.8 / 1645.8 |
| rust | igpu | plain | 22 | 32 | 18741.96 | 1.17 | 0.53 | 1844.50 | 1948.30 | n/a | n/a | 0 | 0.0 / 1396.1 |
| rust | igpu | dflash2 | 22 | 32 | 18858.62 | 1.17 | 0.21 | 4076.16 | 8126.55 | 2.56 | 17.0% | 0 | 0.0 / 1645.1 |

## Speculative Speedup (DFlash2 vs Plain)

| Runtime | Device | Plain Decode (tok/s) | DFlash2 Decode (tok/s) | Speedup | Accepted/Pass | Accept % | Text Parity | Fallbacks (Plain/DFlash2) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| python | cpu | 0.08 | 0.17 | 2.16x | 2.75 | 18.3% | exact | 0 / 0 |
| python | igpu | 0.54 | 0.21 | 0.38x | 2.56 | 17.0% | exact | 0 / 0 |
| rust | cpu | 0.08 | 0.16 | 2.06x | 2.75 | 18.3% | exact | 0 / 0 |
| rust | igpu | 0.53 | 0.21 | 0.40x | 2.56 | 17.0% | exact | 0 / 0 |

## Golden Oracle Parity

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

## Captured Responses

### python / cpu / plain (`py_cpu_plain.txt`)

```text
﻿Speculative decoding uses a small, fast model to guess the next few
```

### python / cpu / dflash2 (`py_cpu_dflash2.txt`)

```text
﻿Speculative decoding uses a small, fast model to guess the next few
```

### rust / cpu / plain (`rs_cpu_plain.txt`)

```text
﻿Speculative decoding uses a small, fast model to guess the next few
```

### rust / cpu / dflash2 (`rs_cpu_dflash2.txt`)

```text
﻿Speculative decoding uses a small, fast model to guess the next few
```

### python / igpu / plain (`py_igpu_plain.txt`)

```text
﻿Speculative decoding uses a small, fast model to guess the next few tokens, then the larger model verifies and corrects them in parallel, spe
```

### python / igpu / dflash2 (`py_igpu_dflash2.txt`)

```text
﻿Speculative decoding uses a small, fast model to guess the next few tokens, then the larger model verifies and corrects them in parallel, spe
```

### rust / igpu / plain (`rs_igpu_plain.txt`)

```text
﻿Speculative decoding uses a small, fast model to guess the next few tokens, then the larger model verifies and corrects them in parallel, spe
```

### rust / igpu / dflash2 (`rs_igpu_dflash2.txt`)

```text
﻿Speculative decoding uses a small, fast model to guess the next few tokens, then the larger model verifies and corrects them in parallel, spe
```
