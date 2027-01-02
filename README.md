# superfast-blackwell

**English** | [简体中文](README.zh-CN.md)

[Basalt](https://github.com/jesdga95/basalt) is the fastest open-source framework for local LLM inference on NVIDIA Blackwell. **superfast-blackwell** defaults to **Zero-CUDA Direct-Blackwell**, driving `sm_121a` directly through OpenRM/UVM, GPFIFO, QMD v5.0 and user-mode MMIO doorbells without `libcudart` or `libcuda.so.1` (while keeping a standard `BACKEND=cuda` mode side-by-side). It runs **Qwen4-35B-A3B NVFP4 + DFlash2** with a native **1M-token (1,048,576) context**, 64 concurrent slots, INT8 KV, and 100% compatibility across all 28 OpenAPI paths and 79 server flags from Basalt 0.10.0.

<!-- paired-table -->

| Workload | Zero-CUDA Direct | CUDA Graph | Basalt 0.10.0 | Speedup vs CUDA / Basalt |
| --- | ---: | ---: | ---: | ---: |
| Startup to ready, s | **2.01** | 2.12 | 23.96 | 1.052× / 11.91× |
| Peak memory, GiB | 57.21 | **56.99** | 67.33 | 0.996× / 1.18× |
| Cold C1 geomean E2E, tok/s | **210.54** | 177.36 | 121.80 | 1.19× / 1.73× |
| Story · first E2E, tok/s | **100.61** | 82.45 | 64.16 | 1.22× / 1.57× |
| Story · first TTFT, ms | 64.61 | **63.58** | 211.10 | 0.984× / 3.27× |
| Story · cached repeat E2E, tok/s | **102.62** | 84.33 | 69.25 | 1.22× / 1.48× |
| Story · cached repeat TTFT, ms | 1.96 | **1.49** | 76.06 | 0.76× / 38.87× |
| Short chat E2E, tok/s | **124.48** | 103.60 | 83.03 | 1.20× / 1.50× |
| Short chat TTFT, ms | **73.42** | 75.17 | 269.64 | 1.024× / 3.67× |
| Code Rename · first E2E, tok/s | **624.03** | 500.32 | 214.83 | 1.25× / 2.90× |
| Code Rename · first TTFT, ms | **252.46** | 253.55 | 477.67 | 1.004× / 1.89× |
| Code Rename · cached repeat E2E, tok/s | **843.82** | 578.86 | 251.33 | 1.46× / 3.36× |
| Code Rename · cached repeat TTFT, ms | 2.66 | **2.11** | 62.78 | 0.79× / 23.63× |
| Refactor E2E, tok/s | **567.73** | 483.52 | 209.79 | 1.17× / 2.71× |
| Python E2E, tok/s | **160.89** | 125.00 | 94.84 | 1.29× / 1.70× |
| Long code E2E, tok/s | **163.48** | 139.58 | 111.06 | 1.17× / 1.47× |
| JSON / SQL E2E, tok/s | **156.61** | 135.91 | 104.17 | 1.15× / 1.50× |
| Reasoning E2E, tok/s | **211.23** | 199.87 | 183.81 | 1.057× / 1.149× |
| C=1 E2E, tok/s | **116.73** | 102.86 | 70.59 | 1.135× / 1.65× |
| C=2 E2E, tok/s | **151.32** | 132.35 | 93.59 | 1.143× / 1.62× |
| C=4 E2E, tok/s | **206.88** | 174.40 | 124.79 | 1.19× / 1.66× |
| C=8 E2E, tok/s | **244.07** | 212.87 | 148.81 | 1.147× / 1.64× |
| C=16 E2E, tok/s | **333.22** | 283.18 | 173.22 | 1.18× / 1.92× |
| C=32 E2E, tok/s | **432.64** | 381.25 | 195.91 | 1.135× / 2.21× |
| C=64 E2E, tok/s | **537.76** | 458.49 | 217.19 | 1.17× / 2.48× |
| Accuracy | 5/5 | 5/5 | 5/5 | — |
| Agent tool calls | 13/13 | — | — | — |
| Outputs matching Direct | — | 137/137, 137/137 | 3/137 | — |

<!-- /paired-table -->

## Cross-Device Comparison vs Apple M5 Max (128 GiB)

<!-- m5-table -->

| Workload | N1X Zero-CUDA | N1X CUDA 8d73939 | M5 MLX-8bit | M5 BF16 LL12 | Zero-CUDA Speedup (CUDA / 8-bit / BF16) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Startup to ready (portable), s | 1.88 | **1.63** | 1.65 | 4.45 | 0.871× / 0.877× / 2.37× |
| Peak process RSS (portable), GiB | 57.50 | **57.04** | 59.71 | 65.83 | 0.992× / 1.038× / 1.145× |
| llm/C1 E2E, tok/s | 159.31 | **160.23** | 133.70 | 54.00 | 0.994× / 1.19× / 2.95× |
| llm/C1 TTFT, ms | 63.95 | **56.84** | 68.58 | 186.93 | 0.889× / 1.072× / 2.92× |
| sf/C1 E2E, tok/s | 115.84 | 113.82 | **131.42** | 53.72 | 1.018× / 0.881× / 2.16× |
| sf/C1 TTFT, ms | 74.16 | **66.25** | 101.00 | 262.43 | 0.893× / 1.36× / 3.54× |
| Story · first TTFT, ms | 60.07 | **57.62** | 69.85 | 95.63 | 0.959× / 1.16× / 1.59× |
| Story ×3 E2E, tok/s | 101.80 | 101.06 | **125.79** | 47.82 | 1.007× / 0.81× / 2.13× |
| Story ×3 TTFT, ms | 3.79 | 2.70 | **2.07** | 4.65 | 0.71× / 0.55× / 1.23× |
| Code Rename · first E2E, tok/s | **631.79** | 582.41 | 248.63 | 153.34 | 1.085× / 2.54× / 4.12× |
| Code Rename · first TTFT, ms | 244.75 | **233.74** | 556.26 | 1,263.46 | 0.955× / 2.27× / 5.16× |
| Code Rename · cached repeat E2E, tok/s | **839.69** | 756.04 | 314.14 | 210.25 | 1.111× / 2.67× / 3.99× |
| Code Rename · cached repeat TTFT, ms | 3.04 | 2.50 | **2.28** | 4.26 | 0.82× / 0.75× / 1.40× |
| llm/C2 E2E, tok/s | 193.53 | **208.70** | 175.35 | 65.16 | 0.927× / 1.104× / 2.97× |
| llm/C2 TTFT, ms | **36.16** | 73.08 | 42.26 | 106.21 | 2.02× / 1.17× / 2.94× |
| llm/C4 E2E, tok/s | 284.92 | **292.62** | 220.68 | 86.59 | 0.974× / 1.29× / 3.29× |
| llm/C4 TTFT, ms | 44.25 | 71.13 | **42.68** | 110.41 | 1.61× / 0.965× / 2.50× |
| llm/C8 E2E, tok/s | 269.23 | **287.93** | 260.67 | 107.42 | 0.935× / 1.033× / 2.51× |
| llm/C8 TTFT, ms | 83.24 | 79.55 | **75.62** | 126.29 | 0.956× / 0.908× / 1.52× |
| llm/C16 E2E, tok/s | 366.13 | **431.66** | 342.85 | 130.38 | 0.85× / 1.068× / 2.81× |
| llm/C16 TTFT, ms | **191.20** | 315.88 | 568.83 | 758.82 | 1.65× / 2.98× / 3.97× |
| sf/C2 E2E, tok/s | 148.47 | **157.60** | 144.93 | 57.19 | 0.942× / 1.024× / 2.60× |
| sf/C2 TTFT, ms | 33.15 | **31.41** | 45.82 | 111.45 | 0.948× / 1.38× / 3.36× |
| sf/C4 E2E, tok/s | 213.45 | **218.12** | 210.19 | 88.09 | 0.979× / 1.016× / 2.42× |
| sf/C4 TTFT, ms | **48.81** | 80.51 | 50.91 | 129.47 | 1.65× / 1.043× / 2.65× |
| sf/C8 E2E, tok/s | 246.82 | **287.87** | 233.05 | 102.12 | 0.857× / 1.059× / 2.42× |
| sf/C8 TTFT, ms | 143.43 | **88.72** | 114.11 | 275.25 | 0.62× / 0.80× / 1.92× |
| sf/C16 E2E, tok/s | 328.75 | **394.39** | 303.04 | 115.77 | 0.83× / 1.085× / 2.84× |
| sf/C16 TTFT, ms | 408.72 | **386.52** | 668.92 | 1,621.33 | 0.946× / 1.64× / 3.97× |
| 7.5K cold TTFT, ms | 2,085.81 | **1,880.05** | 5,412.49 | 7,984.18 | 0.901× / 2.59× / 3.83× |
| 7.5K cold prefill, tok/s | 3,631.69 | **4,029.14** | 1,399.54 | 948.75 | 0.901× / 2.59× / 3.83× |
| 29.3K cold TTFT, ms | 7,775.29 | **7,188.70** | 20,980.17 | 32,190.36 | 0.925× / 2.70× / 4.14× |
| 29.3K cold prefill, tok/s | 3,777.74 | **4,086.00** | 1,400.04 | 912.48 | 0.925× / 2.70× / 4.14× |
| 127.5K cold TTFT, ms | 37,610.89 | **35,002.43** | 126,614.49 | 159,703.61 | 0.931× / 3.37× / 4.25× |
| 127.5K cold prefill, tok/s | 3,390.35 | **3,643.00** | 1,007.10 | 798.44 | 0.931× / 3.37× / 4.25× |
| 29.3K exact repeat TTFT, ms | 2.66 | 3.10 | **2.10** | 4.31 | 1.17× / 0.79× / 1.62× |
| 127.5K exact repeat TTFT, ms | 5.74 | **1.56** | 2.87 | 3.67 | 0.27× / 0.50× / 0.64× |
| 7.5K changed question TTFT, ms | 52.28 | **46.45** | 372.02 | 368.14 | 0.889× / 7.12× / 7.04× |
| 29.3K changed question TTFT, ms | 50.91 | **48.47** | 164.14 | 325.58 | 0.952× / 3.22× / 6.39× |
| 127.5K changed question TTFT, ms | 65.94 | **56.75** | 202.00 | 325.30 | 0.861× / 3.06× / 4.93× |
| 29.3K follow-up TTFT, ms | 56.39 | **55.49** | 70.41 | 167.71 | 0.984× / 1.25× / 2.97× |
| Outputs matching Zero-CUDA | — | 32/80 | 2/80 | 2/80 | — |

<!-- /m5-table -->

## Physical Roofline Analysis

![GB10B Physical Roofline Analysis](docs/assets/roofline-en.svg)

| Regime / Traffic | Physical Floor (`250 GB/s` sustained / `273 GB/s` peak) | Measured (Zero-CUDA Direct) | Bandwidth Utilization (sustained / peak) |
| :--- | ---: | ---: | ---: |
| Non-routed baseline (`2.39–2.46 GB/step`) | `9.56–9.82 ms` / `8.75–9.00 ms` | `~9.55 ms` (pre-swizzled + 100% PDL) | — |
| `M=8` (`U ≈ 24–28` unique experts/layer, `4.1–4.4 GB/step`) | **`16.4–17.6 ms/step`** / `15.0–16.1 ms/step` | `Story` **`18.3–18.6 ms/step`** | **`~89%–96%`** / `~81%–88%` |
| `M=12` (`U ≈ 34` unique experts/layer, `4.8–4.9 GB/step`) | **`19.2–19.6 ms/step`** / `17.6–17.9 ms/step` | `Python` / `Long code` **`20.7–21.5 ms`**; `Reasoning` **`23.3 ms`** | **`~84%–93%`** / `~77%–85%` |
| Wide batch `C=32..64` (`60 MiB/slot` GDN state + experts) | Bounded by `3.84 GiB` GDN state R/W + routed experts | `C=32` **`432.64`** (`70.8 ms/step`); `C=64` **`537.76 tok/s`** (`113.2 ms/step`) | 8-CTA/SM coalesced GDN (`2.48×` Basalt) |
| Single-stream E2E (`accepted_toks ÷ step_ms`) | Open-ended lossless cannot reach `500 tok/s` (`M≈20` @ `≥95%` accept) | Cold C1 geomean **`210.54`**; open-ended **`100.6–211.2`**; code edits **`568–844 tok/s`** | Entropy-limited on prose; edits & `C=64` exceed `500` |
