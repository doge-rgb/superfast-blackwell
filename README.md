# superfast-blackwell

**English** | [Simplified Chinese](README.zh-CN.md)

[Basalt](https://github.com/jesdga95/basalt) is currently our fastest local LLM inference baseline on NVIDIA Blackwell. **superfast-blackwell** is a bare-metal, zero-framework C++20/CUDA engine for `sm_121a`. It runs `Qwen4-35B-A3B-Uncensored-1.8-NVFP4.basalt` + **DFlash2** across a native **1M (`1,048,576`-token)** context window without Basalt, vLLM, TensorRT-LLM, llama.cpp, PyTorch or cuBLAS.

## NVFP4 + DFlash2 @ 1M Context vs Basalt 0.10.0 (RTX Spark N1X · 6144 CUDA · 120 GiB)

Both engines served 151 identical streaming HTTP requests at temperature zero with 64 slots and prompts up to `32k`, measuring E2E over the full request including TTFT and reporting concurrent throughput as batch wall rate / sum of per-stream E2E rates ([Report](bench/results/paired_1m/comparison.md) · [Greedy parity](bench/results/paired_1m/parity.json) · [Tuning](bench/results/paired_1m/tuning.md) · [Single-slot Basalt](bench/results/paired_1m/comparison.md#concurrent-requests-including-the-single-slot-baseline) · [JSON](bench/results/paired_1m/comparison.json)).

| Workload | superfast-blackwell (1M) | Basalt 0.10.0 (1M) | Speedup |
| --- | ---: | ---: | ---: |
| Cold startup to ready, s | **1.43** | 23.96 | **16.70×** |
| Peak memory, GiB | **55.55** | 67.33 | **1.21×** |
| Story (`C=1`) TTFT, ms | **63.74** | 211.10 | **3.31×** |
| Story (`C=1`) E2E / decode, tok/s | **76.49** / **77.71** | 64.16 / 67.49 | **1.19×** / **1.15×** |
| Story cached repeat TTFT, ms | **1.49** | 76.06 | **51.08×** |
| Story [20 repeats](bench/results/paired_1m/repeats.json) TTFT p50 / p95, ms | **1.76** / **2.53** | 44.08 / 63.38 | **24.99×** / **25.05×** |
| Short chat (`C=1`) TTFT, ms / E2E, tok/s | **72.51** / **105.82** | 269.64 / 83.03 | **3.72×** / **1.27×** |
| Code rename (`C=1`) cold / cached E2E, tok/s | **447.01** / **534.45** | 214.83 / 251.33 | **2.08×** / **2.13×** |
| Code rename (`C=1`) cold / cached decode, tok/s | **589.95** / **535.58** | 259.02 / 257.90 | **2.28×** / **2.08×** |
| C++20 refactor (`C=1` cold) E2E / decode, tok/s | **381.34** / **540.28** | 209.79 / 267.71 | **1.82×** / **2.02×** |
| New Python (`C=1` cold) E2E / decode, tok/s | **116.43** / **120.11** | 94.84 / 104.09 | **1.23×** / **1.15×** |
| New C++20 (`C=1` cold) E2E / decode, tok/s | **128.13** / **130.17** | 111.06 / 114.79 | **1.15×** / **1.13×** |
| Structured JSON/SQL (`C=1` cold) E2E / decode, tok/s | **125.71** / **128.07** | 104.17 / 108.07 | **1.21×** / **1.19×** |
| Reasoning (`C=1` cold) E2E / decode, tok/s | **192.45** / **197.10** | 183.81 / 193.43 | **1.05×** / **1.02×** |
| Cold E2E geometric mean (`C=1`), tok/s | **162.99** | 121.80 | **1.34×** |
| `C=1` wall / sum, tok/s | **78.02** / **78.05** | 70.59 / 70.61 | **1.11×** / **1.11×** |
| `C=2` wall / sum, tok/s | **101.66** / **105.45** | 93.59 / 103.82 | **1.09×** / **1.02×** |
| `C=4` wall / sum, tok/s | **131.71** / 141.40 | 124.79 / **142.00** | **1.06×** / 0.996× |
| `C=8` wall / sum, tok/s | **189.56** / **214.33** | 148.81 / 169.72 | **1.27×** / **1.26×** |
| `C=16` wall / sum, tok/s | **247.33** / **284.91** | 173.22 / 193.76 | **1.43×** / **1.47×** |
| `C=32` wall / sum, tok/s | **340.91** / **341.50** | 195.91 / 220.32 | **1.74×** / **1.55×** |
| `C=64` wall / sum, tok/s | **424.52** / **425.02** | 217.19 / 244.16 | **1.95×** / **1.74×** |
| `511` cold / repeat TTFT, ms | **272.05** / **3.01** | 433.90 / 57.68 | **1.59×** / **19.19×** |
| Cold prefill `7.5k` / `29.3k`, tok/s | 2,924.75 / 3,020.46 | **3,424.16** / **3,458.40** | 0.85× / 0.87× |
| Cold prefill `32k`, tok/s | 2,704.02 | **3,396.00** | 0.80× |
| `7.5k` cold TTFT, ms / E2E, tok/s | 2,562.95 / 10.91 | **2,189.15** / **12.44** | 0.85× / 0.88× |
| `7.5k` exact repeat TTFT, ms / E2E, tok/s | **1.11** / **90.77** | 51.39 / 72.77 | **46.45×** / **1.25×** |
| `7.5k` changed question TTFT, ms / E2E, tok/s | **55.44** / **71.94** | 2,157.97 / 12.69 | **38.92×** / **5.67×** |
| `7.5k` follow-up TTFT, ms / E2E, tok/s | **57.11** / **101.98** | 165.21 / 75.78 | **2.89×** / **1.35×** |
| `29.3k` cold TTFT, ms / E2E, tok/s | 9,701.50 / 3.18 | **8,472.99** / **3.58** | 0.87× / 0.89× |
| `29.3k` exact repeat TTFT, ms / E2E, tok/s | **2.02** / **81.99** | 53.42 / 57.16 | **26.49×** / **1.43×** |
| `29.3k` [20 repeats](bench/results/paired_1m/repeats.json) TTFT p50 / p95, ms | **2.21** / **3.87** | 28.44 / 34.13 | **12.86×** / **8.82×** |
| `29.3k` changed question TTFT, ms / E2E, tok/s | **55.60** / **66.38** | 8,435.85 / 3.58 | **151.73×** / **18.54×** |
| `29.3k` follow-up TTFT, ms / E2E, tok/s | **60.79** / **90.56** | 178.38 / 72.09 | **2.93×** / **1.26×** |
| `32k` cold TTFT, ms / E2E, tok/s | 12,118.62 / 2.54 | **9,649.29** / **3.19** | 0.80× / 0.80× |
| `32k` exact repeat TTFT, ms / E2E, tok/s | **4.07** / 69.56 | 53.50 / **75.62** | **13.14×** / 0.92× |
| `32k` changed question TTFT, ms / E2E, tok/s | **61.90** / **77.74** | 9,988.23 / 3.10 | **161.35×** / **25.06×** |
| `32k` follow-up TTFT, ms / E2E, tok/s | **63.37** / **80.25** | 175.93 / 66.07 | **2.78×** / **1.21×** |
| Deterministic accuracy | 5/5 | 5/5 | — |
| [Live agent tool calls](bench/results/live_agent_tools.json) | 13/13 | — | — |

## Core Optimizations over Basalt

1. **Shared 1M KV pool**
   The 64 slots share `1,077,248` tokens of physical INT8 KV storage in 64-token pages. Idle slots retain just two pages each, so one request can use the full context window.
2. **Prefix caching for document Q&A**
   The engine checkpoints GDN state and copy-on-write QSA pages before a question or at a turn boundary. Exact repeats reuse the final hidden vector or the full target’s saved greedy result.
3. **Tensor Core prefill**
   The GPU packs HC8 into FP16 tiles and caches INT8 attention projections for prefill above 256 rows. Verification and shorter slices retain Q6_K. From 512 rows, BF16 residuals and expert outputs reduce memory traffic. Quantization changes rounding. Use `--scalar-order` for the original one-row reductions.
4. **Target-verified DFlash2 and Copy/SAM**
   One DFlash2 block runs across up to 16 slots. When the last 32 tokens fit the compact vocabulary, the draft screens 98,624 rows and rescores candidates in Q8_0. Otherwise it screens the full vocabulary. Copy/SAM proposes up to 31 tokens for edits. The target verifies every proposal against all 248,320 rows.

## Quickstart

Use ARM64 Linux, CUDA 13 and a C++20 compiler. Put the model pack in `../models/Qwen4-35B-A3B-Uncensored-Basalt/` or set `SF_MODEL`. Tokenizer tests use the Basalt checkout at `../basalt` and Python’s `regex` package.

```bash
source scripts/env_cuda.sh && ./scripts/gpu_guard.sh check && make -j8 all && make audit

./scripts/gpu_guard.sh check && SF_TEST_1M=1 make -j8 check

./scripts/gpu_guard.sh check && ./bin/superfast serve --model "$SF_MODEL" \
    --alias qwen4-35b-a3b --host 127.0.0.1 --port 8000 --kv int8 \
    --max-context 1048576 --kv-pool-tokens 1048576 --max-running 64 \
    --drafter hybrid --spec 32 --spec-chain 31 --no-two-block-df \
    --vram-reserve-mib 24576 --fit-max-tokens
```

- **Endpoints** include `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/messages`, `/v1/messages/count_tokens`, `/v1/models`, `/tokenize`, `/detokenize`, `/health` and `/metrics`.
- **Tools and agents** can use `qwen4-35b-a3b` through Anthropic Messages (Claude Code) or OpenAI Chat and Responses (Orca and Codex). Clients execute tools and send the results back.

## Reproduce Benchmarks

Stop both servers first. The harness runs Basalt 0.10.0 with 64 slots and one slot, then starts Superfast on the same idle GPU.

```bash
source scripts/env_cuda.sh
python3 -B bench/test_1m.py
./scripts/gpu_guard.sh check && ./bin/superfast-bench --model "$SF_MODEL" \
    --max-context 1048576 --kv-pool-tokens 1048576 --max-running 64 \
    --spec 32 --spec-chain 31 --no-two-block-df --suites decode --check-parity \
    --json-out bench/results/paired_1m/parity.json
./scripts/gpu_guard.sh check && python3 -B bench/bench_1m_vs_basalt.py
python3 -B bench/bench_1m_vs_basalt.py --run repeats
```

For the live tool checks, restart Superfast with the Quickstart command and run this in another terminal with Claude Code and Codex installed.

```bash
python3 -B bench/verify_live_agent_tools.py --claude --codex \
    --report bench/results/live_agent_tools.json
```
