# superfast-blackwell

**English** | [简体中文](README.zh-CN.md)

[Basalt](https://github.com/jesdga95/basalt) is currently our fastest local LLM inference baseline on NVIDIA Blackwell. **superfast-blackwell** is a bare-metal, zero-framework C++20/CUDA engine for `sm_121a`. It runs `Qwen4-35B-A3B-Uncensored-1.8-NVFP4.basalt` + **DFlash2** across a native **1M (`1,048,576`-token)** context window without Basalt, vLLM, TensorRT-LLM, llama.cpp, PyTorch or cuBLAS.

## NVFP4 + DFlash2 @ 1M Context vs Basalt 0.10.0 (RTX Spark N1X · 6144 CUDA · 120 GiB)

Both engines served 151 identical streaming HTTP requests at temperature zero with 64 slots and prompts up to `32k`, measuring E2E over the full request including TTFT and reporting concurrent throughput as batch wall rate / sum of per-stream E2E rates ([Report](bench/results/paired_1m/comparison.md) · [Greedy parity](bench/results/paired_1m/parity.json) · [Single-slot Basalt](bench/results/paired_1m/comparison.md#concurrent-requests-including-the-single-slot-baseline) · [JSON](bench/results/paired_1m/comparison.json)).

| Workload | superfast-blackwell (1M) | Basalt 0.10.0 (1M) | Speedup |
| --- | ---: | ---: | ---: |
| Cold startup to ready, s | **1.43** | 23.96 | **16.78×** |
| Peak memory, GiB | **53.28** | 67.33 | **1.26×** |
| Story (`C=1`) TTFT, ms | **65.65** | 211.10 | **3.22×** |
| Story (`C=1`) E2E / decode, tok/s | **76.77** / **78.04** | 64.16 / 67.49 | **1.20×** / **1.16×** |
| Story cached repeat TTFT, ms | **2.01** | 76.06 | **37.83×** |
| Story [20 repeats](bench/results/paired_1m/repeats.json) TTFT p50 / p95, ms | **1.59** / **2.42** | 40.56 / 59.97 | **25.47×** / **24.83×** |
| Short chat (`C=1`) TTFT, ms / E2E, tok/s | **76.85** / **99.53** | 269.64 / 83.03 | **3.51×** / **1.20×** |
| Code rename (`C=1`) cold / cached E2E, tok/s | **395.08** / **528.73** | 214.83 / 251.33 | **1.84×** / **2.10×** |
| Code rename (`C=1`) cold / cached decode, tok/s | **532.06** / **530.08** | 259.02 / 257.90 | **2.05×** / **2.06×** |
| C++20 refactor (`C=1` cold) E2E / decode, tok/s | **368.19** / **523.99** | 209.79 / 267.71 | **1.76×** / **1.96×** |
| New Python (`C=1` cold) E2E / decode, tok/s | **116.44** / **120.17** | 94.84 / 104.09 | **1.23×** / **1.15×** |
| New C++20 (`C=1` cold) E2E / decode, tok/s | **122.74** / **124.67** | 111.06 / 114.79 | **1.11×** / **1.09×** |
| Structured JSON/SQL (`C=1` cold) E2E / decode, tok/s | **121.88** / **124.25** | 104.17 / 108.07 | **1.17×** / **1.15×** |
| Reasoning (`C=1` cold) E2E / decode, tok/s | 178.38 / 182.20 | **183.81** / **193.43** | 0.97× / 0.94× |
| Cold E2E geometric mean (`C=1`), tok/s | **155.70** | 121.80 | **1.28×** |
| `C=1` wall / sum, tok/s | **92.53** / **92.55** | 70.59 / 70.61 | **1.31×** / **1.31×** |
| `C=2` wall / sum, tok/s | **97.64** / 97.82 | 93.59 / **103.82** | **1.04×** / 0.94× |
| `C=4` wall / sum, tok/s | **143.17** / **143.42** | 124.79 / 142.00 | **1.15×** / **1.01×** |
| `C=8` wall / sum, tok/s | **194.02** / **196.84** | 148.81 / 169.72 | **1.30×** / **1.16×** |
| `C=16` wall / sum, tok/s | **233.36** / **235.43** | 173.22 / 193.76 | **1.35×** / **1.22×** |
| `C=32` wall / sum, tok/s | **330.74** / **331.09** | 195.91 / 220.32 | **1.69×** / **1.50×** |
| `C=64` wall / sum, tok/s | **429.75** / **430.41** | 217.19 / 244.16 | **1.98×** / **1.76×** |
| `511` cold / repeat TTFT, ms | **328.59** / **1.17** | 433.90 / 57.68 | **1.32×** / **49.21×** |
| Cold prefill `7.5k` / `29.3k`, tok/s | 2,329.57 / 2,345.32 | **3,424.16** / **3,458.40** | 0.68× / 0.68× |
| Cold prefill `32k`, tok/s | 2,429.99 | **3,396.00** | 0.72× |
| `7.5k` cold TTFT, ms / E2E, tok/s | 3,217.76 / 9.03 | **2,189.15** / **12.44** | 0.68× / 0.73× |
| `7.5k` exact repeat TTFT, ms / E2E, tok/s | **1.42** / **98.13** | 51.39 / 72.77 | **36.32×** / **1.35×** |
| `7.5k` changed question TTFT, ms / E2E, tok/s | **53.36** / **82.82** | 2,157.97 / 12.69 | **40.44×** / **6.53×** |
| `7.5k` follow-up TTFT, ms / E2E, tok/s | **58.92** / **83.32** | 165.21 / 75.78 | **2.80×** / **1.10×** |
| `29.3k` cold TTFT, ms / E2E, tok/s | 12,494.24 / 2.50 | **8,472.99** / **3.58** | 0.68× / 0.70× |
| `29.3k` exact repeat TTFT, ms / E2E, tok/s | **4.06** / **102.64** | 53.42 / 57.16 | **13.16×** / **1.80×** |
| `29.3k` [20 repeats](bench/results/paired_1m/repeats.json) TTFT p50 / p95, ms | **1.95** / **2.23** | 30.09 / 36.65 | **15.43×** / **16.45×** |
| `29.3k` changed question TTFT, ms / E2E, tok/s | **56.89** / **66.89** | 8,435.85 / 3.58 | **148.29×** / **18.68×** |
| `29.3k` follow-up TTFT, ms / E2E, tok/s | **57.99** / **90.69** | 178.38 / 72.09 | **3.08×** / **1.26×** |
| `32k` cold TTFT, ms / E2E, tok/s | 13,485.22 / 2.32 | **9,649.29** / **3.19** | 0.72× / 0.73× |
| `32k` exact repeat TTFT, ms / E2E, tok/s | **1.69** / **91.14** | 53.50 / 75.62 | **31.60×** / **1.21×** |
| `32k` changed question TTFT, ms / E2E, tok/s | **53.60** / **80.64** | 9,988.23 / 3.10 | **186.34×** / **25.99×** |
| `32k` follow-up TTFT, ms / E2E, tok/s | **62.90** / **95.92** | 175.93 / 66.07 | **2.80×** / **1.45×** |
| Deterministic accuracy | 5/5 | 5/5 | — |
| [Live agent tool calls](bench/results/live_agent_tools.json) | 13/13 | — | — |

## Core Optimizations over Basalt

1. **Shared 1M KV pool**
   The 64 slots share `1,077,248` tokens of physical INT8 KV storage in 64-token pages. Idle slots retain just two pages each, so one request can use the full context window.
2. **Prefix caching for document Q&A**
   The engine checkpoints GDN state and copy-on-write QSA pages before a question or at a turn boundary. Exact repeats reuse the final hidden vector or the full target’s saved greedy result.
3. **Tensor Core prefill**
   HC8 fuses normalization and injection. Q6_K uses a shared weight tile at 128 rows and independent 64-row tiles for longer inputs. CUDA graphs overlap expert routing and shared-expert work.
4. **Target-verified DFlash2 and Copy/SAM**
   DFlash2 can extend a confident block from 7 to 14 proposals. Copy/SAM can propose up to 31 tokens for identifier edits. The 40-layer target verifies every proposal while a separate thread streams accepted tokens over SSE.

## Quickstart

Use ARM64 Linux, CUDA 13 and a C++20 compiler. Put the model pack in `../models/Qwen4-35B-A3B-Uncensored-Basalt/` or set `SF_MODEL`. Tokenizer tests use the Basalt checkout at `../basalt` and Python’s `regex` package.

```bash
source scripts/env_cuda.sh && ./scripts/gpu_guard.sh check && make -j8 all && make audit

./scripts/gpu_guard.sh check && SF_TEST_1M=1 make -j8 check

./scripts/gpu_guard.sh check && ./bin/superfast serve --model "$SF_MODEL" \
    --alias qwen4-35b-a3b --host 127.0.0.1 --port 8000 --kv int8 \
    --max-context 1048576 --kv-pool-tokens 1048576 --max-running 64 \
    --drafter hybrid --spec 32 --spec-chain 31 --two-block-df \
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
    --spec 32 --spec-chain 31 --two-block-df --suites decode --check-parity \
    --json-out bench/results/paired_1m/parity.json
./scripts/gpu_guard.sh check && python3 -B bench/bench_1m_vs_basalt.py
python3 -B bench/bench_1m_vs_basalt.py --run repeats
```

For the live tool checks, restart Superfast with the Quickstart command and run this in another terminal with Claude Code and Codex installed.

```bash
python3 -B bench/verify_live_agent_tools.py --claude --codex \
    --report bench/results/live_agent_tools.json
```
