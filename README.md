# superfast-blackwell

[Basalt](https://github.com/jesdga95/basalt) v0.10.0 is the fastest local inference framework in our matched single-stream tests on this RTX Spark N1X. Superfast is a bare-metal C++20/CUDA `sm_121a` engine for **Qwen4-35B-A3B-Uncensored-1.8-NVFP4 + DFlash2**.

在这台 RTX Spark N1X 上，使用相同的并发和上下文上限时，[Basalt](https://github.com/jesdga95/basalt) v0.10.0 是单流实测最快的本地推理框架。Superfast 使用原生 C++20 和 CUDA，运行同一模型包及其内置的 DFlash2。

## Single-stream end-to-end speed and decode · 单流端到端出字速度与解码对比

**Superfast / Basalt** · tok/s · × = Superfast ÷ Basalt. The E2E geometric mean was **1.01×** by default and **0.96×** at matched limits. Both fell short of 2×. 默认部署和同等上限下，单流端到端几何平均分别为 **1.01×** 和 **0.96×**，均未达到 2 倍目标。

E2E divides generated tokens by full HTTP time including TTFT. Decode excludes the first token and measures first to last content. Totals divide all tokens by summed time. Both engines use INT8 KV and greedy decoding.

**端到端速度 = 生成 token 数 ÷ HTTP 请求总耗时**，包含首字延迟。解码速度从首字计到末字，扣除首个 token。汇总用总生成量除以总耗时。两端均使用 INT8 KV、温度 0。

### [Default deployment · 默认部署](bench/results/default/comparison.md) · 32 / 1 slots · 1,048,576 context

| Workload · 任务 | Output · 生成量 | E2E · 端到端 | × | Decode · 解码 | × | TTFT ms |
|---|---:|---:|---:|---:|---:|---:|
| `short_chat` | 256 | **86.02 / 74.91** | 1.15× | 88.23 / 88.19 | 1.00× | 82.3 / 525.5 |
| `long_code` | 768 | **112.37 / 107.94** | 1.04× | 113.99 / 112.60 | 1.01× | 103.0 / 303.1 |
| `structured_json_sql` | 640 | **110.08 / 102.78** | 1.07× | 111.99 / 108.62 | 1.03× | 105.6 / 343.7 |
| `reasoning` | 768 | **173.95 / 174.88** | 0.99× | 177.50 / 188.39 | 0.94× | 92.5 / 319.3 |
| `long_ctx_12k_decode` | 512 | **41.88 / 50.67** | 0.83× | 74.88 / 79.56 | 0.94× | 5,397.8 / 3,681.9 |
| Geomean · 几何平均 | — | **95.04 / 94.06** | 1.01× | 108.40 / 110.08 | 0.98× | — |
| Total · 汇总 | 2,944 / 2,944 | **91.25 / 94.19** | 0.97× | — | — | — |

### [Matched limits · 同等上限](bench/results/matched/comparison.md) · 32 / 32 slots · 32,768 context

| Workload · 任务 | Output · 生成量 | E2E · 端到端 | × | Decode · 解码 | × | TTFT ms |
|---|---:|---:|---:|---:|---:|---:|
| `short_chat` | 256 | **85.47 / 82.74** | 1.03× | 87.47 / 89.82 | 0.97× | 78.0 / 254.1 |
| `long_code` | 768 | **111.85 / 110.69** | 1.01× | 113.39 / 114.36 | 0.99× | 99.2 / 229.6 |
| `structured_json_sql` | 640 | **107.74 / 106.26** | 1.01× | 109.63 / 110.44 | 0.99× | 109.2 / 236.5 |
| `reasoning` | 768 | **171.60 / 179.26** | 0.96× | 175.60 / 188.59 | 0.93× | 106.2 / 216.0 |
| `long_ctx_12k_decode` | 512 | **41.06 / 51.03** | 0.80× | 72.74 / 79.75 | 0.91× | 5,442.8 / 3,624.4 |
| Geomean · 几何平均 | — | **93.79 / 97.70** | 0.96× | 106.79 / 111.28 | 0.96× | — |
| Total · 汇总 | 2,944 / 2,944 | **89.90 / 96.93** | 0.93× | — | — | — |

The 12,170-token prompt took 5.44 s to first token at matched limits. The entire 512-token response would need to finish in 5.02 s to reach 2×. 同等上限下，长提示词首字延迟为 5.44 秒，2 倍目标要求在 5.02 秒内完成整次请求。

## Prefill and time to first token · 预填充与首字延迟

Matched limits. Reuse rates count the full prompt. Basalt reported zero cached tokens in these tests.
同等上限下，两端实际输入长度相同。复用速度按完整提示词长度计算，Basalt 报告的缓存命中量为零。

| Target · 目标 | Mode · 模式 | Input · 实际输入 | tok/s | × | TTFT ms | Reused · 已缓存 |
|---|---:|---:|---:|---:|---:|---:|
| 512 | Cold · 冷 | 553 | 1,731 / 1,229 | 1.41× | 319.5 / 450.0 | 0 / 0 |
| 512 | Reuse · 复用 | 540 | 11,264 / 1,130 | 9.97× | 47.9 / 477.8 | 520 / 0 |
| 4,096 | Cold · 冷 | 4,098 | 2,793 / 3,265 | 0.86× | 1,467.0 / 1,255.1 | 0 / 0 |
| 4,096 | Reuse · 复用 | 4,084 | 78,730 / 3,268 | 24.09× | 51.9 / 1,249.6 | 4,064 / 0 |
| 16,384 | Cold · 冷 | 16,244 | 2,477 / 3,497 | 0.71× | 6,556.9 / 4,645.1 | 0 / 0 |
| 16,384 | Reuse · 复用 | 16,234 | 312,460 / 3,444 | 90.72× | 52.0 / 4,713.6 | 16,216 / 0 |
| 32,768 | Cold · 冷 | 32,424 | 2,220 / 3,364 | 0.66× | 14,603.0 / 9,638.7 | 0 / 0 |
| 32,768 | Reuse · 复用 | 32,414 | 573,456 / 3,335 | 171.96× | 56.5 / 9,719.7 | 32,396 / 0 |

## Concurrent throughput · 多并发吞吐 C=1–32

Aggregate tok/s across simultaneous clients. Each client requests 256 tokens. C=1 uses a separate scheduler prompt.
并发数表示同时发起请求的客户端数量，表中速度为所有客户端的合计吞吐。C=1 使用独立的调度器编程任务。

| Clients · 并发 | Default E2E · 默认 | × | Matched E2E · 同配置 | × | Matched decode · 同配置解码 |
|---|---:|---:|---:|---:|---:|
| 1 | 128.51 / 108.67 | 1.18× | 132.96 / 115.04 | 1.16× | 138.05 / 127.66 |
| 4 | 140.73 / 106.19 | 1.33× | 136.11 / 162.99 | 0.84× | 137.35 / 168.70 |
| 8 | 194.46 / 103.69 | 1.88× | 191.82 / 191.60 | 1.00× | 193.09 / 195.36 |
| 16 | 260.18 / 103.53 | 2.51× | 256.53 / 229.26 | 1.12× | 257.85 / 247.92 |
| 32 | 372.02 / 100.42 | 3.70× | 369.34 / 250.06 | 1.48× | 369.57 / 251.25 |

## Startup and unified memory · 启动速度与内存占用

| Setup · 配置 | Ready · 就绪 s | × | Peak · 峰值 GiB | Δ GiB |
|---|---:|---:|---:|---:|
| Default · 默认 | 8.560 / 23.648 | 2.76× | 38.37 / 56.89 | -18.52 |
| Matched · 同配置 | 8.546 / 23.146 | 2.71× | 38.10 / 63.44 | -25.34 |

Ready means `/health` reports `loaded=true`. The time ratio is Basalt ÷ Superfast. Peak is the largest of sampled RSS, GPU memory and system memory increase.
就绪时间从启动进程算起，倍数为 Basalt 耗时除以 Superfast 耗时。统一内存峰值取进程驻留、GPU 占用和系统内存增量三者的最大采样值。

## Architecture · 核心算子与投机架构

- **Target · 目标模型** — 30 GDN + 10 QSA layers, HC8, lossless Q6_K planes and routed NVFP4 experts. GDN replays FP32 updates in path order. 分支逐步复现单行递推，按专家分组加载权重。
- **Draft · 投机解码** — DFlash2 proposes 7 tokens (14 with `--two-block-df`) and caches up to 159 MiB of repacked weights. Prompt and output matches extend the tree. The target verifies every token. DFlash2 默认预测 7 个 token，双块模式预测最多 14 个，额外缓存约 159 MiB 权重。提示词和生成历史可延长预测，目标模型逐 token 验证。
- **Parity · 逐 token 一致性** — Default Tensor Core and optional `--scalar-order` each matched their own one-row run on all 2,944 tokens. Outputs differ between modes. Use the slower flag to reproduce the earlier single-row FP32 results. 复现旧版单行 FP32 输出请用较慢的 `--scalar-order`。两种模式分别通过五项长输出核对，跨模式结果不同。
- **Checks · 验证** — Both servers passed 5/5 including a 16,537-token needle. 两端均通过五项答案检查，Superfast 通过 [211/211 引擎检查](bench/results/verification.json)。[GPU profile · 算子计时](bench/results/profile.json)

## Build and run · 编译与运行

ARM64 Linux · CUDA 13 · C++20 · `sm_121a`. Static CUDA runtime, dynamic CUDA driver and system libraries only.
设置模型包路径。CUDA 运行时静态链接，无需推理框架。

```bash
export SF_MODEL=/path/to/Qwen4-35B-A3B-Uncensored-1.8-NVFP4.basalt
make -j8 all && make audit
./scripts/gpu_guard.sh check && ./bin/superfast serve --model "$SF_MODEL" \
  --host 127.0.0.1 --port 8000 --alias qwen4-35b-a3b --kv int8 \
  --max-context 1048576 --max-running 32 --drafter hybrid --spec 24 \
  --spec-chain 24 --no-two-block-df --vram-reserve-mib 24576 --fit-max-tokens
```

Reproduce on an idle GPU with Basalt v0.10.0 at `../basalt/bin/basalt` or set `BASALT_BIN`. Basalt uses `--drafter dflash2 --spec 8`.
复测前停止模型服务，确保 GPU 独占。脚本依次启动两端。逻辑上下文上限受可用 KV 页限制。

```bash
./bin/superfast-bench --model "$SF_MODEL" --suites decode --spec 24 --max-running 32 --check-parity
BASALT_MAX_RUNNING=32 SF_MAX_RUNNING=32 BASALT_MAX_CONTEXT=32768 SF_MAX_CONTEXT=32768 \
  ./scripts/run_head_to_head.sh both --needle-tokens 16500
./scripts/run_head_to_head.sh both --needle-tokens 16500
```

## Native agent tool-calling · 原生 Agent 工具调用

Use `qwen4-35b-a3b`. Clients execute tools and return results. 模型名统一为 `qwen4-35b-a3b`，工具由客户端执行并回传结果。

| Client · 客户端 | Base URL · 接口地址 | Protocol · 协议 |
|---|---|---|
| Claude Code | `http://127.0.0.1:8000` | Anthropic Messages · `ANTHROPIC_BASE_URL` |
| OpenCode | `http://127.0.0.1:8000/v1` | OpenAI Chat Completions |
| Codex | `http://127.0.0.1:8000/v1` | OpenAI Responses · `wire_api = "responses"` |

[Live checks · 实测](bench/results/live_agent_tools.json) · `python3 bench/verify_live_agent_tools.py --claude --codex`
