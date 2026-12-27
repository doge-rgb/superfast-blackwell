# superfast-blackwell

[Basalt](https://github.com/jesdga95/basalt) v0.10.0 is the fastest local inference framework in our 12K cold-prompt test on RTX Spark N1X. Superfast runs **Qwen4-35B-A3B-Uncensored-1.8-NVFP4 + DFlash2** in bare-metal C++20/CUDA on `sm_121a`.

[Basalt](https://github.com/jesdga95/basalt) v0.10.0 是本次 RTX Spark N1X 上 12K 提示词无缓存测试中出字最快的本地推理框架。Superfast 使用原生 C++20 和 CUDA，运行同一模型包及其内置的 DFlash2。

## Single-stream end-to-end speed and decode · 单流端到端出字速度与解码对比

**Superfast / Basalt** · tok/s · × = Superfast ÷ Basalt. The E2E geometric mean was **1.07×** by default and **1.05×** at matched limits. Both fell short of the 2× target. 默认部署和同等上限下，单流端到端几何平均分别为 **1.07×** 和 **1.05×**，均未达到 2 倍目标。

E2E divides generated tokens by full HTTP time including TTFT. Decode excludes the first token and measures first to last content. Totals divide all tokens by summed time. Both engines use INT8 KV and greedy decoding.

**端到端速度 = 生成 token 数 ÷ HTTP 请求总耗时**，包含首字延迟。解码速度从首字计到末字，扣除首个 token。汇总用总生成量除以总耗时。两端均使用 INT8 KV、温度 0。

### [Default deployment · 默认部署](bench/results/default/comparison.md) · 32 / 1 slots · 1,048,576 context

| Workload · 任务 | Output · 生成量 | E2E · 端到端 | × | Decode · 解码 | × | TTFT ms |
|---|---:|---:|---:|---:|---:|---:|
| `short_chat` | 256 | **93.62 / 75.34** | 1.24× | 96.10 / 89.13 | 1.08× | 78.3 / 536.0 |
| `long_code` | 768 | **119.46 / 108.31** | 1.10× | 121.14 / 112.78 | 1.07× | 95.2 / 289.2 |
| `structured_json_sql` | 640 | **116.85 / 103.49** | 1.13× | 119.04 / 108.84 | 1.09× | 106.5 / 312.5 |
| `reasoning` | 768 | **186.48 / 176.63** | 1.06× | 190.77 / 188.91 | 1.01× | 96.2 / 287.2 |
| `long_ctx_12k_decode` | 512 | **43.04 / 50.78** | 0.85× | 75.83 / 80.46 | 0.94× | 5,155.0 / 3,730.6 |
| Geomean · 几何平均 | — | **100.96 / 94.60** | 1.07× | 114.92 / 110.71 | 1.04× | — |
| Total · 汇总 | 2,944 / 2,944 | **96.04 / 94.65** | 1.01× | — | — | — |

### [Matched limits · 同等上限](bench/results/matched/comparison.md) · 32 / 32 slots · 32,768 context

| Workload · 任务 | Output · 生成量 | E2E · 端到端 | × | Decode · 解码 | × | TTFT ms |
|---|---:|---:|---:|---:|---:|---:|
| `short_chat` | 256 | **94.86 / 81.51** | 1.16× | 97.41 / 88.64 | 1.10× | 78.4 / 263.7 |
| `long_code` | 768 | **121.49 / 110.05** | 1.10× | 123.30 / 113.63 | 1.09× | 99.0 / 227.4 |
| `structured_json_sql` | 640 | **120.26 / 105.57** | 1.14× | 122.41 / 109.59 | 1.12× | 99.6 / 231.1 |
| `reasoning` | 768 | **187.09 / 178.33** | 1.05× | 191.19 / 187.66 | 1.02× | 92.3 / 217.8 |
| `long_ctx_12k_decode` | 512 | **43.41 / 51.15** | 0.85× | 76.48 / 79.46 | 0.96× | 5,110.1 / 3,578.1 |
| Geomean · 几何平均 | — | **102.39 / 97.11** | 1.05× | 116.54 / 110.48 | 1.05× | — |
| Total · 汇总 | 2,944 / 2,944 | **97.35 / 96.53** | 1.01× | — | — | — |

With Superfast, the 12,170-token prompt took 5.11 s to first token at matched limits. The entire 512-token response would need to finish in 5.00 s to reach 2×. 同等上限下，Superfast 长提示词首字延迟为 5.11 秒，2 倍目标要求在 5.00 秒内完成整次请求。

## Prefill and time to first token · 预填充与首字延迟

Matched limits. Reuse rates count the full prompt. Basalt reported zero cached tokens in these tests.
同等上限下，两端实际输入长度相同。复用速度按完整提示词长度计算，Basalt 报告的缓存命中量为零。

| Target · 目标 | Mode · 模式 | Input · 实际输入 | tok/s | × | TTFT ms | Reused · 已缓存 |
|---|---:|---:|---:|---:|---:|---:|
| 512 | Cold · 冷 | 553 | 1,784 / 1,263 | 1.41× | 309.9 / 437.9 | 0 / 0 |
| 512 | Reuse · 复用 | 540 | 11,068 / 1,239 | 8.93× | 48.8 / 435.9 | 520 / 0 |
| 4,096 | Cold · 冷 | 4,098 | 2,895 / 3,299 | 0.88× | 1,415.7 / 1,242.0 | 0 / 0 |
| 4,096 | Reuse · 复用 | 4,084 | 84,068 / 3,285 | 25.59× | 48.6 / 1,243.3 | 4,064 / 0 |
| 16,384 | Cold · 冷 | 16,244 | 2,649 / 3,432 | 0.77× | 6,133.0 / 4,733.6 | 0 / 0 |
| 16,384 | Reuse · 复用 | 16,234 | 321,730 / 3,478 | 92.51× | 50.5 / 4,667.9 | 16,216 / 0 |
| 32,768 | Cold · 冷 | 32,424 | 2,383 / 3,418 | 0.70× | 13,608.8 / 9,486.2 | 0 / 0 |
| 32,768 | Reuse · 复用 | 32,414 | 570,643 / 3,381 | 168.77× | 56.8 / 9,586.4 | 32,396 / 0 |

## Concurrent throughput · 多并发吞吐 C=1–32

Aggregate tok/s across simultaneous clients. Each client requests 256 tokens. C=1 uses a separate scheduler prompt.
并发数表示同时发起请求的客户端数量，表中速度为所有客户端的合计吞吐。C=1 使用独立的调度器编程任务。

| Clients · 并发 | Default E2E · 默认 | × | Matched E2E · 同等上限 | × | Matched decode · 同等上限解码 |
|---|---:|---:|---:|---:|---:|
| 1 | 149.97 / 106.47 | 1.41× | 152.83 / 115.25 | 1.33× | 159.85 / 128.36 |
| 4 | 139.85 / 106.70 | 1.31× | 142.47 / 166.84 | 0.85× | 144.11 / 180.55 |
| 8 | 197.08 / 103.80 | 1.90× | 200.76 / 185.55 | 1.08× | 202.87 / 188.84 |
| 16 | 244.43 / 104.56 | 2.34× | 262.84 / 215.21 | 1.22× | 263.47 / 217.61 |
| 32 | 339.36 / 102.33 | 3.32× | 371.22 / 242.32 | 1.53× | 371.67 / 243.35 |

## Startup and unified memory · 启动速度与内存占用

| Setup · 配置 | Ready · 就绪 s | × | Peak · 峰值 GiB | Δ GiB |
|---|---:|---:|---:|---:|
| Default · 默认 | 8.570 / 24.157 | 2.82× | 38.54 / 56.88 | -18.34 |
| Matched · 同等上限 | 8.530 / 23.217 | 2.72× | 38.31 / 62.50 | -24.19 |

Ready means `/health` reports `loaded=true`. The time ratio is Basalt ÷ Superfast. Peak is the largest of sampled RSS, GPU memory and system memory increase.
就绪时间从启动进程算起，倍数为 Basalt 耗时除以 Superfast 耗时。统一内存峰值取进程驻留、GPU 占用和系统内存增量三者的最大采样值。

## Architecture · 核心算子与投机架构

- **Target · 目标模型** — 30 GDN + 10 QSA layers, HC8, lossless Q6_K planes and routed NVFP4 experts. GDN replays FP32 updates in path order. On intermediate chunks the last layer updates just KV and index state. 分支逐步复现单行递推。非末尾分块的最后一层只更新 KV 和索引。
- **[Greedy head · 贪心解码](kernels/gemm/target_head.md)** — An optional 243.5 MiB cache bounds scores for up to 16 rows. Every possible winner gets its exact Q8 score. 按误差上界筛选，用原始 Q8 权重复算所有可能胜出的词，必要时回退到全词表扫描。
- **[Draft · 投机解码](bench/results/draft_horizon.json)** — DFlash2 proposes 7 tokens (14 with `--two-block-df`). Prompt and output matches extend the tree. The greedy planner estimates the cost of active and padded rows separately. The target verifies every token. DFlash2 默认预测 7 个 token，双块模式最多 14 个。提示词和输出可延长分支，贪心规划器分别估算有效行与填充行的开销，目标模型逐词验证。
- **Parity · 逐 token 一致性** — Default Tensor Core and optional `--scalar-order` each matched their own one-row run on all 2,944 tokens. Outputs differ between modes. Use the slower flag to reproduce the earlier single-row FP32 results. 复现旧版单行 FP32 输出请用较慢的 `--scalar-order`。两种模式分别通过五项长输出核对，跨模式结果不同。
- **Checks · 验证** — Both servers passed 5/5 including a 16,537-token needle. 两端均通过五项答案检查，含 16,537 token 长文检索。[Engine · 引擎 211/211](bench/results/verification.json) ·[GPU profile · 算子计时](bench/results/profile.json)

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

[Live checks · 实测 13/13](bench/results/live_agent_tools.json) · `python3 bench/verify_live_agent_tools.py --claude --codex`
