# superfast-blackwell

[Basalt](https://github.com/jesdga95/basalt) v0.10.0 is the fastest local inference framework by **aggregate single-stream throughput** in our matched RTX Spark N1X tests. Superfast is a bare-metal C++20/CUDA `sm_121a` engine for **Qwen4-35B-A3B-Uncensored-1.8-NVFP4 + DFlash2**.

[Basalt](https://github.com/jesdga95/basalt) v0.10.0 是本次同等上限测试中**单流汇总吞吐量**最高的本地推理框架。Superfast 使用原生 C++20 和 CUDA，运行同一模型包及其内置的 DFlash2。

## Single-stream end-to-end speed and decode · 单流端到端出字速度与解码对比

**Superfast / Basalt** · tok/s · × = Superfast ÷ Basalt. The E2E geometric mean was **1.03×** by default and **1.01×** at matched limits. Basalt led on total tokens divided by total time. Superfast fell short of 2×. 默认部署和同等上限下，单流端到端几何平均分别为 **1.03×** 和 **1.01×**，均未达到 2 倍目标。按总生成量除以总耗时计算，Basalt 领先。

E2E divides generated tokens by full HTTP time including TTFT. Decode excludes the first token and measures first to last content. Totals divide all tokens by summed time. Both engines use INT8 KV and greedy decoding.

**端到端速度 = 生成 token 数 ÷ HTTP 请求总耗时**，包含首字延迟。解码速度从首字计到末字，扣除首个 token。汇总用总生成量除以总耗时。两端均使用 INT8 KV、温度 0。

### [Default deployment · 默认部署](bench/results/default/comparison.md) · 32 / 1 slots · 1,048,576 context

| Workload · 任务 | Output · 生成量 | E2E · 端到端 | × | Decode · 解码 | × | TTFT ms |
|---|---:|---:|---:|---:|---:|---:|
| `short_chat` | 256 | **88.94 / 75.19** | 1.18× | 91.09 / 88.52 | 1.03× | 76.8 / 523.3 |
| `long_code` | 768 | **114.24 / 108.32** | 1.05× | 115.79 / 113.02 | 1.02× | 96.6 / 302.4 |
| `structured_json_sql` | 640 | **112.99 / 104.19** | 1.08× | 115.07 / 109.65 | 1.05× | 109.4 / 314.8 |
| `reasoning` | 768 | **181.14 / 175.13** | 1.03× | 185.09 / 187.42 | 0.99× | 94.3 / 291.7 |
| `long_ctx_12k_decode` | 512 | **42.83 / 51.22** | 0.84× | 78.28 / 80.50 | 0.97× | 5,424.8 / 3,648.6 |
| Geomean · 几何平均 | — | **97.71 / 94.69** | 1.03× | 111.95 / 110.60 | 1.01× | — |
| Total · 汇总 | 2,944 / 2,944 | **93.58 / 94.91** | 0.99× | — | — | — |

### [Matched limits · 同等上限](bench/results/matched/comparison.md) · 32 / 32 slots · 32,768 context

| Workload · 任务 | Output · 生成量 | E2E · 端到端 | × | Decode · 解码 | × | TTFT ms |
|---|---:|---:|---:|---:|---:|---:|
| `short_chat` | 256 | **89.12 / 81.58** | 1.09× | 91.33 / 88.68 | 1.03× | 78.3 / 261.3 |
| `long_code` | 768 | **113.61 / 108.95** | 1.04× | 115.23 / 112.48 | 1.02× | 100.6 / 229.6 |
| `structured_json_sql` | 640 | **111.64 / 104.51** | 1.07× | 113.74 / 108.66 | 1.05× | 111.5 / 242.6 |
| `reasoning` | 768 | **180.61 / 177.37** | 1.02× | 184.90 / 186.74 | 0.99× | 102.3 / 221.5 |
| `long_ctx_12k_decode` | 512 | **43.07 / 50.46** | 0.85× | 77.37 / 78.71 | 0.98× | 5,280.4 / 3,652.9 |
| Geomean · 几何平均 | — | **97.46 / 96.38** | 1.01× | 111.36 / 109.76 | 1.01× | — |
| Total · 汇总 | 2,944 / 2,944 | **93.45 / 95.63** | 0.98× | — | — | — |

The 12,170-token prompt took 5.28 s to first token at matched limits. The entire 512-token response would need to finish in 5.07 s to reach 2×. 同等上限下，长提示词首字延迟为 5.28 秒，2 倍目标要求在 5.07 秒内完成整次请求。

## Prefill and time to first token · 预填充与首字延迟

Matched limits. Reuse rates count the full prompt. Basalt reported zero cached tokens in these tests.
同等上限下，两端实际输入长度相同。复用速度按完整提示词长度计算，Basalt 报告的缓存命中量为零。

| Target · 目标 | Mode · 模式 | Input · 实际输入 | tok/s | × | TTFT ms | Reused · 已缓存 |
|---|---:|---:|---:|---:|---:|---:|
| 512 | Cold · 冷 | 553 | 1,715 / 1,308 | 1.31× | 322.4 / 422.7 | 0 / 0 |
| 512 | Reuse · 复用 | 540 | 11,879 / 1,152 | 10.31× | 45.5 / 468.8 | 520 / 0 |
| 4,096 | Cold · 冷 | 4,098 | 2,833 / 3,172 | 0.89× | 1,446.7 / 1,292.1 | 0 / 0 |
| 4,096 | Reuse · 复用 | 4,084 | 83,649 / 3,163 | 26.44× | 48.8 / 1,291.0 | 4,064 / 0 |
| 16,384 | Cold · 冷 | 16,244 | 2,525 / 3,380 | 0.75× | 6,433.6 / 4,806.2 | 0 / 0 |
| 16,384 | Reuse · 复用 | 16,234 | 319,603 / 3,384 | 94.44× | 50.8 / 4,797.0 | 16,216 / 0 |
| 32,768 | Cold · 冷 | 32,424 | 2,260 / 3,307 | 0.68× | 14,343.8 / 9,805.1 | 0 / 0 |
| 32,768 | Reuse · 复用 | 32,414 | 550,583 / 3,265 | 168.63× | 58.9 / 9,927.5 | 32,396 / 0 |

## Concurrent throughput · 多并发吞吐 C=1–32

Aggregate tok/s across simultaneous clients. Each client requests 256 tokens. C=1 uses a separate scheduler prompt.
并发数表示同时发起请求的客户端数量，表中速度为所有客户端的合计吞吐。C=1 使用独立的调度器编程任务。

| Clients · 并发 | Default E2E · 默认 | × | Matched E2E · 同配置 | × | Matched decode · 同配置解码 |
|---|---:|---:|---:|---:|---:|
| 1 | 139.94 / 108.16 | 1.29× | 140.71 / 114.69 | 1.23× | 146.37 / 127.46 |
| 4 | 143.12 / 106.37 | 1.35× | 143.15 / 164.84 | 0.87× | 144.19 / 178.33 |
| 8 | 197.90 / 98.23 | 2.01× | 197.94 / 182.80 | 1.08× | 201.52 / 186.81 |
| 16 | 260.35 / 97.80 | 2.66× | 260.59 / 212.43 | 1.23× | 261.70 / 214.44 |
| 32 | 371.02 / 102.04 | 3.64× | 363.45 / 237.70 | 1.53× | 366.92 / 239.03 |

## Startup and unified memory · 启动速度与内存占用

| Setup · 配置 | Ready · 就绪 s | × | Peak · 峰值 GiB | Δ GiB |
|---|---:|---:|---:|---:|
| Default · 默认 | 8.554 / 23.731 | 2.77× | 38.62 / 57.34 | -18.72 |
| Matched · 同配置 | 8.536 / 23.277 | 2.73× | 38.34 / 63.05 | -24.71 |

Ready means `/health` reports `loaded=true`. The time ratio is Basalt ÷ Superfast. Peak is the largest of sampled RSS, GPU memory and system memory increase.
就绪时间从启动进程算起，倍数为 Basalt 耗时除以 Superfast 耗时。统一内存峰值取进程驻留、GPU 占用和系统内存增量三者的最大采样值。

## Architecture · 核心算子与投机架构

- **Target · 目标模型** — 30 GDN + 10 QSA layers, HC8, lossless Q6_K planes and routed NVFP4 experts. GDN replays FP32 updates in path order. 分支逐步复现单行递推，按专家分组加载权重。
- **[Greedy head · 贪心解码](kernels/gemm/target_head.md)** — An optional 243.5 MiB cache bounds scores for up to 16 rows. Every possible winner gets its exact Q8 score. 按误差上界筛选，用 Q8 复算所有可能胜出的词，必要时回退到全词表扫描。
- **[Draft · 投机解码](bench/results/draft_horizon.json)** — DFlash2 proposes 7 tokens (14 with `--two-block-df`) and caches up to 159 MiB of repacked weights. Prompt and output matches extend the tree. The target verifies every token. DFlash2 默认预测 7 个 token，双块模式最多 14 个，额外缓存约 159 MiB 权重。提示词和生成历史可延长预测，目标模型逐 token 验证。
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
