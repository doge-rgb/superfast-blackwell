# superfast-blackwell

[Basalt](https://github.com/jesdga95/basalt) v0.10.0 is the fastest local inference framework we’ve measured for single-stream generation on this RTX Spark N1X. Superfast is a bare-metal C++20/CUDA `sm_121a` engine for **Qwen4-35B-A3B-Uncensored-1.8-NVFP4 + DFlash2**.

在这台 RTX Spark N1X 的单流实测中，[Basalt](https://github.com/jesdga95/basalt) v0.10.0 是目前最快的本地推理框架。Superfast 使用原生 C++20 和 CUDA，运行同一模型包及其内置的 DFlash2。

## Single-stream end-to-end speed and decode · 单流端到端出字速度与解码对比

**Superfast / Basalt** · tok/s · × = Superfast ÷ Basalt. The E2E geometric mean was **0.95×** by default and **0.93×** at matched limits. 默认及同等上限下均未达到单流端到端 2 倍目标。

E2E divides generated tokens by full HTTP time including TTFT. Decode excludes the first token and measures first to last content. Totals divide all tokens by summed time. Both engines use INT8 KV and greedy decoding.

**端到端速度 = 生成 token 数 ÷ HTTP 请求总耗时**，包含首字延迟。解码速度从首字计到末字，扣除首个 token。汇总用总生成量除以总耗时。两端均使用 INT8 KV、温度 0。

### [Default deployment · 默认部署](bench/results/default/comparison.md) · 32 / 1 slots · 1,048,576 context

| Workload · 任务 | Output · 生成量 | E2E · 端到端 | × | Decode · 解码 | × | TTFT ms |
|---|---:|---:|---:|---:|---:|---:|
| `short_chat` | 256 | **80.87 / 75.43** | 1.07× | 82.86 / 89.06 | 0.93× | 85.0 / 530.0 |
| `long_code` | 768 | **104.57 / 109.49** | 0.96× | 106.00 / 114.15 | 0.93× | 106.4 / 293.6 |
| `structured_json_sql` | 640 | **105.94 / 104.17** | 1.02× | 107.80 / 109.47 | 0.98× | 111.6 / 306.1 |
| `reasoning` | 768 | **166.08 / 176.54** | 0.94× | 169.39 / 188.51 | 0.90× | 94.7 / 280.8 |
| `long_ctx_12k_decode` | 512 | **41.08 / 50.89** | 0.81× | 72.51 / 80.13 | 0.90× | 5,413.1 / 3,682.3 |
| Geomean · 几何平均 | — | **90.62 / 94.98** | 0.95× | 103.06 / 110.95 | 0.93× | — |
| Total · 汇总 | 2,944 / 2,944 | **87.52 / 95.08** | 0.92× | — | — | — |

### [Matched limits · 同等上限](bench/results/matched/comparison.md) · 32 / 32 slots · 32,768 context

| Workload · 任务 | Output · 生成量 | E2E · 端到端 | × | Decode · 解码 | × | TTFT ms |
|---|---:|---:|---:|---:|---:|---:|
| `short_chat` | 256 | **81.14 / 81.99** | 0.99× | 83.19 / 88.83 | 0.94× | 87.6 / 251.2 |
| `long_code` | 768 | **103.32 / 108.88** | 0.95× | 104.76 / 112.45 | 0.93× | 109.6 / 230.3 |
| `structured_json_sql` | 640 | **105.68 / 103.79** | 1.02× | 107.56 / 107.77 | 1.00× | 113.0 / 236.7 |
| `reasoning` | 768 | **162.31 / 178.51** | 0.91× | 165.52 / 188.23 | 0.88× | 96.5 / 226.7 |
| `long_ctx_12k_decode` | 512 | **40.53 / 50.24** | 0.81× | 72.13 / 78.44 | 0.92× | 5,546.7 / 3,674.4 |
| Geomean · 几何平均 | — | **89.76 / 96.36** | 0.93× | 102.28 / 109.71 | 0.93× | — |
| Total · 汇总 | 2,944 / 2,944 | **86.56 / 95.47** | 0.91× | — | — | — |

The 12,170-token prompt took 5.55 s to first token at matched limits. The entire 512-token response would need to finish in 5.10 s to reach 2×. 同等上限下，长提示词首字延迟为 5.55 秒，2 倍目标要求在 5.10 秒内完成整次请求。

## Prefill and time to first token · 预填充与首字延迟

Matched limits. Reuse rates count the full prompt. Basalt reported zero cached tokens on these requests.
同等上限下，复用速度按完整提示词长度计算。两个服务的实际输入长度相同，Basalt 报告的复用量为零。

| Target · 目标 | Mode · 模式 | Input · 实际输入 | tok/s | × | TTFT ms | Reused · 已缓存 |
|---|---:|---:|---:|---:|---:|---:|
| 512 | Cold · 冷 | 553 | 1,740 / 1,240 | 1.40× | 317.9 / 446.2 | 0 / 0 |
| 512 | Reuse · 复用 | 540 | 10,519 / 1,261 | 8.34× | 51.3 / 428.2 | 520 / 0 |
| 4,096 | Cold · 冷 | 4,098 | 2,701 / 3,384 | 0.80× | 1,517.3 / 1,211.0 | 0 / 0 |
| 4,096 | Reuse · 复用 | 4,084 | 73,533 / 3,190 | 23.05× | 55.5 / 1,280.3 | 4,064 / 0 |
| 16,384 | Cold · 冷 | 16,244 | 2,407 / 3,398 | 0.71× | 6,749.9 / 4,779.7 | 0 / 0 |
| 16,384 | Reuse · 复用 | 16,234 | 287,893 / 3,428 | 84.00× | 56.4 / 4,736.4 | 16,216 / 0 |
| 32,768 | Cold · 冷 | 32,424 | 2,158 / 3,322 | 0.65× | 15,028.0 / 9,761.3 | 0 / 0 |
| 32,768 | Reuse · 复用 | 32,414 | 531,237 / 3,286 | 161.69× | 61.0 / 9,865.5 | 32,396 / 0 |

## Concurrent throughput · 多并发吞吐 C=1–32

Aggregate tok/s across simultaneous clients. Each client requests 256 tokens. C=1 uses a separate scheduler prompt.
并发数表示同时发起请求的客户端数量，表中速度为所有客户端的合计吞吐。C=1 使用独立的调度器编程任务。

| Clients · 并发 | Default E2E · 默认 | × | Matched E2E · 同配置 | × | Matched decode · 同配置解码 |
|---|---:|---:|---:|---:|---:|
| 1 | 125.65 / 107.09 | 1.17× | 123.22 / 113.41 | 1.09× | 127.73 / 125.78 |
| 4 | 136.13 / 106.04 | 1.28× | 133.56 / 165.18 | 0.81× | 134.62 / 178.12 |
| 8 | 193.56 / 104.23 | 1.86× | 188.08 / 181.53 | 1.04× | 188.82 / 184.89 |
| 16 | 256.93 / 105.30 | 2.44× | 251.67 / 214.29 | 1.17× | 252.29 / 216.45 |
| 32 | 364.45 / 102.49 | 3.56× | 357.73 / 240.17 | 1.49× | 360.17 / 241.23 |

## Startup and unified memory · 启动速度与内存占用

| Setup · 配置 | Ready · 就绪 s | × | Peak · 峰值 GiB | Δ GiB |
|---|---:|---:|---:|---:|
| Default · 默认 | 8.539 / 23.721 | 2.78× | 38.19 / 56.55 | -18.36 |
| Matched · 同配置 | 8.574 / 22.891 | 2.67× | 37.99 / 63.07 | -25.08 |

Ready means `/health` reports `loaded=true`. The time ratio is Basalt ÷ Superfast. Peak is the largest of sampled RSS, GPU memory and system memory increase.
就绪时间从启动进程算起，倍数为 Basalt 耗时除以 Superfast 耗时。统一内存峰值取进程驻留、GPU 占用和系统内存增量三者的最大采样值。

## Architecture · 核心算子与投机架构

- **Target · 目标模型** — 30 GDN + 10 QSA layers, HC8, lossless Q6_K planes and routed NVFP4 experts. GDN replays FP32 updates in path order. 分支逐步复现单行递推，按专家分组加载权重。
- **Draft · 投机解码** — DFlash2 proposes seven tokens, or 14 with `--two-block-df`. Prompt and output matches extend the tree. Only target picks advance it. 默认单轮预测 7 个 token，可选第二轮。提示词和已生成内容可延长分支，目标模型逐项验证。
- **Parity · 逐 token 一致性** — Each mode matched its own one-row reference on all 2,944 tokens. The faster Tensor Core default differs from the earlier FP32 output. Use `--scalar-order` to reproduce it. 复现旧版单行 FP32 输出请用较慢的 `--scalar-order`。两种模式分别通过五项长输出核对，跨模式结果不同。
- **Checks · 验证** — Both servers passed 5/5 including a 16,537-token needle. 两端均通过五项答案检查。[Engine checks · 引擎检查 211/211](bench/results/verification.json) · [GPU profile · 算子计时](bench/results/profile.json)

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
./scripts/gpu_guard.sh check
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
