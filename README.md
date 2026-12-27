# superfast-blackwell

[Basalt](https://github.com/jesdga95/basalt) v0.10.0 is the fastest local inference framework we’ve measured for single-stream generation on this RTX Spark N1X. Superfast is a bare-metal C++20/CUDA `sm_121a` engine for **Qwen4-35B-A3B-Uncensored-1.8-NVFP4 + DFlash2**.

在这台 RTX Spark N1X 的单流实测中，[Basalt](https://github.com/jesdga95/basalt) v0.10.0 是目前最快的本地推理框架。Superfast 使用原生 C++20 和 CUDA，运行同一模型包及其内置的 DFlash2。

## Single-stream end-to-end speed and decode · 单流端到端出字速度与解码对比

**Superfast / Basalt** · tok/s · × = Superfast ÷ Basalt. The E2E geometric mean was **0.93×** by default and **0.90×** at matched limits. 默认及同等上限下均未达到单流端到端 2 倍目标。

E2E divides generated tokens by full HTTP time including TTFT. Decode excludes the first token and measures first to last content. Totals divide all tokens by summed time. Both engines use INT8 KV and greedy decoding.

**端到端速度 = 生成 token 数 ÷ HTTP 请求总耗时**，包含首字延迟。解码速度从首字计到末字，扣除首个 token。汇总用总生成量除以总耗时。两端均使用 INT8 KV、温度 0。

### [Default deployment · 默认部署](bench/results/default/comparison.md) · 32 / 1 slots · 1,048,576 context

| Workload · 任务 | Output · 生成量 | E2E · 端到端 | × | Decode · 解码 | × | TTFT ms |
|---|---:|---:|---:|---:|---:|---:|
| `short_chat` | 256 | **79.97 / 76.62** | 1.04× | 81.71 / 90.37 | 0.90× | 78.4 / 519.1 |
| `long_code` | 768 | **111.10 / 111.22** | 1.00× | 112.76 / 115.79 | 0.97× | 107.9 / 280.3 |
| `structured_json_sql` | 640 | **98.48 / 104.46** | 0.94× | 100.19 / 110.64 | 0.91× | 119.0 / 349.9 |
| `reasoning` | 768 | **170.23 / 178.57** | 0.95× | 173.87 / 192.83 | 0.90× | 99.3 / 322.1 |
| `long_ctx_12k_decode` | 512 | **38.66 / 51.60** | 0.75× | 65.27 / 80.87 | 0.81× | 5,413.0 / 3,603.8 |
| Geomean · 几何平均 | — | **89.55 / 96.11** | 0.93× | 100.93 / 112.54 | 0.90× | — |
| Total · 汇总 | 2,944 / 2,944 | **85.66 / 96.22** | 0.89× | — | — | — |

### [Matched limits · 同等上限](bench/results/matched/comparison.md) · 32 / 32 slots · 32,768 context

| Workload · 任务 | Output · 生成量 | E2E · 端到端 | × | Decode · 解码 | × | TTFT ms |
|---|---:|---:|---:|---:|---:|---:|
| `short_chat` | 256 | **81.47 / 84.34** | 0.97× | 83.27 / 91.44 | 0.91× | 78.0 / 246.4 |
| `long_code` | 768 | **106.45 / 111.95** | 0.95× | 107.84 / 115.71 | 0.93× | 100.0 / 231.0 |
| `structured_json_sql` | 640 | **98.18 / 107.49** | 0.91× | 99.72 / 111.57 | 0.89× | 108.4 / 226.1 |
| `reasoning` | 768 | **172.81 / 185.77** | 0.93× | 176.34 / 195.16 | 0.90× | 93.2 / 203.5 |
| `long_ctx_12k_decode` | 512 | **39.51 / 52.50** | 0.75× | 65.44 / 81.11 | 0.81× | 5,147.4 / 3,451.2 |
| Geomean · 几何平均 | — | **89.72 / 99.80** | 0.90× | 100.66 / 113.32 | 0.89× | — |
| Total · 汇总 | 2,944 / 2,944 | **85.89 / 99.00** | 0.87× | — | — | — |

The 12,170-token prompt took 5.15 s to first token at matched limits. The entire 512-token response would need to finish in 4.88 s to reach 2×. 同等上限下，长提示词首字延迟为 5.15 秒，2 倍目标要求在 4.88 秒内完成整次请求。

## Prefill and time to first token · 预填充与首字延迟

Matched limits. Reuse rates count the full prompt, including cached tokens. Basalt reported zero reused tokens on this run.
同等上限下，复用速度按完整提示词长度计算。已缓存列为服务端报告的复用 token 数，本轮 Basalt 报告为零。

| Target · 目标 | Mode · 模式 | tok/s | × | TTFT ms | Reused · 已缓存 |
|---|---:|---:|---:|---:|---:|
| 512 | Cold · 冷 | 1,775 / 1,301 | 1.36× | 311.6 / 425.1 | 0 / 0 |
| 512 | Reuse · 复用 | 10,480 / 1,362 | 7.70× | 51.5 / 396.6 | 520 / 0 |
| 4,096 | Cold · 冷 | 2,809 / 3,924 | 0.72× | 1,458.9 / 1,044.3 | 0 / 0 |
| 4,096 | Reuse · 复用 | 77,160 / 3,447 | 22.38× | 52.9 / 1,184.7 | 4,064 / 0 |
| 16,384 | Cold · 冷 | 2,502 / 3,581 | 0.70× | 6,493.7 / 4,536.4 | 0 / 0 |
| 16,384 | Reuse · 复用 | 308,473 / 3,599 | 85.71× | 52.6 / 4,510.7 | 16,216 / 0 |
| 32,768 | Cold · 冷 | 2,330 / 3,514 | 0.66× | 13,917.8 / 9,228.2 | 0 / 0 |
| 32,768 | Reuse · 复用 | 538,719 / 3,508 | 153.55× | 60.2 / 9,238.9 | 32,396 / 0 |

## Concurrent throughput · 多并发吞吐 C=1–32

Aggregate tok/s across simultaneous clients. Each client requests 256 tokens. C=1 uses a separate scheduler prompt.
并发数表示同时发起请求的客户端数量，表中速度为所有客户端的合计吞吐。C=1 使用独立的调度器编程任务。

| Clients · 并发 | Default E2E · 默认 | × | Matched E2E · 同配置 | × | Matched decode · 同配置解码 |
|---|---:|---:|---:|---:|---:|
| 1 | 112.50 / 110.47 | 1.02× | 112.84 / 118.08 | 0.96× | 116.66 / 130.89 |
| 4 | 134.50 / 109.77 | 1.23× | 134.74 / 172.90 | 0.78× | 136.71 / 187.34 |
| 8 | 188.08 / 106.91 | 1.76× | 197.58 / 201.91 | 0.98× | 199.33 / 217.68 |
| 16 | 247.87 / 107.44 | 2.31× | 264.53 / 232.02 | 1.14× | 265.31 / 250.42 |
| 32 | 331.17 / 104.35 | 3.17× | 368.78 / 260.34 | 1.42× | 369.00 / 261.64 |

## Startup and unified memory · 启动速度与内存占用

| Setup · 配置 | Ready · 就绪 s | × | Peak · 峰值 GiB | Δ GiB |
|---|---:|---:|---:|---:|
| Default · 默认 | 8.498 / 23.219 | 2.73× | 38.36 / 56.70 | -18.34 |
| Matched · 同配置 | 8.495 / 22.858 | 2.69× | 38.10 / 63.35 | -25.25 |

Ready means `/health` reports `loaded=true`. The time ratio is Basalt ÷ Superfast. Peak is the largest of sampled RSS, GPU memory and system memory increase.
就绪时间从启动进程算起，倍数为 Basalt 耗时除以 Superfast 耗时。统一内存峰值取进程驻留、GPU 占用和系统内存增量三者的最大采样值。

## Architecture · 核心算子与投机架构

- **Target · 目标模型** — 30 GDN + 10 QSA layers, HC8, lossless Q6_K planes and routed NVFP4 experts. Short trees share FP32 state computations. 短树复用 FP32 递推计算，短提示词使用 16 行专家分块。
- **Draft · 投机解码** — DFlash2 proposes seven tokens. Prompt and output matches extend branches. Only target picks advance the tree. The optional `--two-block-df` extends the proposal to 14 tokens. 提示词和已生成文本共同索引，所有候选均由目标模型验证。可选的第二轮预测将候选序列延长至 14 个 token。
- **Scoring · 概率输出** — Explicit log probability requests use cold prefill and one target row per step for reproducible scores. 请求输出对数概率时，使用冷预填充和单行解码，速度较低。
- **Checks · 验证** — Both servers passed 5/5 answer checks including a 16,537-token needle. Superfast passed [211/211 engine checks](bench/results/verification.json). Token parity was checked on test fixtures. 两端均通过五项答案检查。逐 token 一致性限于已验证的测试用例。[GPU profile · 算子计时](bench/results/profile.json)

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
BASALT_MAX_RUNNING=32 SF_MAX_RUNNING=32 BASALT_MAX_CONTEXT=32768 SF_MAX_CONTEXT=32768 \
  ./scripts/run_head_to_head.sh both --needle-tokens 16500
./scripts/run_head_to_head.sh both --needle-tokens 16500
```

## Native agent tools · 原生 Agent 工具调用

Use `qwen4-35b-a3b`. Clients execute tools and return results. 模型名统一为 `qwen4-35b-a3b`，工具由客户端执行并回传结果。

| Client · 客户端 | Base URL · 接口地址 | Protocol · 协议 |
|---|---|---|
| Claude Code | `http://127.0.0.1:8000` | Anthropic Messages · `ANTHROPIC_BASE_URL` |
| OpenCode | `http://127.0.0.1:8000/v1` | OpenAI Chat Completions |
| Codex | `http://127.0.0.1:8000/v1` | OpenAI Responses · `wire_api = "responses"` |

[Live checks · 实测](bench/results/live_agent_tools.json) · `python3 bench/verify_live_agent_tools.py --claude --codex`
