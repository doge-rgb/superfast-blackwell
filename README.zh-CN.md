# superfast-blackwell

[English](README.md) | **简体中文**

[Basalt](https://github.com/jesdga95/basalt) 是我们在 NVIDIA Blackwell 上实测最快的开源本地大模型推理框架。**superfast-blackwell** 默认采用 **Zero-CUDA Direct-Blackwell**，直接通过 OpenRM/UVM、GPFIFO、QMD v5.0 和用户态 MMIO 门铃驱动 `sm_121a`，运行时无需 `libcudart` 或 `libcuda.so.1`。支持 Qwen4-35B-A3B NVFP4、DFlash2 和 **1M（1,048,576 词元）** 原生上下文，覆盖 Basalt 0.10.0 的 [28 条 OpenAPI 路径和 79 个同名服务参数](bench/results/round8/compatibility.json)。

RTX Spark N1X，1M 上下文，64 槽，INT8 KV，Hybrid `--spec 12 --spec-chain 63`。Direct 为本轮延迟提交 GDN 状态的实测结果，CUDA Graph 和 Basalt 为相同请求的同机归档。单流几何平均取八项首次请求，并发吞吐按总词元数除以批次墙钟时间。[137 个请求](bench/results/round8/ab-direct.json) · [工具调用](bench/results/round8/tools-direct.json) · [方法与限制](docs/round8.md)

<!-- round8-paired -->

| 场景 | Zero-CUDA Direct | CUDA Graph | Basalt 0.10.0 | 加速比（CUDA / Basalt） |
| --- | ---: | ---: | ---: | ---: |
| 启动至就绪, s | **1.87** | 2.12 | 23.96 | 1.131× / 12.80× |
| 峰值内存, GiB | 57.32 | **56.99** | 67.33 | 0.994× / 1.17× |
| 单流首次请求几何平均 E2E, tok/s | **200.15** | 177.36 | 121.80 | 1.128× / 1.64× |
| 故事创作 · 首次 E2E, tok/s | **90.66** | 82.45 | 64.16 | 1.100× / 1.41× |
| 故事创作 · 首次 TTFT, ms | 66.09 | **63.58** | 211.10 | 0.962× / 3.19× |
| 故事创作 · 缓存重复 E2E, tok/s | **95.39** | 84.33 | 69.25 | 1.131× / 1.38× |
| 故事创作 · 缓存重复 TTFT, ms | 2.66 | **1.49** | 76.06 | 0.56× / 28.56× |
| 简短对话 E2E, tok/s | **118.02** | 103.60 | 83.03 | 1.139× / 1.42× |
| 简短对话 TTFT, ms | 75.65 | **75.17** | 269.64 | 0.994× / 3.56× |
| 代码重命名 · 首次 E2E, tok/s | **666.56** | 500.32 | 214.83 | 1.33× / 3.10× |
| 代码重命名 · 首次 TTFT, ms | **221.66** | 253.55 | 477.67 | 1.144× / 2.15× |
| 代码重命名 · 缓存重复 E2E, tok/s | **877.83** | 578.86 | 251.33 | 1.52× / 3.49× |
| 代码重命名 · 缓存重复 TTFT, ms | 2.40 | **2.11** | 62.78 | 0.879× / 26.14× |
| 代码重构 E2E, tok/s | **598.03** | 483.52 | 209.79 | 1.24× / 2.85× |
| Python E2E, tok/s | **146.98** | 125.00 | 94.84 | 1.18× / 1.55× |
| 长代码 E2E, tok/s | **148.56** | 139.58 | 111.06 | 1.064× / 1.34× |
| JSON / SQL E2E, tok/s | **139.21** | 135.91 | 104.17 | 1.024× / 1.34× |
| 推理 E2E, tok/s | 198.59 | **199.87** | 183.81 | 0.994× / 1.080× |
| C=1 E2E, tok/s | **104.79** | 102.86 | 70.59 | 1.019× / 1.48× |
| C=2 E2E, tok/s | **135.68** | 132.35 | 93.59 | 1.025× / 1.45× |
| C=4 E2E, tok/s | **185.78** | 174.40 | 124.79 | 1.065× / 1.49× |
| C=8 E2E, tok/s | **231.98** | 212.87 | 148.81 | 1.090× / 1.56× |
| C=16 E2E, tok/s | **312.04** | 283.18 | 173.22 | 1.102× / 1.80× |
| C=32 E2E, tok/s | **417.92** | 381.25 | 195.91 | 1.096× / 2.13× |
| C=64 E2E, tok/s | **511.37** | 458.49 | 217.19 | 1.115× / 2.35× |
| 确定性准确率 | 5/5 | 5/5 | 5/5 | — |
| 工具调用验收 | 13/13 | — | — | — |
| 与 Direct 输出一致 | — | 137/137, 137/137 | 3/137 | — |

<!-- /round8-paired -->

## 横向对比 Apple M5 Max (128 GiB)

使用 `superfast`（`feat/m5-max-128g-bf16-ll12`）完全相同的 `paired_m5.py` 客户端与 `m5-1227-1448` 题集重跑 **Zero-CUDA Direct** 版 [portable](bench/results/round8/m5/direct-portable.json)、[C=16](bench/results/round8/m5/direct-c16.json) 和 [long128](bench/results/round8/m5/direct-long128.json) 三套标准评测（共 28 批 / 80 请求），并列对比同机历史 CUDA 版（`8d73939`）以及 Apple M5 Max（40 核 GPU · 128 GiB）的 `MLX-8bit` 与满血 `BF16 LL12` 实测归档。[详细四分表报告](bench/results/m5_horizontal/BENCHMARK_VS_M5_MAX_128G.md)

<!-- round8-m5 -->

| 场景 | N1X Zero-CUDA | N1X CUDA 8d73939 | M5 MLX-8bit | M5 BF16 LL12 | Zero-CUDA 加速比（CUDA / 8-bit / BF16） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 启动至就绪 (portable), s | 1.97 | **1.63** | 1.65 | 4.45 | 0.83× / 0.83× / 2.26× |
| 峰值进程 RSS (portable), GiB | 57.53 | **57.04** | 59.71 | 65.83 | 0.992× / 1.038× / 1.144× |
| llm/C1 E2E, tok/s | 145.10 | **160.23** | 133.70 | 54.00 | 0.906× / 1.085× / 2.69× |
| llm/C1 TTFT, ms | 65.51 | **56.84** | 68.58 | 186.93 | 0.868× / 1.047× / 2.85× |
| sf/C1 E2E, tok/s | 109.22 | 113.82 | **131.42** | 53.72 | 0.960× / 0.83× / 2.03× |
| sf/C1 TTFT, ms | 73.17 | **66.25** | 101.00 | 262.43 | 0.905× / 1.38× / 3.59× |
| Story · 首次 TTFT, ms | 65.31 | **57.62** | 69.85 | 95.63 | 0.882× / 1.070× / 1.46× |
| Story ×3 E2E, tok/s | 92.94 | 101.06 | **125.79** | 47.82 | 0.920× / 0.74× / 1.94× |
| Story ×3 TTFT, ms | 3.18 | 2.70 | **2.07** | 4.65 | 0.850× / 0.65× / 1.46× |
| Code Rename · 首次 E2E, tok/s | **622.05** | 582.41 | 248.63 | 153.34 | 1.068× / 2.50× / 4.06× |
| Code Rename · 首次 TTFT, ms | 241.85 | **233.74** | 556.26 | 1,263.46 | 0.966× / 2.30× / 5.22× |
| Code Rename · 缓存重复 E2E, tok/s | **831.24** | 756.04 | 314.14 | 210.25 | 1.099× / 2.65× / 3.95× |
| Code Rename · 缓存重复 TTFT, ms | 3.79 | 2.50 | **2.28** | 4.26 | 0.66× / 0.60× / 1.125× |
| llm/C2 E2E, tok/s | 181.02 | **208.70** | 175.35 | 65.16 | 0.867× / 1.032× / 2.78× |
| llm/C2 TTFT, ms | **35.01** | 73.08 | 42.26 | 106.21 | 2.09× / 1.21× / 3.03× |
| llm/C4 E2E, tok/s | 261.67 | **292.62** | 220.68 | 86.59 | 0.894× / 1.19× / 3.02× |
| llm/C4 TTFT, ms | 43.96 | 71.13 | **42.68** | 110.41 | 1.62× / 0.971× / 2.51× |
| llm/C8 E2E, tok/s | 253.31 | **287.93** | 260.67 | 107.42 | 0.880× / 0.972× / 2.36× |
| llm/C8 TTFT, ms | 97.61 | 79.55 | **75.62** | 126.29 | 0.81× / 0.77× / 1.29× |
| llm/C16 E2E, tok/s | 344.28 | **431.66** | 342.85 | 130.38 | 0.80× / 1.004× / 2.64× |
| llm/C16 TTFT, ms | **197.49** | 315.88 | 568.83 | 758.82 | 1.60× / 2.88× / 3.84× |
| sf/C2 E2E, tok/s | 136.40 | **157.60** | 144.93 | 57.19 | 0.865× / 0.941× / 2.38× |
| sf/C2 TTFT, ms | 35.76 | **31.41** | 45.82 | 111.45 | 0.878× / 1.28× / 3.12× |
| sf/C4 E2E, tok/s | 194.95 | **218.12** | 210.19 | 88.09 | 0.894× / 0.927× / 2.21× |
| sf/C4 TTFT, ms | 54.76 | 80.51 | **50.91** | 129.47 | 1.47× / 0.930× / 2.36× |
| sf/C8 E2E, tok/s | 232.96 | **287.87** | 233.05 | 102.12 | 0.81× / ≈1× / 2.28× |
| sf/C8 TTFT, ms | 107.25 | **88.72** | 114.11 | 275.25 | 0.83× / 1.064× / 2.57× |
| sf/C16 E2E, tok/s | 310.27 | **394.39** | 303.04 | 115.77 | 0.79× / 1.024× / 2.68× |
| sf/C16 TTFT, ms | 414.41 | **386.52** | 668.92 | 1,621.33 | 0.933× / 1.61× / 3.91× |
| 7.5K 冷读 TTFT, ms | 2,122.33 | **1,880.05** | 5,412.49 | 7,984.18 | 0.886× / 2.55× / 3.76× |
| 7.5K 冷读预填充, tok/s | 3,569.19 | **4,029.14** | 1,399.54 | 948.75 | 0.886× / 2.55× / 3.76× |
| 29.3K 冷读 TTFT, ms | 7,895.24 | **7,188.70** | 20,980.17 | 32,190.36 | 0.911× / 2.66× / 4.08× |
| 29.3K 冷读预填充, tok/s | 3,720.34 | **4,086.00** | 1,400.04 | 912.48 | 0.911× / 2.66× / 4.08× |
| 127.5K 冷读 TTFT, ms | 37,558.98 | **35,002.43** | 126,614.49 | 159,703.61 | 0.932× / 3.37× / 4.25× |
| 127.5K 冷读预填充, tok/s | 3,395.03 | **3,643.00** | 1,007.10 | 798.44 | 0.932× / 3.37× / 4.25× |
| 29.3K 原样重问 TTFT, ms | 3.13 | 3.10 | **2.10** | 4.31 | 0.988× / 0.67× / 1.37× |
| 127.5K 原样重问 TTFT, ms | 5.89 | **1.56** | 2.87 | 3.67 | 0.26× / 0.49× / 0.62× |
| 7.5K 换问 TTFT, ms | 52.51 | **46.45** | 372.02 | 368.14 | 0.885× / 7.08× / 7.01× |
| 29.3K 换问 TTFT, ms | 50.39 | **48.47** | 164.14 | 325.58 | 0.962× / 3.26× / 6.46× |
| 127.5K 换问 TTFT, ms | 65.28 | **56.75** | 202.00 | 325.30 | 0.869× / 3.09× / 4.98× |
| 29.3K 多轮追问 TTFT, ms | 62.24 | **55.49** | 70.41 | 167.71 | 0.892× / 1.131× / 2.69× |
| 与 Zero-CUDA 输出一致 | — | 32/80 | 2/80 | 2/80 | — |

<!-- /round8-m5 -->

## 相对 Basalt 的核心优化点

1. **共享 1M KV 缓存池**
   64 个槽位共享可容纳 `1,077,248` 个词元的 INT8 物理缓存，每页存放 64 个词元。空闲槽位各保留两页，单个请求即可用满整个上下文窗口。
2. **面向长文问答的前缀缓存**
   引擎在文末问题之前或对话轮次交界处保存 GDN 循环状态和写时复制的 QSA 分页。原样重问时复用末层隐藏向量，贪心采样还能直接复用主模型在完整词表上的预测结果。
3. **张量核心加速预填充**
   加载时将 HC8 权重打包为 FP16 分块。预填充超过 256 行时使用缓存的 INT8 注意力投影，较短的分块和草稿验证保留 Q6_K。达到 512 行时，用 BF16 存储残差和专家中间结果以减少内存读写。这些改动会影响舍入，可用 `--scalar-order` 恢复原有的单行归约顺序。
4. **单流 MTP 引导与逐词验证**
   单流 Hybrid 用原生 MTP 与 DFlash2 按 3∶1 混合首词分数，再由 32 路候选逐层计算转移分数。默认神经树预算为 12 行，编辑匹配和后缀延续最长可提议 63 词。主模型保留 Q6_K 投影、双项 NVFP4 激活和完整 248,320 行 Q8_0 输出头。

## 服务功能

- 在 `/` 使用流式对话、Answer Now、请求监控、日志和费用统计。`/docs`、`/redoc` 和 `/openapi.json` 提供 API 说明。`/metrics?format=prometheus` 导出指标。
- 支持 Chat、Responses、Messages 与 KoboldCpp，提供 JSON Schema 子集、GBNF 掩码、严格工具参数、扩展采样和内联文档。可用 `--vision dynamic` 按需加载视觉塔，用 `--media-cache` 复用图片特征。
- 配置文件可注册多个模型，N1X 一次驻留一个。支持 `--lazy`、空闲休眠和卸载、按请求切换模型、独立分词器，以及免 GPU 的 `--mock-engine --script` 协议回放。
- [参数范围与性能实测](docs/round6.md)列出单卡与内置引擎的限制。[独立 MTP 实测](docs/round5-mtp.md)保留早期数据。可选的 `--kv nvfp4` 会引入量化误差。

## 快速开始（同时支持 Zero-CUDA Direct 与 CUDA 双后端）

同一套引擎与算子源码通过 `include/sf_gpu.hpp` 抽象层同时支持两种编译与运行模式，产物分目录并存、互不覆盖：
- **`BACKEND=direct`（默认，Zero-CUDA Direct-Blackwell）**：输出至 `build/direct` 与 `bin/superfast`，直接经 OpenRM/UVM、GPFIFO、QMD v5.0 与用户态 MMIO 门铃驱动 `sm_121a`，零 `libcudart` / `libcuda.so.1` 依赖（需 ARM64 Linux、GB10B 与 OpenRM `620.85.02`）。
- **`BACKEND=cuda`（标准 CUDA Graph 模式）**：输出至 `build/cuda-ref` 与 `bin/cuda-ref/superfast`，走标准 `cuda_runtime` / `libcuda.so.1` 与 CUDA Graph。

将模型包放入 `../models/Qwen4-35B-A3B-Uncensored-Basalt/`，也可设置 `SF_MODEL` 指定文件路径。分词器测试需要 `SF_BASALT_ROOT`（默认 `../basalt`）下的 Basalt 对照文件和 Python 的 `regex` 包。[运行时架构](docs/direct-blackwell.md) · [Round 3 归档](docs/round3.md)

```bash
# 1a. 编译与审计默认 Zero-CUDA Direct 后端（产物位于 ./bin/superfast）
source scripts/env_cuda.sh && make -j8 all && make audit

# 1b. 编译与审计标准 CUDA 后端（产物并存于 ./bin/cuda-ref/superfast，不覆盖 Direct）
source scripts/env_cuda.sh && make -j8 BACKEND=cuda all && make BACKEND=cuda audit

# 2. 运行全套单元与 1M KV 回归测试（需独占 GPU）
./scripts/gpu_guard.sh check && SF_TEST_1M=1 make -j8 check && make check-direct
# 如需跑 CUDA 后端回归：./scripts/gpu_guard.sh check && SF_TEST_1M=1 make -j8 BACKEND=cuda check

# 3. 启动服务（Zero-CUDA Direct 用 ./bin/superfast；CUDA 模式改为 ./bin/cuda-ref/superfast）
./scripts/gpu_guard.sh check && ./bin/superfast serve --model "$SF_MODEL" \
    --alias qwen4-35b-a3b --host 127.0.0.1 --port 8000 --kv int8 \
    --max-context 1048576 --kv-pool-tokens 1048576 --max-running 64 \
    --drafter hybrid --spec 12 --spec-chain 63 --no-two-block-df \
    --vram-reserve-mib 24576 --fit-max-tokens
```

- **服务接口**包括 `/v1/chat/completions`、`/v1/completions`、`/v1/responses`、`/v1/messages`、`/v1/messages/count_tokens`、`/v1/models`、`/tokenize`、`/detokenize`、`/health` 和 `/metrics`。
- **智能体调用工具**时可使用模型名 `qwen4-35b-a3b`。Claude Code 可通过 Anthropic 消息接口接入，Orca 和 Codex 可通过 OpenAI 对话及响应接口接入。客户端负责执行工具并回传结果。

## 复现基准测试

从项目根目录构建 Direct 后端并保持 GPU 独占。脚本依次启动本地回环服务、核对进程库映射、退出服务。将 `M5_REF` 设为 [superfast 的 a7a6226 版本](https://github.com/doge-rgb/superfast/tree/a7a6226) 所在目录，只需要 `bench/paired_m5.py` 和[脚本](bench/round3_m5.py)列出的两份 golden JSON。输出目录应使用新路径。配对报告读取归档的 Basalt JSON，无需启动 Basalt。

```bash
source scripts/env_cuda.sh
make -j8 all && make audit
out="build/round8-$(date +%Y%m%d-%H%M%S)"
python3 -B bench/round8_run.py --reference "$M5_REF" --out "$out"
python3 -B bench/round8_report.py --out "$out"
```

同场正反序对照需在运行命令中加上 `--r7 "$R7_BIN"`，指向已归档的 R7 `superfast`。同目录需有 `superfast-bench`，脚本会核对两个二进制的 SHA-256。详见[分项数据与限制](docs/round8.md)。

[工具调用验收](bench/results/round8/tools-direct.json)覆盖 11 个 HTTP 用例，以及 Messages、Responses 各一次固定文件读取与结果回传。后两项验证协议，未运行外部智能体 CLI。[历史 CLI 实测](bench/results/live_agent_tools.json) 单独保留。

可用 `python3 -B bench/round8_report.py` 离线复核已发布的表格。历史数据见 [151 请求测试](bench/results/paired_1m/)、[M5 归档](bench/results/m5_horizontal/) 和[贪心解码一致性测试](bench/results/paired_1m/parity.json)。
