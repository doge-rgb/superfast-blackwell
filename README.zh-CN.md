# superfast-blackwell

[English](README.md) | **简体中文**

[Basalt](https://github.com/jesdga95/basalt) 是我们在 NVIDIA Blackwell 上实测最快的开源本地大模型推理框架。**superfast-blackwell** 默认采用 **Zero-CUDA Direct-Blackwell**，直接通过 OpenRM/UVM、GPFIFO、QMD v5.0 和用户态 MMIO 门铃驱动 `sm_121a`，运行时无需 `libcudart` 或 `libcuda.so.1`。支持 Qwen4-35B-A3B NVFP4、DFlash2 和 **1M（1,048,576 词元）** 原生上下文，覆盖 Basalt 0.10.0 的 [28 条 OpenAPI 路径和 79 个同名服务参数](bench/results/round11/compatibility.json)。

RTX Spark N1X，1M 上下文，64 槽，INT8 KV，Hybrid `--spec 12 --spec-chain 63`。Direct 为本轮 Round 11（双缓冲 4-Warp 预重排 BF16 Router 3 CTAs/SM + 宽度自适应共享专家 L2 预取、`M=32..64` 合并访存 `gdn_roots_stripe_kernel<true>` 8 CTAs/SM、全链路 100% MoE Direct PDL + GateUp EarlyTransfer / Max8、PLE BF16 预重排单次打包、GDN 窄卷积与提前状态预载、以及 DFlash2/QSA 双缓冲 KV + 全稠密快路径）实测结果，CUDA Graph 和 Basalt 为相同请求的同机归档。单流几何平均取八项首次请求，并发吞吐按总词元数除以批次墙钟时间。[137 个请求](bench/results/round11/ab-direct.json) · [工具调用](bench/results/round11/tools-direct.json) · [方法与物理屋顶线](docs/round11.md)

<!-- round11-paired -->

| 场景 | Zero-CUDA Direct | CUDA Graph | Basalt 0.10.0 | 加速比（CUDA / Basalt） |
| --- | ---: | ---: | ---: | ---: |
| 启动至就绪, s | **2.01** | 2.12 | 23.96 | 1.052× / 11.91× |
| 峰值内存, GiB | 57.21 | **56.99** | 67.33 | 0.996× / 1.18× |
| 单流首次请求几何平均 E2E, tok/s | **210.54** | 177.36 | 121.80 | 1.19× / 1.73× |
| 故事创作 · 首次 E2E, tok/s | **100.61** | 82.45 | 64.16 | 1.22× / 1.57× |
| 故事创作 · 首次 TTFT, ms | 64.61 | **63.58** | 211.10 | 0.984× / 3.27× |
| 故事创作 · 缓存重复 E2E, tok/s | **102.62** | 84.33 | 69.25 | 1.22× / 1.48× |
| 故事创作 · 缓存重复 TTFT, ms | 1.96 | **1.49** | 76.06 | 0.76× / 38.87× |
| 简短对话 E2E, tok/s | **124.48** | 103.60 | 83.03 | 1.20× / 1.50× |
| 简短对话 TTFT, ms | **73.42** | 75.17 | 269.64 | 1.024× / 3.67× |
| 代码重命名 · 首次 E2E, tok/s | **624.03** | 500.32 | 214.83 | 1.25× / 2.90× |
| 代码重命名 · 首次 TTFT, ms | **252.46** | 253.55 | 477.67 | 1.004× / 1.89× |
| 代码重命名 · 缓存重复 E2E, tok/s | **843.82** | 578.86 | 251.33 | 1.46× / 3.36× |
| 代码重命名 · 缓存重复 TTFT, ms | 2.66 | **2.11** | 62.78 | 0.79× / 23.63× |
| 代码重构 E2E, tok/s | **567.73** | 483.52 | 209.79 | 1.17× / 2.71× |
| Python E2E, tok/s | **160.89** | 125.00 | 94.84 | 1.29× / 1.70× |
| 长代码 E2E, tok/s | **163.48** | 139.58 | 111.06 | 1.17× / 1.47× |
| JSON / SQL E2E, tok/s | **156.61** | 135.91 | 104.17 | 1.15× / 1.50× |
| 推理 E2E, tok/s | **211.23** | 199.87 | 183.81 | 1.057× / 1.149× |
| C=1 E2E, tok/s | **116.73** | 102.86 | 70.59 | 1.135× / 1.65× |
| C=2 E2E, tok/s | **151.32** | 132.35 | 93.59 | 1.143× / 1.62× |
| C=4 E2E, tok/s | **206.88** | 174.40 | 124.79 | 1.19× / 1.66× |
| C=8 E2E, tok/s | **244.07** | 212.87 | 148.81 | 1.147× / 1.64× |
| C=16 E2E, tok/s | **333.22** | 283.18 | 173.22 | 1.18× / 1.92× |
| C=32 E2E, tok/s | **432.64** | 381.25 | 195.91 | 1.135× / 2.21× |
| C=64 E2E, tok/s | **537.76** | 458.49 | 217.19 | 1.17× / 2.48× |
| 确定性准确率 | 5/5 | 5/5 | 5/5 | — |
| 工具调用验收 | 13/13 | — | — | — |
| 与 Direct 输出一致 | — | 137/137, 137/137 | 3/137 | — |

<!-- /round11-paired -->

## 横向对比 Apple M5 Max (128 GiB)

使用 `superfast`（`feat/m5-max-128g-bf16-ll12`）完全相同的 `paired_m5.py` 客户端与 `m5-1227-1448` 题集重跑 **Zero-CUDA Direct** 版 [portable](bench/results/round11/m5/direct-portable.json)、[C=16](bench/results/round11/m5/direct-c16.json) 和 [long128](bench/results/round11/m5/direct-long128.json) 三套标准评测（共 28 批 / 80 请求），并列对比同机历史 CUDA 版（`8d73939`）以及 Apple M5 Max（40 核 GPU · 128 GiB）的 `MLX-8bit` 与满血 `BF16 LL12` 实测归档。[详细四分表报告](bench/results/m5_horizontal/BENCHMARK_VS_M5_MAX_128G.md)

<!-- round11-m5 -->

| 场景 | N1X Zero-CUDA | N1X CUDA 8d73939 | M5 MLX-8bit | M5 BF16 LL12 | Zero-CUDA 加速比（CUDA / 8-bit / BF16） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 启动至就绪 (portable), s | 1.88 | **1.63** | 1.65 | 4.45 | 0.871× / 0.877× / 2.37× |
| 峰值进程 RSS (portable), GiB | 57.50 | **57.04** | 59.71 | 65.83 | 0.992× / 1.038× / 1.145× |
| llm/C1 E2E, tok/s | 159.31 | **160.23** | 133.70 | 54.00 | 0.994× / 1.19× / 2.95× |
| llm/C1 TTFT, ms | 63.95 | **56.84** | 68.58 | 186.93 | 0.889× / 1.072× / 2.92× |
| sf/C1 E2E, tok/s | 115.84 | 113.82 | **131.42** | 53.72 | 1.018× / 0.881× / 2.16× |
| sf/C1 TTFT, ms | 74.16 | **66.25** | 101.00 | 262.43 | 0.893× / 1.36× / 3.54× |
| Story · 首次 TTFT, ms | 60.07 | **57.62** | 69.85 | 95.63 | 0.959× / 1.16× / 1.59× |
| Story ×3 E2E, tok/s | 101.80 | 101.06 | **125.79** | 47.82 | 1.007× / 0.81× / 2.13× |
| Story ×3 TTFT, ms | 3.79 | 2.70 | **2.07** | 4.65 | 0.71× / 0.55× / 1.23× |
| Code Rename · 首次 E2E, tok/s | **631.79** | 582.41 | 248.63 | 153.34 | 1.085× / 2.54× / 4.12× |
| Code Rename · 首次 TTFT, ms | 244.75 | **233.74** | 556.26 | 1,263.46 | 0.955× / 2.27× / 5.16× |
| Code Rename · 缓存重复 E2E, tok/s | **839.69** | 756.04 | 314.14 | 210.25 | 1.111× / 2.67× / 3.99× |
| Code Rename · 缓存重复 TTFT, ms | 3.04 | 2.50 | **2.28** | 4.26 | 0.82× / 0.75× / 1.40× |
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
| 7.5K 冷读 TTFT, ms | 2,085.81 | **1,880.05** | 5,412.49 | 7,984.18 | 0.901× / 2.59× / 3.83× |
| 7.5K 冷读预填充, tok/s | 3,631.69 | **4,029.14** | 1,399.54 | 948.75 | 0.901× / 2.59× / 3.83× |
| 29.3K 冷读 TTFT, ms | 7,775.29 | **7,188.70** | 20,980.17 | 32,190.36 | 0.925× / 2.70× / 4.14× |
| 29.3K 冷读预填充, tok/s | 3,777.74 | **4,086.00** | 1,400.04 | 912.48 | 0.925× / 2.70× / 4.14× |
| 127.5K 冷读 TTFT, ms | 37,610.89 | **35,002.43** | 126,614.49 | 159,703.61 | 0.931× / 3.37× / 4.25× |
| 127.5K 冷读预填充, tok/s | 3,390.35 | **3,643.00** | 1,007.10 | 798.44 | 0.931× / 3.37× / 4.25× |
| 29.3K 原样重问 TTFT, ms | 2.66 | 3.10 | **2.10** | 4.31 | 1.17× / 0.79× / 1.62× |
| 127.5K 原样重问 TTFT, ms | 5.74 | **1.56** | 2.87 | 3.67 | 0.27× / 0.50× / 0.64× |
| 7.5K 换问 TTFT, ms | 52.28 | **46.45** | 372.02 | 368.14 | 0.889× / 7.12× / 7.04× |
| 29.3K 换问 TTFT, ms | 50.91 | **48.47** | 164.14 | 325.58 | 0.952× / 3.22× / 6.39× |
| 127.5K 换问 TTFT, ms | 65.94 | **56.75** | 202.00 | 325.30 | 0.861× / 3.06× / 4.93× |
| 29.3K 多轮追问 TTFT, ms | 56.39 | **55.49** | 70.41 | 167.71 | 0.984× / 1.25× / 2.97× |
| 与 Zero-CUDA 输出一致 | — | 32/80 | 2/80 | 2/80 | — |

<!-- /round11-m5 -->

## 物理屋顶线分析（硬件极限 vs 当前实测与瓶颈）

单流解码（`C=1`）受 **GB10B 256-bit LPDDR5X 统一内存带宽**强约束（实测持续有效带宽 **`250 GB/s`**，引脚理论峰值 **`273 GB/s`**）。按 Qwen4-35B-A3B NVFP4 + DFlash2 每步精确冷读取流量核算（非路由固定基线 `2,389–2,456 MB/步` 含稠密/注意力投影 `1,049 MB`、HC8 三读、共享专家、Layer-1 PLE、`60 MiB` GDN 状态与 Draft/Commit，约 `9.56–9.82 ms`；40 层每多激活 1 个唯一路由专家增加 `70.78 MB` = `0.283 ms`），Round 11 Zero-CUDA Direct 与硬件屋顶线的对照如下（推导与 13 组消融见 [docs/round11.md](docs/round11.md)）：

| 维度 / 工况 | 理论物理下限（`250 GB/s` 持续 / `273 GB/s` 峰值） | 当前实测（Round 11 Direct） | 硬件带宽逼近度（持续 / 峰值） |
| :--- | ---: | ---: | ---: |
| 非路由固定基线（`2.39–2.46 GB/步`） | `9.56–9.82 ms` / `8.75–9.00 ms` | Router 预重排 + 融合打包 + PDL 全覆盖 | — |
| `M=8`（`U ≈ 24–28` 唯一专家/层，`4.1–4.4 GB/步`） | **`16.4–17.6 ms/步`** / `15.0–16.1 ms/步` | `Story` / `sf/story` **`18.3–18.6 ms/步`** | **`~89%–96%`** / `~81%–88%` |
| `M=12`（`U ≈ 34` 唯一专家/层，`4.8–4.9 GB/步`） | **`19.2–19.6 ms/步`** / `17.6–17.9 ms/步` | `Python` / `Long code` **`20.7–21.5 ms`**；`Reasoning` **`23.3 ms`** | **`~84%–93%`** / `~77%–85%` |
| 高并发 `C=32..64`（`60 MiB/槽` GDN 状态 + 路由专家） | 受 `3.84 GiB` GDN 循环状态读写与专家带宽主导 | `C=32` **`432.64`**（`70.8 ms/步`）；`C=64` **`537.76 tok/s`**（`113.2 ms/步`） | 8 CTAs/SM 合并访存 GDN（`M=64` GDN 降 `-6.2%`） |
| 单流 E2E 出字速度（`接受词数 ÷ 单步耗时`） | 无损开放式无法达 `500 tok/s`（需 `M≈20` 且接受率 `≥95%`） | 8 项几何平均 **`210.54`**；开放式 **`100.6–211.2`**；代码编辑 **`568–844 tok/s`** | 开放式受草稿熵封顶；高重复编辑已超 `500` |

**为什么还差最后 `~4%–11%`（`~1.0–2.2 ms/步`），以及开放式单流为什么到不了 `500 tok/s`？**

1. **硬件内存带宽墙（决定单步耗时硬下限）**：单步验证必须实打实从 LPDDR5X 搬运 `4.1–4.9 GB` 权重与状态，256-bit 总线物理上锁死了 `16.4–19.6 ms/步`（即使按 `273 GB/s` 理论引脚峰值零开销计算也无法低于 `15.0–17.9 ms/步`）。
2. **剩余 `~1.0–2.2 ms/步` 的微架构与控制尾差**：
   - **40 层串行链尾气泡**：Direct `M=8` MoE PDL 锁存率已做到 `858/858 (100%)` 且 BF16 Router 已提至 `3 CTAs/SM`，但 40 层串联核的收尾与依赖边沿仍会累积毫秒级微气泡。
   - **稀疏 MoE 的零散访存与 L2 争抢**：每层动态路由的零散专家导致 DRAM 开行开销与 L2 竞争——Round 10 与 Round 11 消融实测显示，在 `M≥8` 强行预取 `shexp_down`、折叠 Q6/Draft 分量或在 `M=12` 对 `MoE Down` 启用 `EarlyTransfer` 反而挤出工作集或推高寄存器压力而降低吞吐。
   - **固定非权重开销**：`60 MiB` GDN 循环状态读写、DFlash2 草稿前向与树打分、KV/状态提交以及门铃同步往返。
3. **无损投机接受率的算法天花板（决定开放式 `tok/s` 上限）**：在严格保证输出分布零漂移（`137/137` 逐字一致）的前提下，出字速度等于 `平均接受词数 ÷ 单步耗时`。开放式任务受模型本身预测熵制约，平均接受长度在 `1.92`（`Story`）到 `5.05 tok/步`（`Reasoning`）；若扩大树宽 `M` 换取更多命中，又会激活更多唯一专家、推高单步耗时。只有代码重命名/重构这类高可预测任务（`55.9–59.6 tok/步`）能直接突破 `568–844 tok/s`。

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
out="build/round11-$(date +%Y%m%d-%H%M%S)"
python3 -B bench/round11_run.py --reference "$M5_REF" --out "$out"
python3 -B bench/round11_report.py --out "$out"
```

同场正反序对照需在运行命令中加上 `--r10 "$R10_BIN"`，指向已归档的 R10 `superfast`。同目录需有 `superfast-bench`，脚本会核对两个二进制的 SHA-256。详见[分项数据与限制](docs/round11.md)。

[工具调用验收](bench/results/round11/tools-direct.json)覆盖 11 个 HTTP 用例，以及 Messages、Responses 各一次固定文件读取与结果回传。后两项验证协议，未运行外部智能体 CLI。[历史 CLI 实测](bench/results/live_agent_tools.json) 单独保留。

可用 `python3 -B bench/round11_report.py` 离线复核已发布的表格。历史数据见 [Round 10 报告](docs/round10.md)、[Round 9 报告](docs/round9.md)、[Round 8 报告](docs/round8.md)、[151 请求测试](bench/results/paired_1m/)、[M5 归档](bench/results/m5_horizontal/) 和[贪心解码一致性测试](bench/results/paired_1m/parity.json)。
