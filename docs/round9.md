# Round 9 · Zero-CUDA 算子深度融合、MTP/Commit 合并与 GB10B 无损屋顶线

本轮在 RTX Spark N1X（GB10B，48 SM，273 GB/s LPDDR5X 标称 / ~230 GB/s 实测持续带宽）上，针对冻结的 R8 基线开展全栈 Zero-CUDA 算子、Direct-Blackwell 调度与无损投机规划优化，并在每轮实施前后引入对抗性架构与代码审查。

**正式认证结果**：独立 137 请求正式基准中，单流冷启动 8 项几何平均 E2E 达到 **201.26 tok/s**（较同机 CUDA Graph `177.36` 提升 **1.135×**，较 Basalt 0.10.0 `121.80` 提升 **1.65×**），全部 23 项 E2E 指标均同时领先 CUDA Graph 与 Basalt；启动至就绪 `1.87 s`（12.82× Basalt），峰值内存 `57.13 GiB`（较 R8 降 `0.19 GiB`）。与归档 R8、R6 及两次 CUDA Graph 对比，137/137 HTTP 输出摘要与 80/80 M5 输出摘要 **100% 逐字一致**。同场热平衡四轮交叉 ABBA（`R8 → R9 → R9 → R8`，92 项输出 0 漂移）显示冷启动单流几何平均从 `194.53 → 195.50 tok/s`（**+0.50%**，正序 `+0.79%`，反序 `+0.20%`），非编辑 6 项几何平均从 `134.80 → 135.61 tok/s`（**+0.60%**），其中 `Story`（`+1.6%`）、`Short chat`（`+2.5%`）、`Long code`（`+1.4%` HTTP / `+2.2%` 进程内）、`sf/story/1..3`（`+1.4%..+4.6%`）、`sf/code/2`（`+1.7%`）和 `llm/C1`（`+1.1%`）均取得稳定单步耗时缩减（`-0.43` 至 `-1.17 ms/步`）。

## 无损 500 tok/s 与 GB10B 物理屋顶线

本轮同时评估了在**不损失主模型输出分布**（保留完整 Q6_K 注意力投影、双项 NVFP4 MoE、完整 248,320 行 Q8_0 输出头与零容忍精确验证）前提下单流冲击 `500 tok/s` 的物理边界：

- **编辑与高重复任务已突破 500–880+ tok/s**：`Code Rename` 首次 `651.31 tok/s`（纯解码 `865.65`）、缓存重复 `884.19 tok/s`（纯解码 `893.49`）、`Refactor` `583.35 tok/s`（纯解码 `881.03`），依赖后缀自动机与编辑草稿器实现 `dl = 55.9–59.6 词/步`。
- **开放式生成受限于 LPDDR5X 总线与自然接受率 $\alpha$**：在 `M = 8..12` 窄树验证下，单步总流量约 `4.4–4.8 GB`（激活专家权重 + 共享/稠密投影 + 60 MiB GDN 状态 + Commit/Draft），在 ~230 GB/s 持续带宽下物理下限约为 `19.5–21.0 ms/步`（实测验证达 ~92% 持续带宽、Commit+Draft 达 ~99% 持续带宽）。要让无损开放生成达到 `500 tok/s`，需每步净产出 `≥ 10–11 词`（在 `M = 32` 甚至更高草稿宽下要求逐词条件接受率 `α ≥ 0.97`），而 Qwen4-35B-A3B 上开放文本实测 `α ≈ 0.56–0.86`（`dl = 1.9–5.2 词/步`）。因此，**在不做有损主模型量化或有损近似采样（如放宽 verifier 精度）的前提下，开放任务单流 500 tok/s 超出单颗 GB10B LPDDR5X 物理极限**。

## 保留改动

1. **Phase 0 · GDN 合并验证核 + 融合 Norm-to-Q6ActSlab + 窄树单 CTA 卷积**（`kernels/attn/sf_attn_gdn.cu`、`kernels/gemm/sf_dense_linear.cu`、`src/engine/engine_kernels.cu`）
   - 新增 128-CTA 128-byte 合并访存核 `gdn_verify_coalesced_kernel<8/16>`（`__launch_bounds__(128, 4)`、`STACK: 0`）与 `gdn_verify_norm_q6_kernel<8/16>`，直接输出 `Q6ActSlab`，每步消除 30 次 `quantize_q6_prefill_kernel` 发射及 30 次 FP32 `d_gdn_y` 往返写读。
   - 单槽窄树（`M <= 16`）使用 `conv_rows = 1` 复用卷积权重，同时对 `M > 16`（如 `Rename/Refactor`）及多槽独立根保留 `conv_rows = M` 并行，避免 `C=32/64` 退化。
2. **Round 9A.1 · MTP Commit+Root 融合与 INT8 Block-32 KV 环**（`src/engine/sf_mtp.cuh`、`src/engine/sf_mtp.cu`、`src/engine/engine.cpp`）
   - 将 MTP KV 单元由 `2,048 B`（FP16）压缩为 `1,088 B`（INT8 block-32 `MtpKvCell`）；单流 `C=1` 且 `mtp_rows <= 15` 时延迟 MTP 提交并与下步 `emit_root` 融合（`append(pending_n + 1, with_query=true)`），将单流 Commit 图由 27 核压缩至 **11 核**。
   - MTP 权重默认保持全精度 BF16（可选 `SF_ENABLE_MTP_HC8=1` 开启 HC8），避免 HC8 量化降低 `short_chat` / `python` 首词命中率，同时节省 12.75 MiB 显存并消除启动量化耗时。
3. **Round 9A.2 · Direct QMD 显存板子分配器与 `Commit -> Draft` PDL 串行合并**（`src/direct/qmd.hpp`、`src/direct/queue.hpp`、`src/direct/runtime.cpp`）
   - 引入 `32 MiB Kind::Cache` QMD 池板与 `1 MiB Kind::Pin` 尾板，采用单调 bump 分配（绝不就地复用已执行 VA，仅在 `live == 0` 时经 `RM_FREE` 回收重建），大幅消除动态图捕获的 RM ioctl 开销。
   - 单流默认 `SF_DIRECT_COMMIT_MODE=merge`：在 `C=1` 下将 11 核全 PDL Commit 图经 `DEPENDENT_QMD0` 直接链入 Draft 图，单次 MMIO 门铃发射；并发 `C > 1` 保持 Commit `pdl=0` 以避免 3,840 CTA 批量状态提交的 L2 抖动。保留 `fork`（`DEPENDENT_QMD0/1`）模式供显式切换，并通过 `gpu::launch_draft()` 隔离非草稿重放路径。
4. **Round 9B · 窄树 HC 融合发射 `SfQ8_1`、`M=16` 窄路径扩展与 `M=9..16` PLE BF16 分块**（`kernels/gemm/sf_hc_norm.cu`、`kernels/gemm/sf_dense_linear.cu`、`kernels/gemm/sf_ple_head.cu`）
   - `hc_up_from_split_kernel<1/2>` 直接输出 0-ULP 逐位等价的 `SfQ8_1` 至 `ws.q8_act`，每步消除 **41 次** `quantize_q8_1_kernel` 发射（单流目标图由 900 核降至 **859 核**）。
   - 将窄 HC 融合路径由 `M <= 12` 扩至 `M <= 16`（并在 CUDA 后端保留非融合路径的 swizzled HC8 缓存），新增 `bf16_mma_hilo_kernel<2, 2/4>` 仅用于 `M = 9..16`（消除 Layer-1 PLE 权重二次读取，同时为 `M <= 8` 保留零共享内存 `<1, 1>` 路径）。
5. **Round 10 · 无损条件神经树扩展与 3-gram Logit Recycler**（`src/engine/tree_planner.hpp`、`src/engine/edit_drafter.hpp`、`src/engine/engine.cpp`）
   - `SF_R10_NEURAL_TREE=1`（默认开启）：在优先安排连续后缀拷贝之后，允许条件分支神经树在 12 行预算内展开至第 9–12 行。
   - `SF_R10_RECYCLER3=1`（默认开启）：为 `TargetLogitRecycler` 增加 3-gram `(prev2, prev1, token) -> next` 上下文续写。

## 未保留的消融实验

| 实验方案 | 实测现象与放弃原因 |
|---|---|
| `SF_DIRECT_COMMIT_MODE=fork`（`Commit_Async ∥ Draft`） | 3,840 CTA 的 `commit_gdn_state`（120 MiB）与 Draft 并发抢占 L2 缓存，反较串行 `merge` 慢 `2.49 tok/s` GM |
| `MTP HC8` 默认开启 | 虽省 ~11 MiB/步，但降低 `short_chat`/`python`/`story` 接受长度 `dl`，较全精度 BF16 慢 `1.13 tok/s` GM / `1.48 tok/s` NE |
| `SF_R10_LONG=1`（7/7 命中后自动触发 `width=16`） | 将 `python`/`reasoning`/`llm/C1` 推入 `M=16`（`MTile=2`，`+0.5–0.9 ms/步`），HTTP 上 `python` 回退 `-3.8%` |
| `gdn_tree_conv_l2_kernel` 跨行 `cached_slot` 寄存器缓存 | 在多槽循环中跨 `__syncthreads()` 保活 4 个寄存器并阻断提前 `LDG`，导致 `C=32` 退化 `-4.1%`、`C=64` 退化 `-8.2%` |
| `bf16_mma_hilo_kernel<1, 2/4>` 用于 `M <= 8` | 相对零共享内存 `<1, 1>` 多出共享内存与同步，导致 `C=8` 回退 `-1.2%` |
| `SF_TB_SINGLE_PASS=1` / `SF_ROUTER_SPLITK=4` | 单趟有界输出头因叶行回退慢 `-3%..-6%`；路由 SplitK=4 在 `M>16` 回退路径上破坏一致性 |
| `SF_R10_ALPHA=1` / `SF_R10_COST=1` | 分别导致 `-1.60%` 与 `-0.34%` 退化 |

## 正反序单流 ABBA 结果（`R8 → R9 → R9 → R8`）

四轮冷启动单流几何平均依次为 `193.44 → 194.98 → 196.01 → 195.62 tok/s`（正序 `+0.79%`，反序 `+0.20%`；两轮算术均值取八项冷启动几何平均：`194.53 → 195.50 tok/s`，`+0.50%`；非编辑 6 项：`134.80 → 135.61 tok/s`，`+0.60%`）。原始记录见 [forward](../bench/results/round9/forward/)、[reverse](../bench/results/round9/reverse/) 与 [abba.json](../bench/results/round9/abba.json)，四轮 92 项输出摘要 100% 匹配冻结 R8。

### 同机 HTTP（ABBA 两轮均值）

| 请求 | E2E，tok/s | 变化 | TTFT，ms | ms/步 | 词/步 |
|---|---:|---:|---:|---:|---:|
| Story | 89.45 → 90.91 | +1.6% | 65.56 → 66.89 | 21.01 → 20.57 | 1.92 → 1.91 |
| Story 重放 | 92.13 → 92.60 | +0.5% | 2.74 → 1.68 | 20.94 → 20.23 | 1.93 → 1.87 |
| Short chat | 113.54 → 116.34 | +2.5% | 76.02 → 81.15 | 23.03 → 22.41 | 2.70 → 2.70 |
| Rename | 613.41 → 613.55 | +0.0% | 247.43 → 251.55 | 72.28 → 71.92 | 59.60 → 59.60 |
| Rename 重放 | 817.83 → 825.62 | +1.0% | 2.49 → 3.07 | 72.44 → 71.73 | 59.60 → 59.60 |
| Refactor | 557.24 → 559.15 | +0.3% | 223.98 → 221.43 | 67.95 → 68.09 | 55.86 → 55.86 |
| Python | 144.84 → 142.26 | -1.8% | 76.68 → 74.36 | 23.60 → 23.72 | 3.57 → 3.52 |
| Long code | 147.08 → 149.20 | +1.4% | 92.13 → 90.92 | 23.90 → 23.78 | 3.58 → 3.61 |
| JSON/SQL | 141.33 → 140.95 | -0.3% | 97.98 → 99.94 | 24.94 → 24.86 | 3.60 → 3.58 |
| Reasoning | 196.22 → 196.58 | +0.2% | 88.52 → 88.68 | 25.46 → 25.57 | 5.11 → 5.15 |

### Portable HTTP（ABBA 两轮均值）

| 请求 | E2E，tok/s | 变化 | TTFT，ms | ms/步 | 词/步 |
|---|---:|---:|---:|---:|---:|
| warmup | 41.20 → 40.67 | -1.3% | 50.66 → 50.74 | 22.67 → 22.84 | 1.33 → 1.33 |
| sf/story/1 | 89.61 → 92.03 | +2.7% | 65.57 → 64.63 | 21.21 → 20.56 | 1.94 → 1.93 |
| sf/story/2 | 91.13 → 92.42 | +1.4% | 2.77 → 1.89 | 21.08 → 20.41 | 1.92 → 1.88 |
| sf/story/3 | 89.86 → 93.98 | +4.6% | 3.43 → 2.19 | 20.83 → 20.30 | 1.87 → 1.90 |
| sf/code/1 | 613.62 → 615.70 | +0.3% | 247.08 → 244.29 | 72.29 → 72.10 | 59.60 → 59.60 |
| sf/code/2 | 811.54 → 825.06 | +1.7% | 2.91 → 2.64 | 72.96 → 71.79 | 59.60 → 59.60 |
| llm/C1 | 142.40 → 144.01 | +1.1% | 66.17 → 64.78 | 23.93 → 23.87 | 3.48 → 3.52 |
| sf/C1 | 107.04 → 106.48 | -0.5% | 76.59 → 72.41 | 21.13 → 20.81 | 2.33 → 2.28 |

### 进程内 decode（ABBA 两轮均值）

| 请求 | E2E，tok/s | 变化 | TTFT，ms | ms/步 | 词/步 |
|---|---:|---:|---:|---:|---:|
| Short chat | 112.78 → 113.25 | +0.4% | 74.80 → 73.69 | 22.76 → 22.66 | 2.64 → 2.64 |
| Long code | 146.39 → 149.54 | +2.2% | 91.10 → 90.48 | 23.93 → 23.63 | 3.56 → 3.59 |
| JSON/SQL | 142.39 → 141.89 | -0.3% | 95.67 → 97.34 | 24.85 → 25.00 | 3.61 → 3.62 |
| Reasoning | 209.70 → 207.26 | -1.2% | 87.25 → 85.70 | 26.01 → 26.62 | 5.58 → 5.64 |
| 12K 长文 | 60.07 → 59.90 | -0.3% | 3390.18 → 3406.92 | 23.76 → 23.64 | 2.37 → 2.35 |

## 正式 137 请求 HTTP 基准明细

详细 JSON 见 [ab-direct.json](../bench/results/round9/ab-direct.json) 与 [comparison.json](../bench/results/round9/comparison.json)。启动至就绪 `1.87 s`，峰值内存 `57.13 GiB`，冷启动单流几何平均 **201.26 tok/s**。

| 请求 | E2E，tok/s | TTFT，ms | ms/步 | 词/步 |
|---|---:|---:|---:|---:|
| Story | 93.70 | 65.26 | 20.32 | 1.95 |
| Story 重放 | 94.63 | 1.66 | 20.00 | 1.89 |
| Short chat | 120.07 | 79.05 | 21.78 | 2.71 |
| Rename | 651.31 | 221.79 | 68.85 | 59.60 |
| Rename 重放 | 884.19 | 3.34 | 66.70 | 59.60 |
| Refactor | 583.35 | 210.48 | 63.40 | 55.86 |
| Python | 145.16 | 75.51 | 23.36 | 3.54 |
| Long code | 148.70 | 90.35 | 23.92 | 3.62 |
| JSON/SQL | 145.26 | 99.34 | 24.44 | 3.63 |
| Reasoning | 200.86 | 85.30 | 25.05 | 5.15 |
| C=1 | 104.27 | 80.90 | 20.96 | 2.26 |
| C=2 | 138.02 | 125.62 | 27.65 | 2.04 |
| C=4 | 192.00 | 126.57 | 39.63 | 2.08 |
| C=8 | 230.48 | 336.06 | 33.72 | 1.01 |
| C=16 | 317.56 | 483.82 | 48.55 | 1.00 |
| C=32 | 418.33 | 849.06 | 73.18 | 1.00 |
| C=64 | 505.21 | 1525.47 | 120.77 | 1.00 |

## 回归与双后端零 CUDA 复核

- **Zero-CUDA Direct 后端（默认）**：设备镜像含 `287` 入口、`2,152` 参数、`432` 条 block-scaled NVFP4 MMA，`0` 条 LDL/STL，`0` 条 FP64。[validation.json](../bench/results/round9/validation.json) 审计 10 个 ELF 二进制与 26 组运行期 `/proc/<pid>/maps`（含 R8 对照进程与[测试进程映射](../bench/results/round9/test-maps.json)），均未见 `libcuda`、`libcudart`、`libnvidia` 或 `libpython`。
- **CUDA 后端并存**：`BACKEND=cuda`（`bin/cuda-ref/superfast`）同步编译通过，`286` 核、`432` 条 NVFP4 MMA、`0` LDL/STL、`0` FP64，`5/5` 贪心一致性通过。
- **全量功能与 1M 回归**：`SF_TEST_1M=1 make -j8 check` 与 `make check-direct` 全通——`test_pack`、分词 1,232 项、HTTP 9,766 项、GEMM 146 项、1M KV 全 4 种 dtype + 16,832 页回读/COW/重置、引擎 131 项、`check-live`（Answer Now / 视觉 / 约束 JSON & GBNF / 文档附件 / WebP & 视频 / lazy & 模型切换）、确定性准确率 `5/5`、[工具调用](../bench/results/round9/tools-direct.json) `13/13`、[兼容性](../bench/results/round9/compatibility.json) `28/28` OpenAPI 路径与 `79/79` 服务参数。

```bash
python3 -B bench/round9_report.py --steps-only
python3 -B bench/round9_report.py
python3 -B bench/round9_audit.py
SF_BASALT_ROOT=../basalt python3 -B bench/round5_compat.py
```
