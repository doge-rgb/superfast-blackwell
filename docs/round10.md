# Round 10 · 三方物理屋顶线会诊、全链路 PDL 重叠与无损算子逼近物理极限

本轮围绕「单流 500 tok/s」的物理边界开展三方架构会诊（基于实机硬件参数与内核级逐项建模），修正 GB10B 屋顶线算术模型，并在零精度损失、零输出漂移和双后端共存前提下，系统实施五阶段纯算子级优化，经独立对抗性代码审查与完整官方认证。

**正式认证结果**：独立 137 请求正式基准中，单流冷启动 8 项几何平均 E2E 刷新至 **206.81 tok/s**（较同机 CUDA Graph `177.36` 提升 **1.17×**，较 Basalt 0.10.0 `121.80` 提升 **1.70×**），全部 23 项 E2E 指标均同时领先 CUDA Graph 与 Basalt；启动至就绪 `2.13 s`（`11.26×` Basalt），峰值内存 `57.17 GiB`。单流开放式任务全线大幅提速：`Story` 首次 `99.32 tok/s`（纯解码 `101.79`，`19.12 ms/步`）、`Short chat` `121.37 tok/s`（`20.72 ms/步`）、`Python` `155.25 tok/s`（`21.80 ms/步`）、`Long code` `160.54 tok/s`（`22.12 ms/步`）、`Reasoning` `212.18 tok/s`（`23.67 ms/步`）；并发 `C=1..64` 全档位创历史新高（`C=1` `111.15`、`C=4` `200.29`、`C=16` `324.16`、`C=32` `423.43`、`C=64` `510.36 tok/s`）。跨设备 M5 统一协议下 `llm/C1` 升至 **151.06 tok/s**（反超 Apple M5 Max `MLX-8bit` `133.70` 达 **1.130×** / `BF16` `2.80×`），`sf/C1` 升至 `114.91 tok/s`，`llm/C4` `274.77 tok/s`（**1.25×** M5 `MLX-8bit`），`llm/C16` `356.60 tok/s`（**1.040×**），`sf/C16` `319.44 tok/s`（**1.054×**），`127.5K` 冷读预填充达 `3,452.32 tok/s`（**3.43×** M5 `MLX-8bit` / **4.32×** `BF16`）。

同场热平衡四轮交叉 ABBA（`R9 → R10 → R10 → R9`，92 项输出 0 漂移）显示冷启动单流几何平均由 `202.66 → 206.79 tok/s`（**+2.04%**，正序 `+1.83%`，反序 `+2.26%`），**非编辑 6 项几何平均由 `141.15 → 144.89 tok/s`（+2.65%）**，全部 6 项非编辑 HTTP 与全部 5 项进程内 decode 任务无一例外取得正向收益。与归档 R9、R6 及两轮 CUDA Graph 对比，137/137 HTTP 与 80/80 M5 输出摘要 **100% 逐字一致**。

## 三方会诊修正后的 GB10B 无损物理屋顶线

三方会诊逐项核对 Qwen4-35B-A3B NVFP4 + DFlash2 精确字节流量（修正了专家大小 `1.6875 MiB = 1,769,488 B`、QSA KV `512` 行与原生 MTP 路由专家 `Q2_0` 等参数）后达成一致结论：

- **非路由冷权重与状态基线**：稠密/注意力投影（`1,049 MB`）+ HC8 三发读取（`243/步`）+ 共享专家 + Layer-1 PLE + 60 MiB GDN 状态 + Commit/Draft，合计冷流量约 `2,389–2,456 MB`（`@ 250 GB/s` 约 `9.56–9.82 ms/步`）。
- **每层唯一路由专家流量**：40 层每多激活 1 个唯一专家增加 `70.78 MB`（`@ 250 GB/s` 约 `0.2831 ms/步`）。在 `M=8`（均值 `U ≈ 24–28` 专家/层）下，单步总流量约 `4.1–4.4 GB`，`250 GB/s` 持续带宽物理下限为 `16.4–17.6 ms/步`（`273 GB/s` 引脚上限 `15.0–16.1 ms/步`）；在 `M=12`（`U ≈ 34`）下物理下限为 `19.2–19.6 ms/步`。
- **实测逼近度**：本轮已将 `Story` / `sf/C1` 单步耗时压至 **`18.8–19.1 ms/步`**（达到 `250 GB/s` 理论物理极限的 **`~88–92%`**）、`Reasoning` 压至 `23.7 ms/步`、`Cold C1` 几何平均推进至 `206.81 tok/s`；而无损开放式生成单流 `500 tok/s` 仍需 `M ≈ 20` 树宽下保持 `≥ 95%` 逐词接受率，超出单颗 GB10B 256-bit LPDDR5X 物理极限（高重复代码编辑任务已达 `626–831+ tok/s`）。

## 保留的五阶段纯算子优化

1. **Phase 1 · Direct MoE 全链路 PDL 线性化、Router 共享专家预取与 GateUp EarlyTransfer / Max8 特化**（`kernels/gemm/sf_moe.cu`）
   - 在 `SF_DIRECT` 下线性化 MoE 捕获链（`parallel = false`，默认 `narrow_pdl = true`），将 Direct `M=8` 目标图 PDL 锁存率从 `618/858` 提升至 **`858/858 (100%)`**（保留 CUDA 后端分叉/汇合路径不变）。
   - 利用 `bf16_router_kernel` 打包 CTA 的空闲 warp 提前将 `shexp_gate` / `shexp_up` / `shexp_down` 连续权重量级预取进 L2。
   - 为 `moe_fp4_bulk_kernel` 新增 `Max8` 单列块编译期特化（`GateUp 63 regs / 4 CTAs/SM`，`Down 39 regs / 9,736 B SMEM / 6 CTAs/SM`）及仅面向 `GateUp` 的 `EarlyTransfer=true`（`early_gu = capture && !parallel && fused && packed_down`，在 `pdl_wait()` 前启动首个 TMA 专家权重批量传输并与 `shexp_down` 重叠；`early_dn = false` 避免 `M=12` 争抢）。
2. **Phase 2 · HC8 三重修复 + Q6_K / DFlash2 `pdl_wait()` 前权重 L2 预取**（`kernels/gemm/sf_hc_norm.cu`、`kernels/gemm/sf_dense_linear.cu`）
   - 修复 Direct `narrow_fused_up` 缺失 25% `up_codes` 预取问题（`FullUpPrefetch=true`），并在 `pdl_wait()` 前预取不可变 FP16 `down_scales` / `up_scales`。
   - 修复 `M=9..16` HC8 占满单波问题：`hc8_down_tc_splitk8_kernel<2, false, false, true>` 将 SMEM 控至 `34.4 KiB`（3 CTAs/SM），并通过 `pdl_wait()` 后的 `cp_async16_cg` 搬运 `xn_f16x2` 以彻底杜绝 Blackwell `ptxas` 将 `LDG.E.128.CONSTANT` 提升到 `ACQBULK` 之上的隐患。
   - 为 `swizzled_q6_k_multi_mma_kernel`、`swizzled_q6_k_decode_kernel`（`!read_ahead`）及 `draft_planes_mma8_tile` 增加 `pdl_wait()` 前轻量 `CCTL.E.PF2` 权重预取。
3. **Phase 3 · Layer-1 PLE BF16 权重预重排与单次打包 Key+Value 融合核**（`kernels/gemm/sf_gemm_common.cuh`、`kernels/gemm/sf_gemm_workspace.cu`、`kernels/gemm/sf_ple_head.cu`、`src/engine/engine_kernels.cu`）
   - 启动期将 Layer-1 PLE `ple_key` 与 `ple_value`（~40 MiB）预重排为 MMA 片段顺序的 `uint4` 布局；`ple_ngram_gather_iq4nl_kernel` 同步发射 hi/lo BF16 激活片段，由单核 `ple_bf16_kv_swiz_kernel<MT>` 配合 `pdl_wait()` 前权重预取与 `cp_async16_cg` 一次完成 Key+Value 投影，保持 0-ULP 逐位一致。
4. **Phase 4 · GDN 窄树卷积/状态提前预载、DFlash2 无掩码双缓冲 KV 与 QSA 全稠密快路径/双缓冲 KV**（`kernels/attn/sf_attn_gdn.cu`、`kernels/attn/sf_attn_dflash2.cu`、`kernels/attn/sf_attn_qsa.cu`、`src/engine/engine.cpp`）
   - 新增单槽窄树专用 `gdn_tree_conv_narrow_kernel<8/16>`（共享内存 `sm_qkv` + 双缓冲 `sm_sq[2][4]`，每行同步减半，保持 `C=32/64` 与 `M>16` 原路径不动）；在 `gdn_verify_coalesced_kernel<8/16>` 的 `pdl_wait()` 前按 `d_slots[0]`（带 `max_slots` 边界校验）提前载入 32 寄存器 GDN 循环状态以与卷积重叠。
   - 特化无树掩码因果路径 `df_window_splitk_kernel<4, false>`，移除 `sm_valid` 并采用 2×8 单元双缓冲 + 寄存器预取，将每 8 单元屏障从 3 次压至 1 次。
   - 新增 `qsa_split_kv_gqa_kernel<P, AlwaysDense>` 双缓冲 2×8 KV 分块（32 KiB SMEM / 3 CTAs/SM），并为全批次 `pos < 2051` 的稠密步增加独立静态图槽位（`target_graphs_[][8]`）：仅执行 `idx_k_proj`（128 CTA，完整保留 `d_spec_qsa_idx_raw` 提交语义）与 18 头 `prepare`，直接跳过 `score` 与 `radix_topk`（每步再减 **20 次**内核发射），并在 `test_attn_gpu` 新增污染 scratch 的 `2048 → 2050 → 2052` 跨边界逐位校验（含 `d_idx_tail` 直接 `memcmp`）。
5. **Phase 5 · `M=9..16` Router 融合 `Q6ActSlab<16>` 打包与 `dense_i8_decode` 提前 `PREEXIT`**（`kernels/gemm/sf_moe.cu`、`kernels/gemm/sf_dense_linear.cu`、`kernels/gemm/sf_dense_i8.cu`）
   - 将 `bf16_router_kernel<256>` 的 `Q6ActSlab` 融合打包与共享专家 L2 预取由 `M <= 8` 扩展至 `M <= 16`（`Q6ActSlab<16>` + `swizzled_q6_k_decode_kernel<8, 2>`），在 `M=9..16`（如 `Reasoning`）上每步再消 40 次 `quantize_q6_prefill_kernel` 发射并改善 L2 命中。
   - 将 `dense_i8_decode` 的 `pdl_launch_dependents()`（`PREEXIT`）前移至 `pdl_wait()` 紧后，使 80 次/步的稠密注意力投影能够提前触发下游核启动与权重预取。

## 未保留的消融实验

| 实验方案 | 实测现象与放弃原因 |
|---|---|
| `SF_MOE_EARLY=2/3`（对 `MoE Down` 启用 `EarlyTransfer`） | `M=12` 下 240+ 个 `Down` CTA 与 `moe_fp4_quantize` 争抢导致 `Reasoning` 退化 `+0.76 ms/步`，故仅对 `GateUp` 启用 |
| `bf16_router_kernel` 权重重排 + `pdl_wait()` 前预取共享专家 | `pdl_wait()` 前将 `3.58 MB` 灌入 L2 挤出 `hc_up` 工作集且单 warp 读重排权重串行化，整体慢 `+0.71 ms/步`，已回滚 |
| Dinkelbach 更新率目标 `E[toks] - λ·step_ms`（`SF_DINKELBACH=1`） | DFlash2 偏保守的尾段 `reach_prob` 导致在全长解码上过度截断 `dl`（`Reasoning 5.64 → 5.44`），整体较默认慢 `-1.48%`，已回滚 |
| `SF_R10_COST=1` | 全长 `scale=1.0` 括号对照较默认慢 `-0.70%`，未默认开启 |

## 正反序单流 ABBA 结果（`R9 → R10 → R10 → R9`）

四轮冷启动单流几何平均依次为 `203.94 → 207.66 → 205.91 → 201.36 tok/s`（正序 `+1.83%`，反序 `+2.26%`；两轮均值八项冷启动几何平均：`202.66 → 206.79 tok/s`，**+2.04%**；非编辑 6 项：**`141.15 → 144.89 tok/s`，+2.65%**）。原始记录见 [forward](../bench/results/round10/forward/)、[reverse](../bench/results/round10/reverse/) 与 [abba.json](../bench/results/round10/abba.json)，四轮 92 项输出摘要 100% 匹配冻结 R9。

### 同机 HTTP（ABBA 两轮均值）

| 请求 | E2E，tok/s | 变化 | TTFT，ms | ms/步 | 词/步 |
|---|---:|---:|---:|---:|---:|
| Story | 95.06 → 98.43 | +3.55% | 63.77 → 63.72 | 19.61 → 19.27 | 1.90 → 1.94 |
| Story 重放 | 97.03 → 100.83 | +3.91% | 2.80 → 2.34 | 19.80 → 19.14 | 1.92 → 1.92 |
| Short chat | 118.78 → 123.06 | +3.61% | 75.32 → 76.37 | 21.42 → 20.64 | 2.63 → 2.63 |
| Rename | 624.46 → 631.00 | +1.05% | 241.65 → 239.73 | 71.17 → 70.29 | 59.60 → 59.60 |
| Rename 重放 | 847.52 → 845.75 | -0.21% | 2.74 → 2.32 | 69.95 → 70.13 | 59.60 → 59.60 |
| Refactor | 576.11 → 572.80 | -0.57% | 216.71 → 218.12 | 65.85 → 66.34 | 55.86 → 55.86 |
| Python | 150.63 → 154.15 | +2.34% | 72.51 → 73.58 | 22.40 → 21.71 | 3.52 → 3.49 |
| Long code | 155.51 → 158.50 | +1.92% | 90.69 → 92.55 | 22.69 → 22.25 | 3.59 → 3.59 |
| JSON/SQL | 145.97 → 149.51 | +2.42% | 96.88 → 101.14 | 23.95 → 23.40 | 3.57 → 3.58 |
| Reasoning | 204.86 → 209.09 | +2.07% | 86.65 → 87.25 | 24.38 → 23.72 | 5.11 → 5.08 |

### Portable HTTP（ABBA 两轮均值）

| 请求 | E2E，tok/s | 变化 | TTFT，ms | ms/步 | 词/步 |
|---|---:|---:|---:|---:|---:|
| warmup | 41.32 → 43.85 | +6.11% | 50.96 → 48.13 | 22.48 → 21.22 | 1.33 → 1.33 |
| sf/story/1 | 95.50 → 97.53 | +2.12% | 66.54 → 64.74 | 19.78 → 19.02 | 1.93 → 1.90 |
| sf/story/2 | 96.94 → 98.94 | +2.06% | 2.48 → 2.43 | 19.67 → 18.78 | 1.90 → 1.85 |
| sf/story/3 | 98.05 → 99.90 | +1.88% | 3.10 → 2.54 | 19.82 → 18.82 | 1.94 → 1.88 |
| sf/code/1 | 630.67 → 624.13 | -1.04% | 242.04 → 247.93 | 70.15 → 70.60 | 59.60 → 59.60 |
| sf/code/2 | 844.04 → 849.60 | +0.66% | 3.59 → 2.81 | 70.11 → 69.69 | 59.60 → 59.60 |
| llm/C1 | 149.58 → 153.29 | +2.48% | 61.85 → 63.28 | 22.89 → 22.12 | 3.50 → 3.47 |
| sf/C1 | 111.07 → 114.17 | +2.79% | 72.59 → 72.56 | 20.00 → 19.01 | 2.29 → 2.24 |

### 进程内 decode（ABBA 两轮均值）

| 请求 | E2E，tok/s | 变化 | TTFT，ms | ms/步 | 词/步 |
|---|---:|---:|---:|---:|---:|
| Short chat | 121.06 → 122.20 | +0.94% | 75.30 → 73.31 | 21.03 → 20.85 | 2.63 → 2.63 |
| Long code | 157.01 → 160.57 | +2.27% | 83.94 → 88.84 | 22.37 → 22.09 | 3.57 → 3.61 |
| JSON/SQL | 150.18 → 152.56 | +1.59% | 91.49 → 94.61 | 23.84 → 23.77 | 3.65 → 3.70 |
| Reasoning | 214.49 → 216.73 | +1.05% | 82.28 → 85.43 | 25.63 → 25.24 | 5.62 → 5.60 |
| 12K 长文 | 62.20 → 64.27 | +3.32% | 3243.68 → 3193.27 | 22.73 → 22.05 | 2.33 → 2.36 |

## 正式 137 请求 HTTP 基准明细

详细 JSON 见 [ab-direct.json](../bench/results/round10/ab-direct.json) 与 [comparison.json](../bench/results/round10/comparison.json)。启动至就绪 `2.13 s`，峰值内存 `57.17 GiB`，冷启动单流几何平均 **206.81 tok/s**。

| 请求 | E2E，tok/s | TTFT，ms | ms/步 | 词/步 |
|---|---:|---:|---:|---:|
| Story | 99.32 | 68.35 | 19.12 | 1.95 |
| Story 重放 | 99.70 | 2.53 | 18.98 | 1.89 |
| Short chat | 121.37 | 75.69 | 20.72 | 2.60 |
| Rename | 626.25 | 244.94 | 70.41 | 59.60 |
| Rename 重放 | 831.36 | 2.35 | 71.30 | 59.60 |
| Refactor | 565.00 | 222.23 | 66.46 | 55.86 |
| Python | 155.25 | 75.27 | 21.80 | 3.54 |
| Long code | 160.54 | 90.79 | 22.12 | 3.62 |
| JSON/SQL | 148.33 | 95.86 | 23.54 | 3.57 |
| Reasoning | 212.18 | 88.40 | 23.67 | 5.15 |
| C=1 | 111.15 | 78.84 | 20.01 | 2.30 |
| C=2 | 145.34 | 120.72 | 26.02 | 2.04 |
| C=4 | 200.29 | 162.23 | 38.02 | 2.08 |
| C=8 | 236.73 | 325.89 | 32.79 | 1.01 |
| C=16 | 324.16 | 357.91 | 47.93 | 1.00 |
| C=32 | 423.43 | 862.28 | 72.28 | 1.00 |
| C=64 | 510.36 | 1549.40 | 119.43 | 1.00 |

## 回归与双后端零 CUDA 复核

- **Zero-CUDA Direct 后端（默认）**：设备镜像含 `317` 入口、`2,453` 参数、`550` 条 block-scaled NVFP4 MMA，`0` 条 LDL/STL，`0` 条 FP64；所有修改核经 `ACQBULK`/`PREEXIT` 汇编逐核审查确认零激活提前提升。[validation.json](../bench/results/round10/validation.json) 审计 10 个 ELF 二进制与 26 组运行期 `/proc/<pid>/maps`（含 R9 对照进程与[测试进程映射](../bench/results/round10/test-maps.json)），均未见 `libcuda`、`libcudart`、`libnvidia` 或 `libpython`。
- **CUDA 后端并存**：`BACKEND=cuda`（`bin/cuda-ref/superfast`）同步编译并通过审计与 `test_attn_gpu` / `test_gemm_gpu`（135/135）/ `5/5` 贪心一致性（`316` 核、`550` 条 NVFP4 MMA、`0` LDL/STL、`0` FP64）。
- **全量功能与 1M 回归**：`SF_TEST_1M=1 make -j8 check` 与 `make check-direct` 全通——`test_pack`、分词 1,232 项、HTTP 9,766 项、GEMM 135 项、1M KV 全 4 种 dtype + `2048 → 2050 → 2052` 稠密/稀疏跨界 `d_idx_tail` 逐位校验、引擎 131 项、`check-live`、确定性准确率 `5/5`、[工具调用](../bench/results/round10/tools-direct.json) `13/13`、[兼容性](../bench/results/round10/compatibility.json) `28/28` OpenAPI 路径与 `79/79` 服务参数。

```bash
python3 -B bench/round10_report.py --steps-only
python3 -B bench/round10_report.py
python3 -B bench/round10_audit.py
SF_BASALT_ROOT=../basalt python3 -B bench/round5_compat.py --out bench/results/round10/compatibility.json
```
