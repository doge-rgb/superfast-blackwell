# Round 2 · Direct-Blackwell 实机验收

本机 N1X，ARM64 Linux，OpenRM 620.85.02，MC 0x1b0 / 0xb / 0xa1，sm_121a。生产版和 CUDA 对照版使用相同模型和 GDN 修复。模型为 33.12 GiB 的 Qwen4-35B-A3B-Uncensored-1.8-NVFP4.basalt，Hybrid 采用 DFlash2 和后缀草稿。启动的 HTTP 服务仅监听回环，测完已停止。构建、ABI 与同步语义见 [Direct-Blackwell](direct-blackwell.md)。

## 验收边界

- 默认 `make clean && make -j8 all` 和两套 `make audit` 成功。两个 Direct 主程序的链接图、ELF、动态符号、头依赖检查均通过。运行期间的进程映射仅观察到 AArch64 加载器、libc、libstdc++、libgcc_s、libm。审计未发现 CUDA 用户态库、静态 runtime、自动注册、fatbin 和动态加载入口。生产镜像 2,846,976 B，SHA-256 为 `bf882a9d929124efd6ea3932ef4506e14e03e028f3abcf6327492d221acee0d2`。
- 221 个生产入口共 1,610 个参数。新增 1 个 SM copy/fill 入口、7 个参数，合计 222 / 1,617。1 个入口绑定 cbuf2，34 个绑定 cbuf3。304 条 OMMA.SF.16864。离线参数对照覆盖 11 种调度情形，486 次发射的 3,160 个参数共 95,884 字节一致。
- 默认直灌与可选双缓冲各跑一遍完整 `SF_TEST_1M=1 make -j8 check`。两次的 test_pack、test_tokenizer、test_tokenizer_http、test_gemm_gpu、test_attn_gpu、test_engine_spec_unit 和 test_engine 均通过。计数分别包括 1,232 个分词检查、8,815 个 HTTP 检查、127 项 GEMM、124 项 Engine。1M 用例实际覆盖 16,832 页、两次完整 K/V 回读、COW 和复位。另有 48 token 随机轨迹、Gumbel-Max 逐位比对和贪心推理比对。HTTP 配置支持 1M，基准输入是短提示。
- 首次回归时，原 CUDA 后端也在 M=32 独立根的卷积历史第 655360 项失败。大批次跳过提交后仍需要更新活动槽位历史。修复 `kernels/attn/sf_attn_gdn.cu` 后，两套后端的 1M Attention 检查通过。没有降低容差。
- `make check-direct` 覆盖非同址映射、非对齐二维复制、边界保护、分支汇合与连续 2,050 次回放。关闭 PDL 的 Engine 也通过 124 项检查。同进程先初始化队列、微码和暂存后，循环三次真实装载、生成、销毁，RM 分配数回到 6，ATS 记录归零，FD 计数保持 8。这里只检查资源计数，未做长时间压力测试，也没有向硬件注入故障。

## 设备侧证据

| 实测项目 | 结果 |
|---|---|
| 线性 PDL | 5 节点的 4 条边依次用 0x40 至 0x43。73 节点的 72 条边用到 0x87，越过第 64 条时未回卷。无证据将 latch 视为 64 个 0x248 写入槽位的简单复用 |
| 双分支图 | CUDA 的热回放 GP 项为 868 B，含两个 inline QMD 及额外 PCAS，0x2b4 指向基址加 0x200，0x2c0 参数为 7。父节点以 action 4 递减计数。辅助节点的两个后继用 action 1，指向加 0x400 和加 0x600。两条路径经辅助节点以 action 4 汇合到加 0x1000，其计数为 2，等待 latch 0x44 |
| 软件策略 | 保存图中每条父边，按捕获拓扑串行化 MoE 分支。相邻单入单出链最多用 72 个已观测 latch，边界和剩余节点按完整依赖执行。没有启用硬件并发 fork/join |
| 重型核 | dense8 QSA 为 240 寄存器、15,360 B、min/max/target 为 5/26/5。dense_i8_prefill&lt;128&gt; 与 hc8_down_tc_splitk8 分别 128 和 104 寄存器，均为 50,176 B，含保留 1,024 B，三档都为 26。MoE 的 5 个入口带一个 mbarrier。6 个入口有 INT_WARP_WIDE，110 个有 COOP_GROUP |
| 图上传 | 最终构建 221 个入口逐一和 Driver 上传 QMD 对照。block、CTA 槽位、寄存器、barrier、共享量、三档 carveout 和 cbuf0 大小匹配。另校验 Direct PC 和 cbuf0/2/3 地址、大小与绑定。214 个 Driver 装载后的指令片段和离线字节不同，Direct 使用 nvcc 生成的原生离线文本 |
| 执行覆盖 | 上传探针用占位参数，只调用 GraphUpload，未执行占位图。执行正确性证据来自真实算子、Engine 和端到端输出。未证明 221 个核的每一个分支都曾运行 |

## 推理和吞吐

采用仓库归档散列核验请求，温度为 0。INT8 KV、64 个活动槽、1,048,576 上下文、spec=32、chain=31、关闭双块 DF。HTTP 统计从放行请求至收到完整 SSE，计入首字耗时。并发按总生成数除以整批墙钟。Story 合并 3 个 256 token 请求。Code Rename 首次和命中前缀的重复请求各 597 个 token，分别报告。表内每对数为 Direct / CUDA，单位 tok/s。每个顺序只跑一遍，未固定时钟或清系统文件缓存。

| 场景 | Direct 先运行 | CUDA 先运行 |
|---|---:|---:|
| llm/C1 | 140.13 / 138.79 | 140.82 / 140.10 |
| sf/C1 | 97.78 / 95.96 | 97.89 / 97.95 |
| Story ×3 | 86.70 / 85.02 | 87.15 / 87.72 |
| Code Rename 首次 | 553.16 / 479.34 | 548.37 / 568.29 |
| Code Rename 重复 | 698.90 / 675.45 | 695.11 / 629.80 |
| llm/C16 | 353.82 / 320.21 | 349.13 / 319.93 |
| sf/C16 | 318.44 / 288.73 | 313.85 / 286.11 |

单流差距随先后顺序变化，Story 和 sf/C1 在反序时没有稳定优势。C16 还包含首字与并发接入成本。不能据此推断纯 decode 按同一比例提速。归档 README 中的 113.8、101.1 和 160.2 tok/s 分别高于本轮 sf/C1、Story 和 llm/C1，不能把同场 CUDA 对照解读成已超越历史最好值。

每种顺序合计 40 个 HTTP 请求、13,119 个生成 token，含 5 token 的热身请求。请求散列、结束原因、内容摘要以及按提示词分组的原始 token ID 均匹配。独立的 `superfast-bench` 短测含 5 个单流样本和 16 个并发样本，807 个 token 一致。其 C16 整批为 345.03 / 318.11 tok/s，纯 decode 为 413.89 / 399.01 tok/s，中位首字为 284.20 / 366.07 ms。

## 单步拆解

以下是另一次 Direct 跟踪，单位为 ms/步。每步在状态提交后主动同步，不能直接换算成正式 E2E。准备和计划列包含 CPU 上的树和元数据构造，元数据列仅含上传调用到开始目标计算前的时间。验证列包含目标前向、采样和完成等待。提交列含同步。并发数据包含进入和退出批次的步骤。

| 场景 | 步数 | 准备 | 草稿 | 计划 | 元数据 | 验证 | 交付 | 提交 | 总计 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| sf/story/1 | 126 | 0.0010 | 2.1607 | 0.0129 | 0.0002 | 19.5526 | 0.0044 | 1.3565 | 23.0883 |
| sf/story/2 | 126 | 0.0010 | 2.1439 | 0.0127 | 0.0002 | 19.6104 | 0.0040 | 1.2641 | 23.0364 |
| sf/story/3 | 126 | 0.0012 | 2.1877 | 0.0127 | 0.0002 | 19.8936 | 0.0041 | 1.3290 | 23.4286 |
| sf/code/1 | 19 | 0.0071 | 0.0000 | 0.0001 | 0.0002 | 42.0034 | 0.0422 | 2.9052 | 44.9584 |
| sf/code/2 | 19 | 0.0063 | 0.0000 | 0.0001 | 0.0003 | 42.0237 | 0.0403 | 3.0307 | 45.1015 |
| llm/C1 | 107 | 0.0016 | 2.2296 | 0.0121 | 0.0002 | 22.3227 | 0.0063 | 1.3612 | 25.9337 |
| sf/C1 | 105 | 0.0014 | 2.1262 | 0.0134 | 0.0002 | 20.6274 | 0.0053 | 1.3968 | 24.1707 |
| llm/C16 | 400 | 0.0005 | 0.0045 | 0.0003 | 0.0002 | 43.1675 | 0.0338 | 1.1352 | 44.3421 |
| sf/C16 | 256 | 0.0007 | 0.0000 | 0.0002 | 0.0002 | 47.7501 | 0.0371 | 1.0662 | 48.8545 |

## 权重和启动

进程重启至第一次已加载的 HTTP 200，保留系统文件缓存。正常直灌的 portable 是 6.118 / 2.024 秒，反序为 6.290 / 2.018 秒。独立包装计时器看到 31,934 MiB 权重 slab 的 CPU mmap 为 4,312 ms，解除映射为 221 ms。RM 0x3e 分配累计 279 ms，UVM 外部映射累计 62 ms，至少 1 MiB 的 pread 首尾跨度约 520 ms。将启动开销全部归因于图实例化会错过最大的单项。

`SF_DIRECT_STAGE_WEIGHTS=1` 启用初始化阶段的两块 128 MiB 暂存，使用 pin 内存和 SM 拷贝。相同 portable 测得 2.034 / 2.064 秒，2,623 个 token 一致。默认保留用户指定的直接 pread。两种加载策略均未达到 0.7 秒。test_pack 的 3.84 GB 子集直灌和暂存分别耗时 2,476 和 645 ms，读取带宽分别为 263.1 和 251.3 GB/s。这两次样本不足以给出稳定带宽排序。

## 下一轮重点

1. 对 sf/C1 用同一批树形状和每步接受数，先查 20.63 ms 的目标验证中 MoE、QSA 和内存带宽占比。即便省去约 1.40 ms 的全部提交成本，24.17 ms 的跟踪均值也只能降到约 22.77 ms。
2. 在最后消费者的序号保护下实现四槽控制区和分阶段草稿提交。单独记录图外发射、每步 doorbell 数量、等待时间和回卷次数。测量同步移除后的完整步耗时。
3. 并发场景按相同批组成对照 QSA、PLE 批量提交。先压测多根 PCAS 的计数重置、重复回放和异常回收，再启用硬件并行分支。保留串行依赖作为回退。
4. 对冷启动分别测文件缓存、分配、映射、上传、建图和健康检查。在用户决定改变权重默认路径前保留两种加载选项。

## 本机证据索引

本机根目录下的 `build/codex_collab/r2` 保存本轮原始结果。文件是本机测试产物，生产编译不读取这些资料。

- `last.log`、`release.sha256`、`complete.log`、`stage-check.log`、`direct-queue.log`、`nopdl.log`、`ref-attn-fixed.log` 对应构建、二进制、完整回归和回退检查。
- `final/`、`final16/`、`reverse/`、`reverse16/`、`staged/`、`paired/` 的 compare.json、两侧 JSON、日志及 libs 对应 HTTP 和进程内比对。`reprofile/`、`reprofile16/` 保存分步计时。先运行的默认 HTTP 基准与分步计时发生在加入可选权重加载器之前。之后重新干净构建，重跑完整回归、暂存版 HTTP、进程内基准和反序 C16。微码散列相同。
- `build/nvrm_probe/edge` 下的 short、long、fork 三组 fields、gp.tsv 与 pb.tsv 为 PDL 实测。`actual/results.tsv` 逐个给出最终 cubin 的 Driver 对照，smem 以 128 B 为单位，c0 以 16 B 为单位。`startup2.log`、`stage.log`、`lifetime.log` 和 `stage-life.log` 对应启动计时与资源回收。
- `build/codex_collab/host/host.md` 记录离线分派检查。`build/codex_collab/image/crosscheck.log` 记录未知节、未知属性、原生重定位、非零 cbuf0 等拒绝用例。
- 本机分词器用 [Basalt](https://github.com/jesdga95/basalt) 的公开对照文件，设置 `SF_BASALT_ROOT="$PWD/build/codex_collab/oracle"`。HTTP 使用[冻结请求集](https://github.com/doge-rgb/superfast/blob/e0869b1/tests/golden/m5_horizontal_prompts.json)，设置 `FIXTURE="$PWD/build/codex_collab/r2/m5.json"`。测试日志含原始 token。
