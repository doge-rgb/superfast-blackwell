# Direct-Blackwell 运行与验证

默认后端只支持本机验证过的 Linux AArch64、设备 0、OpenRM `620.85.02` 及 MC `0x1b0/0x0b/0xa1`。程序检查版本、架构和所需 class。微码使用 `sm_121a`。需要内核提供 `/dev/nvidiactl`、`/dev/nvidia0` 和 `/dev/nvidia-uvm`。不兼容的设备或不能保留的 VA 会导致初始化失败。没有运行时切换到 CUDA 的路径。

## 构建和回归

```bash
make clean && make -j8 all && make audit
make -j8 BACKEND=cuda all && make BACKEND=cuda audit
./scripts/gpu_guard.sh check && SF_TEST_1M=1 make -j8 check
make check-direct
SF_DIRECT_SYNC=1 SF_DISABLE_PDL=1 make check-direct
./scripts/gpu_guard.sh check && SF_DISABLE_PDL=1 bin/test_engine
```

CUDA 13 工具链只在 Direct 的设备编译与 SASS 审计阶段使用。主机构建需要 C++20、GNU binutils、GNU Make 和 Python 3.10 以上。Direct 的输出在 `build/direct` 和 `bin`，CUDA 对照版在 `build/cuda-ref` 和 `bin/cuda-ref`。清理只针对选定的后端，保留其他构建目录。旧的 launch profiler 与 draft-recall 工具走 CUDA 参考路径。

分词器测试需要在 `SF_BASALT_ROOT` 下提供 `tools/tokenizer.py`、`serve/tests/fixtures/qwen4_golden.json`，以及 Python 的 `regex`。模型路径可由 `SF_MODEL` 指定。运行两套后端时应按顺序独占 GPU，模型和 KV 共享同一套物理内存。

## 从设备源码到 QMD

1. `nvcc --cudart none --cubin` 单独处理 12 个生产翻译单元及 `src/direct/copy.cu`。`scripts/direct_image.py` 读取 ELF 和 `.nv.info`，检查入口、栈、参数空间和段白名单。未知节、未知属性、原生代码重定位会使构建失败。调试与 MERC 元数据不会进可执行镜像。
2. `scripts/direct_host.py` 为仓库已有的混合源生成 C++20 主机部分，保留模板参数、声明类型与隐式转换。用 `include/sf_direct_entry.hpp` 选择具体特化。参数按 ELF 的偏移写入，编译时检查大小、数量、指针类别及共享 POD 布局。此生成器只支持本项目用到的 CUDA C++ 语法。添加新的声明或模板形式时，应同步扩展解析测试。
3. 生产目录 `generated/image.json` 保存入口表与 SHA-256。测试镜像在同一前缀之后追加测试入口。Direct 的 `sf::gpu` 保留了原有调用处的一组兼容名称。主机端由 C++20 独立实现，静态审计检查主机头依赖、链接图、动态符号、ELF、嵌入镜像和设备指令。
4. `include/direct_abi/abi.hpp` 保留 NVIDIA 的 MIT 许可声明。设备对象树和分配记录在 `src/direct/device.hpp`。USERMODE、GPFIFO、COMPUTE 分别为 `0xc661`、`0xc96f`、`0xcec0`。SPA 为 `0xa04`，QMD 版本方法值为 `0x10050`，SASS 版本为 `0xa4`。
5. `src/direct/qmd.hpp` 从微码元数据和实际 CTA 计算资源。QMD 为 384 B，按 256 B 对齐。每节点保留 2560 B，在偏移 512 处放置 cbuf0，用户参数从 cbuf0 的 `0x380` 开始。cbuf2 和 cbuf3 按镜像偏移绑定。低地址池通过 `MAP_FIXED_NOREPLACE` 保留，PCAS、GPFIFO 与后继指针限于 40 位。
6. 寄存器下限为 16。ELF 共享段包含系统保留量，取至少 1024 B，再加动态量，向上对齐到 128 B。令 `w=ceil(threads/32)`，`r=align_up(regs,8)`，`s` 为对齐后共享量。取 `min(24,48/w,4*(512/r)/w,102400/align_up(s,256))`，除法均下取整。最小 carveout 取能容纳这些 CTA 的首档 `3/5/9/17/26`，每档容量为 `(档位-1)*4096`。首选档依据本机 Driver 的采样表，未采样的组合取 26。上限为 26。

## 内存及提交语义

### 权重和地址

- 默认对至少 256 MiB 的权重 slab 采用双缓冲。最多 20 个线程按 4 MiB 作业并行 `pread`，两个 `0x71` 半区各 128 MiB。发布一个半区时合并相邻且源和目的地址都连续的作业。GPU 复制当前半区的同时 CPU 填充另一半。屏障放行下一轮前，必须等到被复用半区对应的 ticket 完成。读取失败后各线程仍参与屏障，防止其他线程永久等待。
- `SF_DIRECT_STAGE_WEIGHTS=0`、小 slab 或暂存分配失败时，使用权重的 CPU 映射，读完再解除大块别名。推理时两条路径都读 RM `0x3e`。至少 64 KiB 的大张量使用 `attr=0xba000000, attr2=4`。未提升的只读文件区域保留 ATS 访问。分配记录和只读文件范围分别跟踪，复制接口拒绝向只读文件写入。
- 程序镜像、静态 QMD 和参数池使用 cacheable `0x3e`。USERD、GPFIFO、PB、尾描述符、序号、控制槽、输出及暂存使用 `0x71`。CPU 与 GPU 地址单独记录，注册缓冲区支持子区间转换。图只可在其引用的缓冲区有效时回放。
- D2D、带 pitch 的 D2D 和 fill 走同一队列的 SM 内核。普通 H2D、D2H 在调用内完成，保护短生命周期的主机缓冲区。权重暂存和 decode 的控制槽有独立的生命周期管理。

### 提交和回收

所有逻辑流共用一个物理队列。64 个 4 KiB PB 槽按 ticket 轮转，eager 命令使用四组、每组 256 个 QMD。写入 GPFIFO 后通过 ARM 屏障按序发布 GPPut 和 MMIO 门铃。当上一条根命令尚未完成时，新 PB 先等其完成序号低 32 位相等。最多 64 个有序在途提交，低位回卷不会混淆未完成的前驱。尾 QMD 以系统可见的 release 写入完整 64 位序号。CPU 使用 acquire 检查 `completed >= ticket`，2 ms 后让出 CPU，10 s 超时或收到通道错误后队列停止接受工作。

- 提交成功后立即返回。复用 PB、scratch、可变图尾或控制槽前，先检查各自的 ticket。普通 eager 调用可以合并到下一次 kick。同步、主机可见传输和释放会排空前序工作。计时事件在主机端等到完成再取时间，非计时事件只记录 ticket。释放以全队列最新 ticket 为界，覆盖按值结构体内的指针，提交时无需遍历分配表。
- 捕获时记录父边。MoE 的 Set/Add 分支按拓扑顺序串行执行。只在两个端点都允许 PDL、相邻且单入单出的边上使用实测的 `0x40..0x83e`。其他边保留完整依赖。普通内层和 PDL 内层用 `CWD_MEMBAR_TYPE=3`，尾部用 `1`。保留纹理、数据失效及 latch acquire 失效。静态图内层可省去常量失效，根节点仍失效以保护地址复用。
- Engine 销毁释放自有资源。进程级队列、镜像和暂存可复用。进程结束时按逆序解绑通道、释放映射、RM 对象与 FD。队列异常后应结束进程。

### 解码控制与状态提交

四个 128 B 对齐的控制槽各自保存 meta、draft、past、accepted、提交切片、采样参数和惩罚历史。每步将 CPU 写指针与 GPU 读指针绑定到同一槽。预填充有单独的缓冲区与图缓存。直接后端预热四个控制槽的 4、5、6、8 行验证图和单槽紧凑草稿图，其他形状按需捕获。Verify 完成后，回调可能停止请求并改变保留长度，因此先确定精确长度，再提交状态更新，随后并行更新 CPU 后缀索引。旧槽需等到最后一次 scatter 完成才可复用。

QSA 与 PLE 各用一个跨槽核。非独立根还要更新 GDN 卷积，多行时再提交 GDN 状态。DFlash2 对总接受行数不超过 16 且投影形状匹配的路径复用一次打包，在一个投影核里计算五层 K/V，再用一次 scatter 做 RMS、NeoX RoPE 和 FP16 环写入。保留原 NVFP4 解包及 FP16 MMA 累加次序。较大批次继续逐层计算。全批需要 DF 历史或全批无需 DF 时按槽和形状缓存提交图，混合批次带动态切片，使用 eager 提交。

| 开关 | 用途 |
| --- | --- |
| `SF_DISABLE_PDL=1` | 所有边退回普通依赖 |
| `SF_DIRECT_FULL_INVALIDATE=1` | 恢复静态图内层常量失效 |
| `SF_DIRECT_SYNC=1` | 每次提交后等待，eager 逐节点提交 |
| `SF_DISABLE_DF_KV_FUSION=1` | 恢复五层逐层投影与写回 |
| `SF_DIRECT_MERGE_COMMIT=1` | 实验性地延后单槽 DF 提交，若下一次操作是图回放则链接两图。默认立即提交 |
| `SF_DIRECT_TRACE=1` | 输出建图节点数、PDL 边数、提交及完成序号 |
| `SF_STEP_TRACE=1` | 增加同步点拆分阶段，改变调度 |
| `SF_DRAFT_VOCAB=0` | 恢复旧的草稿词表覆盖规则。`1` 只使用基础档和会话补词，默认允许第二档 |
| `SF_DISABLE_DRAFT_SWIGLU=1` | 将草稿 SwiGLU 与 down 输入打包分开 |
| `SF_HC_FUSE_NORM=0`、`SF_HC_FUSE_LO=0` | 分别关闭 HC8 归一化打包融合和上投影归约融合 |
| `SF_GDN_VERIFY_FUSION=0` | 恢复 GDN 分步验证。`1` 合并 terms 与 stripe，Direct 默认 `2` 同时归一化 |
| `SF_DISABLE_MOE_FUSION=1` | 恢复 Top-8、CSR 与路由输入量化的独立发射 |
| `SF_DISABLE_ROUTER_PACK=1` | 恢复共享专家单独打包 |
| `SF_MOE_PIPELINE=1` | 实验性双缓冲。`2` 仅 gate/up，`3` 仅 down |
| `SF_MOE_1TERM=1` | 有损 MoE 解码实验。`2` 仅 gate/up，`3` 仅 down |
| `SF_DENSE_CACHE=1` | 有损 Dense NVFP4 输入投影实验，可用 `SF_DENSE_CACHE_GROUP=gdn` 或 `qsa` 选组，`SF_DENSE_CACHE_FIRST_LAYER=36` 限为最后四层。默认关闭 |
| `SF_TRACE_TOKEN_IDS=1` | 记录生成内容的原始 token，限封闭测试使用 |

## 跨后端实机比对

使用[冻结的 M5 请求集](https://github.com/doge-rgb/superfast/blob/e0869b1/tests/golden/m5_horizontal_prompts.json)。脚本根据仓库归档的请求散列校验输入，只在本机回环地址启动临时服务。两套程序逐个运行。保存 HTTP 完成计数、按提示词归组的原始 token、首字时延、整批墙钟吞吐和映射库名单。单流取 Story 三次、Code Rename 两次及 llm、sf 各一个 C1 样本。另一路运行各 16 个并发请求。测试应保留 Python 断言。

```bash
python3 -B bench/validate_direct.py build/ab/inprocess --suite bench
python3 -B bench/validate_direct.py "$FIXTURE" build/ab/portable
python3 -B bench/validate_direct.py "$FIXTURE" build/ab/c16 --suite c16
python3 -B bench/validate_direct.py "$FIXTURE" build/ab/prof --profile --mode direct
python3 -B bench/validate_direct.py "$FIXTURE" build/ab/prof16 --profile --mode direct --suite c16
```

`--suite bench` 依次运行两套 `superfast-bench`，覆盖五个缩短版 decode 样本和 C16 的 16 路各 32 token。程序运行期间轮询对应 PID 的 maps。默认 HTTP 测量从请求起到 SSE 完成，包含首字延迟。可用 `--mode cuda`、`--mode direct`、`--mode compare` 对同一个新目录按相反顺序运行一次。

1M 检查覆盖实际 KV 页写读、COW 与容量复位。HTTP 测试使用 1M 配置及短提示。性能比较时应将首次和前缀命中的重复请求分开，单独报告进程重启到健康检查的时间。阶段跟踪会改变调度，必须与正常测速分开。
