# Round 5 单流投机解码与应用接口

本轮在 RTX Spark N1X 上使用 GB10B、OpenRM `620.85.02` 和 Qwen4-35B-A3B-Uncensored-1.8-NVFP4。主测试使用 Direct-Blackwell、1,048,576 上下文、16,832 个 INT8 KV 页、64 个槽、Hybrid、`--spec 20 --spec-chain 31 --no-two-block-df`。目标模型保持完整 248,320 行词表、Q6_K 验证投影和双项 MoE 激活量化。NVFP4 KV 是单独测试的有损选项。

[HTTP 请求与吞吐](../bench/results/round5/ab-direct.json) · [工具调用](../bench/results/round5/tools-direct.json) · [portable](../bench/results/round5/m5/direct-portable.json) · [C16](../bench/results/round5/m5/direct-c16.json) · [进程内 Decode](../bench/results/round5/decode.json) · [离线汇总](../bench/results/round5/comparison.json)

<!-- round5-summary -->

完整 HTTP 套件的八项单流首次请求几何平均为 **183.36 tok/s**，相当于归档 CUDA Graph 的 1.034 倍和 Basalt 的 1.505 倍。扩展服务功能前的单流正反序复测中，Round 4 与 Round 5 分别为 189.33 和 184.26 tok/s（-2.68%）。

<!-- /round5-summary -->

## 实验设计

- README 第一张表取一个完整的 Direct 服务进程。按原顺序预热后执行 10 项单流、C=1、2、4、8、16、32、64 共 127 个并发请求，再跑五道确定性题。首行排除两次重复请求。TTFT 取客户端首个输出，E2E 包含预填充与传输。并发吞吐用整个批次的输出词元总数除以墙钟时间。
- CUDA Graph 列来自 [Round 3 AB/BA](../bench/results/round3/paired/comparison.json) 的两次 CUDA 运行均值，Basalt 0.10.0 列来自 [paired_1m](../bench/results/paired_1m/comparison.json) 的多槽记录。跨设备表按 `m5-1227-1448`，与 [CUDA 8d73939、MLX-8bit e0869b1、BF16 LL12 a7a6226](../bench/results/m5_horizontal/) 匹配。每套启动新进程。Story 取三次中位数，后两次命中前缀。此次未重跑 127.5K。历史对照可比对请求与数量，不能消除桌面负载、频率和不同后端采样造成的差异。
- 下表使用单独的逐步计时运行。左列来自本轮复测的 [Round 4 二进制](../bench/results/round5/before/)（预算 12），右列来自 [Round 5 引擎对照版](../bench/results/round5/after/)（预算 20，[进程内数据](../bench/results/round5/preflight/decode.json)）。对照结束后补入 Top-A、TFS、Typical、视觉缓存和 HTTP 管理选项。最终构建单独重跑完整 HTTP、M5 和进程内套件，README 取最终构建。HTTP 每步耗时用服务端 `predicted_ms / decode_steps`，每步词元为 `(completion_tokens - 1) / decode_steps`。进程内 E2E 用总输出除以 TTFT 与解码时间之和。比较程序检查请求、缓存、终止原因和输出散列。另按相反次序各运行一次，原始数据见 [反向复测](../bench/results/round5/reverse/)。先按题对两轮取算术平均，再对八项 E2E 取几何平均。完整 HTTP、跨设备套件和其他调优实验穿插在正向、反向测量之间，小幅差异仍需谨慎解释。
- 每个 GPU 服务或独立程序启动前执行 `gpu_guard.sh check`，串行运行。未停止桌面进程、修改系统频率或启动 CUDA 后端。每次加载记录就绪时间与二进制散列，完整 HTTP 套件抽样记录进程映射和资源峰值。

<!-- round5-detail -->

### HTTP 单流

| 场景 | E2E, tok/s | TTFT, ms | ms/步 | 词元/步 | E2E 变化 |
| --- | ---: | ---: | ---: | ---: | ---: |
| story | 89.15 → 86.85 | 65.14 → 62.38 | 20.03 → 20.53 | 1.82 → 1.82 | -2.58% |
| story_repeat | 91.45 → 89.38 | 1.89 → 2.79 | 19.77 → 20.29 | 1.80 → 1.81 | -2.26% |
| short_chat | 115.72 → 110.93 | 73.68 → 74.12 | 21.70 → 22.20 | 2.59 → 2.54 | -4.14% |
| rename | 547.33 → 534.02 | 223.48 → 235.60 | 45.49 → 46.23 | 31.37 → 31.37 | -2.43% |
| rename_repeat | 695.04 → 676.43 | 1.59 → 2.39 | 45.06 → 46.18 | 31.37 → 31.37 | -2.68% |
| refactor | 496.58 → 491.66 | 210.65 → 215.65 | 44.24 → 44.43 | 30.08 → 30.08 | -0.99% |
| python | 137.31 → 135.06 | 71.22 → 71.84 | 22.26 → 22.47 | 3.17 → 3.15 | -1.64% |
| long_code | 149.80 → 145.30 | 86.41 → 88.98 | 22.85 → 23.39 | 3.48 → 3.46 | -3.00% |
| structured_json_sql | 139.68 → 134.36 | 94.34 → 97.03 | 23.92 → 24.55 | 3.41 → 3.36 | -3.81% |
| reasoning | 204.90 → 199.20 | 85.90 → 87.32 | 24.31 → 25.34 | 5.10 → 5.17 | -2.78% |

四次单流几何平均依次为 R4 191.63 → R5 184.78 → R5 183.73 → R4 187.01 tok/s。

八个首次请求的几何平均为 189.33 → 184.26 tok/s（-2.68%）。

### 跨设备协议的单流子集

| 场景 | E2E, tok/s | TTFT, ms | ms/步 | 词元/步 | E2E 变化 |
| --- | ---: | ---: | ---: | ---: | ---: |
| sf/story/1 | 90.93 → 87.45 | 64.68 → 62.06 | 20.05 → 20.74 | 1.86 → 1.85 | -3.83% |
| sf/story/2 | 92.96 → 88.34 | 1.84 → 2.18 | 20.08 → 20.45 | 1.86 → 1.80 | -4.96% |
| sf/story/3 | 91.99 → 87.36 | 1.71 → 2.32 | 19.78 → 20.39 | 1.81 → 1.78 | -5.04% |
| sf/code/1 | 529.52 → 528.24 | 235.17 → 238.44 | 46.87 → 46.82 | 31.37 → 31.37 | -0.24% |
| sf/code/2 | 682.72 → 673.26 | 1.61 → 2.12 | 45.80 → 46.42 | 31.37 → 31.37 | -1.39% |
| llm/C1 | 137.48 → 134.17 | 61.87 → 60.97 | 22.40 → 23.06 | 3.14 → 3.15 | -2.41% |
| sf/C1 | 105.60 → 102.47 | 72.24 → 73.20 | 19.74 → 20.62 | 2.14 → 2.17 | -2.97% |

### 进程内 Decode

| 场景 | E2E, tok/s | TTFT, ms | ms/步 | 词元/步 | E2E 变化 |
| --- | ---: | ---: | ---: | ---: | ---: |
| short_chat | 113.97 → 111.35 | 72.58 → 73.60 | 22.07 → 22.04 | 2.59 → 2.52 | -2.30% |
| long_code | 148.62 → 143.21 | 86.47 → 85.90 | 22.99 → 23.51 | 3.47 → 3.42 | -3.64% |
| structured_json_sql | 138.23 → 136.63 | 92.50 → 93.37 | 24.14 → 24.62 | 3.40 → 3.43 | -1.16% |
| reasoning | 221.55 → 216.45 | 85.12 → 83.88 | 25.05 → 26.24 | 5.68 → 5.81 | -2.30% |
| long_ctx_12k_decode | 62.45 → 61.13 | 3117.50 → 3138.61 | 22.94 → 23.38 | 2.31 → 2.28 | -2.12% |

### 最终构建的进程内 Decode

下列五题在扩展服务功能合入后重跑。输出 token ID 均与前述对照版一致。

| 场景 | E2E, tok/s | Decode, tok/s | TTFT, ms | ms/步 | 词元/步 |
| --- | ---: | ---: | ---: | ---: | ---: |
| short_chat | 113.40 | 116.83 | 74.70 | 22.05 | 2.58 |
| long_code | 145.37 | 147.55 | 84.97 | 23.21 | 3.42 |
| structured_json_sql | 137.21 | 139.77 | 92.82 | 24.32 | 3.40 |
| reasoning | 217.85 | 222.89 | 84.10 | 26.07 | 5.81 |
| long_ctx_12k_decode | 61.45 | 99.09 | 3174.38 | 23.23 | 2.30 |

### 并发吞吐与首词延迟

| 并发 | Direct E2E, tok/s | TTFT 中位数, ms | CUDA E2E, tok/s | Basalt E2E, tok/s |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 104.24 | 76.75 | 102.86 | 70.59 |
| 2 | 135.34 | 101.21 | 132.35 | 93.59 |
| 4 | 187.13 | 148.98 | 174.40 | 124.79 |
| 8 | 235.39 | 335.31 | 212.87 | 148.81 |
| 16 | 318.91 | 481.93 | 283.18 | 173.22 |
| 32 | 431.46 | 806.58 | 381.25 | 195.91 |
| 64 | 520.68 | 1477.53 | 458.49 | 217.19 |

### M5 Max 同协议对比

| 场景 | Direct R5 | CUDA 8d73939 | M5 MLX-8bit | M5 BF16 LL12 | 加速比（CUDA / 8-bit / BF16） |
| --- | ---: | ---: | ---: | ---: | ---: |
| llm/C1 E2E, tok/s | 137.14 | **160.23** | 133.70 | 54.00 | 0.856× / 1.026× / 2.54× |
| llm/C1 TTFT, ms | 61.35 | **56.84** | 68.58 | 186.93 | 0.926× / 1.118× / 3.05× |
| sf/C1 E2E, tok/s | 102.32 | 113.82 | **131.42** | 53.72 | 0.899× / 0.78× / 1.90× |
| sf/C1 TTFT, ms | 72.19 | **66.25** | 101.00 | 262.43 | 0.918× / 1.40× / 3.64× |
| Story ×3 E2E, tok/s | 89.70 | 101.06 | **125.79** | 47.82 | 0.888× / 0.71× / 1.88× |
| Story ×3 TTFT, ms | 2.85 | 2.70 | **2.07** | 4.65 | 0.950× / 0.73× / 1.63× |
| Code Rename · 首次 E2E, tok/s | 533.19 | **582.41** | 248.63 | 153.34 | 0.915× / 2.14× / 3.48× |
| Code Rename · 首次 TTFT, ms | 236.66 | **233.74** | 556.26 | 1,263.46 | 0.988× / 2.35× / 5.34× |
| Code Rename · 重复 E2E, tok/s | 682.16 | **756.04** | 314.14 | 210.25 | 0.902× / 2.17× / 3.24× |
| llm/C2 E2E, tok/s | 179.72 | **208.70** | 175.35 | 65.16 | 0.861× / 1.025× / 2.76× |
| llm/C4 E2E, tok/s | 255.91 | **292.62** | 220.68 | 86.59 | 0.875× / 1.16× / 2.96× |
| llm/C8 E2E, tok/s | 258.23 | **287.93** | 260.67 | 107.42 | 0.897× / 0.991× / 2.40× |
| llm/C16 E2E, tok/s | 349.62 | **431.66** | 342.85 | 130.38 | 0.81× / 1.020× / 2.68× |
| sf/C2 E2E, tok/s | 136.28 | **157.60** | 144.93 | 57.19 | 0.865× / 0.940× / 2.38× |
| sf/C4 E2E, tok/s | 193.76 | **218.12** | 210.19 | 88.09 | 0.888× / 0.922× / 2.20× |
| sf/C8 E2E, tok/s | 238.39 | **287.87** | 233.05 | 102.12 | 0.83× / 1.023× / 2.33× |
| sf/C16 E2E, tok/s | 313.53 | **394.39** | 303.04 | 115.77 | 0.79× / 1.035× / 2.71× |

<!-- /round5-detail -->

## 默认路径的取舍

| 项目 | 实现与证据 | 决策 |
| --- | --- | --- |
| 词表 | 从首步使用 `mtp/draft_vocab` 两档共 106,056 个静态词，外加最多 1,024 个槽内历史词。去除静态重复词，丢弃的草稿仍由完整目标词表补正 | 默认启用。用 `SF_ADAPTIVE_VOCAB=1` 复测旧启发式 |
| 树宽 | 单槽贪心完整格点使用在线接受率。低于 0.45 且前六行预期产出低于 3.5 时限制为六行，固定链和强复制路径例外。达到 0.48 后按命中率折减 MoE 增量代价，保留一行基准代价 | [上限 72%](../bench/results/round5/wide/ab-direct.json) 实测 185.30 tok/s，[上限 18%](../bench/results/round5/moderate/paired.json) 实测 188.23。过度放宽后，推理少了 8 步，E2E 却降到 185.29 tok/s。保留 18% 上限 |
| 链尾嫁接 | DFlash2 深度 7 的末端，命中唯一 3-gram 且至少有四个后续词时，放入最多 12 个候选。与其他分支一起计价并接受目标逐词验证 | 不能将候选数当作实际接受数 |
| 原生 GPU MTP | 单独实现 BF16 投影、滚动注意力、Q2_0 专家与候选复评。单步草稿中位 1.673 ms。开发版短套件 AB/BA 中，Hybrid 增加一个 MTP 根分支后几何平均 80.07 → 76.03 tok/s | 保留 `--drafter mtp --mtp-window N`，默认 Hybrid 不加 MTP。可用 `--hybrid-mtp` 试验。[实测与窗口回滚](round5-mtp.md) |
| MoE 成对分块 | 同一 CTA 复用激活计算两个 gate/up 子块。[全词表对照](../bench/results/round5/duo_kl.json) 中 8 次预填充和 192 次 M=1 解码 logits 逐位相同，最大 KL 为 0。[开发版短套件](../bench/results/round5/sweep.json) 的解码吞吐 148.06 → 146.52 tok/s | 仅 `SF_MOE_DUO=1` 开启，未将局部复用解释为端到端提速 |
| KV 精度 | 每个 256 维 K 或 V 行为 128 B E2M1 码与 16 B 正 E4M3 尺度。INT8 需要 256 B 码与 8 B 尺度，BF16 需要 512 B | `--kv nvfp4` 的 K/V 数据区比 INT8 小 45.45%。页表、索引器、GDN、模型和临时区另计。默认仍用 INT8。`--kv fp16` 和 `f16` 走 BF16 存储 |

对照复测中，推理每步产出从 5.10 增至 5.17，耗时却从 24.31 ms 增至 25.34 ms。JSON/SQL 每步产出从 3.41 降到 3.36。编辑类的平均接受长度基本不变。更宽的候选和更大的词表没有带来普遍的净收益。短版消融中，`--spec 12` 的解码吞吐为 151.53 tok/s，`--spec 20` 为 148.06 tok/s。这个消融只覆盖四分之一长度的进程内请求，无法据此确定所有服务请求的最优预算。按本轮设计要求保留 20 为默认值。

## 启动与运维

```bash
bin/superfast --version
bin/superfast --list-flags
bin/superfast doctor --json "$SF_MODEL"
bin/superfast --model "$SF_MODEL" --kv nvfp4 --gpu-plan
bin/superfast --model "$SF_MODEL" --tokens "1,2,3" --max-new 16 --stop-eos
bin/superfast config check server.json --json
bin/superfast serve --config server.json --port 8000
```

下面的 v2 文件使用相对配置文件的模型路径。命令行覆盖文件，通过命令行的 `--api-key` 或 `--api-key-file` 传入密钥。检查器可逐条验证多个模型，服务一次装载一个模型，传入多模型配置时会报错。每个模型需要独立进程。

```json
{
  "version": 2,
  "models": [{"model": "model.basalt", "alias": "qwen4-35b-a3b"}],
  "server": {"host": "127.0.0.1", "port": 8000, "web_port": 8001, "health_loading": 503},
  "engine": {"kv": "int8", "max_context": 1048576, "max_running": 64,
             "drafter": "hybrid", "spec": 20, "spec_chain": 31, "vision": "dynamic"}
}
```

- `doctor` 读取设备节点权限、驱动版本、架构、可用内存、磁盘空间和回环端口，校验包内各节 SHA-256。大模型的完整读取需要时间。`--gpu-plan` 给出单卡和逻辑 K/V 数据区估算，实际分配还包含页对齐和保留页。`--kv-pool 1M` 按 Basalt 的十进制词元单位解析。要精确指定原生上下文容量可以传 `--kv-pool-tokens 1048576`。
- `/health` 在加载期间返回配置的 200 或 503，客户端以 `loaded` 判断是否可用。`/openapi.json`、`/docs` 和 `/redoc` 可免密读取。内置控制台无需构建前端或下载脚本。Swagger 和 ReDoc 单独使用固定版本带 SRI 的 CDN 资源。
- `--web-host`、`--web-port` 可分离管理监听器。`--allowed-host` 为接收的 Host 增补白名单，`--session-headers` 设置会话头优先级。`--max-payload-mib` 限制请求体，`--max-queue` 和 `--queue-timeout` 在 HTTP 工作线程开始处理时限制等待人数和时长。队满返回 429，超时返回 503。
- 控制台可发流式请求、查看思考、切换 Answer Now、调试工具与附件、查看实时槽位、日志、请求内容和累计费用。启用 `--api-key` 后，业务和管理接口仍需认证。双端口、CORS 和控制路由 Origin 校验见 [HTTP 测试](../tests/round5_http.hpp)。请求监控中可出现用户内容，请限制访问。
- `POST /v1/answer_now` 可用请求 ID、客户端 ID 或会话定位请求。`/pause` 阻止新请求，带 `{"unload":true}` 时等在途请求排空后释放模型。直接卸载或调整预留量时若有活跃请求则返回冲突。`/v1/vram` 通过重新装载调整预留，失败时尝试恢复。`/v1/trace` 提供近期请求和解码记录。
- `/metrics` 默认输出 JSON，可按查询参数或 Accept 切换至 Prometheus。`--totals-file` 指定累计文件，计价单位是每百万词元。`/api/logs` 展示服务事件，外部进程的标准错误流不在其中。`/api/docs/search` 和 `/api/docs/read` 检索内置指南。

## 约束、采样与附件

| 入口 | 实现 | 限制 |
| --- | --- | --- |
| 结构化生成 | Chat `response_format`、Messages `output_config.format`、Responses `text.format`、GBNF 和严格工具参数共用字节语法与词表掩码。沿每个候选的真实祖先推进状态，非法分支不可提交 | 支持 JSON Schema 子集，包含本地引用、对象字段、数组、枚举、部分数值区间以及类型互斥的 `oneOf`。不支持任意正则、远端引用或完整 JSON Schema 标准。重复上限为 1,024，歧义过大时会拒绝。客户端截断、长度耗尽或取消可能只留下合法前缀 |
| 扩展采样 | `logit_bias`、DRY、XTC、TFS、Typical、Top-A、动态温度、平滑和思考温度会作用于目标采样。-100 屏蔽词元。支持思考预算、重复及代码块保护、重新开启思考时的工具策略与预留正文空间 | 扩展过滤与语法掩码在 C++ 主机端执行，会增加大词表采样开销。性能表使用普通贪心路径 |
| 协议 | OpenAI Chat、Completions、Responses、Anthropic Messages 及双前缀、KoboldCpp 生成与计数。Responses 按 `reasoning.summary` 选择单一推理通道，处理上下文压缩快照 | 无状态 Responses 不存储响应对象。工具在客户端执行。13 项工具验收包括两个固定文件读取回环，不等同于运行外部智能体 |
| 文档 | 处理 Chat `file`、Messages `document` 和 Responses `input_file`，接受行折叠 Base64 与 data URL。支持文本、DOCX、PPTX、XLSX 和带文字层的 PDF。ZIP 和 FlateDecode 使用系统 zlib，解析 ToUnicode 和 Tj/TJ | 无 OCR、加密 PDF、完整排版或任意嵌入对象支持。展开文本上限 64 MiB，按内容与解析模式缓存最多 32 项。不会执行宏 |
| 文件与 URL | 本地路径受 `--image-dir` 限制，`--image-remote-only` 禁用本地读取。远端仅允许 `--image-url-host` 显式列出的 HTTP 主机及端口 | 不跟随重定向，不支持 HTTPS 或分块传输。可在客户端转换成内联数据 |
| 视觉 | `--vision dynamic` 按需上传包内 `vision/mmproj`，在 GPU 上运行 BF16 矩阵乘，ARM CPU 处理预处理、注意力和其余变换。合并结果注入目标预填充，QSA 按位置应用 M-RoPE。支持连续图片与计数 | 默认关闭。视觉请求跳过文本前缀缓存。可用 `--media-cache` 在 CPU 保留最多 32 项、64 MiB 的投影特征，按模型指纹、预处理像素和形状区分。全命中时跳过塔初始化和权重上传。单请求最多 16 帧。PNG、JPEG、BMP、PPM 内置，WebP 及视频需要可选的 FFmpeg。视频按时间抽取独立图像，不包含专用时序建模 |

视觉实现沿用 Basalt 的 MIT 许可预处理、权重读取及 CPU 编码器接口，授权信息见 [LICENSE](../src/vision/LICENSE) 和 [stb_image.h](../src/vision/stb_image.h)。[矩阵乘](../src/engine/vision_product.cu)由 Direct 的离线微码目录分发，运行时没有 Python 解释器、CUDA Driver 或 CUDA Runtime 依赖。

## 验收范围

[真实二进制、动态依赖和测试摘录](../bench/results/round5/validation.json) · [接口与参数差异清单](../bench/results/round5/compatibility.json)

- 干净构建和 `make audit` 对两个生产 ELF 校验 266 个内核入口、1,991 个参数，检查节、符号、链接图和依赖。服务多链接系统 `libz.so.1`。进程采样以及真模型测试检查 `/proc/<pid>/maps`。Direct 自测覆盖映射、带步长拷贝、边界、DAG 重放与 GPFIFO 两轮回卷。本轮产出的两个程序和八个测试程序均未链接 CUDA。工作树中原有的 `bin/cuda-ref/` 和 `bin/superfast-profile*` 依赖 CUDA，Direct 的清理与构建不会覆盖它们。
- `make check` 包含原七套测试、1M 开关与新增 [真模型回归](../tests/round5_live.py)。HTTP 模拟后端通过 9,695 项检查，包含 OpenAPI 3.1 的 28 个规范路径与内部引用、Swagger、ReDoc、SSE、双端口、加载中状态、计价和控制路由。GEMM 通过 136 项，独立 CPU 量化参考对照了 NVFP4 密集与稀疏预填充、COW 分支、树验证及回滚。INT8 实测两次完整 1M K/V 回读。引擎通过 128 项，MTP 16 词窗口的 38 个提议接受 27 个，输出与无投机一致。
- 真模型验证了配置优先级、错误配置、完整模型诊断、FP16 别名的单次生成、流式 Answer Now、卸载重载和动态预留。NVFP4 KV 下识别了红色、蓝色和连续蓝红两图的顺序，并验证视觉计数、WebP、视频、JSON Schema、GBNF、扩展采样、禁词、严格工具参数、TXT、DOCX 与 PDF。PPTX、XLSX 和 ToUnicode 另有 [离线用例](../tests/round5_constraints.hpp)。开启媒体缓存后额外交换图片顺序、重复请求并重新装载模型，六次输出的顺序全部正确。色块验证不能代表复杂图像理解质量。
- 完整 HTTP 验收中，5/5 确定性题与 13/13 工具调用通过。137 个请求的输出散列均与两次历史 CUDA 运行相同。Basalt 的 137 个输入匹配，输出散列仅 3 个相同，不能据此声称跨框架生成逐词相同。

从实机服务读取的 28 条 OpenAPI 路径与 Basalt 的 `POST_ONLY_PATHS` 和测试中的 `COVERED` 并集相同。`--list-flags` 列出的选项与参考版本 `data/flags.toml` 中 79 个 server 参数有 64 个同名。这里按拼写计数，不对同名参数的默认值、取值范围或语义作等价保证。例如 `--gpu` 仅支持 0，`--ple-io direct` 映射到本工程的主机文件映射路径，没有复刻 Basalt 的按需 SSD 读调度。下列 15 个参数没有同名实现。

| 范围 | 尚未提供 |
| --- | --- |
| 外部引擎与模拟服务 | `--engine-bin`、`--mock-engine`、`--script`、`--tokenizer`、`--vision-exe` |
| 路由与驻留 | `--gpu-mode`、`--gpu-share`、`--pool-spread`、`--max-loaded-models`、`--model-cache-mib` |
| 自动生命周期 | `--lazy`、`--idle-unload`、`--idle-sleep` |
| 调试与桌面集成 | `--debug`、`--open` |

这些检查覆盖本仓库支持的单卡服务。多模型路由、多 GPU 规划、Basalt 的全部配置组合、所有边缘协议行为和任意输入的 Schema 完整性没有获得等价性证明。应用层不能标为 100% 对齐。

## 复核命令

在本仓库根目录执行。Python 仅用于离线构建、测试与评测。运行基准前按 README 准备固定版本的 M5 客户端与两份提示词文件。使用新的输出目录以保留现有证据。

```bash
source scripts/env_cuda.sh
make clean && make -j8 all && make audit
./scripts/gpu_guard.sh check && make check-direct
./scripts/gpu_guard.sh check && SF_TEST_1M=1 make -j8 check
out="build/round5-$(date +%Y%m%d-%H%M%S)"
python3 -B bench/round5_run.py --out "$out" --reference "$M5_REF"
python3 -B bench/round5_report.py --out "$out"
python3 -B bench/round4_single.py "$out/after" --spec 20 --suite paired --suite portable \
  --fixture "$M5_REF/tests/golden/m5_horizontal_prompts.json"
python3 -B bench/round5_compat.py
python3 -B bench/round5_report.py
```

兼容性检查读取本次真模型测试保存的 OpenAPI 和只读 Basalt 目录。最后一条命令仅校验已发布的本轮归档、README 与本页。更新归档后可用 `--write` 重建表格。要重测旧版，给 `round4_single.py` 传入保留的旧版 `--binary`、`--spec 12` 和新的输出目录。进程内测试需要同目录同名前缀的 `-bench` 可执行文件。
