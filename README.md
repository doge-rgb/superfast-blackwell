# superfast-blackwell

A bare-metal C++20 and CUDA (`sm_121a`) inference engine for `Qwen4-35B-A3B-Uncensored-1.8-NVFP4.basalt` with an embedded DFlash2 drafter, built from scratch for ARM64 RTX Spark N1X (48 SMs, 24 MiB L2, 120 GiB unified memory) with its own pack reader, tokenizer, kernels, sampler, scheduler, and HTTP server.

[Basalt](https://github.com/jesdga95/basalt) is currently the fastest local inference framework on this hardware. Below is a direct head-to-head comparison of `superfast-blackwell` against Basalt v0.10.0 on the exact same model pack (`INT8` KV cache, `temperature=0`, DFlash2 enabled).

| Benchmark (Superfast vs [Basalt](https://github.com/jesdga95/basalt) v0.10.0) | Superfast | Basalt v0.10.0 | Speedup / Delta |
|---|---:|---:|---:|
| Ready time (matched 32-slot / default HTTP) | **8.45 s** / **8.40 s** (`1.12 s` in-process) | 21.10 s / 21.35 s | **2.50× – 2.54× faster** (`15×–20×` in-process) |
| Peak unified memory (matched 32-slot / default) | **38.71 GiB** / **39.00 GiB** | 63.29 GiB / 56.43 GiB | **-24.58 GiB** / **-17.43 GiB** |
| Prefix-cached prefill (4K / 16K / 32K, matched) | **91.7K** / **351.7K** / **687.1K tok/s** (`44–47 ms` TTFT) | 5.03K / 4.74K / 4.62K tok/s (`0.81–7.02 s` TTFT) | **18.23× / 74.16× / 148.74× faster** |
| Cold prefill (512 tokens, matched) | **2,166.4 tok/s** (`255 ms`) | 1,606.5 tok/s (`344 ms`) | **1.35× faster** |
| Cold prefill (4K / 16K / 32K, matched) | 3,597 / 3,555 / 3,062 tok/s | **5,011 / 5,531 / 4,412 tok/s** | 0.72× / 0.64× / 0.69× |
| C=32 concurrent aggregate throughput (vs Basalt default 1-slot) | **450.33 tok/s** | 130.03 tok/s | **3.46× faster** (`574.5 tok/s` @ C=64 CLI) |
| C=32 concurrent aggregate throughput (matched 32-slot) | **452.83 tok/s** | 329.72 tok/s | **1.37× faster** |
| Single-stream uncached decode (5 suites, matched) | 84.7 – 205.9 tok/s | **102.6 – 243.5 tok/s** | 0.77× – 0.87× |
| Deterministic accuracy (`temp=0`, incl. 16.5K needle) | **5 / 5 PASS** | **5 / 5 PASS** | 100% parity |

## Live HTTP benchmark vs Basalt v0.10.0

All rates are tokens per second. Throughput ratios divide Superfast by Basalt. Startup ratios divide Basalt time by Superfast time. Both runs use Basalt v0.10.0 with DFlash2 and `--spec 8`, and Superfast with the hybrid planner and `--spec 24`. The tables show target prompt lengths. Both servers received 553, 4,098, 16,244, 32,424 cold tokens at the four settings. The long decode fixture used 12,170 prompt tokens. Each server completed all 61 simultaneous-client requests across the five concurrency levels in each comparison.

Superfast was faster on the 512-token cold workload and slower on all three longer cold workloads. Only the 4K–32K prefix reuse tests exceeded 10× Basalt throughput. The matched 32K reuse request reported 32,396 cached tokens out of 32,414 on Superfast and 0 on Basalt. The ratio reflects the actual cache behavior of each server. New documents require cold prefill.

### Matched admission with 32 slots and a 32,768-token context

[Paired report](bench/results/head_to_head_20261226_235209.md) · [Superfast JSON](bench/results/superfast_http_20261226_235209.json) · [Basalt JSON](bench/results/basalt_http_20261226_235209.json)

Both servers passed 5/5 deterministic checks, including the 16,537-token retrieval prompt.

| Metric | Superfast | Basalt | Comparison |
|---|---:|---:|---:|
| Ready time (s) | 8.451 | 21.103 | 2.50× |
| Peak memory (GiB) | 38.71 | 63.29 | -24.58 GiB |

| Prompt | Mode | TTFT ms SF / Basalt | SF tok/s | Basalt tok/s | Ratio |
|---:|---|---:|---:|---:|---:|
| 512 | Cold | 255.3 / 344.2 | 2,166.4 | 1,606.5 | 1.35× |
| 512 | Reuse | 44.3 / 330.6 | 12,181.5 | 1,633.3 | 7.46× |
| 4,096 | Cold | 1,139.4 / 817.8 | 3,596.7 | 5,011.2 | 0.72× |
| 4,096 | Reuse | 44.5 / 811.8 | 91,702.3 | 5,030.6 | 18.23× |
| 16,384 | Cold | 4,569.9 / 2,936.8 | 3,554.6 | 5,531.3 | 0.64× |
| 16,384 | Reuse | 46.2 / 3,423.1 | 351,689.9 | 4,742.5 | 74.16× |
| 32,768 | Cold | 10,590.2 / 7,348.5 | 3,061.7 | 4,412.3 | 0.69× |
| 32,768 | Reuse | 47.2 / 7,016.3 | 687,128.8 | 4,619.8 | 148.74× |

| Single stream | SF tok/s | Basalt tok/s | Ratio |
|---|---:|---:|---:|
| `short_chat` | 88.07 | 114.66 | 0.77× |
| `long_code` | 122.68 | 146.78 | 0.84× |
| `structured_json_sql` | 122.56 | 140.73 | 0.87× |
| `reasoning` | 205.90 | 243.47 | 0.85× |
| `long_ctx_12k_decode` | 84.69 | 102.64 | 0.83× |

| Clients | SF end to end | Basalt end to end | Ratio | SF decode | Basalt decode |
|---:|---:|---:|---:|---:|---:|
| 1 | 133.58 | 148.15 | 0.90× | 138.67 | 165.26 |
| 4 | 158.36 | 215.80 | 0.73× | 160.36 | 224.34 |
| 8 | 235.88 | 251.27 | 0.94× | 238.73 | 256.38 |
| 16 | 325.36 | 296.58 | 1.10× | 326.53 | 320.87 |
| 32 | 452.83 | 329.72 | 1.37× | 454.39 | 356.85 |

### Default deployment with 32 Superfast slots and one Basalt slot

[Paired report](bench/results/head_to_head_20261226_235717.md) · [Superfast JSON](bench/results/superfast_http_20261226_235717.json) · [Basalt JSON](bench/results/basalt_http_20261226_235717.json)

Both servers passed 5/5 deterministic checks, including the 16,537-token retrieval prompt.

| Metric | Superfast | Basalt | Comparison |
|---|---:|---:|---:|
| Ready time (s) | 8.400 | 21.350 | 2.54× |
| Peak memory (GiB) | 39.00 | 56.43 | -17.43 GiB |

| Prompt | Mode | TTFT ms SF / Basalt | SF tok/s | Basalt tok/s | Ratio |
|---:|---|---:|---:|---:|---:|
| 512 | Cold | 258.7 / 334.6 | 2,137.4 | 1,652.7 | 1.29× |
| 512 | Reuse | 43.5 / 396.2 | 12,408.7 | 1,362.8 | 9.11× |
| 4,096 | Cold | 1,132.0 / 893.5 | 3,620.3 | 4,586.7 | 0.79× |
| 4,096 | Reuse | 44.4 / 908.4 | 91,928.2 | 4,495.8 | 20.45× |
| 16,384 | Cold | 4,555.8 / 3,009.4 | 3,565.6 | 5,397.8 | 0.66× |
| 16,384 | Reuse | 44.3 / 3,524.4 | 366,379.0 | 4,606.1 | 79.54× |
| 32,768 | Cold | 10,522.8 / 7,105.6 | 3,081.3 | 4,563.1 | 0.68× |
| 32,768 | Reuse | 47.3 / 7,206.7 | 684,878.1 | 4,497.8 | 152.27× |

| Single stream | SF tok/s | Basalt tok/s | Ratio |
|---|---:|---:|---:|
| `short_chat` | 85.02 | 115.09 | 0.74× |
| `long_code` | 126.62 | 147.20 | 0.86× |
| `structured_json_sql` | 117.10 | 140.72 | 0.83× |
| `reasoning` | 203.08 | 246.23 | 0.82× |
| `long_ctx_12k_decode` | 81.42 | 102.88 | 0.79× |

| Clients | SF end to end | Basalt end to end | Ratio | SF decode | Basalt decode |
|---:|---:|---:|---:|---:|---:|
| 1 | 137.41 | 139.75 | 0.98× | 143.00 | 166.32 |
| 4 | 158.61 | 136.01 | 1.17× | 160.10 | 140.45 |
| 8 | 235.94 | 133.57 | 1.77× | 237.36 | 135.37 |
| 16 | 324.84 | 134.08 | 2.42× | 326.06 | 134.76 |
| 32 | 450.33 | 130.03 | 3.46× | 451.28 | 130.53 |

### Matched server timings

The two servers count work differently. Superfast excludes the first token from decode steps. Basalt reports tokens covered by its decode windows, which can differ from its total completion count. These diagnostics use each server's own predicted time, divided by its step or window count. The throughput comparisons above use client-observed timings.

| Workload | SF steps | Tokens/step | ms/step | Basalt windows | Tokens/window | ms/window |
|---|---:|---:|---:|---:|---:|---:|
| `short_chat` | 104 | 2.45 | 27.85 | 115 | 2.23 | 19.62 |
| `long_code` | 215 | 3.57 | 29.08 | 251 | 3.06 | 20.96 |
| `structured_json_sql` | 163 | 3.92 | 31.99 | 203 | 3.15 | 22.54 |
| `reasoning` | 119 | 6.45 | 31.30 | 133 | 5.65 | 23.91 |
| `long_ctx_12k_decode` | 209 | 2.44 | 28.87 | 254 | 2.02 | 19.76 |

Basalt led in all five single-stream workloads. Superfast emitted more tokens per step than Basalt reported per window on each fixture. Its 27.85–31.99 ms steps took longer than Basalt’s 19.62–23.91 ms windows.

## Agent clients

Start the server with the [build and run instructions](#build-and-verify). Configure your client with the model `qwen4-35b-a3b` and the appropriate base URL. When running on loopback without `--api-key`, clients that require a key can use a placeholder. Anthropic responses echo the requested model alias.

| Client | Base URL | Protocol |
|---|---|---|
| Claude Code | `http://127.0.0.1:8000` | Anthropic `POST /v1/messages` and `POST /v1/messages/count_tokens` |
| OpenCode | `http://127.0.0.1:8000/v1` | OpenAI `POST /chat/completions` and `GET /models` |
| Codex CLI | `http://127.0.0.1:8000/v1` | OpenAI `POST /responses` with `wire_api = "responses"` |

Claude Code can send instruction updates inside the conversation. A leading system or developer message becomes the system prompt. Subsequent instructions stay in sequence as user turns. To preserve the prompt cache, the formatter masks the rotating values in a leading Claude billing header and remembers up to 64 tool name orderings. Tool schemas and descriptions always come from the current request. The server accepts MCP `inputSchema`, single content blocks and requests with beta query strings. Configure web search as a client-side tool. Server-only search declarations without a schema are ignored.

### Tool protocol

The three APIs share one Qwen4 formatter and output parser. Tool definitions, ordered responses, prior assistant reasoning and tool history enter the model prompt. The Qwen4 tool turn contains the raw result between the role header and the end marker. Count requests use the same formatter and BPE boundaries as generation. The Anthropic event-logging stub returns an empty JSON object.

Forced calls prefill the opening markup and initialize the parser with the same prefix. A named choice also supplies the function name. The server supports automatic choice, disabling tools and limiting a turn to one call. Text and thinking stream progressively. Anthropic emits a complete input object as an `input_json_delta` once the tool call is parsed. The local thinking signature is a compatibility marker. The client executes tools and sends results back. The server does not execute patches, run shells or provide hosted search.

Declared numeric, boolean, object, array and nullable parameters are decoded according to the tool schema. The decoder preserves literal code, whitespace and string values. It accepts Python-style `True` and `False` in boolean fields. This conversion does not provide full JSON Schema validation. Custom Responses tools such as `apply_patch` pass raw text to the client. Grammar descriptions guide the model without enforcing a decoding grammar.

Responses can replay the full input or supply `previous_response_id` with the new items. The in-memory LRU holds up to 256 histories and 128 MiB. Instructions apply to one turn. Use `store: false` to skip storing a new continuation. Evicted IDs and IDs from previous server processes require replaying the history. Client-side tool search and namespaced functions are supported. Set `SF_REASONING_FILE` to a text file containing a default reasoning effort for Responses requests that omit this field.

### Live verification

Run against the active service. The standard HTTP checks simulate the client's tool results. The optional Claude test runs with permission prompts disabled and exposes the Read tool. It checks the tool ID, the successful tool result and the first line of the Makefile in the final answer. The Codex test uses an isolated temporary `CODEX_HOME`, a read-only sandbox and the same file. Neither test passes a generated patch to an executor.

```bash
python3 bench/verify_live_agent_tools.py
python3 bench/verify_live_agent_tools.py --claude --codex --report build/agent-tools.json
```

The [live report](bench/results/live_agent_tools.json) records 13/13 checks, including both CLIs. These checks exercise real inference, Anthropic JSON and SSE, cached token accounting, parallel results, thinking signatures, multiline edits, typed values, Chat Completions and Responses continuations with function and custom patch outputs.

The frontend regression suites include 1,223 tokenizer checks and 8,811 mocked HTTP checks covering concurrent requests, Claude Code beta fields, prompt stability, usage accounting and eviction. The live tools script discovers CLI binaries on `PATH` or accepts `CLAUDE_BIN` and `CODEX_BIN` overrides.

## Build and verify

Run from the repository root on ARM64 Linux with GNU Make, a C++20 compiler, CUDA 13 with `sm_121a` support and the NVIDIA driver. The tested GCC 16 build uses the included [compatibility header](include/compat/nvcc-gcc16-compat.h). The toolkit is selected via `CUDA_HOME`, `nvcc` on `PATH`, a sibling Python CUDA installation or `/usr/local/cuda`. Set `CUOBJDUMP` if the disassembler is installed separately. Neither executable needs Python or an inference framework.

Supply the read-only model pack separately. Set `SF_MODEL` to the file path or place the pack under `../models/Qwen4-35B-A3B-Uncensored-Basalt/` or `models/Qwen4-35B-A3B-Uncensored-Basalt/`. For reference comparisons and tokenizer fixtures, set `SF_BASALT_ROOT` to a Basalt v0.10.0 checkout (default `../basalt`). The comparison wrapper also accepts `BASALT_BIN`. Override `BUILD_DIR` and `BIN_DIR` to isolate a verification build.

```bash
source scripts/env_cuda.sh
make -j"$(nproc)" all profile draft-recall roofline_probe
make audit
# Free GPU memory before the probe and full-model tests.
./scripts/run_roofline.sh
./scripts/gpu_guard.sh check && make -j"$(nproc)" check
./scripts/gpu_guard.sh check && ./bin/test_engine --wide-batch
./scripts/gpu_guard.sh check && ./bin/superfast-bench --suites decode \
  --json-out bench/results/draft_screen.json
./scripts/gpu_guard.sh check && SF_EXACT_DRAFT_HEAD=1 ./bin/test_engine
./scripts/run_head_to_head.sh self-test
```

Host translation units use C++20. NVCC uses C++17 for device translation units, `-O3 -gencode arch=compute_121a,code=sm_121a` and the static CUDA runtime. `make audit` checks both executables with `ldd` and disassembles them into `build/`. It requires the CUDA driver, allows standard system libraries and checks the native matrix instructions and local-memory and FP64 opcodes. `make check` compiles in parallel and runs tests one at a time. Python 3 and its standard library support the separate HTTP benchmark and trace summarizer.

### Run one model at a time

Keep the model, Basalt and reference trees read-only. Stop any running model server before a foreground run. Check the GPU before every model process. Use local disk for build output and logs. Stop the foreground server with Ctrl-C before benchmarking.

```bash
source scripts/env_cuda.sh
./scripts/gpu_guard.sh check && ./bin/superfast serve --model "$SF_MODEL" \
    --host 127.0.0.1 --port 8000 --alias qwen4-35b-a3b \
    --kv int8 --drafter hybrid --spec 24 --max-running 32
```

From a second shell while this server is running, check for `loaded=true` and send a streaming request.

```bash
curl -fsS http://127.0.0.1:8000/health
curl -NsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"What is 17 + 25?"}],"temperature":0,"max_tokens":128,"stream":true}'
```

The frontend also provides raw completions, tokenization, detokenization, model listing and metrics endpoints. `--drafter none --spec 0` selects target-only decoding. The other modes are `dflash2`, `suffix` and `hybrid`. `mtp` aliases DFlash2. The maximum logical context is 1,048,576 tokens. Physical KV pages are shared across slots and grow on demand within the pool. The multi-slot pool has a cap of 4,096 pages of 64 tokens each, subject to available memory. The pool size is selected by the allocator. The compatibility options `--kv-pool-tokens` and `--page-size` do not override that geometry. The neural proposer uses a single block, so `--spec-chain` and `--no-two-block-df` do not change the neural horizon. A logical context limit does not reserve that many tokens for every client.

## Execution path

1. **Pack loading** — `src/pack/` validates BASALTMF v2 metadata, binds tensors and stages frequently accessed sections with concurrent `pread` and asynchronous copies through pinned buffers. The dense, HC8, draft and expert sections total about 21.96 GB. They use device allocations on unified memory. The 11.52 GB IQ4_NL PLE table stays memory-mapped. The CPU touches the requested rows before the GPU gathers them through ATS. Large streaming writes use the full L2 capacity without a persistent weight carve-out.
2. **Residuals and projections** — Four 2,048-wide residual streams wrap attention and the feed-forward sublayer. HC8 uses INT8 codes and one FP16 scale per 32 columns. One CTA handles the residual write, four RMS normalizations and the injection projection for short batches of four or more rows. The down and up projections use row-scaled FP16 inputs on Tensor Cores at widths of six or more. All independent decode slots use the same short injection dot order, including at C=64. The wide down projection uses double buffering and the up projection writes adjacent outputs together. Paired and triple Q6_K projections share quantized inputs. Beyond 32 rows, the kernel transposes Q8 activation tiles, double-buffers transfers with `cp.async` and reuses unpacked weights across a 64 × 128 tile. Two IMMA.16816 products preserve the independent signed scales of adjacent 16-weight groups. The short shared-expert gate and up projections split the reduction across eight warps. At layer index 1, eight bigram and eight trigram lookups select 72-byte PLE rows and feed a dilated convolution with nine rows of history.
3. **Hybrid attention** — Every fourth layer runs QSA. Its indexer selects up to 512 blocks of four tokens plus the incomplete tail. The block list belongs to a query position. All 16 query heads use that list and each KV head serves eight query heads. Different query positions can select different blocks. The dense prefix uses BF16 flash attention in groups of eight queries. The sparse path runs BF16 MMA on the eight heads for one query and KV head. For at least 128 remaining rows, it can unpack the context once per layer and KV head into unused GDN scratch space, stage values with `cp.async` and load packed keys directly into registers. The scratch requirement is 1,024 bytes per context position. If the context exceeds this allocation, the kernel reads paged KV directly. The indexer skips unused dense queries and uses 64 × 128 tiles for the projections. KV pages support INT8, FP8 and BF16. The remaining 30 layers use Gated DeltaNet with 16 Q/K heads, 32 value heads and 128 × 128 FP32 state per value head. Prefill groups independent ragged slices across slots. During verification every accepted path includes its root, so the recurrence advances that state once and commit replays only accepted descendants. Batches with at least eight independent roots get a separate graph. One CTA per slot and value head updates the state with the original FP32 dot order. The convolution kernel also commits the three history rows in place. Inactive rows never update a slot. QSA pages share a read-only prefix and copy partial pages on write.
4. **Experts** — A BF16 router selects and renormalizes eight of 256 experts. At M=5–64 a dedicated router kernel evaluates the shared gate alongside the projection, retaining the high and low BF16 products of the FP32 input. A device-side grouped index excludes padded rows. Each expert stores gate, up and down matrices as 36 bytes per 64 weights plus a 16-byte scale trailer. The 40 layers occupy 18.12 GB (16.88 GiB) of routed weights. M=1 uses direct dots. Tree and batch decode through M=64 use eight-token tiles, FP16 MMA, and double or triple buffered bulk loads. This keeps decode activation precision consistent across those batches. Prefill above 24 rows uses native block-scaled `mxf4nvf4.m16n8k64` with two NVFP4 terms per activation and FP32 accumulation. Widths through 128 rows use 16 × 64 × 256 tiles. Larger passes use 64 × 128 × 128 tiles. The shared expert uses Q6_K. A fixed reduction order combines the contributions.
5. **Vocabulary head** — Greedy verification streams the entire 248,320 × 2,048 Q8_0 head through INT8 MMA, then reduces block winners. It does not prune target rows. Sampling and requested logprobs use full target logits. DFlash2 alone uses a smaller NVFP4 screen, rescoring 512 shortlisted rows in Q8_0 to produce the top 16 proposals. Set `SF_EXACT_DRAFT_HEAD=1` before startup for the full Q8_0 draft head with warp-level Top-16 and full-vocabulary log-sum-exp. It skips the screening allocation. Both modes emit only verified target picks.
6. **Speculation** — Five DFlash2 layers use a 2,048-token window and taps from the mixed inputs to target layers 20, 24, 28, 32 and 36 (zero-based). A block holds the anchor and seven masks. The planner combines position scores, predecessor-dependent pair scores and suffix matches from orders 3, 6 and 12. Merged edges retain both continuations. The GPU returns the sum of the unary log probability and transition. The planner consumes that score once. When all seven positions are available, the eight-row plan preserves the anchor and the conditioned chain. The default adaptive budget can choose four rows for a low-confidence tail or 12–16 rows when the expected gain per millisecond justifies a fork. Longer trees require a suffix continuation. A strong repeated span can bypass the neural draft. The planner estimates emitted tokens per millisecond from observed costs. Greedy picks or seeded Philox/Gumbel draws at absolute positions determine the accepted path. Accepted taps share projections on the decode stream. When all slots commit, one scatter per draft layer uses the accepted node IDs to update all KV rings.
7. **Scheduling and caching** — One scheduler admits bursts and packs short prefills into up to 4,096 rows. It sorts by uncached length and groups requests with matching HC8 normalization and split-K reductions. The final HC8 read uses FP32 activations even when several prompts finish together. The original slot IDs keep outputs associated with callers. Target graph widths are 1, 2, 4, 8, 12, 16, 20, 24, 32, 48 and 64. The cache keys include whether full logits or independent roots are needed. Graph warm-up depends on the slot limit. Further shapes are captured on demand. C=1 uses the full hybrid planner. C=2–16 can exploit repeated suffixes, and larger batches verify one row per slot. Long prefills keep a reusable prefix checkpoint before a short tail, normally 17–20 tokens. A full match can restore the final mixed vector. Checkpoints also hold GDN state, PLE history, attention state and the draft ring. Admission checks logical length and reserves writable pages through the requested completion and verification headroom. Under pressure it can clear cached checkpoints and retry, then reject a request that still cannot fit.

## Measurement procedure

Stop other model servers before benchmarking and use the wrapper to benchmark Basalt. It starts the binary directly, waits for an HTTP 200 response from `/health` with `loaded=true`, runs the suite and stops Basalt. It checks available memory before starting Superfast. It does not start a user service. The default comparison uses a one-slot Basalt deployment and a 32-slot Superfast deployment. The matched comparison requests equal admission limits and logical context windows. Both comparisons use INT8 KV and temperature zero. The profiler and draft diagnostic add a 32K-context decode workload. The text benchmarks are local to port 8000.

```bash
./scripts/gpu_guard.sh check && \
  BASALT_MAX_RUNNING=32 SF_MAX_RUNNING=32 BASALT_MAX_CONTEXT=32768 SF_MAX_CONTEXT=32768 \
  ./scripts/run_head_to_head.sh both --needle-tokens 16500
./scripts/gpu_guard.sh check && ./scripts/run_head_to_head.sh both --needle-tokens 16500
./scripts/gpu_guard.sh check && ./bin/superfast-bench --json-out bench/results/cli.json
./scripts/gpu_guard.sh check && ./bin/superfast-profile --prefill-lengths 4096,32768 \
  --decode-scale 0.05 --concurrencies 1,4,8,16,32,64 --concurrent-tokens 10 \
  >build/profile.log 2>build/profile.tsv
python3 bench/summarize_profile.py build/profile.tsv -o bench/results/profile.json
./scripts/gpu_guard.sh check && ./bin/superfast-bench --suites decode \
  --json-out bench/results/draft_screen.json
./scripts/gpu_guard.sh check && SF_EXACT_DRAFT_HEAD=1 ./bin/superfast-bench \
  --suites decode --json-out bench/results/draft_exact.json
./scripts/gpu_guard.sh check && ./bin/superfast-bench --suites decode \
  --drafter dflash2 --spec 8 --json-out bench/results/draft_chain.json
./scripts/gpu_guard.sh check && SF_EXACT_DRAFT_HEAD=0 ./bin/superfast-profile-recall \
  --suites decode >build/recall.log 2>build/recall.tsv
python3 bench/summarize_recall.py build/recall.tsv -o bench/results/draft_recall.json
./scripts/gpu_guard.sh check
```

Cold prefill uses a fresh prompt prefix. It does not flush the OS file cache. Reuse tests change the final question after a warm-up request. Effective cached throughput divides total prompt tokens by time to first token (TTFT), including cached tokens. Decoding excludes the first token and its latency. Aggregate end-to-end throughput includes queueing and prompt processing. Each concurrency level starts simultaneous clients and requests up to 256 generated tokens per client. Peak memory is the highest of sampled process RSS, GPU allocation and the system memory delta. These measurements overlap on UMA. Adding them would double count shared memory. Each table reports one run per configuration, with no claim of statistical significance.

The published HTTP comparisons ran with matching limits first and then with deployment defaults. Basalt ran first in each pair. Device read bandwidth immediately before each pair measured 256.58 and 258.05 GB/s respectively. Clocks varied under load. The [verification record](bench/results/verification.json) includes executable hashes, disassembly hashes and five-second GPU samples summarized at 70% utilization or higher. The final measurements use a forced rebuild after the Q6_K source changed during an earlier compilation. A second build produced the same Superfast device disassembly.

### Change since the first pass

The [previous matched HTTP run](bench/results/head_to_head_20261226_225626.md) used the same slot and context limits. These ratios compare Superfast with its own earlier throughput.

| Workload | First pass tok/s | Current tok/s | Ratio |
|---|---:|---:|---:|
| Cold 512 | 2,101.40 | 2,166.40 | 1.03× |
| Cold 4,096 | 3,171.30 | 3,596.70 | 1.13× |
| Cold 16,384 | 3,052.70 | 3,554.60 | 1.16× |
| Cold 32,768 | 2,674.10 | 3,061.70 | 1.14× |
| `short_chat` | 80.96 | 88.07 | 1.09× |
| `long_code` | 117.14 | 122.68 | 1.05× |
| `structured_json_sql` | 106.44 | 122.56 | 1.15× |
| `reasoning` | 186.98 | 205.90 | 1.10× |
| `long_ctx_12k_decode` | 69.12 | 84.69 | 1.23× |
| C=16 | 316.76 | 325.36 | 1.03× |
| C=32 | 357.89 | 452.83 | 1.27× |

## In-process results

The [full CLI benchmark](bench/results/cli.json) loaded the engine and tokenizer in 1.123 s with 64 active slots. The workspace used 1.56 GiB and the attention pool used 9.26 GiB. The CLI has separate fixtures and no HTTP transport. Load timings include the current OS file cache state.

| Exact tokens | Cold tok/s | Cached tokens | Cached TTFT ms | Effective tok/s |
|---:|---:|---:|---:|---:|
| 512 | 1,945.5 | 492 | 43.84 | 11,678.3 |
| 4,096 | 3,543.7 | 4,076 | 46.94 | 87,269.4 |
| 16,384 | 3,126.6 | 16,364 | 48.42 | 338,375.5 |
| 32,768 | 3,105.5 | 32,748 | 48.53 | 675,260.7 |

Decode throughput equals 1,000 times tokens per step divided by milliseconds per step. The first output token belongs to prefill. Draft counts credit the source of a matched edge once and exclude the target bonus token.

| Workload | Tokens | Steps | Tokens/step | ms/step | DFlash2 | Suffix | tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| `short_chat` | 256 | 104 | 2.45 | 27.64 | 151 | 0 | 88.72 |
| `long_code` | 768 | 191 | 4.02 | 29.32 | 568 | 8 | 136.95 |
| `structured_json_sql` | 640 | 172 | 3.72 | 31.75 | 400 | 67 | 117.00 |
| `reasoning` | 768 | 117 | 6.56 | 30.45 | 635 | 15 | 215.28 |
| `long_ctx_12k_decode` | 512 | 224 | 2.28 | 29.09 | 285 | 2 | 78.41 |

| Clients | End-to-end tok/s | Decode tok/s | Median TTFT ms | P95 TTFT ms |
|---:|---:|---:|---:|---:|
| 1 | 96.37 | 98.45 | 64.83 | 64.83 |
| 4 | 164.49 | 167.25 | 125.80 | 125.80 |
| 8 | 239.16 | 243.70 | 192.02 | 192.02 |
| 16 | 337.39 | 345.07 | 315.77 | 315.77 |
| 32 | 462.24 | 475.23 | 551.27 | 551.28 |
| 64 | 574.50 | 593.92 | 1038.83 | 1038.84 |

Throughput remained below the end-to-end targets of 550 tok/s at C=32 and 800 tok/s at C=64. The CLI runs through C=64. Both live comparisons stop at C=32.

### DFlash2 proposal comparison

Each cell reports emitted tokens per step, milliseconds per step and decode tokens per second. The separate [screened](bench/results/draft_screen.json) and [full Q8_0](bench/results/draft_exact.json) runs both use the adaptive hybrid planner. The [eight-row chain](bench/results/draft_chain.json) uses the screened head with suffixes disabled. Costs update online, so even small timing differences can change future tree sizes. The target head is the same in all three.

| Workload | Screened hybrid | Full Q8_0 hybrid | Eight-row chain |
|---|---:|---:|---:|
| `short_chat` | 2.45 / 27.14 / 90.33 | 2.45 / 28.76 / 85.27 | 2.52 / 29.01 / 87.03 |
| `long_code` | 3.67 / 28.39 / 129.28 | 4.02 / 30.76 / 130.54 | 3.29 / 28.70 / 114.68 |
| `structured_json_sql` | 3.69 / 31.01 / 119.10 | 3.78 / 32.44 / 116.55 | 3.18 / 29.63 / 107.30 |
| `reasoning` | 6.50 / 30.99 / 209.73 | 6.04 / 31.23 / 193.38 | 6.24 / 28.94 / 215.47 |
| `long_ctx_12k_decode` | 2.26 / 29.01 / 77.93 | 2.25 / 29.98 / 75.09 | 2.35 / 30.63 / 76.88 |

The full Q8_0 head changed aggregate emitted tokens per step from 3.541 to 3.593 (+1.5%). The chain averaged 3.359. The next diagnostic isolates candidate recall.

Across these fixtures, dividing total decoded tokens by total decode time gave 120.77 tok/s with screening, 117.00 tok/s with the full draft head and 114.00 tok/s with the eight-row chain budget. The screened hybrid remains the default. A shared log-sum-exp offset cancels in the selector's conditional softmax. Changing the candidate set can still change which branches are offered. The previous CPU planner counted the unary log probability twice because the GPU had already included it. A regression test now checks a case where that would change the winner.

| Workload | Hybrid primary nodes | Hybrid side nodes | Chain primary nodes | Chain side nodes |
|---|---:|---:|---:|---:|
| `short_chat` | 507 | 134 | 691 | 1 |
| `long_code` | 1,385 | 324 | 1,625 | 0 |
| `structured_json_sql` | 1,333 | 343 | 1,401 | 0 |
| `reasoning` | 984 | 147 | 860 | 0 |
| `long_ctx_12k_decode` | 1,057 | 255 | 1,508 | 0 |

Node counts exclude anchors and inactive padding. The eight-row experiment offered one side node on short chat. When fewer than eight tokens remain, the planner can spend part of the final budget on a branch. The full-horizon unit test requires the anchor and all seven consecutive children. A suffix count of zero means that no accepted edge was credited to a suffix.

### Draft accuracy on identical hidden states

A [separate graph-free run](bench/results/draft_recall.json) evaluated both heads on all seven positions of every eighth DFlash2 invocation. The planner used the screen. For each sampled position, the CPU sorted the 248,320 GPU Q8_0 logits with ties broken by lower token ID and accumulated the log-sum-exp in double precision. The full head matched 14,112 of 14,112 ranked IDs. Its maximum absolute top-16 log-probability error was 2.90e-06.

The screened head matched the best logit’s token on all 882 sampled rows and recovered 93.18% of reference top-16 IDs. Its lowest recall was 74.17% on reasoning. Its normalization error below is the absolute difference between the screened winner’s reported log probability and its full-vocabulary reference. This estimate includes any rounding in the Q8_0 rescore. The diagnostic adds CPU transfers and extra projections. Its timing is excluded from all throughput comparisons.

| Workload | Rows | Same top 1 | Top-16 recall | Mean error | Max error |
|---|---:|---:|---:|---:|---:|
| `short_chat` | 91 | 100.00% | 97.39% | 0.0080 | 0.0714 |
| `long_code` | 175 | 100.00% | 99.18% | 0.0032 | 0.0170 |
| `structured_json_sql` | 147 | 100.00% | 93.96% | 0.0030 | 0.1535 |
| `reasoning` | 98 | 100.00% | 74.17% | 0.0023 | 0.0990 |
| `long_ctx_12k_decode` | 182 | 100.00% | 94.75% | 0.0099 | 0.0892 |
| `long_ctx_32k_decode` | 189 | 100.00% | 93.35% | 0.0090 | 0.0458 |

## GPU measurements

The [event profile](bench/results/profile.json) contains 199,904 GPU launches. The profiling binary disables graphs and adds CUDA events around kernel launches, including an extra 32K decode fixture. Each row sums kernel times per pass in milliseconds. These figures exclude CPU work and most copies. Instrumentation, context length, active experts and padding all affect the timings. One synchronization group can contain multiple phases. Assigning all its time to the first kernel substantially overstates page-copy costs.

| Target pass | Samples | Total | Routed MoE | Q6_K | Shared | HC | GDN | QSA | PLE | Router | Head |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `decode_M1` | 4 | 19.11 | 3.28 | 5.15 | 1.19 | 4.64 | 0.90 | 0.81 | 0.20 | 0.70 | 2.24 |
| `decode_M4` | 22 | 23.97 | 7.69 | 5.14 | 1.16 | 4.51 | 1.31 | 0.89 | 0.24 | 0.77 | 2.25 |
| `decode_M8` | 30 | 28.19 | 10.96 | 5.21 | 1.19 | 4.08 | 2.08 | 1.16 | 0.55 | 0.69 | 2.25 |
| `decode_M16` | 10 | 36.66 | 13.56 | 5.52 | 1.51 | 4.48 | 6.57 | 1.57 | 0.47 | 0.71 | 2.27 |
| `decode_M32` | 9 | 52.04 | 14.23 | 6.55 | 2.12 | 5.26 | 17.85 | 2.27 | 0.42 | 1.03 | 2.31 |
| `decode_M64` | 9 | 82.39 | 16.91 | 10.32 | 3.57 | 7.26 | 34.88 | 5.06 | 0.68 | 1.36 | 2.32 |
| `prefill_M4076` | 2 | 1175.61 | 280.95 | 250.93 | 33.78 | 239.20 | 142.76 | 178.58 | 16.33 | 26.01 | — |
| `prefill_M4096` | 18 | 1242.57 | 284.46 | 275.98 | 35.50 | 251.55 | 145.89 | 200.58 | 20.28 | 26.98 | — |

The eight-row neural draft took 3.82 ms, including 2.05 ms of projections and 1.28 ms for screening and rescoring. A four-row tap commit took 0.46 ms. The [Wave 4 trace](bench/results/wave4.json) measured 7.15 ms for the draft and 37.62 ms for M=8 verification. Its original 4,096-token CLI prefill ran at 1,410.8 tok/s.

| Decode context | Prompt tokens | Target passes | GDN ms/pass | QSA ms/pass |
|---|---:|---:|---:|---:|
| `short_chat` | 60 | 6 | 1.26 | 0.68 |
| `long_ctx_12k_decode` | 12,406 | 9 | 1.35 | 2.41 |
| `long_ctx_32k_decode` | 33,148 | 11 | 1.34 | 2.67 |

### Kernel changes since the first pass

The 4,096-row average includes chunks at different context lengths. Decode times also depend on active expert counts and slot occupancy. Each entry sums device time in milliseconds per pass across the model.

| Phase | Stage | Previous ms | Current ms | Speed ratio |
|---|---|---:|---:|---:|
| `prefill_M4096` | `qsa` | 328.09 | 200.58 | 1.64× |
| `prefill_M4096` | `dense_q6` | 382.38 | 275.98 | 1.39× |
| `prefill_M4096` | `shared_expert` | 43.64 | 35.50 | 1.23× |
| `prefill_M4096` | `hc` | 275.41 | 251.55 | 1.09× |
| `prefill_M4096` | `routed_moe` | 284.30 | 284.46 | 1.00× |
| `prefill_M4096` | `gdn` | 148.28 | 145.89 | 1.02× |
| `prefill_M4096` | `total` | 1511.17 | 1242.57 | 1.22× |
| `decode_M8` | `router` | 1.83 | 0.69 | 2.66× |
| `decode_M8` | `hc` | 4.44 | 4.08 | 1.09× |
| `decode_M8` | `routed_moe` | 10.97 | 10.96 | 1.00× |
| `decode_M8` | `shared_expert` | 1.42 | 1.19 | 1.20× |
| `decode_M8` | `total` | 29.75 | 28.19 | 1.06× |
| `decode_M32` | `gdn` | 18.34 | 17.85 | 1.03× |
| `decode_M32` | `routed_moe` | 20.15 | 14.23 | 1.42× |
| `decode_M32` | `total` | 59.47 | 52.04 | 1.14× |
| `decode_M64` | `gdn` | 38.79 | 34.88 | 1.11× |
| `decode_M64` | `routed_moe` | 21.00 | 16.91 | 1.24× |
| `decode_M64` | `total` | 87.73 | 82.39 | 1.06× |

The earlier sparse path already used BF16 Tensor Cores. The new path shares an unpacked context across queries and overlaps value transfers with computation. In the 4,096-row average the sparse flash kernel still cost 153.31 ms, compared with 1.81 ms to unpack. HC8 residual updates, normalization and injection alone took 117.25 ms. Together, dense Q6_K, shared experts, HC8 and routed experts took 847.49 ms excluding attention. At 6,500 tok/s the entire 4,096-row chunk would have a budget of 630.15 ms.

### Bandwidth and remaining limits

The [hardware probe and verification summary](bench/results/verification.json) recorded 264.88 GB/s for a 128 MiB device read, 2,031.0 GB/s from L2, 492.31 TFLOPS for NVFP4, 246.81 TOPS for INT8 and 123.09 TFLOPS for BF16. These are isolated measurements on this machine.

* Each slot holds 30 × 32 × 128 × 128 FP32 recurrence elements. Reading and rewriting them once moves 125.83 MB per slot. At the measured read rate, those bytes alone correspond to 15.2 ms for C=32 and 30.4 ms for C=64. This estimate omits every projection and attention calculation. The previous version already advanced the root in place and distributed slots across blocks. The specialized recurrence kernel measured 16.39 and 32.57 ms respectively, equivalent to 245.7 and 247.3 GB/s of state traffic. These rates are derived from the state sizes and kernel times.
* Streaming all 540.34 MB of the Q8_0 vocabulary head once takes about 2.04 ms at this read rate. The measured M=8 target argmax kernel took 2.24 ms. Full Q8_0 proposals and target verification each read the head.
* Four FP32 residual streams occupy 128 MiB for a 4,096-row pass. Reading and writing those streams across 80 sublayers moves 21.47 GB before additional outputs and intermediate activations. Reuse in cache and actual write rates affect realized bandwidth.
* Expert traffic depends on routing. At M=8 the original synthetic distribution activated 13 experts and took 4.86 ms. The balanced distribution activated 61 and took 21.76 ms. The synthetic test uses unmasked matrices. Real masked decode uses the eight-row tile through M=64.

| Balanced rows | Active experts | 40 layers ms | Unique weight GB/s |
|---:|---:|---:|---:|
| 1 | 8 | 3.22 | 176.0 |
| 8 | 61 | 21.76 | 198.4 |
| 16 | 107 | 37.57 | 201.6 |
| 32 | 171 | 79.09 | 153.0 |
| 64 | 225 | 104.99 | 151.7 |
| 4,096 | 256 | 345.98 | 52.4 |

### Verification scope

The performance results and hashes above refer to the benchmark build before the agent protocol changes. Its standard engine suite passed 113/113 checks with screening enabled and 113/113 with the full Q8_0 draft head. The additional `--wide-batch` run passed 211/211, including untagged C=32 and C=64 output comparisons against one request at a time. The attention suite also compared two consecutive GDN steps bit for bit, including the FP32 recurrent state, convolution history, output, padding and an inactive slot. The pack, 984 tokenizer checks, 66 HTTP checks, 59 GEMM checks and four speculation groups passed. Each shipping binary contains 139 GPU functions and 200 native block-scaled NVFP4 instructions. The disassembly scan found zero LDL, STL or FP64 matches. Dynamic dependencies are the CUDA driver and standard system libraries.

The five live accuracy checks cover arithmetic, multi-step arithmetic, six executable Python vectors, seating logic and retrieval of `BLACKWELL-SPARK-73941-OMEGA`. They test answers. Engine comparisons test greedy and seeded stochastic token sequences for specific fixtures. Quantized component tests use explicit error tolerances. These checks cannot establish universal bitwise equality between engines or for arbitrary prompts, batch shapes and seeds.
