"""Validate saved measurements and generate the paired 1M report and README tables."""

import json
import math
import statistics


def validate(run, single_names, clients, context):
    sf = run["name"] == "superfast"
    default = run["name"] == "basalt_default"
    if not run["health"]["loaded"] or run["health"]["max_context"] != context:
        raise ValueError("Invalid context")
    if sf and (run["health"]["kv_capacity_tokens"] < context or run["slots"] != 64):
        raise ValueError("Superfast requires the physical 1M pool and 64 slots")
    if run["slots"] not in ((1,) if default else (32, 64)):
        raise ValueError("Unexpected number of slots")
    if not run.get("peak_gib") or not run["ready_s"]:
        raise ValueError(f"Incomplete run for {run['name']}")
    requests = []
    if not default:
        if set(run["single"]) != set(single_names) or len(run["accuracy"]) != 5:
            raise ValueError("Missing single-stream or accuracy measurements")
        for name in single_names:
            row = run["single"][name]
            if name.endswith("_repeat"):
                prefix = name.removesuffix("_repeat")
                original = run["single"][prefix if prefix in run["single"] else prefix + "_cold"]
                if row["request_sha256"] != original["request_sha256"]:
                    raise ValueError(f"Changed input on {name}")
            requests.append(row)
    for c in clients:
        batch = run["batch"][str(c)]
        rows = batch["requests"]
        if len(rows) != c or sum(r["completion_tokens"] for r in rows) != batch["completion_tokens"]:
            raise ValueError(f"Incomplete C={c} data")
        if not (math.isclose(batch["wall_tps"], batch["completion_tokens"] / batch["wall_s"]) and
                math.isclose(batch["sum_e2e_tps"], sum(r["e2e_tps"] for r in rows))):
            raise ValueError(f"Incorrect C={c} rates")
        requests += rows
    for row in requests:
        n = row["completion_tokens"]
        if (not 0 < row["ttft_ms"] <= row["total_ms"] or n < 2
                or not math.isclose(row["e2e_tps"], 1000 * n / row["total_ms"])
                or not math.isclose(row["decode_tps"], 1000 * (n - 1) / row["decode_ms"])):
            raise ValueError("Invalid request timing")
    return requests


def compare(left, right):
    if len(left) != len(right) or any(a["request_sha256"] != b["request_sha256"]
                                       for a, b in zip(left, right)):
        raise ValueError("Unpaired request sets")
    return dict(requests=len(left), **{
        "same_" + key: sum(a[key] == b[key] for a, b in zip(left, right))
        for key in ("prompt_tokens", "completion_tokens", "output_sha256")})


def cold_summary(run, cold):
    rows = [run["single"][case] for case in cold]
    return dict(geomean_e2e=statistics.geometric_mean(r["e2e_tps"] for r in rows),
                aggregate_e2e=1000 * sum(r["completion_tokens"] for r in rows) /
                sum(r["total_ms"] for r in rows))


def comparison_table(sf, basalt, clients, zh=False):
    header = ("测试场景", "加速倍数") if zh else ("Workload", "Speedup")
    lines = [f"| {header[0]} | superfast-blackwell (1M) | Basalt 0.10.0 (1M) | {header[1]} |",
             "| --- | ---: | ---: | ---: |"]

    def row(en, cn, *fields):
        left, right, ratios = [], [], []
        for name, metric in fields:
            def value(run):
                if not name:
                    return run[metric]
                if name.isdigit():
                    return run["batch"][name][metric]
                return run["single"][name][metric]
            a, b = value(sf), value(basalt)
            ratio = b / a if metric in ("ready_s", "peak_gib", "ttft_ms") else a / b
            left.append(f"**{a:,.2f}**" if ratio > 1 else f"{a:,.2f}")
            right.append(f"**{b:,.2f}**" if ratio < 1 else f"{b:,.2f}")
            # Keep close results distinguishable from a tie.
            digits = 3 if ratio != 1 and round(ratio, 2) == 1 else 2
            speedup = f"{ratio:.{digits}f}×"
            ratios.append(f"**{speedup}**" if ratio > 1 else speedup)
        columns = [cn if zh else en, " / ".join(left), " / ".join(right), " / ".join(ratios)]
        lines.append("| " + " | ".join(columns) + " |")

    row("Cold startup to ready, s", "冷启动至就绪，秒", ("", "ready_s"))
    row("Peak memory, GiB", "峰值内存，GiB", ("", "peak_gib"))
    row("Story (`C=1`) TTFT, ms", "故事创作（`C=1`）首字延迟，毫秒", ("story", "ttft_ms"))
    row("Story (`C=1`) E2E / decode, tok/s", "故事创作（`C=1`）端到端 / 解码，tok/s",
        ("story", "e2e_tps"), ("story", "decode_tps"))
    row("Story cached repeat TTFT, ms", "故事创作重问首字延迟，毫秒", ("story_repeat", "ttft_ms"))
    row("Short chat (`C=1`) TTFT, ms / E2E, tok/s", "短对话（`C=1`）首字延迟，毫秒 / 端到端，tok/s",
        ("short_chat", "ttft_ms"), ("short_chat", "e2e_tps"))
    row("Code rename (`C=1`) cold / cached E2E, tok/s", "代码重命名（`C=1`）首次 / 重问端到端，tok/s",
        ("rename", "e2e_tps"), ("rename_repeat", "e2e_tps"))
    row("Code rename (`C=1`) cold / cached decode, tok/s", "代码重命名（`C=1`）首次 / 重问解码，tok/s",
        ("rename", "decode_tps"), ("rename_repeat", "decode_tps"))
    for name, en, cn in [("refactor", "C++20 refactor", "C++20 重构"), ("python", "New Python", "编写 Python 模块"),
                         ("long_code", "New C++20", "编写 C++20 代码"),
                         ("structured_json_sql", "Structured JSON/SQL", "结构化 JSON/SQL"),
                         ("reasoning", "Reasoning", "推理")]:
        row(f"{en} (`C=1` cold) E2E / decode, tok/s", f"{cn}（`C=1` 首次）端到端 / 解码，tok/s",
            (name, "e2e_tps"), (name, "decode_tps"))
    row("Cold E2E geometric mean (`C=1`), tok/s", "单流首次请求端到端几何平均，tok/s",
        ("", "geomean_e2e"))
    for c in clients:
        row(f"`C={c}` wall / sum, tok/s", f"`C={c}` 整批吞吐 / 各流速率之和，tok/s",
            (str(c), "wall_tps"), (str(c), "sum_e2e_tps"))
    length = sf["single"]["512_cold"]["prompt_tokens"]
    row(f"`{length}` cold / repeat TTFT, ms", f"`{length}` 首次 / 重问首字延迟，毫秒",
        ("512_cold", "ttft_ms"), ("512_repeat", "ttft_ms"))
    row("Cold prefill `7.5k` / `29.3k`, tok/s", "`7.5k` / `29.3k` 首次预填充，tok/s",
        ("7.5k_cold", "prefill_tps"), ("29.3k_cold", "prefill_tps"))
    row("Cold prefill `32k`, tok/s", "`32k` 首次预填充，tok/s", ("32k_cold", "prefill_tps"))
    for label in ("7.5k", "29.3k", "32k"):
        for suffix, en, cn in [("cold", "cold", "首次"), ("repeat", "exact repeat", "原样重问"),
                               ("changed", "changed question", "更换问题"), ("follow", "follow-up", "多轮追问")]:
            name = f"{label}_{suffix}"
            row(f"`{label}` {en} TTFT, ms / E2E, tok/s", f"`{label}` {cn}首字延迟，毫秒 / 端到端，tok/s",
                (name, "ttft_ms"), (name, "e2e_tps"))
    def score(run):
        return sum(case["passed"] for case in run["accuracy"])

    lines.append(f"| {'确定性准确率' if zh else 'Deterministic accuracy'} | {score(sf)}/5 | {score(basalt)}/5 | — |")
    return "\n".join(lines) + "\n"


def report_text(summary, runs, table, clients):
    sf, basalt, default = runs["superfast"], runs["basalt_multi"], runs["basalt_default"]
    pair = summary["matched"]
    lines = [
        "# NVFP4 + DFlash2 at 1M context",
        "",
        f"One GPU ran each engine separately with `{sf['model']}`, INT8 KV and a "
        f"1,048,576-token context limit. The Superfast pool reported {sf['health']['kv_pages_total']:,} "
        f"physical pages of 64 tokens ({sf['health']['kv_capacity_tokens']:,} tokens) shared across 64 slots. "
        f"Basalt 0.10.0 granted {basalt['slots']} slots with its default elastic KV pool. "
        "The longest prompt below is about 32k tokens. The pool capacity comes from the server counters.",
        "",
        f"The geometric mean of cold single-stream E2E rates was **{summary['geomean_speedup']:.2f}×** "
        f"across {len(summary['cold_cases'])} generation workloads. Total output divided by total HTTP time "
        f"was {sf['aggregate_e2e']:.2f} vs {basalt['aggregate_e2e']:.2f} tok/s "
        f"({summary['aggregate_speedup']:.2f}×). These summaries exclude repeats, concurrency and document probes.",
        "",
        f"All {pair['requests']} measured requests had matching SHA-256 request hashes. "
        f"{pair['same_prompt_tokens']} had matching prompt token counts, "
        f"{pair['same_completion_tokens']} had matching completion token counts and "
        f"{pair['same_output_sha256']} had identical content and reasoning text. "
        "The [JSON](comparison.json) includes raw request timings, server flags, checks and hashes.",
        "",
        "## Reading the measurements",
        "",
        "- Startup runs from process launch to a loaded HTTP health response. Filesystem caches are left intact. "
        "Peak memory takes the largest observed increase in system memory use, process-tree RSS or GPU allocation. "
        "Samples are taken approximately every 250 ms.",
        "- After one unrelated warm-up, the client sends each workload once with temperature zero and streaming enabled. "
        "Only the reasoning workload enables thinking. Cold requests have zero reported cached tokens. "
        "Document probes use synthetic technical text and a fixed follow-up transcript. "
        "The original and changed questions contain 17 and 16 tokens before chat formatting.",
        "- TTFT ends at the first nonempty content or reasoning event. E2E divides completion tokens by the full HTTP time. "
        "Decode divides completion tokens minus one by the first-to-last content or reasoning interval. "
        "Cold prefill is prompt tokens divided by TTFT.",
        "- Each concurrent client requests up to 256 tokens with a unique prefix. Wall rate divides all completion tokens "
        "by elapsed time across the entire batch. Sum (`sum_e2e_tps`) adds the individual HTTP E2E rates, "
        "including queue time. The JSON also records the sum of individual decode rates in `sum_tps`.",
        "- Speedup divides Superfast rates by Basalt rates and inverts the ratio for latency and memory. "
        "Both numerator and denominator use unrounded values.",
        "",
        table.rstrip(),
        "",
        "## Single-stream token counts",
        "",
        "Each pair gives Superfast followed by Basalt.",
        "",
        "| Request | Prompt | Cached | Completion | TTFT, ms | E2E, tok/s | Decode, tok/s |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, a in sf["single"].items():
        b = basalt["single"][name]
        counts = [f"{a[k]} / {b[k]}" for k in ("prompt_tokens", "cached_tokens", "completion_tokens")]
        rates = [f"{a[k]:.2f} / {b[k]:.2f}" for k in ("ttft_ms", "e2e_tps", "decode_tps")]
        lines.append("| " + " | ".join([f"`{name}`", *counts, *rates]) + " |")
    lines += [
        "",
        "## Concurrent requests including the single-slot baseline",
        "",
        f"Basalt with one slot ran the same {summary['default']['requests']} concurrent requests. "
        "Each cell shows batch wall rate, sum of HTTP E2E rates and sum of pure decode rates in tok/s. "
        "Decode rates exclude time queued behind other clients.",
        "",
        f"| Clients | Superfast, 64 slots | Basalt, {basalt['slots']} slots | Basalt, one slot |",
        "| --- | ---: | ---: | ---: |",
    ]
    for c in clients:
        cells = [str(c)]
        for run in (sf, basalt, default):
            batch = run["batch"][str(c)]
            cells.append(" / ".join(f"{batch[k]:.2f}" for k in ("wall_tps", "sum_e2e_tps", "sum_tps")))
        lines.append("| " + " | ".join(cells) + " |")
    lines += [
        "",
        "## Repeat latency and target parity",
        "",
        "The separate [repeat probe](repeats.json) starts each 64-slot server again and uses the same "
        "Story and 29.3k prompts with an eight-token output limit. After one priming request per prompt, "
        "it records 20 HTTP repeats, the median, nearest-rank p95 and maximum TTFT. "
        "These measurements do not replace the first repeat in the table.",
        "",
        "The [greedy parity checks](parity.json) compare Superfast against its own one-row target "
        "with the prompt cache cleared. Different engines can produce different greedy text. "
        "See the [reproduction steps](../../../README.md#reproduce-benchmarks) for these checks.",
        "",
        "## Reproduction",
        "",
        "Set `SF_MODEL` and `BASALT_BIN` if the defaults do not match your installation. "
        "Run from the repository root on an idle GPU. The harness starts and stops its own servers.",
        "",
        "```sh",
        "source scripts/env_cuda.sh",
        "python3 -B bench/bench_1m_vs_basalt.py",
        "python3 -B bench/bench_1m_vs_basalt.py --run repeats",
        "```",
    ]
    return "\n".join(lines) + "\n"


def render(out, modes, cold, clients, cases, context):
    # A clean checkout contains the combined report. Never mix a partial rerun
    # with published measurements from another session.
    sources = {mode: out / f"{mode}.json" for mode in modes}
    if any(path.exists() for path in sources.values()):
        runs = {mode: json.loads(path.read_text()) for mode, path in sources.items()}
    else:
        runs = json.loads((out / "comparison.json").read_text())["runs"]
    if len({r["model"] for r in runs.values()}) != 1:
        raise ValueError("Different model packs")
    all_rows = {}
    for mode, run in runs.items():
        if run["name"] != mode:
            raise ValueError("Unexpected run name")
        all_rows[mode] = validate(run, cases, clients, context)
        if run["single"]:
            run.update(cold_summary(run, cold))
    sf, baseline = runs["superfast"], runs["basalt_multi"]
    summary = dict(cold_cases=list(cold), matched=compare(all_rows["superfast"], all_rows["basalt_multi"]),
                   default=compare(all_rows["superfast"][len(cases):], all_rows["basalt_default"]),
                   geomean_speedup=sf["geomean_e2e"] / baseline["geomean_e2e"],
                   aggregate_speedup=sf["aggregate_e2e"] / baseline["aggregate_e2e"])
    table = comparison_table(sf, baseline, clients)
    (out / "table.md").write_text(table)
    (out / "table.zh-CN.md").write_text(comparison_table(sf, baseline, clients, zh=True))
    (out / "comparison.md").write_text(report_text(summary, runs, table, clients))
    (out / "comparison.json").write_text(json.dumps(dict(summary=summary, runs=runs), indent=2,
                                                   allow_nan=False) + "\n")
    print(table)
    print(f"Published results in {out}")
