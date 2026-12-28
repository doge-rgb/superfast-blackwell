#!/usr/bin/env python3
"""Validate archived runs and regenerate the summary and four Markdown tables."""

import argparse
import json
import re
from pathlib import Path
from statistics import median

from validate_m5_horizontal import pair, read_run, validate

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "bench/results/m5_horizontal"
DIRECT = ROOT / "bench/results/round8/m5"
PLATFORMS = ("direct", "blackwell", "q8", "tree", "mtp")
TABLE_PLATFORMS = ("direct", "blackwell", "q8", "tree")
SUITES = ("portable", "c16", "long128")
LONG = {
    "sf/7500@0/cold": ("7.5K", "cold", "冷读"),
    "sf/29300@30000/cold": ("29.3K", "cold", "冷读"),
    "sf/128k/cold": ("127.5K", "cold", "冷读"),
    "sf/cache/repeat": ("29.3K", "exact repeat", "原样重问"),
    "sf/128k/repeat": ("127.5K", "exact repeat", "原样重问"),
    "sf/7500@0/reask": ("7.5K", "changed question", "换问"),
    "sf/29300@30000/reask": ("29.3K", "changed question · reask", "换问 · reask"),
    "sf/cache/change_1": ("29.3K", "changed question · change_1", "换问 · change_1"),
    "sf/cache/change_2": ("29.3K", "changed question · change_2", "换问 · change_2"),
    "sf/128k/reask": ("127.5K", "changed question", "换问"),
    "sf/cache/follow_up": ("29.3K", "follow-up", "多轮追问"),
}


def read(path):
    return json.loads(path.read_bytes())


def rates(batches):
    """Each batch has its own wall clock, including for a single stream."""
    return dict(ttft_ms=batches[0]["median_ttft_s"] * 1000,
                e2e_tps=median(b["wall_tps"] for b in batches),
                decode_tps=median(b["sum_decode_tps"] for b in batches),
                completion_tokens=[[r["completion_tokens"] for r in b["requests"]] for b in batches])


def context(batch):
    r, = batch["requests"]
    data = dict(ttft_ms=1000 * r["ttft_s"], cached_tokens=r["cached_tokens"],
                prompt_tokens=r["prompt_tokens"])
    if r["cached_tokens"] == 0:
        data["prefill_tps"] = r["prompt_tokens"] / r["ttft_s"]
    return data


def resources(results, baseline, q8_baseline, direct_dir):
    raw = read(results / "blackwell-resources.json")
    capacity = read(baseline / "capacity.json")
    runs = {}
    suite_refs = (
        ("q8_portable", "tree", "mtp"),
        ("q8_c16", "c16", None),
        ("q8_long128", "tree128", None),
    )
    for suite, refs in zip(SUITES, suite_refs, strict=True):
        d_meta = read(direct_dir / f"{suite}.resources.json")
        d_health = d_meta["health"]
        if (d_meta["backend"] != "direct" or d_meta["tag"] != raw["tag"] or not d_health["loaded"]
                or d_health["max_context"] != 1048576 or d_health["kv_capacity_tokens"] != 1077248
                or d_health["max_running"] != 64 or d_meta["health_s"] <= 0
                or any("libcuda" in lib or "libnvidia" in lib for lib in d_meta["libs"])):
            raise ValueError(f"Unexpected Zero-CUDA Direct configuration for {suite}")
        d_samples = read(direct_dir / f"{suite}.samples.json")
        dr = {"health_s": d_meta["health_s"]}
        for i, key in enumerate(("rss_gib", "gpu_gib", "uma_delta_gib"), 1):
            peak = max(row[i] for row in d_samples["samples"])
            if d_samples["columns"][i] != key or peak <= 0 or d_meta["peaks"][key] != peak:
                raise ValueError(f"Invalid Zero-CUDA {suite} peak for {key}")
            dr["peak_" + key] = peak

        run = raw[suite]
        if (not run["loaded"] or run["max_context"] != 1048576 or run["kv_capacity_tokens"] != 1077248
                or run["max_running"] != 64 or run["health_s"] <= 0):
            raise ValueError(f"Unexpected server configuration for {suite}")
        samples = read(results / run["samples_file"])
        if len(samples["samples"]) != run["samples"]:
            raise ValueError(f"Missing samples for {suite}")
        bw = {"health_s": run["health_s"]}
        for i, key in enumerate(("rss_gib", "gpu_gib", "uma_delta_gib"), 1):
            peak = max(row[i] for row in samples["samples"])
            if samples["columns"][i] != key or peak <= 0 or run["peak_" + key] != peak:
                raise ValueError(f"Invalid {suite} peak for {key}")
            bw["peak_" + key] = peak
        runs[suite] = {"direct": dr, "blackwell": bw}
        for mode, ref in zip(PLATFORMS[2:], refs, strict=True):
            if not ref:
                continue
            ref_dir = q8_baseline if mode == "q8" else baseline
            log = read(ref_dir / f"{ref}.resources.json")
            after = log["after"]
            metrics = read(ref_dir / f"{ref}.json")["metrics_after"]
            if (log["tag"] != raw["tag"] or log["exit"] != 0 or after["kv_total_pages"] * 64 != 524288
                    or after["metal_allocated_bytes"] != metrics["metal_allocated_bytes"]):
                raise ValueError(f"Unexpected resource record for {ref}")
            runs[suite][mode] = dict(health_s=log["health_s"],
                                     peak_rss_gib=max(s["rss"] for s in log["samples"]) / 2**30,
                                     metal_gib=after["metal_allocated_bytes"] / 2**30)
            if suite == "portable" and mode != "q8":
                metrics = capacity["metrics"][log["mode"]]
                runs[suite][mode]["metal_1m_gib"] = metrics["metal_allocated_bytes"] / 2**30
    return runs


def speedups(row):
    """Only compare like metrics. Memory counters use different accounting."""
    for key in ("ttft_ms", "health_s", "e2e_tps", "decode_tps", "prefill_tps"):
        if key not in row.get("direct", {}):
            continue
        for mode in PLATFORMS[1:]:
            if key in row.get(mode, {}):
                bw, other = row["direct"][key], row[mode][key]
                row.setdefault("speedup", {}).setdefault(mode, {})[key] = (
                    bw / other if key.endswith("_tps") else other / bw)


def summarize(results, direct_dir=DIRECT):
    baseline = results / "m5_max_128g"
    q8_baseline = results / "m5_max_128g_q8"
    checks = validate(results, baseline, q8_baseline)
    direct_checks = {}
    for suite, tree in (("portable", "tree"), ("c16", "c16"), ("long128", "tree128")):
        d_batches = read_run(direct_dir / f"direct-{suite}.json", suite, "dflash2-tree")
        direct_checks[suite] = {
            "vs_cuda_8d73939": pair(d_batches, read_run(results / f"blackwell-{suite}.json", suite, "dflash2-tree")),
            "vs_q8": pair(d_batches, read_run(q8_baseline / f"q8_{suite}.json", suite, "dflash2-tree")),
            "vs_bf16": pair(d_batches, read_run(baseline / f"{tree}.json",
                                                "core" if tree == "tree" else suite, "dflash2-tree")),
        }
    checks["direct"] = direct_checks
    single, concurrent, long = {}, {}, {}
    mode_runs = (
        ("direct", direct_dir, ["direct-" + s for s in SUITES]),
        ("blackwell", results, ["blackwell-" + s for s in SUITES]),
        ("q8", q8_baseline, ["q8_" + s for s in SUITES]),
        ("tree", baseline, ["tree", "c16", "tree128"]),
        ("mtp", baseline, ["mtp"]),
    )
    for mode, source, runs in mode_runs:
        batches = {}
        for run in runs:
            batches.update(read(source / f"{run}.json")["batches"])
        for group in ("llm", "sf"):
            for c in (1, 2, 4, 8, 16):
                key = f"{group}/C{c}"
                if key in batches:
                    target = single if c == 1 else concurrent
                    target.setdefault(key, {})[mode] = rates([batches[key]])
        for name, count in (("story", 3), ("code", 2)):
            trials = [batches[f"sf/{name}/{i+1}"] for i in range(count)]
            if name == "code" and any(b["requests"][0]["finish_reason"] != "stop" for b in trials):
                raise ValueError("Code Rename did not reach natural EOS")
            single.setdefault(name, {})[mode] = rates(trials)
        for key in (*LONG, "sf/cache/cold"):
            if key in batches:
                data = context(batches[key])
                if key.endswith("/cold") and data["cached_tokens"] != 0:
                    raise ValueError(f"Unexpected cold cache hit for {key}")
                if not key.endswith("/cold") and 2 * data["cached_tokens"] < data["prompt_tokens"]:
                    raise ValueError(f"Missing warm prefix for {key}")
                long.setdefault(key, {})[mode] = data
    memory = resources(results, baseline, q8_baseline, direct_dir)
    for table in (single, concurrent, long, memory):
        for row in table.values():
            speedups(row)
    return dict(direct_commit="2dd15f5", blackwell_cuda_commit="8d73939", m5_q8_archive_commit="e0869b1",
                m5_bf16_archive_commit="a7a6226", tag="m5-1227-1448",
                validation=checks, single_stream=single, concurrent=concurrent,
                long_context=long, resources=memory)


def line(*items):
    return "| " + " | ".join(items) + " |"


def metric(label, row, key, *, decode=False, cache=False):
    """Parentheses are supplementary. Ratios refer to the leading quantity."""
    lower = key in ("ttft_ms", "health_s")
    best = (min if lower else max)(row[p][key] for p in TABLE_PLATFORMS if p in row)
    cells = []
    for p in TABLE_PLATFORMS:
        if p not in row:
            cells.append("—")
            continue
        item = row[p]
        value = item[key]
        text = f"{value:,.2f}"
        if value == best:
            text = f"**{text}**"
        if decode:
            text += f" ({item['decode_tps']:,.2f})"
        if cache:
            if "prefill_tps" in item:
                text += f" ({item['prefill_tps']:,.2f})"
            text += f" · {item['cached_tokens']:,}/{item['prompt_tokens']:,}"
        cells.append(text)
    factors = [f"{row['speedup'][p][key]:.2f}×" if p in row else "—" for p in TABLE_PLATFORMS[1:]]
    return line(label, *cells, " / ".join(factors))


def tables(summary, zh=False):
    def header(title):
        speed = ("Zero-CUDA 加速比（相对 CUDA / M5 8-bit / BF16）" if zh
                 else "Zero-CUDA Speedup (vs CUDA / vs M5 8-bit / vs BF16)")
        return [line(title, "RTX Spark Zero-CUDA", "RTX Spark CUDA (8d73939)",
                     "M5 Max MLX-8bit (DFlash2)", "M5 Max BF16 LL12 (DFlash2)", speed),
                line("---", *["---:"] * 5)]

    time = "首字延迟，毫秒" if zh else "TTFT, ms"
    rate = "端到端（解码），tok/s" if zh else "E2E (decode), tok/s"
    rows = header("单流 · 输出词元数" if zh else "Single stream · output tokens")
    for name, lang in (("llm/C1", "中文" if zh else "Chinese"), ("sf/C1", "英文" if zh else "English")):
        row = summary["single_stream"][name]
        tokens = row["blackwell"]["completion_tokens"][0][0]
        label = f"`{name}` {lang} {tokens} · "
        rows.append(metric(label + time, row, "ttft_ms"))
        rows.append(metric(label + rate, row, "e2e_tps", decode=True))
    for name, title in (("story", "故事" if zh else "Story"), ("code", "代码重命名" if zh else "Code Rename")):
        row = summary["single_stream"][name]
        lengths = {n for p in TABLE_PLATFORMS for trial in row[p]["completion_tokens"] for n in trial}
        if len(lengths) != 1:
            raise ValueError("Different output lengths require separate table labels")
        label = f"{title} · {lengths.pop()}"
        if name == "code":
            label += "（自然结束）" if zh else " (EOS)"
        rows.append(metric(label + (" · 首次" if zh else " · first ") + time, row, "ttft_ms"))
        rows.append(metric(label + (" · 端到端，" if zh else " · E2E, ") + "tok/s", row, "e2e_tps"))
        rows.append(metric(label + (" · 解码，" if zh else " · decode, ") + "tok/s", row, "decode_tps"))
    yield "\n".join(rows)

    rows = header("并发 · 整批端到端（Σ 解码）与首字延迟中位数" if zh
                  else "Concurrent · batch E2E (Σ decode) and median TTFT")
    for name, row in summary["concurrent"].items():
        lang = ("中文" if zh else "Chinese") if name.startswith("llm") else ("混合" if zh else "Mixed")
        label = f"`{name}` {lang} · "
        rows.append(metric(label + ("端到端（Σ），" if zh else "E2E (Σ), ") + "tok/s", row, "e2e_tps", decode=True))
        rows.append(metric(f"`{name}` · {time}", row, "ttft_ms"))
    yield "\n".join(rows)

    rows = header("长上下文 · 首字延迟，毫秒（冷读预填充，tok/s）· 命中/输入" if zh
                  else "Long context · TTFT, ms (cold prefill, tok/s) · cached/prompt")
    for name, (size, en, cn) in LONG.items():
        label = f"{size} · {cn if zh else en}"
        if name.endswith(("30000/reask", "change_1", "change_2")):
            text, key = label.rsplit(" · ", 1)
            label = f"{text} · `{key}`"
        rows.append(metric(label, summary["long_context"][name], "ttft_ms", cache=True))
    yield "\n".join(rows)

    rows = header("启动与内存" if zh else "Startup and memory")
    runs = summary["resources"]
    for suite in SUITES:
        label = f"`{suite}` · " + ("启动至 `/health` 200，秒" if zh else "launch to `/health` 200, s")
        rows.append(metric(label, runs[suite], "health_s"))
    for key, en, cn in (("peak_rss_gib", "Peak RSS", "RSS 峰值"),
                        ("peak_gpu_gib", "Peak GPU", "GPU 显存峰值"),
                        ("peak_uma_delta_gib", "Peak UMA increase", "统一内存增量峰值"),
                        ("metal_gib", "Metal buffers · 512K KV", "Metal 缓冲区 · 512K KV"),
                        ("metal_1m_gib", "Metal buffers · 1M KV", "Metal 缓冲区 · 1M KV")):
        cells = []
        for p in TABLE_PLATFORMS:
            values = [runs[s].get(p, {}).get(key) for s in SUITES]
            if key == "metal_1m_gib":
                values = values[:1]
            cells.append(" / ".join(f"{v:.2f}" if v is not None else "—" for v in values) if any(values) else "—")
        rows.append(line((cn + "，" if zh else en + ", ") + "GiB", *cells, "—"))
    yield "\n".join(rows)


def render(path, summary):
    """Replace only the four tables with the cross-device column headings."""
    blocks = iter(tables(summary, path.name == "README.zh-CN.md"))
    pattern = r"^\| [^\n|]+ \| RTX Spark (?:Zero-CUDA|NVFP4 \(DFlash2\)) \|.*(?:\n\|.*)+"
    updated, count = re.subn(pattern, lambda _: next(blocks), path.read_text(), flags=re.M)
    if count != 4:
        raise ValueError(f"Expected four cross-device tables in {path.name}")
    return updated


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true", help="Update the JSON and tables instead of checking them")
    args = cli.parse_args()
    summary = summarize(RESULTS)
    output = {RESULTS / "summary_vs_m5_max_128g.json":
              json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n"}
    # The READMEs now use the four-way comparison in round3_report.py.
    archive = RESULTS / "BENCHMARK_VS_M5_MAX_128G.md"
    output[archive] = render(archive, summary)
    for path, text in output.items():
        if args.write:
            path.write_text(text)
        elif path.read_text() != text:
            raise ValueError(f"Stale {path.name}. Regenerate with --write")
    print(json.dumps(summary["validation"], indent=2))


if __name__ == "__main__":
    main()
