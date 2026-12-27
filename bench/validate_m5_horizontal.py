"""Check archived paired_m5.py runs without rebuilding the host-specific core corpus."""

import hashlib
import json
import math
import statistics
from pathlib import Path

# paired_m5.py plan --smoke --tag smoke01 at a7a6226
SMOKE_PLAN = "f1a70039f71bfc66f6a59583eb03f10f137b283fb088db69f523a1cd61ac88e3"


def digest(value):
    data = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()


def read_run(path, suite, strategy):
    run = json.loads(path.read_bytes())
    smoke = suite == "smoke"
    if (run["version"] != 1 or run["smoke"] != smoke or run["strategy"] != strategy
            or run["suite"] != ("core" if smoke else suite)
            or run["tag"] != ("smoke01" if smoke else "m5-1227-1448")):
        raise ValueError(f"{path.name} has unexpected run metadata")
    batches = run["batches"]
    plan = [[name, [r["request_sha256"] for r in b["requests"]]] for name, b in batches.items()]
    if digest(plan) != run["plan_sha256"]:
        raise ValueError(f"{path.name} plan hash mismatch")
    if smoke and run["plan_sha256"] != SMOKE_PLAN:
        raise ValueError("Unexpected smoke request")
    for name, batch in batches.items():
        rows = batch["requests"]
        for i, r in enumerate(rows):
            if (not 0 <= r["cached_tokens"] <= r["prompt_tokens"] or r["prompt_tokens"] <= 0
                    or r["completion_tokens"] <= 0 or r["finish_reason"] not in ("stop", "length")
                    or not 0 < r["ttft_s"] <= r["e2e_s"] <= batch["wall_s"]
                    or not 0 < r["decode_tps"] < math.inf or not any(r["output"].values())
                    or digest(r["output"]) != r["output_sha256"]):
                raise ValueError(f"{path.name} invalid {name}[{i}]")
        tokens = sum(r["completion_tokens"] for r in rows)
        if (not rows or not 0 < batch["wall_s"] < math.inf
                or not math.isclose(batch["wall_tps"], tokens / batch["wall_s"])
                or not math.isclose(batch["sum_decode_tps"], sum(r["decode_tps"] for r in rows))
                or batch["median_ttft_s"] != statistics.median(r["ttft_s"] for r in rows)):
            raise ValueError(f"{path.name} invalid batch statistics for {name}")
    return batches


def pair(batches, reference):
    matches = 0
    count = 0
    if list(batches) != list(reference)[:len(batches)]:
        raise ValueError("Mismatched batch names or order")
    for name, batch in batches.items():
        rows, base = batch["requests"], reference[name]["requests"]
        for i, (r, ref) in enumerate(zip(rows, base, strict=True)):
            for key in ("request_sha256", "messages_sha256", "prompt_tokens"):
                if r[key] != ref[key]:
                    raise ValueError(f"{name}[{i}] {key} mismatch")
            # Only warmup and Code Rename permit natural EOS.
            if name == "warmup" or name.startswith("sf/code/"):
                if r["completion_tokens"] > (8 if name == "warmup" else 900):
                    raise ValueError(f"{name} exceeded completion limit")
            elif r["completion_tokens"] != ref["completion_tokens"]:
                raise ValueError(f"{name}[{i}] forced completion length mismatch")
            matches += r["output_sha256"] == ref["output_sha256"]
            count += 1
    return dict(request_sha256_matches=count, prompt_tokens_matches=count, exact_output_matches=matches)


def check_comparison(path, batches, reference, counts):
    comparison = json.loads(path.read_bytes())
    if (comparison["errors"] != [] or comparison["total_requests"] != counts["request_sha256_matches"]
            or comparison["exact_output_matches"] != counts["exact_output_matches"]
            or list(comparison["batches"]) != list(batches)):
        raise ValueError(f"Invalid {path.name}, errors={comparison['errors']}")
    for name, batch in batches.items():
        row = comparison["batches"][name]
        base = reference[name]
        if (not row["comparable"] or row["wall_speedup"] != batch["wall_tps"] / base["wall_tps"]
                or row["decode_speedup"] != batch["sum_decode_tps"] / base["sum_decode_tps"]
                or row["ttft_speedup"] != base["median_ttft_s"] / batch["median_ttft_s"]):
            raise ValueError(f"Invalid comparison for {name}")
    return comparison["errors"]


def validate(results: Path, baseline: Path, q8_baseline: Path | None = None) -> dict:
    """Validate smoke, all BF16 and MLX-8bit pairings, and full-suite comparisons."""
    try:
        q8_dir = q8_baseline or (results / "m5_max_128g_q8")
        probe = read_run(results / "blackwell-smoke.json", "smoke", None)["smoke"]["requests"][0]
        if probe["completion_tokens"] != 16 or probe["output"]["reasoning_content"]:
            raise ValueError("Unexpected smoke response")
        checks = {"smoke": dict(batches=1, requests=1, completion_tokens=probe["completion_tokens"])}
        for suite, size, count, refs, q8_ref in (
            ("portable", 23, 45, ("mtp", "tree"), "q8_portable"),
            ("c16", 2, 32, ("c16",), "q8_c16"),
            ("long128", 3, 3, ("tree128",), "q8_long128"),
        ):
            batches = read_run(results / f"blackwell-{suite}.json", suite, "dflash2-tree")
            if len(batches) != size or sum(len(b["requests"]) for b in batches.values()) != count:
                raise ValueError(f"Incomplete {suite} run")
            checks[suite] = check = dict(batches=size, requests=count)
            for ref in refs:
                source = "core" if suite == "portable" else suite
                strategy = "mtp" if ref == "mtp" else "dflash2-tree"
                reference = read_run(baseline / f"{ref}.json", source, strategy)
                # The last four core batches use Python source files from the M5 host.
                if len(reference) != (27 if source == "core" else size):
                    raise ValueError(f"Incomplete {ref} reference")
                check[f"vs_{ref}"] = counts = pair(batches, reference)
                if suite != "portable":
                    path = results / f"compare-{suite}.json"
                    check["errors"] = check_comparison(path, batches, reference, counts)

            q8_batches = read_run(q8_dir / f"{q8_ref}.json", suite, "dflash2-tree")
            if len(q8_batches) != size:
                raise ValueError(f"Incomplete {q8_ref} reference")
            check[f"vs_{q8_ref}"] = q8_counts = pair(batches, q8_batches)
            q8_cmp = results / f"compare-q8-{suite}.json"
            check["q8_errors"] = check_comparison(q8_cmp, batches, q8_batches, q8_counts)
        return checks
    except (KeyError, IndexError, TypeError, OSError) as exc:
        raise ValueError(f"Missing or malformed benchmark data ({exc})") from exc
