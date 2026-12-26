#!/usr/bin/env python3
"""Summarize paired real-state draft checks from superfast-profile-recall."""
import argparse
import json
import math
from pathlib import Path


def metrics(rows):
    count = len(rows)
    top1, hits, exact, errors, full_errors = zip(*rows)
    return {
        "rows": count,
        "screen_top1_matches": sum(top1),
        "screen_top16_hits": sum(hits),
        "screen_top16_recall": round(sum(hits) / (16 * count), 8),
        "screen_mean_abs_normalizer_error": sum(errors) / count,
        "screen_max_abs_normalizer_error": max(errors),
        "full_top16_rank_matches": sum(exact),
        "full_max_abs_logprob_error": max(full_errors),
    }


def summarize(lines):
    fixtures = {}
    samples = {}
    name = None
    for line in lines:
        cols = line.strip().split("\t")
        if cols[0] == "FIXTURE":
            _, name, tokens = cols
            fixtures[name] = {"prompt_tokens": int(tokens)}
            samples[name] = []
        elif cols[0] == "RECALL":
            _, n, pos, win, hits, exact, error, full_error = cols
            row = int(win), int(hits), int(exact), float(error), float(full_error)
            if name is None or int(n) % 8 or int(pos) != len(samples[name]) % 7:
                raise ValueError("Unexpected draft position or missing fixture")
            if (row[0] not in (0, 1) or not 0 <= row[1] <= 16 or not 0 <= row[2] <= 16
                    or not all(math.isfinite(x) and x >= 0 for x in row[3:])):
                raise ValueError("Invalid draft comparison")
            samples[name].append(row)

    if not fixtures or any(not rows or len(rows) % 7 for rows in samples.values()):
        raise ValueError("Require at least one complete sampled block per fixture")
    for name, rows in samples.items():
        fixtures[name].update(metrics(rows))
    total = metrics([row for rows in samples.values() for row in rows])
    return {
        "vocabulary": 248320,
        "sample": "Every eighth DFlash2 invocation, all seven positions, screened planner, graphs off",
        "reference": "Full GPU Q8_0 logits, CPU sort with lower ID first on ties and FP64 log-sum-exp",
        "normalizer_error": "Absolute difference in screened winner log probability, including rescore rounding",
        "fixtures": fixtures,
        "total": total,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args()
    data = summarize(args.log.read_text().splitlines())
    args.output.write_text(json.dumps(data, indent=2) + "\n")
    total = data["total"]
    print(json.dumps(total, indent=2))
    if total["full_top16_rank_matches"] != 16 * total["rows"] or total["full_max_abs_logprob_error"] >= 1e-3:
        raise SystemExit("Full head failed accuracy check")
