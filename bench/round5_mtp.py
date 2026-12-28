#!/usr/bin/env python3
"""Measure native MTP and its incremental value as one extra hybrid root candidate."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from statistics import geometric_mean, mean, median
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "build/codex_collab/r5/mtp"
PAIR = ("hybrid", "hybrid_mtp", "hybrid_mtp", "hybrid")
DIAGNOSTICS = ("mtp", "mtp_short", "mtp_full", "mtp_one", "hybrid", "hybrid_mtp")


def run(binary, args, mode, label, trace):
    subprocess.run([ROOT / "scripts/gpu_guard.sh", "check"], check=True)
    raw = WORK / (label + ".json")
    log = WORK / (label + ".log")
    env = os.environ.copy()
    for k in ("SF_HYBRID_MTP", "SF_MTP_DEPTH", "SF_STEP_TRACE", "SF_DRAFT_VOCAB",
              "SF_ADAPTIVE_VOCAB", "SF_EXACT_DRAFT_HEAD", "SF_DFLASH_FULL_HEAD",
              "SF_DRAFT_VOCAB_FILE"):
        env.pop(k, None)
    env["SF_TRACE_TOKEN_IDS"] = "1"
    if trace:
        env["SF_STEP_TRACE"] = "1"
    if mode == "hybrid_mtp":
        env["SF_HYBRID_MTP"] = "1"
    if mode == "mtp_one":
        env["SF_MTP_DEPTH"] = "1"
    window = {"mtp_short": 16, "mtp_full": 0}.get(mode, 32768)
    drafter = "mtp" if mode.startswith("mtp") else "hybrid"
    cmd = [binary, *args, "--drafter", drafter, "--mtp-window", str(window), "--json-out", raw]
    libs = set()
    with log.open("w") as fh, subprocess.Popen(cmd, stdout=fh, stderr=fh, cwd=ROOT, env=env) as child:
        deadline = time.monotonic() + 240
        try:
            while child.poll() is None:
                if time.monotonic() > deadline:
                    raise TimeoutError(mode)
                try:
                    mapped = Path(f"/proc/{child.pid}/maps").read_text()
                except (ProcessLookupError, FileNotFoundError):
                    break
                libs.update(line.split("/")[-1] for line in mapped.splitlines() if ".so" in line)
                time.sleep(0.2)
            if child.wait() != 0:
                raise RuntimeError(f"{mode} failed. Inspect {log}")
        finally:
            if child.poll() is None:
                child.kill()
    if not libs or any(s.startswith(("libcuda", "libnvidia")) for s in libs):
        raise RuntimeError(f"Unexpected library mappings {libs}")
    rows = json.loads(raw.read_bytes())["single_stream_decode"]
    lines = log.read_text().splitlines()
    ids = [line.split()[2:] for line in lines if line.startswith("[sf-ids] ")]
    if len(ids) != 5 or len(rows) != len(ids):
        raise RuntimeError("Incomplete decode fixtures")
    for row, tokens in zip(rows, ids, strict=True):
        if not row["ok"] or row["completion_tokens"] != len(tokens):
            raise RuntimeError(row["category"])
        row["ids_sha256"] = hashlib.sha256(" ".join(tokens).encode()).hexdigest()
        row["e2e_tok_s"] = 1000 * len(tokens) / (row["ttft_ms"] + row["decode_ms"])
    proposed = sum(r["mtp_proposed"] for r in rows)
    hits = sum(r["mtp_accepted"] for r in rows)
    if (mode == "hybrid") != (proposed == 0) or (drafter == "mtp" and not hits):
        raise RuntimeError(f"Unexpected MTP counters {mode}, {hits} / {proposed}")
    if drafter == "mtp" and any(r["dflash2_accepted"] for r in rows):
        raise RuntimeError("Standalone MTP used DFlash2")
    summary = dict(mode=mode, mtp_window=window, trace=trace, libraries=sorted(libs),
                   steps=sum(r["decode_steps"] for r in rows), proposed=proposed, accepted=hits,
                   geomean_e2e_tok_s=geometric_mean(r["e2e_tok_s"] for r in rows),
                   decode_tok_s=1000*sum(r["completion_tokens"]-1 for r in rows)/sum(r["decode_ms"] for r in rows),
                   rows=rows)
    if trace:
        drafts = [float(s.split()[5]) for s in lines if s.startswith("[sf-step] ")]
        if len(drafts) != summary["steps"]:
            raise RuntimeError("Incomplete step trace")
        summary.update(mean_draft_ms=mean(drafts), median_draft_ms=median(drafts))
    print(mode, trace, summary["steps"], hits, proposed, round(summary["geomean_e2e_tok_s"], 2),
          round(summary["decode_tok_s"], 2), round(summary.get("median_draft_ms", 0), 3), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=ROOT / "bin/superfast-bench")
    parser.add_argument("--scale", type=float, default=.10)
    parser.add_argument("--out", type=Path, default=WORK / "report.json")
    opt = parser.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    binary = opt.binary.resolve()
    args = ["--suites", "decode", "--decode-scale", str(opt.scale), "--max-running", "4",
            "--max-context", "32768", "--kv-pool-tokens", "65536", "--spec", "20",
            "--spec-chain", "31", "--no-two-block-df"]
    report = dict(binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(), args=args)
    all_runs = []
    for i, mode in enumerate(PAIR + DIAGNOSTICS):
        result = run(binary, args, mode, f"r5_mtp_{i}", i >= len(PAIR))
        for prev, curr in zip(all_runs[0]["rows"] if all_runs else result["rows"], result["rows"], strict=True):
            if any(prev[k] != curr[k] for k in ("category", "prompt_tokens", "ids_sha256", "finish_reason")):
                raise RuntimeError(f"Output mismatch {mode}/{curr['category']}")
        all_runs.append(result)
    if hashlib.sha256(binary.read_bytes()).hexdigest() != report["binary_sha256"]:
        raise RuntimeError("Binary changed during measurements")
    pair = all_runs[:len(PAIR)]
    def geomean(a, b):
        return geometric_mean(mean([x["e2e_tok_s"], y["e2e_tok_s"]])
                              for x, y in zip(pair[a]["rows"], pair[b]["rows"], strict=True))
    report.update(untraced_pair=pair, traced_diagnostics=all_runs[len(PAIR):],
                  hybrid_e2e=geomean(0, 3), hybrid_mtp_e2e=geomean(1, 2))
    opt.out.parent.mkdir(parents=True, exist_ok=True)
    opt.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
