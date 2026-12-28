#!/usr/bin/env python3
"""Paired HTTP/SSE measurements on one idle GPU, one model process at a time.

From the repository root, source scripts/env_cuda.sh and run
python3 -B bench/bench_1m_vs_basalt.py
Use --run basalt, --run superfast and --run report for separate sessions.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import http.client
import json
import os
from pathlib import Path
import shlex
import signal
import socket
import statistics
import subprocess
import threading
import time

import bench_compare as http_bench

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ALIAS = "qwen4-35b-a3b"
CONTEXT = 1_048_576
CLIENTS = (1, 2, 4, 8, 16, 32, 64)
PROMPTS = json.loads((HERE / "prompts_1m.json").read_text())
COLD = {"story": 256, "short_chat": 256, "rename": 900, "refactor": 512, "python": 256,
        "long_code": 768, "structured_json_sql": 640, "reasoning": 768}
# Fixed character budgets calibrated once against Qwen4 BPE. Neither engine
# gets to generate the other one's prompts, including the follow-up transcript.
DOCUMENTS = {"512": (512, 3.97), "7.5k": (7500, 4.395), "29.3k": (29300, 4.4137),
             "32k": (32768, 4.416)}
MODES = ("basalt_multi", "basalt_default", "superfast")
THINK_OFF = {"chat_template_kwargs": {"enable_thinking": False}}


def user(text):
    return {"role": "user", "content": text}


def serial_cases():
    for name, limit in COLD.items():
        yield name, [user(PROMPTS[name])], limit, True
        if name in ("story", "rename"):
            yield name + "_repeat", [user(PROMPTS[name])], limit, False
    for label, (target, factor) in DOCUMENTS.items():
        doc = http_bench.build_prompt_for_target_tokens(
            target, chars_per_token=factor, cold_nonce=str(target), tail_question="").rstrip() + "\n\n"
        initial = [user(doc + PROMPTS["question"])]
        yield label + "_cold", initial, 32, True
        yield label + "_repeat", initial, 32, False
        if target >= 7500:
            yield label + "_changed", [user(doc + PROMPTS["changed"])], 32, False
            transcript = initial + [{"role": "assistant", "content": PROMPTS["assistant"]},
                                    user(PROMPTS["follow_up"])]
            yield label + "_follow", transcript, 32, False


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def request(base, messages, limit, reasoning=False):
    body = dict(model=ALIAS, messages=messages, max_tokens=limit, temperature=0.0, stream=True,
                stream_options={"include_usage": True}, reasoning_effort="high" if reasoning else "none")
    if not reasoning:
        body.update(THINK_OFF)
    res = http_bench.stream_chat_completion(base, ALIAS, messages, max_tokens=limit,
        reasoning_effort=None, extra_body=body, strict_usage=True, timeout=900)
    if not res.ok or res.decode_ms <= 0 or not (1 < res.completion_tokens <= limit):
        raise RuntimeError(res.error or f"Insufficient decode data for {digest(body)}")
    return dict(request_sha256=digest(body), output_sha256=digest([res.reasoning_content, res.content]),
                prompt_tokens=res.prompt_tokens, cached_tokens=res.cached_tokens,
                completion_tokens=res.completion_tokens, finish_reason=res.finish_reason,
                ttft_ms=res.ttft_ms, total_ms=res.total_ms, decode_ms=res.decode_ms,
                prefill_tps=res.prefill_tok_s, e2e_tps=res.e2e_tok_s, decode_tps=res.decode_tok_s,
                steps=(res.server_timings or {}).get("decode_steps"))


def batch(base, count):
    prompts = PROMPTS["batch"]
    barrier = threading.Barrier(count + 1, timeout=60)

    def one(i):
        # Unique prefixes keep repeated topics from reusing earlier C levels.
        messages = [user(f"[Request {count}.{i}] " + prompts[i % len(prompts)])]
        barrier.wait()
        return request(base, messages, 256)

    with ThreadPoolExecutor(max_workers=count) as pool:
        pending = [pool.submit(one, i) for i in range(count)]
        started = time.perf_counter()
        barrier.wait()
        rows = [f.result() for f in pending]
        elapsed = time.perf_counter() - started
    total = sum(r["completion_tokens"] for r in rows)
    return dict(wall_tps=total / elapsed, sum_tps=sum(r["decode_tps"] for r in rows),
                sum_e2e_tps=sum(r["e2e_tps"] for r in rows), wall_s=elapsed,
                completion_tokens=total, requests=rows)


def write_json(path, data):
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temp.replace(path)


def measure(base, data, output):
    request(base, [user("Write one sentence about the ocean.")], 8)
    data.update(single={}, batch={})
    cases = () if data["name"] == "basalt_default" else serial_cases()
    for name, messages, limit, cold in cases:
        row = data["single"][name] = request(base, messages, limit, name == "reasoning")
        print(f"{name:22} {row['cached_tokens']:5}/{row['prompt_tokens']} cached, "
              f"{row['ttft_ms']:.2f} ms, {row['e2e_tps']:.2f} E2E, {row['decode_tps']:.2f} decode",
              flush=True)
        if cold and row["cached_tokens"]:
            raise RuntimeError(f"Unexpected cached prefix on {name}")
        write_json(output, data)
    for c in CLIENTS:
        row = data["batch"][str(c)] = batch(base, c)
        print(f"C={c} {row['completion_tokens']} tokens, {row['wall_tps']:.2f} wall, "
              f"{row['sum_e2e_tps']:.2f} sum E2E", flush=True)
        write_json(output, data)
    if data["name"] == "basalt_default":
        return
    checks = http_bench.run_accuracy_suite(base, ALIAS, 4.37,
        fixed_needle_prompt=http_bench.build_needle_prompt(16700, chars_per_token=4.37),
        extra_body=THINK_OFF)
    data["accuracy"] = [{key: r[key] for key in ("check", "passed", "prompt_tokens", "completion_tokens")}
                        for r in checks]
    print(f"Accuracy {sum(r['passed'] for r in checks)}/{len(checks)}", flush=True)
    for row in checks:
        if not row["passed"]:
            print(f"{row['check']} failed: {row['detail']}", flush=True)


def server_command(mode, model, port, slots):
    sf = mode == "superfast"
    binary = os.environ.get("SF_BIN" if sf else "BASALT_BIN",
                            str(ROOT / ("bin/superfast" if sf else "../basalt/bin/basalt")))
    cmd = [binary, "serve"] + (["--model"] if sf else []) + [
        str(model), "--alias", ALIAS, "--host", "127.0.0.1", "--port", str(port), "--kv", "int8",
        "--max-context", str(CONTEXT), "--max-running", str(slots), "--vram-reserve-mib", "24576",
        "--fit-max-tokens"]
    if sf:
        cmd += ["--kv-pool-tokens", str(CONTEXT), "--drafter", "hybrid", "--spec", "12",
                "--spec-chain", "31", "--no-two-block-df"]
    else:
        cmd += ["--drafter", "dflash2", "--spec", "8", "--ple-io", "ram", "--image-remote-only",
                "--totals-file", "off"]
    return cmd


def verify_server(server, mode, slots):
    ready, health = http_bench.check_server_health(server.base_url)
    service = "superfast" if mode == "superfast" else "basalt"
    if not ready or health.get("service") != service or health.get("model") != ALIAS:
        raise RuntimeError("Unexpected server at benchmark port")
    if health["max_context"] != CONTEXT:
        raise RuntimeError("Server did not grant 1M context")
    host, port, _ = http_bench.parse_base_url(server.base_url)
    conn = http.client.HTTPConnection(host, port, timeout=10)
    try:
        conn.request("GET", "/metrics")
        metrics = json.loads(conn.getresponse().read())
    finally:
        conn.close()
    if service == "superfast":
        for field in ("kv_capacity_tokens", "kv_pages_total"):
            if not health.get(field) or health[field] != metrics.get(field, metrics.get("engine", {}).get(field)):
                raise RuntimeError(f"Missing or inconsistent {field}")
        if health["kv_capacity_tokens"] < CONTEXT or health["kv_pages_total"] * 64 < CONTEXT:
            raise RuntimeError("Physical KV pool is smaller than 1M")
        granted = health["max_running"]
    else:
        granted = metrics["engine"].get("batch_slots_granted") or server.startup_slots()
    if granted != slots:
        raise RuntimeError(f"Server granted {granted} of {slots} requested slots")
    return {k: health[k] for k in ("service", "loaded", "max_context", "kv_capacity_tokens",
                                  "kv_pages_total") if k in health}


def repeat_latency(base, data):
    """Measure TTFT dispersion separately from the one-shot throughput suite."""
    data["cases"] = {}
    for name, messages, _, _ in serial_cases():
        if name not in ("story", "29.3k_cold"):
            continue
        prime = request(base, messages, 8)
        rows = [request(base, messages, 8) for _ in range(20)]
        for row in rows:
            if row["request_sha256"] != prime["request_sha256"]:
                raise RuntimeError("Changed repetition request")
            if data["name"] == "superfast" and row["cached_tokens"] != prime["prompt_tokens"]:
                raise RuntimeError("Missing full-prompt checkpoint")
        samples = sorted(row["ttft_ms"] for row in rows)
        label = name.removesuffix("_cold")
        data["cases"][label] = dict(prime=prime, requests=rows, median_ms=statistics.median(samples),
                                     p95_ms=samples[18], max_ms=samples[-1])
        print(f"{label} repeat median {statistics.median(samples):.2f} ms, p95 {samples[18]:.2f} ms", flush=True)
    return data


def run_server(mode, args, slots, *, repeats=False):
    subprocess.run([str(ROOT / "scripts/gpu_guard.sh"), "check"], check=True)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    cmd = server_command(mode, args.model, port, slots)
    base = f"http://127.0.0.1:{port}"
    server = http_bench.ManagedServer(shlex.join(cmd), base, startup_timeout_s=300)
    output = args.out / (mode + ".json")
    print(f"Launching {mode} with {slots} slots", flush=True)
    try:
        server.__enter__()
        health = verify_server(server, mode, slots)
        data = dict(name=mode, model=args.model.name, slots=slots, health=health,
                    ready_s=server.load_time_s, flags=cmd[cmd.index("--kv"):])
        print(f"Ready in {server.load_time_s:.3f} s, {health}", flush=True)
        if repeats:
            return repeat_latency(base, data)
        measure(base, data, output)
        data.update(peak_rss_gib=server.peak_rss_gib, peak_gpu_gib=server.peak_gpu_gib,
                    peak_uma_delta_gib=server.uma_delta_gib,
                    peak_gib=max(server.peak_rss_gib, server.peak_gpu_gib, server.uma_delta_gib))
        write_json(output, data)
    finally:
        if server.proc is not None:
            server.stop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", choices=("all", "basalt", *MODES, "report", "repeats"), default="all")
    parser.add_argument("--out", type=Path, default=HERE / "results" / "paired_1m")
    parser.add_argument("--model", type=Path, default=os.environ.get("SF_MODEL"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.run != "report" and (not args.model or not args.model.is_file()):
        parser.error("Set SF_MODEL or pass --model pointing at the NVFP4 pack with DFlash2")
    if args.run in ("all", "basalt", "basalt_multi", "basalt_default", "repeats"):
        binary = Path(os.environ.get("BASALT_BIN", ROOT / "../basalt/bin/basalt"))
        for lib in binary.resolve().parents[1].glob(".venv/lib/python*/site-packages/nvidia/cu13/lib"):
            os.environ["LD_LIBRARY_PATH"] = os.pathsep.join([str(lib), os.environ.get("LD_LIBRARY_PATH", "")])
            break
    if args.run == "repeats":
        runs = {mode: run_server(mode, args, 64, repeats=True) for mode in ("basalt_multi", "superfast")}
        for label, case in runs["superfast"]["cases"].items():
            if case["prime"]["request_sha256"] != runs["basalt_multi"]["cases"][label]["prime"]["request_sha256"]:
                raise RuntimeError("Unpaired repeated prompts")
        write_json(args.out / "repeats.json", runs)
        return
    if args.run in ("all", "basalt", "basalt_multi"):
        try:
            run_server("basalt_multi", args, 64)
        except (RuntimeError, TimeoutError) as exc:
            print(f"Basalt 64-slot run failed, retrying 32 slots. {exc}", flush=True)
            run_server("basalt_multi", args, 32)
    if args.run in ("all", "basalt", "basalt_default"):
        run_server("basalt_default", args, 1)
    if args.run in ("all", "superfast"):
        run_server("superfast", args, 64)
    if args.run in ("all", "report"):
        from report_1m import render
        render(args.out, MODES, COLD, CLIENTS, [name for name, *_ in serial_cases()], CONTEXT)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    main()
