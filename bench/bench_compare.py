#!/usr/bin/env python3
"""superfast-blackwell/bench/bench_compare.py

Reproducible, zero-dependency Head-to-Head Benchmark & Deterministic Accuracy Harness
for `superfast-blackwell` vs `Basalt v0.10.0` on NVIDIA RTX Spark N1X (sm_121a, 120 GiB UMA).

Supports:
  1. Live OpenAI-compatible HTTP server (`--mode http`, default `http://127.0.0.1:8000`, model `qwen4-35b-a3b`)
  2. Managed server lifecycle (`--mode managed-http --server-cmd ...`), timing process launch through loaded health
     and peak process-tree RSS / GPU VRAM while enforcing single-33GiB-model UMA mutual exclusion
  3. Bare-metal CLI runner (`--mode cli --cli-cmd ...`, e.g., `./bin/superfast-bench`)
  4. Sequential head-to-head comparison (`--mode diff --diff-a baseline.json --diff-b candidate.json`)
  5. Ephemeral zero-GPU self-test (`--self-test`) verifying every benchmark suite & accuracy validator

Suites (`--suites all` or comma-separated `load,prefill,decode,concurrent,accuracy`):
  (a) Server ready time (s) & peak RAM/VRAM (GiB)
  (b) Prefill tok/s & TTFT across 512, 4096, 16384, 32768 tokens (cold & prefix-cached)
  (c) Single-stream HTTP end-to-end and decode tok/s across 5 categories:
      - short_chat
      - long_code
      - structured_json_sql
      - reasoning (`reasoning_effort="high"`)
      - long_ctx_12k_decode (~12K context decode)
  (d) Concurrent multi-stream aggregate decode tok/s (`C = 1, 4, 8, 16, 32`)
  (e) Deterministic accuracy checks (`temperature=0`: arithmetic, coding, logic, 16K needle-in-a-haystack)
"""
from __future__ import annotations

import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
import dataclasses
from dataclasses import asdict, dataclass, field
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
import re
import shlex
import signal
import socket
import statistics
import subprocess
import sys
import threading
import time
from typing import Any, Callable
import urllib.parse
import hashlib
import tempfile


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_BASELINE_JSON = os.path.join(SCRIPT_DIR, "basalt_baseline.json")


def report_command(command: str) -> str:
    """Keep benchmark options shareable without copying absolute paths or API keys."""
    args = shlex.split(command)
    for i, arg in enumerate(args):
        if i and args[i - 1] == "--api-key":
            args[i] = "[redacted]"
        elif arg.startswith("--api-key="):
            args[i] = "--api-key=[redacted]"
        elif os.path.isabs(arg):
            args[i] = os.path.basename(arg)
        elif arg.startswith("--") and "=/" in arg:
            flag, value = arg.split("=", 1)
            args[i] = flag + "=" + os.path.basename(value)
    return shlex.join(args)


def utc_timestamp() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


# ---------------------------------------------------------------------------
# System / Unified Memory & GPU Process Telemetry
# ---------------------------------------------------------------------------

def read_mem_available_gib() -> float:
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    kib = float(line.split()[1])
                    return kib / (1024.0 * 1024.0)
    except OSError:
        pass
    return 0.0


def read_mem_used_gib() -> float:
    total_kib = 0.0
    avail_kib = 0.0
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    total_kib = float(line.split()[1])
                elif line.startswith("MemAvailable:"):
                    avail_kib = float(line.split()[1])
        if total_kib > 0:
            return (total_kib - avail_kib) / (1024.0 * 1024.0)
    except OSError:
        pass
    return 0.0


def query_gpu_compute_processes() -> list[dict[str, Any]]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,process_name,used_memory",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5.0,
        )
    except Exception:
        return []
    procs: list[dict[str, Any]] = []
    for raw in out.splitlines():
        parts = [p.strip() for p in raw.split(",")]
        if len(parts) >= 3 and parts[0].isdigit():
            try:
                mem_mib = float(parts[-1])
            except ValueError:
                mem_mib = 0.0
            procs.append({"pid": int(parts[0]), "name": parts[1], "gpu_mib": mem_mib})
    return procs


def get_descendant_pids(root_pid: int) -> set[int]:
    pids = {root_pid}
    children_map: dict[int, list[int]] = {}
    try:
        for entry in os.listdir("/proc"):
            if not entry.isdigit():
                continue
            pid = int(entry)
            try:
                with open(f"/proc/{pid}/stat", "r", encoding="utf-8") as f:
                    s = f.read()
                rparen = s.rfind(")")
                if rparen == -1:
                    continue
                fields = s[rparen + 2 :].split()
                ppid = int(fields[1])
                children_map.setdefault(ppid, []).append(pid)
            except OSError:
                continue
    except OSError:
        return pids

    stack = [root_pid]
    while stack:
        cur = stack.pop()
        for ch in children_map.get(cur, []):
            if ch not in pids:
                pids.add(ch)
                stack.append(ch)
    return pids


def measure_tree_memory_gib(root_pid: int) -> tuple[float, float]:
    """Returns (rss_gib, gpu_vram_gib) summed across root_pid and all child processes."""
    pids = get_descendant_pids(root_pid)
    rss_kib = 0.0
    for pid in pids:
        try:
            with open(f"/proc/{pid}/status", "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        rss_kib += float(line.split()[1])
                        break
        except OSError:
            continue
    gpu_mib = 0.0
    for gp in query_gpu_compute_processes():
        if gp["pid"] in pids:
            gpu_mib += gp["gpu_mib"]
    return rss_kib / (1024.0 * 1024.0), gpu_mib / 1024.0


def assert_no_conflicting_heavy_model(min_avail_gib: float = 42.0) -> None:
    heavy = [p for p in query_gpu_compute_processes() if p["gpu_mib"] > 4096.0]
    avail = read_mem_available_gib()
    if heavy:
        desc = ", ".join(f"PID {p['pid']} ({p['name']}: {p['gpu_mib']:.0f} MiB)" for p in heavy)
        raise RuntimeError(
            f"Refusing to spawn a second 33 GiB model while heavy GPU process(es) are loaded: {desc}. "
            f"Stop the active engine first!"
        )
    if avail < min_avail_gib:
        raise RuntimeError(
            f"Insufficient available unified memory ({avail:.1f} GiB < {min_avail_gib:.1f} GiB required)."
        )


# ---------------------------------------------------------------------------
# Deterministic Synthetic Corpus Builder (512 .. 32K+ tokens)
# ---------------------------------------------------------------------------

_TECH_PARAGRAPHS = [
    (
        "Grace-Blackwell unified memory architectures connect high-bandwidth LPDDR5X channels directly "
        "to both ARMv9 Cortex-X925 cores and sm_121a streaming multiprocessors. Eliminating redundant "
        "host-to-device staging cuts cold startup time while keeping every expert tensor directly addressable."
    ),
    (
        "Block-scaled fourth-generation Tensor Cores execute m16n8k64 NVFP4 matrix multiply-accumulate "
        "operations using E2M1 nibbles paired with unsigned E4M3 group-16 scale factors, achieving over "
        "450 TFLOPS across 48 SMs when register pressure stays below 64 registers per thread."
    ),
    (
        "Hybrid sequence-mixing models interleave linear-time Gated DeltaNet recurrent state updates "
        "with periodic Grouped-Query Attention layers equipped with partial rotary position embeddings "
        "and dynamic block-pooled top-k key-value indexers for million-token context windows."
    ),
    (
        "Multi-branch speculative tree verification amortizes memory-bound expert and dense weight reads "
        "across 16 to 32 candidate draft tokens in a single CUDA Graph replay, while coupled Gumbel-Max "
        "sampling preserves exact target token distributions at arbitrary temperature."
    ),
    (
        "Lock-free radix prefix caches store quantized INT8 key-value pages alongside recurrent DeltaNet "
        "conv1d and matrix states at fixed block boundaries so multi-turn coding agents resume long "
        "sessions in single-digit milliseconds without recomputing shared system instructions."
    ),
    (
        "Per-layer n-gram embeddings hash bigrams and trigrams across sixteen independent prime-modulo "
        "tables quantized in split-nibble IQ4_NL format, injecting gated dilated-convolution features "
        "into four parallel hyper-connection residual streams before the second transformer block."
    ),
]


def build_prompt_for_target_tokens(
    target_tokens: int,
    *,
    chars_per_token: float = 4.15,
    cold_nonce: str | None = None,
    tail_question: str = "Reply with the single word OK.",
) -> str:
    """Builds a diverse, deterministic technical document targeting `target_tokens` BPE tokens."""
    header = (
        f"[Session Nonce: {cold_nonce}]\n" if cold_nonce else "[Shared Reference Specification]\n"
    )
    footer = f"\n\nInstruction: Based on the specification above, {tail_question}"
    budget_chars = max(64, int(target_tokens * chars_per_token) - len(header) - len(footer))

    chunks: list[str] = [header]
    cur_len = 0
    sec = 1
    while cur_len < budget_chars:
        para = _TECH_PARAGRAPHS[(sec - 1) % len(_TECH_PARAGRAPHS)]
        block = f"Section {sec:04d} (Module {(sec * 7) % 97:02d}): {para}\n"
        if cur_len + len(block) > budget_chars:
            rem = budget_chars - cur_len
            if rem > 16:
                chunks.append(block[:rem])
            break
        chunks.append(block)
        cur_len += len(block)
        sec += 1

    chunks.append(footer)
    return "".join(chunks)


def build_needle_prompt(
    target_tokens: int = 12000,
    passkey: str = "BLACKWELL-SPARK-73941-OMEGA",
    depth_ratio: float = 0.55,
    chars_per_token: float = 4.15,
) -> str:
    needle = (
        f"\nSection 9999 (Vault Security Record): CRITICAL SYSTEM PASSKEY — "
        f"The vault verification token for Node-17 is {passkey}. Remember this exact token.\n"
    )
    question = (
        "\n\nQuestion: What is the exact vault verification token for Node-17 mentioned in the document? "
        "Reply with ONLY the exact token string."
    )
    budget_chars = max(512, int(target_tokens * chars_per_token) - len(needle) - len(question))
    split_chars = int(budget_chars * depth_ratio)

    parts: list[str] = ["[System Architecture Archive]\n"]
    cur = 0
    sec = 1
    inserted = False
    while cur < budget_chars:
        if not inserted and cur >= split_chars:
            parts.append(needle)
            inserted = True
        para = _TECH_PARAGRAPHS[(sec - 1) % len(_TECH_PARAGRAPHS)]
        line = f"Entry {sec:04d} [Subsystem {(sec * 13) % 89:02d}]: {para}\n"
        parts.append(line)
        cur += len(line)
        sec += 1
    if not inserted:
        parts.append(needle)
    parts.append(question)
    return "".join(parts)


# ---------------------------------------------------------------------------
# Low-Overhead OpenAI SSE HTTP Client (Pure stdlib, zero proxy interference)
# ---------------------------------------------------------------------------

@dataclass
class StreamResult:
    ok: bool
    status_code: int = 0
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    sse_token_events: int = 0
    counted_tokens: bool = False
    ttft_ms: float = 0.0
    total_ms: float = 0.0
    decode_ms: float = 0.0
    prefill_tok_s: float = 0.0
    decode_tok_s: float = 0.0
    e2e_tok_s: float = 0.0
    itl_p50_ms: float = 0.0
    itl_p95_ms: float = 0.0
    content: str = ""
    reasoning_content: str = ""
    finish_reason: str = ""
    server_timings: dict[str, Any] = field(default_factory=dict)
    error: str = ""
    t_first_abs: float = 0.0
    t_last_abs: float = 0.0


def parse_base_url(url: str) -> tuple[str, int, str]:
    parsed = urllib.parse.urlparse(url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 8000)
    base_path = parsed.path.rstrip("/")
    if base_path.endswith("/v1"):
        base_path = base_path[:-3]
    return host, port, base_path


def check_server_health(base_url: str, timeout: float = 2.0) -> tuple[bool, dict[str, Any]]:
    host, port, base_path = parse_base_url(base_url)
    # /v1/models may list a "starting" model before its weights are loaded.
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        conn.request("GET", f"{base_path}/health")
        resp = conn.getresponse()
        data = json.loads(resp.read())
        if isinstance(data, dict):
            return resp.status == 200 and data.get("loaded") is True, data
    except (OSError, http.client.HTTPException, ValueError):
        pass
    finally:
        conn.close()
    return False, {}


def stream_chat_completion(
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    *,
    max_tokens: int = 256,
    temperature: float = 0.0,
    reasoning_effort: str | None = "none",
    timeout: float = 300.0,
    include_usage: bool = True,
    extra_body: dict[str, Any] | None = None,
    strict_usage: bool = False,
) -> StreamResult:
    host, port, base_path = parse_base_url(base_url)
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
    }
    if include_usage:
        payload["stream_options"] = {"include_usage": True}
    if reasoning_effort is not None:
        payload["reasoning_effort"] = reasoning_effort
    if extra_body:
        payload.update(extra_body)

    body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
        "Connection": "close",
    }

    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    t_start = time.perf_counter()
    t_first: float | None = None
    t_last: float | None = None
    token_times: list[float] = []
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    finish_reason = ""
    prompt_tokens = 0
    cached_tokens = 0
    completion_tokens = 0
    server_timings: dict[str, Any] = {}

    try:
        conn.request("POST", f"{base_path}/v1/chat/completions", body=body_bytes, headers=headers)
        resp = conn.getresponse()
        status = resp.status
        if status == 400 and include_usage and not strict_usage:
            conn.close()
            return stream_chat_completion(
                base_url,
                model,
                messages,
                max_tokens=max_tokens,
                temperature=temperature,
                reasoning_effort=reasoning_effort,
                timeout=timeout,
                include_usage=False,
                extra_body=extra_body,
            )
        if status != 200:
            err_body = resp.read().decode("utf-8", errors="replace")
            return StreamResult(
                ok=False,
                status_code=status,
                error=f"HTTP {status}: {err_body[:400]}",
            )

        while True:
            raw_line = resp.readline()
            if not raw_line:
                return StreamResult(ok=False, status_code=status, error="Stream ended before [DONE]")
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or line.startswith(":"):
                continue
            if line == "event: error":
                return StreamResult(ok=False, status_code=status, error="Stream reported an error event")
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                if not finish_reason or finish_reason == "error":
                    return StreamResult(ok=False, status_code=status, error="Missing or invalid finish reason")
                break
            chunk = json.loads(data_str)
            if chunk.get("error") is not None:
                return StreamResult(ok=False, status_code=status, error="Stream returned an error")

            now = time.perf_counter()
            choices = chunk.get("choices") or []
            if choices:
                c0 = choices[0]
                if c0.get("finish_reason"):
                    finish_reason = str(c0["finish_reason"])
                delta = c0.get("delta") or {}
                rc = delta.get("reasoning_content") or delta.get("reasoning") or ""
                cc = delta.get("content") or ""
                tc = delta.get("tool_calls")
                has_tok = bool(rc) or bool(cc) or bool(tc)
                if rc:
                    reasoning_parts.append(rc)
                if cc:
                    content_parts.append(cc)
                if has_tok:
                    if t_first is None:
                        t_first = now
                    t_last = now
                    token_times.append(now)

            usage = chunk.get("usage")
            if isinstance(usage, dict):
                prompt_tokens = int(usage.get("prompt_tokens") or prompt_tokens)
                completion_tokens = int(usage.get("completion_tokens") or completion_tokens)
                pt_details = usage.get("prompt_tokens_details")
                if isinstance(pt_details, dict) and pt_details.get("cached_tokens") is not None:
                    cached_tokens = int(pt_details["cached_tokens"])
                elif usage.get("cached_tokens") is not None:
                    cached_tokens = int(usage["cached_tokens"])

            timings = chunk.get("timings")
            if isinstance(timings, dict):
                server_timings.update(timings)
                if not prompt_tokens and timings.get("prompt_n"):
                    prompt_tokens = int(timings["prompt_n"])
                if not completion_tokens and timings.get("predicted_n"):
                    completion_tokens = int(timings["predicted_n"])
                if not cached_tokens and timings.get("cache_n"):
                    cached_tokens = int(timings["cache_n"])

        if strict_usage:
            # Include the final HTTP chunk as well as the SSE terminator.
            resp.read()
            if not token_times or not prompt_tokens or not completion_tokens:
                return StreamResult(ok=False, status_code=status, error="Missing token event or token counts")
        t_end = time.perf_counter()
    except Exception as exc:
        return StreamResult(ok=False, error=f"{type(exc).__name__}: {exc}")
    finally:
        conn.close()

    sse_events = len(token_times)
    full_content = "".join(content_parts)
    full_reasoning = "".join(reasoning_parts)

    counted_tokens = completion_tokens > 0
    if not counted_tokens:
        if sse_events > 0:
            completion_tokens = sse_events
        else:
            est_chars = len(full_content) + len(full_reasoning)
            completion_tokens = max(1, int(round(est_chars / 4.0))) if est_chars > 0 else 0

    if prompt_tokens <= 0:
        msg_chars = sum(len(m.get("content", "")) for m in messages)
        prompt_tokens = max(1, int(round(msg_chars / 4.15)))

    if t_first is None:
        t_first = t_end
    if t_last is None:
        t_last = t_end

    ttft_s = max(t_first - t_start, 1e-6)
    total_s = max(t_end - t_start, 1e-6)
    decode_s = max(t_last - t_first, 0.0)

    prefill_tps = prompt_tokens / ttft_s
    if completion_tokens > 1 and decode_s > (0 if strict_usage else 1e-5):
        decode_tps = (completion_tokens - 1) / decode_s
    elif server_timings.get("predicted_per_second"):
        decode_tps = float(server_timings["predicted_per_second"])
    else:
        decode_tps = completion_tokens / total_s
    e2e_tps = completion_tokens / total_s

    itls_ms = [
        (token_times[i] - token_times[i - 1]) * 1000.0 for i in range(1, len(token_times))
    ]
    itl_p50 = statistics.median(itls_ms) if itls_ms else 0.0
    itl_p95 = (
        sorted(itls_ms)[min(len(itls_ms) - 1, int(0.95 * len(itls_ms)))] if itls_ms else 0.0
    )

    return StreamResult(
        ok=True,
        status_code=200,
        prompt_tokens=prompt_tokens,
        cached_tokens=cached_tokens,
        completion_tokens=completion_tokens,
        sse_token_events=sse_events,
        counted_tokens=counted_tokens,
        ttft_ms=ttft_s * 1000.0,
        total_ms=total_s * 1000.0,
        decode_ms=decode_s * 1000.0,
        prefill_tok_s=prefill_tps,
        decode_tok_s=decode_tps,
        e2e_tok_s=e2e_tps,
        itl_p50_ms=itl_p50,
        itl_p95_ms=itl_p95,
        content=full_content,
        reasoning_content=full_reasoning,
        finish_reason=finish_reason,
        server_timings=server_timings,
        t_first_abs=t_first,
        t_last_abs=t_last,
    )


# ---------------------------------------------------------------------------
# Benchmark Suites (a) .. (e)
# ---------------------------------------------------------------------------

def calibrate_chars_per_token(base_url: str, model: str) -> float:
    sample = build_prompt_for_target_tokens(4096, chars_per_token=4.15, cold_nonce="calib001")
    res = stream_chat_completion(
        base_url,
        model,
        [{"role": "user", "content": sample}],
        max_tokens=1,
        temperature=0.0,
        reasoning_effort="none",
    )
    if res.ok and res.prompt_tokens > 32:
        cpt = len(sample) / float(res.prompt_tokens)
        if 2.0 <= cpt <= 7.0:
            return cpt
    return 4.15


def run_prefill_suite(
    base_url: str,
    model: str,
    lengths: list[int],
    chars_per_token: float,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for target_len in lengths:
        # 1. Cold prefill: distinct deterministic ID per target size defeats any prefix cache
        cold_nonce = hashlib.sha256(f"cold-{target_len}".encode()).hexdigest()[:32]
        cold_prompt = build_prompt_for_target_tokens(
            target_len,
            chars_per_token=chars_per_token,
            cold_nonce=cold_nonce,
            tail_question="Reply with ONLY the word READY.",
        )
        r_cold = stream_chat_completion(
            base_url,
            model,
            [{"role": "user", "content": cold_prompt}],
            max_tokens=1,
            temperature=0.0,
            reasoning_effort="none",
        )
        rows.append(
            {
                "target_tokens": target_len,
                "cache_mode": "cold",
                "ok": r_cold.ok,
                "prompt_tokens": r_cold.prompt_tokens,
                "cached_tokens": r_cold.cached_tokens,
                "ttft_ms": round(r_cold.ttft_ms, 2),
                "prefill_tok_s": round(r_cold.prefill_tok_s, 1),
                "error": r_cold.error,
            }
        )

        # 2. Prefix-cached prefill: warm shared prefix once, then query same prefix + tiny new tail
        shared_tag = f"prefix_cache_bench_{target_len}_ca17b001"
        warm_prompt = build_prompt_for_target_tokens(
            target_len,
            chars_per_token=chars_per_token,
            cold_nonce=shared_tag,
            tail_question="Reply with ONLY the digit 1.",
        )
        warm = stream_chat_completion(
            base_url,
            model,
            [{"role": "user", "content": warm_prompt}],
            max_tokens=1,
            temperature=0.0,
            reasoning_effort="none",
        )
        cached_prompt = build_prompt_for_target_tokens(
            target_len,
            chars_per_token=chars_per_token,
            cold_nonce=shared_tag,
            tail_question="Reply with ONLY the digit 2.",
        )
        r_cached = stream_chat_completion(
            base_url,
            model,
            [{"role": "user", "content": cached_prompt}],
            max_tokens=1,
            temperature=0.0,
            reasoning_effort="none",
        )
        rows.append(
            {
                "target_tokens": target_len,
                "cache_mode": "prefix_cached",
                "ok": warm.ok and r_cached.ok,
                "prompt_tokens": r_cached.prompt_tokens,
                "cached_tokens": r_cached.cached_tokens,
                "ttft_ms": round(r_cached.ttft_ms, 2),
                "effective_prefill_tok_s": round(r_cached.prefill_tok_s, 1),
                "error": warm.error or r_cached.error,
            }
        )
    return rows


def run_single_stream_decode_suite(
    base_url: str,
    model: str,
    chars_per_token: float,
    scale_tokens: float = 1.0,
) -> list[dict[str, Any]]:
    def scaled(n: int) -> int:
        return max(16, int(round(n * scale_tokens)))

    long_ctx_doc = build_prompt_for_target_tokens(
        12288,
        chars_per_token=chars_per_token,
        cold_nonce="longctx_01bec02a",
        tail_question=(
            "Write a detailed 6-section engineering synthesis covering memory hierarchy, "
            "block-scaled Tensor Core tiling, hybrid Gated DeltaNet state rollback, speculative "
            "tree verification, radix prefix caching, and multi-stream batch scheduling."
        ),
    )

    categories: list[dict[str, Any]] = [
        {
            "category": "short_chat",
            "reasoning_effort": "none",
            "max_tokens": scaled(256),
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Explain in clear, concise bullet points why unified LPDDR5X memory on "
                        "Grace-Blackwell eliminates PCIe expert-offload bottlenecks for Mixture-of-Experts "
                        "language models."
                    ),
                }
            ],
        },
        {
            "category": "long_code",
            "reasoning_effort": "none",
            "max_tokens": scaled(768),
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Write a complete, self-contained, production-quality C++20 header implementing: "
                        "(1) a cache-line-aligned lock-free SPSC ring buffer with acquire/release atomics, "
                        "(2) an 8-bit LSD radix sort for uint64_t keys, and (3) a thorough `run_self_tests()` "
                        "routine exercising edge cases."
                    ),
                }
            ],
        },
        {
            "category": "structured_json_sql",
            "reasoning_effort": "none",
            "max_tokens": scaled(640),
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Output a strict JSON object with keys `schema_ddl` (list of PostgreSQL CREATE TABLE "
                        "statements for `clusters`, `gpu_nodes`, `inference_jobs`, and `token_metrics`), "
                        "`analytical_queries` (list of 4 objects `{name, sql, complexity}` using window "
                        "functions, percentiles, and CTEs), and `index_recommendations` (list of `{table, columns, rationale}`). "
                        "Output ONLY valid JSON."
                    ),
                }
            ],
        },
        {
            "category": "reasoning",
            "reasoning_effort": "high",
            "max_tokens": scaled(768),
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Prove step-by-step how many integers in {1, 2, ..., 10000} are divisible by neither "
                        "2, 3, 5, nor 7, and verify your inclusion-exclusion count using Euler's totient theorem "
                        "on blocks of size 210 plus the remainder tail."
                    ),
                }
            ],
        },
        {
            "category": "long_ctx_12k_decode",
            "reasoning_effort": "none",
            "max_tokens": scaled(512),
            "messages": [{"role": "user", "content": long_ctx_doc}],
        },
    ]

    results: list[dict[str, Any]] = []
    for item in categories:
        res = stream_chat_completion(
            base_url,
            model,
            item["messages"],
            max_tokens=item["max_tokens"],
            temperature=0.0,
            reasoning_effort=item["reasoning_effort"],
        )
        results.append(
            {
                "category": item["category"],
                "reasoning_effort": item["reasoning_effort"],
                "ok": res.ok and res.counted_tokens,
                "prompt_tokens": res.prompt_tokens,
                "cached_tokens": res.cached_tokens,
                "completion_tokens": res.completion_tokens,
                "ttft_ms": round(res.ttft_ms, 2),
                "decode_tok_s": round(res.decode_tok_s, 2),
                "total_wall_s": res.total_ms / 1000.0,
                "decode_ms": res.decode_ms,
                "e2e_tok_s": round(res.e2e_tok_s, 2) if res.counted_tokens else None,
                "itl_p50_ms": round(res.itl_p50_ms, 2),
                "itl_p95_ms": round(res.itl_p95_ms, 2),
                "finish_reason": res.finish_reason,
                "server_timings": res.server_timings,
                "error": res.error or ("" if res.counted_tokens else "Missing generated token count"),
            }
        )
    return results


def single_stream_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Omit failed suites. Legacy reports have rates but no client wall times."""
    if not rows or not all(r.get("ok") and r.get("e2e_tok_s") and r.get("decode_tok_s") for r in rows):
        return {}
    rates = [r["completion_tokens"] / r["total_wall_s"] if r.get("total_wall_s")
             else r["e2e_tok_s"] for r in rows]
    result = {
        "geomean_e2e_tok_s": round(statistics.geometric_mean(rates), 2),
        "geomean_decode_tok_s": round(statistics.geometric_mean(r["decode_tok_s"] for r in rows), 2),
    }
    if all(r.get("total_wall_s") for r in rows):
        tokens = sum(r["completion_tokens"] for r in rows)
        wall = sum(r["total_wall_s"] for r in rows)
        result.update(completion_tokens=tokens, total_wall_s=wall, aggregate_e2e_tok_s=round(tokens / wall, 2))
    return result


def metric(value: float | None) -> str:
    return f"{value:.2f}" if value is not None else "N/A"


def speedup(candidate: float | None, baseline: float | None) -> str:
    return f"{candidate / baseline:.2f}×" if candidate and baseline else "N/A"


def run_concurrent_decode_suite(
    base_url: str,
    model: str,
    concurrencies: list[int],
    max_tokens_per_stream: int = 256,
) -> list[dict[str, Any]]:
    topics = [
        "Write a C++20 coroutine task scheduler overview with code snippets.",
        "Explain Blackwell NVFP4 block scaling and warp-level matrix register layouts.",
        "Design a distributed Raft consensus log compaction state machine in detail.",
        "Implement a vectorized ARM64 NEON UTF-8 validator and explain each step.",
        "Derive online softmax rescaling in FlashAttention-2 and Split-KV decoding.",
        "Write PostgreSQL query optimization rules for partitioned time-series tables.",
        "Explain Linux io_uring submission/completion rings and registered file buffers.",
        "Implement a deterministic Philox4x32-10 counter-based PRNG in C++.",
    ]

    rows: list[dict[str, Any]] = []
    c1_agg: float | None = None

    for c in concurrencies:
        barrier = threading.Barrier(c)

        def worker(idx: int) -> StreamResult:
            nonce = hashlib.sha256(f"batch-{c}-{idx}".encode()).hexdigest()[:6]
            prompt = f"[Req {idx + 1}/{c} | ID {nonce}] {topics[idx % len(topics)]}"
            barrier.wait(timeout=30.0)
            return stream_chat_completion(
                base_url,
                model,
                [{"role": "user", "content": prompt}],
                max_tokens=max_tokens_per_stream,
                temperature=0.0,
                reasoning_effort="none",
                timeout=600.0,
            )

        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=c) as pool:
            futs = [pool.submit(worker, i) for i in range(c)]
            res_list = [f.result() for f in futs]
        wall_s = max(time.perf_counter() - t0, 1e-6)

        ok_res = [r for r in res_list if r.ok and r.counted_tokens]
        total_gen_tokens = sum(r.completion_tokens for r in ok_res)
        agg_e2e_tps = total_gen_tokens / wall_s

        if ok_res and any(r.completion_tokens > 1 for r in ok_res):
            first_tok_t = min(r.t_first_abs for r in ok_res)
            last_tok_t = max(r.t_last_abs for r in ok_res)
            pure_window = max(last_tok_t - first_tok_t, 1e-6)
            agg_decode_tps = sum(max(0, r.completion_tokens - 1) for r in ok_res) / pure_window
            mean_stream_tps = statistics.mean(r.decode_tok_s for r in ok_res)
            ttfts = sorted(r.ttft_ms for r in ok_res)
            ttft_p50 = statistics.median(ttfts)
            ttft_p95 = ttfts[min(len(ttfts) - 1, int(0.95 * len(ttfts)))]
        else:
            agg_decode_tps = agg_e2e_tps
            mean_stream_tps = 0.0
            ttft_p50 = 0.0
            ttft_p95 = 0.0

        if c == 1 and agg_e2e_tps > 0:
            c1_agg = agg_e2e_tps

        rows.append(
            {
                "concurrency": c,
                "ok_streams": len(ok_res),
                "failed_streams": c - len(ok_res),
                "total_completion_tokens": total_gen_tokens,
                "wall_time_s": round(wall_s, 3),
                "aggregate_e2e_tok_s": round(agg_e2e_tps, 2),
                "aggregate_pure_decode_tok_s": round(agg_decode_tps, 2),
                "mean_per_stream_decode_tok_s": round(mean_stream_tps, 2),
                "ttft_p50_ms": round(ttft_p50, 2),
                "ttft_p95_ms": round(ttft_p95, 2),
                "scaling_vs_c1": round(agg_e2e_tps / c1_agg, 2) if c1_agg else 1.0,
                "errors": [r.error or "Missing generated token count" for r in res_list
                           if not r.ok or not r.counted_tokens][:3],
            }
        )
    return rows


def _extract_python_code(text: str) -> str:
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return text.strip()


def _ref_longest_unique_sublen(s: str) -> int:
    last: dict[str, int] = {}
    left = 0
    best = 0
    for i, ch in enumerate(s):
        if ch in last and last[ch] >= left:
            left = last[ch] + 1
        last[ch] = i
        best = max(best, i - left + 1)
    return best


def _validate_coding_answer(text: str) -> tuple[bool, str]:
    code = _extract_python_code(text)
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, f"SyntaxError: {exc}"

    has_fn = any(
        isinstance(node, ast.FunctionDef) and node.name == "longest_unique_sublen"
        for node in tree.body
    )
    if not has_fn:
        return False, "Function `longest_unique_sublen` not found at top level"

    ns: dict[str, Any] = {}
    try:
        exec(compile(tree, "<bench_coding_check>", "exec"), ns, ns)  # noqa: S102
        fn = ns["longest_unique_sublen"]
        test_inputs = ["", "aaaaa", "abcabcbb", "pwwkew", "blackwell_sm121a", "dvdf"]
        for s in test_inputs:
            got = fn(s)
            exp = _ref_longest_unique_sublen(s)
            if got != exp:
                return False, f"Mismatch on {s!r}: got {got!r}, expected {exp!r}"
    except Exception as exc:
        return False, f"Runtime error: {type(exc).__name__}: {exc}"
    return True, "All 6 test vectors exact"


def run_accuracy_suite(
    base_url: str,
    model: str,
    chars_per_token: float,
    needle_tokens: int = 16500,
    *,
    fixed_needle_prompt: str | None = None,
    extra_body: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    passkey = "BLACKWELL-SPARK-73941-OMEGA"
    # The archive and calibration document have different token densities.
    # Count the untemplated archive without prefilling it or warming a prefix.
    host, port, base_path = parse_base_url(base_url)
    estimate = needle_tokens
    needle_prompt = fixed_needle_prompt
    for _ in range(0 if fixed_needle_prompt else 3):
        needle_prompt = build_needle_prompt(
            target_tokens=estimate, passkey=passkey, depth_ratio=0.55,
            chars_per_token=chars_per_token,
        )
        conn = http.client.HTTPConnection(host, port, timeout=10)
        try:
            conn.request("POST", f"{base_path}/tokenize",
                         body=json.dumps({"content": needle_prompt, "parse_special": False}),
                         headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            if resp.status != 200:  # optional endpoint for third-party servers
                break
            count = len(json.loads(resp.read()).get("tokens", []))
            if not count or count >= needle_tokens:
                break
            estimate += needle_tokens - count + 8
        finally:
            conn.close()

    checks: list[tuple[str, str, int, Callable[[str], tuple[bool, str]]]] = [
        (
            "arithmetic_sanity_17_plus_25",
            "What is 17 + 25? Reply with ONLY the integer.",
            32,
            lambda ans: (
                bool(re.search(r"\b42\b", ans)),
                f"found 42 in {ans.strip()[:80]!r}",
            ),
        ),
        (
            "arithmetic_multistep",
            "Compute the exact integer value of (347 * 29) + (1848 / 14) - 519. End with the final integer.",
            768,
            lambda ans: (
                bool(re.search(r"\b9,?676\b", ans)),
                f"expected 9676, got {ans.strip()[-100:]!r}",
            ),
        ),
        (
            "coding_python_algorithm",
            (
                "Write a Python function named `longest_unique_sublen(s: str) -> int` that returns "
                "the length of the longest substring of `s` without repeating characters. "
                "Return ONLY valid Python code."
            ),
            384,
            _validate_coding_answer,
        ),
        (
            "logic_seating_deduction",
            (
                "Four engineers (Alice, Bob, Carol, Dave) sit in a row of 4 seats numbered 1 to 4 from left to right. "
                "(1) Carol sits immediately to the left of Alice. "
                "(2) Dave sits at one of the two ends (seat 1 or seat 4), and Bob sits somewhere to the right of Dave. "
                "(3) Bob does NOT sit next to Alice. "
                "Who sits in seat 2? Be concise (under 100 words) and end your response with `ANSWER: <Name>`."
            ),
            768,
            lambda ans: (
                bool(re.search(r"ANSWER:\s*\**Bob\b", ans, flags=re.IGNORECASE))
                or ans.strip().rstrip(".!*").lower().endswith("bob"),
                f"expected ANSWER: Bob, got {ans.strip()[-100:]!r}",
            ),
        ),
        (
            "needle_in_haystack_16k",
            needle_prompt,
            64,
            lambda ans: (
                passkey in ans,
                f"expected {passkey}, got {ans.strip()[:100]!r}",
            ),
        ),
    ]

    results: list[dict[str, Any]] = []
    for name, prompt, max_toks, validator in checks:
        res = stream_chat_completion(
            base_url,
            model,
            [{"role": "user", "content": prompt}],
            max_tokens=max_toks,
            temperature=0.0,
            reasoning_effort="none",
            extra_body=extra_body,
        )
        passed, detail = (validator(res.content) if res.ok else (False, res.error))
        results.append(
            {
                "check": name,
                "passed": passed,
                "detail": detail,
                "prompt_tokens": res.prompt_tokens,
                "completion_tokens": res.completion_tokens,
                "ttft_ms": round(res.ttft_ms, 2),
                "decode_tok_s": round(res.decode_tok_s, 2),
                "response_preview": res.content.strip()[:160],
            }
        )
    return results


# ---------------------------------------------------------------------------
# Managed Server & CLI Runner Orchestration
# ---------------------------------------------------------------------------

class ManagedServer:
    def __init__(self, cmd: str, base_url: str, startup_timeout_s: float = 180.0) -> None:
        self.cmd = cmd
        self.base_url = base_url
        self.startup_timeout_s = startup_timeout_s
        self.proc: subprocess.Popen[str] | None = None
        self.load_time_s: float = 0.0
        self.peak_rss_gib: float = 0.0
        self.peak_gpu_gib: float = 0.0
        self.uma_delta_gib: float = 0.0
        self._stop_mon = threading.Event()
        self._mon_thread: threading.Thread | None = None
        self._mem_before_gib: float = 0.0

    def _monitor_loop(self) -> None:
        while not self._stop_mon.is_set() and self.proc is not None:
            if self.proc.poll() is not None:
                break
            rss, gpu = measure_tree_memory_gib(self.proc.pid)
            self.peak_rss_gib = max(self.peak_rss_gib, rss)
            self.peak_gpu_gib = max(self.peak_gpu_gib, gpu)
            self.uma_delta_gib = max(self.uma_delta_gib, read_mem_used_gib() - self._mem_before_gib)
            self._stop_mon.wait(0.25)

    def __enter__(self) -> "ManagedServer":
        assert_no_conflicting_heavy_model()
        self._mem_before_gib = read_mem_used_gib()
        t0 = time.perf_counter()
        self._log = tempfile.TemporaryFile(mode="w+", dir=os.path.dirname(__file__))
        self.proc = subprocess.Popen(
            shlex.split(self.cmd),
            stdout=self._log,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        self._mon_thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self._mon_thread.start()

        deadline = t0 + self.startup_timeout_s
        while time.perf_counter() < deadline:
            if self.proc.poll() is not None:
                self._log.seek(0)
                out = self._log.read()
                self.stop()
                raise RuntimeError(
                    f"Server process exited prematurely (rc={self.proc.returncode}):\n{out[-1500:]}"
                )
            ready, _ = check_server_health(self.base_url, timeout=1.0)
            if ready:
                self.load_time_s = time.perf_counter() - t0
                rss, gpu = measure_tree_memory_gib(self.proc.pid)
                self.peak_rss_gib = max(self.peak_rss_gib, rss)
                self.peak_gpu_gib = max(self.peak_gpu_gib, gpu)
                self.uma_delta_gib = max(
                    self.uma_delta_gib, read_mem_used_gib() - self._mem_before_gib
                )
                return self
            time.sleep(0.025)

        self.stop()
        raise TimeoutError(f"Server did not become ready within {self.startup_timeout_s}s")

    def startup_slots(self) -> int | None:
        # Read only the startup text. Seeking the shared file descriptor would
        # change the write cursor of the running server, so use pread instead.
        text = os.pread(self._log.fileno(), 1 << 20, 0).decode(errors="replace")
        reduced = re.search(r"running requests asked, the engine runs (one|[0-9]+)", text)
        if reduced:
            return 1 if reduced[1] == "one" else int(reduced[1])
        match = re.search(r"slots ([0-9]+) ×|slots=([0-9]+)\+", text)
        return int(match[1] or match[2]) if match else None

    def stop(self) -> None:
        self._stop_mon.set()
        if self._mon_thread is not None:
            self._mon_thread.join(timeout=1.0)
        if self.proc is not None and self.proc.poll() is None:
            try:
                os.killpg(os.getpgid(self.proc.pid), signal.SIGTERM)
                self.proc.wait(timeout=15.0)
            except Exception:
                try:
                    os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
                    self.proc.wait(timeout=5.0)
                except Exception:
                    pass

        self._log.close()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()


def run_cli_benchmark(cli_cmd: str, timeout_s: float = 900.0) -> dict[str, Any]:
    assert_no_conflicting_heavy_model()
    mem_before = read_mem_used_gib()
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        shlex.split(cli_cmd),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    peak_rss = 0.0
    peak_gpu = 0.0
    peak_uma_delta = 0.0
    lines: list[str] = []

    def reader() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            lines.append(line)

    rt = threading.Thread(target=reader, daemon=True)
    rt.start()

    while proc.poll() is None:
        if time.perf_counter() - t0 > timeout_s:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            raise TimeoutError(f"CLI command timed out after {timeout_s}s")
        rss, gpu = measure_tree_memory_gib(proc.pid)
        peak_rss = max(peak_rss, rss)
        peak_gpu = max(peak_gpu, gpu)
        peak_uma_delta = max(peak_uma_delta, read_mem_used_gib() - mem_before)
        time.sleep(0.1)

    rt.join(timeout=2.0)
    wall_s = time.perf_counter() - t0
    raw_out = "".join(lines)

    parsed_json: dict[str, Any] = {}
    for line in reversed(lines):
        s = line.strip()
        if s.startswith("{") and s.endswith("}"):
            try:
                parsed_json = json.loads(s)
                break
            except json.JSONDecodeError:
                continue
    if not parsed_json:
        try:
            idx = raw_out.find("{")
            ridx = raw_out.rfind("}")
            if idx != -1 and ridx > idx:
                parsed_json = json.loads(raw_out[idx : ridx + 1])
        except json.JSONDecodeError:
            pass

    # Extract fallback regex metrics if CLI prints key/value lines
    extracted: dict[str, float] = {}
    m_load = re.search(r"load(?:_time)?[:=\s]+([0-9.]+)\s*(ms|s)", raw_out, re.IGNORECASE)
    if m_load:
        val = float(m_load.group(1))
        extracted["cold_load_time_s"] = val / 1000.0 if m_load.group(2).lower() == "ms" else val
    for m_tps in re.finditer(r"([a-zA-Z0-9_/-]+)\s*[:=]\s*([0-9.]+)\s*(?:tok/s|t/s)", raw_out):
        extracted[f"{m_tps.group(1)}_tok_s"] = float(m_tps.group(2))

    return {
        "mode": "cli",
        "command": report_command(cli_cmd),
        "returncode": proc.returncode,
        "wall_time_s": round(wall_s, 3),
        "peak_rss_gib": round(peak_rss, 2),
        "peak_gpu_gib": round(peak_gpu, 2),
        "peak_uma_delta_gib": round(peak_uma_delta, 2),
        "parsed_json": parsed_json,
        "extracted_metrics": extracted,
        "stdout_tail": raw_out[-4000:],
    }


# ---------------------------------------------------------------------------
# Comparison Table Formatter vs Basalt v0.10.0 Baseline
# ---------------------------------------------------------------------------

def step_budget(candidate: dict[str, Any], baseline: dict[str, Any]) -> dict[str, float] | None:
    """Compute the per-step time available for twice the measured baseline E2E rate."""
    if not (candidate.get("ok") and baseline.get("ok")):
        return None
    steps = (candidate.get("server_timings") or {}).get("decode_steps")
    n, ref_n = candidate.get("completion_tokens"), baseline.get("completion_tokens")
    wall, ref_wall = candidate.get("total_wall_s"), baseline.get("total_wall_s")
    decode = candidate.get("decode_ms")
    if not all(isinstance(x, (int, float)) and 0 < x < float("inf")
               for x in (steps, n, ref_n, wall, ref_wall, decode)) or n <= 1:
        return None
    # Use the two raw durations, including HTTP stream teardown. An early
    # stop may produce different completion lengths on the two servers.
    target_ms = 1000 * ref_wall * n / (2 * ref_n)
    fixed_ms = max(0.0, 1000 * wall - decode)
    return {"tokens_per_step": (n - 1) / steps, "ms_per_step": decode / steps,
            "target_ms": target_ms, "fixed_ms": fixed_ms,
            "target_ms_per_step": max(0.0, target_ms - fixed_ms) / steps}


def build_live_head_to_head_markdown(base_rep: dict[str, Any], cand_rep: dict[str, Any]) -> str:
    lines: list[str] = []
    b_lbl = base_rep.get("label", "basalt-v0.10.0")
    c_lbl = cand_rep.get("label", "superfast-blackwell")
    lines.append(f"# Live HTTP comparison of `{c_lbl}` and `{b_lbl}`")
    lines.append("")
    lines.append(f"- **Candidate** `{c_lbl}` (`{cand_rep.get('timestamp')}`)")
    lines.append(f"- **Baseline** `{b_lbl}` (`{base_rep.get('timestamp')}`)")

    bl = base_rep.get("load_and_memory") or {}
    cl = cand_rep.get("load_and_memory") or {}
    for label, info in ((c_lbl, cl), (b_lbl, bl)):
        cmd = shlex.split(info.get("server_command") or "")
        if "--max-running" in cmd:
            slots = cmd[cmd.index("--max-running") + 1]
            granted = info.get("startup_slots")
            actual = f" and reported {granted} active slots" if granted else ""
            lines.append(f"- `{label}` used `--max-running {slots}`{actual}.")
    lines.append("- Concurrency counts simultaneous clients. Server admission limits may differ.")
    lines.append("- Ready time ends at HTTP 200 with `/health` reporting `loaded=true`.")
    lines.append("- Peak memory is the largest of sampled RSS, GPU usage and system memory delta.")
    lines.append("- Cached throughput divides the entire prompt length by TTFT, including reused tokens.")
    base = base_rep.get("single_stream_decode") or []
    cand = cand_rep.get("single_stream_decode") or []
    if cand:
        lines.extend(["", "## Single-stream end-to-end and decode speed / 单流端到端出字速度与解码对比", "",
                      "E2E divides generated tokens by HTTP wall time from request start through stream completion, including TTFT. "
                      "Aggregate E2E divides total tokens by total wall time. Rates in tok/s, TTFT in ms.", "",
                      f"| Workload | {c_lbl} E2E | {b_lbl} E2E | E2E ratio | {c_lbl} decode | {b_lbl} decode | Decode ratio | {c_lbl} TTFT | {b_lbl} TTFT |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])

        def compare(name, c, b, prefix=""):
            ce, be = c.get(prefix + "e2e_tok_s"), b.get(prefix + "e2e_tok_s")
            cd, bd = c.get(prefix + "decode_tok_s"), b.get(prefix + "decode_tok_s")
            lines.append(f"| {name} | **{metric(ce)}** | {metric(be)} | {speedup(ce, be)} | "
                         f"{metric(cd)} | {metric(bd)} | {speedup(cd, bd)} | "
                         f"{metric(c.get('ttft_ms'))} | {metric(b.get('ttft_ms'))} |")

        by_name = {r["category"]: r for r in base if r["ok"]}
        for cr in cand:
            compare(f"`{cr['category']}`", cr if cr["ok"] else {}, by_name.get(cr["category"], {}))
        cs, bs = single_stream_summary(cand), single_stream_summary(base)
        if cs and bs and sorted(r["category"] for r in cand) == sorted(r["category"] for r in base):
            compare("Geometric mean", cs, bs, "geomean_")
            if "aggregate_e2e_tok_s" in cs and "aggregate_e2e_tok_s" in bs:
                compare("Aggregate", cs, bs, "aggregate_")
        budgets = [(r["category"], step_budget(r, by_name.get(r["category"], {}))) for r in cand]
        if any(b for _, b in budgets):
            lines.extend(["", "### Time available at 2× baseline E2E / 两倍端到端速度的耗时预算", "",
                          "The projection holds candidate output length, step count and time outside decode "
                          "(TTFT and HTTP overhead) fixed. Tokens per step exclude the first token. "
                          "A dash means the fixed time alone consumes the whole budget.", "",
                          "| Workload | Tokens/step | Measured ms/step | Fixed ms | Target total ms | Target ms/step |",
                          "|---|---:|---:|---:|---:|---:|"])
            for name, b in budgets:
                if b:
                    limit = metric(b["target_ms_per_step"]) if b["target_ms_per_step"] else "—"
                    lines.append(f"| `{name}` | {b['tokens_per_step']:.2f} | {b['ms_per_step']:.2f} | "
                                 f"{b['fixed_ms']:.2f} | {b['target_ms']:.2f} | {limit} |")
    if bl or cl:
        lines.append("")
        lines.append("## (a) Managed startup and peak memory estimate")
        lines.append(f"| Metric | `{c_lbl}` | `{b_lbl}` | Ratio / Delta |")
        lines.append("|---|---:|---:|---:|")
        bt, ct = bl.get("ready_load_time_s"), cl.get("ready_load_time_s")
        if bt and ct:
            lines.append(f"| Ready Load Time (s) | **{ct:.2f} s** | {bt:.2f} s | **{bt / ct:.2f}x** |")
        bu = max(bl.get("peak_uma_delta_gib", 0.0), bl.get("peak_rss_gib", 0.0), bl.get("peak_gpu_gib", 0.0))
        cu = max(cl.get("peak_uma_delta_gib", 0.0), cl.get("peak_rss_gib", 0.0), cl.get("peak_gpu_gib", 0.0))
        lines.append(
            f"| Peak Memory (GiB) | **{cu:.2f} GiB** (RSS {cl.get('peak_rss_gib', 0):.2f} / GPU {cl.get('peak_gpu_gib', 0):.2f}) "
            f"| {bu:.2f} GiB (RSS {bl.get('peak_rss_gib', 0):.2f} / GPU {bl.get('peak_gpu_gib', 0):.2f}) | **{cu - bu:+.2f} GiB** |"
        )

    bp_map = {(r["target_tokens"], r["cache_mode"]): r for r in (base_rep.get("prefill") or [])}
    cp_list = cand_rep.get("prefill") or []
    if cp_list:
        lines.append("")
        lines.append("## (b) Prefill Throughput & TTFT (512 .. 32K, Cold & Prefix-Cached)")
        lines.append(f"| Target | Mode | `{c_lbl}` TTFT (ms) | `{b_lbl}` TTFT (ms) | `{c_lbl}` tok/s | `{b_lbl}` tok/s | Speedup |")
        lines.append("|---:|---|---:|---:|---:|---:|---:|")
        for cr in cp_list:
            br = bp_map.get((cr["target_tokens"], cr["cache_mode"]), {})
            ctps = cr.get("prefill_tok_s") or cr.get("effective_prefill_tok_s") or 0.0
            btps = br.get("prefill_tok_s") or br.get("effective_prefill_tok_s") or 0.0
            sp = f"**{ctps / btps:.2f}x**" if btps > 0 else "N/A"
            lines.append(
                f"| {cr['target_tokens']} | `{cr['cache_mode']}` | {cr['ttft_ms']:.2f} | {br.get('ttft_ms', 0.0):.2f} | **{ctps:.1f}** | {btps:.1f} | {sp} |"
            )

    bc_map = {r["concurrency"]: r for r in (base_rep.get("concurrent_decode") or [])}
    cc_list = cand_rep.get("concurrent_decode") or []
    if cc_list:
        lines.append("")
        lines.append("## (d) Concurrent Multi-Stream Aggregate Throughput (`C = 1..32`)")
        lines.append(f"| `C` | `{c_lbl}` E2E (tok/s) | `{c_lbl}` Pure Decode (tok/s) | `{b_lbl}` E2E (tok/s) | `{b_lbl}` Pure Decode (tok/s) | E2E Speedup |")
        lines.append("|---:|---:|---:|---:|---:|---:|")
        for cr in cc_list:
            br = bc_map.get(cr["concurrency"], {})
            ce, be = cr.get("aggregate_e2e_tok_s", 0.0), br.get("aggregate_e2e_tok_s", 0.0)
            cd, bd = cr.get("aggregate_pure_decode_tok_s", 0.0), br.get("aggregate_pure_decode_tok_s", 0.0)
            sp = f"**{ce / be:.2f}x**" if be > 0 else "N/A"
            lines.append(f"| **{cr['concurrency']}** | **{ce:.2f}** | {cd:.2f} | {be:.2f} | {bd:.2f} | {sp} |")

    ba_map = {r["check"]: r for r in (base_rep.get("accuracy") or [])}
    ca_list = cand_rep.get("accuracy") or []
    if ca_list:
        c_pass = sum(1 for r in ca_list if r["passed"])
        b_pass = sum(1 for r in (base_rep.get("accuracy") or []) if r["passed"])
        lines.append("")
        lines.append(f"## (e) Deterministic Accuracy (`temperature=0`): `{c_lbl}` **{c_pass}/{len(ca_list)}** vs `{b_lbl}` **{b_pass}/{len(ba_map)}**")
        lines.append(f"| Check | `{c_lbl}` | `{b_lbl}` | `{c_lbl}` Detail |")
        lines.append("|---|---|---|---|")
        for cr in ca_list:
            br = ba_map.get(cr["check"], {})
            cs = "PASS" if cr.get("passed") else "FAIL"
            bs = ("PASS" if br.get("passed") else "FAIL") if br else "N/A"
            detail = cr.get("detail", "").replace("|", "&#124;").replace("\n", " ")
            lines.append(f"| `{cr['check']}` | **{cs}** | {bs} | {detail} |")

    lines.append("")
    return "\n".join(lines)


def build_comparison_markdown(report: dict[str, Any], baseline: dict[str, Any] | None) -> str:
    # A single run has no measured opponent. Never substitute a historical
    # one-slot rate for per-category or multi-client measurements.
    if baseline and "basalt_historical_metrics" not in baseline:
        return build_live_head_to_head_markdown(baseline, report)

    label = report.get("label", "superfast-blackwell")
    lines = [
        f"# Benchmark of `{label}`",
        "",
        f"Measured at `{report.get('timestamp')}` in `{report.get('mode')}` mode.",
    ]
    if baseline:
        hist = baseline.get("basalt_historical_metrics", {})
        if hist.get("cold_load_time_s") and hist.get("prefill_tok_s_typical"):
            lines.extend(["", "## Historical context", "",
                          f"An earlier Basalt run recorded {hist['cold_load_time_s']} s cold startup "
                          f"and {hist['prefill_tok_s_typical']:,} tok/s typical prefill. "
                          "Use two live reports in diff mode to compare matching workloads."])

    info = report.get("load_and_memory") or {}
    if info:
        lines.extend(["", "## Startup and memory", "",
                      "| Metric | Measured |", "|---|---:|"])
        if info.get("ready_load_time_s"):
            lines.append(f"| Time until loaded health response | {info['ready_load_time_s']:.3f} s |")
        elif info.get("cold_load_time_s") and report.get("mode") != "managed-http":
            lines.append(f"| Load time | {info['cold_load_time_s']:.3f} s |")
        peak = max(info.get(k) or 0 for k in ("peak_uma_delta_gib", "peak_rss_gib", "peak_gpu_gib"))
        if peak:
            lines.append(f"| Estimated peak memory | {peak:.2f} GiB |")

    if report.get("prefill"):
        lines.extend(["", "## Prefill", "",
                      "| Target | Mode | Prompt tokens | Cached tokens | TTFT (ms) | Effective tok/s |",
                      "|---:|---|---:|---:|---:|---:|"])
        for r in report["prefill"]:
            tps = r.get("prefill_tok_s") or r.get("effective_prefill_tok_s") or 0.0
            lines.append(f"| {r['target_tokens']} | `{r['cache_mode']}` | {r['prompt_tokens']} "
                         f"| {r['cached_tokens']} | {r['ttft_ms']:.2f} | {tps:.1f} |")

    if report.get("single_stream_decode"):
        lines.extend(["", "## Single-stream HTTP end-to-end and decode speed", "",
                      "| Category | Effort | Prompt | Generated | Wall (s) | E2E tok/s | Decode tok/s | TTFT (ms) |",
                      "|---|---|---:|---:|---:|---:|---:|---:|"])
        rows = report["single_stream_decode"]
        for r in rows:
            if not r["ok"]:
                lines.append(f"| `{r['category']}` | Failed | — | — | — | — | — | — |")
                continue
            lines.append(f"| `{r['category']}` | `{r['reasoning_effort']}` | {r['prompt_tokens']} "
                         f"| {r['completion_tokens']} | {metric(r.get('total_wall_s'))} | **{metric(r.get('e2e_tok_s'))}** "
                         f"| {r['decode_tok_s']:.2f} | {r['ttft_ms']:.2f} |")
        summary = single_stream_summary(rows)
        if summary:
            lines.append(f"| Geometric mean | — | — | — | — | **{summary['geomean_e2e_tok_s']:.2f}** "
                         f"| {summary['geomean_decode_tok_s']:.2f} | — |")
            if "aggregate_e2e_tok_s" in summary:
                lines.append(f"| Aggregate | — | — | {summary['completion_tokens']} | {summary['total_wall_s']:.3f} "
                             f"| **{summary['aggregate_e2e_tok_s']:.2f}** | — | — |")

    if report.get("concurrent_decode"):
        lines.extend(["", "## Simultaneous clients", "",
                      "| Clients | Successful | Tokens | Wall (s) | End-to-end tok/s | Decode tok/s |",
                      "|---:|---:|---:|---:|---:|---:|"])
        for r in report["concurrent_decode"]:
            lines.append(f"| {r['concurrency']} | {r['ok_streams']} | {r['total_completion_tokens']} "
                         f"| {r['wall_time_s']:.2f} | {r['aggregate_e2e_tok_s']:.2f} "
                         f"| {r['aggregate_pure_decode_tok_s']:.2f} |")

    acc = report.get("accuracy") or []
    if acc:
        passed_n = sum(1 for r in acc if r["passed"])
        lines.append("")
        lines.append(f"## (e) Deterministic Accuracy (`temperature=0`): **{passed_n}/{len(acc)} Passed**")
        lines.append("| Check | Status | Prompt Toks | TTFT (ms) | Decode (tok/s) | Verification Detail |")
        lines.append("|---|---|---:|---:|---:|---|")
        for r in acc:
            st = "PASS" if r["passed"] else "FAIL"
            lines.append(
                f"| `{r['check']}` | **{st}** | {r['prompt_tokens']} | {r['ttft_ms']:.2f} | {r['decode_tok_s']:.2f} | {r['detail']} |"
            )

    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Built-in Ephemeral Mock OpenAI Server (`--self-test`, 0 GPU Memory)
# ---------------------------------------------------------------------------

def run_ephemeral_self_test() -> int:
    """Spins up an in-process mock OpenAI SSE server and exercises all 5 benchmark suites."""

    class MockOpenAIHandler(BaseHTTPRequestHandler):
        prefix_seen: set[str] = set()
        lock = threading.Lock()

        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:  # noqa: N802
            if self.path.startswith("/health"):
                body = json.dumps({"loaded": True, "status": "ok"}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path.startswith("/v1/models"):
                body = json.dumps({"data": [{"id": "qwen4-35b-a3b"}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            if self.path == "/tokenize":
                body = json.dumps({"tokens": [1] * int(len(req["content"]) / 4.15)}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            msgs = req.get("messages") or []
            user_text = msgs[-1].get("content", "") if msgs else ""
            max_toks = int(req.get("max_tokens", 32))
            effort = req.get("reasoning_effort", "none")

            prompt_toks = max(1, int(round(len(user_text) / 4.15)))
            prefix_key = user_text[:256]
            with self.lock:
                cached_toks = max(0, prompt_toks - 8) if prefix_key in self.prefix_seen else 0
                self.prefix_seen.add(prefix_key)

            # Craft deterministic accurate responses for accuracy checks
            if "17 + 25" in user_text:
                tokens = ["42"]
            elif "(347 * 29)" in user_text:
                tokens = ["9676"]
            elif "longest_unique_sublen" in user_text:
                code_lines = [
                    "def longest_unique_sublen(s: str) -> int:\n",
                    "    seen = {}\n",
                    "    left = best = 0\n",
                    "    for i, c in enumerate(s):\n",
                    "        if c in seen and seen[c] >= left:\n",
                    "            left = seen[c] + 1\n",
                    "        seen[c] = i\n",
                    "        best = max(best, i - left + 1)\n",
                    "    return best\n",
                ]
                tokens = code_lines
            elif "Who sits in seat 2?" in user_text:
                tokens = ["ANSWER: Bob"]
            elif "vault verification token for Node-17" in user_text:
                tokens = ["BLACKWELL-SPARK-73941-OMEGA"]
            else:
                n_gen = min(max_toks, 16)
                tokens = [f"tok{i} " for i in range(n_gen)]

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()

            if effort not in (None, "none", "off") and len(tokens) > 1:
                rchunk = {
                    "choices": [{"index": 0, "delta": {"reasoning_content": "thinking... "}, "finish_reason": None}]
                }
                self.wfile.write(f"data: {json.dumps(rchunk)}\n\n".encode("utf-8"))

            for idx, piece in enumerate(tokens[:max_toks]):
                chunk = {
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"content": piece},
                            "finish_reason": "stop" if idx + 1 == len(tokens[:max_toks]) else None,
                        }
                    ]
                }
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                self.wfile.flush()

            if req.get("stream_options", {}).get("include_usage"):
                uchunk = {
                    "choices": [],
                    "usage": {
                        "prompt_tokens": prompt_toks,
                        "completion_tokens": len(tokens[:max_toks]),
                        "prompt_tokens_details": {"cached_tokens": cached_toks},
                    },
                }
                self.wfile.write(f"data: {json.dumps(uchunk)}\n\n".encode("utf-8"))
            if req.get("test_partial"):
                return
            if req.get("test_error"):
                self.wfile.write(b'data: {"error":{"message":"interrupted"}}\n\n')
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    srv = ThreadingHTTPServer(("127.0.0.1", 0), MockOpenAIHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    url = f"http://127.0.0.1:{port}"

    try:
        cmd = report_command('/bin/example --model "/packs/large model" --api-key fake --max-running 8')
        assert shlex.split(cmd) == ["example", "--model", "large model", "--api-key", "[redacted]", "--max-running", "8"]
        assert "--api-key=[redacted]" in report_command("example --api-key=fake")
        ready, _ = check_server_health(url)
        assert ready, "Mock server health check failed"
        strict = stream_chat_completion(url, "mock", [{"role": "user", "content": "strict"}],
                                        strict_usage=True)
        assert strict.ok and strict.counted_tokens and strict.total_ms >= strict.ttft_ms
        missing = stream_chat_completion(url, "mock", [{"role": "user", "content": "missing"}],
                                         strict_usage=True, include_usage=False)
        assert not missing.ok and missing.error
        for failure in ("test_partial", "test_error"):
            partial = stream_chat_completion(url, "mock", [{"role": "user", "content": "partial"}],
                                             extra_body={failure: True})
            assert not partial.ok and partial.error
        cpt = calibrate_chars_per_token(url, "qwen4-35b-a3b")
        pre = run_prefill_suite(url, "qwen4-35b-a3b", [512, 4096], cpt)
        assert len(pre) == 4 and all(r["ok"] for r in pre), f"Prefill suite failed: {pre}"
        assert pre[1]["cached_tokens"] > 0, f"Prefix cache tracking failed: {pre[1]}"

        dec = run_single_stream_decode_suite(url, "qwen4-35b-a3b", cpt, scale_tokens=0.05)
        assert len(dec) == 5 and all(r["ok"] for r in dec), f"Decode suite failed: {dec}"
        assert all(round(r["completion_tokens"] / r["total_wall_s"], 2) == r["e2e_tok_s"] for r in dec)
        sample = [dict(ok=True, completion_tokens=20, total_wall_s=t, e2e_tok_s=20/t, decode_tok_s=30)
                  for t in (1, 4)]
        means = single_stream_summary(sample)
        assert means["geomean_e2e_tok_s"] == 10 and means["aggregate_e2e_tok_s"] == 8
        assert not single_stream_summary(sample + [dict(ok=False)])
        assert "aggregate_e2e_tok_s" not in single_stream_summary([dict(sample[0], total_wall_s=None)])
        cand = dict(sample[0], completion_tokens=11, decode_ms=900, server_timings={"decode_steps": 5})
        assert step_budget(cand, sample[0]) == dict(tokens_per_step=2, ms_per_step=180,
                                                   target_ms=275, fixed_ms=100, target_ms_per_step=35)
        assert step_budget(dict(cand, decode_ms=700), sample[0])["target_ms_per_step"] == 0
        assert step_budget(cand, dict(sample[0], ok=False)) is None
        assert step_budget(sample[0], sample[1]) is None

        conc = run_concurrent_decode_suite(url, "qwen4-35b-a3b", [1, 4, 8], max_tokens_per_stream=16)
        assert len(conc) == 3 and all(r["failed_streams"] == 0 for r in conc), f"Concurrent failed: {conc}"

        acc = run_accuracy_suite(url, "qwen4-35b-a3b", cpt, needle_tokens=1024)
        assert all(r["passed"] for r in acc), f"Accuracy validator failed: {acc}"

        baseline = json.load(open(DEFAULT_BASELINE_JSON, "r", encoding="utf-8")) if os.path.exists(DEFAULT_BASELINE_JSON) else None
        rep = {
            "label": "self-test-mock",
            "timestamp": utc_timestamp(),
            "mode": "self-test",
            "target": url,
            "load_and_memory": {"cold_load_time_s": 0.42, "peak_rss_gib": 33.4, "peak_gpu_gib": 33.1, "peak_uma_delta_gib": 33.5},
            "prefill": pre,
            "single_stream_decode": dec,
            "concurrent_decode": conc,
            "accuracy": acc,
        }
        md = build_comparison_markdown(rep, baseline)
        assert "5/5 Passed" in md
        for table in (md, build_live_head_to_head_markdown(rep, rep)):
            assert all(term in table for term in ("E2E", "Geometric mean", "Aggregate", "long_ctx_12k_decode"))
        assert "Historical context" not in build_comparison_markdown(rep, None)
        # Legacy /v1/models readiness was observed while the model was starting.
        # Its load time must not leak into the loaded-to-loaded comparison.
        old = dict(rep, mode="managed-http", health={"status": "starting"})
        ready = dict(rep, mode="managed-http", load_and_memory={"ready_load_time_s": 1.25})
        assert "Ready Load Time" not in build_live_head_to_head_markdown(old, ready)
        slow = dict(ready, load_and_memory={"ready_load_time_s": 15.0})
        assert "12.00x" in build_live_head_to_head_markdown(slow, ready)
        print("[self-test] PASS: health, prefill (cold+cached), 5 decode categories, C=1..8 concurrency, 5/5 accuracy checks, and Markdown comparison generator verified.")
        return 0
    finally:
        srv.shutdown()
        srv.server_close()


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description="superfast-blackwell Head-to-Head Benchmark Harness")
    parser.add_argument("--self-test", action="store_true", help="Run zero-GPU in-process verification of all suites")
    parser.add_argument("--mode", choices=["http", "managed-http", "cli", "diff"], default="http")
    parser.add_argument("--label", default="superfast-blackwell", help="Engine label for reports")
    parser.add_argument("--url", default="http://127.0.0.1:8000", help="OpenAI-compatible server base URL")
    parser.add_argument("--model", default="qwen4-35b-a3b", help="Model alias")
    parser.add_argument("--server-cmd", default="", help="Command to launch server in --mode managed-http")
    parser.add_argument("--startup-timeout", type=float, default=180.0, help="Managed server startup timeout (s)")
    parser.add_argument("--cli-cmd", default="", help="CLI benchmark runner command in --mode cli")
    parser.add_argument(
        "--suites",
        default="all",
        help="Comma-separated suites: all or subset of load,prefill,decode,concurrent,accuracy",
    )
    parser.add_argument("--prefill-lengths", default="512,4096,16384,32768", help="Prefill token lengths")
    parser.add_argument("--concurrencies", default="1,4,8,16,32", help="Concurrency levels for multi-stream suite")
    parser.add_argument("--concurrent-max-tokens", type=int, default=256, help="Max tokens per concurrent stream")
    parser.add_argument("--decode-scale", type=float, default=1.0, help="Scale max_tokens in single-stream decode")
    parser.add_argument("--needle-tokens", type=int, default=16500, help="Haystack size in tokens for 16K+ NIAH check")
    parser.add_argument("--baseline-json", default=None, help="Basalt baseline JSON for comparison")
    parser.add_argument("--out-json", default="", help="Write full structured JSON report to path")
    parser.add_argument("--out-md", default="", help="Write Markdown comparison table to path")
    parser.add_argument("--diff-a", default="", help="First result JSON for --mode diff (baseline)")
    parser.add_argument("--diff-b", default="", help="Second result JSON for --mode diff (candidate)")
    args = parser.parse_args()

    if args.self_test:
        return run_ephemeral_self_test()

    if args.mode == "diff":
        if not args.diff_a or not args.diff_b:
            parser.error("--mode diff requires --diff-a and --diff-b")
        with open(args.diff_a, "r", encoding="utf-8") as fa:
            ja = json.load(fa)
        with open(args.diff_b, "r", encoding="utf-8") as fb:
            jb = json.load(fb)
        if "basalt_historical_metrics" in ja:
            md = build_comparison_markdown(jb, ja)
        else:
            md = build_live_head_to_head_markdown(ja, jb)
        print(md)
        if args.out_md:
            os.makedirs(os.path.dirname(os.path.abspath(args.out_md)), exist_ok=True)
            with open(args.out_md, "w", encoding="utf-8") as f:
                f.write(md)
        return 0

    baseline: dict[str, Any] | None = None
    if args.baseline_json and os.path.exists(args.baseline_json):
        with open(args.baseline_json, "r", encoding="utf-8") as f:
            baseline = json.load(f)

    if args.mode == "cli":
        if not args.cli_cmd:
            parser.error("--mode cli requires --cli-cmd")
        cli_rep = run_cli_benchmark(args.cli_cmd)
        cli_rep["label"] = args.label
        cli_rep["timestamp"] = utc_timestamp()
        cli_rep["target"] = cli_rep["command"]
        if args.out_json:
            os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
            with open(args.out_json, "w", encoding="utf-8") as f:
                json.dump(cli_rep, f, indent=2, ensure_ascii=False)
        print(json.dumps(cli_rep, indent=2, ensure_ascii=False))
        return 0 if cli_rep["returncode"] == 0 else 1

    wanted = (
        {"load", "prefill", "decode", "concurrent", "accuracy"}
        if args.suites == "all"
        else {s.strip().lower() for s in args.suites.split(",") if s.strip()}
    )
    prefill_lens = [int(x) for x in args.prefill_lengths.split(",") if x.strip()]
    conc_levels = [int(x) for x in args.concurrencies.split(",") if x.strip()]

    report: dict[str, Any] = {
        "label": args.label,
        "timestamp": utc_timestamp(),
        "mode": args.mode,
        "target": args.url,
        "model": args.model,
    }

    def execute_http_suites(mgr: ManagedServer | None) -> None:
        ready, health_meta = check_server_health(args.url, timeout=5.0)
        if not ready:
            raise RuntimeError(f"Server at {args.url} is not reachable or not loaded.")
        report["health"] = health_meta

        if mgr is not None:
            report["load_and_memory"] = {
                "ready_load_time_s": round(mgr.load_time_s, 3),
                "readiness": "HTTP 200 /health loaded=true",
                "server_command": report_command(mgr.cmd),
                "peak_rss_gib": round(mgr.peak_rss_gib, 2),
                "peak_gpu_gib": round(mgr.peak_gpu_gib, 2),
                "peak_uma_delta_gib": round(mgr.uma_delta_gib, 2),
            }
        elif "load" in wanted:
            heavy = query_gpu_compute_processes()
            gpu_gib = sum(p["gpu_mib"] for p in heavy) / 1024.0
            report["load_and_memory"] = {
                "cold_load_time_s": None,
                "peak_rss_gib": 0.0,
                "peak_gpu_gib": round(gpu_gib, 2),
                "peak_uma_delta_gib": round(read_mem_used_gib(), 2),
            }

        cpt = calibrate_chars_per_token(args.url, args.model)
        report["calibrated_chars_per_token"] = round(cpt, 3)

        if "prefill" in wanted:
            print(f"[bench] Running Suite (b) Prefill & TTFT across {prefill_lens}...", flush=True)
            report["prefill"] = run_prefill_suite(args.url, args.model, prefill_lens, cpt)

        if "decode" in wanted:
            print("[bench] Running Suite (c) Single-stream decode (5 categories)...", flush=True)
            report["single_stream_decode"] = run_single_stream_decode_suite(
                args.url, args.model, cpt, scale_tokens=args.decode_scale
            )
            report["single_stream_summary"] = single_stream_summary(report["single_stream_decode"])

        if "concurrent" in wanted:
            print(f"[bench] Running Suite (d) Multi-stream concurrency {conc_levels}...", flush=True)
            report["concurrent_decode"] = run_concurrent_decode_suite(
                args.url, args.model, conc_levels, max_tokens_per_stream=args.concurrent_max_tokens
            )

        if "accuracy" in wanted:
            print("[bench] Running Suite (e) Deterministic accuracy (temp=0)...", flush=True)
            report["accuracy"] = run_accuracy_suite(
                args.url, args.model, cpt, needle_tokens=args.needle_tokens
            )

        if mgr is not None:
            report["load_and_memory"]["startup_slots"] = mgr.startup_slots()
            report["load_and_memory"]["peak_rss_gib"] = round(mgr.peak_rss_gib, 2)
            report["load_and_memory"]["peak_gpu_gib"] = round(mgr.peak_gpu_gib, 2)
            report["load_and_memory"]["peak_uma_delta_gib"] = round(mgr.uma_delta_gib, 2)

    if args.mode == "managed-http":
        if not args.server_cmd:
            parser.error("--mode managed-http requires --server-cmd")
        with ManagedServer(args.server_cmd, args.url, startup_timeout_s=args.startup_timeout) as mgr:
            execute_http_suites(mgr)
    else:
        execute_http_suites(None)

    md = build_comparison_markdown(report, baseline)
    print("\n" + md)

    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f"[bench] Saved JSON report -> {args.out_json}")

    if args.out_md:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_md)), exist_ok=True)
        with open(args.out_md, "w", encoding="utf-8") as f:
            f.write(md)
        print(f"[bench] Saved Markdown report -> {args.out_md}")

    if any(not row["ok"] for key in ("prefill", "single_stream_decode") for row in report.get(key, [])) or any(row["failed_streams"] for row in report.get("concurrent_decode", [])):
        return 1
    acc_list = report.get("accuracy") or []
    if acc_list and not all(r["passed"] for r in acc_list):
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
