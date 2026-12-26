#!/usr/bin/env python3
"""End-to-end checks for a live local Superfast server. No model loading or tool execution
by the HTTP fixtures. Optional local CLI checks use Claude Read and a read-only Codex shell.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
HOST = "http://127.0.0.1:8000"
MODEL = "qwen4-35b-a3b"
API_KEY = os.environ.get("SF_API_KEY") or "local"
MESSAGES = "/v1/messages"
CHAT = "/v1/chat/completions"
RESPONSES = "/v1/responses"
CLIENT = urllib.request.build_opener(urllib.request.ProxyHandler({}))
BASE = {"model": MODEL, "temperature": 0, "max_tokens": 768}
ASK = "Call get_badge once with slot 42. Then return the badge code from its result verbatim."
BADGE = {"name": "get_badge", "description": "Look up the badge code for an integer slot.",
         "input_schema": {"type": "object", "properties": {"slot": {"type": "integer"}},
                          "required": ["slot"], "additionalProperties": False}}
FUNCTION = {"name": BADGE["name"], "description": BADGE["description"], "parameters": BADGE["input_schema"]}
VALUE = "RAIN-5842-ALPHA"


def require(condition, why):
    if not condition:
        raise AssertionError(why)


def request(path, body=None):
    headers = {"Content-Type": "application/json", "anthropic-version": "2023-06-01",
               "anthropic-beta": "interleaved-thinking-2025-05-14,claude-code-20250219"}
    if path.startswith(MESSAGES):
        headers["x-api-key"] = API_KEY
    else:
        headers["Authorization"] = f"Bearer {API_KEY}"
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(HOST + path, data, headers)
    try:
        with CLIENT.open(req, timeout=150) as r:
            if not body or not body.get("stream"):
                return json.load(r)
            require(r.headers.get_content_type() == "text/event-stream", "Expected SSE")
            events, name, done = [], None, False
            for raw in r:
                line = raw.decode().rstrip("\r\n")
                if line.startswith("event:"):
                    name = line[6:].strip()
                if line.startswith("data:"):
                    payload = line[5:].lstrip()
                    if payload == "[DONE]":
                        done = True
                        continue
                    obj = json.loads(payload)
                    if path != CHAT:
                        require(name == obj["type"], f"Event mismatch {name}")
                    require("error" not in obj, f"Stream error in {name}")
                    events.append(obj)
                    name = None
            if path == CHAT:
                require(done, "Missing [DONE]")
            return events
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"{path} HTTP {e.code} {e.read(320).decode(errors='replace')}") from e


def anthropic(body):
    count = request(MESSAGES + "/count_tokens", {k: v for k, v in body.items() if k != "stream"})["input_tokens"]
    result = request(MESSAGES, body)
    if body.get("stream"):
        require(result[0]["type"] == "message_start" and result[1]["type"] == "ping", "Anthropic start")
        require([x["type"] for x in result[-2:]] == ["message_delta", "message_stop"], "Anthropic end")
        message = result[0]["message"]
        require(message["usage"]["output_tokens"] == 0, "Nonzero initial output")
        blocks = message["content"]
        idx = None
        for e in result[2:-2]:
            if e["type"] == "ping":
                continue
            if e["type"] == "content_block_start":
                require(idx is None and e["index"] == len(blocks), "Unexpected content index")
                idx = e["index"]
                blocks.append(e["content_block"])
                raw = ""
            elif e["type"] == "content_block_delta":
                require(idx is not None and idx == e["index"], "Delta outside block")
                d = e["delta"]
                if d["type"] == "input_json_delta":
                    raw += d["partial_json"]
                else:
                    key = {"thinking_delta": "thinking", "signature_delta": "signature",
                           "text_delta": "text"}[d["type"]]
                    blocks[idx][key] = blocks[idx].get(key, "") + d[key]
            else:
                require(e["type"] == "content_block_stop" and idx == e["index"], "Unbalanced block")
                if blocks[idx]["type"] == "tool_use":
                    blocks[idx]["input"] = json.loads(raw)
                idx = None
        require(idx is None, "Unclosed block")
        message.update(result[-2]["delta"])
        message["usage"].update(result[-2]["usage"])
    else:
        message = result
    require(message["model"] == body["model"] and message["role"] == "assistant", "Anthropic alias or role")
    u = message["usage"]
    require(u["input_tokens"] + u.get("cache_read_input_tokens", 0) + u.get("cache_creation_input_tokens", 0)
            == count and u["output_tokens"] > 0, f"Count mismatch {count} vs {u}")
    blocks = message["content"]
    for b in blocks:
        if b["type"] == "thinking":
            require(b["signature"] == "sf-qwen4-sig-v1" and b["thinking"].strip(), "Invalid thinking")
        if b["type"] == "text":
            require(b["text"].strip(), "Whitespace-only text")
    calls = [b for b in blocks if b["type"] == "tool_use"]
    require(message["stop_reason"] == ("tool_use" if calls else "end_turn"), "Anthropic finish")
    require(len(set(c["id"] for c in calls)) == len(calls), "Repeated tool ID")
    return blocks, calls


def messages_loop(stream, thinking=False):
    history = [{"role": "user", "content": ASK}]
    body = dict(BASE, model="claude-sonnet-4-5", messages=history, stream=stream,
                system=[{"type": "text", "text": "Use the tools as requested.", "cache_control": {"type": "ephemeral"}}],
                tools=[BADGE], thinking={"type": "enabled", "budget_tokens": 256} if thinking else {"type": "disabled"},
                tool_choice={"type": "auto"} if thinking else {"type": "tool", "name": "get_badge"})
    blocks, calls = anthropic(body)
    require(len(calls) == 1 and calls[0]["name"] == "get_badge" and calls[0]["input"] == {"slot": 42},
            f"Unexpected badge call {calls}")
    if thinking:
        require(any(b["type"] == "thinking" for b in blocks), "No thinking block on auto tool request")
    history.extend([{"role": "assistant", "content": blocks},
                    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": calls[0]["id"],
                                                   "content": [{"type": "text", "text": VALUE}], "is_error": False}]}])
    body.update(tool_choice={"type": "none"}, thinking={"type": "disabled"})
    final, calls = anthropic(body)
    require(not calls and VALUE in "".join(b.get("text", "") for b in final), "Badge result missing")


def parallel():
    prompt = ("Make exactly two separate get_badge calls in parallel in this turn. "
              "One call for slot 12 and another for slot 37. After the results report the codes and any errors.")
    messages = [{"role": "user", "content": prompt}]
    body = dict(BASE, messages=messages, stream=True, tools=[BADGE], tool_choice={"type": "any"},
                thinking={"type": "disabled"})
    blocks, calls = anthropic(body)
    require(len(calls) == 2 and sorted(c["input"]["slot"] for c in calls) == [12, 37], f"Parallel calls {calls}")
    results = [{"type": "tool_result", "tool_use_id": c["id"], "is_error": i == 1,
                "content": "Error: missing slot" if i else VALUE} for i, c in enumerate(calls)]
    messages.extend([{"role": "assistant", "content": blocks}, {"role": "user", "content": results}])
    final, calls = anthropic(dict(body, tool_choice={"type": "none"}))
    require(not calls and VALUE in "".join(b.get("text", "") for b in final), "Missing parallel result")


def edit():
    code = 'def render():\n    return "<tag>hello</tag>"'
    tool = {"name": "Edit", "description": "Replace the entire buffer with new_string, verbatim.",
            "input_schema": {"type": "object", "properties": {"new_string": {"type": "string"}},
                             "required": ["new_string"]}}
    prompt = "Use Edit with new_string exactly as below, preserving indentation and double quotes. No markdown.\n" + code
    _, calls = anthropic(dict(BASE, messages=[{"role": "user", "content": prompt}], tools=[tool],
                               tool_choice={"type": "tool", "name": "Edit"}, stream=True))
    require(len(calls) == 1 and calls[0]["name"] == "Edit" and calls[0]["input"]["new_string"] == code,
            f"Multiline edit changed {calls}")


def typed():
    params = {"size": {"type": ["integer", "null"]}, "ratio": {"type": "number"},
              "ok": {"type": "boolean"}, "tags": {"type": "array", "items": {"type": "integer"}},
              "meta": {"type": "object", "properties": {"id": {"type": "integer"}}},
              "label": {"type": "string"}}
    tool = {"name": "record", "description": "Record the supplied fields exactly.",
            "input_schema": {"type": "object", "properties": params, "required": list(params)}}
    expected = {"size": 42, "ratio": 0.5, "ok": True, "tags": [1, 2], "meta": {"id": 7}, "label": "007"}
    prompt = "Use record with precisely these arguments. Preserve all string values.\n" + json.dumps(expected)
    _, calls = anthropic(dict(BASE, messages=[{"role": "user", "content": prompt}], tools=[tool],
                               tool_choice={"type": "tool", "name": "record"}, stream=True))
    args = calls[0]["input"] if len(calls) == 1 else {}
    require(args == expected and type(args["size"]) is int and args["ok"] is True, f"Typed arguments {args}")


def chat_turn(body):
    result = request(CHAT, body)
    if not body["stream"]:
        choice = result["choices"][0]
        message = choice["message"]
        stop = choice["finish_reason"]
    else:
        calls, text, stop = {}, "", None
        for event in result:
            for ch in event["choices"]:
                delta = ch["delta"]
                text += delta.get("content") or ""
                for call in delta.get("tool_calls", []):
                    item = calls.setdefault(call["index"], {"type": "function", "function": {"arguments": ""}})
                    if call.get("id"):
                        item["id"] = call["id"]
                    fn = call["function"]
                    if fn.get("name"):
                        item["function"]["name"] = fn["name"]
                    item["function"]["arguments"] += fn.get("arguments", "")
                stop = ch.get("finish_reason") or stop
        message = {"role": "assistant", "content": text or None, "tool_calls": list(calls.values())}
    require(stop == ("tool_calls" if message.get("tool_calls") else "stop"), f"Chat finish {stop}")
    return message


def chat_loop(stream):
    history = [{"role": "user", "content": ASK}]
    body = dict(BASE, messages=history, stream=stream, reasoning_effort="none", parallel_tool_calls=False,
                tools=[{"type": "function", "function": FUNCTION}],
                tool_choice="required" if stream else {"type": "function", "function": {"name": "get_badge"}})
    assistant = chat_turn(body)
    call, = assistant["tool_calls"]
    require(call["function"]["name"] == "get_badge" and json.loads(call["function"]["arguments"]) == {"slot": 42},
            f"Bad function {call}")
    history.extend([assistant, {"role": "tool", "tool_call_id": call["id"], "content": VALUE}])
    answer = chat_turn(dict(body, tool_choice="none"))
    require(VALUE in answer["content"] and not answer.get("tool_calls"), "Missing chat result")


def response_turn(body):
    events = request(RESPONSES, body)
    require(events[0]["type"] == "response.created" and events[-1]["type"] == "response.completed",
            "Responses completion")
    result = events[-1]["response"]
    for item in result["output"]:
        if item["type"] in ("custom_tool_call", "function_call"):
            k = "input" if item["type"] == "custom_tool_call" else "arguments"
            prefix = "response." + item["type"] + "_" + k
            relevant = [e for e in events if e.get("item_id") == item["id"]]
            data = "".join(e["delta"] for e in relevant if e["type"] == prefix + ".delta")
            require(data == item[k] and any(e["type"] == prefix + ".done" and e[k] == data for e in relevant),
                    f"Responses {k} delta mismatch")
            require(any(e["type"] == "response.output_item.done" and e["item"]["id"] == item["id"] for e in events),
                    "Missing output item")
    return result


def responses_loop(custom):
    patch = "*** Begin Patch\n*** Add File: example.txt\n+hello\n*** End Patch"
    tool = ({"type": "custom", "name": "apply_patch", "description": "Apply the given patch text exactly.",
             "format": {"type": "text"}} if custom else dict(FUNCTION, type="function"))
    prompt = ("Use apply_patch with the following raw input, then report the tool's confirmation code:\n" + patch
              if custom else ASK)
    body = {"model": MODEL, "stream": True, "store": True, "temperature": 0, "input": prompt,
            "reasoning": {"effort": "none"}, "max_output_tokens": 512, "tools": [tool],
            "tool_choice": {"type": tool["type"], "name": tool["name"]}}
    first = response_turn(body)
    kind = "custom_tool_call" if custom else "function_call"
    call, = [x for x in first["output"] if x["type"] == kind]
    ok = call["input"].strip() == patch if custom else json.loads(call["arguments"]) == {"slot": 42}
    require(call["name"] == tool["name"] and ok, f"Bad Responses call {call}")
    output = [{"type": kind + "_output", "call_id": call["call_id"], "output": VALUE}]
    last = response_turn(dict(body, input=output, previous_response_id=first["id"], tool_choice="none"))
    text = "".join(b.get("text", "") for item in last["output"] for b in item.get("content", []))
    require(VALUE in text and last["id"] != first["id"], "Responses lost previous turn")


def claude_read():
    cli = os.environ.get("CLAUDE_BIN") or shutil.which("claude")
    require(cli, "Set CLAUDE_BIN or install claude on PATH")
    env = dict(os.environ, ANTHROPIC_BASE_URL=HOST,
               ANTHROPIC_AUTH_TOKEN=API_KEY, ANTHROPIC_MODEL=MODEL, NO_PROXY="127.0.0.1,localhost",
               no_proxy="127.0.0.1,localhost", CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1",
               DO_NOT_TRACK="1", DISABLE_TELEMETRY="1", DISABLE_ERROR_REPORTING="1", ENABLE_TOOL_SEARCH="false")
    for key in ("ANTHROPIC_API_KEY", "CLAUDE_CODE_USE_BEDROCK", "CLAUDE_CODE_USE_VERTEX", "CLAUDE_CODE_USE_FOUNDRY"):
        env.pop(key, None)
    target = ROOT / "Makefile"
    prompt = f"Use the Read or Bash tool to read the first line of {target} and report it verbatim."
    proc = subprocess.run([str(cli), "-p", "--dangerously-skip-permissions", "--no-session-persistence",
                           "--strict-mcp-config", "--output-format", "stream-json", "--verbose",
                           "--tools", "Read", "--", prompt], env=env, cwd=ROOT, capture_output=True,
                          text=True, timeout=240, stdin=subprocess.DEVNULL)
    rows = [json.loads(s) for s in proc.stdout.splitlines() if s.startswith("{")]
    require(proc.returncode == 0 and rows, f"Claude exit {proc.returncode} {proc.stderr[:220]}")
    require("Optional API features are off after a refused request" not in proc.stdout + proc.stderr,
            "Claude disabled optional API features during the session")
    used = set()
    confirmed = False
    for row in rows:
        for b in row.get("message", {}).get("content", []):
            if not isinstance(b, dict):
                continue
            if b.get("type") == "tool_use" and b["name"] == "Read" and b["input"].get("file_path") == str(target):
                used.add(b["id"])
            if b.get("type") == "tool_result" and b.get("tool_use_id") in used and not b.get("is_error"):
                confirmed = target.read_text().splitlines()[0] in str(b["content"]) or confirmed
    require(confirmed and target.read_text().splitlines()[0] in rows[-1].get("result", ""),
            f"Expected successful Claude Read and exact Makefile first line (calls={len(used)}, read={confirmed})")


def codex_read():
    # Use a temporary provider configuration. No inherited API keys or login files.
    cli = os.environ.get("CODEX_BIN") or shutil.which("codex")
    require(cli, "Set CODEX_BIN or install codex on PATH")
    with tempfile.TemporaryDirectory() as home:
        env = {"HOME": str(Path.home()), "CODEX_HOME": home, "LANG": "C.UTF-8",
               "PATH": os.environ.get("PATH", os.defpath), "TERM": "dumb", "NO_PROXY": "127.0.0.1,localhost",
               "SF_API_KEY": API_KEY}
        provider = ('model_providers.sf_local={name="Superfast",base_url="' + HOST
                    + '/v1",wire_api="responses",env_key="SF_API_KEY"}')
        proc = subprocess.run(
            [cli, "-a", "never", "-c", 'model_provider="sf_local"', "-c", provider,
             "exec", "--ephemeral", "--web-search", "disabled", "--json", "--sandbox", "read-only",
             "--effort", "low", "-m", MODEL, "Use a shell command to run head -n 1 Makefile in this "
             "working directory. Report the first line verbatim. Make no changes."],
            stdin=subprocess.DEVNULL, env=env, cwd=ROOT, capture_output=True, text=True, timeout=180)
    require(proc.returncode == 0, f"Codex exit {proc.returncode} {proc.stderr[:240]}")
    events = [json.loads(s) for s in proc.stdout.splitlines() if s.startswith("{")]
    items = [e["item"] for e in events if e["type"] == "item.completed"]
    expected = (ROOT / "Makefile").read_text().splitlines()[0]
    require(any(i["type"] == "command_execution" and i.get("exit_code") == 0 and
                expected in i.get("aggregated_output", "") for i in items), "Expected Codex shell result")
    require(any(i["type"] == "agent_message" and expected in i["text"] for i in items), "Missing Codex reply")


def endpoints():
    health = request("/health")
    require(health["loaded"] and health["service"] == "superfast", "Not Superfast")
    require(MODEL in {v["id"] for v in request("/v1/models")["data"]}, "Missing model")
    require(request("/api/event_logging/batch", {"events": []}) == {}, "Event logging")
    require("tok_s" in request("/metrics")["history"], "Metrics")
    require("requests" in request("/api/monitor"), "Monitor")


def main():
    tests = {"endpoints": endpoints, "messages": lambda: messages_loop(False),
             "messages_stream": lambda: messages_loop(True), "thinking": lambda: messages_loop(True, True),
             "parallel": parallel, "edit": edit, "typed": typed,
             "chat": lambda: chat_loop(False), "chat_stream": lambda: chat_loop(True),
             "responses": lambda: responses_loop(False), "apply_patch": lambda: responses_loop(True)}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=list(tests) + ["claude", "codex"])
    parser.add_argument("--claude", action="store_true", help="Run a real Claude Code Read with permission prompts disabled")
    parser.add_argument("--codex", action="store_true", help="Run a read-only shell tool through the local Codex CLI")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.claude or args.only == "claude":
        tests["claude"] = claude_read
    if args.codex or args.only == "codex":
        tests["codex"] = codex_read
    if args.only:
        tests = {args.only: tests[args.only]}
    results = {}
    endpoints()
    for case, run in tests.items():
        start = time.monotonic()
        try:
            run()
        except Exception as e:
            results[case] = {"passed": False}
            print(f"FAIL {case} {type(e).__name__} {e}", file=sys.stderr, flush=True)
        else:
            results[case] = {"passed": True, "seconds": round(time.monotonic() - start, 3)}
            print(f"PASS {case}", flush=True)
    ok = sum(row["passed"] for row in results.values())
    print(f"{ok}/{len(results)} live checks passed")
    if args.report:
        args.report.write_text(json.dumps({"model": MODEL, "host": HOST, "checks": results}, indent=2) + "\n")
    return int(ok != len(results))


if __name__ == "__main__":
    raise SystemExit(main())
