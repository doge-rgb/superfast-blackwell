#!/usr/bin/env python3
"""Exercise the production HTTP and SSE adapters with no GPU or weights."""
import argparse
import http.client
import json
import os
import socket
import struct
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def mock_server(binary, folder, *args):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    log = folder / "server.log"
    cmd = [binary, "serve", "--mock-engine", "--host", "127.0.0.1", "--port",
           str(port), "--alias", "replay", *args]
    with log.open("wb") as out:
        proc = subprocess.Popen(cmd, stdout=out, stderr=out)

    def request(path, body=None):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            if body is None:
                conn.request("GET", path)
            else:
                conn.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
            reply = conn.getresponse()
            data = reply.read().decode()
            assert reply.status == 200, (path, reply.status, data[:400])
            if body and body.get("stream"):
                assert reply.getheader("Content-Type").startswith("text/event-stream")
                events = [s[5:].strip() for s in data.splitlines() if s.startswith("data:")]
                assert events
                if path == "/v1/chat/completions":
                    assert events.pop() == "[DONE]"
                return [json.loads(s) for s in events]
            return json.loads(data)
        finally:
            conn.close()

    try:
        for _ in range(300):
            if proc.poll() is not None:
                raise RuntimeError(log.read_text()[-1200:])
            try:
                if request("/health").get("loaded"):
                    break
            except OSError:
                pass
            time.sleep(.05)
        else:
            raise TimeoutError(log.read_text()[-1200:])
        yield request
        process = Path(f"/proc/{proc.pid}")
        maps = (process / "maps").read_text()
        assert not any(s in maps for s in ("libcuda", "libnvidia", "libpython", ".basalt"))
        for fd in (process / "fd").iterdir():
            try:
                assert not os.readlink(fd).startswith("/dev/nvidia")
            except FileNotFoundError:
                pass
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
                raise


def gguf_fixture(path):
    """256 GPT-2 byte spellings plus a single merged pair."""
    alphabet = [chr(i) if 33 <= i <= 126 or 161 <= i <= 172 or 174 <= i <= 255
                else "" for i in range(256)]
    missing = iter(range(256, 512))
    tokens = [s or chr(next(missing)) for s in alphabet] + ["ab"]

    def string(s):
        b = s.encode()
        return struct.pack("<Q", len(b)) + b

    def strings(key, items):
        return string(key) + struct.pack("<IIQ", 9, 8, len(items)) + b"".join(map(string, items))

    path.write_bytes(struct.pack("<4sIQQ", b"GGUF", 3, 0, 6)
                     + string("general.alignment") + struct.pack("<II", 4, 32)
                     + string("tokenizer.ggml.model") + struct.pack("<I", 8) + string("gpt2")
                     + string("tokenizer.ggml.pre") + struct.pack("<I", 8) + string("qwen4")
                     + strings("tokenizer.ggml.tokens", tokens)
                     + string("tokenizer.ggml.token_type") + struct.pack("<IIQ", 9, 5, len(tokens))
                     + struct.pack("<i", 1) * len(tokens)
                     + strings("tokenizer.ggml.merges", ["a b"]))


CHAT, MSG, RESP = "/v1/chat/completions", "/v1/messages", "/v1/responses"
TEXT = "Hello 世界!"
COMMON = dict(model="replay", messages=[dict(role="user", content="Weather?")], max_tokens=128)
SCHEMA = dict(type="object", properties={"city": {"type": "string"}})
TOOL = dict(name="weather", description="Weather", parameters=SCHEMA)
ARGS = dict(city="Tokyo")


def protocols(request, tools=False):
    chat = dict(COMMON, reasoning_effort="none")
    msg = dict(COMMON, thinking={"type": "disabled"})
    resp = dict(model="replay", input="Weather?", max_output_tokens=128, reasoning=dict(effort="none"))
    if tools:
        chat["tools"] = [dict(type="function", function=TOOL)]
        msg["tools"] = [dict(name="weather", input_schema=SCHEMA)]
        resp["tools"] = [dict(type="function", **TOOL)]
    choice = request(CHAT, chat)["choices"][0]
    message = request(MSG, msg)
    response = request(RESP, resp)
    deltas = [c["delta"] for ev in request(CHAT, dict(chat, stream=True)) for c in ev["choices"]]
    blocks = request(MSG, dict(msg, stream=True))
    events = request(RESP, dict(resp, stream=True))
    assert blocks[-1]["type"] == "message_stop"
    assert events[-1]["type"] == "response.completed"
    if tools:
        assert choice["finish_reason"] == "tool_calls"
        fn = choice["message"]["tool_calls"][0]["function"]
        assert fn["name"] == "weather" and json.loads(fn["arguments"]) == ARGS
        assert message["stop_reason"] == "tool_use" and message["content"][0]["input"] == ARGS
        assert response["output"][0]["type"] == "function_call"
        assert json.loads(response["output"][0]["arguments"]) == ARGS
        fragments = [c["function"] for d in deltas for c in d.get("tool_calls", [])]
        assert fragments[0]["name"] == "weather"
        assert json.loads("".join(f.get("arguments", "") for f in fragments)) == ARGS
        assert json.loads("".join(b.get("delta", {}).get("partial_json", "") for b in blocks)) == ARGS
        assert json.loads("".join(e["delta"] for e in events
                                  if e["type"] == "response.function_call_arguments.delta")) == ARGS
    else:
        assert choice["message"]["content"] == TEXT
        assert message["content"][0]["text"] == TEXT
        assert response["output_text"] == TEXT
        assert "".join(d.get("content", "") for d in deltas) == TEXT
        assert "".join(b.get("delta", {}).get("text", "") for b in blocks) == TEXT
        assert "".join(e["delta"] for e in events if e["type"] == "response.output_text.delta") == TEXT


def test(args, folder):
    plain = folder / "test.txt"
    plain.write_text("abc")
    script = folder / "sequence.json"
    script.write_text(json.dumps({"responses": [TEXT] * 6 + [
        {"tool_calls": [{"function": {"name": "weather", "arguments": ARGS}}]}]}))
    with mock_server(args.binary, folder, "--script", "one", "--script", plain,
                     "--script", "@" + str(script)) as request:
        ids = request("/tokenize", dict(content=TEXT))["tokens"]
        assert ids == list(TEXT.encode()) and request("/detokenize", dict(tokens=ids))["content"] == TEXT
        assert request("/tokenize", dict(content="</think>", parse_special=True))["tokens"] == [248069]
        assert request(CHAT, COMMON)["choices"][0]["message"]["content"] == "one"
        short = request(CHAT, dict(COMMON, max_tokens=2, reasoning_effort="none"))["choices"][0]
        assert short["message"]["content"] == "ab" and short["finish_reason"] == "length"
        protocols(request)
        protocols(request, tools=True)
        forced = request(CHAT, dict(COMMON, tools=[dict(type="function", function=TOOL)],
                                    tool_choice=dict(type="function", function=dict(name="weather"))))
        args_json = forced["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]
        assert json.loads(args_json) == ARGS

    gguf = folder / "test.gguf"
    gguf_fixture(gguf)
    with mock_server(args.binary, folder, "--tokenizer", gguf) as request:
        assert request("/tokenize", dict(content="ab"))["tokens"] == [256]
        assert request("/detokenize", dict(tokens=[256]))["content"] == "ab"

    # Multi-worker replay must not reuse a busy slot or consume a script twice.
    replies = [f"answer {n}" for n in range(20)]
    script.write_text(json.dumps(replies))
    with mock_server(args.binary, folder, "--max-running", "2", "--script", script) as request:
        def chat(_):
            result = request(CHAT, dict(COMMON, reasoning_effort="none"))
            return result["choices"][0]["message"]["content"]
        with ThreadPoolExecutor(8) as pool:
            assert sorted(pool.map(chat, range(len(replies)))) == sorted(replies)
        assert chat(0) == replies[-1]

    gguf.write_bytes(gguf.read_bytes()[:-1])
    script.write_text('{"responses":[]}')
    for flag, path, needle in (("--tokenizer", gguf, "GGUF"), ("--script", script, "--script")):
        cmd = [args.binary, "serve", "--mock-engine", flag, path]
        error = subprocess.run(cmd, capture_output=True, timeout=10, text=True)
        assert error.returncode and needle in error.stderr, error.stderr

    if args.tokenizer:
        with mock_server(args.binary, folder, "--tokenizer", args.tokenizer, "--script", TEXT) as request:
            ids = request("/tokenize", dict(content=TEXT))["tokens"]
            assert len(ids) < len(TEXT.encode())
            assert request("/detokenize", dict(tokens=ids))["content"] == TEXT
            protocols(request)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", nargs="?", default="bin/superfast")
    parser.add_argument("--tokenizer", help="Also read a standalone Qwen4 .basalt or GGUF vocabulary")
    work = Path("build/codex_collab/r6mock")
    work.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        test(parser.parse_args(), Path(tmp))
    print("round6_mock PASS")
