#!/usr/bin/env python3
"""Optional ffmpeg/WebP integration checks for a prestarted --vision dynamic server."""
import argparse
import base64
import http.client
import json
import shutil
import subprocess
from urllib.parse import urlsplit


def fixture(webp=False):
    # The video is one second of solid red, followed by one second of blue.
    src = ["-f", "lavfi", "-i", "color=red:s=128x96:r=4:d=1"]
    if webp:
        args = ["-frames:v", "1", "-c:v", "libwebp", "-f", "webp"]
    else:
        src += ["-f", "lavfi", "-i", "color=blue:s=128x96:r=4:d=1"]
        args = ["-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0",
                "-c:v", "mpeg4", "-movflags", "frag_keyframe+empty_moov", "-f", "mp4"]
    return subprocess.run(["ffmpeg", "-loglevel", "error", "-nostdin", *src, *args, "pipe:1"],
                          check=True, timeout=15, stdout=subprocess.PIPE).stdout


def parts():
    frames = base64.b64encode(fixture()).decode()
    picture = base64.b64encode(fixture(True)).decode()
    image = {"type": "image", "source": {"type": "base64", "media_type": "image/webp", "data": picture}}
    video = {"type": "video", "source": {"type": "base64", "media_type": "video/mp4", "data": frames},
             "fps": 1, "max_frames": 4}
    data = {"type": "video_url", "video_url": {"url": f"data:video/mp4;base64,{frames}",
                                               "fps": 1, "max_frames": 4}}
    inline = {"type": "input_video", "input_video": {"format": "mp4", "data": frames}, "fps": 1}
    invalid = [dict(video, fps=0), dict(video, fps=61), dict(video, fps="1"),
               dict(video, max_frames=3), dict(video, max_frames=800),
               dict(video, max_frames=4.5), {"type": "video_url", "video_url": "data:video/mp4;base64,AAAA"}]
    return image, video, data, inline, invalid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url", help="Prestarted server URL with a video token budget of at least 128")
    parser.add_argument("--model", default="qwen4-35b-a3b")
    parser.add_argument("--api-key")
    parser.add_argument("--generate", action="store_true", help="Also check actual vision generation")
    args = parser.parse_args()
    if not shutil.which("ffmpeg"):
        print("Skipped optional WebP and video checks. ffmpeg is unavailable.")
        return
    base = urlsplit(args.url)
    if base.scheme != "http" or base.hostname not in ("localhost", "127.0.0.1", "::1"):
        parser.error("Expected a local HTTP server")

    def request(*items, invalid=False, generate=False):
        body = {"model": args.model, "max_tokens": 24, "temperature": 0,
                "messages": [{"role": "user", "content": [*items, {
                    "type": "text", "text": "List the two frame colors in order. Answer with two English color names only."
                }]}]}
        path = "/v1/messages/count_tokens"
        if generate:
            path = "/v1/chat/completions"
            body.update(reasoning_effort="none", stream=False)
        headers = {"Content-Type": "application/json"}
        if args.api_key:
            headers["Authorization"] = "Bearer " + args.api_key
        conn = http.client.HTTPConnection(base.hostname, base.port, timeout=150)
        try:
            conn.request("POST", path, json.dumps(body), headers)
            response = conn.getresponse()
            raw = response.read()
            if response.status != (400 if invalid else 200):
                raise AssertionError((path, response.status, raw[:400]))
            reply = json.loads(raw)
            if not invalid:
                return reply["choices"][0]["message"]["content"] if generate else reply["input_tokens"]
        finally:
            conn.close()

    image, video, data, inline, invalid = parts()
    text = request()
    still = request(image)
    clip = request(video)
    if not text < still < clip:
        raise AssertionError((text, still, clip))
    if request(data) != clip or request(inline) != clip or request(image, video) <= clip:
        raise AssertionError("Frame sequence or vision token count differs between input formats")
    for case in invalid:
        request(case, invalid=True)
    if args.generate:
        answer = request(data, generate=True).lower()
        if not 0 <= answer.find("red") < answer.find("blue"):
            raise AssertionError(answer)
    print(f"WebP and video checks passed. Text {text}, still {still}, clip {clip} tokens.")


if __name__ == "__main__":
    main()
