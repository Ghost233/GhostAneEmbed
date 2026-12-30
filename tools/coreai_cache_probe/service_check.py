"""Use a dedicated loopback process and compare seven real token lengths."""

import json
import math
import pathlib
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from contextlib import closing

exe, model, output, baseline, *options = sys.argv[1:]
reference = json.loads(pathlib.Path(baseline).read_text()) if baseline != "-" else None
if pathlib.Path(output + ".json").exists():
    raise SystemExit("Choose an unused output path")
with closing(socket.socket()) as s:
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
url = f"http://127.0.0.1:{port}"


def request(path, data=None):
    body = None if data is None else json.dumps(data).encode()
    req = urllib.request.Request(
        url + path, data=body, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=90) as r:
        return json.load(r)


start = time.monotonic()
with open(output + ".log", "x") as log:
    p = subprocess.Popen(
        [
            exe,
            "--embedding",
            "--metrics",
            "--model",
            model,
            "--alias",
            "cache-validation",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--ctx-size",
            "8192",
            "--parallel",
            "4",
            *options,
        ],
        stdout=log,
        stderr=subprocess.STDOUT,
    )
    try:
        while p.poll() is None and time.monotonic() - start < 3600:
            try:
                request("/health")
                break
            except OSError:
                time.sleep(0.2)
        else:
            raise RuntimeError(f"startup failed: {p.poll()}")
        print("ready", p.pid, time.monotonic() - start, flush=True)
        props = request("/props")
        assert [x["tokens"] for x in props["length_buckets"]] == [
            64,
            512,
            768,
            3072,
            4096,
            6144,
            8192,
        ]
        results = {}
        for total in [32, 256, 700, 2000, 3500, 5600, 8192]:
            count = total - 2
            for attempt in range(3):
                text = " hello" * count
                actual = len(request("/tokenize", {"content": text})["tokens"])
                if actual == total:
                    break
                count += total - actual
            assert actual == total, (actual, total)
            tick = time.monotonic()
            data = request(
                "/v1/embeddings", {"input": text, "model": "cache-validation"}
            )
            elapsed = time.monotonic() - tick
            vec = data["data"][0]["embedding"]
            norm = math.sqrt(sum(x * x for x in vec))
            print(total, elapsed, norm, data.get("usage"), flush=True)
            assert (
                len(vec) == 768
                and abs(norm - 1) < 0.005
                and data["usage"]["prompt_tokens"] == total
            )
            if reference is not None:
                ref = reference[str(total)]
                assert len(ref) == len(vec)
                cos = sum(a * b for a, b in zip(ref, vec)) / (
                    norm * math.sqrt(sum(x * x for x in ref))
                )
                print("cosine", cos, flush=True)
                assert cos >= 0.999, (total, cos)
            results[str(total)] = vec
        pathlib.Path(output + ".json").write_text(json.dumps(results))
    finally:
        if p.poll() is None:
            p.terminate()
        try:
            p.wait(12)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
