#!/usr/bin/env python3
"""T30b real WeMM service workload driver for external IOReport tracing via ane_trace.

Starts ghost-ane-embed with an explicit --ane-quant mode (default w8a8), waits for
/health 200, waits in the loaded idle state, sends real short-text embeddings,
then stops it with SIGTERM. Run under build/ane_trace -- <python> this.py ...
"""
from __future__ import annotations

import argparse
import http.client
import json
import os
import socket
import subprocess
import sys
import time


def reserve_port():
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


def request(port, method, path, body=None, timeout=120):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    headers = {}
    payload = None
    if body is not None:
        payload = body.encode()
        headers = {"Content-Type": "application/json", "Content-Length": str(len(payload))}
    conn.request(method, path, body=payload, headers=headers)
    response = conn.getresponse()
    data = response.read().decode("utf-8", "replace")
    status = response.status
    conn.close()
    return status, data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--log", required=True)
    parser.add_argument("--ane-quant", default="w8a8")
    parser.add_argument("--requests-per-case", type=int, default=10)
    parser.add_argument("--ready-idle-ms", type=int, default=1500)
    args = parser.parse_args()
    cases = ["hello world", "微信多模态嵌入模型", "GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。"]
    port = reserve_port()
    env = dict(os.environ)
    env.pop("GHOSTANE_ANE_LIBRARY_PATH", None)
    log_file = open(args.log, "w", encoding="utf-8")
    proc = subprocess.Popen(
        [args.exe, "-m", args.model_dir, "--host", "127.0.0.1", "--port", str(port),
         "--cache-dir", args.cache_dir, "--ane-quant", args.ane_quant],
        stdout=log_file, stderr=subprocess.STDOUT, env=env)
    started = time.perf_counter()
    try:
        while True:
            if proc.poll() is not None:
                print(f"trace workload: service exited early code={proc.returncode}", file=sys.stderr)
                return 1
            try:
                status, body = request(port, "GET", "/health", timeout=5)
                if status == 200 and "ok" in body:
                    break
            except OSError:
                pass
            if time.perf_counter() - started > 600:
                print("trace workload: service readiness timeout", file=sys.stderr)
                return 1
            time.sleep(0.05)
        ready_ms = (time.perf_counter() - started) * 1000
        print(f"trace workload: ready_ms={ready_ms:.1f} port={port} ane_quant={args.ane_quant}", flush=True)
        time.sleep(args.ready_idle_ms / 1000.0)
        ok = 0
        for i in range(args.requests_per_case):
            for text in cases:
                status, body = request(port, "POST", "/v1/embeddings", json.dumps({"input": text}, ensure_ascii=False))
                if status == 200 and '"embedding"' in body:
                    ok += 1
                else:
                    print(f"trace workload: request failed status={status} body={body[:200]}", file=sys.stderr)
        status, body = request(port, "POST", "/v1/embeddings", json.dumps({"input": "word " * 80}))
        print(f"trace workload: ok_embeddings={ok} rejected_status={status} total_wall_ms={(time.perf_counter()-started)*1000:.1f}", flush=True)
        return 0 if ok == len(cases) * args.requests_per_case and status == 400 else 1
    finally:
        if proc.poll() is None:
            proc.terminate()
        try:
            code = proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            code = proc.wait()
        log_file.close()
        print(f"trace workload: service_exit={code}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
