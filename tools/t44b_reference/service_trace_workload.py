#!/usr/bin/env python3
"""Real audio workload driver for external IOReport tracing via ane_trace.

T44b: starts the real ghost-ane-embed process with a WeMM GGUF language pack
(-m language.gguf) paired with the independent read-only audio GGUF resource
(-mm audio.gguf), waits for /health 200, checks /props modalities, idles in the
loaded state, sends repeated real audio requests (short tone-only, speech+text
audio-first array, 5.2 s boundary-split audio), then one text request and
SIGTERM. Run under build/ane_trace -- <python> service_trace_workload.py ... to
observe ANE hardware counters during audio requests. External tooling only.
"""
from __future__ import annotations
import argparse, http.client, json, os, socket, subprocess, sys, time
from pathlib import Path


def reserve_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p


def request(port, method, path, body=None, timeout=600):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    payload = None if body is None else json.dumps(body).encode()
    headers = {} if payload is None else {"Content-Type": "application/json", "Content-Length": str(len(payload))}
    c.request(method, path, body=payload, headers=headers); r = c.getresponse()
    data = r.read().decode("utf-8", "replace"); status = r.status; c.close()
    return status, data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", required=True); ap.add_argument("--language-gguf", required=True)
    ap.add_argument("--audio-gguf", required=True); ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--audio-dir", required=True); ap.add_argument("--log", required=True)
    ap.add_argument("--requests", type=int, default=8); ap.add_argument("--ready-idle-ms", type=int, default=1000)
    ap.add_argument("--ready-timeout-seconds", type=int, default=420)
    args = ap.parse_args(); port = reserve_port()
    env = dict(os.environ); env.pop("GHOSTANE_ANE_LIBRARY_PATH", None)
    log = open(args.log, "w", encoding="utf-8")
    cmd = [args.exe, "-m", args.language_gguf, "-mm", args.audio_gguf, "--host", "127.0.0.1",
           "--port", str(port), "--cache-dir", args.cache_dir]
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
    started = time.perf_counter()
    try:
        while True:
            if proc.poll() is not None:
                print(f"service exited early code={proc.returncode}", file=sys.stderr); return 1
            try:
                status, body = request(port, "GET", "/health", timeout=5)
                if status == 200 and "ok" in body:
                    break
            except OSError:
                pass
            if time.perf_counter() - started > args.ready_timeout_seconds:
                print("service readiness timeout", file=sys.stderr); return 1
            time.sleep(0.05)
        ready_ms = (time.perf_counter() - started) * 1000
        props_status, props_body = request(port, "GET", "/props")
        modalities = []; audio_format = None
        try:
            props = json.loads(props_body)
            modalities = props.get("modalities", [])
            audio_format = props.get("audio_resource", {}).get("format")
        except Exception:
            pass
        print(f"t44b trace workload: ready_ms={ready_ms:.1f} port={port} props_status={props_status} "
              f"modalities={modalities} audio_format={audio_format}", flush=True)
        time.sleep(args.ready_idle_ms / 1000.0)
        audio = Path(args.audio_dir).resolve()
        reqs = [
            {"input": {"audio": str(audio / "tone440_0.8s.wav")}},
            {"input": [{"audio": str(audio / "speech.wav")}, {"text": "a short spoken passage"}]},
            {"input": {"audio": str(audio / "boundary_5.2s.wav")}},
        ]
        ok = 0; walls = []
        for i in range(args.requests):
            body = reqs[i % len(reqs)]; t = time.perf_counter()
            status, resp = request(port, "POST", "/v1/embeddings", body)
            dt = (time.perf_counter() - t) * 1000; walls.append(dt)
            if status == 200 and '"embedding"' in resp:
                ok += 1
            else:
                print(f"request {i} failed status={status} body={resp[:200]}", file=sys.stderr)
        status, body = request(port, "POST", "/v1/embeddings", {"input": "hello"})
        print(f"t44b trace workload: ok_audio={ok}/{args.requests} audio_wall_ms={[round(x,1) for x in walls]} "
              f"text_status={status} total_wall_ms={(time.perf_counter()-started)*1000:.1f}", flush=True)
        return 0 if ok == args.requests and status == 200 and modalities == ["text", "audio"] else 1
    finally:
        if proc.poll() is None:
            proc.terminate()
        try:
            code = proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill(); code = proc.wait()
        log.close(); print(f"t44b trace workload: service_exit={code}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
