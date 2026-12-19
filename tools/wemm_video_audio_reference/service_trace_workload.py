#!/usr/bin/env python3
"""Real joint video-audio workload driver for external IOReport tracing via ane_trace.

Starts the real ghost-ane-embed process, waits for /health 200, idles in the
loaded state, sends repeated real joint (use_audio_in_video=true) requests over
MOV PCM, MP4 AAC stereo, odd-frame ProRes and long 66 s/3-chunk cases, then one
text request and SIGTERM. External tooling only.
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
    ap.add_argument("--exe", required=True); ap.add_argument("--model-dir", required=True)
    ap.add_argument("--cache-dir", required=True); ap.add_argument("--videos-dir", required=True)
    ap.add_argument("--log", required=True); ap.add_argument("--requests", type=int, default=8)
    ap.add_argument("--ready-idle-ms", type=int, default=1000)
    ap.add_argument("--ready-timeout-seconds", type=int, default=420)
    args = ap.parse_args(); port = reserve_port()
    env = dict(os.environ); env.pop("GHOSTANE_ANE_LIBRARY_PATH", None)
    log = open(args.log, "w", encoding="utf-8")
    proc = subprocess.Popen([args.exe, "-m", args.model_dir, "--host", "127.0.0.1", "--port", str(port),
                             "--cache-dir", args.cache_dir], stdout=log, stderr=subprocess.STDOUT, env=env)
    started = time.perf_counter()
    try:
        while True:
            if proc.poll() is not None:
                print("service exited early code=%s" % proc.returncode, file=sys.stderr); return 1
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
        print("t43a trace workload: ready_ms=%.1f port=%d" % (ready_ms, port), flush=True)
        time.sleep(args.ready_idle_ms / 1000.0)
        videos = Path(args.videos_dir).resolve()
        reqs = [
            {"input": {"video": str(videos / "video_motion_tone_2s.mov"), "use_audio_in_video": True}},
            {"input": {"video": str(videos / "video_chord_gradient_4s.mp4"), "text": "a synthetic chord over a colour gradient", "use_audio_in_video": True}},
            {"input": [{"video": str(videos / "video_resize_odd_3s.mov"), "use_audio_in_video": True},
                        {"text": "after the clip"}]},
            {"input": [{"video": str(videos / "video_long_66f_64x64.mp4"), "use_audio_in_video": True},
                        {"text": "a long synthetic audiovisual sequence"}]},
        ]
        ok = 0; walls = []
        for i in range(args.requests):
            body = reqs[i % len(reqs)]; t = time.perf_counter()
            status, resp = request(port, "POST", "/v1/embeddings", body)
            dt = (time.perf_counter() - t) * 1000; walls.append(dt)
            if status == 200 and '"embedding"' in resp:
                ok += 1
            else:
                print("request %d failed status=%s body=%s" % (i, status, resp[:200]), file=sys.stderr)
        status, body = request(port, "POST", "/v1/embeddings", {"input": "hello"})
        print("t43a trace workload: ok_joint=%d/%d joint_wall_ms=%s text_status=%d total_wall_ms=%.1f" %
              (ok, args.requests, [round(x, 1) for x in walls], status, (time.perf_counter() - started) * 1000), flush=True)
        return 0 if ok == args.requests and status == 200 else 1
    finally:
        if proc.poll() is None: proc.terminate()
        try: code = proc.wait(timeout=30)
        except subprocess.TimeoutExpired: proc.kill(); code = proc.wait()
        log.close(); print("t43a trace workload: service_exit=%d" % code, flush=True)


if __name__ == "__main__":
    sys.exit(main())
