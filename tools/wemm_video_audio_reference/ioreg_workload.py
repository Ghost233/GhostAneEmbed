#!/usr/bin/env python3
"""External runtime IORegistry workload for T43a joint video-audio evidence.

Starts the real warm-cache engine, sends three real joint requests, snapshots
H1xANELoadBalancer/H11ANEIn while the process is alive, then SIGTERMs only its
exact child PID. Must run only inside the granted private-ANE window.
"""
from __future__ import annotations
import argparse, http.client, json, os, signal, socket, subprocess, sys, time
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
    ap.add_argument("--out-dir", required=True); ap.add_argument("--prefix", default="t43a-wemm-video-audio-switch")
    ap.add_argument("--home", required=True)
    args = ap.parse_args(); port = reserve_port()
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    log_path = out / (args.prefix + ".service-ioreg-during.log")
    out_path = out / (args.prefix + ".service-ioreg-during.stdout")
    os.makedirs(args.home, exist_ok=True)
    env = dict(os.environ); env.update(HOME=args.home, CFFIXED_USER_HOME=args.home, TMPDIR=args.home)
    env.pop("GHOSTANE_ANE_LIBRARY_PATH", None)
    log = open(log_path, "wb"); stdout = open(out_path, "wb")
    proc = subprocess.Popen([args.exe, "-m", args.model_dir, "--host", "127.0.0.1", "--port", str(port),
                             "--cache-dir", args.cache_dir], stdout=stdout, stderr=log, env=env)
    started = time.perf_counter(); rc = None
    try:
        while time.perf_counter() - started < 420:
            if proc.poll() is not None: raise RuntimeError("service exited early code=%s" % proc.returncode)
            try:
                status, body = request(port, "GET", "/health", timeout=5)
                if status == 200 and "ok" in body: break
            except OSError:
                pass
            time.sleep(0.05)
        else:
            raise RuntimeError("service readiness timeout")
        ready_ms = (time.perf_counter() - started) * 1000
        videos = Path(args.videos_dir).resolve()
        reqs = [
            {"input": {"video": str(videos / "video_motion_tone_2s.mov"), "use_audio_in_video": True}},
            {"input": {"video": str(videos / "video_chord_gradient_4s.mp4"), "text": "a synthetic chord over a colour gradient", "use_audio_in_video": True}},
            {"input": [{"video": str(videos / "video_resize_odd_3s.mov"), "use_audio_in_video": True},
                        {"text": "after the clip"}]},
        ]
        ok = 0; walls = []
        for i, body in enumerate(reqs):
            t = time.perf_counter(); status, resp = request(port, "POST", "/v1/embeddings", body)
            walls.append((time.perf_counter() - t) * 1000)
            if status == 200 and '"embedding"' in resp: ok += 1
            else: print("request %d failed status=%s body=%s" % (i, status, resp[:200]), file=sys.stderr)
        balance = subprocess.run(["ioreg", "-l", "-w0", "-r", "-c", "H1xANELoadBalancer"],
                                 stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True).stdout.decode("utf-8", "replace")
        (out / (args.prefix + ".ane-ioreg-during.txt")).write_text(balance)
        h11 = subprocess.run(["ioreg", "-l", "-w0", "-r", "-c", "H11ANEIn"],
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True).stdout.decode("utf-8", "replace")
        (out / (args.prefix + ".ane-ioreg-H11ANEIn.txt")).write_text(h11)
        marker = "pid %d, ghost-ane-embed" % proc.pid
        hits = balance.count(marker)
        summary = {"pid": proc.pid, "ready_ms": ready_ms, "requests": len(reqs), "http_200_embedding": ok,
                   "request_wall_ms": [round(x, 1) for x in walls], "balance_snapshot_bytes": len(balance),
                   "balance_pid_creator_hits": hits, "creator_marker": marker,
                   "h11_snapshot_lines": len(h11.splitlines()),
                   "h11_firmware_loaded": ('"FirmwareLoaded" = Yes' in h11 or 'FirmwareLoaded = Yes' in h11)}
        summary["all_passed"] = bool(ok == len(reqs) and hits >= 96 and summary["h11_firmware_loaded"])
        (out / (args.prefix + ".ioreg-summary.json")).write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary, indent=2), flush=True)
        return 0 if summary["all_passed"] else 1
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
            try: rc = proc.wait(timeout=60)
            except subprocess.TimeoutExpired: proc.kill(); rc = proc.wait()
        else: rc = proc.returncode
        log.close(); stdout.close()
        print("ioreg workload: service_exit=%s" % rc, flush=True)


if __name__ == "__main__":
    sys.exit(main())
