#!/usr/bin/env python3
"""T44b runtime IORegistry capture: start one independent warm ghost-ane-embed
process with -m language GGUF + -mm audio GGUF, wait /health 200, send real
audio requests, then capture H1xANELoadBalancer clients owned by the exact PID,
send H11ANEIn snapshot, and terminate only that PID via SIGTERM.
External evidence tooling only; never imported by the engine.
"""
from __future__ import annotations
import argparse, datetime, http.client, json, os, signal, socket, subprocess, sys, tempfile, time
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
    ap.add_argument("--binary", required=True); ap.add_argument("--language-gguf", required=True)
    ap.add_argument("--audio-gguf", required=True); ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--audio-dir", required=True); ap.add_argument("--log", required=True)
    ap.add_argument("--ioreg-out", required=True); ap.add_argument("--h11-out", required=True)
    ap.add_argument("--summary-json", default=""); ap.add_argument("--ready-idle-ms", type=int, default=1000)
    ap.add_argument("--ready-timeout-seconds", type=int, default=420)
    args = ap.parse_args(); port = reserve_port()
    home = tempfile.mkdtemp(prefix="ghostane-t44b-ioreg-home-")
    env = dict(os.environ); env.update(HOME=home, CFFIXED_USER_HOME=home, TMPDIR=home)
    env.pop("GHOSTANE_ANE_LIBRARY_PATH", None)
    cmd = [args.binary, "-m", args.language_gguf, "-mm", args.audio_gguf, "--host", "127.0.0.1",
           "--port", str(port), "--cache-dir", args.cache_dir]
    log = open(args.log, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
    ok = False; code = None
    started = time.perf_counter(); summary = {"command": cmd, "pid": proc.pid, "port": port,
        "collected_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat()}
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
        pstatus, pbody = request(port, "GET", "/props")
        props = json.loads(pbody) if pstatus == 200 else {}
        summary["ready_ms"] = ready_ms; summary["props_status"] = pstatus
        summary["modalities"] = props.get("modalities")
        summary["audio_resource"] = props.get("audio_resource")
        time.sleep(args.ready_idle_ms / 1000.0)
        audio = Path(args.audio_dir).resolve()
        reqs = [
            {"input": {"audio": str(audio / "tone440_0.8s.wav")}},
            {"input": [{"audio": str(audio / "speech.wav")}, {"text": "a short spoken passage"}]},
            {"input": {"audio": str(audio / "boundary_5.2s.wav")}},
        ]
        results = []
        for body in reqs:
            t0 = time.perf_counter(); status, resp = request(port, "POST", "/v1/embeddings", body)
            results.append({"status": status, "contains_embedding": '"embedding"' in resp,
                            "wall_ms": (time.perf_counter() - t0) * 1000})
        summary["requests"] = results
        ioreg = subprocess.run(["ioreg", "-l", "-w0", "-r", "-c", "H1xANELoadBalancer"],
                               capture_output=True, text=True, check=False)
        Path(args.ioreg_out).write_text(ioreg.stdout)
        own_lines = [line for line in ioreg.stdout.splitlines() if "ghost-ane-embed" in line]
        pid_lines = [line for line in ioreg.stdout.splitlines() if f"pid {proc.pid}," in line]
        h11 = subprocess.run(["ioreg", "-l", "-w0", "-r", "-c", "H11ANEIn"], capture_output=True, text=True, check=False)
        Path(args.h11_out).write_text(h11.stdout)
        summary["ioreg_returncode"] = ioreg.returncode
        summary["ioreg_ghostane_lines"] = len(own_lines)
        summary["ioreg_pid_lines"] = len(pid_lines)
        summary["ioreg_pid_creator"] = f"pid {proc.pid}, ghost-ane-embed"
        summary["ioreg_sample_lines"] = pid_lines[:4]
        summary["h11_returncode"] = h11.returncode; summary["h11_lines"] = len(h11.stdout.splitlines())
        print(f"t44b ioreg capture: pid={proc.pid} ready_ms={ready_ms:.1f} modalities={summary['modalities']} "
              f"requests={[r['status'] for r in results]} ioreg_pid_lines={len(pid_lines)} "
              f"ioreg_ghostane_lines={len(own_lines)} h11_lines={summary['h11_lines']}", flush=True)
        ok = all(r["status"] == 200 and r["contains_embedding"] for r in results) and len(pid_lines) > 0
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
        try:
            code = proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill(); code = proc.wait()
        log.close()
        summary["service_exit_code"] = code
        print(f"t44b ioreg capture: service_exit={code}", flush=True)
        if args.summary_json:
            Path(args.summary_json).write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    return 0 if ok and code == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
