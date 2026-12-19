#!/usr/bin/env python3
"""Temporary T24 same-condition real-service benchmark for double-buffer cost."""
import argparse, hashlib, http.client, json, os, re, signal, socket, subprocess, sys, tempfile, time
from pathlib import Path


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def http_request(port, method, path, body=None, timeout=1800):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    headers = {"Content-Type": "application/json"} if body is not None else {}
    conn.request(method, path, body=body, headers=headers)
    resp = conn.getresponse()
    data = resp.read()
    conn.close()
    return resp.status, data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--cases", required=True)
    ap.add_argument("--case", default="text-2048")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--log", required=True)
    args = ap.parse_args()
    cases = {c["id"]: c for c in json.loads(Path(args.cases).read_text(encoding="utf-8"))["cases"]}
    port = free_port()
    log_path = Path(args.log)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.pop("GHOSTANE_ANE_LIBRARY_PATH", None)
    tmp = tempfile.mkdtemp(prefix="ghostane-t24-bench-", dir="/tmp/ghostane-t24-tmp")
    env["TMPDIR"] = tmp
    cmd = [args.binary, "-m", args.model_dir, "--host", "127.0.0.1", "--port", str(port),
           "--cache-dir", args.cache_dir]
    started = time.perf_counter()
    logf = open(log_path, "wb")
    proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, env=env)
    ready_s = None
    try:
        deadline = time.perf_counter() + 300
        while time.perf_counter() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f"service exited early rc={proc.returncode}")
            try:
                st, body = http_request(port, "GET", "/health", timeout=2)
                if st == 200 and b"ok" in body:
                    ready_s = time.perf_counter() - started
                    break
            except Exception:
                pass
            time.sleep(0.05)
        if ready_s is None:
            raise RuntimeError("service never became ready")
        # Warm up private ANE kernels with a short request (not counted).
        warm_body = json.dumps({"input": cases["text-64"]["text"]})
        st, _ = http_request(port, "POST", "/v1/embeddings", warm_body)
        if st != 200:
            raise RuntimeError(f"warmup failed HTTP {st}")
        timings = []
        for i in range(args.repeats):
            body = json.dumps({"input": cases[args.case]["text"]})
            t0 = time.perf_counter()
            st, data = http_request(port, "POST", "/v1/embeddings", body)
            ms = (time.perf_counter() - t0) * 1000.0
            reply = json.loads(data)
            ok = (st == 200 and len(reply.get("data", [{}])[0].get("embedding", [])) == 1024 and
                  reply.get("usage", {}).get("prompt_tokens") == reply.get("original_tokens"))
            timings.append({"repeat": i, "http_status": st, "client_ms": ms, "ok": bool(ok),
                            "chunks": reply.get("data", [{}])[0].get("chunks"),
                            "evaluated_tokens": reply.get("usage", {}).get("prompt_tokens")})
    finally:
        proc.send_signal(signal.SIGTERM)
        deadline = time.perf_counter() + 60
        rusage = None
        rc = None
        while time.perf_counter() < deadline:
            try:
                pid, status, ru = os.wait4(proc.pid, os.WNOHANG)
            except ChildProcessError:
                break
            if pid == proc.pid:
                rc = status
                rusage = ru
                break
            time.sleep(0.02)
        if rc is None:
            proc.kill()
            pid, status, ru = os.wait4(proc.pid, 0)
            rc = status
            rusage = ru
        logf.close()
    log_text = log_path.read_text(encoding="utf-8", errors="replace")
    server_records = []
    for line in log_text.splitlines():
        if "wemm request ok:" in line:
            fields = dict(re.findall(r"([A-Za-z0-9_]+)=([^\s]+)", line))
            server_records.append(fields)
    startup = {}
    for line in log_text.splitlines():
        if "wemm ANE trunk prepared:" in line or "wemm text context:" in line:
            startup[line.split("wemm ", 1)[1].split(":", 1)[0].replace(" ", "_")] = dict(
                re.findall(r"([A-Za-z0-9_]+)=([^\s]+)", line))
    result = {
        "label": args.label,
        "binary": args.binary,
        "binary_sha256": sha256(args.binary),
        "model_dir": args.model_dir,
        "cache_dir": args.cache_dir,
        "case": args.case,
        "repeats": args.repeats,
        "cmd": cmd,
        "ready_s": ready_s,
        "exit_status": rc,
        "warmup_ok": True,
        "timings": timings,
        "server_records": server_records,
        "startup": startup,
        "peak_rss_bytes_wait4": rusage.ru_maxrss if rusage is not None else None,
        "log": str(log_path),
        "log_sha256": sha256(log_path),
        "cases": str(args.cases),
        "cases_sha256": sha256(args.cases),
        "collected_unix_s": time.time(),
    }
    Path(args.out).write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"label": args.label, "binary_sha256": result["binary_sha256"],
                      "ready_s": ready_s, "client_ms": [round(t["client_ms"], 3) for t in timings],
                      "server_forward_ms": [r.get("forward_ms") for r in server_records[1:]],
                      "peak_rss_mb": [r.get("peak_rss_mb") for r in server_records[1:]],
                      "maxrss_ru": rusage.ru_maxrss if rusage else None}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
