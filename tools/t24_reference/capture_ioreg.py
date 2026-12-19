#!/usr/bin/env python3
"""Temporary T24 IORegistry ownership capture for a live real service process."""
import argparse, hashlib, http.client, json, os, re, signal, socket, subprocess, sys, tempfile, time
from pathlib import Path


def free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p


def request(port, method, path, body=None, timeout=1800):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    headers = {"Content-Type": "application/json"} if body is not None else {}
    conn.request(method, path, body=body, headers=headers)
    resp = conn.getresponse(); data = resp.read(); conn.close()
    return resp.status, data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--cases", required=True)
    ap.add_argument("--case", default="text-512")
    ap.add_argument("--out-prefix", required=True)
    args = ap.parse_args()
    cases = {c["id"]: c for c in json.loads(Path(args.cases).read_text(encoding="utf-8"))["cases"]}
    port = free_port()
    prefix = Path(args.out_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    log_path = str(prefix) + ".service.log"
    env = dict(os.environ); env.pop("GHOSTANE_ANE_LIBRARY_PATH", None)
    env["TMPDIR"] = tempfile.mkdtemp(prefix="ghostane-t24-ioreg-", dir="/tmp/ghostane-t24-tmp")
    cmd = [args.binary, "-m", args.model_dir, "--host", "127.0.0.1", "--port", str(port),
           "--cache-dir", args.cache_dir]
    logf = open(log_path, "wb")
    proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, env=env)
    ready_ms = 0.0
    try:
        start = time.perf_counter()
        while time.perf_counter() - start < 300:
            if proc.poll() is not None:
                raise RuntimeError(f"service exited rc={proc.returncode}")
            try:
                st, body = request(port, "GET", "/health", timeout=2)
                if st == 200 and b"ok" in body:
                    ready_ms = (time.perf_counter() - start) * 1000.0; break
            except Exception:
                pass
            time.sleep(0.05)
        if not ready_ms:
            raise RuntimeError("not ready")
        responses = []
        for cid in ["text-64", args.case]:
            body = json.dumps({"input": cases[cid]["text"]})
            t0 = time.perf_counter()
            st, data = request(port, "POST", "/v1/embeddings", body)
            ms = (time.perf_counter() - t0) * 1000.0
            replies = json.loads(data)
            responses.append({"case": cid, "http_status": st, "client_ms": ms,
                              "prompt_tokens": replies.get("usage", {}).get("prompt_tokens"),
                              "chunks": replies.get("data", [{}])[0].get("chunks"),
                              "context_length": replies.get("context_length")})
        ioreg_lb = subprocess.run(["ioreg", "-l", "-w0", "-r", "-c", "H1xANELoadBalancer"],
                                  capture_output=True, check=True).stdout.decode("utf-8", "replace")
        ioreg_hw = subprocess.run(["ioreg", "-l", "-w0", "-r", "-c", "H11ANEIn"],
                                  capture_output=True, check=True).stdout.decode("utf-8", "replace")
        lb_path = str(prefix) + ".ane-ioreg-loadbalancer.txt"
        hw_path = str(prefix) + ".ane-ioreg-H11ANEIn.txt"
        Path(lb_path).write_text(ioreg_lb, encoding="utf-8")
        Path(hw_path).write_text(ioreg_hw, encoding="utf-8")
        needle = f'pid {proc.pid}, ghost-ane-embed'
        owned = ioreg_lb.count(needle)
        creator_lines = [line.strip() for line in ioreg_lb.splitlines() if "IOUserClientCreator" in line]
        summary = {"binary": args.binary, "binary_sha256": hashlib.sha256(Path(args.binary).read_bytes()).hexdigest(),
                   "pid": proc.pid, "port": port, "ready_ms": ready_ms, "cmd": cmd,
                   "responses": responses, "ioreg_loadbalancer_file": lb_path,
                   "ioreg_loadbalancer_bytes": len(ioreg_lb), "ioreg_h11_ane_file": hw_path,
                   "ioreg_h11_ane_lines": len(ioreg_hw.splitlines()),
                   "owned_creator_needle": needle, "owned_user_client_creator_count": owned,
                   "total_user_client_creator_lines": len(creator_lines),
                   "creator_lines_sample": creator_lines[:3],
                   "h11_ane_has_H11ANEIn": "H11ANEIn" in ioreg_hw,
                   "service_log": log_path}
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            _, status, ru = os.wait4(proc.pid, 0)
            summary["exit_status"] = status
        except Exception as exc:
            summary["wait_error"] = str(exc)
        logf.close()
    Path(str(prefix) + ".json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("pid", "ready_ms", "responses", "owned_user_client_creator_count",
                                               "total_user_client_creator_lines", "ioreg_h11_ane_lines")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
