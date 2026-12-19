#!/usr/bin/env python3
"""Real-process T49 WeMM-Embedding-2B boundary supplement runner (external to engine).

Requires an exclusive ANE window (ZERO_ANE_PROCS GO) before execution.
Reuses #63 T47 boundary method/text: verifies max_tokens=32768 with a real
32768-token request (HTTP 200, finite, L2-normalized, 2048-d, exact tokens),
32769-token overlong rejection (HTTP 400, no silent truncation), and recovery
(short request HTTP 200, cosine=1.0 vs pre-boundary baseline).
Stops spawned server strictly by exact PID.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import signal
import socket
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def http_json(method: str, url: str, payload: dict | None = None, timeout: float = 300.0):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        method=method,
        headers={"Content-Type": "application/json"} if data is not None else {},
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            try:
                parsed = json.loads(body)
            except Exception:
                parsed = {"raw": body}
            return resp.status, parsed, (time.perf_counter() - t0) * 1000.0
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(body)
        except Exception:
            parsed = {"raw": body}
        return e.code, parsed, (time.perf_counter() - t0) * 1000.0


def snapshot_dir(root: Path) -> list[dict]:
    entries = []
    for p in sorted(root.iterdir()):
        if p.is_file():
            st = p.stat()
            entries.append({"name": p.name, "bytes": int(st.st_size), "mtime_ns": int(st.st_mtime_ns)})
    return entries


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    a64 = np.asarray(a, dtype=np.float64)
    b64 = np.asarray(b, dtype=np.float64)
    denom = float(np.linalg.norm(a64) * np.linalg.norm(b64))
    return float(np.dot(a64, b64) / denom) if denom > 0.0 else 0.0


def vector_sha256(vec: np.ndarray) -> str:
    arr = np.asarray(vec, dtype="<f4")
    return hashlib.sha256(arr.tobytes()).hexdigest()


def wait_for_ready(base_url: str, proc: subprocess.Popen, timeout_s: float = 600.0):
    t0 = time.time()
    loading_503 = 0
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited early with code {proc.returncode}")
        try:
            code, body, _ = http_json("GET", f"{base_url}/health", timeout=5.0)
            if code == 200 and isinstance(body, dict) and body.get("status") == "ok":
                return loading_503, time.time() - t0
            if code == 503:
                loading_503 += 1
        except Exception:
            pass
        time.sleep(0.4)
    raise RuntimeError("timed out waiting for /health == 200")


def stop_exact(proc: subprocess.Popen, timeout_s: float = 20.0) -> int | None:
    if proc.poll() is not None:
        return proc.returncode
    pid = proc.pid
    os.kill(pid, signal.SIGTERM)
    try:
        proc.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        os.kill(pid, signal.SIGKILL)
        proc.wait(timeout=5.0)
    return proc.returncode


def parse_last_request_ok(log_text: str) -> dict | None:
    lines = [ln for ln in log_text.splitlines() if "wemm request ok:" in ln]
    if not lines:
        return None
    line = lines[-1]
    def grab(pattern: str):
        m = re.search(pattern, line)
        return m.group(1) if m else None
    return {
        "tokens": int(grab(r"tokens=(\d+)")) if grab(r"tokens=(\d+)") else None,
        "dim": int(grab(r"dim=(\d+)")) if grab(r"dim=(\d+)") else None,
        "chunks": int(grab(r"chunks=(\d+)")) if grab(r"chunks=(\d+)") else None,
        "truncated": grab(r"truncated=(true|false)"),
        "original_tokens": int(grab(r"original_tokens=(\d+)")) if grab(r"original_tokens=(\d+)") else None,
        "context_limit": int(grab(r"context_limit=(\d+)")) if grab(r"context_limit=(\d+)") else None,
        "forward_ms": float(grab(r"forward_ms=([0-9.]+)")) if grab(r"forward_ms=([0-9.]+)") else None,
        "total_ms": float(grab(r"total_ms=([0-9.]+)")) if grab(r"total_ms=([0-9.]+)") else None,
        "peak_rss_mb": float(grab(r"peak_rss_mb=([0-9.]+)")) if grab(r"peak_rss_mb=([0-9.]+)") else None,
    }


def parse_last_rejection(log_text: str) -> dict | None:
    lines = [ln for ln in log_text.splitlines() if "wemm request rejected:" in ln]
    if not lines:
        return None
    line = lines[-1]
    def grab(pattern: str):
        m = re.search(pattern, line)
        return m.group(1) if m else None
    return {
        "tokens": int(grab(r"tokens=(\d+)")) if grab(r"tokens=(\d+)") else None,
        "limit": int(grab(r"limit=(\d+)")) if grab(r"limit=(\d+)") else None,
        "allow_truncate": grab(r"allow_truncate=(true|false)"),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--binary", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--boundary-dir", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--home-dir", required=True)
    ap.add_argument("--tmp-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--dimension", type=int, default=2048)
    ap.add_argument("--norm-atol", type=float, default=0.005)
    ap.add_argument("--timeout-s", type=float, default=1800.0)
    args = ap.parse_args()

    binary = Path(args.binary).resolve()
    model_dir = Path(args.model_dir).resolve()
    boundary_dir = Path(args.boundary_dir).resolve()
    cache_dir = Path(args.cache_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    Path(args.home_dir).mkdir(parents=True, exist_ok=True)
    Path(args.tmp_dir).mkdir(parents=True, exist_ok=True)

    boundary_manifest = json.loads((boundary_dir / "boundary_manifest.json").read_text(encoding="utf-8"))
    text_32768_path = boundary_dir / boundary_manifest["boundary_32768"]["file"]
    text_32769_path = boundary_dir / boundary_manifest["boundary_32769"]["file"]
    text_32768 = text_32768_path.read_text(encoding="utf-8")
    text_32769 = text_32769_path.read_text(encoding="utf-8")
    assert sha256_file(text_32768_path) == boundary_manifest["boundary_32768"]["sha256"]
    assert sha256_file(text_32769_path) == boundary_manifest["boundary_32769"]["sha256"]
    short_text = boundary_manifest["recovery_text"]["text"]
    short_expected_tokens = int(boundary_manifest["recovery_text"]["token_count"])

    env = os.environ.copy()
    env.update({"HOME": args.home_dir, "CFFIXED_USER_HOME": args.home_dir, "TMPDIR": args.tmp_dir})
    before_snap = snapshot_dir(model_dir)

    port = free_port()
    base_url = f"http://127.0.0.1:{port}"
    log_path = out_dir / "t49-wemm-2b.boundary.log"
    log_f = log_path.open("w", encoding="utf-8")
    cmd = [
        str(binary),
        "-m", str(model_dir),
        "--cache-dir", str(cache_dir),
        "--host", "127.0.0.1",
        "--port", str(port),
    ]
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env)
    result = {
        "schema": "ghostane-t49-wemm-2b-boundary-v1",
        "model_id": "tencent/WeMM-Embedding-2B",
        "model_dir": str(model_dir),
        "binary": str(binary),
        "server_command": cmd,
        "server_pid": proc.pid,
        "boundary_inputs": {
            "boundary_32768": {"file": str(text_32768_path), "sha256": boundary_manifest["boundary_32768"]["sha256"], "official_tokens": boundary_manifest["boundary_32768"]["token_count"]},
            "boundary_32769": {"file": str(text_32769_path), "sha256": boundary_manifest["boundary_32769"]["sha256"], "official_tokens": boundary_manifest["boundary_32769"]["token_count"]},
            "short_recovery": boundary_manifest["recovery_text"],
        },
    }
    try:
        loading_503, ready_s = wait_for_ready(base_url, proc, timeout_s=600.0)
        result["startup"] = {"ready_s": round(ready_s, 3), "loading_503_count": loading_503}
        print(f"[startup] READY in {ready_s:.2f}s (loading_503={loading_503}, pid={proc.pid})", flush=True)

        code_p, props, _ = http_json("GET", f"{base_url}/props")
        result["props"] = props
        props_checks = {
            "model_is_2b": isinstance(props, dict) and props.get("id") == "wemm-embedding-2b" and props.get("underlying_model") == "wemm-embedding-2b",
            "context_length_32768": isinstance(props, dict) and props.get("context_length") == 32768,
            "max_context_length_32768": isinstance(props, dict) and props.get("max_context_length") == 32768,
            "allow_truncate_false": isinstance(props, dict) and props.get("allow_truncate") is False,
            "truncation_policy_reject_overlong": isinstance(props, dict) and props.get("truncation_policy") == "reject-overlong",
            "output_dimensions_2048": isinstance(props, dict) and props.get("output_dimensions") == 2048,
        }
        result["props_checks"] = props_checks
        print(f"[props] {props_checks}", flush=True)

        # Pre-boundary short baseline request
        payload_short = {"input": short_text, "dimensions": args.dimension, "encoding_format": "float"}
        c_base, b_base, ms_base = http_json("POST", f"{base_url}/v1/embeddings", payload_short, timeout=120.0)
        baseline_vec = None
        baseline_ok = False
        if c_base == 200 and isinstance(b_base, dict) and b_base.get("data"):
            baseline_vec = np.asarray(b_base["data"][0]["embedding"], dtype=np.float32)
            baseline_ok = (
                len(baseline_vec) == args.dimension and bool(np.isfinite(baseline_vec).all())
                and b_base.get("usage", {}).get("prompt_tokens") == short_expected_tokens
                and abs(float(np.linalg.norm(baseline_vec.astype(np.float64))) - 1.0) <= args.norm_atol
            )
        result["pre_boundary_baseline"] = {
            "http_status": c_base,
            "latency_ms": round(ms_base, 2),
            "prompt_tokens": b_base.get("usage", {}).get("prompt_tokens") if isinstance(b_base, dict) else None,
            "expected_tokens": short_expected_tokens,
            "finite": bool(baseline_vec is not None and np.isfinite(baseline_vec).all()),
            "l2_norm": round(float(np.linalg.norm(baseline_vec.astype(np.float64))), 6) if baseline_vec is not None else 0.0,
            "vector_sha256": vector_sha256(baseline_vec) if baseline_vec is not None else None,
            "pass": baseline_ok,
        }
        print(f"[baseline] {result['pre_boundary_baseline']}", flush=True)

        # 1) Exact 32768-token boundary request
        payload_32768 = {"input": text_32768, "dimensions": args.dimension, "encoding_format": "float"}
        c32, b32, ms32 = http_json("POST", f"{base_url}/v1/embeddings", payload_32768, timeout=args.timeout_s)
        vec32 = None
        if c32 == 200 and isinstance(b32, dict) and b32.get("data"):
            vec32 = np.asarray(b32["data"][0]["embedding"], dtype=np.float32)
            norm32 = float(np.linalg.norm(vec32.astype(np.float64)))
            finite32 = bool(len(vec32) == args.dimension and np.isfinite(vec32).all())
            tok32 = b32.get("usage", {}).get("prompt_tokens")
            ok32 = bool(c32 == 200 and finite32 and tok32 == 32768 and abs(norm32 - 1.0) <= args.norm_atol)
            b32_entry = {
                "http_status": c32,
                "latency_ms": round(ms32, 2),
                "prompt_tokens": tok32,
                "expected_tokens": 32768,
                "dimension": len(vec32),
                "finite": finite32,
                "l2_norm": round(norm32, 6),
                "norm_err": round(abs(norm32 - 1.0), 6),
                "vector_sha256": vector_sha256(vec32),
                "pass": ok32,
            }
        else:
            b32_entry = {
                "http_status": c32,
                "latency_ms": round(ms32, 2),
                "error": b32,
                "pass": False,
            }
        log_text_after_32 = log_path.read_text(encoding="utf-8", errors="replace")
        log32 = parse_last_request_ok(log_text_after_32)
        b32_entry["engine_log_request_ok"] = log32
        log32_ok = bool(
            log32 is not None and log32.get("tokens") == 32768 and log32.get("dim") == args.dimension
            and log32.get("chunks") == 512 and log32.get("truncated") == "false"
            and log32.get("original_tokens") == 32768 and log32.get("context_limit") == 32768
        )
        b32_entry["engine_log_matches"] = log32_ok
        if not log32_ok:
            b32_entry["pass"] = False
        result["boundary_32768"] = b32_entry
        print(f"[boundary-32768] {b32_entry}", flush=True)

        # 2) Exact 32769-token overlong rejection
        payload_32769 = {"input": text_32769, "dimensions": args.dimension, "encoding_format": "float"}
        c69, b69, ms69 = http_json("POST", f"{base_url}/v1/embeddings", payload_32769, timeout=120.0)
        err69 = b69.get("error") if isinstance(b69, dict) else str(b69)
        log_text_after_69 = log_path.read_text(encoding="utf-8", errors="replace")
        log69 = parse_last_rejection(log_text_after_69)
        b69_entry = {
            "http_status": c69,
            "latency_ms": round(ms69, 2),
            "expected_status": 400,
            "error": err69,
            "engine_log_request_rejected": log69,
            "has_data": isinstance(b69, dict) and bool(b69.get("data")),
        }
        log69_ok = bool(log69 is not None and log69.get("tokens") == 32769 and log69.get("limit") == 32768 and log69.get("allow_truncate") == "false")
        b69_entry["pass"] = bool(
            c69 == 400 and not b69_entry["has_data"]
            and isinstance(err69, str) and "input is too long" in err69 and "32769" in err69 and "32768" in err69
            and "no silent truncation" in err69
            and log69_ok
        )
        b69_entry["engine_log_matches"] = log69_ok
        result["boundary_32769"] = b69_entry
        print(f"[boundary-32769] {b69_entry}", flush=True)

        # 3) Recovery after 32769 rejection: short request must match pre-boundary baseline
        c_rec, b_rec, ms_rec = http_json("POST", f"{base_url}/v1/embeddings", payload_short, timeout=120.0)
        c_health, b_health, _ = http_json("GET", f"{base_url}/health", timeout=10.0)
        rec_vec = None
        rec_cos = 0.0
        rec_ok = False
        if c_rec == 200 and isinstance(b_rec, dict) and b_rec.get("data"):
            rec_vec = np.asarray(b_rec["data"][0]["embedding"], dtype=np.float32)
            norm_rec = float(np.linalg.norm(rec_vec.astype(np.float64)))
            finite_rec = bool(len(rec_vec) == args.dimension and np.isfinite(rec_vec).all())
            tok_rec = b_rec.get("usage", {}).get("prompt_tokens")
            if baseline_vec is not None:
                rec_cos = cosine(rec_vec, baseline_vec)
            rec_ok = bool(
                finite_rec and tok_rec == short_expected_tokens and abs(norm_rec - 1.0) <= args.norm_atol
                and baseline_vec is not None and rec_cos >= 0.999999
                and c_health == 200 and isinstance(b_health, dict) and b_health.get("status") == "ok"
            )
        result["recovery"] = {
            "http_status": c_rec,
            "latency_ms": round(ms_rec, 2),
            "prompt_tokens": b_rec.get("usage", {}).get("prompt_tokens") if isinstance(b_rec, dict) else None,
            "expected_tokens": short_expected_tokens,
            "cosine_vs_baseline": round(rec_cos, 8),
            "health_http": c_health,
            "pass": rec_ok,
        }
        print(f"[recovery] {result['recovery']}", flush=True)
    finally:
        result["exit_code"] = stop_exact(proc)
        log_f.close()

    # Confirm this exact PID no longer holds any H1xANELoadBalancer client.
    try:
        io = subprocess.run(
            ["ioreg", "-r", "-c", "H1xANELoadBalancer", "-l", "-w", "0"],
            capture_output=True, text=True, timeout=30, check=False,
        )
        result["ioreg_lb_pid_clients_after_exit"] = io.stdout.count(f"pid {proc.pid}, ghost-ane-embed")
    except OSError:
        result["ioreg_lb_pid_clients_after_exit"] = None

    after_snap = snapshot_dir(model_dir)
    result["source_readonly_unchanged"] = before_snap == after_snap
    result["all_pass"] = bool(
        result["source_readonly_unchanged"]
        and all(result.get("props_checks", {}).values())
        and result.get("pre_boundary_baseline", {}).get("pass", False)
        and result.get("boundary_32768", {}).get("pass", False)
        and result.get("boundary_32769", {}).get("pass", False)
        and result.get("recovery", {}).get("pass", False)
        and result.get("ioreg_lb_pid_clients_after_exit") == 0
    )
    out_path = out_dir / "t49-wemm-2b.boundary.json"
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {out_path} all_pass={result['all_pass']}", flush=True)
    return 0 if result["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
