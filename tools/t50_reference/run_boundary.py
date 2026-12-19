#!/usr/bin/env python3
"""Real-process boundary runner for T50 WeMM-Embedding-4B: exact 32768/32769 tokens.

Assumes the caller holds an exclusive ANE window (ZERO_ANE_PROCS GO). Uses the
offline-prepared boundary texts from tools/t50_reference/prepare_boundary.py and
isolated HOME/TMPDIR/cache. Cleans up child processes strictly by exact PID.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import socket
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

ENGINE_MODEL_ID = "wemm-embedding-4b"


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def snapshot_dir(root: Path) -> dict:
    return {p.name: {"bytes": p.stat().st_size, "mtime_ns": p.stat().st_mtime_ns} for p in sorted(root.iterdir()) if p.is_file()}


def http_json(method: str, url: str, payload: dict | None = None, timeout: float = 300.0):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"} if data is not None else {})
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8")), (time.perf_counter() - t0) * 1000.0
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(body)
        except Exception:
            parsed = {"raw": body}
        return e.code, parsed, (time.perf_counter() - t0) * 1000.0


def cosine(a, b) -> float:
    a64 = np.asarray(a, dtype=np.float64)
    b64 = np.asarray(b, dtype=np.float64)
    denom = float(np.linalg.norm(a64) * np.linalg.norm(b64))
    return float(np.dot(a64, b64) / denom) if denom > 0.0 else 0.0


def vector_sha256(vec) -> str:
    return hashlib.sha256(np.asarray(vec, dtype=np.float32).tobytes()).hexdigest()


def sample_ioreg(cls_name: str) -> str:
    p = subprocess.run(["ioreg", "-r", "-l", "-c", cls_name, "-w0"], capture_output=True, text=True, check=False)
    return p.stdout


def wait_for_ready(base_url: str, proc: subprocess.Popen, timeout_s: float = 900.0):
    t0 = time.time()
    loading_seen = 0
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited early with code {proc.returncode}")
        try:
            code, body, _ = http_json("GET", f"{base_url}/health", timeout=5.0)
            if code == 200 and body.get("status") == "ok":
                return loading_seen, time.time() - t0
            if code == 503:
                loading_seen += 1
        except Exception:
            pass
        time.sleep(0.4)
    raise RuntimeError("timed out waiting for /health == 200")


def stop_proc(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    os.kill(proc.pid, signal.SIGTERM)
    try:
        proc.wait(timeout=20)
    except subprocess.TimeoutExpired:
        os.kill(proc.pid, signal.SIGKILL)
        proc.wait(timeout=10)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--binary", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--boundary-dir", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--home-dir", required=True)
    ap.add_argument("--tmp-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--prefix", default="t50-wemm-4b")
    ap.add_argument("--dimension", type=int, default=2560)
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

    env = os.environ.copy()
    env.update({"HOME": args.home_dir, "CFFIXED_USER_HOME": args.home_dir, "TMPDIR": args.tmp_dir})

    before_snap = snapshot_dir(model_dir)
    boundary_manifest = json.loads((boundary_dir / "boundary_manifest.json").read_text(encoding="utf-8"))
    text_32768 = (boundary_dir / boundary_manifest["boundary_32768"]["file"]).read_text(encoding="utf-8")
    text_32769 = (boundary_dir / boundary_manifest["boundary_32769"]["file"]).read_text(encoding="utf-8")
    short_text = boundary_manifest["recovery_text"]["text"]
    short_expected_tokens = int(boundary_manifest["recovery_text"]["token_count"])

    port = free_port()
    base_url = f"http://127.0.0.1:{port}"
    log_path = out_dir / f"{args.prefix}.boundary.log"
    log_f = log_path.open("w", encoding="utf-8")
    cmd = [str(binary), "-m", str(model_dir), "--cache-dir", str(cache_dir), "--host", "127.0.0.1", "--port", str(port)]
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env)
    result = {
        "schema": "ghostane-t50-wemm-4b-boundary-v1",
        "model_id": "tencent/WeMM-Embedding-4B",
        "engine_model_id": ENGINE_MODEL_ID,
        "model_dir": str(model_dir),
        "binary": str(binary),
        "server_command": cmd,
        "server_pid": proc.pid,
        "boundary_inputs": {
            "boundary_32768": {"file": str(boundary_dir / boundary_manifest["boundary_32768"]["file"]), "sha256": boundary_manifest["boundary_32768"]["sha256"], "official_tokens": boundary_manifest["boundary_32768"]["token_count"]},
            "boundary_32769": {"file": str(boundary_dir / boundary_manifest["boundary_32769"]["file"]), "sha256": boundary_manifest["boundary_32769"]["sha256"], "official_tokens": boundary_manifest["boundary_32769"]["token_count"]},
            "short_recovery": boundary_manifest["recovery_text"],
        },
    }
    try:
        loading_503, ready_s = wait_for_ready(base_url, proc, timeout_s=900.0)
        result["startup"] = {"ready_s": round(ready_s, 3), "loading_503_count": loading_503}
        print(f"[startup] READY in {ready_s:.2f}s (loading_503={loading_503}, pid={proc.pid})", flush=True)

        code_p, props, _ = http_json("GET", f"{base_url}/props")
        result["props"] = props
        props_checks = {
            "model_is_4b": isinstance(props, dict) and props.get("id") == ENGINE_MODEL_ID and props.get("underlying_model") == ENGINE_MODEL_ID,
            "context_length_32768": isinstance(props, dict) and props.get("context_length") == 32768,
            "max_context_length_32768": isinstance(props, dict) and props.get("max_context_length") == 32768,
            "allow_truncate_false": isinstance(props, dict) and props.get("allow_truncate") is False,
            "truncation_policy_reject_overlong": isinstance(props, dict) and props.get("truncation_policy") == "reject-overlong",
            "output_dimensions_2560": isinstance(props, dict) and props.get("output_dimensions") == 2560,
            "modalities_no_audio": isinstance(props, dict) and props.get("modalities") == ["text", "image", "video"],
        }
        result["props_checks"] = props_checks
        print(f"[props] {props_checks}", flush=True)

        payload_short = {"input": short_text, "dimensions": args.dimension, "encoding_format": "float"}
        c_base, b_base, ms_base = http_json("POST", f"{base_url}/v1/embeddings", payload_short, timeout=120.0)
        baseline_vec = None
        baseline_ok = False
        if c_base == 200 and isinstance(b_base, dict) and b_base.get("data"):
            baseline_vec = np.asarray(b_base["data"][0]["embedding"], dtype=np.float32)
            baseline_ok = (len(baseline_vec) == args.dimension and bool(np.isfinite(baseline_vec).all()) and b_base.get("usage", {}).get("prompt_tokens") == short_expected_tokens and abs(float(np.linalg.norm(baseline_vec.astype(np.float64))) - 1.0) <= args.norm_atol)
        result["pre_boundary_baseline"] = {
            "http_status": c_base, "latency_ms": round(ms_base, 2),
            "prompt_tokens": b_base.get("usage", {}).get("prompt_tokens") if isinstance(b_base, dict) else None,
            "expected_tokens": short_expected_tokens,
            "finite": bool(baseline_vec is not None and np.isfinite(baseline_vec).all()),
            "l2_norm": round(float(np.linalg.norm(baseline_vec.astype(np.float64))), 6) if baseline_vec is not None else 0.0,
            "vector_sha256": vector_sha256(baseline_vec) if baseline_vec is not None else None,
            "pass": baseline_ok,
        }
        print(f"[baseline] {result['pre_boundary_baseline']}", flush=True)

        payload_32768 = {"input": text_32768, "dimensions": args.dimension, "encoding_format": "float"}
        c32, b32, ms32 = http_json("POST", f"{base_url}/v1/embeddings", payload_32768, timeout=args.timeout_s)
        vec32 = np.asarray(b32["data"][0]["embedding"], dtype=np.float32) if c32 == 200 and isinstance(b32, dict) and b32.get("data") else np.asarray([], dtype=np.float32)
        tok32 = b32.get("usage", {}).get("prompt_tokens") if isinstance(b32, dict) else None
        norm32 = float(np.linalg.norm(vec32.astype(np.float64))) if vec32.size else 0.0
        finite32 = bool(vec32.size == args.dimension and np.isfinite(vec32).all())
        result["boundary_32768"] = {
            "http_status": c32, "latency_ms": round(ms32, 2), "prompt_tokens": tok32, "expected_tokens": 32768,
            "finite": finite32, "dimension": int(vec32.size), "l2_norm": round(norm32, 6), "l2_err": round(abs(norm32 - 1.0), 6),
            "vector_sha256": vector_sha256(vec32) if finite32 else None,
            "pass": bool(c32 == 200 and tok32 == 32768 and finite32 and abs(norm32 - 1.0) <= args.norm_atol),
        }
        print(f"[boundary_32768] {result['boundary_32768']}", flush=True)

        payload_32769 = {"input": text_32769, "dimensions": args.dimension, "encoding_format": "float"}
        c33, b33, ms33 = http_json("POST", f"{base_url}/v1/embeddings", payload_32769, timeout=120.0)
        err33 = b33.get("error") if isinstance(b33, dict) else b33
        has_data33 = bool(isinstance(b33, dict) and b33.get("data"))
        result["boundary_32769"] = {
            "http_status": c33, "latency_ms": round(ms33, 2), "prompt_tokens": b33.get("usage", {}).get("prompt_tokens") if isinstance(b33, dict) else None,
            "has_data": has_data33, "error": err33,
            "pass": bool(c33 == 400 and not has_data33 and isinstance(err33, str) and ("exceeds" in err33 or "too long" in err33)),
        }
        print(f"[boundary_32769] {result['boundary_32769']}", flush=True)

        c_rec, b_rec, ms_rec = http_json("POST", f"{base_url}/v1/embeddings", payload_short, timeout=120.0)
        rec_vec = np.asarray(b_rec["data"][0]["embedding"], dtype=np.float32) if c_rec == 200 and isinstance(b_rec, dict) and b_rec.get("data") else None
        rec_cos = cosine(rec_vec, baseline_vec) if rec_vec is not None and baseline_vec is not None else 0.0
        result["post_boundary_recovery"] = {
            "http_status": c_rec, "latency_ms": round(ms_rec, 2),
            "prompt_tokens": b_rec.get("usage", {}).get("prompt_tokens") if isinstance(b_rec, dict) else None,
            "cosine_vs_baseline": round(rec_cos, 10), "vector_sha256": vector_sha256(rec_vec) if rec_vec is not None else None,
            "pass": bool(c_rec == 200 and rec_cos >= 0.999999 and rec_vec is not None and np.isfinite(rec_vec).all() and abs(float(np.linalg.norm(rec_vec.astype(np.float64))) - 1.0) <= args.norm_atol),
        }
        print(f"[recovery] {result['post_boundary_recovery']}", flush=True)
    finally:
        stop_proc(proc)
        log_f.close()

    time.sleep(2.0)
    lb_after = sample_ioreg("H1xANELoadBalancer")
    (out_dir / f"{args.prefix}.boundary-ioreg-after-exit.txt").write_text(lb_after)
    ioreg_clean = not any("ghost-ane-embed" in ln for ln in lb_after.splitlines())
    result["processing_cleanup"] = {"exit_code": proc.returncode, "ioreg_clean_after_exit": ioreg_clean}
    result["source_readonly_unchanged"] = before_snap == snapshot_dir(model_dir)
    result["all_pass"] = bool(
        result["source_readonly_unchanged"] and all(result.get("props_checks", {}).values())
        and result.get("pre_boundary_baseline", {}).get("pass", False)
        and result.get("boundary_32768", {}).get("pass", False)
        and result.get("boundary_32769", {}).get("pass", False)
        and result.get("post_boundary_recovery", {}).get("pass", False)
        and ioreg_clean
    )
    (out_dir / f"{args.prefix}.boundary.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {out_dir / (args.prefix + '.boundary.json')} all_pass={result['all_pass']}", flush=True)
    return 0 if result["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())