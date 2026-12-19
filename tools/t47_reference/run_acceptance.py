#!/usr/bin/env python3
"""End-to-end T47 Omni 5B text-backbone acceptance runner (external to engine).

Drives real ghost-ane-embed CLI/HTTP processes using isolated HOME/TMPDIR/cache,
kills spawned processes strictly by exact PID, captures ioreg & ane_trace hardware evidence,
and compares embeddings independently in float64 against official PyTorch references.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def http_req(url: str, payload: dict | None = None, timeout: float = 600.0) -> tuple[int, dict | str]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            try:
                return resp.status, json.loads(raw)
            except Exception:
                return resp.status, raw
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            return e.code, json.loads(raw)
        except Exception:
            return e.code, raw


def cosine(a, b) -> float:
    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    return float(np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y)))


def snapshot_dir(root: Path) -> list[dict]:
    entries = []
    for p in sorted(root.iterdir()):
        if p.is_file():
            st = p.stat()
            entries.append({"name": p.name, "bytes": int(st.st_size), "mtime_ns": int(st.st_mtime_ns)})
    return entries


def make_env(home_dir: Path, tmp_dir: Path) -> dict[str, str]:
    home_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["HOME"] = str(home_dir)
    env["CFFIXED_USER_HOME"] = str(home_dir)
    env["TMPDIR"] = str(tmp_dir)
    return env


def start_server(exe: str, model_dir: str, cache_dir: str, port: int, log_path: Path, env: dict[str, str], extra: list[str] | None = None) -> subprocess.Popen:
    cmd = [exe, "-m", model_dir, "--cache-dir", cache_dir, "--host", "127.0.0.1", "--port", str(port)]
    if extra:
        cmd.extend(extra)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    f = log_path.open("wb")
    return subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)


def wait_ready(port: int, proc: subprocess.Popen, timeout_s: float = 900.0) -> tuple[bool, list[dict]]:
    url = f"http://127.0.0.1:{port}/health"
    deadline = time.monotonic() + timeout_s
    loading_samples = []
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return False, loading_samples
        try:
            code, body = http_req(url, timeout=5.0)
            if code == 200:
                return True, loading_samples
            if len(loading_samples) < 5:
                loading_samples.append({"http": code, "body": body})
        except Exception:
            pass
        time.sleep(0.5)
    return False, loading_samples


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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", required=True)
    parser.add_argument("--ane-trace", required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--reference-dir", required=True)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--evidence-dir", required=True)
    parser.add_argument("--home-dir", default="/tmp/ghostane-t47-home")
    parser.add_argument("--tmp-dir", default="/tmp/ghostane-t47-tmp")
    parser.add_argument("--prefix", default="t47-omni-5b-text")
    parser.add_argument("--threshold", type=float, default=0.999)
    parser.add_argument("--norm-atol", type=float, default=5e-3)
    parser.add_argument("--cooldown-s", type=float, default=2.5)
    parser.add_argument("--test-exact-32768", action="store_true")
    args = parser.parse_args()

    exe = str(Path(args.exe).resolve())
    ane_trace = str(Path(args.ane_trace).resolve())
    model_dir = Path(args.model_dir).resolve()
    ref_dir = Path(args.reference_dir).resolve()
    cache_dir = Path(args.cache_dir).resolve()
    ev_dir = Path(args.evidence_dir).resolve()
    ev_dir.mkdir(parents=True, exist_ok=True)
    env = make_env(Path(args.home_dir), Path(args.tmp_dir))

    before_snap = snapshot_dir(model_dir)
    ref_manifest = json.loads((ref_dir / "manifest.json").read_text(encoding="utf-8"))
    ref_vecs = np.load(ref_dir / "vectors.npz")
    mrl_dims = ref_manifest["config_summary"]["matryoshka_dimensions"]
    native_dim = int(ref_manifest["config_summary"]["embedding_dimension"])

    result = {
        "prefix": args.prefix,
        "model_id": ref_manifest["model_id"],
        "model_dir": str(model_dir),
        "threshold_cosine_fp16": args.threshold,
        "norm_atol": args.norm_atol,
        "cli_checks": {},
        "cold_run": {},
        "warm_run": {},
        "vector_comparisons": [],
        "rejections": [],
        "latency_ms": [],
    }

    # CLI checks: --version, --pooling mean rejection, --ane-quant w8a8 rejection
    ver = subprocess.run([exe, "--version"], env=env, capture_output=True, text=True, timeout=30)
    result["cli_checks"]["version"] = {"rc": ver.returncode, "out": ver.stdout.strip()}
    bad_pool = subprocess.run([exe, "-m", str(model_dir), "--pooling", "mean", "--cache-dir", str(cache_dir)],
                              env=env, capture_output=True, text=True, timeout=60)
    result["cli_checks"]["pooling_mean_reject"] = {"rc": bad_pool.returncode, "stderr": bad_pool.stderr.strip()[:500]}
    bad_w8a8 = subprocess.run([exe, "-m", str(model_dir), "--ane-quant", "w8a8", "--cache-dir", str(cache_dir)],
                              env=env, capture_output=True, text=True, timeout=180)
    result["cli_checks"]["w8a8_reject"] = {"rc": bad_w8a8.returncode, "stderr": bad_w8a8.stderr.strip()[:500]}

    # Cold start
    port = free_port()
    cold_log = ev_dir / f"{args.prefix}.service-cold.log"
    t0 = time.perf_counter()
    proc = start_server(exe, str(model_dir), str(cache_dir), port, cold_log, env)
    responses_dump = {"cases": []}
    cold_pid = proc.pid
    try:
        ready, loading = wait_ready(port, proc, timeout_s=900.0)
        cold_ready_s = time.perf_counter() - t0
        result["cold_run"] = {"ready": ready, "ready_seconds": round(cold_ready_s, 3), "loading_samples": loading}
        if not ready:
            result["cold_run"]["log_tail"] = cold_log.read_text(encoding="utf-8", errors="replace")[-3000:]
            raise RuntimeError("cold server failed to become ready")
        _, props = http_req(f"http://127.0.0.1:{port}/props")
        _, models = http_req(f"http://127.0.0.1:{port}/v1/models")
        result["cold_run"]["props"] = props
        result["cold_run"]["models"] = models
        io_h11 = subprocess.run(["ioreg", "-r", "-c", "H11ANEIn", "-l", "-w", "0"],
                                env=env, capture_output=True, text=True, timeout=30)
        io_lb = subprocess.run(["ioreg", "-r", "-c", "H1xANELoadBalancer", "-l", "-w", "0"],
                               env=env, capture_output=True, text=True, timeout=30)
        (ev_dir / f"{args.prefix}.ane-ioreg-H11ANEIn.txt").write_text(io_h11.stdout, encoding="utf-8")
        (ev_dir / f"{args.prefix}.ane-ioreg-during.txt").write_text(io_lb.stdout, encoding="utf-8")
        result["cold_run"]["ioreg_h11_bytes"] = len(io_h11.stdout)
        result["cold_run"]["ioreg_lb_bytes"] = len(io_lb.stdout)
        result["cold_run"]["ioreg_lb_pid_clients"] = io_lb.stdout.count(f"pid {cold_pid}, ghost-ane-embed")
        result["cold_run"]["server_pid"] = cold_pid

        tok_code, tok_body = http_req(f"http://127.0.0.1:{port}/tokenize", {"content": ref_manifest["cases"][0]["text"]})
        result["tokenize_check"] = {"http": tok_code, "body": str(tok_body)[:300]}

        for c in ref_manifest["cases"]:
            cid = c["id"]
            for dim in (mrl_dims if c["bucket"] == "64" and cid == "short_en_weather" else [native_dim]):
                payload = {"input": c["text"], "dimensions": dim, "input_type": "raw"}
                st_t = time.perf_counter()
                code, body = http_req(f"http://127.0.0.1:{port}/v1/embeddings", payload, timeout=600.0)
                lat_ms = (time.perf_counter() - st_t) * 1000.0
                emb = body["data"][0]["embedding"] if isinstance(body, dict) and body.get("data") else []
                ref_v = ref_vecs[f"{cid}__{dim}"].astype(np.float64)
                vec = np.asarray(emb, dtype=np.float64)
                finite = bool(vec.size == dim and np.isfinite(vec).all())
                norm = float(np.linalg.norm(vec)) if vec.size else 0.0
                cos = cosine(vec, ref_v) if vec.size == dim else 0.0
                max_abs = float(np.max(np.abs(vec - ref_v))) if vec.size == dim else 999.0
                usage = body.get("usage", {}) if isinstance(body, dict) else {}
                ok = (code == 200 and finite and abs(norm - 1.0) <= args.norm_atol and
                      usage.get("prompt_tokens") == c["token_count"] and cos >= args.threshold)
                result["vector_comparisons"].append({
                    "id": cid, "bucket": c["bucket"], "dimension": dim, "http": code,
                    "tokens": usage.get("prompt_tokens"), "expected_tokens": c["token_count"],
                    "finite": finite, "norm": norm, "norm_err": abs(norm - 1.0),
                    "cosine_official": cos, "max_abs_official": max_abs,
                    "latency_ms": round(lat_ms, 2), "pass": ok,
                })
                if dim == native_dim:
                    responses_dump["cases"].append({"id": cid, "dimension": dim, "http": code, "response": body})
                print(f"vec {cid} d={dim}: http={code} tok={usage.get('prompt_tokens')}/{c['token_count']} cos={cos:.10f} lat={lat_ms:.1f}ms pass={ok}", flush=True)

        # Short batch order & isolation check
        texts = [c["text"] for c in ref_manifest["cases"][:3]]
        bcode, bbody = http_req(f"http://127.0.0.1:{port}/v1/embeddings", {"input": texts, "input_type": "raw"})
        batch_ok = False
        batch_cos = []
        if bcode == 200 and isinstance(bbody, dict) and len(bbody.get("data", [])) == 3:
            for idx_i, c in enumerate(ref_manifest["cases"][:3]):
                ref_v = ref_vecs[f"{c['id']}__{native_dim}"].astype(np.float64)
                batch_cos.append(cosine(bbody["data"][idx_i]["embedding"], ref_v))
            batch_ok = all(v >= args.threshold for v in batch_cos)
        result["batch_check"] = {"http": bcode, "cosines": batch_cos, "pass": batch_ok}
        print(f"batch_check: http={bcode} cosines={batch_cos} pass={batch_ok}", flush=True)

        # Latency distribution on short text
        short_text = ref_manifest["cases"][0]["text"]
        for _ in range(11):
            st_t = time.perf_counter()
            http_req(f"http://127.0.0.1:{port}/v1/embeddings", {"input": short_text, "input_type": "raw"})
            result["latency_ms"].append(round((time.perf_counter() - st_t) * 1000.0, 2))

        # Exact 32768-token boundary check (optional)
        b32_path = ref_dir / "boundary_32768.txt"
        if args.test_exact_32768 and b32_path.is_file():
            text_32768 = b32_path.read_text(encoding="utf-8")
            st_t = time.perf_counter()
            c32, b32 = http_req(f"http://127.0.0.1:{port}/v1/embeddings",
                                {"input": text_32768, "input_type": "raw"}, timeout=900.0)
            lat32 = (time.perf_counter() - st_t) * 1000.0
            emb32 = b32["data"][0]["embedding"] if isinstance(b32, dict) and b32.get("data") else []
            vec32 = np.asarray(emb32, dtype=np.float64)
            finite32 = bool(vec32.size == native_dim and np.isfinite(vec32).all())
            norm32 = float(np.linalg.norm(vec32)) if vec32.size else 0.0
            tok32 = b32.get("usage", {}).get("prompt_tokens") if isinstance(b32, dict) else None
            result["boundary_32768"] = {
                "http": c32, "tokens": tok32, "finite": finite32,
                "norm": norm32, "norm_err": abs(norm32 - 1.0),
                "latency_ms": round(lat32, 2),
                "pass": c32 == 200 and tok32 == 32768 and finite32 and abs(norm32 - 1.0) <= args.norm_atol,
            }
            print(f"boundary_32768: {result['boundary_32768']}", flush=True)

        # Rejection checks
        for name, payload, expected_codes in [
            ("bad_dim", {"input": short_text, "dimensions": native_dim + 1}, (400,)),
            ("remote_image_url", {"input": {"image": "https://example.com/a.png"}}, (400,)),
            ("unadapted_vision_501", {"input": {"image": "data:image/png;base64,iVBORw0KGgo="}}, (501,)),
            ("unadapted_audio_501", {"input": {"audio": "data:audio/wav;base64,UklGRg=="}}, (501,)),
            ("overlong_gt_32768", {"input": "a " * 32775, "input_type": "raw"}, (400,)),
            ("input_messages_conflict", {"input": short_text, "messages": [{"role": "user", "content": short_text}]}, (400,)),
        ]:
            rc_http, rbody = http_req(f"http://127.0.0.1:{port}/v1/embeddings", payload)
            result["rejections"].append({
                "name": name, "http": rc_http, "expected": list(expected_codes),
                "pass": rc_http in expected_codes, "body": str(rbody)[:300],
            })
            print(f"reject {name}: http={rc_http} expected={list(expected_codes)} pass={rc_http in expected_codes}", flush=True)
    finally:
        result["cold_run"]["exit_code"] = stop_exact(proc)

    time.sleep(args.cooldown_s)
    io_after = subprocess.run(["ioreg", "-r", "-c", "H1xANELoadBalancer", "-l", "-w", "0"],
                              env=env, capture_output=True, text=True, timeout=30)
    result["cold_run"]["ioreg_lb_pid_clients_after_exit"] = io_after.stdout.count(f"pid {cold_pid}, ghost-ane-embed")

    # Warm start (verify cache hit)
    port_w = free_port()
    warm_log = ev_dir / f"{args.prefix}.service-warm.log"
    t0 = time.perf_counter()
    proc_w = start_server(exe, str(model_dir), str(cache_dir), port_w, warm_log, env)
    try:
        ready_w, _ = wait_ready(port_w, proc_w, timeout_s=600.0)
        warm_ready_s = time.perf_counter() - t0
        warm_text = warm_log.read_text(encoding="utf-8", errors="replace")
        result["warm_run"] = {
            "ready": ready_w, "ready_seconds": round(warm_ready_s, 3),
            "cache_hit_in_log": ("cache=hit" in warm_text or "cache_status=hit" in warm_text or "status=hit" in warm_text),
            "cache_lines": [ln for ln in warm_text.splitlines() if "cache" in ln.lower()][:10],
        }
        if ready_w:
            code, body = http_req(f"http://127.0.0.1:{port_w}/v1/embeddings", {"input": ref_manifest["cases"][0]["text"], "input_type": "raw"})
            if code == 200 and body.get("data"):
                ref_v = ref_vecs[f"{ref_manifest['cases'][0]['id']}__{native_dim}"].astype(np.float64)
                result["warm_run"]["cosine_official"] = cosine(body["data"][0]["embedding"], ref_v)
    finally:
        result["warm_run"]["exit_code"] = stop_exact(proc_w)

    time.sleep(args.cooldown_s)

    # Real ane_trace hardware evidence: sleep control + warm service workload
    sleep_trace = ev_dir / f"{args.prefix}.trace-sleep.json"
    subprocess.run([ane_trace, "--interval", "50", "--idle-ms", "300", "--output", str(sleep_trace), "--", "/bin/sleep", "1"],
                   env=env, check=False, timeout=60)

    workload_trace = ev_dir / f"{args.prefix}.trace-workload.json"
    workload_log = ev_dir / f"{args.prefix}.trace-workload.log"
    workload_py = ev_dir / f"{args.prefix}._workload_tmp.py"
    workload_py.write_text(
        "import json, os, signal, socket, subprocess, sys, time, urllib.request\n"
        "exe, mdir, cdir, logp, text = sys.argv[1:6]\n"
        "s = socket.socket(); s.bind(('127.0.0.1', 0)); port = s.getsockname()[1]; s.close()\n"
        "f = open(logp, 'wb')\n"
        "p = subprocess.Popen([exe, '-m', mdir, '--cache-dir', cdir, '--host', '127.0.0.1', '--port', str(port)], stdout=f, stderr=subprocess.STDOUT)\n"
        "try:\n"
        "    dl = time.monotonic() + 600\n"
        "    while time.monotonic() < dl:\n"
        "        try:\n"
        "            if urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=5).status == 200: break\n"
        "        except Exception: time.sleep(0.3)\n"
        "    time.sleep(1.0)\n"
        "    body = json.dumps({'input': text, 'input_type': 'raw'}).encode()\n"
        "    for _ in range(10):\n"
        "        req = urllib.request.Request(f'http://127.0.0.1:{port}/v1/embeddings', data=body, headers={'Content-Type': 'application/json'})\n"
        "        urllib.request.urlopen(req, timeout=120).read()\n"
        "finally:\n"
        "    if p.poll() is None:\n"
        "        os.kill(p.pid, signal.SIGTERM)\n"
        "        try: p.wait(timeout=20)\n"
        "        except subprocess.TimeoutExpired: os.kill(p.pid, signal.SIGKILL); p.wait(timeout=5)\n"
        "    f.close()\n",
        encoding="utf-8",
    )
    try:
        tr = subprocess.run([
            ane_trace, "--interval", "50", "--idle-ms", "300",
            "--output", str(workload_trace), "--",
            sys.executable, str(workload_py), exe, str(model_dir), str(cache_dir),
            str(workload_log), ref_manifest["cases"][0]["text"],
        ], env=env, check=False, timeout=900)
        result["ane_trace"] = {
            "sleep_trace": str(sleep_trace.name),
            "workload_trace": str(workload_trace.name),
            "workload_rc": tr.returncode,
        }
    finally:
        workload_py.unlink(missing_ok=True)

    if result["latency_ms"]:
        arr = np.asarray(result["latency_ms"], dtype=np.float64)
        result["latency_summary_ms"] = {
            "samples": int(arr.size),
            "p50": round(float(np.percentile(arr, 50)), 2),
            "p95": round(float(np.percentile(arr, 95)), 2),
            "p99": round(float(np.percentile(arr, 99)), 2),
            "min": round(float(arr.min()), 2),
            "max": round(float(arr.max()), 2),
        }

    after_snap = snapshot_dir(model_dir)
    result["source_readonly_unchanged"] = (before_snap == after_snap)

    (ev_dir / f"{args.prefix}.responses.json").write_text(json.dumps(responses_dump, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (ev_dir / f"{args.prefix}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {ev_dir / (args.prefix + '.json')}")
    all_ok = (
        result["source_readonly_unchanged"]
        and result["cold_run"].get("ready")
        and result["warm_run"].get("ready")
        and all(v["pass"] for v in result["vector_comparisons"])
        and result["batch_check"]["pass"]
        and all(r["pass"] for r in result["rejections"])
        and (not args.test_exact_32768 or result.get("boundary_32768", {}).get("pass", False))
    )
    print(f"T47 acceptance overall pass={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
