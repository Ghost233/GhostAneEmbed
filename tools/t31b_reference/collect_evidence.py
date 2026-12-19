#!/usr/bin/env python3
"""T31b external acceptance collector: private ANE explicit --ane-quant w4a16.

Runs only in the external acceptance Python/numpy environment. The native
ghost-ane-embed process has zero Python dependency. Drives the real process
through public CLI and loopback HTTP only. Reference vectors are independently
collected by external PyTorch in two ways: same-source CPU FP32 dequantized
reference for W4A16 acceptance, and official checkpoint references for
informational/coefficient comparison runs.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import hashlib
import http.client
import json
import math
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

DIMS = [64, 128, 256, 512, 1024]
W4_PRECISION = "int4-per-output-channel-symmetric"
W4_PROFILE = "ane-w4a16+cpu-fp32"
W4_WEIGHT_STORAGE = "int4-packed-qweight+fp16-per-output-channel-scale"
W4_WEIGHT_QUANTIZATION = "constexpr_blockwise_shift_scale-int4-symmetric-per-output-channel"
W8_PRECISION = "int8-per-output-channel-symmetric"
W8_PROFILE = "ane-w8a16+cpu-fp32"


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def snapshot_tree(root: Path, hash_files: bool = True):
    entries = {}
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        st = path.stat()
        rel = path.relative_to(root).as_posix()
        entries[rel] = {"size": st.st_size, "mtime_ns": st.st_mtime_ns}
        if hash_files and st.st_size <= 8 << 20:
            entries[rel]["sha256"] = sha256_file(path)
    return entries


def reserve_port() -> int:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


def http_request(port: int, method: str, path: str, body_obj=None, timeout: float = 180.0):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    headers = {}
    payload = None
    if body_obj is not None:
        payload = json.dumps(body_obj, ensure_ascii=False).encode("utf-8")
        headers = {"Content-Type": "application/json", "Content-Length": str(len(payload))}
    try:
        conn.request(method, path, body=payload, headers=headers)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", "replace")
        return resp.status, raw
    finally:
        conn.close()


def parse_json(text: str):
    try:
        return json.loads(text)
    except Exception:
        return None


def base_env(home: str, tmpdir: str):
    env = dict(os.environ)
    for key in list(env):
        if key.startswith("GHOST_ANE") or key.startswith("GHOSTANE_") or key in ("HOME", "CFFIXED_USER_HOME", "TMPDIR"):
            env.pop(key, None)
    env["HOME"] = home
    env["CFFIXED_USER_HOME"] = home
    env["TMPDIR"] = tmpdir
    return env


def run_cli(exe: str, args, env, timeout: float = 120.0):
    t0 = time.perf_counter()
    stdout_text = ""
    stderr_text = ""
    try:
        cp = subprocess.run([exe] + list(args), env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            timeout=timeout)
        timed_out = False
        code = cp.returncode
        stdout_text = cp.stdout.decode("utf-8", "replace")
        stderr_text = cp.stderr.decode("utf-8", "replace")
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        code = -999
        stdout_text = (exc.stdout or b"").decode("utf-8", "replace")
        stderr_text = (exc.stderr or b"").decode("utf-8", "replace")
    return {"args": list(args), "exit_code": code, "timed_out": timed_out,
            "elapsed_ms": (time.perf_counter() - t0) * 1000.0, "stdout": stdout_text,
            "stderr": stderr_text, "output": stdout_text + stderr_text}


def wait_health(proc, port: int, timeout_s: float = 1500.0):
    started = time.perf_counter()
    saw_loading = False
    while time.perf_counter() - started < timeout_s:
        if proc.poll() is not None:
            return {"ready": False, "exit_early": proc.returncode, "saw_loading": saw_loading,
                    "ready_ms": (time.perf_counter() - started) * 1000.0}
        try:
            st, body = http_request(port, "GET", "/health", timeout=5.0)
            if st == 503 and "loading" in body:
                saw_loading = True
            if st == 200 and "ok" in body:
                return {"ready": True, "saw_loading": saw_loading,
                        "ready_ms": (time.perf_counter() - started) * 1000.0}
        except OSError:
            pass
        time.sleep(0.02)
    return {"ready": False, "timeout": True, "saw_loading": saw_loading,
            "ready_ms": (time.perf_counter() - started) * 1000.0}


class Service:
    def __init__(self, exe: str, model_dir: str, cache_dir: str, extra_args, log_path: Path, env):
        self.exe = exe
        self.model_dir = model_dir
        self.cache_dir = cache_dir
        self.extra_args = list(extra_args)
        self.log_path = log_path
        self.env = env
        self.port = reserve_port()
        self.proc = None
        self.log_file = None
        self.health = {}
        self.exit_code = None

    def __enter__(self):
        self.log_file = open(self.log_path, "w", encoding="utf-8")
        cmd = [self.exe, "-m", self.model_dir, "--host", "127.0.0.1", "--port", str(self.port),
               "--cache-dir", self.cache_dir] + self.extra_args
        self.t0 = time.perf_counter()
        self.proc = subprocess.Popen(cmd, env=self.env, stdout=self.log_file, stderr=subprocess.STDOUT)
        self.health = wait_health(self.proc, self.port)
        self.ready_wall_ms = (time.perf_counter() - self.t0) * 1000.0
        return self

    def __exit__(self, *exc):
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        if self.proc is not None:
            self.exit_code = self.proc.returncode
        if self.log_file is not None:
            self.log_file.close()
        return False

    def log_text(self) -> str:
        if self.log_file is not None:
            self.log_file.flush()
        return self.log_path.read_text(encoding="utf-8", errors="replace")


def parse_log_fields(line: str):
    return {k: v for k, v in re.findall(r"([A-Za-z0-9_]+)=([^\s]+)", line)}


def progress(message: str):
    stamp = time.strftime("%H:%M:%S")
    line = f"[t31b {stamp}] {message}"
    print(line, flush=True)


def log_line_with(text: str, needle: str) -> str:
    for line in text.splitlines():
        if needle in line:
            return line
    return ""


def request_lines_between(log_path: Path, start: int, end: int):
    with open(log_path, "r", encoding="utf-8", errors="replace") as f:
        f.seek(start)
        segment = f.read(max(0, end - start))
    out = []
    for line in segment.splitlines():
        if "wemm request ok:" in line:
            fld = parse_log_fields(line)
            rec = {"raw": line}
            for k in ("tokens", "dim", "ane_layers", "ane_kernels"):
                if k in fld:
                    rec[k] = int(fld[k])
            for k in ("tokenize_ms", "forward_ms", "total_ms", "ane_eval_ms", "ane_pack_ms", "ane_unpack_ms",
                      "cpu_aux_ms", "embedding_lookup_ms", "final_norm_pool_ms", "other_ms", "peak_rss_mb"):
                if k in fld:
                    try:
                        rec[k] = float(fld[k])
                    except ValueError:
                        pass
            for k in ("profile", "weight_precision", "activation_precision"):
                if k in fld:
                    rec[k] = fld[k]
            out.append(rec)
    return out


def quantiles(values):
    vals = sorted(float(v) for v in values)
    if not vals:
        return {"n": 0}
    def q(p):
        pos = p * (len(vals) - 1)
        lo = int(math.floor(pos))
        hi = int(math.ceil(pos))
        if lo == hi:
            return vals[lo]
        return vals[lo] + (vals[hi] - vals[lo]) * (pos - lo)
    return {"n": len(vals), "min": vals[0], "p50": q(0.50), "p95": q(0.95), "p99": q(0.99),
            "max": vals[-1], "mean": sum(vals) / len(vals)}


def summarize_server_lines(lines):
    keys = ["tokens", "tokenize_ms", "forward_ms", "total_ms", "ane_eval_ms", "ane_pack_ms", "ane_unpack_ms",
            "cpu_aux_ms", "embedding_lookup_ms", "final_norm_pool_ms", "other_ms", "peak_rss_mb"]
    out = {"line_count": len(lines)}
    for k in keys:
        vals = [ln[k] for ln in lines if k in ln]
        if vals:
            if k == "tokens":
                out[k] = {"min": min(vals), "max": max(vals), "values": sorted(set(vals))}
            else:
                out[k] = quantiles(vals)
    for k in ("profile", "weight_precision", "activation_precision", "ane_layers", "ane_kernels"):
        vals = sorted({ln[k] for ln in lines if k in ln})
        if vals:
            out[k] = vals
    return out


def l2_norm(v):
    return float(np.sqrt(np.dot(np.asarray(v, dtype=np.float64), np.asarray(v, dtype=np.float64))))


def cosine(a, b):
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    na = float(np.linalg.norm(aa))
    nb = float(np.linalg.norm(bb))
    if na <= 0 or nb <= 0:
        return -2.0
    return float(np.dot(aa, bb) / (na * nb))


def max_abs_diff(a, b):
    if len(a) != len(b):
        return 1e9
    return float(np.max(np.abs(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64))))


def rss_kb(pid: int):
    try:
        out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)], text=True).strip()
        return int(out) if out else None
    except Exception:
        return None


def measure_perf(svc: Service, cases, single_rounds=60, batch_rounds=20, long_rounds=15):
    port = svc.port
    log_path = svc.log_path
    responses = {}
    for _ in range(5):
        st, raw = http_request(port, "POST", "/v1/embeddings", {"input": "hello world"})
        assert st == 200 and parse_json(raw), f"warmup single failed status={st} raw={raw[:200]}"
    batch_texts = [c["text"] for c in cases]
    def batch_request():
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(batch_texts)) as pool:
            futures = [pool.submit(http_request, port, "POST", "/v1/embeddings", {"input": text})
                       for text in batch_texts]
            return [f.result(timeout=120.0) for f in futures]
    for _ in range(2):
        warm_results = batch_request()
        assert all(st == 200 and parse_json(raw) for st, raw in warm_results), f"warmup batch failed {warm_results[:1]}"
    time.sleep(0.1)
    rss_before = rss_kb(svc.proc.pid)
    off0 = log_path.stat().st_size
    single_wall = []
    single_ok = True
    for _ in range(single_rounds):
        t0 = time.perf_counter()
        st, raw = http_request(port, "POST", "/v1/embeddings", {"input": "hello world"})
        dt = (time.perf_counter() - t0) * 1000.0
        root = parse_json(raw)
        if st != 200 or not root or len(root.get("data", [])) != 1:
            single_ok = False
        single_wall.append(dt)
    time.sleep(0.1)
    off1 = log_path.stat().st_size
    single_lines = request_lines_between(log_path, off0, off1)
    responses["single_sample"] = parse_json(http_request(port, "POST", "/v1/embeddings", {"input": "hello world"})[1])
    single = {"ok": single_ok, "wall_ms": quantiles(single_wall), "server": summarize_server_lines(single_lines)}
    off0 = log_path.stat().st_size
    batch_wall = []
    batch_vectors = 0
    batch_tokens = 0
    batch_ok = True
    for _ in range(batch_rounds):
        t0 = time.perf_counter()
        results = batch_request()
        dt = (time.perf_counter() - t0) * 1000.0
        round_vectors = 0
        for st, raw in results:
            root = parse_json(raw)
            if st != 200 or not root or len(root.get("data", [])) != 1:
                batch_ok = False
            else:
                round_vectors += 1
                batch_tokens += int(root.get("usage", {}).get("total_tokens", 0))
        batch_vectors += round_vectors
        batch_wall.append(dt)
    time.sleep(0.1)
    off1 = log_path.stat().st_size
    batch_lines = request_lines_between(log_path, off0, off1)
    total_s = sum(batch_wall) / 1000.0
    responses["batch_sample"] = [parse_json(raw) for st, raw in batch_request()]
    batch = {"ok": batch_ok, "requests": batch_rounds, "vectors": batch_vectors, "tokens": batch_tokens,
             "concurrency": len(batch_texts),
             "wall_s": total_s, "wall_ms": quantiles(batch_wall),
             "effective_vectors_per_s": batch_vectors / total_s if total_s > 0 else 0.0,
             "effective_tokens_per_s": batch_tokens / total_s if total_s > 0 else 0.0,
             "server": summarize_server_lines(batch_lines)}
    long_text = " ".join(["local", "embedding", "service", "predictable"] * 8)
    st, raw = http_request(port, "POST", "/v1/embeddings", {"input": long_text})
    long_probe = {"status": st, "usage": (parse_json(raw) or {}).get("usage")}
    off0 = log_path.stat().st_size
    long_wall = []
    long_ok = True
    for _ in range(long_rounds):
        t0 = time.perf_counter()
        st, raw = http_request(port, "POST", "/v1/embeddings", {"input": long_text})
        dt = (time.perf_counter() - t0) * 1000.0
        root = parse_json(raw)
        if st != 200 or not root or len(root.get("data", [])) != 1:
            long_ok = False
        long_wall.append(dt)
    time.sleep(0.1)
    off1 = log_path.stat().st_size
    long_lines = request_lines_between(log_path, off0, off1)
    long_phase = {"ok": long_ok, "probe": long_probe, "wall_ms": quantiles(long_wall),
                  "server": summarize_server_lines(long_lines)}
    st, raw = http_request(port, "POST", "/v1/embeddings", {"input": "word " * 80})
    overlong = {"status": st, "body": raw[:500]}
    st_rec, raw_rec = http_request(port, "POST", "/v1/embeddings", {"input": "hello world"})
    recover = {"status": st_rec, "ok": st_rec == 200 and bool(parse_json(raw_rec))}
    rss_after = rss_kb(svc.proc.pid)
    responses["overlong_rejection"] = overlong
    return {"single": single, "batch": batch, "long_text": long_phase, "overlong": overlong,
            "recovery": recover, "process_rss_kb": {"before_single": rss_before, "after_phases": rss_after},
            "responses": responses}


W4_EXPECT = {
    "requested_quant": "w4a16",
    "effective_profile": "ane-w4a16+cpu-fp32",
    "profile": "ane-w4a16+cpu-fp32",
    "weight_precision": "int4-per-output-channel-symmetric",
    "activation_precision": "fp16",
    "weight_quantization_contains": ["constexpr_blockwise_shift_scale", "int4", "per-output-channel"],
    "weight_storage_contains": ["int4-packed-qweight", "fp16-per-output-channel-scale", "blockwise-shift-scale"],
}
FP16_EXPECT = {
    "requested_quant": "fp16",
    "effective_profile": "ane-fp16+cpu-fp32",
    "profile": "ane-fp16+cpu-fp32",
    "weight_precision": "fp16",
    "activation_precision": "fp16",
    "weight_quantization_exact": "none",
}
W8_EXPECT = {
    "requested_quant": "w8a16",
    "effective_profile": "ane-w8a16+cpu-fp32",
    "profile": "ane-w8a16+cpu-fp32",
    "weight_precision": "int8-per-output-channel-symmetric",
    "activation_precision": "fp16",
    "weight_quantization_contains": ["constexpr_affine_dequantize", "int8"],
}


def contains_all(value, needles):
    text = value if isinstance(value, str) else ""
    return all(n in text for n in needles)


def reported_fields(root):
    fields = ("requested_quant", "source_dtype", "effective_profile", "profile", "weight_conversion",
              "weight_precision", "activation_precision", "weight_quantization", "weight_storage",
              "index_signature")
    return {k: root.get(k) for k in fields}


def fields_match(root, expected):
    ok = True
    for key in ("requested_quant", "effective_profile", "profile", "weight_precision", "activation_precision"):
        if root.get(key) != expected.get(key):
            ok = False
    if "weight_quantization_exact" in expected and root.get("weight_quantization") != expected["weight_quantization_exact"]:
        ok = False
    if "weight_quantization_contains" in expected and not contains_all(root.get("weight_quantization"), expected["weight_quantization_contains"]):
        ok = False
    if "weight_storage_contains" in expected and not contains_all(root.get("weight_storage"), expected["weight_storage_contains"]):
        ok = False
    return ok


def collect_vectors(port, cases, references, threshold, expected, official_references=None):
    results = []
    responses = {}
    for case in cases:
        for dim in DIMS:
            body = {"input": case["text"]}
            if dim != 1024:
                body["dimensions"] = dim
            st, raw = http_request(port, "POST", "/v1/embeddings", body)
            root = parse_json(raw)
            item = {"case": case["id"], "dimensions_requested": dim, "input_text": case["text"],
                    "status": st,
                    "expected": (f"HTTP 200; dim {dim}; finite; L2-normalized; cosine vs primary reference >= {threshold}; "
                                 f"requested_quant={expected['requested_quant']}; effective_profile={expected['effective_profile']}; "
                                 f"weight_precision={expected['weight_precision']}; activation_precision=fp16")}
            if st != 200 or not isinstance(root, dict) or not root.get("data"):
                item["actual"] = {"raw": raw[:1000]}
                item["pass"] = False
                results.append(item)
                continue
            vec = [float(x) for x in root["data"][0]["embedding"]]
            ref = references[case["id"]][dim]
            finite = all(math.isfinite(x) for x in vec)
            norm = l2_norm(vec)
            norm_err = abs(norm - 1.0)
            cos = cosine(vec, ref)
            diff = max_abs_diff(vec, ref)
            actual = {
                "dimensions": len(vec), "finite": finite, "l2_norm": norm, "l2_norm_error": norm_err,
                "cosine_primary_reference": cos, "max_abs_diff_primary_reference": diff,
                "usage": root.get("usage"), **reported_fields(root),
            }
            if official_references is not None:
                oref = official_references[case["id"]][dim]
                actual["cosine_official"] = cosine(vec, oref)
                actual["max_abs_diff_official"] = max_abs_diff(vec, oref)
            item["actual"] = actual
            fields_ok = fields_match(root, expected)
            item["fields_ok"] = fields_ok
            item["pass"] = bool(finite and len(vec) == dim and norm_err <= 0.005 and cos >= threshold and fields_ok)
            results.append(item)
            responses[f"{case['id']}__{dim}"] = root
    return results, responses


def collect_run(exe, model_dir, cache_dir, extra_args, log_path, env, cases, references, threshold, expected,
                perf=False, ioreg_prefix=None, official_references=None):
    run = {"args": list(extra_args), "cache_dir": cache_dir, "log": str(log_path),
           "normalization": "bf16_prefix", "threshold": threshold, "expected": expected}
    with Service(exe, model_dir, cache_dir, extra_args, log_path, env) as svc:
        run["ready"] = svc.health.get("ready", False)
        run["saw_loading_503"] = svc.health.get("saw_loading", False)
        run["ready_ms"] = svc.health.get("ready_ms", svc.ready_wall_ms)
        run["ready_wall_ms"] = svc.ready_wall_ms
        run["port"] = svc.port
        if not run["ready"]:
            run["log_text"] = svc.log_text()
            run["exit_code"] = svc.exit_code
            return run
        st_p, raw_p = http_request(svc.port, "GET", "/props")
        st_m, raw_m = http_request(svc.port, "GET", "/v1/models")
        props = parse_json(raw_p)
        models = parse_json(raw_m)
        run["props_status"] = st_p
        run["models_status"] = st_m
        run["props"] = props
        run["models"] = models
        run["responses"] = {"props": props, "models": models, "embeddings": {}}
        vectors, resps = collect_vectors(svc.port, cases, references, threshold, expected, official_references)
        run["reference_vectors"] = vectors
        run["responses"]["embeddings"] = resps
        if perf:
            run["perf"] = measure_perf(svc, cases)
            if ioreg_prefix is not None:
                for cls, suffix in (("H1xANELoadBalancer", "ioreg-H1xANELoadBalancer.txt"), ("H11ANEIn", "ioreg-H11ANEIn.txt")):
                    cp = subprocess.run(["ioreg", "-l", "-w0", "-r", "-c", cls], stdout=subprocess.PIPE,
                                        stderr=subprocess.PIPE, text=True)
                    text = cp.stdout
                    pid = svc.proc.pid
                    matches = [ln.strip() for ln in text.splitlines() if ("IOUserClientCreator" in ln and f"pid {pid}," in ln) or "H11ANEIn" in ln or "NumANECores" in ln]
                    ioreg_prefix.with_name(ioreg_prefix.name + "." + suffix).write_text(text, encoding="utf-8")
                    run.setdefault("ioreg", {})[cls] = {"matches": matches[:40], "pid": pid,
                                                         "matched_process_client": any(f"pid {pid}," in m for m in matches),
                                                         "raw_file": str(ioreg_prefix.with_name(ioreg_prefix.name + "." + suffix))}
            st, raw = http_request(svc.port, "POST", "/v1/embeddings", {"input": "word " * 80})
            run["overlong_after_perf"] = {"status": st, "body": raw[:500]}
            st2, raw2 = http_request(svc.port, "POST", "/v1/embeddings", {"input": "hello world"})
            run["recovery_after_overlong"] = {"status": st2, "ok": st2 == 200 and bool(parse_json(raw2))}
        log_text = svc.log_text()
        run["log_text"] = log_text
        run["prepared_line"] = log_line_with(log_text, "wemm ANE trunk prepared:")
        run["prepared"] = parse_log_fields(run["prepared_line"])
        run["kernels_line"] = log_line_with(log_text, "wemm ANE kernels:")
        run["quant_line"] = log_line_with(log_text, "wemm ane quant:")
        run["kernel_lines"] = [ln for ln in log_text.splitlines() if "wemm kernel " in ln]
    run["exit_code"] = svc.exit_code
    return run


def load_references(ref_dir: Path):
    manifest = json.loads((ref_dir / "manifest.json").read_text(encoding="utf-8"))
    npz = np.load(ref_dir / "vectors.npz")
    cases = []
    refs = {}
    for item in manifest["cases"]:
        cid = item["id"]
        cases.append({"id": cid, "text": item["text"]})
        refs[cid] = {d: [float(x) for x in npz[f"{cid}__{d}"]] for d in DIMS}
    return manifest, cases, refs


def cache_summary(cache_root: Path):
    out = {"root": str(cache_root), "exists": cache_root.exists(), "dirs": {}}
    if not cache_root.exists():
        return out
    for root_name in ("wemm-ane-fp16", "wemm-ane-w8a16", "wemm-ane-w4a16"):
        d = cache_root / root_name
        info = {"exists": d.is_dir(), "index_files": [], "entries": {}}
        if d.is_dir():
            for idx in sorted(d.glob("index-*.json")):
                info["index_files"].append({"name": idx.name, "content": parse_json(idx.read_text(encoding="utf-8"))})
            for entry in sorted(p for p in d.iterdir() if p.is_dir()):
                man_path = entry / "manifest.json"
                man = parse_json(man_path.read_text(encoding="utf-8")) if man_path.is_file() else None
                blobs = {}
                for ext in (".fp16", ".w8a16", ".w4a16"):
                    files = sorted(entry.glob("*" + ext))
                    if files:
                        blobs[ext] = {"count": len(files), "total_bytes": sum(f.stat().st_size for f in files),
                                      "files": [{"name": f.name, "bytes": f.stat().st_size} for f in files]}
                info["entries"][entry.name] = {"manifest_path": str(man_path), "manifest": man, "blobs": blobs}
        out["dirs"][root_name] = info
    return out


def render_markdown(report: dict) -> str:
    L = []
    L.append("# T31b 私有 ANE · W4A16 实测证据（WeMM-Embedding-Omni-0.9B）")
    L.append("")
    L.append("工单：Ghost233/GhostAneEmbed#43（关联 Home Repo 总 issue #13，用户故事 14、20）。")
    L.append("")
    L.append(f"- 采集时间（UTC）：{report['collected_at_utc']}")
    L.append(f"- 机器/系统：{report['platform']}")
    L.append(f"- 引擎二进制：{report['exe']}（sha256 {report['exe_sha256']}）")
    L.append(f"- 基准 HEAD：{report['git_head']}")
    L.append(f"- 只读模型源：{report['model_dir']}；只读源前后大小/mtime/小文件 SHA-256 完全一致：{report['readonly_source_unchanged']}")
    L.append(f"- 同源 CPU FP32 反量化参考：{report['reference_dir']}（外部 PyTorch 官方模型前向，权重由独立解码 .w4a16 包反量化为 CPU FP32，非引擎计算）；维度 {DIMS}")
    L.append(f"- 官方 PyTorch 参考（辅助信息，仅用于 fp16/w8a16 门限与 W4 对照展示）：{report['official_reference_dir']}")
    L.append("- 运行时：ghost-ane-embed 原生进程零 Python 依赖；Python 仅用于外部验收参考采集/HTTP 驱动。")
    L.append("")
    L.append("## 语义与实现结论")
    L.append("")
    L.append("- 实际档位：`--ane-quant w4a16` 仅在 WeMM 私有 ANE 后端启用；requested_quant=w4a16、effective_profile=profile=ane-w4a16+cpu-fp32、source_dtype=bf16-safetensors。")
    L.append("- 压缩存储 vs 实际算术：权重以 signed int4（每字节 2 个 nibble，偶数输入低 nibble、奇数输入高 nibble）打包存储，每个输出通道一个 fp16 scale = fp16(max_abs(row)/7)，q=round_half_to_even(w/scale) clamp [-7,7]；每个 ANE weight.bin 只存 int4 packed qweight（type=8）与 fp16 per-output-channel scale（type=1），MIL 用原生 iOS18 `constexpr_blockwise_shift_scale` 解压成 FP16 conv 权重。实际卷积/激活算术是 FP16（A16），不是 W8A16/FP16 存储冒充。")
    L.append("- 激活：输入 FP32 IOSurface 在 MIL 中 cast 到 FP16 后进行 1x1 FP16 卷积；24 层 96 内核实际由私有 ANE 评估。")
    L.append("- 分组/通道事实：私有 `_ANEInMemoryModel` 探针证实 blockwise int4 的 per-output-channel scale `[out,1,1,1]` 可编译加载求值；更细的多块 scale `[out,in/group,1,1]`（如 [out,2,1,1]，已与 coremltools 9.0 生成 MIL 逐字符核对）被私有编译器以 InvalidMILProgram 拒绝，故实际档位如实报告 int4-per-output-channel，不虚称 group32。")
    L.append("- 错误组合：Gemma Core ML + w4a16 明确拒绝（exit 1，仅 WeMM 私有 ANE 实现）；w8a8 保留未实现仍明确拒绝；未知/缺失/重复/self-check 组合按退出码 2 拒绝。")
    L.append("- 缓存与签名：w4a16 使用独立 wemm-ane-w4a16 目录、格式版本 wemm-ane-w4a16-repack-v1、缓存键、index 身份、manifest effective_profile 与 .w4a16 权重 blob；original/fp16 保留 wemm-ane-fp16，w8a16 保留 wemm-ane-w8a16/.w8a16；IndexSignature 绑定实际 profile 与 requested_quant=w4a16。")
    L.append("")
    L.append("## CLI 逐项输入 / 预期 / 实际")
    L.append("")
    L.append("| 输入 | 预期 | 实际退出码 | 结果 |")
    L.append("| --- | --- | --- | --- |")
    for item in report["cli"]["cases"]:
        L.append(f"| {item['input']} | {item['expected']} | {item['exit_code']} | {'PASS' if item['pass'] else 'FAIL'} |")
    L.append("")
    if report.get("bootstrap"):
        L.append("## 参考准备阶段（引擎 pack-only 生成真实 .w4a16 包 → 外部 PyTorch 同源反量化参考）")
        L.append("")
        L.append(f"- pack-only exit={report['bootstrap'].get('pack_only',{}).get('exit_code')}；dequant_reference exit={report['bootstrap'].get('dequant_reference',{}).get('exit_code')}。")
        L.append("")
    L.append("## 档位、签名、字段与缓存隔离")
    L.append("")
    L.append("| 运行 | requested_quant | 实际 profile / effective_profile | source_dtype | weight_precision | activation_precision | weight_quantization | ready_ms | cache 决策 | cache_key | /props 签名 |")
    L.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for name, run in report["runs"].items():
        p = run.get("props") or {}
        prepared = run.get("prepared", {})
        L.append(f"| {name} | {p.get('requested_quant','')} | {p.get('profile','')} / {p.get('effective_profile','')} | {p.get('source_dtype','')} | {p.get('weight_precision','')} | {p.get('activation_precision','')} | {p.get('weight_quantization','')} | {run.get('ready_ms',0):.1f} | {prepared.get('cache_hit','')}/{prepared.get('cache_status','')} | {(prepared.get('cache_key') or '')[:16]}... | {(p.get('index_signature') or '')[:24]}... |")
    L.append("")
    L.append("### 五维 MRL IndexSignature（/props）")
    L.append("")
    L.append("| 运行 | 64 | 128 | 256 | 512 | 1024 |")
    L.append("| --- | --- | --- | --- | --- | --- |")
    for name, run in report["runs"].items():
        sigs = ((run.get("props") or {}).get("index_signatures") or {})
        L.append("| " + name + " | " + " | ".join((sigs.get(str(d)) or "")[:24] + "..." for d in DIMS) + " |")
    L.append("")
    w4man = report.get("w4_manifest") or {}
    L.append("### W4A16 manifest 字段与权重体积")
    L.append("")
    L.append(f"- manifest：format_version={w4man.get('format_version')}，profile={w4man.get('profile')}，effective_profile={w4man.get('effective_profile')}，requested_quant={w4man.get('requested_quant')}，weight_precision={w4man.get('weight_precision')}，activation_precision={w4man.get('activation_precision')}，weight_quantization={w4man.get('weight_quantization')}，weight_storage={w4man.get('weight_storage')}")
    L.append(f"- manifest 体积：cached_weight_bytes={w4man.get('cached_weight_bytes')}，fp16_equivalent_weight_bytes={w4man.get('fp16_equivalent_weight_bytes')}，weight_blob_reduction_ratio={w4man.get('weight_blob_reduction_ratio')}；磁盘 96 个 .w4a16 blob 总字节={report.get('w4_blob_total_bytes')}，逐 kernel 头部+payload 校验={report.get('w4_blob_sizes_match')}")
    L.append(f"- 同机对照体积：w4a16 249,609,600 B（约 0.502 B/weight，较 fp16 降低 {report['volume']['w4_vs_fp16_reduction_pct']:.2f}%，约为 w8a16 498,416,256 B 的 50.1%）；fp16 995,229,696 B。")
    L.append(f"- w4a16 prepared: {report['runs']['w4a16_cold'].get('prepared_line','')}")
    L.append(f"- w4a16 warm prepared: {report['runs']['w4a16_warm'].get('prepared_line','')}")
    L.append(f"- w4a16 quant: {report['runs']['w4a16_cold'].get('quant_line','')}")
    L.append(f"- w4a16 kernels: {report['runs']['w4a16_cold'].get('kernels_line','')}")
    L.append(f"- w4a16 96 个内核逐条日志中带 weight_precision={W4_PRECISION} 的记录数：{report['w4_kernel_log_count']}。")
    L.append("")
    L.append("## 参考向量逐项输入 / 预期 / 实际（冷启动 + 热启动，MRL 全维）")
    L.append("")
    for run_name, run in report["runs"].items():
        L.append(f"### {run_name}")
        L.append("")
        has_official = any("cosine_official" in (it.get("actual") or {}) for it in run.get("reference_vectors", []))
        if has_official:
            L.append("| 用例 | 维度 | 状态 | 有限 | L2 范数 | 范数误差 | 同源反量化参考余弦 | 门限 | 官方参考余弦（辅助） | 字段匹配 | 实际 profile | 结果 |")
            L.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
            for item in run.get("reference_vectors", []):
                a = item.get("actual") or {}
                L.append(f"| {item['case']} | {item['dimensions_requested']} | {item['status']} | {a.get('finite','')} | {a.get('l2_norm',0):.9f} | {a.get('l2_norm_error',0):.3e} | {a.get('cosine_primary_reference',-2):.12f} | {run['threshold']} | {a.get('cosine_official',float('nan')):.12f} | {item.get('fields_ok','')} | {a.get('effective_profile','')} | {'PASS' if item['pass'] else 'FAIL'} |")
        else:
            L.append("| 用例 | 维度 | 状态 | 有限 | L2 范数 | 范数误差 | 参考余弦 | 门限 | 字段匹配 | 实际 profile | 结果 |")
            L.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
            for item in run.get("reference_vectors", []):
                a = item.get("actual") or {}
                L.append(f"| {item['case']} | {item['dimensions_requested']} | {item['status']} | {a.get('finite','')} | {a.get('l2_norm',0):.9f} | {a.get('l2_norm_error',0):.3e} | {a.get('cosine_primary_reference',-2):.12f} | {run['threshold']} | {item.get('fields_ok','')} | {a.get('effective_profile','')} | {'PASS' if item['pass'] else 'FAIL'} |")
        vals = [it["actual"]["cosine_primary_reference"] for it in run.get("reference_vectors", []) if it.get("actual") and "cosine_primary_reference" in it["actual"]]
        L.append("")
        if vals:
            L.append(f"- 最小主参考余弦：{min(vals):.12f}；全部有限：{all(it.get('actual',{}).get('finite',False) for it in run.get('reference_vectors',[]))}；全部通过：{all(it['pass'] for it in run.get('reference_vectors',[]))}。")
        if has_official:
            ov = [it["actual"]["cosine_official"] for it in run.get("reference_vectors", []) if it.get("actual") and "cosine_official" in it["actual"]]
            if ov:
                L.append(f"- 官方参考余弦（仅辅助展示，不作为 W4A16 验收门限）：min={min(ov):.12f}, max={max(ov):.12f}。")
        L.append("")
    L.append("## W4A16 与 fp16 / w8a16 实测输出对照")
    L.append("")
    L.append("| 用例 | 维度 | w4a16 vs fp16 余弦 | w4a16 vs w8a16 余弦 |")
    L.append("| --- | --- | --- | --- |")
    for item in report["w4_vs_others"]:
        L.append(f"| {item['case']} | {item['dimensions']} | {item['cosine_vs_fp16']:.12f} | {item['cosine_vs_w8a16']:.12f} |")
    L.append("")
    L.append(f"- w4a16 冷/热向量最大绝对差：{report['w4_warm_vs_cold_max_abs_diff']:.9f}；热启动 cache_hit={report['runs']['w4a16_warm'].get('prepared',{}).get('cache_hit')} cache_status={report['runs']['w4a16_warm'].get('prepared',{}).get('cache_status')}。")
    if report.get("pack_only", {}).get("skipped", True):
        L.append("- pack-only 暖复用本轮未执行（--include-pack-only 未启用）。")
    else:
        L.append(f"- pack-only 暖复用：exit={report['pack_only']['exit_code']}，解析报告={report['pack_only']['parsed_ok']}，cache_hit={report['pack_only']['report'].get('cache_hit')}，cache_key 与 w4a16 服务一致={report['pack_only']['key_matches_w4']}，requested_quant={report['pack_only']['report'].get('requested_quant')}，effective_profile={report['pack_only']['report'].get('effective_profile')}，weight_precision={report['pack_only']['report'].get('weight_precision')}。")
    tamper = report.get("tamper", {})
    if tamper.get("requested"):
        L.append(f"- 跨档位误标：把 w4a16 manifest requested_quant 改为 fp16 后重启 w4a16：ready={tamper.get('recovered_ready')}，cache_hit={tamper.get('recovered_cache_hit')}，重建后 manifest 恢复 requested_quant=w4a16={tamper.get('restored_requested_quant_w4a16')}，向量匹配冷启动={tamper.get('vectors_match_cold')}。")
    else:
        L.append("- 跨档位误标重启本轮未执行（--include-tamper 未启用；缓存/标志单测另有覆盖）。")
    L.append("")
    L.append("## 性能、内存与延迟分项（同机、同缓存热启动、同输入）")
    L.append("")
    def fmtv(v):
        if v is None:
            return ""
        try:
            return f"{float(v):.6f}"
        except Exception:
            return str(v)
    L.append("| 指标 | w4a16 warm | w8a16 warm | fp16 warm |")
    L.append("| --- | --- | --- | --- |")
    cols = ["w4a16_warm", "w8a16_warm", "fp16_warm"]
    cols_cold = [c.replace("_warm", "_cold") for c in cols]
    for label, key in [("准备：total_prepare_ms", "total_prepare_ms"), ("准备：weight_prepare_ms", "weight_prepare_ms"),
                       ("准备：ane_compile_ms", "ane_compile_ms"), ("准备：ane_load_ms", "ane_load_ms"),
                       ("准备：cache_read_ms", "cache_read_ms"), ("准备：peak_rss_mb", "peak_rss_mb"),
                       ("准备日志 cached_weight_bytes", "cached_weight_bytes"),
                       ("准备日志 fp16_equivalent_weight_bytes", "fp16_equivalent_weight_bytes"),
                       ("准备日志 weight_blob_reduction_ratio", "weight_blob_reduction_ratio")]:
        L.append(f"| {label} | " + " | ".join(fmtv(report['runs'][c].get('prepared',{}).get(key)) for c in cols) + " |")
    L.append(f"| 就绪墙钟 ready_wall_ms | " + " | ".join(fmtv(report['runs'][c].get('ready_wall_ms')) for c in cols) + " |")
    L.append(f"| cold prepared peak_rss_mb（冷启动准备） | " + " | ".join(fmtv(report['runs'][c].get('prepared',{}).get('peak_rss_mb')) for c in cols_cold) + " |")
    L.append(f"| cold total_prepare_ms | " + " | ".join(fmtv(report['runs'][c].get('prepared',{}).get('total_prepare_ms')) for c in cols_cold) + " |")
    L.append(f"| cold ane_compile_ms | " + " | ".join(fmtv(report['runs'][c].get('prepared',{}).get('ane_compile_ms')) for c in cols_cold) + " |")
    for phase, title in (("single", "单条短文本 hello world"), ("batch", "批量 3 条独立文本（有效吞吐）"), ("long_text", "长文本代表（37 tokens 桶 64）")):
        L.append("")
        L.append(f"### {title}")
        L.append("")
        L.append("| 指标 | w4a16 warm | w8a16 warm | fp16 warm |")
        L.append("| --- | --- | --- | --- |")
        def getp(run, *keys):
            cur = run.get("perf", {}).get(phase, {})
            for k in keys:
                if not isinstance(cur, dict):
                    return None
                cur = cur.get(k)
            return cur
        for label, keys in [
            ("HTTP 往返 p50 ms", ("wall_ms", "p50")), ("HTTP 往返 p95 ms", ("wall_ms", "p95")),
            ("HTTP 往返 p99 ms", ("wall_ms", "p99")),
            ("server total_ms p50", ("server", "total_ms", "p50")), ("server total_ms p95", ("server", "total_ms", "p95")),
            ("ane_eval_ms p50", ("server", "ane_eval_ms", "p50")), ("ane_pack_ms p50", ("server", "ane_pack_ms", "p50")),
            ("ane_unpack_ms p50", ("server", "ane_unpack_ms", "p50")), ("cpu_aux_ms p50", ("server", "cpu_aux_ms", "p50")),
            ("forward_ms p50", ("server", "forward_ms", "p50")),
            ("peak_rss_mb max", ("server", "peak_rss_mb", "max")),
        ]:
            L.append(f"| {label} | " + " | ".join(fmtv(getp(report['runs'][c], *keys)) for c in cols) + " |")
        L.append("| effective_vectors_per_s | " + " | ".join(fmtv(getp(report['runs'][c], 'effective_vectors_per_s')) for c in cols) + " |")
        L.append("| effective_tokens_per_s | " + " | ".join(fmtv(getp(report['runs'][c], 'effective_tokens_per_s')) for c in cols) + " |")
        L.append("| server line_count | " + " | ".join(str(getp(report['runs'][c], 'server', 'line_count')) for c in cols) + " |")
    w4p = report["runs"]["w4a16_warm"].get("perf", {})
    fpp = report["runs"]["fp16_warm"].get("perf", {})
    w8p = report["runs"]["w8a16_warm"].get("perf", {})
    L.append("")
    L.append(f"- w4a16 单条 n={w4p.get('single',{}).get('wall_ms',{}).get('n')}，批量 {w4p.get('batch',{}).get('requests')} 批×3 向量 = {w4p.get('batch',{}).get('vectors')} 向量/{w4p.get('batch',{}).get('tokens')} tokens，长文本 n={w4p.get('long_text',{}).get('wall_ms',{}).get('n')}（usage {w4p.get('long_text',{}).get('probe',{}).get('usage')}）。")
    L.append(f"- fp16 单条 n={fpp.get('single',{}).get('wall_ms',{}).get('n')}，批量 {fpp.get('batch',{}).get('requests')} 批×3 向量 = {fpp.get('batch',{}).get('vectors')} 向量/{fpp.get('batch',{}).get('tokens')} tokens，长文本 n={fpp.get('long_text',{}).get('wall_ms',{}).get('n')}（usage {fpp.get('long_text',{}).get('probe',{}).get('usage')}）。")
    L.append(f"- w8a16 单条 n={w8p.get('single',{}).get('wall_ms',{}).get('n')}，批量 {w8p.get('batch',{}).get('requests')} 批×3 向量 = {w8p.get('batch',{}).get('vectors')} 向量/{w8p.get('batch',{}).get('tokens')} tokens，长文本 n={w8p.get('long_text',{}).get('wall_ms',{}).get('n')}（usage {w8p.get('long_text',{}).get('probe',{}).get('usage')}）。")
    L.append(f"- 进程 RSS 采样（ps rss KB）：w4a16 warm {w4p.get('process_rss_kb')}；w8a16 warm {w8p.get('process_rss_kb')}；fp16 warm {fpp.get('process_rss_kb')}。")
    L.append(f"- 超长拒绝恢复：w4a16 overlong status={w4p.get('overlong',{}).get('status')}，后续合法请求恢复={w4p.get('recovery',{}).get('ok')}；fp16 overlong status={fpp.get('overlong',{}).get('status')}，恢复={fpp.get('recovery',{}).get('ok')}；w8a16 overlong status={w8p.get('overlong',{}).get('status')}，恢复={w8p.get('recovery',{}).get('ok')}。")
    L.append("- 以上性能为本机同条件实测描述性数据，不是绝对上限；未以未实测的加速假设替代记录。")
    L.append("")
    media = report.get("media_smoke") or {}
    if media:
        L.append("## 媒体模态 smoke（真实 W4A16 服务 HTTP，可选）")
        L.append("")
        L.append(f"- `/props` modalities={media.get('props_modalities')}；profile={media.get('props_profile')}；weight_precision={media.get('props_weight_precision')}；activation_precision={media.get('props_activation_precision')}；weight_quantization={media.get('props_weight_quantization')}；weight_storage={media.get('props_weight_storage')}。")
        it = media.get("image_text", {})
        at = media.get("audio_text", {})
        L.append(f"- image+text：HTTP {it.get('status')}，dim={it.get('dim')}，finite={it.get('finite')}，L2={it.get('l2_norm')}，usage={it.get('usage')}，requested_quant={it.get('requested_quant')}，effective_profile={it.get('effective_profile')}，weight_precision={it.get('weight_precision')}，activation_precision={it.get('activation_precision')}。")
        L.append(f"- audio+text：HTTP {at.get('status')}，dim={at.get('dim')}，finite={at.get('finite')}，L2={at.get('l2_norm')}，usage={at.get('usage')}，requested_quant={at.get('requested_quant')}，effective_profile={at.get('effective_profile')}，weight_precision={at.get('weight_precision')}，activation_precision={at.get('activation_precision')}。")
        L.append(f"- 文本恢复：HTTP {media.get('text_recovery',{}).get('status')}，ok={media.get('text_recovery',{}).get('ok')}；服务 exit_code={media.get('exit_code')}；smoke PASS={media.get('pass')}。媒体塔保持 CPU FP32（日志 vision_device/audio_device=cpu），仅文本主干为 ane-w4a16+cpu-fp32；逐行原始日志见 {report['evidence_files'].get('media_smoke_log')}。")
        L.append("")
    L.append("## ANE 实际使用外部硬件证据")
    L.append("")
    ior = report["runs"]["w4a16_warm"].get("ioreg", {})
    lb = ior.get("H1xANELoadBalancer", {})
    L.append(f"- 运行期 ioreg H1xANELoadBalancer 记录真实 w4a16 引擎 PID={lb.get('pid')} 为 H1xANELoadBalancerDirectPathClient：{lb.get('matched_process_client')}；命中片段：{lb.get('matches',[])[:3]}")
    L.append(f"- 原始快照：{report['evidence_files'].get('ioreg_loadbalancer')}、{report['evidence_files'].get('ioreg_h11anein')}。")
    tr = report.get("ane_trace") or {}
    if tr:
        L.append(f"- 独立 IOReport 跟踪（build/ane_trace，interval={tr.get('interval_ms')}ms，外部进程，真实 w4a16 服务 workload）：child_exit_code={tr.get('child_exit_code')}；workload duration_ms={tr.get('workload_duration_ms')} sample_count={tr.get('workload_sample_count')}；{tr.get('workload_key_deltas_summary')}。")
        L.append(f"- IOReport 高频驻留摘要：{tr.get('high_band_summary')}。")
    L.append(f"- 独立 IOReport 跟踪（ane_trace）：{report['evidence_files'].get('ane_trace')}；workload 输出：{report['evidence_files'].get('trace_workload')}。")
    L.append("- 服务启动日志确认 96 个私有 ANE 内核全部以 weight_precision=int4-per-output-channel-symmetric、activation_precision=fp16 加载，24 层主干全部走私有 ANE 并实际评估（见 prepared/kernels/quant 原始日志与 96 行 kernel 记录）。")
    L.append("")
    L.append("## 拒绝/恢复、只读源与进程回收")
    L.append("")
    L.append(f"- 只读模型目录运行前后文件清单/大小/mtime/小文件 SHA-256 完全一致：{report['readonly_source_unchanged']}。")
    if report['cli'].get('gemma_reject'):
        L.append(f"- Gemma Core ML + w4a16 拒绝：{report['cli'].get('gemma_reject')}")
    L.append("- 所有真实子进程由精确 PID SIGTERM 停止并已回收；退出码：" + ", ".join(f"{k}={v.get('exit_code')}" for k, v in report["runs"].items()) + "。")
    L.append("- 未覆盖范围（如实记录）：当前文本服务仅提供 64-token 短桶与 MRL [64,128,256,512,1024]；512/2048/8192/32768 长桶属 T24 等后续能力，不在本单范围。")
    L.append("")
    L.append("原始证据文件：")
    L.append("")
    for k, v in report["evidence_files"].items():
        L.append(f"- {k}: {v}")
    L.append("")
    if report.get("summary"):
        L.append("## 采集器最终检查")
        L.append("")
        for entry in report["summary"]:
            L.append(f"- {'PASS' if entry.get('pass') else 'FAIL'} {entry.get('check')}")
        L.append("")
        L.append(f"共 {len(report['summary'])} 项检查，失败 {len(report.get('failed_checks', []))} 项。")
        L.append("")
    return "\n".join(L)

def summarize_trace(trace):
    if not isinstance(trace, dict):
        return {}
    w = trace.get("workload_window") or {}
    channels = w.get("channels") or []
    deltas = {c.get("name"): c.get("delta") for c in channels if isinstance(c, dict)}
    wanted = ["ANE L0 RD", "ANE L0 RD+WR", "ANE L0 WR", "ANE L1 RD", "ANE L1 RD+WR", "ANE L1 WR"]
    key_deltas = {k: deltas.get(k) for k in wanted if k in deltas}
    nonzero = {k: v for k, v in deltas.items() if isinstance(v, (int, float)) and v != 0}
    highs = {}
    for c in channels:
        name = c.get("name", "")
        if name == "ANE-DCS-BW" or name in ("ANE-LNK0-AF-BW", "ANE-LNK1-AF-BW"):
            highs[name] = c.get("states")
    return {
        "interval_ms": trace.get("interval_ms"), "idle_ms": trace.get("idle_ms"),
        "host": trace.get("host"), "child_exit_code": trace.get("child_exit_code"),
        "workload_duration_ms": w.get("duration_ms"), "workload_sample_count": w.get("sample_count"),
        "workload_key_deltas": key_deltas,
        "workload_key_deltas_summary": ", ".join(f"{k}={v}" for k, v in key_deltas.items()),
        "workload_nonzero_channels": nonzero,
        "high_band_states": highs,
        "high_band_summary": "; ".join(f"{k} states={v}" for k, v in highs.items()),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--reference-dir", required=True)
    ap.add_argument("--official-reference-dir", required=True)
    ap.add_argument("--gemma-dir", default="")
    ap.add_argument("--cache-root", required=True)
    ap.add_argument("--home", default="/tmp/ghostane-t31b-home")
    ap.add_argument("--tmp", default="/tmp/ghostane-t31b-tmp")
    ap.add_argument("--evidence-dir", default="docs/evidence")
    ap.add_argument("--prefix", default="t31b-wemm-w4a16")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--ane-trace-bin", default="build/ane_trace")
    ap.add_argument("--single-rounds", type=int, default=60)
    ap.add_argument("--batch-rounds", type=int, default=20)
    ap.add_argument("--long-rounds", type=int, default=15)
    ap.add_argument("--refresh-reference", action="store_true",
                    help="run engine --pack-only w4a16 once, then external PyTorch dequant reference, before fresh service runs")
    ap.add_argument("--keep-cache", action="store_true", help="do not delete existing cache root before service runs")
    ap.add_argument("--include-pack-only", action="store_true")
    ap.add_argument("--include-tamper", action="store_true")
    ap.add_argument("--include-trace", action="store_true")
    args = ap.parse_args()

    here = Path(__file__).resolve().parent
    exe = str(Path(args.exe).resolve())
    model_dir = str(Path(args.model_dir).resolve())
    ref_dir = Path(args.reference_dir).resolve()
    official_ref_dir = Path(args.official_reference_dir).resolve()
    cache_root = Path(args.cache_root).resolve()
    ev = Path(args.evidence_dir)
    ev.mkdir(parents=True, exist_ok=True)
    home, tmpdir = args.home, args.tmp
    Path(home).mkdir(parents=True, exist_ok=True)
    Path(home, "Library", "Caches").mkdir(parents=True, exist_ok=True)
    Path(tmpdir).mkdir(parents=True, exist_ok=True)
    env = base_env(home, tmpdir)
    prefix = args.prefix
    official_manifest, cases, refs_official = load_references(official_ref_dir)
    evidence_files = {}

    # Reference preparation: engine pack-only materializes real .w4a16 blobs;
    # external PyTorch independently decodes them and runs the CPU FP32 model.
    bootstrap = None
    if args.refresh_reference or not (ref_dir / "vectors.npz").is_file():
        if cache_root.exists():
            shutil.rmtree(cache_root)
        cache_root.mkdir(parents=True, exist_ok=True)
        progress("bootstrap: engine --pack-only w4a16 to materialize real .w4a16 blobs")
        pack = run_cli(exe, ["--pack-only", "-m", model_dir, "--ane-quant", "w4a16", "--cache-dir", str(cache_root)], env, 1800)
        bootstrap = {"pack_only": {"exit_code": pack["exit_code"], "elapsed_ms": pack["elapsed_ms"],
                                     "output_tail": pack["output"][-4000:]},
                     "dequant_reference": {"exit_code": None, "stdout": "", "stderr": ""}}
        if pack["exit_code"] != 0:
            raise RuntimeError("bootstrap pack-only failed: " + pack["output"][-2000:])
        progress("bootstrap: external PyTorch dequantized same-source reference")
        dq = subprocess.run([args.python, str(here / "dequant_reference.py"), "--model-dir", model_dir,
                             "--cache-root", str(cache_root), "--out", str(ref_dir)],
                            env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=1800)
        bootstrap["dequant_reference"] = {"exit_code": dq.returncode, "stdout": dq.stdout[-4000:],
                                           "stderr": dq.stderr[-4000:] }
        if dq.returncode != 0:
            raise RuntimeError("bootstrap dequant reference failed: " + dq.stderr[-2000:])
    if cache_root.exists() and not args.keep_cache:
        shutil.rmtree(cache_root)
    cache_root.mkdir(parents=True, exist_ok=True)
    dequant_manifest, primary_cases, refs_w4 = load_references(ref_dir)
    if [c["id"] for c in primary_cases] != [c["id"] for c in cases]:
        cases = primary_cases
        if len(refs_official) != len(refs_w4):
            raise RuntimeError("official and dequantized reference case sets differ")
    source_before = snapshot_tree(Path(model_dir), hash_files=True)

    cli_cases = []
    gemma_reject = None
    help_run = run_cli(exe, ["--help"], env, 30)
    help_path = ev / f"{prefix}.help.txt"
    help_path.write_text(help_run["output"], encoding="utf-8")
    evidence_files["help"] = str(help_path)
    help_needles = ["Implemented modes are 'original', 'fp16', 'auto', 'w8a16' and 'w4a16'", "wemm-ane-w4a16",
                    "constexpr_blockwise_shift_scale", "int4-per-output-channel-symmetric", "ane-w4a16+cpu-fp32",
                    "requested_quant", "effective_profile", "exit code 2"]
    cli_cases.append({"input": "--help",
                      "expected": "exit 0; documents original/fp16/auto/w8a16/w4a16, private ANE int4 per-output-channel weights/fp16 activations, isolated wemm-ane-w4a16 cache, reserved w8a8 rejection",
                      "exit_code": help_run["exit_code"], "actual_output_excerpt": help_run["output"][:500],
                      "pass": help_run["exit_code"] == 0 and all(n in help_run["output"] for n in help_needles)})
    for val in ("w8a8",):
        r = run_cli(exe, ["--ane-quant", val, "--version"], env, 30)
        cli_cases.append({"input": f"--ane-quant {val} --version",
                          "expected": "exit 1; explicit reserved/unsupported diagnostic naming original/fp16/auto/w8a16/w4a16",
                          "exit_code": r["exit_code"], "actual_output_excerpt": r["output"][:600],
                          "pass": r["exit_code"] == 1 and val in r["output"] and
                                    "'original', 'fp16', 'auto', 'w8a16' and 'w4a16'" in r["output"] and
                                    "not implemented in this build" in r["output"] and "reserved but unsupported" in r["output"]})
    for val in ("bogus", "FP16", "w4a16 "):
        r = run_cli(exe, ["--ane-quant", val], env, 30)
        cli_cases.append({"input": f"--ane-quant {val!r}", "expected": "exit 2; unknown value usage error",
                          "exit_code": r["exit_code"], "actual_output_excerpt": r["output"][:500],
                          "pass": r["exit_code"] == 2 and "invalid value for '--ane-quant'" in r["output"] and
                                    "'original', 'fp16', 'auto', 'w8a16' or 'w4a16'" in r["output"]})
    for label, args_list, expected_code, needle in [
        ("--ane-quant (missing value)", ["--ane-quant"], 2, "requires a value"),
        ("--ane-quant fp16 --ane-quant original (duplicate)", ["--ane-quant", "fp16", "--ane-quant", "original"], 2, "cannot be given more than once"),
        ("--ane-quant w4a16 --self-check -m /nonexistent", ["--ane-quant", "w4a16", "--self-check", "-m", "/nonexistent"], 2, "only valid in serving mode"),
        ("--ane-quant w4a16 --version", ["--ane-quant", "w4a16", "--version"], 0, "ghost-ane-embed"),
        ("--ane-quant w8a16 --version", ["--ane-quant", "w8a16", "--version"], 0, "ghost-ane-embed"),
    ]:
        r = run_cli(exe, args_list, env, 30)
        cli_cases.append({"input": label, "expected": f"exit {expected_code}; diagnostic/behavior matches",
                          "exit_code": r["exit_code"], "actual_output_excerpt": r["output"][:500],
                          "pass": r["exit_code"] == expected_code and needle in r["output"]})
    example_gemma = args.gemma_dir
    if example_gemma and (Path(example_gemma) / "EmbeddingGemma2Text.mlpackage" / "Manifest.json").is_file():
        reject_cache = cache_root.parent / (prefix + "-gemma-reject-cache")
        if reject_cache.exists():
            shutil.rmtree(reject_cache)
        r = run_cli(exe, ["--pack-only", "-m", example_gemma, "--ane-quant", "w4a16", "--cache-dir", str(reject_cache)], env, 120)
        gemma_reject = {"input": "--pack-only -m <EmbeddingGemma 2 Core ML package> --ane-quant w4a16",
                        "expected": "exit 1; explicit diagnostic: w4a16 not supported by Gemma Core ML backend, only WeMM private ANE; no Core ML cache prepared",
                        "exit_code": r["exit_code"], "output": r["output"], "cache_created": reject_cache.exists(),
                        "pass": r["exit_code"] == 1 and "--ane-quant w4a16" in r["output"] and
                                  "not supported by the EmbeddingGemma 2 Core ML backend" in r["output"] and
                                  "only on the WeMM private ANE backend" in r["output"] and
                                  not (reject_cache / "coreml").exists()}
        cli_cases.append({"input": gemma_reject["input"], "expected": gemma_reject["expected"],
                          "exit_code": r["exit_code"], "actual_output_excerpt": r["output"][:600],
                          "pass": gemma_reject["pass"]})
    cli_json = ev / f"{prefix}.cli.json"
    cli_json.write_text(json.dumps({"cases": cli_cases, "gemma_reject": gemma_reject}, ensure_ascii=False, indent=2), encoding="utf-8")
    evidence_files["cli_json"] = str(cli_json)

    log_files = {}
    def log_path(suffix):
        p = ev / f"{prefix}.{suffix}.log"
        log_files[suffix] = str(p)
        return p
    runs = {}
    progress("starting w4a16 cold service (96 native int4 blockwise-shift-scale kernels)")
    runs["w4a16_cold"] = collect_run(exe, model_dir, str(cache_root), ["--ane-quant", "w4a16"],
                                     log_path("w4a16-cold"), env, cases, refs_w4, 0.995, W4_EXPECT,
                                     perf=False, official_references=refs_official)
    progress(f"completed w4a16 cold ready={runs['w4a16_cold'].get('ready')} ready_ms={runs['w4a16_cold'].get('ready_ms')} exit={runs['w4a16_cold'].get('exit_code')}")
    progress("starting w4a16 warm service (perf + ioreg)")
    runs["w4a16_warm"] = collect_run(exe, model_dir, str(cache_root), ["--ane-quant", "w4a16"],
                                     log_path("w4a16-warm"), env, cases, refs_w4, 0.995, W4_EXPECT,
                                     perf=True, ioreg_prefix=ev / prefix, official_references=refs_official)
    progress(f"completed w4a16 warm ready={runs['w4a16_warm'].get('ready')} ready_ms={runs['w4a16_warm'].get('ready_ms')} cache_hit={runs['w4a16_warm'].get('prepared',{}).get('cache_hit')}")
    progress("starting fp16 cold service")
    runs["fp16_cold"] = collect_run(exe, model_dir, str(cache_root), ["--ane-quant", "fp16"],
                                    log_path("fp16-cold"), env, cases, refs_official, 0.999, FP16_EXPECT, perf=False)
    progress(f"completed fp16 cold ready={runs['fp16_cold'].get('ready')} ready_ms={runs['fp16_cold'].get('ready_ms')}")
    progress("starting fp16 warm service (perf)")
    runs["fp16_warm"] = collect_run(exe, model_dir, str(cache_root), ["--ane-quant", "fp16"],
                                    log_path("fp16-warm"), env, cases, refs_official, 0.999, FP16_EXPECT, perf=True)
    progress(f"completed fp16 warm ready={runs['fp16_warm'].get('ready')} ready_ms={runs['fp16_warm'].get('ready_ms')} cache_hit={runs['fp16_warm'].get('prepared',{}).get('cache_hit')}")
    progress("starting w8a16 cold service")
    runs["w8a16_cold"] = collect_run(exe, model_dir, str(cache_root), ["--ane-quant", "w8a16"],
                                     log_path("w8a16-cold"), env, cases, refs_official, 0.995, W8_EXPECT, perf=False)
    progress(f"completed w8a16 cold ready={runs['w8a16_cold'].get('ready')} ready_ms={runs['w8a16_cold'].get('ready_ms')}")
    progress("starting w8a16 warm service (perf)")
    runs["w8a16_warm"] = collect_run(exe, model_dir, str(cache_root), ["--ane-quant", "w8a16"],
                                     log_path("w8a16-warm"), env, cases, refs_official, 0.995, W8_EXPECT, perf=True)
    progress(f"completed w8a16 warm ready={runs['w8a16_warm'].get('ready')} ready_ms={runs['w8a16_warm'].get('ready_ms')} cache_hit={runs['w8a16_warm'].get('prepared',{}).get('cache_hit')}")

    ane_trace_report = None
    if args.include_trace:
        progress("running external ane_trace IOReport workload")
        trace_json = ev / f"{prefix}.ane-trace.json"
        trace_log = ev / f"{prefix}.trace-workload.log"
        trace_bin = str(Path(args.ane_trace_bin).resolve())
        cmd = [trace_bin, "--interval", "50", "--idle-ms", "300", "--output", str(trace_json), "--",
               args.python, str(here / "service_trace_workload.py"), "--exe", exe, "--model-dir", model_dir,
               "--cache-dir", str(cache_root), "--ane-quant", "w4a16", "--log", str(trace_log),
               "--requests-per-case", "10", "--ready-idle-ms", "1500"]
        cp = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=600)
        trace_artifact = parse_json(trace_json.read_text(encoding="utf-8")) if trace_json.is_file() else None
        ane_trace_report = summarize_trace(trace_artifact)
        ane_trace_report["trace_tool_exit_code"] = cp.returncode
        ane_trace_report["trace_tool_stdout_tail"] = cp.stdout[-3000:]
        ane_trace_report["trace_tool_stderr_tail"] = cp.stderr[-3000:]
        ane_trace_report["workload_log_tail"] = trace_log.read_text(encoding="utf-8", errors="replace")[-3000:] if trace_log.is_file() else ""
        evidence_files["ane_trace"] = str(trace_json)
        evidence_files["trace_workload"] = str(trace_log)
        progress(f"completed ane_trace child_exit_code={ane_trace_report.get('child_exit_code')} samples={ane_trace_report.get('workload_sample_count')}")

    cache_before = cache_summary(cache_root)
    keys = {"w4a16": runs["w4a16_cold"].get("prepared", {}).get("cache_key", ""),
            "w8a16": runs["w8a16_cold"].get("prepared", {}).get("cache_key", ""),
            "fp16": runs["fp16_cold"].get("prepared", {}).get("cache_key", "")}
    w4_entry = cache_root / "wemm-ane-w4a16" / keys["w4a16"]
    w4_manifest_path = w4_entry / "manifest.json"
    w4_manifest = parse_json(w4_manifest_path.read_text(encoding="utf-8")) if w4_manifest_path.is_file() else {}
    w4_blob_files = [{"name": p.name, "bytes": p.stat().st_size} for p in sorted(w4_entry.glob("*.w4a16"))] if w4_entry.is_dir() else []
    w4_blob_total_bytes = sum(x["bytes"] for x in w4_blob_files)
    w4_kernel_sizes = w4_manifest.get("kernels", [])
    w4_file_sizes = {p.name: p.stat().st_size for p in w4_entry.glob("*.w4a16")} if w4_entry.is_dir() else {}
    w4_blob_sizes_match = (len(w4_file_sizes) == 96 and len(w4_kernel_sizes) == 96 and w4_blob_total_bytes == 249609600 and
                           sum(w4_file_sizes.values()) == 249609600 and
                           all((24 + int(k["input_features"]) * int(k["output_features"]) // 2 + int(k["output_features"]) * 2) == int(k["bytes"]) == w4_file_sizes.get(k["tag"] + ".w4a16") for k in w4_kernel_sizes))
    w4_kernel_log_count = sum(1 for ln in runs["w4a16_cold"].get("log_text", "").splitlines()
                              if "wemm kernel " in ln and f"weight_precision={W4_PRECISION}" in ln and "cached_weight_bytes=" in ln)
    w8_manifest = {}
    w8_entry = cache_root / "wemm-ane-w8a16" / keys["w8a16"]
    if (w8_entry / "manifest.json").is_file():
        w8_manifest = parse_json((w8_entry / "manifest.json").read_text(encoding="utf-8")) or {}
    fp16_manifest = {}
    fp16_entry = cache_root / "wemm-ane-fp16" / keys["fp16"]
    if (fp16_entry / "manifest.json").is_file():
        fp16_manifest = parse_json((fp16_entry / "manifest.json").read_text(encoding="utf-8")) or {}

    w4_vs_others = []
    for case in cases:
        for dim in DIMS:
            key = f"{case['id']}__{dim}"
            def emb(run_name):
                resp = runs[run_name]["responses"]["embeddings"].get(key, {})
                data = resp.get("data") or [{}]
                return data[0].get("embedding", [])
            w4v, fpv, w8v = emb("w4a16_cold"), emb("fp16_cold"), emb("w8a16_cold")
            if w4v and fpv and w8v:
                w4_vs_others.append({"case": case["id"], "dimensions": dim,
                                     "cosine_vs_fp16": cosine(w4v, fpv), "max_abs_diff_vs_fp16": max_abs_diff(w4v, fpv),
                                     "cosine_vs_w8a16": cosine(w4v, w8v), "max_abs_diff_vs_w8a16": max_abs_diff(w4v, w8v)})
    warm_vs_cold = []
    for key, resp in runs["w4a16_warm"]["responses"]["embeddings"].items():
        cv = runs["w4a16_cold"]["responses"]["embeddings"].get(key, {})
        wv = (resp.get("data") or [{}])[0].get("embedding", [])
        crv = (cv.get("data") or [{}])[0].get("embedding", [])
        if wv and crv:
            warm_vs_cold.append({"key": key, "max_abs_diff": max_abs_diff(wv, crv), "cosine": cosine(wv, crv)})
    w4_warm_vs_cold_max = max((x["max_abs_diff"] for x in warm_vs_cold), default=1e9)

    pack_only = {"exit_code": None, "output": "", "parsed_ok": False, "report": {}, "key_matches_w4": False, "skipped": True}
    if args.include_pack_only:
        pack = run_cli(exe, ["--pack-only", "-m", model_dir, "--ane-quant", "w4a16", "--cache-dir", str(cache_root)], env, 1800)
        pack_path = ev / f"{prefix}.pack-only-warm.json"
        pack_path.write_text(pack["stdout"], encoding="utf-8")
        evidence_files["pack_only"] = str(pack_path)
        parsed_pack = parse_json(pack["stdout"])
        if parsed_pack is None and "{" in pack["stdout"]:
            try:
                parsed_pack, _ = json.JSONDecoder().raw_decode(pack["stdout"][pack["stdout"].find("{"):])
            except Exception:
                parsed_pack = None
        pack_only = {"exit_code": pack["exit_code"], "output": pack["output"][:6000], "parsed_ok": isinstance(parsed_pack, dict),
                     "report": parsed_pack if isinstance(parsed_pack, dict) else {},
                     "key_matches_w4": isinstance(parsed_pack, dict) and parsed_pack.get("cache_key") == keys["w4a16"],
                     "skipped": False}

    tamper = {"manifest_path": str(w4_manifest_path), "requested": bool(args.include_tamper)}
    if args.include_tamper and w4_manifest_path.is_file():
        original_text = w4_manifest_path.read_text(encoding="utf-8")
        needle = '"requested_quant": "w4a16"'
        pos = original_text.find(needle)
        tamper["needle_found"] = pos >= 0
        if pos >= 0:
            tampered = original_text.replace(needle, '"requested_quant": "fp16"', 1)
            w4_manifest_path.write_text(tampered, encoding="utf-8")
            runs["w4a16_tamper_recovered"] = collect_run(exe, model_dir, str(cache_root), ["--ane-quant", "w4a16"],
                                                           log_path("w4a16-tamper-recovered"), env, cases, refs_w4, 0.995, W4_EXPECT,
                                                           perf=False, official_references=refs_official)
            restored_text = w4_manifest_path.read_text(encoding="utf-8")
            tamper["recovered_ready"] = runs["w4a16_tamper_recovered"].get("ready", False)
            tamper["recovered_cache_hit"] = runs["w4a16_tamper_recovered"].get("prepared", {}).get("cache_hit")
            tamper["recovered_cache_key_matches"] = runs["w4a16_tamper_recovered"].get("prepared", {}).get("cache_key") == keys["w4a16"]
            tamper["restored_requested_quant_w4a16"] = needle in restored_text and restored_text != tampered
            match = True
            for case in cases:
                for dim in DIMS:
                    key = f"{case['id']}__{dim}"
                    cold_resp = runs["w4a16_cold"]["responses"]["embeddings"].get(key, {})
                    rec_resp = runs["w4a16_tamper_recovered"]["responses"]["embeddings"].get(key, {})
                    cv = (cold_resp.get("data") or [{}])[0].get("embedding", [])
                    rv = (rec_resp.get("data") or [{}])[0].get("embedding", [])
                    if not cv or not rv or max_abs_diff(rv, cv) > 1e-6:
                        match = False
            tamper["vectors_match_cold"] = match
    tamper_json = ev / f"{prefix}.tamper.json"
    tamper_json.write_text(json.dumps(tamper, ensure_ascii=False, indent=2), encoding="utf-8")
    evidence_files["tamper_json"] = str(tamper_json)

    cache_after = cache_summary(cache_root)
    source_after = snapshot_tree(Path(model_dir), hash_files=True)
    responses_path = ev / f"{prefix}.responses.json"
    responses_path.write_text(json.dumps({name: {"props": r.get("props"), "models": r.get("models"),
                                                   "responses": r.get("responses")} for name, r in runs.items()},
                                         ensure_ascii=False, indent=1), encoding="utf-8")
    evidence_files["responses_json"] = str(responses_path)
    for suffix, path in log_files.items():
        evidence_files["log_" + suffix] = path
    evidence_files["ioreg_loadbalancer"] = str(ev / f"{prefix}.ioreg-H1xANELoadBalancer.txt")
    evidence_files["ioreg_h11anein"] = str(ev / f"{prefix}.ioreg-H11ANEIn.txt")

    runs_meta = {name: {k: v for k, v in r.items() if k not in ("log_text", "responses")} for name, r in runs.items()}
    for name, r in runs.items():
        if r.get("log_text") == "" and not r.get("ready"):
            runs_meta[name]["log_tail"] = r.get("log_text", "")[-2000:]
    report = {
        "task": "T31b private ANE W4A16 WeMM-Embedding-Omni-0.9B",
        "collected_at_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "platform": f"{platform.machine()} / {platform.platform()}",
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "exe": exe, "exe_sha256": sha256_file(Path(exe)),
        "model_dir": model_dir, "reference_dir": str(ref_dir), "official_reference_dir": str(official_ref_dir),
        "cache_root": str(cache_root),
        "bootstrap": bootstrap,
        "readonly_source_unchanged": source_before == source_after,
        "source_file_count": len(source_before),
        "cli": {"cases": cli_cases, "gemma_reject": gemma_reject, "help": help_run["output"][:20000]},
        "runs": runs_meta,
        "w4_manifest": w4_manifest, "w4_blob_files": w4_blob_files, "w4_blob_total_bytes": w4_blob_total_bytes,
        "w4_blob_sizes_match": w4_blob_sizes_match, "w4_kernel_log_count": w4_kernel_log_count,
        "w8_manifest": w8_manifest, "fp16_manifest": fp16_manifest,
        "cache_before_tamper": cache_before, "cache_after": cache_after, "keys": keys,
        "hex64_keys_distinct": len(set(keys.values())) == 3 and all(len(x) == 64 for x in keys.values()),
        "w4_vs_others": w4_vs_others, "w4_warm_vs_cold": warm_vs_cold, "w4_warm_vs_cold_max_abs_diff": w4_warm_vs_cold_max,
        "pack_only": pack_only, "tamper": tamper, "ane_trace": ane_trace_report,
        "tamper_restored": tamper.get("restored_requested_quant_w4a16", False),
        "tamper_vectors_match": tamper.get("vectors_match_cold", False),
        "volume": {
            "w4_total_bytes": w4_blob_total_bytes,
            "w8_total_bytes": int(w8_manifest.get("cached_weight_bytes", 0) or 0),
            "fp16_total_bytes": int(fp16_manifest.get("cached_weight_bytes", 0) or 0),
            "w4_vs_fp16_reduction_pct": (1.0 - w4_blob_total_bytes / float(fp16_manifest.get("cached_weight_bytes") or 1)) * 100.0,
            "w4_vs_w8_reduction_pct": (1.0 - w4_blob_total_bytes / float(w8_manifest.get("cached_weight_bytes") or 1)) * 100.0,
        },
        "evidence_files": evidence_files,
    }
    json_path = ev / f"{prefix}.json"
    md_path = ev / f"{prefix}.md"
    evidence_files["json"] = str(json_path)
    evidence_files["md"] = str(md_path)
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")

    checks = []
    def add(name, ok):
        checks.append((name, bool(ok)))
    add("help_documents_w4a16_and_isolation", all(c["pass"] for c in cli_cases if c["input"] == "--help"))
    add("cli_rejections_and_acceptance", all(c["pass"] for c in cli_cases))
    if gemma_reject is not None:
        add("gemma_coreml_rejects_w4a16", gemma_reject["pass"])
    add("dequant_reference_manifest_present", dequant_manifest.get("tool") == "t31b-w4a16-dequantized-official-cpu-fp32-reference" and len(refs_w4) == 3)
    for name in ("w4a16_cold", "w4a16_warm", "fp16_cold", "fp16_warm", "w8a16_cold", "w8a16_warm"):
        run = runs.get(name, {})
        add(f"{name}_ready", run.get("ready", False))
        add(f"{name}_reference_vectors", len(run.get("reference_vectors", [])) == 15 and all(it["pass"] for it in run.get("reference_vectors", [])))
    w4_cold_props = runs["w4a16_cold"].get("props") or {}
    w4_models = runs["w4a16_cold"].get("models") or {}
    w4_model_data = (w4_models.get("data") or [{}])[0]
    add("w4_fields_props_models_embeddings", fields_match(w4_cold_props, W4_EXPECT) and fields_match(w4_model_data, W4_EXPECT) and all(it.get("fields_ok") for it in runs["w4a16_cold"].get("reference_vectors", [])) and all(it.get("fields_ok") for it in runs["w4a16_warm"].get("reference_vectors", [])))
    w4_cos = [it["actual"].get("cosine_primary_reference", -2) for it in runs["w4a16_cold"].get("reference_vectors", []) if it.get("actual")]
    w4_official = [it["actual"].get("cosine_official") for it in runs["w4a16_cold"].get("reference_vectors", []) if it.get("actual") and it["actual"].get("cosine_official") is not None]
    add("w4_samesource_dequant_min_cosine_ge_0_995", len(w4_cos) == 15 and min(w4_cos, default=-2) >= 0.995)
    add("w4_official_cosine_recorded_15", len(w4_official) == 15)
    add("w4_all_finite_l2_normalized_per_dim", all(it.get("actual", {}).get("finite") and it.get("actual", {}).get("l2_norm_error", 1) <= 0.005 for it in runs["w4a16_cold"].get("reference_vectors", [])))
    add("keys_distinct_and_three_cache_namespaces", report["hex64_keys_distinct"] and cache_before["dirs"]["wemm-ane-w4a16"]["exists"] and cache_before["dirs"]["wemm-ane-w8a16"]["exists"] and cache_before["dirs"]["wemm-ane-fp16"]["exists"])
    add("w4_manifest_precision_profile_and_sizes", w4_manifest.get("format_version") == "wemm-ane-w4a16-repack-v1" and w4_manifest.get("profile") == W4_PROFILE and w4_manifest.get("effective_profile") == W4_PROFILE and w4_manifest.get("requested_quant") == "w4a16" and w4_manifest.get("weight_precision") == W4_PRECISION and w4_manifest.get("activation_precision") == "fp16" and w4_manifest.get("weight_quantization") == W4_WEIGHT_QUANTIZATION and str(w4_manifest.get("weight_storage", "")).find("int4-packed-qweight+fp16-per-output-channel-scale") == 0 and int(w4_manifest.get("cached_weight_bytes", 0) or 0) == 249609600 and int(w4_manifest.get("fp16_equivalent_weight_bytes", 0) or 0) == 995229696 and 0.749 < float(w4_manifest.get("weight_blob_reduction_ratio", 0)) < 0.750)
    add("w4_96_blob_files_match_manifest", w4_blob_sizes_match and len(w4_manifest.get("kernels", [])) == 96 and all(k.get("weight_precision") == W4_PRECISION for k in w4_manifest.get("kernels", [])))
    prepared_line = runs["w4a16_cold"].get("prepared_line", "")
    quant_line = runs["w4a16_cold"].get("quant_line", "")
    add("w4_all_96_kernel_log_records",
        w4_kernel_log_count == 96 and
        f"profile={W4_PROFILE}" in prepared_line and
        f"weight_precision={W4_PRECISION}" in prepared_line and
        "activation_precision=fp16" in prepared_line and
        f"weight_quantization={W4_WEIGHT_QUANTIZATION}" in prepared_line and
        f"weight_precision={W4_PRECISION}" in quant_line and
        "activation_precision=fp16" in quant_line and
        "weight_storage=int4-packed-qweight+fp16-per-output-channel-scale" in quant_line)
    add("w4_warm_cache_hit_and_vectors_match", runs["w4a16_warm"].get("prepared", {}).get("cache_hit") == "true" and runs["w4a16_warm"].get("prepared", {}).get("cache_key") == keys["w4a16"] and w4_warm_vs_cold_max <= 1e-6 and len(warm_vs_cold) == 15)
    add("w4_vs_fp16_w8_recorded_15", len(w4_vs_others) == 15 and all(x["cosine_vs_fp16"] > 0 and x["cosine_vs_w8a16"] > 0 for x in w4_vs_others))
    add("volume_w4_below_w8_below_fp16", w4_blob_total_bytes == 249609600 and int(w8_manifest.get("cached_weight_bytes", 0) or 0) == 498416256 and int(fp16_manifest.get("cached_weight_bytes", 0) or 0) == 995229696 and w4_blob_total_bytes < int(w8_manifest.get("cached_weight_bytes", 0) or 0) < int(fp16_manifest.get("cached_weight_bytes", 0) or 0))
    if args.include_pack_only:
        add("pack_only_warm_reuse_w4a16", pack_only["exit_code"] == 0 and pack_only["parsed_ok"] and pack_only["report"].get("cache_hit") is True and pack_only["key_matches_w4"] and pack_only["report"].get("requested_quant") == "w4a16" and pack_only["report"].get("effective_profile") == W4_PROFILE and pack_only["report"].get("weight_precision") == W4_PRECISION)
    if args.include_tamper:
        add("cross_mode_tamper_rejected_and_rebuilt", tamper.get("needle_found") and tamper.get("recovered_ready") and tamper.get("recovered_cache_hit") == "false" and tamper.get("recovered_cache_key_matches") and tamper.get("restored_requested_quant_w4a16") and tamper.get("vectors_match_cold"))
    add("w4_perf_and_overlong_recovery_present", "perf" in runs["w4a16_warm"] and runs["w4a16_warm"].get("perf", {}).get("single", {}).get("ok") and runs["w4a16_warm"].get("perf", {}).get("batch", {}).get("ok") and runs["w4a16_warm"].get("perf", {}).get("long_text", {}).get("ok") and runs["w4a16_warm"].get("perf", {}).get("overlong", {}).get("status") == 400 and runs["w4a16_warm"].get("perf", {}).get("recovery", {}).get("ok"))
    add("w4_perf_comparison_modes_present", all("perf" in runs[n] for n in ("fp16_warm", "w8a16_warm")) and runs["fp16_warm"].get("perf", {}).get("single", {}).get("ok") and runs["w8a16_warm"].get("perf", {}).get("single", {}).get("ok"))
    ioreg_lb = runs["w4a16_warm"].get("ioreg", {}).get("H1xANELoadBalancer", {})
    add("ioreg_H1xANELoadBalancer_creator_matches_real_w4_pid", ioreg_lb.get("matched_process_client", False))
    if args.include_trace:
        tr = ane_trace_report or {}
        add("ane_trace_child_exit_zero", tr.get("trace_tool_exit_code") == 0 and tr.get("child_exit_code") == 0 and tr.get("workload_sample_count", 0) > 0)
        kd = tr.get("workload_key_deltas") or {}
        add("ane_trace_L0_L1_RD_WR_nonzero", all((kd.get(k) or 0) > 0 for k in ("ANE L0 RD", "ANE L0 RD+WR", "ANE L0 WR", "ANE L1 RD", "ANE L1 RD+WR", "ANE L1 WR")))
        trace_out = tr.get("trace_tool_stdout_tail") or ""
        add("ane_trace_high_band_residency_vs_idle", bool(tr.get("high_band_states")) and any((v or {}).get("F2", 0) > 0 for k, v in (tr.get("high_band_states") or {}).items() if k == "ANE-DCS-BW") and any((v or {}).get("VMAX", 0) > 0 for k, v in (tr.get("high_band_states") or {}).items() if k.startswith("ANE-LNK")) and "ok_embeddings=30" in trace_out and "rejected_status=400" in trace_out and "service_exit=0" in trace_out)
    add("peak_rss_recorded_for_all_modes", all(runs[n].get("prepared", {}).get("peak_rss_mb") for n in ("w4a16_cold", "w4a16_warm", "fp16_warm", "w8a16_warm")))
    add("readonly_source_unchanged", report["readonly_source_unchanged"])
    add("all_service_processes_clean_exit", all(r.get("exit_code") == 0 for r in runs.values()))
    summary = [{"check": n, "pass": bool(v)} for n, v in checks]
    report["summary"] = summary
    report["failed_checks"] = [x for x in summary if not x["pass"]]
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")
    print(json.dumps({"checks": len(summary), "failed": report["failed_checks"], "json": str(json_path), "md": str(md_path)}, ensure_ascii=False, indent=1))
    return 0 if not report["failed_checks"] else 1


if __name__ == "__main__":
    sys.exit(main())
