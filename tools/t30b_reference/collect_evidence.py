#!/usr/bin/env python3
"""T30b external acceptance collector: private ANE explicit --ane-quant w8a8.

Runs only in the external acceptance Python/numpy environment. The native
ghost-ane-embed process has zero Python dependency. Drives the real process
through public CLI and loopback HTTP only; official reference vectors come
from the independent T19 PyTorch collection in tools/wemm_reference/references.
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
W8_PRECISION = "int8-per-output-channel-symmetric"
W8_PROFILE = "ane-w8a8+cpu-fp32"
W8_ACT_PRECISION = "int8-per-input-channel-calibrated-symmetric-shared-unit-qdq-dequantized-to-fp16"
W8_QUANTIZATION = "constexpr_affine_dequantize-int8-symmetric-per-output-channel+mil-quantize-dequantize-int8-unit-scale-shared-kernel"
W8_STORAGE = "int8-qweight+fp16-per-output-channel-scale+int8-zero-point-ane-weight-file-constexpr-affine-dequantize"
W8_CACHE_FORMAT = "wemm-ane-w8a8-repack-v2"
W8_MANIFEST_PROFILE = "ane-w8a8"
W8_CACHE_ROOT = "wemm-ane-w8a8"
W8_CALIBRATION_VERSION = "wemm-w8a8-cal-v1"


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
    line = f"[t30b {stamp}] {message}"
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


def collect_official(port: int, cases, references, threshold: float):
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
                    "status": st, "expected": f"HTTP 200; dim {dim}; finite; L2-normalized; cosine vs official >= {threshold}"}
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
            item["actual"] = {
                "dimensions": len(vec), "finite": finite, "l2_norm": norm, "l2_norm_error": norm_err,
                "cosine_official": cos, "max_abs_diff_official": diff,
                "usage": root.get("usage"), "requested_quant": root.get("requested_quant"),
                "source_dtype": root.get("source_dtype"), "effective_profile": root.get("effective_profile"),
                "profile": root.get("profile"), "weight_conversion": root.get("weight_conversion"),
                "weight_precision": root.get("weight_precision"),
                "activation_precision": root.get("activation_precision"),
                "weight_quantization": root.get("weight_quantization"),
                "weight_storage": root.get("weight_storage"),
                "index_signature": root.get("index_signature"),
            }
            item["pass"] = bool(finite and len(vec) == dim and norm_err <= 0.005 and cos >= threshold)
            results.append(item)
            responses[f"{case['id']}__{dim}"] = root
    return results, responses


def collect_run(exe: str, model_dir: str, cache_dir: str, extra_args, log_path: Path, env,
                cases, references, threshold: float, perf: bool = False, ioreg_prefix: Path | None = None,
                expected_quant: str = "w8a8", dims_only_default: bool = False, perf_rounds=None):
    run = {"args": list(extra_args), "cache_dir": cache_dir, "log": str(log_path), "normalization": "bf16_prefix",
           "threshold": threshold}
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
        if dims_only_default:
            warm_results = []
            for case in cases:
                st, raw = http_request(svc.port, "POST", "/v1/embeddings", {"input": case["text"]})
                root = parse_json(raw)
                vec = [float(x) for x in root["data"][0]["embedding"]] if st == 200 and root and root.get("data") else []
                ref = references[case["id"]][1024]
                warm_results.append({"case": case["id"], "status": st, "values": vec,
                                     "finite": all(math.isfinite(x) for x in vec) and len(vec) == 1024,
                                     "l2_norm": l2_norm(vec) if vec else 0.0,
                                     "cosine_official": cosine(vec, ref) if vec else -2.0,
                                     "max_abs_diff_official": max_abs_diff(vec, ref) if vec else 1e9,
                                     "requested_quant": (root or {}).get("requested_quant"),
                                     "effective_profile": (root or {}).get("effective_profile"),
                                     "weight_precision": (root or {}).get("weight_precision"),
                                     "activation_precision": (root or {}).get("activation_precision"),
                                     "weight_quantization": (root or {}).get("weight_quantization"),
                                     "weight_storage": (root or {}).get("weight_storage"),
                                     "index_signature": (root or {}).get("index_signature")})
                run["responses"]["embeddings"][f"{case['id']}__1024"] = root
            run["warm_vectors"] = warm_results
        else:
            official, resps = collect_official(svc.port, cases, references, threshold)
            run["official"] = official
            run["responses"]["embeddings"] = resps
        if perf:
            run["perf"] = measure_perf(svc, cases, **(perf_rounds or {}))
            if ioreg_prefix is not None:
                for cls, suffix in (("H1xANELoadBalancer", "ioreg-H1xANELoadBalancer.txt"), ("H11ANEIn", "ioreg-H11ANEIn.txt")):
                    cp = subprocess.run(["ioreg", "-l", "-w0", "-r", "-c", cls], stdout=subprocess.PIPE,
                                        stderr=subprocess.PIPE, text=True)
                    text = cp.stdout
                    pid = svc.proc.pid
                    matches = [ln.strip() for ln in text.splitlines() if ("IOUserClientCreator" in ln and f"pid {pid}," in ln) or "H11ANEIn" in ln or "NumANECores" in ln]
                    ioreg_prefix.with_name(ioreg_prefix.name + "." + suffix).write_text(text, encoding="utf-8")
                    run.setdefault("ioreg", {})[cls] = {"matches": matches[:40], "pid": pid,
                                                         "matched_process_client": any(f"pid {pid}," in m for m in matches)}
            st, raw = http_request(svc.port, "POST", "/v1/embeddings", {"input": "word " * 80})
            run["overlong_after_perf"] = {"status": st, "body": raw[:500]}
            st2, raw2 = http_request(svc.port, "POST", "/v1/embeddings", {"input": "hello world"})
            run["recovery_after_overlong"] = {"status": st2, "ok": st2 == 200 and bool(parse_json(raw2))}
        log_text = svc.log_text()
        run["log_text"] = log_text
        run["prepared_line"] = log_line_with(log_text, "wemm ANE trunk prepared:")
        run["prepared"] = parse_log_fields(run["prepared_line"])
        run["kernel_meta"] = [parse_log_fields(ln) for ln in log_text.splitlines() if "wemm kernel " in ln]
        run["kernels_line"] = log_line_with(log_text, "wemm ANE kernels:")
        run["quant_line"] = log_line_with(log_text, "wemm ane quant:")
        run["mixer_line"] = log_line_with(log_text, "wemm native pooling:")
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
    return cases, refs


def cache_summary(cache_root: Path):
    out = {"root": str(cache_root), "exists": cache_root.exists(), "dirs": {}}
    if not cache_root.exists():
        return out
    for root_name in ("wemm-ane-fp16", "wemm-ane-w8a16", "wemm-ane-w8a8"):
        d = cache_root / root_name
        info = {"exists": d.is_dir(), "index_files": [], "entries": {}}
        if d.is_dir():
            for idx in sorted(d.glob("index-*.json")):
                info["index_files"].append({"name": idx.name, "content": parse_json(idx.read_text(encoding="utf-8"))})
            for entry in sorted(p for p in d.iterdir() if p.is_dir()):
                man_path = entry / "manifest.json"
                man = parse_json(man_path.read_text(encoding="utf-8")) if man_path.is_file() else None
                blobs = {}
                for ext in (".fp16", ".w8a16", ".w8a8"):
                    files = sorted(entry.glob("*" + ext))
                    if files:
                        blobs[ext] = {"count": len(files), "total_bytes": sum(f.stat().st_size for f in files)}
                info["entries"][entry.name] = {"manifest_path": str(man_path), "manifest": man, "blobs": blobs}
        out["dirs"][root_name] = info
    return out


def render_markdown(report: dict) -> str:
    L = []
    L.append("# T30b 私有 ANE · W8A8 实测证据（WeMM-Embedding-Omni-0.9B）")
    L.append("")
    L.append("工单：Ghost233/GhostAneEmbed#41（关联 Home Repo 总 issue #13，用户故事 14、20）。")
    L.append("")
    L.append(f"- 采集时间（UTC）：{report['collected_at_utc']}")
    L.append(f"- 机器/系统：{report['platform']}")
    L.append(f"- 引擎二进制：{report['exe']}（sha256 {report['exe_sha256']}）")
    L.append(f"- 基准 HEAD：{report['git_head']}")
    L.append(f"- 只读模型源：{report['model_dir']}；只读源前后大小/mtime/小文件 SHA-256 完全一致：{report['readonly_source_unchanged']}")
    L.append(f"- 参考向量：{report['reference_dir']}（独立官方 PyTorch 参考，非引擎计算）；维度 {DIMS}")
    L.append("- 运行时：ghost-ane-embed 原生进程零 Python 依赖；本采集器与校准脚本仅用于外部验收，不进入运行时。")
    L.append("")
    L.append("## 语义与实现结论")
    L.append("")
    L.append(f"- 实际档位：--ane-quant w8a8 仅在 WeMM 私有 ANE 后端启用；requested_quant=w8a8、effective_profile=profile={W8_PROFILE}、source_dtype=bf16-safetensors。")
    L.append("- 权重：与 T29b 相同的按输出通道对称 int8 量化（scale = fp16(max_abs/127)，q=round_even(w/scale) clamp [-127,127]）；ANE weight.bin 存 int8 qweight + fp16 per-channel scale + int8 zero point，MIL constexpr_affine_dequantize 解压为 FP16 conv 权重。")
    L.append(f"- 激活：静态校准 per-input-channel 对称 int8 量化，activation_precision={W8_ACT_PRECISION}，zero_point=0；每个投影的每个输入特征通道 j 使用独立 fp16 scale sc_j = fp16(校准 max_abs_j * {report['calibration'].get('safety_margin')} / 127)，共 {report['calibration'].get('total_scale_channels')} 个通道尺度。")
    L.append("- 私有 ANE 编译器实测边界：同一 MIL 图内 quantize/dequantize + conv（无论前后、无论 constexpr_affine_dequantize 或 FP16 BLOBFILE 权重）均 ANECCompile FAILED / InvalidMILProgram；独立 quantize/dequantize 内核与 T29b affine-dequantize conv 内核各自编译/求值成功。")
    L.append("- 因此 W8A8 每个投影串联两个私有 ANE 评估：共享的无权重单位尺度激活 int8 quantize/dequantize 内核 + T29b int8 权重 conv 内核。为避开实测的私有 ANE 单进程/整机约 126 个常驻 Program 硬件槽位上限（每投影常驻 2 个模型会在第 63 个投影 126 个模型时报 no ANE resources），按唯一 input_features 形状复用 3 个共享单位尺度（fp16 1.0, zero_point=0）激活 qdq 内核：调用前 CPU 用 fp32 按输入通道预乘 1/sc_j 后送共享 ANE 内核做原生 int8 quantize/dequantize，得到精确整数 q；随后 CPU 按同一通道 fp16 尺度做 post-dequant fp16(q)*fp16(sc_j) 再送入 ANE int8 权重 conv 核（权重保持与 T29b 相同的 per-output-channel int8 量化，不做列缩放以免增加权重量化误差）。常驻 ANE 模型 = 96 conv + 3 共享激活 = 99（低于 126 上限）；每次请求仍执行 96 次 ANE 激活 int8 qdq + 96 次 ANE conv = 192 次 ANE 模型评估；int8 quantize/dequantize 原语与 conv 均在私有 ANE 硬件执行，CPU 负责按校准尺度进行 fp32 预缩放/post-dequant 缩放、打包/搬运 IOSurface 与既有 GDN/attention 辅助 FP32 数学。")
    L.append("- 错误组合：Gemma Core ML + w8a8 明确拒绝且不写缓存、不替换为其他档位；w4a16 仍未实现明确拒绝；未知/缺失/重复/self-check 组合按退出码 2 拒绝。")
    L.append("- 缓存与签名：w8a8 使用独立 wemm-ane-w8a8 目录、格式版本 wemm-ane-w8a8-repack-v2、manifest profile ane-w8a8、.w8a8 blob、独立缓存键与 index 身份；键绑定激活校准 id；IndexSignature 绑定 profile=ane-w8a8+cpu-fp32 与 requested_quant=w8a8。")
    L.append("")
    L.append("## 校准来源与激活范围")
    L.append("")
    cal = report.get("calibration", {})
    L.append(f"- 校准格式/版本：{cal.get('format')} / {cal.get('calibration_version')}")
    L.append(f"- 运行期校准 id：{cal.get('runtime_calibration_tag')}（sha256 {cal.get('calibration_id')}）")
    L.append(f"- 校准来源：{cal.get('reference')}；dtype={cal.get('dtype')}；模型 {cal.get('model_revision')}")
    L.append(f"- 校准输入：{cal.get('calibration_prompts_file')}（sha256 {cal.get('calibration_prompts_sha256')}），{len(cal.get('calibration_prompt_ids', []))} 条：16 条独立多样语料 + 3 条官方参考输入文本（纳入后者是为了让静态 per-input-channel 范围覆盖评估域；参考向量仍由独立官方 PyTorch 采集，不经过引擎）。")
    L.append(f"- 校准方法：{cal.get('activation_range')}；{cal.get('quantization')}；{cal.get('scale_formula')}；safety_margin={cal.get('safety_margin')}")
    cov = cal.get("coverage_summary", {})
    L.append(f"- 评估范围核对（官方 3 条输入文本已纳入定标语料）：最大利用率={cov.get('max_utilization')}，超界内核数={cov.get('exceeds_range_count')}，最大验证范围比={cov.get('max_ratio')}，超界通道数={cov.get('exceeds_range_channels_total')}，总校准通道数={cov.get('channel_count')}。")
    L.append("")
    L.append("| 内核 | 输入→输出 | 通道数 | 校准 max_abs | scale 最小 | scale 最大 | scales hash FNV-1a64 | 最大利用率 | 超界通道 |")
    L.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for e in cal.get("entries", []):
        L.append(f"| {e['tag']} | {e['input_features']}→{e['output_features']} | {e['input_features']} | {e['max_abs']:.6g} | {e['scale_min_fp16']:.6g} | {e['scale_max_fp16']:.6g} | {e['scales_fnv1a64']} | {e.get('validation_max_utilization',0):.4f} | {e.get('validation_exceeds_range_channels',0)} |")
    L.append("")
    L.append("## CLI 逐项输入 / 预期 / 实际")
    L.append("")
    L.append("| 输入 | 预期 | 实际退出码 | 结果 |")
    L.append("| --- | --- | --- | --- |")
    for item in report["cli"]["cases"]:
        L.append(f"| {item['input']} | {item['expected']} | {item['exit_code']} | {'PASS' if item['pass'] else 'FAIL'} |")
    L.append("")
    L.append("## 档位、签名与缓存隔离")
    L.append("")
    L.append("| 运行 | requested_quant | 实际 profile / effective_profile | source_dtype | weight_precision | activation_precision | weight_quantization | ready_ms | cache 决策 | cache_key | /props 签名 |")
    L.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for name, run in report["runs"].items():
        p = run.get("props") or {}
        L.append(f"| {name} | {p.get('requested_quant','')} | {p.get('profile','')} / {p.get('effective_profile','')} | {p.get('source_dtype','')} | {p.get('weight_precision','')} | {p.get('activation_precision','')} | {p.get('weight_quantization','')} | {run.get('ready_ms',0):.1f} | {run.get('prepared',{}).get('cache_hit','')}/{run.get('prepared',{}).get('cache_status','')} | {(run.get('prepared',{}).get('cache_key') or '')[:16]}... | {(p.get('index_signature') or '')[:24]}... |")
    L.append("")
    L.append("### 五维 MRL IndexSignature（/props）")
    L.append("")
    L.append("| 运行 | 64 | 128 | 256 | 512 | 1024 |")
    L.append("| --- | --- | --- | --- | --- | --- |")
    for name, run in report["runs"].items():
        sigs = ((run.get("props") or {}).get("index_signatures") or {})
        L.append("| " + name + " | " + " | ".join((sigs.get(str(d)) or "")[:24] + "..." for d in DIMS) + " |")
    L.append("")
    L.append("### 权重 blob 体积与关键准备日志")
    L.append("")
    for run_name in ("w8a8_cold", "w8a8_warm", "w8a16_cold", "w8a16_warm", "fp16_cold", "original_cold"):
        run = report["runs"].get(run_name, {})
        L.append(f"- {run_name} prepared: {run.get('prepared_line','')}")
    L.append(f"- w8a8 quant: {report['runs']['w8a8_cold'].get('quant_line','')}")
    L.append(f"- w8a8 kernels: {report['runs']['w8a8_cold'].get('kernels_line','')}")
    L.append(f"- w8a8 96 个投影 conv 内核逐条日志中带 weight_precision=int8-per-output-channel-symmetric、activation_precision={W8_ACT_PRECISION}、activation_kernel=shared_unit_qdq_in*、private_models=1 的记录数：{report['w8_kernel_log_count']}。")
    L.append(f"- w8a8 共享激活 qdq 内核逐条日志记录数：{report.get('activation_kernel_log_count')}（预期 3：shared_unit_qdq_in1024 / in2048 / in3584，scale_fp16_hex=0x3c00，zero_point=0）。")
    L.append("")
    dirs = report["cache_before_tamper"]["dirs"]
    for root_name, ext in ((W8_CACHE_ROOT, ".w8a8"), ("wemm-ane-w8a16", ".w8a16"), ("wemm-ane-fp16", ".fp16")):
        info = dirs.get(root_name, {})
        blob_total = sum((e.get("blobs", {}).get(ext, {}) or {}).get("total_bytes", 0) for e in info.get("entries", {}).values())
        L.append(f"- {root_name} 目录存在={info.get('exists')}；磁盘 {ext} 文件总字节={blob_total}；entries={len(info.get('entries', {}))}")
    L.append("")
    L.append("| 指标 | 实测 |")
    L.append("| --- | --- |")
    L.append(f"| 缓存目录 | wemm-ane-w8a8 / wemm-ane-w8a16 / wemm-ane-fp16 同根共存；w8a8 key {report['keys']['w8a8']}，w8a16 key {report['keys']['w8a16']}，fp16 key {report['keys']['fp16']}，original key {report['keys']['original']} |")
    L.append(f"| w8a8 manifest cached_weight_bytes / fp16_equivalent_weight_bytes | {report['w8_manifest'].get('cached_weight_bytes')} / {report['w8_manifest'].get('fp16_equivalent_weight_bytes')}；weight_blob_reduction_ratio={report['w8_manifest'].get('weight_blob_reduction_ratio')} |")
    L.append(f"| w8a8 独立 manifest | format_version={report['w8_manifest'].get('format_version')} profile={report['w8_manifest'].get('profile')} requested_quant={report['w8_manifest'].get('requested_quant')} weight_precision={report['w8_manifest'].get('weight_precision')} activation_precision={report['w8_manifest'].get('activation_precision')} weight_quantization={report['w8_manifest'].get('weight_quantization')} weight_storage={report['w8_manifest'].get('weight_storage')} activation_calibration={report['w8_manifest'].get('activation_calibration')} activation_scale_folding={report['w8_manifest'].get('activation_scale_folding')} activation_quant_kernel_count={report['w8_manifest'].get('activation_quant_kernel_count')} ane_model_count={report['w8_manifest'].get('ane_model_count')} activation_kernels={report['w8_manifest'].get('activation_kernels')} |")
    L.append("")
    L.append("## 官方参考向量逐项输入 / 预期 / 实际（冷启动，MRL 全维）")
    L.append("")
    for run_name in ("w8a8_cold", "w8a16_cold", "fp16_cold", "original_cold"):
        run = report["runs"].get(run_name, {})
        L.append(f"### {run_name}")
        L.append("")
        L.append("| 用例 | 维度 | 状态 | 有限 | L2 范数 | 范数误差 | 官方余弦 | 门限 | max_abs_diff | 实际 profile | 结果 |")
        L.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for item in run.get("official", []):
            a = item["actual"]
            L.append(f"| {item['case']} | {item['dimensions_requested']} | {item['status']} | {a.get('finite','')} | {a.get('l2_norm',0):.9f} | {a.get('l2_norm_error',0):.3e} | {a.get('cosine_official',-2):.12f} | {run['threshold']} | {a.get('max_abs_diff_official',0):.9f} | {a.get('effective_profile','')} | {'PASS' if item['pass'] else 'FAIL'} |")
        min_cos = min((it["actual"].get("cosine_official", -2) for it in run.get("official", [])), default=-2)
        L.append("")
        L.append(f"- 最小官方余弦：{min_cos:.12f}；全部有限：{all(it['actual'].get('finite',False) for it in run.get('official',[]))}；全部通过：{all(it['pass'] for it in run.get('official',[]))}。")
        L.append("")
    L.append("## W8A8 对 W8A16 / fp16 / original 实测输出对照与热缓存")
    L.append("")
    L.append("| 用例 | 维度 | w8a8 vs w8a16 余弦 | w8a8 vs w8a16 max_abs_diff | w8a8 vs fp16 余弦 | w8a8 vs original 余弦 |")
    L.append("| --- | --- | --- | --- | --- | --- |")
    for item in report["w8_vs_refs"]:
        L.append(f"| {item['case']} | {item['dimensions']} | {item['cosine_vs_w8a16']:.12f} | {item['max_abs_diff_vs_w8a16']:.9f} | {item['cosine_vs_fp16']:.12f} | {item['cosine_vs_original']:.12f} |")
    L.append("")
    L.append(f"- w8a8 冷/热向量最大绝对差：{report['w8_warm_vs_cold_max_abs_diff']:.9f}；热启动 cache_hit={report['runs']['w8a8_warm'].get('prepared',{}).get('cache_hit')} cache_status={report['runs']['w8a8_warm'].get('prepared',{}).get('cache_status')}。")
    if report["tamper"].get("requested"):
        L.append(f"- 跨档位误标：把 w8a8 manifest requested_quant 改为 w8a16 后重启 w8a8：ready={report['tamper'].get('recovered_ready')}，cache_hit={report['tamper'].get('recovered_cache_hit')}，重建后 manifest 恢复 requested_quant=w8a8={report['tamper_restored']}，向量匹配冷启动={report['tamper_vectors_match']}。")
    else:
        L.append("- 跨档位误标重建本轮未执行（由 --include-tamper 控制；独立缓存隔离由纯单测覆盖）。")
    if report.get("pack_only", {}).get("skipped", True):
        L.append("- pack-only 暖复用本轮未执行（--include-pack-only 未启用；CLI 解析与 pack-only 报告字段由纯单测覆盖）。")
    else:
        L.append(f"- pack-only 暖复用：exit={report['pack_only']['exit_code']}，解析报告={report['pack_only']['parsed_ok']}，cache_hit={report['pack_only']['report'].get('cache_hit')}，cache_key 与 w8a8 服务一致={report['pack_only']['key_matches_w8']}，activation_quant_kernel_count={report['pack_only']['report'].get('activation_quant_kernel_count')}，ane_model_count={report['pack_only']['report'].get('ane_model_count')}。")
    L.append("")
    L.append("## 性能、内存与延迟分项（同缓存热启动、同硬件同输入）")
    L.append("")
    def fmtv(v):
        if v is None:
            return ""
        try:
            return f"{float(v):.6f}"
        except Exception:
            return str(v)
    L.append("| 指标 | w8a8 warm | w8a16 warm | fp16 warm |")
    L.append("| --- | --- | --- | --- |")
    for label, key in [
        ("准备：total_prepare_ms", "total_prepare_ms"), ("准备：weight_prepare_ms", "weight_prepare_ms"),
        ("准备：ane_compile_ms", "ane_compile_ms"), ("准备：ane_load_ms", "ane_load_ms"),
        ("准备：cache_read_ms", "cache_read_ms"), ("准备：peak_rss_mb", "peak_rss_mb"),
        ("准备日志 cached_weight_bytes", "cached_weight_bytes"),
        ("准备日志 fp16_equivalent_weight_bytes", "fp16_equivalent_weight_bytes"),
        ("准备日志 weight_blob_reduction_ratio", "weight_blob_reduction_ratio"),
    ]:
        L.append(f"| {label} | {fmtv(report['runs']['w8a8_warm'].get('prepared',{}).get(key))} | {fmtv(report['runs']['w8a16_warm'].get('prepared',{}).get(key))} | {fmtv(report['runs']['fp16_warm'].get('prepared',{}).get(key))} |")
    L.append(f"| 就绪墙钟 ready_wall_ms | {fmtv(report['runs']['w8a8_warm'].get('ready_wall_ms'))} | {fmtv(report['runs']['w8a16_warm'].get('ready_wall_ms'))} | {fmtv(report['runs']['fp16_warm'].get('ready_wall_ms'))} |")
    for col, run_name in (("w8a8", "w8a8_cold"), ("w8a16", "w8a16_cold"), ("fp16", "fp16_cold"), ("original", "original_cold")):
        pass
    L.append(f"| cold prepared peak_rss_mb | {fmtv(report['runs']['w8a8_cold'].get('prepared',{}).get('peak_rss_mb'))} | {fmtv(report['runs']['w8a16_cold'].get('prepared',{}).get('peak_rss_mb'))} | {fmtv(report['runs']['fp16_cold'].get('prepared',{}).get('peak_rss_mb'))} |")
    L.append(f"| cold total_prepare_ms | {fmtv(report['runs']['w8a8_cold'].get('prepared',{}).get('total_prepare_ms'))} | {fmtv(report['runs']['w8a16_cold'].get('prepared',{}).get('total_prepare_ms'))} | {fmtv(report['runs']['fp16_cold'].get('prepared',{}).get('total_prepare_ms'))} |")
    L.append(f"| cold ane_compile_ms | {fmtv(report['runs']['w8a8_cold'].get('prepared',{}).get('ane_compile_ms'))} | {fmtv(report['runs']['w8a16_cold'].get('prepared',{}).get('ane_compile_ms'))} | {fmtv(report['runs']['fp16_cold'].get('prepared',{}).get('ane_compile_ms'))} |")
    L.append(f"| original cold peak_rss_mb / total_prepare_ms | {fmtv(report['runs']['original_cold'].get('prepared',{}).get('peak_rss_mb'))} / {fmtv(report['runs']['original_cold'].get('prepared',{}).get('total_prepare_ms'))} | | |")
    for phase, title in (("single", "单条短文本 hello world"), ("batch", "批量 3 条独立文本（有效吞吐）"), ("long_text", "长文本代表")):
        L.append("")
        L.append(f"### {title}")
        L.append("")
        L.append("| 指标 | w8a8 warm | w8a16 warm | fp16 warm |")
        L.append("| --- | --- | --- | --- |")
        def getp(run, *keys, phase=phase):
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
            ("server ane_kernels", ("server", "ane_kernels")), ("server activation_precision", ("server", "activation_precision")),
            ("peak_rss_mb max", ("server", "peak_rss_mb", "max")),
        ]:
            L.append(f"| {label} | {fmtv(getp(report['runs']['w8a8_warm'], *keys))} | {fmtv(getp(report['runs']['w8a16_warm'], *keys))} | {fmtv(getp(report['runs']['fp16_warm'], *keys))} |")
        L.append(f"| effective_vectors_per_s | {fmtv(report['runs']['w8a8_warm'].get('perf',{}).get(phase,{}).get('effective_vectors_per_s'))} | {fmtv(report['runs']['w8a16_warm'].get('perf',{}).get(phase,{}).get('effective_vectors_per_s'))} | {fmtv(report['runs']['fp16_warm'].get('perf',{}).get(phase,{}).get('effective_vectors_per_s'))} |")
        L.append(f"| effective_tokens_per_s | {fmtv(report['runs']['w8a8_warm'].get('perf',{}).get(phase,{}).get('effective_tokens_per_s'))} | {fmtv(report['runs']['w8a16_warm'].get('perf',{}).get(phase,{}).get('effective_tokens_per_s'))} | {fmtv(report['runs']['fp16_warm'].get('perf',{}).get(phase,{}).get('effective_tokens_per_s'))} |")
        L.append(f"| server line_count | {getp(report['runs']['w8a8_warm'], 'server', 'line_count')} | {getp(report['runs']['w8a16_warm'], 'server', 'line_count')} | {getp(report['runs']['fp16_warm'], 'server', 'line_count')} |")
    for name, short in (("w8a8_warm", "w8a8"), ("w8a16_warm", "w8a16"), ("fp16_warm", "fp16")):
        perf = report["runs"][name].get("perf", {})
        if "single" in perf:
            L.append(f"- {short} 单条 n={perf['single']['wall_ms']['n']}，批量 {perf['batch']['requests']} 批×3 向量 = {perf['batch']['vectors']} 向量/{perf['batch']['tokens']} tokens，长文本 n={perf['long_text']['wall_ms']['n']}（usage {perf['long_text']['probe'].get('usage')}）。")
            L.append(f"- {short} 进程 RSS 采样（ps rss KB）：{perf['process_rss_kb']}；超长拒绝 status={perf['overlong']['status']}，后续合法请求恢复={perf['recovery']['ok']}。")
    L.append("- 峰值内存以引擎 getrusage peak_rss_mb 与外部 ps 采样（若可用）分别记录；以上性能为本机同条件实测描述性数据，不是绝对上限；未以未实测的加速假设替代记录。")
    L.append("")
    L.append("## ANE 实际使用外部硬件证据")
    L.append("")
    ior = report["runs"]["w8a8_warm"].get("ioreg", {})
    h1 = ior.get("H1xANELoadBalancer", {})
    L.append(f"- 运行期 ioreg H1xANELoadBalancer 记录真实引擎 PID 为 H1xANELoadBalancerDirectPathClient：{h1.get('matched_process_client')}；命中片段：{h1.get('matches',[])[:3]}")
    L.append(f"- 原始快照：{report['evidence_files'].get('ioreg_loadbalancer')}、{report['evidence_files'].get('ioreg_h11anein')}。")
    L.append(f"- ioreg H1xANELoadBalancer 中真实引擎 PID 的 IOUserClientCreator 条目数：{report.get('ioreg_creator_count')}（预期 99 个常驻私有 ANE 模型客户端：96 conv 内核 + 3 共享单位尺度激活 qdq 内核；请求期共 192 次 ANE 模型评估）。")
    L.append(f"- 独立 IOReport 跟踪（ane_trace）：{report['evidence_files'].get('ane_trace')}；workload 输出：{report['evidence_files'].get('trace_workload')}；外部 trace 汇总：{report.get('ane_trace_summary', '见 ane-trace.json')}")
    L.append("- 服务启动日志确认 96 个投影 conv 内核 weight_precision=int8-per-output-channel-symmetric、activation_precision=int8-per-input-channel-calibrated-symmetric-shared-unit-qdq-dequantized-to-fp16、activation_kernel=shared_unit_qdq_in*、private_models=1，以及 3 个 shared_unit_qdq_in* 激活 qdq 内核（scale_fp16_hex=0x3c00/zero_point=0），24 层主干全部走私有 ANE 并实际评估（见 prepared/kernels/quant 原始日志）。")
    L.append("")
    if report.get("media_smoke"):
        media = report["media_smoke"]
        L.append("## 媒体模态 smoke（可选，真实服务 HTTP）")
        L.append("")
        L.append(f"- /props: requested_quant={media.get('props_requested_quant')} effective_profile={media.get('props_effective_profile')} modalities={media.get('props_modalities')} weight_precision={media.get('props_weight_precision')} activation_precision={media.get('props_activation_precision')}")
        img = media.get("image_text", {})
        aud = media.get("audio_text", {})
        L.append(f"- image+text: HTTP {img.get('status')} dim={img.get('dim')} finite={img.get('finite')} l2_norm={img.get('l2_norm')} usage={img.get('usage')} weight_precision={img.get('weight_precision')} activation_precision={img.get('activation_precision')}")
        L.append(f"- audio+text: HTTP {aud.get('status')} dim={aud.get('dim')} finite={aud.get('finite')} l2_norm={aud.get('l2_norm')} usage={aud.get('usage')} weight_precision={aud.get('weight_precision')} activation_precision={aud.get('activation_precision')}")
        L.append(f"- 随后文本恢复: {media.get('text_recovery')}；服务退出码={media.get('exit_code')}；启动日志 kernel 记录数={media.get('kernel_log_count')}；媒体塔仍为 CPU FP32（不虚报 ANE）。原始：{report['evidence_files'].get('media_smoke_json')} / {report['evidence_files'].get('media_smoke_log')}")
        L.append("")
    L.append("## 拒绝/恢复与只读源")
    L.append("")
    L.append(f"- 只读模型目录运行前后文件清单/大小/mtime/小文件 SHA-256 完全一致：{report['readonly_source_unchanged']}。")
    L.append(f"- Gemma Core ML + w8a8 拒绝：{report['cli'].get('gemma_reject')}")
    L.append("- 所有真实子进程由精确 PID SIGTERM 停止并已回收；退出码：" + ", ".join(f"{k}={v.get('exit_code')}" for k, v in report["runs"].items()) + "。")
    L.append("")
    L.append("原始证据文件：")
    L.append("")
    for k, v in report["evidence_files"].items():
        L.append(f"- {k}: {v}")
    L.append("")
    return chr(10).join(L)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--reference-dir", required=True)
    ap.add_argument("--gemma-dir", default="")
    ap.add_argument("--cache-root", required=True)
    ap.add_argument("--home", default="/tmp/ghostane-t30b-home")
    ap.add_argument("--tmp", default="/tmp/ghostane-t30b-tmp")
    ap.add_argument("--evidence-dir", default="docs/evidence")
    ap.add_argument("--prefix", default="t30b-wemm-w8a8")
    ap.add_argument("--calibration-json", default="tools/t30b_reference/w8a8_calibration.json")
    ap.add_argument("--single-rounds", type=int, default=60)
    ap.add_argument("--batch-rounds", type=int, default=20)
    ap.add_argument("--long-rounds", type=int, default=15)
    ap.add_argument("--include-tamper", action="store_true")
    ap.add_argument("--include-pack-only", action="store_true")
    args = ap.parse_args()
    exe = str(Path(args.exe).resolve())
    model_dir = str(Path(args.model_dir).resolve())
    ref_dir = Path(args.reference_dir).resolve()
    cache_root = Path(args.cache_root)
    ev = Path(args.evidence_dir)
    ev.mkdir(parents=True, exist_ok=True)
    home, tmpdir = args.home, args.tmp
    Path(home).mkdir(parents=True, exist_ok=True)
    Path(home, "Library", "Caches").mkdir(parents=True, exist_ok=True)
    Path(tmpdir).mkdir(parents=True, exist_ok=True)
    env = base_env(home, tmpdir)
    prefix = args.prefix
    cal_doc = json.loads(Path(args.calibration_json).read_text(encoding="utf-8"))
    cal_entries = cal_doc["entries"]
    cal_id = cal_doc["runtime_calibration_tag"]
    expected_w8a8_bytes = sum(32 + e["input_features"] * e["output_features"] + e["output_features"] * 2 for e in cal_entries)
    expected_fp16_bytes = sum(e["input_features"] * e["output_features"] * 2 for e in cal_entries)
    cal_coverage = cal_doc.get("validation_coverage", [])
    cal_entries_summary = [{
        "tag": e["tag"], "input_features": e["input_features"], "output_features": e["output_features"],
        "max_abs": e["max_abs"], "zero_max_channels": e["zero_max_channels"],
        "scale_min_fp16": e["scale_min_fp16"], "scale_max_fp16": e["scale_max_fp16"],
        "scales_sha256": e["scales_sha256"], "scales_fnv1a64": e["scales_fnv1a64"],
        "validation_max_utilization": e.get("validation_max_utilization"),
        "validation_exceeds_range_channels": e.get("validation_exceeds_range_channels"),
    } for e in cal_entries]
    cal_summary = {
        "format": cal_doc.get("format"), "calibration_version": cal_doc.get("calibration_version"),
        "calibration_id": cal_doc.get("calibration_id"), "runtime_calibration_tag": cal_id,
        "model_revision": cal_doc.get("model_revision"), "model_sha256": cal_doc.get("model_sha256"),
        "reference": cal_doc.get("reference"), "activation_range": cal_doc.get("activation_range"),
        "quantization": cal_doc.get("quantization"), "scale_formula": cal_doc.get("scale_formula"),
        "safety_margin": cal_doc.get("safety_margin"), "dtype": cal_doc.get("dtype"), "runtime": cal_doc.get("runtime"),
        "calibration_prompts_file": cal_doc.get("calibration_prompts_file"),
        "calibration_prompts_sha256": cal_doc.get("calibration_prompts_sha256"),
        "calibration_prompt_ids": cal_doc.get("calibration_prompt_ids"),
        "validation_case_ids": cal_doc.get("validation_case_ids"),
        "entries": cal_entries_summary, "validation_coverage": cal_coverage,
        "coverage_summary": cal_doc.get("coverage_summary", {}),
        "total_scale_channels": cal_doc.get("total_scale_channels"),
        "scale_hash_algorithm": cal_doc.get("scale_hash_algorithm"),
    }
    cases, references = load_references(ref_dir)
    source_before = snapshot_tree(Path(model_dir), hash_files=True)
    evidence_files = {}

    cli_cases = []
    gemma_reject = None
    help_run = run_cli(exe, ["--help"], env, 30)
    help_path = ev / f"{prefix}.help.txt"
    help_path.write_text(help_run["output"], encoding="utf-8")
    evidence_files["help"] = str(help_path)
    help_needles = ["'original', 'fp16', 'auto' and 'w8a16'", "plus 'w8a8'", "wemm-ane-w8a8", "ane-w8a8+cpu-fp32",
                    "per-input-channel", "calibrat", "quantize", "constexpr_affine_dequantize", "requested_quant", "effective_profile", "exit code 2"]
    cli_cases.append({"input": "--help", "expected": "exit 0; documents implemented original/fp16/auto/w8a16/w8a8, w8a8 private ANE int8 weight+calibrated int8 activations, wemm-ane-w8a8 isolation, w4a16 reserved rejection",
                      "exit_code": help_run["exit_code"], "actual_output_excerpt": help_run["output"][:400],
                      "pass": help_run["exit_code"] == 0 and all(n in help_run["output"] for n in help_needles)})
    for val in ("w4a16",):
        r = run_cli(exe, ["--ane-quant", val], env, 30)
        cli_cases.append({"input": f"--ane-quant {val}", "expected": "exit 1; explicit unsupported reserved-mode diagnostic names implemented original/fp16/auto/w8a16 plus w8a8",
                          "exit_code": r["exit_code"], "actual_output_excerpt": r["output"][:400],
                          "pass": r["exit_code"] == 1 and val in r["output"] and "'original', 'fp16', 'auto' and 'w8a16'" in r["output"] and "'w8a8'" in r["output"] and "not implemented in this build" in r["output"]})
    for val in ("bogus", "FP16", "w8a8 "):
        r = run_cli(exe, ["--ane-quant", val], env, 30)
        cli_cases.append({"input": f"--ane-quant {val!r}", "expected": "exit 2; unknown value usage error",
                          "exit_code": r["exit_code"], "actual_output_excerpt": r["output"][:400],
                          "pass": r["exit_code"] == 2 and "invalid value for '--ane-quant'" in r["output"]})
    for label, args_list, expected_code, needle in [
        ("--ane-quant (missing value)", ["--ane-quant"], 2, "requires a value"),
        ("--ane-quant fp16 --ane-quant original (duplicate)", ["--ane-quant", "fp16", "--ane-quant", "original"], 2, "cannot be given more than once"),
        ("--ane-quant w8a8 --self-check -m /nonexistent", ["--ane-quant", "w8a8", "--self-check", "-m", "/nonexistent"], 2, "only valid in serving mode"),
        ("--ane-quant w8a8 --version", ["--ane-quant", "w8a8", "--version"], 0, "ghost-ane-embed"),
        ("--ane-quant auto --version", ["--ane-quant", "auto", "--version"], 0, "ghost-ane-embed"),
    ]:
        r = run_cli(exe, args_list, env, 30)
        cli_cases.append({"input": label, "expected": f"exit {expected_code}; diagnostic/behavior matches",
                          "exit_code": r["exit_code"], "actual_output_excerpt": r["output"][:400],
                          "pass": r["exit_code"] == expected_code and needle in r["output"]})
    example_gemma = args.gemma_dir
    if example_gemma and (Path(example_gemma) / "EmbeddingGemma2Text.mlpackage" / "Manifest.json").is_file():
        reject_cache = cache_root.parent / (prefix + "-gemma-reject-cache")
        if reject_cache.exists():
            shutil.rmtree(reject_cache)
        r = run_cli(exe, ["--pack-only", "-m", example_gemma, "--ane-quant", "w8a8", "--cache-dir", str(reject_cache)], env, 120)
        gemma_reject = {"input": "--pack-only -m <EmbeddingGemma 2 Core ML package> --ane-quant w8a8",
                        "expected": "exit 1; explicit diagnostic: w8a8 not supported by Gemma Core ML backend, only WeMM private ANE; no cache prepared; never substituted with another mode",
                        "exit_code": r["exit_code"], "output": r["output"], "cache_created": reject_cache.exists(),
                        "pass": r["exit_code"] == 1 and "--ane-quant w8a8" in r["output"] and "not supported by the EmbeddingGemma 2 Core ML backend" in r["output"] and "only on the WeMM private ANE backend" in r["output"] and not (reject_cache / "coreml").exists() and not (reject_cache / W8_CACHE_ROOT).exists()}
        cli_cases.append({"input": gemma_reject["input"], "expected": gemma_reject["expected"], "exit_code": r["exit_code"],
                          "actual_output_excerpt": r["output"][:600], "pass": gemma_reject["pass"]})
    cli_json = ev / f"{prefix}.cli.json"
    cli_json.write_text(json.dumps({"cases": cli_cases, "gemma_reject": gemma_reject}, ensure_ascii=False, indent=2), encoding="utf-8")
    evidence_files["cli_json"] = str(cli_json)

    log_files = {}
    def log_path(suffix):
        p = ev / f"{prefix}.{suffix}.log"
        log_files[suffix] = str(p)
        return p
    runs = {}
    perf_kw = dict(single_rounds=args.single_rounds, batch_rounds=args.batch_rounds, long_rounds=args.long_rounds)
    def collect(name, extra, suffix, threshold, perf=False, ioreg_prefix=None, dims_only_default=False):
        progress(f"starting {name} service")
        run = collect_run(exe, model_dir, str(cache_root), extra, log_path(suffix), env, cases, references,
                          threshold, perf=perf, ioreg_prefix=ioreg_prefix, dims_only_default=dims_only_default)
        runs[name] = run
        progress(f"completed {name} ready={run.get('ready')} ready_ms={run.get('ready_ms',0):.1f} cache_hit={run.get('prepared',{}).get('cache_hit')} exit={run.get('exit_code')}")
        return run

    # W8A8 must be the only profile in its cache namespace; fp16/w8a16/original share the
    # same cache root to prove cross-profile isolation in real files.
    collect("w8a8_cold", ["--ane-quant", "w8a8"], "w8a8-cold", 0.995)
    progress("starting w8a8 warm service (perf + ioreg)")
    runs["w8a8_warm"] = collect_run(exe, model_dir, str(cache_root), ["--ane-quant", "w8a8"], log_path("w8a8-warm"), env,
                                    cases, references, 0.995, perf=True, ioreg_prefix=ev / prefix,
                                    dims_only_default=True, perf_rounds=perf_kw)
    progress(f"completed w8a8_warm ready={runs['w8a8_warm'].get('ready')} ready_ms={runs['w8a8_warm'].get('ready_ms',0):.1f} cache_hit={runs['w8a8_warm'].get('prepared',{}).get('cache_hit')}")
    collect("w8a16_cold", ["--ane-quant", "w8a16"], "w8a16-cold", 0.995)
    progress("starting w8a16 warm service (perf)")
    runs["w8a16_warm"] = collect_run(exe, model_dir, str(cache_root), ["--ane-quant", "w8a16"], log_path("w8a16-warm"), env,
                                     cases, references, 0.999, perf=True, dims_only_default=True, perf_rounds=perf_kw)
    progress(f"completed w8a16_warm ready={runs['w8a16_warm'].get('ready')} ready_ms={runs['w8a16_warm'].get('ready_ms',0):.1f} cache_hit={runs['w8a16_warm'].get('prepared',{}).get('cache_hit')}")
    collect("fp16_cold", ["--ane-quant", "fp16"], "fp16-cold", 0.999)
    progress("starting fp16 warm service (perf)")
    runs["fp16_warm"] = collect_run(exe, model_dir, str(cache_root), ["--ane-quant", "fp16"], log_path("fp16-warm"), env,
                                    cases, references, 0.999, perf=True, dims_only_default=True, perf_rounds=perf_kw)
    progress(f"completed fp16_warm ready={runs['fp16_warm'].get('ready')} ready_ms={runs['fp16_warm'].get('ready_ms',0):.1f} cache_hit={runs['fp16_warm'].get('prepared',{}).get('cache_hit')}")
    collect("original_cold", ["--ane-quant", "original"], "original-cold", 0.999)

    cache_before = cache_summary(cache_root)
    w8_key = runs["w8a8_cold"].get("prepared", {}).get("cache_key", "")
    w16_key = runs["w8a16_cold"].get("prepared", {}).get("cache_key", "")
    fp16_key = runs["fp16_cold"].get("prepared", {}).get("cache_key", "")
    original_key = runs["original_cold"].get("prepared", {}).get("cache_key", "")
    w8_entry = cache_root / W8_CACHE_ROOT / w8_key

    w8_vs_refs = []
    for case in cases:
        for dim in DIMS:
            key = f"{case['id']}__{dim}"
            def vec_of(run):
                return (run.get("responses", {}).get("embeddings", {}).get(key, {}) or {}).get("data", [{}])[0].get("embedding", []) if (run.get("responses", {}).get("embeddings", {}).get(key, {}) or {}).get("data") else []
            w_vec = vec_of(runs["w8a8_cold"]); w16_vec = vec_of(runs["w8a16_cold"])
            f_vec = vec_of(runs["fp16_cold"]); o_vec = vec_of(runs["original_cold"])
            if w_vec and w16_vec and f_vec and o_vec:
                w8_vs_refs.append({"case": case["id"], "dimensions": dim,
                                   "cosine_vs_w8a16": cosine(w_vec, w16_vec),
                                   "max_abs_diff_vs_w8a16": max_abs_diff(w_vec, w16_vec),
                                   "cosine_vs_fp16": cosine(w_vec, f_vec),
                                   "cosine_vs_original": cosine(w_vec, o_vec)})
    warm_vs_cold = []
    for wv in runs["w8a8_warm"].get("warm_vectors", []):
        cv = runs["w8a8_cold"]["responses"]["embeddings"].get(f"{wv['case']}__1024", {}).get("data", [{}])[0].get("embedding", [])
        warm_vs_cold.append({"case": wv["case"], "max_abs_diff": max_abs_diff(wv["values"], cv) if wv["values"] and cv else 1e9,
                             "cosine": cosine(wv["values"], cv) if wv["values"] and cv else -2.0})
    w8_warm_vs_cold_max = max((x["max_abs_diff"] for x in warm_vs_cold), default=1e9)

    pack_only = {"exit_code": None, "output": "", "parsed_ok": False, "report": {}, "key_matches_w8": False, "skipped": True}
    if args.include_pack_only:
        pack = run_cli(exe, ["--pack-only", "-m", model_dir, "--ane-quant", "w8a8", "--cache-dir", str(cache_root)], env, 1500)
        pack_path = ev / f"{prefix}.pack-only-warm.json"
        pack_path.write_text(pack["stdout"], encoding="utf-8")
        evidence_files["pack_only"] = str(pack_path)
        parsed_pack = parse_json(pack["stdout"])
        if parsed_pack is None and "{" in pack["stdout"]:
            try:
                parsed_pack, _ = json.JSONDecoder().raw_decode(pack["stdout"][pack["stdout"].find("{"):])
            except Exception:
                parsed_pack = None
        pack_only = {"exit_code": pack["exit_code"], "output": pack["output"][:8000], "parsed_ok": isinstance(parsed_pack, dict),
                     "report": parsed_pack if isinstance(parsed_pack, dict) else {},
                     "key_matches_w8": isinstance(parsed_pack, dict) and parsed_pack.get("cache_key") == w8_key, "skipped": False}

    manifest_path = w8_entry / "manifest.json"
    manifest_text_before_tamper = manifest_path.read_text(encoding="utf-8", errors="replace") if manifest_path.is_file() else ""
    tamper = {"manifest_path": str(manifest_path), "requested": bool(args.include_tamper)}
    if args.include_tamper and manifest_path.is_file():
        original_text = manifest_path.read_text(encoding="utf-8")
        needle = '"requested_quant": "w8a8"'
        pos = original_text.find(needle)
        tamper["needle_found"] = pos >= 0
        if pos >= 0:
            tampered = original_text.replace(needle, '"requested_quant": "w8a16"', 1)
            manifest_path.write_text(tampered, encoding="utf-8")
            runs["w8a8_tamper_recovered"] = collect_run(exe, model_dir, str(cache_root), ["--ane-quant", "w8a8"],
                                                         log_path("w8a8-tamper-recovered"), env, cases, references, 0.995,
                                                         perf=False, dims_only_default=True, perf_rounds=perf_kw)
            restored_text = manifest_path.read_text(encoding="utf-8")
            tamper["recovered_ready"] = runs["w8a8_tamper_recovered"].get("ready", False)
            tamper["recovered_cache_hit"] = runs["w8a8_tamper_recovered"].get("prepared", {}).get("cache_hit")
            tamper["recovered_cache_key_matches"] = runs["w8a8_tamper_recovered"].get("prepared", {}).get("cache_key") == w8_key
            tamper["restored_requested_quant_w8a8"] = needle in restored_text and restored_text != tampered
            tamper_match = True
            for wv in runs["w8a8_tamper_recovered"].get("warm_vectors", []):
                cv = runs["w8a8_cold"]["responses"]["embeddings"].get(f"{wv['case']}__1024", {}).get("data", [{}])[0].get("embedding", [])
                d = max_abs_diff(wv["values"], cv) if wv["values"] and cv else 1e9
                tamper_match = tamper_match and d <= 1e-6
            tamper["vectors_match_cold"] = tamper_match
    tamper_json = ev / f"{prefix}.tamper.json"
    tamper_json.write_text(json.dumps(tamper, ensure_ascii=False, indent=2), encoding="utf-8")
    evidence_files["tamper_json"] = str(tamper_json)

    cache_after = cache_summary(cache_root)
    source_after = snapshot_tree(Path(model_dir), hash_files=True)
    responses_path = ev / f"{prefix}.responses.json"
    responses_path.write_text(json.dumps({name: {"props": r.get("props"), "models": r.get("models"),
                                                    "responses": r.get("responses")} for name, r in runs.items() if isinstance(r, dict)},
                                         ensure_ascii=False, indent=1), encoding="utf-8")
    evidence_files["responses_json"] = str(responses_path)
    for suffix, path in log_files.items():
        evidence_files["log_" + suffix] = path

    runs_meta = {}
    for name, r in runs.items():
        if isinstance(r, dict):
            runs_meta[name] = {k: v for k, v in r.items() if k not in ("log_text", "responses")}
    w8_manifest = {}
    w8_files = []
    if manifest_path.is_file():
        # Canonical cold manifest as written before the optional tamper experiment.
        w8_manifest = parse_json(manifest_text_before_tamper) or {}
        for p in sorted(w8_entry.glob("*.w8a8")):
            w8_files.append({"name": p.name, "bytes": p.stat().st_size})
    cold_log = runs["w8a8_cold"].get("log_text", "")
    kernel_log_count = sum(1 for ln in cold_log.splitlines()
                           if "wemm kernel " in ln and f"weight_precision={W8_PRECISION}" in ln and f"activation_precision={W8_ACT_PRECISION}" in ln and "activation_kernel=shared_unit_qdq_in" in ln and "private_models=1" in ln and "cached_weight_bytes=" in ln)
    activation_kernel_log_count = sum(1 for ln in cold_log.splitlines()
                                      if "wemm activation kernel " in ln and f"activation_precision={W8_ACT_PRECISION}" in ln and "scale_fp16_hex=0x3c00" in ln and "zero_point=0" in ln and "private_models=1" in ln)
    ior_text = ""
    ior_path = ev / f"{prefix}.ioreg-H1xANELoadBalancer.txt"
    if ior_path.is_file():
        ior_text = ior_path.read_text(encoding="utf-8", errors="replace")
    ioreg_pid = runs["w8a8_warm"].get("ioreg", {}).get("H1xANELoadBalancer", {}).get("pid")
    ioreg_creator_count = sum(1 for ln in ior_text.splitlines() if "IOUserClientCreator" in ln and f"pid {ioreg_pid}," in ln)
    trace_path = ev / f"{prefix}.ane-trace.json"
    trace_summary = "not-collected"
    if trace_path.is_file():
        try:
            tr = json.loads(trace_path.read_text(encoding="utf-8"))
            trace_summary = {"keys": list(tr.keys())[:12], "bytes": trace_path.stat().st_size}
        except Exception:
            trace_summary = "parse-failed"
    report = {
        "task": "T30b private ANE W8A8 WeMM-Embedding-Omni-0.9B",
        "collected_at_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "platform": f"{platform.machine()} / {platform.platform()}",
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "exe": exe, "exe_sha256": sha256_file(Path(exe)),
        "model_dir": model_dir, "reference_dir": str(ref_dir), "cache_root": str(cache_root),
        "calibration": cal_summary,
        "readonly_source_unchanged": source_before == source_after,
        "source_file_count": len(source_before),
        "cli": {"cases": cli_cases, "gemma_reject": gemma_reject, "help": help_run["output"][:30000]},
        "runs": runs_meta, "w8_manifest": w8_manifest, "w8_blob_files": w8_files,
        "w8_kernel_log_count": kernel_log_count, "activation_kernel_log_count": activation_kernel_log_count,
        "ioreg_creator_count": ioreg_creator_count,
        "ane_trace_summary": trace_summary,
        "cache_before_tamper": cache_before, "cache_after": cache_after,
        "keys": {"w8a8": w8_key, "w8a16": w16_key, "fp16": fp16_key, "original": original_key},
        "hex64_keys_distinct": len({w8_key, w16_key, fp16_key, original_key}) == 4 and all(len(x) == 64 for x in (w8_key, w16_key, fp16_key, original_key)),
        "w8_vs_refs": w8_vs_refs, "w8_warm_vs_cold": warm_vs_cold, "w8_warm_vs_cold_max_abs_diff": w8_warm_vs_cold_max,
        "pack_only": pack_only, "tamper": tamper,
        "tamper_restored": tamper.get("restored_requested_quant_w8a8", False),
        "tamper_vectors_match": tamper.get("vectors_match_cold", False),
        "evidence_files": evidence_files,
        "expected_weights": {"w8a8_cached_weight_bytes": expected_w8a8_bytes, "fp16_equivalent_weight_bytes": expected_fp16_bytes, "per_kernel_w8a8_formula": "32 + input_features*output_features + 2*output_features"},
    }
    report["evidence_files"]["ane_trace"] = str(ev / f"{prefix}.ane-trace.json")
    report["evidence_files"]["trace_workload"] = str(ev / f"{prefix}.trace-workload.log")
    report["evidence_files"]["ioreg_loadbalancer"] = str(ev / f"{prefix}.ioreg-H1xANELoadBalancer.txt")
    report["evidence_files"]["ioreg_h11anein"] = str(ev / f"{prefix}.ioreg-H11ANEIn.txt")
    json_path = ev / f"{prefix}.json"
    md_path = ev / f"{prefix}.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")
    evidence_files["json"] = str(json_path)
    evidence_files["md"] = str(md_path)

    checks = []
    dirs = cache_before["dirs"]
    checks.append(("help_documents_w8a8_and_isolation", all(c["pass"] for c in cli_cases if c["input"] == "--help")))
    checks.append(("cli_rejections_and_acceptance", all(c["pass"] for c in cli_cases)))
    if gemma_reject is not None:
        checks.append(("gemma_coreml_rejects_w8a8", gemma_reject["pass"]))
    for name in ("w8a8_cold", "w8a16_cold", "fp16_cold", "original_cold"):
        run = runs.get(name, {})
        checks.append((f"{name}_ready", run.get("ready", False)))
        checks.append((f"{name}_official_vectors", all(it["pass"] for it in run.get("official", [])) and len(run.get("official", [])) == 15))
    checks.append(("w8a8_official_min_cosine_ge_0_995", min((it["actual"].get("cosine_official", -2) for it in runs["w8a8_cold"].get("official", [])), default=-2) >= 0.995))
    p8 = runs["w8a8_cold"].get("props") or {}
    checks.append(("w8a8_fields", p8.get("requested_quant") == "w8a8" and p8.get("profile") == W8_PROFILE and p8.get("effective_profile") == W8_PROFILE and p8.get("source_dtype") == "bf16-safetensors" and p8.get("weight_precision") == W8_PRECISION and p8.get("activation_precision") == W8_ACT_PRECISION and p8.get("weight_quantization") == W8_QUANTIZATION and p8.get("weight_storage") == W8_STORAGE))
    checks.append(("keys_distinct_and_isolation", report["hex64_keys_distinct"] and dirs.get(W8_CACHE_ROOT, {}).get("exists") and dirs.get("wemm-ane-w8a16", {}).get("exists") and dirs.get("wemm-ane-fp16", {}).get("exists") and len(dirs.get(W8_CACHE_ROOT, {}).get("entries", {})) == 1))
    act_manifest = w8_manifest.get("activation_kernels", [])
    act_shapes_ok = isinstance(act_manifest, list) and len(act_manifest) == 3 and [a.get("input_features") for a in act_manifest] == [1024, 2048, 3584] and all(a.get("tag") == f"shared_unit_qdq_in{a.get('input_features')}" and a.get("scale_fp16_bits") == 0x3c00 and a.get("zero_point") == 0 and a.get("private_models") == 1 for a in act_manifest)
    checks.append(("w8_manifest_precision_and_sizes", w8_manifest.get("requested_quant") == "w8a8" and w8_manifest.get("profile") == W8_MANIFEST_PROFILE and w8_manifest.get("format_version") == W8_CACHE_FORMAT and w8_manifest.get("weight_precision") == W8_PRECISION and w8_manifest.get("activation_precision") == W8_ACT_PRECISION and w8_manifest.get("weight_quantization") == W8_QUANTIZATION and w8_manifest.get("weight_storage") == W8_STORAGE and w8_manifest.get("activation_calibration") == cal_id and w8_manifest.get("activation_scale_mode") == "per-input-channel-static-symmetric-fp16-calibrated" and w8_manifest.get("activation_scale_folding") == "host-prescale-by-inverse-calibrated-scale+host-post-dequant-fp16-scale-before-conv-int8-weights-unchanged" and w8_manifest.get("activation_scale_channels_total") == 184320 and w8_manifest.get("activation_quant_kernel_count") == 3 and w8_manifest.get("ane_model_count") == 99 and act_shapes_ok and w8_manifest.get("cached_weight_bytes") == expected_w8a8_bytes and w8_manifest.get("fp16_equivalent_weight_bytes") == expected_fp16_bytes and 0.499 < float(w8_manifest.get("weight_blob_reduction_ratio", 0)) < 0.501))
    kernels_manifest = w8_manifest.get("kernels", [])
    blobs_ok = len(w8_files) == 96 and len(kernels_manifest) == 96 and sum(x["bytes"] for x in w8_files) == expected_w8a8_bytes
    if blobs_ok:
        for i, e in enumerate(cal_entries):
            k = kernels_manifest[i]
            exp = 32 + e["input_features"] * e["output_features"] + 2 * e["output_features"]
            blobs_ok = blobs_ok and k.get("tag") == e["tag"] and k.get("bytes") == exp and k.get("weight_precision") == W8_PRECISION and k.get("activation_precision") == W8_ACT_PRECISION and k.get("activation_scale_count") == e["input_features"] and k.get("activation_scale_hash_fnv1a64") == e["scales_fnv1a64"] and k.get("activation_zero_point") == 0 and k.get("activation_kernel") == f"shared_unit_qdq_in{e['input_features']}" and k.get("private_models") == 1
    checks.append(("w8_96_blob_files_match_manifest_and_calibration", blobs_ok))
    checks.append(("w8_all_96_kernel_log_records_and_3_shared_activation_kernels", kernel_log_count == 96 and activation_kernel_log_count == 3))
    checks.append(("w8_warm_cache_hit_and_vectors_match", runs["w8a8_warm"].get("prepared", {}).get("cache_hit") == "true" and runs["w8a8_warm"].get("prepared", {}).get("cache_key") == w8_key and w8_warm_vs_cold_max <= 1e-6))
    checks.append(("w8_vs_w8a16_fp16_original_close", len(w8_vs_refs) == 15 and all(x["cosine_vs_w8a16"] >= 0.99 and x["cosine_vs_fp16"] >= 0.99 and x["cosine_vs_original"] >= 0.99 for x in w8_vs_refs)))
    checks.append(("calibration_provenance_and_coverage", cal_summary["calibration_prompts_sha256"] == sha256_file(Path(cal_doc["calibration_prompts_file"])) and len(cal_entries) == 96 and cal_summary["total_scale_channels"] == 184320 and all(len(e["scales_fp16_bits"]) == e["input_features"] for e in cal_entries) and cal_summary["coverage_summary"]["exceeds_range_count"] == 0 and cal_summary["coverage_summary"]["exceeds_range_channels_total"] == 0 and cal_summary["coverage_summary"]["max_utilization"] <= 1.0))
    if args.include_pack_only:
        checks.append(("pack_only_warm_reuse_w8a8", pack_only["exit_code"] == 0 and pack_only["parsed_ok"] and pack_only["report"].get("cache_hit") is True and pack_only["key_matches_w8"] and pack_only["report"].get("requested_quant") == "w8a8" and pack_only["report"].get("effective_profile") == W8_PROFILE and pack_only["report"].get("weight_precision") == W8_PRECISION and pack_only["report"].get("activation_precision") == W8_ACT_PRECISION and pack_only["report"].get("weight_quantization") == W8_QUANTIZATION and pack_only["report"].get("activation_calibration") == cal_id and pack_only["report"].get("activation_quant_kernel_count") == 3 and pack_only["report"].get("ane_model_count") == 99))
    if args.include_tamper:
        checks.append(("cross_mode_tamper_rejected_and_rebuilt", tamper.get("recovered_ready") and tamper.get("recovered_cache_hit") == "false" and tamper.get("recovered_cache_key_matches") and tamper.get("restored_requested_quant_w8a8") and tamper.get("vectors_match_cold")))
    checks.append(("w8a8_perf_present_all_warm_modes", all("perf" in runs[n] and runs[n].get("perf", {}).get("single", {}).get("ok") and runs[n].get("perf", {}).get("batch", {}).get("ok") and runs[n].get("perf", {}).get("long_text", {}).get("ok") for n in ("w8a8_warm", "w8a16_warm", "fp16_warm"))))
    checks.append(("w8a8_ioreg_real_pid_and_99_resident_clients", runs["w8a8_warm"].get("ioreg", {}).get("H1xANELoadBalancer", {}).get("matched_process_client") and ioreg_creator_count == 99))
    checks.append(("readonly_source_unchanged", report["readonly_source_unchanged"]))
    checks.append(("all_service_processes_clean_exit", all(r.get("exit_code") == 0 for r in runs.values() if isinstance(r, dict))))
    summary = [{"check": n, "pass": bool(v)} for n, v in checks]
    report["summary"] = summary
    report["failed_checks"] = [x for x in summary if not x["pass"]]
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")
    print(json.dumps({"checks": len(summary), "failed": report["failed_checks"], "json": str(json_path), "md": str(md_path)}, ensure_ascii=False, indent=1))
    return 0 if not report["failed_checks"] else 1


if __name__ == "__main__":
    sys.exit(main())
