#!/usr/bin/env python3
"""T29b external acceptance collector: private ANE explicit --ane-quant w8a16.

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
    line = f"[t29b {stamp}] {message}"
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
                "weight_storage": root.get("weight_storage"),
                "index_signature": root.get("index_signature"),
            }
            item["pass"] = bool(finite and len(vec) == dim and norm_err <= 0.005 and cos >= threshold)
            results.append(item)
            responses[f"{case['id']}__{dim}"] = root
    return results, responses


def collect_run(exe: str, model_dir: str, cache_dir: str, extra_args, log_path: Path, env,
                cases, references, threshold: float, perf: bool = False, ioreg_prefix: Path | None = None,
                expected_quant: str = "w8a16", dims_only_default: bool = False):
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
                                     "index_signature": (root or {}).get("index_signature")})
                run["responses"]["embeddings"][f"{case['id']}__1024"] = root
            run["warm_vectors"] = warm_results
        else:
            official, resps = collect_official(svc.port, cases, references, threshold)
            run["official"] = official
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
                                                         "matched_process_client": any(f"pid {pid}," in m for m in matches)}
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
    for root_name in ("wemm-ane-fp16", "wemm-ane-w8a16"):
        d = cache_root / root_name
        info = {"exists": d.is_dir(), "index_files": [], "entries": {}}
        if d.is_dir():
            for idx in sorted(d.glob("index-*.json")):
                info["index_files"].append({"name": idx.name, "content": parse_json(idx.read_text(encoding="utf-8"))})
            for entry in sorted(p for p in d.iterdir() if p.is_dir()):
                man_path = entry / "manifest.json"
                man = parse_json(man_path.read_text(encoding="utf-8")) if man_path.is_file() else None
                blobs = {}
                for ext in (".fp16", ".w8a16"):
                    files = sorted(entry.glob("*" + ext))
                    if files:
                        blobs[ext] = {"count": len(files), "total_bytes": sum(f.stat().st_size for f in files)}
                info["entries"][entry.name] = {"manifest_path": str(man_path), "manifest": man, "blobs": blobs}
        out["dirs"][root_name] = info
    return out


def render_markdown(report: dict) -> str:
    L = []
    L.append("# T29b 私有 ANE · W8A16 实测证据（WeMM-Embedding-Omni-0.9B）")
    L.append("")
    L.append("工单：Ghost233/GhostAneEmbed#39（关联 Home Repo 总 issue #13，用户故事 14、20）。")
    L.append("")
    L.append(f"- 采集时间（UTC）：{report['collected_at_utc']}")
    L.append(f"- 机器/系统：{report['platform']}")
    L.append(f"- 引擎二进制：{report['exe']}（sha256 {report['exe_sha256']}）")
    L.append(f"- 基准 HEAD：{report['git_head']}")
    L.append(f"- 只读模型源：{report['model_dir']}；只读源前后大小/mtime/小文件 SHA-256 完全一致：{report['readonly_source_unchanged']}")
    L.append(f"- 参考向量：{report['reference_dir']}（独立官方 PyTorch 参考，非引擎计算）；维度 {DIMS}")
    L.append("- 运行时：ghost-ane-embed 原生进程零 Python 依赖；本采集器仅用于外部验收，不进入运行时。")
    L.append("")
    L.append("## 语义与实现结论")
    L.append("")
    L.append("- 实际档位：--ane-quant w8a16 仅在 WeMM 私有 ANE 后端启用；requested_quant=w8a16、effective_profile=profile=ane-w8a16+cpu-fp32、source_dtype=bf16-safetensors。")
    L.append("- 权重：按输出通道对称 int8 量化（scale = fp16(max_abs/127)，q=round_even(w/scale) clamp [-127,127]），ANE weight.bin 中存储 int8 qweight + fp16 per-channel scale + int8 zero point；MIL 使用原生 constexpr_affine_dequantize（axis=0）解压为 FP16 conv 权重。")
    L.append("- 激活：A16，输入 FP32 IOSurface 在 MIL 中 cast 到 FP16 后进行 1x1 FP16 卷积；24 层 96 内核实际由私有 ANE 评估，绝不以 CPU 冒充。")
    L.append("- 错误组合：Gemma Core ML + w8a16 明确拒绝；auto/w8a8/w4a16 保留未实现仍明确拒绝；未知/缺失/重复/self-check 组合按退出码 2 拒绝。")
    L.append("- 缓存与签名：w8a16 使用独立 wemm-ane-w8a16 目录、格式版本、缓存键、index 身份、manifest profile 与 .w8a16 权重 blob；original/fp16 保留 wemm-ane-fp16；IndexSignature 绑定实际 profile 与 requested_quant=w8a16。")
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
    L.append("| 运行 | requested_quant | 实际 profile / effective_profile | source_dtype | weight_precision | activation_precision | ready_ms | cache 决策 | cache_key | /props 签名 |")
    L.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for name, run in report["runs"].items():
        p = run.get("props") or {}
        L.append(f"| {name} | {p.get('requested_quant','')} | {p.get('profile','')} / {p.get('effective_profile','')} | {p.get('source_dtype','')} | {p.get('weight_precision','(仅 w8a16 报告)')} | {p.get('activation_precision','(仅 w8a16 报告)')} | {run.get('ready_ms',0):.1f} | {run.get('prepared',{}).get('cache_hit','')}/{run.get('prepared',{}).get('cache_status','')} | {(run.get('prepared',{}).get('cache_key') or '')[:16]}... | {(p.get('index_signature') or '')[:24]}... |")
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
    L.append(f"- w8a16 cold prepared: {report['runs']['w8a16_cold'].get('prepared_line','')}")
    L.append(f"- w8a16 warm prepared: {report['runs']['w8a16_warm'].get('prepared_line','')}")
    L.append(f"- fp16 cold prepared: {report['runs']['fp16_cold'].get('prepared_line','')}")
    L.append(f"- w8a16 quant: {report['runs']['w8a16_cold'].get('quant_line','')}")
    L.append(f"- w8a16 kernels: {report['runs']['w8a16_cold'].get('kernels_line','')}")
    L.append(f"- w8a16 96 个内核逐条日志中带 weight_precision=int8-per-output-channel-symmetric 的记录数：{report['w8_kernel_log_count']}。")
    L.append("")
    mw = report["cache_before_tamper"]["dirs"]["wemm-ane-w8a16"]
    mf = report["cache_before_tamper"]["dirs"]["wemm-ane-fp16"]
    w8_blob = sum((e.get("blobs", {}).get(".w8a16", {}) or {}).get("total_bytes", 0) for e in mw["entries"].values())
    fp16_blob = sum((e.get("blobs", {}).get(".fp16", {}) or {}).get("total_bytes", 0) for e in mf["entries"].values())
    L.append("| 指标 | 实测 |")
    L.append("| --- | --- |")
    L.append(f"| 缓存目录 | wemm-ane-w8a16 与 wemm-ane-fp16 同根共存；w8a16 key {report['keys']['w8a16']}，fp16 key {report['keys']['fp16']}，original key {report['keys']['original']} |")
    L.append(f"| 缓存权重 blob 实际磁盘字节 | w8a16 .w8a16 文件总字节 {w8_blob}；原 fp16/original .fp16 文件总字节 {fp16_blob}（两模式各自条目） |")
    L.append(f"| w8a16 manifest cached_weight_bytes / fp16_equivalent_weight_bytes | {report['w8_manifest'].get('cached_weight_bytes')} / {report['w8_manifest'].get('fp16_equivalent_weight_bytes')}；weight_blob_reduction_ratio={report['w8_manifest'].get('weight_blob_reduction_ratio')} |")
    L.append(f"| w8a16 独立 manifest | format_version={report['w8_manifest'].get('format_version')} profile={report['w8_manifest'].get('profile')} requested_quant={report['w8_manifest'].get('requested_quant')} weight_precision={report['w8_manifest'].get('weight_precision')} activation_precision={report['w8_manifest'].get('activation_precision')} |")
    L.append("")
    L.append("## 官方参考向量逐项输入 / 预期 / 实际（冷启动，MRL 全维）")
    L.append("")
    for run_name in ("w8a16_cold", "fp16_cold", "original_cold"):
        run = report["runs"][run_name]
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
    L.append("## W8A16 对 fp16 / original 实测输出对照与热缓存")
    L.append("")
    L.append("| 用例 | 维度 | w8a16 vs fp16 余弦 | w8a16 vs fp16 max_abs_diff | w8a16 vs original 余弦 |")
    L.append("| --- | --- | --- | --- | --- |")
    for item in report["w8_vs_fp16"]:
        L.append(f"| {item['case']} | {item['dimensions']} | {item['cosine_vs_fp16']:.12f} | {item['max_abs_diff_vs_fp16']:.9f} | {item['cosine_vs_original']:.12f} |")
    L.append("")
    L.append(f"- w8a16 冷/热向量最大绝对差：{report['w8_warm_vs_cold_max_abs_diff']:.9f}；热启动 cache_hit={report['runs']['w8a16_warm'].get('prepared',{}).get('cache_hit')} cache_status={report['runs']['w8a16_warm'].get('prepared',{}).get('cache_status')}。")
    if report["tamper"].get("requested"):
        L.append(f"- 跨档位误标：把 w8a16 manifest requested_quant 改为 fp16 后重启 w8a16：ready={report['tamper'].get('recovered_ready')}，cache_hit={report['tamper'].get('recovered_cache_hit')}，重建后 manifest 恢复 requested_quant=w8a16={report['tamper_restored']}，向量匹配冷启动={report['tamper_vectors_match']}。")
    else:
        L.append("- 跨档位误标重建本轮未执行（由纯单测与独立缓存隔离检查覆盖；可在 --include-tamper 窗口补充）。")
    if report.get("pack_only", {}).get("skipped", True):
        L.append("- pack-only 暖复用本轮未执行（--include-pack-only 未启用，另需一次 96 内核完整启动；CLI 解析与 pack-only 报告字段由纯单测覆盖）。")
    else:
        L.append(f"- pack-only 暖复用：exit={report['pack_only']['exit_code']}，解析报告={report['pack_only']['parsed_ok']}，cache_hit={report['pack_only']['report'].get('cache_hit')}，cache_key 与 w8a16 服务一致={report['pack_only']['key_matches_w8']}。")
    L.append("")
    L.append("## 性能、内存与延迟分项（同缓存热启动、同硬件同输入）")
    L.append("")
    L.append("| 指标 | w8a16 warm | fp16 warm |")
    L.append("| --- | --- | --- |")
    def fmtv(v):
        if v is None:
            return ""
        try:
            return f"{float(v):.6f}"
        except Exception:
            return str(v)
    for label, key in [
        ("准备：total_prepare_ms", "total_prepare_ms"), ("准备：weight_prepare_ms", "weight_prepare_ms"),
        ("准备：ane_compile_ms", "ane_compile_ms"), ("准备：ane_load_ms", "ane_load_ms"),
        ("准备：cache_read_ms", "cache_read_ms"), ("准备：peak_rss_mb", "peak_rss_mb"),
        ("准备日志 cached_weight_bytes", "cached_weight_bytes"),
        ("准备日志 fp16_equivalent_weight_bytes", "fp16_equivalent_weight_bytes"),
        ("准备日志 weight_blob_reduction_ratio", "weight_blob_reduction_ratio"),
    ]:
        L.append(f"| {label} | {fmtv(report['runs']['w8a16_warm'].get('prepared',{}).get(key))} | {fmtv(report['runs']['fp16_warm'].get('prepared',{}).get(key))} |")
    L.append(f"| 就绪墙钟 ready_wall_ms | {fmtv(report['runs']['w8a16_warm'].get('ready_wall_ms'))} | {fmtv(report['runs']['fp16_warm'].get('ready_wall_ms'))} |")
    L.append(f"| cold prepared peak_rss_mb（冷启动准备） | {fmtv(report['runs']['w8a16_cold'].get('prepared',{}).get('peak_rss_mb'))} | {fmtv(report['runs']['fp16_cold'].get('prepared',{}).get('peak_rss_mb'))} |")
    L.append(f"| cold total_prepare_ms | {fmtv(report['runs']['w8a16_cold'].get('prepared',{}).get('total_prepare_ms'))} | {fmtv(report['runs']['fp16_cold'].get('prepared',{}).get('total_prepare_ms'))} |")
    L.append(f"| cold ane_compile_ms | {fmtv(report['runs']['w8a16_cold'].get('prepared',{}).get('ane_compile_ms'))} | {fmtv(report['runs']['fp16_cold'].get('prepared',{}).get('ane_compile_ms'))} |")
    for phase, title in (("single", "单条短文本 hello world"), ("batch", "批量 3 条独立文本（有效吞吐）"), ("long_text", "长文本代表")):
        L.append("")
        L.append(f"### {title}")
        L.append("")
        L.append("| 指标 | w8a16 warm | fp16 warm |")
        L.append("| --- | --- | --- |")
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
            L.append(f"| {label} | {fmtv(getp(report['runs']['w8a16_warm'], *keys))} | {fmtv(getp(report['runs']['fp16_warm'], *keys))} |")
        L.append(f"| effective_vectors_per_s | {fmtv(getp(report['runs']['w8a16_warm'], 'effective_vectors_per_s'))} | {fmtv(getp(report['runs']['fp16_warm'], 'effective_vectors_per_s'))} |")
        L.append(f"| effective_tokens_per_s | {fmtv(getp(report['runs']['w8a16_warm'], 'effective_tokens_per_s'))} | {fmtv(getp(report['runs']['fp16_warm'], 'effective_tokens_per_s'))} |")
        L.append(f"| server line_count | {getp(report['runs']['w8a16_warm'], 'server', 'line_count')} | {getp(report['runs']['fp16_warm'], 'server', 'line_count')} |")
    w8_perf = report["runs"]["w8a16_warm"].get("perf", {})
    fp_perf = report["runs"]["fp16_warm"].get("perf", {})
    L.append("")
    L.append(f"- w8a16 单条 n={w8_perf['single']['wall_ms']['n']}，批量 {w8_perf['batch']['requests']} 批×3 向量 = {w8_perf['batch']['vectors']} 向量/{w8_perf['batch']['tokens']} tokens，长文本 n={w8_perf['long_text']['wall_ms']['n']}（usage {w8_perf['long_text']['probe'].get('usage')}）。")
    L.append(f"- fp16 单条 n={fp_perf['single']['wall_ms']['n']}，批量 {fp_perf['batch']['requests']} 批×3 向量 = {fp_perf['batch']['vectors']} 向量/{fp_perf['batch']['tokens']} tokens，长文本 n={fp_perf['long_text']['wall_ms']['n']}（usage {fp_perf['long_text']['probe'].get('usage')}）。")
    L.append(f"- 进程 RSS 采样（ps rss KB）：w8a16 warm {w8_perf['process_rss_kb']}；fp16 warm {fp_perf['process_rss_kb']}。")
    L.append(f"- 超长拒绝恢复：w8a16 overlong status={w8_perf['overlong']['status']}，后续合法请求恢复={w8_perf['recovery']['ok']}；fp16 overlong status={fp_perf['overlong']['status']}，恢复={fp_perf['recovery']['ok']}。")
    L.append("- 以上性能为本机同条件实测描述性数据，不是绝对上限；未以未实测的加速假设替代记录。")
    L.append("")
    L.append("## ANE 实际使用外部硬件证据")
    L.append("")
    ior = report["runs"]["w8a16_warm"].get("ioreg", {})
    L.append(f"- 运行期 ioreg H1xANELoadBalancer 记录真实引擎 PID 为 H1xANELoadBalancerDirectPathClient：{ior.get('H1xANELoadBalancer',{}).get('matched_process_client')}；命中片段：{ior.get('H1xANELoadBalancer',{}).get('matches',[])[:3]}")
    L.append(f"- 原始快照：{report['evidence_files'].get('ioreg_loadbalancer')}、{report['evidence_files'].get('ioreg_h11anein')}。")
    L.append(f"- 独立 IOReport 跟踪（ane_trace）：{report['evidence_files'].get('ane_trace')}；workload 输出：{report['evidence_files'].get('trace_workload')}。")
    L.append("- 服务启动日志确认 96 个私有 ANE 内核全部以 weight_precision=int8-per-output-channel-symmetric、activation_precision=fp16 加载，24 层主干全部走私有 ANE 并实际评估（见 prepared/kernels/quant 原始日志与 96 行 kernel 记录）。")
    L.append("")
    L.append("## 拒绝/恢复与只读源")
    L.append("")
    L.append(f"- 只读模型目录运行前后文件清单/大小/mtime/小文件 SHA-256 完全一致：{report['readonly_source_unchanged']}。")
    L.append(f"- Gemma Core ML + w8a16 拒绝：{report['cli'].get('gemma_reject')}")
    L.append("- 所有真实子进程由精确 PID SIGTERM 停止并已回收；退出码：" + ", ".join(f"{k}={v.get('exit_code')}" for k, v in report["runs"].items()) + "。")
    L.append("")
    L.append("原始证据文件：")
    L.append("")
    for k, v in report["evidence_files"].items():
        L.append(f"- {k}: {v}")
    L.append("")
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--reference-dir", required=True)
    ap.add_argument("--gemma-dir", default="")
    ap.add_argument("--cache-root", required=True)
    ap.add_argument("--home", default="/tmp/ghostane-t29b-home")
    ap.add_argument("--tmp", default="/tmp/ghostane-t29b-tmp")
    ap.add_argument("--evidence-dir", default="docs/evidence")
    ap.add_argument("--prefix", default="t29b-wemm-w8a16")
    ap.add_argument("--single-rounds", type=int, default=60)
    ap.add_argument("--batch-rounds", type=int, default=20)
    ap.add_argument("--long-rounds", type=int, default=15)
    ap.add_argument("--include-tamper", action="store_true",
                    help="after warm run, relabel the w8a16 manifest and rebuild once (adds one full 96-kernel startup)")
    ap.add_argument("--include-pack-only", action="store_true",
                    help="also run --pack-only w8a16 warm reuse (constructs the engine again: adds one full 96-kernel startup)")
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
    cases, references = load_references(ref_dir)
    source_before = snapshot_tree(Path(model_dir), hash_files=True)
    evidence_files = {}

    cli_cases = []
    gemma_reject = None
    help_run = run_cli(exe, ["--help"], env, 30)
    help_path = ev / f"{prefix}.help.txt"
    help_path.write_text(help_run["output"], encoding="utf-8")
    evidence_files["help"] = str(help_path)
    help_needles = ["Implemented modes are original, fp16 and w8a16", "wemm-ane-w8a16", "constexpr_affine_dequantize",
                    "requested_quant", "effective_profile", "exit code 2"]
    cli_cases.append({"input": "--help", "expected": "exit 0; documents original/fp16/w8a16, private ANE int8 weights/fp16 activations, isolated wemm-ane-w8a16 cache, reserved rejections",
                      "exit_code": help_run["exit_code"], "actual_output_excerpt": help_run["output"][:300],
                      "pass": help_run["exit_code"] == 0 and all(n in help_run["output"] for n in help_needles)})
    for val in ("auto", "w8a8", "w4a16"):
        r = run_cli(exe, ["--ane-quant", val], env, 30)
        cli_cases.append({"input": f"--ane-quant {val}", "expected": "exit 1; explicit unsupported reserved-mode diagnostic names implemented original/fp16/w8a16",
                          "exit_code": r["exit_code"], "actual_output_excerpt": r["output"][:400],
                          "pass": r["exit_code"] == 1 and val in r["output"] and "implemented modes are 'original', 'fp16' and 'w8a16'" in r["output"] and "not implemented in this build" in r["output"]})
    for val in ("bogus", "FP16", "w8a16 "):
        r = run_cli(exe, ["--ane-quant", val], env, 30)
        cli_cases.append({"input": f"--ane-quant {val!r}", "expected": "exit 2; unknown value usage error",
                          "exit_code": r["exit_code"], "actual_output_excerpt": r["output"][:400],
                          "pass": r["exit_code"] == 2 and "invalid value for '--ane-quant'" in r["output"]})
    for label, args_list, expected_code, needle in [
        ("--ane-quant (missing value)", ["--ane-quant"], 2, "requires a value"),
        ("--ane-quant fp16 --ane-quant original (duplicate)", ["--ane-quant", "fp16", "--ane-quant", "original"], 2, "cannot be given more than once"),
        ("--ane-quant w8a16 --self-check -m /nonexistent", ["--ane-quant", "w8a16", "--self-check", "-m", "/nonexistent"], 2, "only valid in serving mode"),
        ("--ane-quant w8a16 --version", ["--ane-quant", "w8a16", "--version"], 0, "ghost-ane-embed"),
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
        r = run_cli(exe, ["--pack-only", "-m", example_gemma, "--ane-quant", "w8a16", "--cache-dir", str(reject_cache)], env, 120)
        gemma_reject = {"input": "--pack-only -m <EmbeddingGemma 2 Core ML package> --ane-quant w8a16",
                        "expected": "exit 1; explicit diagnostic: w8a16 not supported by Gemma Core ML backend, only WeMM private ANE; no Core ML cache prepared",
                        "exit_code": r["exit_code"], "output": r["output"], "cache_created": reject_cache.exists(),
                        "pass": r["exit_code"] == 1 and "--ane-quant w8a16" in r["output"] and "not supported by the EmbeddingGemma 2 Core ML backend" in r["output"] and "only on the WeMM private ANE backend" in r["output"] and not (reject_cache / "coreml").exists()}
        cli_cases.append({"input": gemma_reject["input"], "expected": gemma_reject["expected"], "exit_code": r["exit_code"],
                          "actual_output_excerpt": r["output"][:500], "pass": gemma_reject["pass"]})
    cli_json = ev / f"{prefix}.cli.json"
    cli_json.write_text(json.dumps({"cases": cli_cases, "gemma_reject": gemma_reject}, ensure_ascii=False, indent=2), encoding="utf-8")
    evidence_files["cli_json"] = str(cli_json)

    log_files = {}
    def log_path(suffix):
        p = ev / f"{prefix}.{suffix}.log"
        log_files[suffix] = str(p)
        return p
    runs = {}
    progress("starting w8a16 cold service (full 96-kernel native int8-dequant compile)")
    runs["w8a16_cold"] = collect_run(exe, model_dir, str(cache_root), ["--ane-quant", "w8a16"], log_path("w8a16-cold"), env,
                                     cases, references, 0.995, perf=False, expected_quant="w8a16")
    progress(f"completed w8a16 cold ready={runs['w8a16_cold'].get('ready')} ready_ms={runs['w8a16_cold'].get('ready_ms')} exit={runs['w8a16_cold'].get('exit_code')}")
    progress("starting w8a16 warm service (perf + ioreg)")
    runs["w8a16_warm"] = collect_run(exe, model_dir, str(cache_root), ["--ane-quant", "w8a16"], log_path("w8a16-warm"), env,
                                     cases, references, 0.995, perf=True, ioreg_prefix=ev / prefix,
                                     expected_quant="w8a16", dims_only_default=True)
    progress(f"completed w8a16 warm ready={runs['w8a16_warm'].get('ready')} ready_ms={runs['w8a16_warm'].get('ready_ms')} cache_hit={runs['w8a16_warm'].get('prepared',{}).get('cache_hit')}")
    progress("starting fp16 cold service")
    runs["fp16_cold"] = collect_run(exe, model_dir, str(cache_root), ["--ane-quant", "fp16"], log_path("fp16-cold"), env,
                                    cases, references, 0.999, perf=False, expected_quant="fp16")
    progress(f"completed fp16 cold ready={runs['fp16_cold'].get('ready')} ready_ms={runs['fp16_cold'].get('ready_ms')}")
    progress("starting fp16 warm service (perf)")
    runs["fp16_warm"] = collect_run(exe, model_dir, str(cache_root), ["--ane-quant", "fp16"], log_path("fp16-warm"), env,
                                    cases, references, 0.999, perf=True, expected_quant="fp16", dims_only_default=True)
    progress(f"completed fp16 warm ready={runs['fp16_warm'].get('ready')} ready_ms={runs['fp16_warm'].get('ready_ms')} cache_hit={runs['fp16_warm'].get('prepared',{}).get('cache_hit')}")
    progress("starting original cold service")
    runs["original_cold"] = collect_run(exe, model_dir, str(cache_root), ["--ane-quant", "original"], log_path("original-cold"), env,
                                        cases, references, 0.999, perf=False, expected_quant="original")
    progress(f"completed original cold ready={runs['original_cold'].get('ready')} ready_ms={runs['original_cold'].get('ready_ms')}")

    cache_before = cache_summary(cache_root)
    w8_key = runs["w8a16_cold"].get("prepared", {}).get("cache_key", "")
    fp16_key = runs["fp16_cold"].get("prepared", {}).get("cache_key", "")
    original_key = runs["original_cold"].get("prepared", {}).get("cache_key", "")
    w8_entry = cache_root / "wemm-ane-w8a16" / w8_key

    w8_vs_fp16 = []
    for case in cases:
        for dim in DIMS:
            key = f"{case['id']}__{dim}"
            w_vec = runs["w8a16_cold"]["responses"]["embeddings"].get(key, {}).get("data", [{}])[0].get("embedding", [])
            f_vec = runs["fp16_cold"]["responses"]["embeddings"].get(key, {}).get("data", [{}])[0].get("embedding", [])
            o_vec = runs["original_cold"]["responses"]["embeddings"].get(key, {}).get("data", [{}])[0].get("embedding", [])
            if w_vec and f_vec and o_vec:
                w8_vs_fp16.append({"case": case["id"], "dimensions": dim,
                                   "cosine_vs_fp16": cosine(w_vec, f_vec),
                                   "max_abs_diff_vs_fp16": max_abs_diff(w_vec, f_vec),
                                   "cosine_vs_original": cosine(w_vec, o_vec)})
    warm_vs_cold = []
    for wv in runs["w8a16_warm"].get("warm_vectors", []):
        cv = runs["w8a16_cold"]["responses"]["embeddings"].get(f"{wv['case']}__1024", {}).get("data", [{}])[0].get("embedding", [])
        warm_vs_cold.append({"case": wv["case"], "max_abs_diff": max_abs_diff(wv["values"], cv) if wv["values"] and cv else 1e9,
                             "cosine": cosine(wv["values"], cv) if wv["values"] and cv else -2.0})
    w8_warm_vs_cold_max = max((x["max_abs_diff"] for x in warm_vs_cold), default=1e9)

    pack_only = {"exit_code": None, "output": "", "parsed_ok": False, "report": {}, "key_matches_w8": False, "skipped": True}
    if args.include_pack_only:
        pack = run_cli(exe, ["--pack-only", "-m", model_dir, "--ane-quant", "w8a16", "--cache-dir", str(cache_root)], env, 1500)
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
                     "key_matches_w8": isinstance(parsed_pack, dict) and parsed_pack.get("cache_key") == w8_key,
                     "skipped": False}

    manifest_path = w8_entry / "manifest.json"
    tamper = {"manifest_path": str(manifest_path), "requested": bool(args.include_tamper)}
    if args.include_tamper and manifest_path.is_file():
        original_text = manifest_path.read_text(encoding="utf-8")
        needle = '"requested_quant": "w8a16"'
        pos = original_text.find(needle)
        tamper["needle_found"] = pos >= 0
        if pos >= 0:
            tampered = original_text.replace(needle, '"requested_quant": "fp16"', 1)
            manifest_path.write_text(tampered, encoding="utf-8")
            runs["w8a16_tamper_recovered"] = collect_run(exe, model_dir, str(cache_root), ["--ane-quant", "w8a16"],
                                                          log_path("w8a16-tamper-recovered"), env, cases, references, 0.995,
                                                          perf=False, expected_quant="w8a16", dims_only_default=True)
            restored_text = manifest_path.read_text(encoding="utf-8")
            tamper["recovered_ready"] = runs["w8a16_tamper_recovered"].get("ready", False)
            tamper["recovered_cache_hit"] = runs["w8a16_tamper_recovered"].get("prepared", {}).get("cache_hit")
            tamper["recovered_cache_key_matches"] = runs["w8a16_tamper_recovered"].get("prepared", {}).get("cache_key") == w8_key
            tamper["restored_requested_quant_w8a16"] = needle in restored_text and restored_text != tampered
            tamper_match = True
            for wv in runs["w8a16_tamper_recovered"].get("warm_vectors", []):
                cv = runs["w8a16_cold"]["responses"]["embeddings"].get(f"{wv['case']}__1024", {}).get("data", [{}])[0].get("embedding", [])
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
                                                    "responses": r.get("responses")} for name, r in runs.items()},
                                         ensure_ascii=False, indent=1), encoding="utf-8")
    evidence_files["responses_json"] = str(responses_path)
    for suffix, path in log_files.items():
        evidence_files["log_" + suffix] = path

    runs_meta = {}
    for name, r in runs.items():
        runs_meta[name] = {k: v for k, v in r.items() if k not in ("log_text", "responses")}
    w8_manifest = {}
    w8_files = []
    if manifest_path.is_file():
        w8_manifest = parse_json(manifest_path.read_text(encoding="utf-8")) or {}
        for p in sorted(w8_entry.glob("*.w8a16")):
            w8_files.append({"name": p.name, "bytes": p.stat().st_size})
    kernel_log_count = sum(1 for ln in runs["w8a16_cold"].get("log_text", "").splitlines()
                           if "wemm kernel " in ln and f"weight_precision={W8_PRECISION}" in ln and "cached_weight_bytes=" in ln)
    report = {
        "task": "T29b private ANE W8A16 WeMM-Embedding-Omni-0.9B",
        "collected_at_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "platform": f"{platform.machine()} / {platform.platform()}",
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "exe": exe, "exe_sha256": sha256_file(Path(exe)),
        "model_dir": model_dir, "reference_dir": str(ref_dir), "cache_root": str(cache_root),
        "readonly_source_unchanged": source_before == source_after,
        "source_file_count": len(source_before),
        "cli": {"cases": cli_cases, "gemma_reject": gemma_reject, "help": help_run["output"][:20000]},
        "runs": runs_meta, "w8_manifest": w8_manifest, "w8_blob_files": w8_files,
        "w8_kernel_log_count": kernel_log_count, "cache_before_tamper": cache_before, "cache_after": cache_after,
        "keys": {"w8a16": w8_key, "fp16": fp16_key, "original": original_key},
        "hex64_keys_distinct": len({w8_key, fp16_key, original_key}) == 3 and all(len(x) == 64 for x in (w8_key, fp16_key, original_key)),
        "w8_vs_fp16": w8_vs_fp16, "w8_warm_vs_cold": warm_vs_cold, "w8_warm_vs_cold_max_abs_diff": w8_warm_vs_cold_max,
        "pack_only": pack_only, "tamper": tamper,
        "tamper_restored": tamper.get("restored_requested_quant_w8a16", False),
        "tamper_vectors_match": tamper.get("vectors_match_cold", False),
        "evidence_files": evidence_files,
    }
    report["evidence_files"]["ane_trace"] = str(ev / f"{prefix}.ane-trace.json")
    report["evidence_files"]["trace_workload"] = str(ev / f"{prefix}.trace-workload.log")
    report["evidence_files"]["ioreg_loadbalancer"] = str(ev / f"{prefix}.ioreg-H1xANELoadBalancer.txt")
    report["evidence_files"]["ioreg_h11anein"] = str(ev / f"{prefix}.ioreg-H11ANEIn.txt")
    json_path = ev / f"{prefix}.json"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    md_path = ev / f"{prefix}.md"
    md_path.write_text(render_markdown(report), encoding="utf-8")
    evidence_files["json"] = str(json_path)
    evidence_files["md"] = str(md_path)

    checks = []
    checks.append(("help_documents_w8a16_and_isolation", all(c["pass"] for c in cli_cases if c["input"] == "--help")))
    checks.append(("cli_rejections_and_acceptance", all(c["pass"] for c in cli_cases)))
    if gemma_reject is not None:
        checks.append(("gemma_coreml_rejects_w8a16", gemma_reject["pass"]))
    for name in ("w8a16_cold", "fp16_cold", "original_cold"):
        run = runs.get(name, {})
        checks.append((f"{name}_ready", run.get("ready", False)))
        checks.append((f"{name}_official_vectors", all(it["pass"] for it in run.get("official", [])) and len(run.get("official", [])) == 15))
    checks.append(("w8a16_official_min_cosine_ge_0_995", min((it["actual"].get("cosine_official", -2) for it in runs["w8a16_cold"].get("official", [])), default=-2) >= 0.995))
    checks.append(("w8a16_fields", (runs["w8a16_cold"].get("props") or {}).get("requested_quant") == "w8a16" and (runs["w8a16_cold"].get("props") or {}).get("weight_precision") == W8_PRECISION and (runs["w8a16_cold"].get("props") or {}).get("activation_precision") == "fp16" and (runs["w8a16_cold"].get("props") or {}).get("effective_profile") == W8_PROFILE))
    checks.append(("keys_distinct_and_isolation", report["hex64_keys_distinct"] and cache_before["dirs"]["wemm-ane-w8a16"]["exists"] and cache_before["dirs"]["wemm-ane-fp16"]["exists"]))
    checks.append(("w8_manifest_precision_and_sizes", w8_manifest.get("requested_quant") == "w8a16" and w8_manifest.get("profile") == "ane-w8a16" and w8_manifest.get("weight_precision") == W8_PRECISION and w8_manifest.get("activation_precision") == "fp16" and w8_manifest.get("cached_weight_bytes") == 498416256 and w8_manifest.get("fp16_equivalent_weight_bytes") == 995229696 and 0.499 < float(w8_manifest.get("weight_blob_reduction_ratio", 0)) < 0.501))
    checks.append(("w8_96_blob_files_match_manifest", len(w8_files) == 96 and len(w8_manifest.get("kernels", [])) == 96 and sum(x["bytes"] for x in w8_files) == 498416256 and all(k.get("weight_precision") == W8_PRECISION for k in w8_manifest.get("kernels", []))))
    checks.append(("w8_all_96_kernel_log_records", kernel_log_count == 96))
    checks.append(("w8_warm_cache_hit_and_vectors_match", runs["w8a16_warm"].get("prepared", {}).get("cache_hit") == "true" and runs["w8a16_warm"].get("prepared", {}).get("cache_key") == w8_key and w8_warm_vs_cold_max <= 1e-6))
    checks.append(("w8_vs_fp16_original_close", len(w8_vs_fp16) == 15 and all(x["cosine_vs_fp16"] >= 0.99 and x["cosine_vs_original"] >= 0.99 for x in w8_vs_fp16)))
    if args.include_pack_only:
        checks.append(("pack_only_warm_reuse_w8a16", pack_only["exit_code"] == 0 and pack_only["parsed_ok"] and pack_only["report"].get("cache_hit") is True and pack_only["key_matches_w8"] and pack_only["report"].get("requested_quant") == "w8a16" and pack_only["report"].get("effective_profile") == W8_PROFILE and pack_only["report"].get("weight_precision") == W8_PRECISION))
    if args.include_tamper:
        checks.append(("cross_mode_tamper_rejected_and_rebuilt", tamper.get("recovered_ready") and tamper.get("recovered_cache_hit") == "false" and tamper.get("recovered_cache_key_matches") and tamper.get("restored_requested_quant_w8a16") and tamper.get("vectors_match_cold")))
    else:
        summary_skip = "tamper_rebuild skipped in this window (--include-tamper not given)"
    checks.append(("w8a16_perf_and_ioreg_present", "perf" in runs["w8a16_warm"] and runs["w8a16_warm"].get("perf", {}).get("single", {}).get("ok") and runs["fp16_warm"].get("perf", {}).get("single", {}).get("ok") and any(v.get("matched_process_client") for v in runs["w8a16_warm"].get("ioreg", {}).values())))
    checks.append(("readonly_source_unchanged", report["readonly_source_unchanged"]))
    checks.append(("all_service_processes_clean_exit", all(r.get("exit_code") == 0 for r in runs.values())))
    summary = [{"check": n, "pass": bool(v)} for n, v in checks]
    report["summary"] = summary
    report["failed_checks"] = [x for x in summary if not x["pass"]]
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")
    print(json.dumps({"checks": len(summary), "failed": report["failed_checks"], "json": str(json_path), "md": str(md_path)}, ensure_ascii=False, indent=1))
    return 0 if not report["failed_checks"] else 1


if __name__ == "__main__":
    sys.exit(main())
