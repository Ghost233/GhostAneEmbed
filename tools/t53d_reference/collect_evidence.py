#!/usr/bin/env python3
"""T53d external acceptance collector: WeMM private ANE auto quantization.

Runs only in the external acceptance Python/numpy environment. The native
ghost-ane-embed process has zero Python dependency. Drives the real engine
through public CLI and loopback HTTP only; reference vectors are independently
collected by external PyTorch and committed under tools/*/references.

Sequence:
1. CLI positive/rejection checks (no ANE model work for rejected records).
2. Explicit fp16/w8a16/w8a8/w4a16 runs: accuracy against committed independent
   references + identical warm short-text performance workload.
3. Auto no-records fidelity fallback: discovers runtime device + input_version
   and prepares the auto-fp16 cache entry (T32 namespace preserved).
4. Writes replayable measurement records from the real measurements above.
5. Auto selection/fallback matrix: full records, each of the four actual
   profiles, device/backend/source mismatches, accuracy failures, damaged
   entries, unimplemented aliases and explicit priority.
6. Cache/index/signature isolation checks + Markdown report rendering.

Every child process is a real ghost-ane-embed process owned by this script and
is stopped only by its exact PID (SIGTERM, then wait; SIGKILL only after timeout).
"""
from __future__ import annotations

import argparse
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
RECORD_FORMAT = "GhostAneEmbed|quant-selection-records-v1"
DEVICE_PLACEHOLDER = "arm64/OtherModel/OtherChip"
SOURCE_DTYPE = "bf16-safetensors"

PROFILES = [
    {
        "key": "fp16", "mode": "fp16", "requested": "fp16",
        "effective": "ane-fp16+cpu-fp32", "root": "wemm-ane-fp16", "manifest_profile": "ane-fp16",
        "weight_precision": "fp16", "activation_precision": "fp16", "weight_quantization": "none",
        "metadata_weight_storage": None,
        "manifest_weight_storage": "fp16-row-major-ane-weight-file",
        "reference": "official", "reference_name": "official-pytorch-fp32", "threshold": 0.999,
        "ane_kernels": 96,
    },
    {
        "key": "w8a16", "mode": "w8a16", "requested": "w8a16",
        "effective": "ane-w8a16+cpu-fp32", "root": "wemm-ane-w8a16", "manifest_profile": "ane-w8a16",
        "weight_precision": "int8-per-output-channel-symmetric", "activation_precision": "fp16",
        "weight_quantization": "constexpr_affine_dequantize-int8-symmetric-per-output-channel",
        "metadata_weight_storage": "int8-qweight+fp16-per-output-channel-scale+int8-zero-point-ane-weight-file-constexpr-affine-dequantize",
        "manifest_weight_storage": "int8-qweight+fp16-per-output-channel-scale+int8-zero-point",
        "reference": "official", "reference_name": "official-pytorch-fp32", "threshold": 0.995,
        "ane_kernels": 96,
    },
    {
        "key": "w8a8", "mode": "w8a8", "requested": "w8a8",
        "effective": "ane-w8a8+cpu-fp32", "root": "wemm-ane-w8a8", "manifest_profile": "ane-w8a8",
        "weight_precision": "int8-per-output-channel-symmetric",
        "activation_precision": "int8-per-input-channel-calibrated-symmetric-shared-unit-qdq-dequantized-to-fp16",
        "weight_quantization": "constexpr_affine_dequantize-int8-symmetric-per-output-channel+mil-quantize-dequantize-int8-unit-scale-shared-kernel",
        "metadata_weight_storage": "int8-qweight+fp16-per-output-channel-scale+int8-zero-point-ane-weight-file-constexpr-affine-dequantize",
        "manifest_weight_storage": "int8-qweight+fp16-per-output-channel-scale+int8-zero-point-ane-weight-file-constexpr-affine-dequantize",
        "reference": "official", "reference_name": "official-pytorch-fp32", "threshold": 0.995,
        "ane_kernels": 192,
    },
    {
        "key": "w4a16", "mode": "w4a16", "requested": "w4a16",
        "effective": "ane-w4a16+cpu-fp32", "root": "wemm-ane-w4a16", "manifest_profile": "ane-w4a16+cpu-fp32",
        "weight_precision": "int4-per-output-channel-symmetric", "activation_precision": "fp16",
        "weight_quantization": "constexpr_blockwise_shift_scale-int4-symmetric-per-output-channel",
        "metadata_weight_storage": "int4-packed-qweight+fp16-per-output-channel-scale-ane-weight-file-blockwise-shift-scale",
        "manifest_weight_storage": "int4-packed-qweight+fp16-per-output-channel-scale",
        "reference": "w4_dequant", "reference_name": "same-source-cpu-fp32-dequantized", "threshold": 0.995,
        "ane_kernels": 96,
    },
]
BY_EFFECTIVE = {p["effective"]: p for p in PROFILES}
BY_KEY = {p["key"]: p for p in PROFILES}


def now_utc() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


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


def wait_health(proc, port: int, timeout_s: float = 300.0):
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
        self.cmd = cmd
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
                    try:
                        rec[k] = int(fld[k])
                    except ValueError:
                        pass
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


def metadata_matches(root, prof, requested_quant):
    if not isinstance(root, dict):
        return False, ["not an object"]
    issues = []
    def eq(key, expected):
        if root.get(key) != expected:
            issues.append(f"{key}={root.get(key)!r} expected {expected!r}")
    eq("requested_quant", requested_quant)
    eq("effective_profile", prof["effective"])
    eq("profile", prof["effective"])
    eq("source_dtype", SOURCE_DTYPE)
    eq("weight_precision", prof["weight_precision"])
    eq("activation_precision", prof["activation_precision"])
    eq("weight_quantization", prof["weight_quantization"])
    if prof["metadata_weight_storage"] is not None:
        eq("weight_storage", prof["metadata_weight_storage"])
    if "index_signature" in root:
        sig = root.get("index_signature", "")
        if not (isinstance(sig, str) and len(sig) == 64 and all(c in "0123456789abcdef" for c in sig)):
            issues.append("index_signature is not 64 lowercase hex")
    return len(issues) == 0, issues


def selection_matches(props, expected):
    sel = props.get("quant_selection") if isinstance(props, dict) else None
    if not isinstance(sel, dict):
        return False, ["quant_selection missing"]
    issues = []
    def eq(key, exp):
        if sel.get(key) != exp:
            issues.append(f"quant_selection.{key}={sel.get(key)!r} expected {exp!r}")
    for key in ("decision", "reason", "records_provided", "records_total", "matching_records",
                "unique_profiles", "selected_profile"):
        if key in expected:
            eq(key, expected[key])
    if "input_version" in expected:
        eq("input_version", expected["input_version"])
    if "device" in expected:
        eq("device", expected["device"])
    if "qualified_profiles" in expected:
        got = [c.get("effective_profile") for c in sel.get("qualified_candidates", []) if isinstance(c, dict)]
        if got != expected["qualified_profiles"]:
            issues.append(f"qualified_candidates profiles={got!r} expected {expected['qualified_profiles']!r}")
    if "rejected_count" in expected:
        if len(sel.get("rejected", [])) != expected["rejected_count"]:
            issues.append(f"rejected count={len(sel.get('rejected', []))} expected {expected['rejected_count']}")
    if "rejected_reasons" in expected:
        got = {r.get("effective_profile"): r.get("reason") for r in sel.get("rejected", []) if isinstance(r, dict)}
        if got != expected["rejected_reasons"]:
            issues.append(f"rejected reasons={got!r} expected {expected['rejected_reasons']!r}")
    if "selected_is_null" in expected:
        if (sel.get("selected_profile") is None) != expected["selected_is_null"]:
            issues.append(f"selected_profile null mismatch: {sel.get('selected_profile')!r}")
    if "detail_contains" in expected:
        for needle in expected["detail_contains"]:
            if needle not in str(sel.get("detail", "")):
                issues.append(f"quant_selection.detail missing {needle!r}")
    return len(issues) == 0, issues


def collect_vectors(port: int, cases, references, threshold, prof, requested_quant: str, selection_expect=None):
    results = []
    responses = {}
    values = {}
    for case in cases:
        for dim in DIMS:
            body = {"input": case["text"]}
            if dim != 1024:
                body["dimensions"] = dim
            t0 = time.perf_counter()
            st, raw = http_request(port, "POST", "/v1/embeddings", body)
            wall_ms = (time.perf_counter() - t0) * 1000.0
            root = parse_json(raw)
            item = {
                "case": case["id"], "dimensions_requested": dim, "input_text": case["text"], "status": st,
                "wall_ms": wall_ms,
                "expected": (f"HTTP 200; data[0].embedding length {dim}; finite; L2 norm error <= 0.005; "
                             f"cosine vs {prof['reference_name']} >= {threshold}; requested_quant={requested_quant}; "
                             f"effective_profile={prof['effective']}; weight_precision={prof['weight_precision']}; "
                             f"activation_precision={prof['activation_precision']}"),
            }
            if st != 200 or not isinstance(root, dict) or not root.get("data"):
                item["actual"] = {"raw": raw[:800]}
                item["pass"] = False
                results.append(item)
                continue
            vec = [float(x) for x in root["data"][0]["embedding"]]
            values[f"{case['id']}__{dim}"] = vec
            ref = references[case["id"]][dim]
            finite = all(math.isfinite(x) for x in vec)
            norm = l2_norm(vec) if vec else 0.0
            norm_err = abs(norm - 1.0)
            cos = cosine(vec, ref)
            diff = max_abs_diff(vec, ref)
            fields_ok, field_issues = metadata_matches(root, prof, requested_quant)
            sel_ok = True
            sel_issues = []
            if requested_quant == "auto":
                if selection_expect is not None:
                    sel_ok, sel_issues = selection_matches(root, selection_expect)
                else:
                    sel_ok, sel_issues = selection_matches(root, {})
            else:
                if "quant_selection" in root:
                    sel_ok = False
                    sel_issues = ["explicit mode unexpectedly carries quant_selection"]
            actual = {
                "dimensions": len(vec), "finite": finite, "l2_norm": norm, "l2_norm_error": norm_err,
                "cosine_primary_reference": cos, "max_abs_diff_primary_reference": diff,
                "fields_ok": fields_ok, "field_issues": field_issues,
                "selection_fields_ok": sel_ok, "selection_issues": sel_issues,
                "usage": root.get("usage"), "reported": {
                    k: root.get(k) for k in ("requested_quant", "effective_profile", "profile", "weight_precision",
                                             "activation_precision", "weight_quantization", "weight_storage",
                                             "source_dtype", "index_signature")
                    if k in root},
            }
            item["actual"] = actual
            item["pass"] = bool(finite and len(vec) == dim and norm_err <= 0.005 and cos >= threshold and
                                fields_ok and sel_ok)
            results.append(item)
            responses[f"{case['id']}__{dim}"] = root
    return results, responses, values


def measure_perf(svc: Service, cases, prof, requested_quant: str, selection_expect=None,
                 single_rounds=40, batch_rounds=20):
    port = svc.port
    log_path = svc.log_path
    for _ in range(5):
        st, raw = http_request(port, "POST", "/v1/embeddings", {"input": "hello world"})
        assert st == 200 and parse_json(raw), f"warmup single failed status={st} raw={raw[:200]}"
    batch_texts = [c["text"] for c in cases]
    for _ in range(2):
        st, raw = http_request(port, "POST", "/v1/embeddings", {"input": batch_texts})
        assert st == 200 and parse_json(raw), f"warmup batch failed status={st} raw={raw[:200]}"
    time.sleep(0.1)
    rss_before = rss_kb(svc.proc.pid)
    off0 = log_path.stat().st_size
    single_wall = []
    single_ok = True
    sample_single = None
    for i in range(single_rounds):
        t0 = time.perf_counter()
        st, raw = http_request(port, "POST", "/v1/embeddings", {"input": "hello world"})
        dt = (time.perf_counter() - t0) * 1000.0
        root = parse_json(raw)
        if st != 200 or not root or len(root.get("data", [])) != 1:
            single_ok = False
        elif sample_single is None:
            ok, _ = metadata_matches(root, prof, requested_quant)
            if requested_quant == "auto" and selection_expect is not None:
                ok2, _ = selection_matches(root, selection_expect)
                ok = ok and ok2
            single_ok = single_ok and ok
            sample_single = root
        single_wall.append(dt)
    time.sleep(0.1)
    off1 = log_path.stat().st_size
    single_lines = request_lines_between(log_path, off0, off1)
    single = {"ok": single_ok, "rounds": single_rounds, "wall_ms": quantiles(single_wall),
              "server": summarize_server_lines(single_lines)}
    off0 = log_path.stat().st_size
    batch_wall = []
    batch_vectors = 0
    batch_tokens = 0
    batch_ok = True
    for _ in range(batch_rounds):
        t0 = time.perf_counter()
        st, raw = http_request(port, "POST", "/v1/embeddings", {"input": batch_texts})
        dt = (time.perf_counter() - t0) * 1000.0
        root = parse_json(raw)
        if st != 200 or not root or len(root.get("data", [])) != len(batch_texts):
            batch_ok = False
        else:
            indices = [int(d.get("index", -1)) for d in root.get("data", [])]
            if indices != list(range(len(batch_texts))):
                batch_ok = False
            for d in root.get("data", []):
                vec = d.get("embedding", [])
                if len(vec) != 1024 or not all(math.isfinite(float(x)) for x in vec):
                    batch_ok = False
            ok, _ = metadata_matches(root, prof, requested_quant)
            if requested_quant == "auto" and selection_expect is not None:
                ok2, _ = selection_matches(root, selection_expect)
                ok = ok and ok2
            batch_ok = batch_ok and ok
            batch_vectors += len(root.get("data", []))
            batch_tokens += int(root.get("usage", {}).get("total_tokens", 0))
        batch_wall.append(dt)
    time.sleep(0.1)
    off1 = log_path.stat().st_size
    batch_lines = request_lines_between(log_path, off0, off1)
    total_s = sum(batch_wall) / 1000.0
    batch = {"ok": batch_ok, "rounds": batch_rounds, "batch_size": len(batch_texts),
             "vectors": batch_vectors, "tokens": batch_tokens,
             "wall_ms": quantiles(batch_wall),
             "effective_vectors_per_second": batch_vectors / total_s if total_s > 0 else 0.0,
             "effective_tokens_per_second": batch_tokens / total_s if total_s > 0 else 0.0,
             "server": summarize_server_lines(batch_lines)}
    rss_after = rss_kb(svc.proc.pid)
    return {"single": single, "batch": batch, "server_rss_kb": {"before": rss_before, "after": rss_after},
            "single_sample_response": sample_single}


def inspect_cache(cache_dir: Path, prof, requested_quant: str, cache_key: str):
    root = cache_dir / prof["root"]
    info = {"root": str(root), "requested_quant": requested_quant, "profile": prof["manifest_profile"],
            "cache_key": cache_key, "index_files": [], "found": False}
    if not root.is_dir():
        info["error"] = "cache root missing"
        return info
    all_indices = sorted(root.glob("index-*.json"))
    info["index_files"] = [p.name for p in all_indices]
    selected = None
    for path in all_indices:
        try:
            d = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if cache_key and d.get("cache_key") == cache_key:
            selected = (path, d)
            break
    if selected is None:
        info["error"] = "no index matches prepared cache_key"
        return info
    path, index = selected
    info["found"] = True
    info["index_path"] = str(path)
    info["index_file"] = path.name
    info["index"] = {k: index.get(k) for k in (
        "format_version", "profile", "requested_quant", "source_dtype", "cache_key", "config_sha256",
        "weights_sha256", "kernel_count", "activation_calibration", "activation_precision", "weight_precision")}
    manifest_path = root / cache_key / "manifest.json"
    if manifest_path.is_file():
        m = json.loads(manifest_path.read_text(encoding="utf-8"))
        info["manifest_path"] = str(manifest_path)
        info["manifest"] = {k: m.get(k) for k in (
            "format_version", "profile", "requested_quant", "source_dtype", "effective_profile",
            "weight_conversion", "weight_precision", "activation_precision", "weight_quantization",
            "weight_storage", "cache_key", "config_sha256", "weights_sha256", "kernel_count",
            "cached_weight_bytes", "fp16_equivalent_weight_bytes", "weight_blob_reduction_ratio",
            "activation_calibration", "activation_quant_kernel_count", "ane_model_count",
            "activation_scale_mode", "activation_scale_folding", "activation_scale_channels_total") if k in m}
    else:
        info["manifest_error"] = "manifest missing"
    return info


def capture_ioreg(svc: Service, evidence_dir: Path, prefix: str):
    out = {}
    for cls, suffix in (("H1xANELoadBalancer", "ioreg-H1xANELoadBalancer.txt"),
                        ("H11ANEIn", "ioreg-H11ANEIn.txt")):
        cp = subprocess.run(["/usr/sbin/ioreg", "-l", "-w0", "-r", "-c", cls],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        raw_path = evidence_dir / f"{prefix}.ane-{suffix}"
        raw_path.write_text(cp.stdout, encoding="utf-8")
        pid = svc.proc.pid
        matches = [ln.strip() for ln in cp.stdout.splitlines()
                   if ("IOUserClientCreator" in ln and f"pid {pid}," in ln) or "H11ANEIn" in ln or "NumANECores" in ln]
        out[cls] = {"returncode": cp.returncode, "raw_file": str(raw_path), "pid": pid,
                    "matches": matches[:30],
                    "matched_process_client": any(f"pid {pid}," in m for m in matches)}
    return out


def collect_run(run_id: str, exe: str, model_dir: str, cache_dir: str, extra_args, log_path: Path, env,
                cases, references, prof, requested_quant: str, selection_expect=None, perf=False,
                evidence_dir: Path = None, ioreg_prefix: str = None):
    run = {"run_id": run_id, "args": list(extra_args), "requested_quant": requested_quant,
           "effective_profile": prof["effective"], "threshold": prof["threshold"],
           "reference_name": prof["reference_name"], "log": str(log_path)}
    with Service(exe, model_dir, cache_dir, extra_args, log_path, env) as svc:
        run["cmd"] = svc.cmd
        run["port"] = svc.port
        run["health"] = svc.health
        run["ready"] = svc.health.get("ready", False)
        run["ready_ms"] = svc.health.get("ready_ms")
        if not run["ready"]:
            run["log_text"] = svc.log_text()
            run["exit_code"] = svc.exit_code
            return run, {"props": None, "models": None, "embeddings": {}}
        st_p, raw_p = http_request(svc.port, "GET", "/props")
        st_m, raw_m = http_request(svc.port, "GET", "/v1/models")
        props = parse_json(raw_p)
        models = parse_json(raw_m)
        run["props_status"] = st_p
        run["models_status"] = st_m
        run["props"] = props
        run["models"] = models
        vectors, vec_responses, values = collect_vectors(
            svc.port, cases, references, prof["threshold"], prof, requested_quant, selection_expect)
        run["reference_vectors"] = vectors
        run["_values"] = values
        if perf:
            run["perf"] = measure_perf(svc, cases, prof, requested_quant, selection_expect)
        if ioreg_prefix is not None and evidence_dir is not None:
            run["ioreg"] = capture_ioreg(svc, evidence_dir, ioreg_prefix)
        log_text = svc.log_text()
        run["log_text"] = log_text
        run["prepared_line"] = log_line_with(log_text, "wemm ANE trunk prepared:")
        run["prepared"] = parse_log_fields(run["prepared_line"])
        run["kernels_line"] = log_line_with(log_text, "wemm ANE kernels:")
        run["kernels"] = parse_log_fields(run["kernels_line"])
        run["quant_line"] = log_line_with(log_text, "wemm ane quant:")
        run["quant"] = parse_log_fields(run["quant_line"])
        run["selection_line"] = log_line_with(log_text, "ane quant selection:")
        run["kernel_lines_count"] = sum(1 for ln in log_text.splitlines() if "wemm kernel " in ln)
        run["activation_kernel_lines_count"] = sum(1 for ln in log_text.splitlines() if "wemm activation kernel " in ln)
    run["exit_code"] = svc.exit_code
    if run.get("prepared"):
        cache_key = run["prepared"].get("cache_key", "")
        run["cache"] = inspect_cache(Path(cache_dir), prof, requested_quant, cache_key)
    else:
        run["cache"] = {}
    responses = {"props": props, "models": models, "embeddings": vec_responses}
    if "perf" in run:
        responses["perf_single_sample"] = run["perf"].get("single_sample_response")
    return run, responses


def add_check(checks, cid, expected, actual, passed):
    checks.append({"id": cid, "expected": expected, "actual": actual, "pass": bool(passed)})
    mark = "PASS" if passed else "FAIL"
    print(f"[{mark}] {cid}: {actual if isinstance(actual, str) else json.dumps(actual, ensure_ascii=False)[:260]}", flush=True)
    return bool(passed)


def public_run(run):
    out = {k: v for k, v in run.items() if not k.startswith("_") and k not in ("props", "models", "log_text")}
    out["log"] = run.get("log")
    out["log_excerpt"] = {
        "prepared": run.get("prepared_line", ""), "kernels": run.get("kernels_line", ""),
        "quant": run.get("quant_line", ""), "selection": run.get("selection_line", "")}
    out["selection"] = selection_summary(run)
    return out


def validate_run(checks, run, prof, requested_quant, label, selection_expect=None, explicit_mode=False):
    ok = True
    ok &= add_check(checks, label + ".ready", "service ready", f"ready={run.get('ready')} exit={run.get('exit_code')}",
                    run.get("ready") and run.get("exit_code") == 0)
    props = run.get("props")
    if not isinstance(props, dict):
        return add_check(checks, label + ".props", "JSON props", "missing", False)
    fields_ok, issues = metadata_matches(props, prof, requested_quant)
    ok &= add_check(checks, label + ".props_fields", "requested_quant/effective_profile/weight fields match actual profile",
                    "ok" if fields_ok else "; ".join(issues), fields_ok)
    if requested_quant == "auto" and selection_expect is not None:
        sel_ok, sel_issues = selection_matches(props, selection_expect)
        ok &= add_check(checks, label + ".quant_selection", selection_expect,
                        "ok" if sel_ok else "; ".join(sel_issues), sel_ok)
    else:
        ok &= add_check(checks, label + ".explicit_no_selection", "no quant_selection on explicit mode",
                        "absent" if "quant_selection" not in props else "present", "quant_selection" not in props)
    if isinstance(run.get("models"), dict):
        data = run["models"].get("data", [])
        model_ok = bool(data) and isinstance(data[0], dict) and metadata_matches(data[0], prof, requested_quant)[0]
        if requested_quant == "auto" and selection_expect is not None:
            model_ok = model_ok and selection_matches(data[0], selection_expect)[0]
        ok &= add_check(checks, label + ".models", "/v1/models data[0] matches props fields", model_ok, model_ok)
    else:
        ok &= add_check(checks, label + ".models", "JSON /v1/models", "missing", False)
    prep = run.get("prepared", {})
    kern = run.get("kernels", {})
    log_ok = (prep.get("profile") == prof["effective"] and kern.get("profile") == prof["effective"] and
              kern.get("formal_ane_success") == "true" and kern.get("device") == "ane+cpu" and
              run.get("quant", {}).get("requested_quant") == requested_quant and
              run.get("quant", {}).get("effective_profile") == prof["effective"])
    ok &= add_check(checks, label + ".startup_log", "formal_ane_success=true, device=ane+cpu, profile/requested fields match",
                    {"prepared_profile": prep.get("profile"), "formal_ane_success": kern.get("formal_ane_success"),
                     "device": kern.get("device"), "quant_requested": run.get("quant", {}).get("requested_quant"),
                     "quant_effective": run.get("quant", {}).get("effective_profile")}, log_ok)
    vectors = run.get("reference_vectors", [])
    all_vec_ok = len(vectors) == 15 and all(row.get("pass") for row in vectors)
    min_cos = min((row.get("actual", {}).get("cosine_primary_reference", -2.0) for row in vectors), default=-2.0)
    max_norm_err = max((row.get("actual", {}).get("l2_norm_error", 9.0) for row in vectors), default=9.0)
    ok &= add_check(checks, label + ".vectors_15", f"15/15 short-bucket cases finite, L2<=0.005, cosine>={prof['threshold']}, fields match",
                    f"{sum(1 for r in vectors if r.get('pass'))}/{len(vectors)} pass; min_cosine={min_cos:.9f}; max_norm_err={max_norm_err:.6f}",
                    all_vec_ok)
    cache_ok = bool(run.get("cache", {}).get("found")) and run.get("prepared", {}).get("cache_enabled") == "1"
    ok &= add_check(checks, label + ".cache_identified", "prepared cache entry identified under actual profile root",
                    {"found": run.get("cache", {}).get("found"), "key": run.get("prepared", {}).get("cache_key"),
                     "status": run.get("prepared", {}).get("cache_status")}, cache_ok)
    return ok


def selection_summary(run):
    if isinstance(run.get("selection"), dict):
        return run["selection"]
    props = run.get("props") or {}
    sel = props.get("quant_selection") or {}
    return {
        "decision": sel.get("decision"), "reason": sel.get("reason"),
        "selected_profile": sel.get("selected_profile"), "records_total": sel.get("records_total"),
        "matching_records": sel.get("matching_records"), "unique_profiles": sel.get("unique_profiles"),
        "qualified_profiles": [c.get("effective_profile") for c in sel.get("qualified_candidates", [])],
        "qualified_candidates": sel.get("qualified_candidates", []),
        "rejected": sel.get("rejected", []), "device": sel.get("device"),
        "input_version": sel.get("input_version"), "records_source": sel.get("records_source"),
    }


def strip_private(obj):
    if isinstance(obj, dict):
        return {k: strip_private(v) for k, v in obj.items() if not k.startswith("_")}
    if isinstance(obj, list):
        return [strip_private(v) for v in obj]
    return obj


def write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def record_document(records):
    return {"format": RECORD_FORMAT, "records": records}


def min_max_summary(run):
    vectors = run.get("reference_vectors", [])
    cosines = [r.get("actual", {}).get("cosine_primary_reference", -2.0) for r in vectors]
    norm_errs = [r.get("actual", {}).get("l2_norm_error", 9.0) for r in vectors]
    finite = all(bool(r.get("actual", {}).get("finite")) for r in vectors) and len(vectors) == 15
    return {
        "cases": len(vectors), "passed": sum(1 for r in vectors if r.get("pass")),
        "min_cosine": min(cosines) if cosines else -2.0,
        "max_cosine": max(cosines) if cosines else -2.0,
        "max_norm_error": max(norm_errs) if norm_errs else 9.0,
        "all_finite": finite,
        "per_bucket_dimension_checked": len(vectors) == 15 and all(
            isinstance(r.get("actual"), dict) and "cosine_primary_reference" in r["actual"] for r in vectors),
    }


def make_record(prof, run, input_version, device):
    summary = min_max_summary(run)
    perf = run.get("perf", {})
    return {
        "backend": "wemm-private-ane",
        "model": (run.get("props") or {}).get("underlying_model", "wemm-embedding-omni-0.9b"),
        "input_version": input_version,
        "requested_quant": prof["requested"],
        "effective_profile": prof["effective"],
        "device": device,
        "accuracy": {
            "min_cosine": summary["min_cosine"],
            "reference": prof["reference_name"],
            "finite": bool(summary["all_finite"]),
            "l2_normalized": bool(summary["max_norm_error"] <= 0.005),
            "per_bucket_dimension_checked": bool(summary["per_bucket_dimension_checked"]),
        },
        "performance": {
            "p50_latency_ms": float(perf.get("single", {}).get("wall_ms", {}).get("p50", 0.0)),
            "throughput_vectors_per_second": float(perf.get("batch", {}).get("effective_vectors_per_second", 0.0)),
        },
    }


def record_qualifies(rec):
    prof = BY_EFFECTIVE.get(rec["effective_profile"])
    if prof is None:
        return False
    acc = rec.get("accuracy") or {}
    perf = rec.get("performance") or {}
    return bool(acc.get("reference") == prof["reference_name"] and
                float(acc.get("min_cosine", -2.0)) >= prof["threshold"] and
                acc.get("finite") is True and acc.get("l2_normalized") is True and
                acc.get("per_bucket_dimension_checked") is True and
                float(perf.get("p50_latency_ms", 0.0)) > 0 and
                float(perf.get("throughput_vectors_per_second", 0.0)) > 0)


def expected_order(records):
    return sorted(records, key=lambda r: (-float(r["performance"]["throughput_vectors_per_second"]),
                                           float(r["performance"]["p50_latency_ms"]),
                                           r["effective_profile"]))


def compare_values(a, b):
    va = a.get("_values") or {}
    vb = b.get("_values") or {}
    keys_ok = sorted(va) == sorted(vb) and len(va) == 15
    worst = max((max_abs_diff(va[k], vb[k]) for k in va if k in vb), default=1e9)
    return keys_ok, worst


def fmt_ms(x):
    return f"{x:.3f}" if isinstance(x, (int, float)) else str(x)


def short_hex(x, n=16):
    return (str(x)[:n] + "…") if x and len(str(x)) > n else str(x)


def render_markdown(report):
    lines = []
    def add(s=""):
        lines.append(s)
    add("# T53d 私有 ANE 自动选档联验证据（WeMM-Embedding-Omni-0.9B）")
    add()
    add("工单：Ghost233/GhostAneEmbed#76（父项 Home Repo #13，用户故事 14）。")
    add()
    add(f"- 采集时间（UTC）：{report['collected_at_utc']}")
    add(f"- 机器 / 系统：{report['platform']} / {report['machine']}（{report['chip']}）")
    add(f"- 工作树 HEAD / 分支：{report['git_head']} / {report['git_branch']}")
    add(f"- 引擎二进制：{report['exe']}（sha256 {report['exe_sha256']}，运行时零 Python 依赖；Python 仅用于外部验收/参考比较）")
    add(f"- 只读模型源：{report['model_dir']}（前后文件清单/大小/mtime/小文件 SHA-256 不变：{report['readonly_source_unchanged']}）")
    add(f"- 独立参考：官方 PyTorch FP32 `{report['official_reference_dir']}`；W4A16 同源 CPU FP32 反量化 `{report['w4_reference_dir']}`")
    add(f"- 输入版本 input_version（/props.weight_source_sha256）：`{report['input_version']}`")
    add(f"- 运行设备 device（/props.quant_selection.device）：`{report['device']}`")
    add(f"- 缓存根：{report['cache_root']}（由只读 t23-cache 克隆，随后由真实引擎准备各档）")
    add(f"- 检查汇总：{report['summary']['checks']} checks / {report['summary']['failures']} failures；子进程退出码记录：{report['summary']['exit_codes']}")
    add()
    add("## 结论与实现语义")
    add()
    add("- WeMM 私有 ANE 的 `ane_quant_implemented_profiles` 纳入四个真实可执行档位：`ane-fp16+cpu-fp32`、`ane-w8a16+cpu-fp32`、`ane-w8a8+cpu-fp32`、`ane-w4a16+cpu-fp32`；Core ML EmbeddingGemma 2 的 implemented 集合保持 `{fp16}`，既有 auto 契约未改动。")
    add("- `--ane-quant auto` 复用 T32 记录/阈值规则：先按 backend、model、只读 input_version 过滤，WeMM 额外按运行时 device 过滤；按实际 `effective_profile` 去重分组；逐记录检查 finite、L2 归一化、逐桶逐维标记、参考类型与余弦门限（FP16 官方 ≥0.999；W8A16/W8A8 官方 ≥0.995；W4A16 同源 CPU FP32 反量化 ≥0.995）及正性能数据；在已实现的合格候选中按最高实测吞吐选档，平局取较低 p50 再按档位名。")
    add("- 选中真实量化档位后，引擎按该档位实际模式准备/加载权重与私有 ANE 内核，元数据 `requested_quant=auto`、`effective_profile/profile` 为实际档位、`weight_*` 为实际精度/存储；auto 缓存条目放在实际档位根目录下但 key/index/manifest 均带 `requested_quant=auto`，与显式档位隔离。")
    add("- 无记录/空记录/设备不匹配/后端或源版本不匹配/精度不达标/损坏记录项/仅有未实现档位名时，稳定回退保真基线 `ane-fp16+cpu-fp32` 并报告原因；语法损坏或缺失的 records 文件仍按 T32 契约在监听前退出码 1 拒绝。")
    add()
    add("## CLI 逐项输入 / 预期 / 实际")
    add()
    add("| 输入（真实 ghost-ane-embed 进程） | 预期 | 实际 | 结果 |")
    add("| --- | --- | --- | --- |")
    for c in report["checks"]:
        if c["id"].startswith("cli."):
            add(f"| `{c.get('input', c['id'])}` | {c['expected']} | {c['actual']} | {'PASS' if c['pass'] else 'FAIL'} |")
    add()
    add("## 显式档位精度与性能实测（选档记录来源）")
    add()
    add("所有档位使用同一只读源、同一 3 条文本 × 5 个 MRL 维度精度用例和同一性能负载（单条 40 次、数组批量 3 条 × 20 次，已预热）。记录值直接来自下表的本次真实进程实测，不是复用其他后端或历史数据。")
    add()
    add("| 档位 | requested / effective | 权重/激活精度 | 参考 / 门限 | 最小余弦 | 精度通过 | 最大 L2 误差 | 单条 p50 ms | 批量 3 条 p50 ms | 有效吞吐 vectors/s | tokens/s | cache（冷/热） | 峰值 RSS MB | ANE layers/kernels | 退出码 |")
    add("| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- | ---: |")
    for prof in PROFILES:
        run = report["explicit"][prof["key"]]
        summary = min_max_summary(run)
        perf = run.get("perf", {})
        prep = run.get("prepared", {})
        add(f"| {prof['mode']} | {run.get('requested_quant')} / {run.get('effective_profile')} | {prof['weight_precision']} / {prof['activation_precision']} | {prof['reference_name']} ≥ {prof['threshold']} | {summary['min_cosine']:.9f} | {summary['passed']}/{summary['cases']} | {summary['max_norm_error']:.6f} | {fmt_ms(perf.get('single', {}).get('wall_ms', {}).get('p50'))} | {fmt_ms(perf.get('batch', {}).get('wall_ms', {}).get('p50'))} | {perf.get('batch', {}).get('effective_vectors_per_second', 0.0):.3f} | {perf.get('batch', {}).get('effective_tokens_per_second', 0.0):.1f} | hit={prep.get('cache_hit')} status={prep.get('cache_status')} key={short_hex(prep.get('cache_key'))} | {prep.get('peak_rss_mb', '')} | 24/{prof['ane_kernels']} | {run.get('exit_code')} |")
    add()
    add("### 精度逐项（输入 / 预期 / 实际）")
    add()
    add("每格为 `余弦 / L2 误差 / 字段匹配`；完整逐项记录（含 HTTP 响应与每维输出）见 JSON 与 responses 文件。预期：HTTP 200、对应维度、有限值、L2 误差 ≤0.005、余弦达到该档门限、元数据档位/精度字段一致。")
    add()
    header = "| 输入（case__dim） | " + " | ".join(f"{p['key']}（≥{p['threshold']}）" for p in PROFILES) + " | 自动回退 fp16 |"
    add(header)
    add("| --- | " + " | ".join(["---"] * (len(PROFILES) + 1)) + " |")
    fallback_run = report["auto"]["auto-no-records"]
    for case in report["cases"]:
        for dim in DIMS:
            key = f"{case['id']}__{dim}"
            cells = []
            for prof in PROFILES:
                row = next((r for r in report["explicit"][prof["key"]].get("reference_vectors", [])
                            if r["case"] == case["id"] and r["dimensions_requested"] == dim), None)
                if row and isinstance(row.get("actual"), dict) and "cosine_primary_reference" in row["actual"]:
                    a = row["actual"]
                    cells.append(f"{a['cosine_primary_reference']:.6f} / {a['l2_norm_error']:.2e} / {'o' if a.get('fields_ok') else 'x'}")
                else:
                    cells.append("FAIL")
            row = next((r for r in fallback_run.get("reference_vectors", [])
                        if r["case"] == case["id"] and r["dimensions_requested"] == dim), None)
            if row and isinstance(row.get("actual"), dict) and "cosine_primary_reference" in row["actual"]:
                a = row["actual"]
                cells.append(f"{a['cosine_primary_reference']:.6f} / {a['l2_norm_error']:.2e} / {'o' if a.get('fields_ok') else 'x'}")
            else:
                cells.append("FAIL")
            add(f"| {key} | " + " | ".join(cells) + " |")
    add()
    add("## 自动选档与回退联验矩阵")
    add()
    add("| 场景 / 输入 records | 预期选择 | 实际 requested / effective / decision / reason / selected | 记录计数（总/匹配/唯一/拒绝） | 缓存根 / 状态 / key | 最小余弦 | 结果 |")
    add("| --- | --- | --- | --- | --- | ---: | --- |")
    for rid, meta in report["auto_entries"]:
        run = report["auto"][rid]
        sel = selection_summary(run)
        summary = min_max_summary(run)
        prep = run.get("prepared", {})
        actual_sel = f"{run.get('requested_quant')} / {run.get('effective_profile')} / {sel.get('decision')} / {sel.get('reason')} / {sel.get('selected_profile')}"
        counts = f"{sel.get('records_total')}/{sel.get('matching_records')}/{sel.get('unique_profiles')}/{len(sel.get('rejected', []))}"
        cache = f"{BY_EFFECTIVE.get(run.get('effective_profile'), {}).get('root', '?')} / {prep.get('cache_status')} / {short_hex(prep.get('cache_key'))}"
        passed = meta.get("pass", False)
        add(f"| {meta['label']} | {meta['expected']} | {actual_sel} | {counts} | {cache} | {summary['min_cosine']:.9f} | {'PASS' if passed else 'FAIL'} |")
    add()
    add("### 选中/回退后的精度与显式一致性")
    add()
    add("| 运行 | 实际档位 | 参考 / 门限 | 精度通过 | 最小余弦 | 最大 L2 误差 | 与显式同档最大绝对差 | 说明 |")
    add("| --- | --- | --- | ---: | ---: | ---: | ---: | --- |")
    for rid, run in report["auto"].items():
        prof = BY_EFFECTIVE.get(run.get("effective_profile"))
        if not prof:
            continue
        summary = min_max_summary(run)
        comp = report["auto_comparisons"].get(rid, {})
        maxdiff = comp.get("max_abs_diff_vs_explicit")
        diff_str = f"{maxdiff:.3e}" if isinstance(maxdiff, (int, float)) else "-"
        add(f"| {rid} | {prof['effective']} | {prof['reference_name']} ≥ {prof['threshold']} | {summary['passed']}/{summary['cases']} | {summary['min_cosine']:.9f} | {summary['max_norm_error']:.6f} | {diff_str} | {comp.get('note', '')} |")
    add()
    add("## 档位、缓存键与索引/manifest 隔离")
    add()
    add("| 实际档位 | cache root | 显式 key（index 文件名前缀） | auto key（index 文件名前缀） | key 不同 | auto index requested/profile | auto manifest requested / profile / effective_profile / weight_storage | 结果 |")
    add("| --- | --- | --- | --- | ---: | --- | --- | --- |")
    for prof in PROFILES:
        ci = report["cache_isolation"][prof["key"]]
        add(f"| {prof['effective']} | {prof['root']} | {short_hex(ci['explicit_key'])} ({short_hex(ci['explicit_index_file'], 18)}) | {short_hex(ci['auto_key'])} ({short_hex(ci['auto_index_file'], 18)}) | {ci['key_distinct']} | {ci['auto_index_requested']} / {ci['auto_index_profile']} | {ci['auto_manifest_requested']} / {ci['auto_manifest_profile']} / {ci['auto_manifest_effective']} / {prof['manifest_weight_storage']} | {'PASS' if ci['pass'] else 'FAIL'} |")
    add()
    add("- auto 4 个实际档位 key 两两不同：" + str(report["cache_summary"]["auto_keys_distinct_all"]))
    add("- auto 4 个实际档位签名与对应显式档位在 64/128/256/512/1024 五维均不同：" + str(report["cache_summary"]["auto_signatures_differ_from_explicit_all_dims"]))
    add("- auto 选中 fp16 与 auto 回退 fp16 共用同一 auto key/IndexSignature（同实际档位同 requested_quant=auto），且均不同于显式 fp16：" + str(report["cache_summary"]["auto_fp16_fallback_key_equal"]))
    add()
    add("## IndexSignature 隔离（五维 MRL）")
    add()
    add("| 维度 | explicit fp16 | auto fp16（选中与回退相同） | explicit w8a16 | auto w8a16 | explicit w8a8 | auto w8a8 | explicit w4a16 | auto w4a16 | 对应 auto≠explicit | 四个 auto 两两不同 |")
    add("| ---: | --- | --- | --- | --- | --- | --- | --- | --- | ---: | ---: |")
    for dim in DIMS:
        ds = str(dim)
        e = {p["key"]: report["signatures"]["explicit"][p["key"]]["index_signatures"].get(ds) for p in PROFILES}
        a = {p["key"]: report["signatures"]["auto_selected"][p["key"]]["index_signatures"].get(ds) for p in PROFILES}
        diff_ok = all(e[p["key"]] and a[p["key"]] and e[p["key"]] != a[p["key"]] for p in PROFILES)
        distinct = len({a[p["key"]] for p in PROFILES}) == 4 and all(a[p["key"]] for p in PROFILES)
        add(f"| {dim} | {short_hex(e['fp16'])} | {short_hex(a['fp16'])} | {short_hex(e['w8a16'])} | {short_hex(a['w8a16'])} | {short_hex(e['w8a8'])} | {short_hex(a['w8a8'])} | {short_hex(e['w4a16'])} | {short_hex(a['w4a16'])} | {diff_ok} | {distinct} |")
    add()
    add("完整 64-hex 签名、preimage 与逐档字段见 [t53d-wemm-auto.json](t53d-wemm-auto.json)。")
    add()
    add("## 记录文件与负例夹具（可重放）")
    add()
    add("均保存在 `docs/evidence/t53d-records/`：")
    add("- `wemm-measured-records.json`：四个显式档位本次实测精度/性能记录（auto 正例全量输入）。")
    add("- `wemm-select-{fp16,w8a16,w8a8,w4a16}.json`：仅保留单一档位记录的强制选择正例。")
    add("- `wemm-empty-records.json`、`wemm-device-mismatch.json`、`wemm-backend-mismatch.json`、`wemm-input-version-mismatch.json`、`wemm-accuracy-fail.json`、`wemm-damaged-records.json`、`wemm-unimplemented-alias.json`：合法 JSON 但应回退/不借用的场景。")
    add("- `wemm-malformed.json`、`wemm-bad-format.json`：语法/格式损坏文件，服务启动前 exit 1 拒绝。")
    add()
    add("## 未决风险与范围")
    add()
    add("- 本证据覆盖 WeMM 0.9B 官方 BF16 safetensors + 64-token 短桶的真实 auto 选档/回退/隔离；其他源格式（GGUF/MLX）、长序列桶与媒体塔不在 T53d 新增范围，沿用对应工单证据。")
    add("- 选档记录中的性能值来自本次同机同负载实测，是描述性数据而非绝对上限；系统负载会改变数值，但选择规则始终以记录中的实测吞吐/时延为准。")
    add("- 未执行任何 git add/commit/push；所有真实引擎子进程按精确 PID SIGTERM 并 wait 回收。")
    add()
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--official-reference-dir", required=True)
    ap.add_argument("--w4-reference-dir", required=True)
    ap.add_argument("--cache-root", required=True)
    ap.add_argument("--evidence-dir", required=True)
    ap.add_argument("--records-dir", default="")
    ap.add_argument("--prefix", default="t53d-wemm-auto")
    ap.add_argument("--home", default="/tmp/ghostane-t53d-home")
    ap.add_argument("--tmpdir", default="/tmp/ghostane-t53d-tmp")
    args = ap.parse_args()

    exe = str(Path(args.exe).resolve())
    model_dir = Path(args.model_dir).resolve()
    cache_root = Path(args.cache_root).resolve()
    evidence_dir = Path(args.evidence_dir).resolve()
    records_dir = Path(args.records_dir).resolve() if args.records_dir else evidence_dir / "t53d-records"
    official_ref_dir = Path(args.official_reference_dir).resolve()
    w4_ref_dir = Path(args.w4_reference_dir).resolve()
    home = str(Path(args.home))
    tmpdir = str(Path(args.tmpdir))
    for d in (Path(home), Path(tmpdir), evidence_dir, records_dir, cache_root):
        d.mkdir(parents=True, exist_ok=True)
    env = base_env(home, tmpdir)
    repo_root = Path(__file__).resolve().parents[2]
    git_head = subprocess.check_output(["git", "-C", str(repo_root), "rev-parse", "HEAD"], text=True).strip()
    git_branch = subprocess.check_output(["git", "-C", str(repo_root), "rev-parse", "--abbrev-ref", "HEAD"], text=True).strip()

    print(f"[T53d] exe={exe} model={model_dir} cache={cache_root} evidence={evidence_dir}", flush=True)
    official_manifest, cases, official_refs = load_references(official_ref_dir)
    w4_manifest, cases_w4, w4_refs = load_references(w4_ref_dir)
    assert [c["id"] for c in cases] == [c["id"] for c in cases_w4]
    references_by_kind = {"official": official_refs, "w4_dequant": w4_refs}
    source_before = snapshot_tree(model_dir, hash_files=True)
    checks = []
    explicit = {}
    auto = {}
    auto_scenario_meta = {}
    auto_comparisons = {}
    responses_all = {}

    report = {
        "task": "T53d private ANE auto quantization acceptance",
        "collected_at_utc": now_utc(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "chip": subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip(),
        "python": sys.version,
        "git_head": git_head,
        "git_branch": git_branch,
        "exe": exe,
        "exe_sha256": sha256_file(Path(exe)),
        "model_dir": str(model_dir),
        "cache_root": str(cache_root),
        "official_reference_dir": str(official_ref_dir),
        "w4_reference_dir": str(w4_ref_dir),
        "records_dir": str(records_dir),
        "cases": cases,
        "dims": DIMS,
        "checks": checks,
    }

    def cli_check(cid, cli_args, expected, passed_fn, expected_exit, input_override=None):
        res = run_cli(exe, cli_args, env, timeout=60.0)
        passed, detail = passed_fn(res)
        actual = f"exit={res['exit_code']}; {detail}"
        checks.append({"id": cid, "input": input_override or ("ghost-ane-embed " + " ".join(cli_args)),
                       "expected": expected, "actual": actual, "pass": bool(passed and res["exit_code"] == expected_exit)})
        print(f"[{'PASS' if checks[-1]['pass'] else 'FAIL'}] {cid}: {actual[:300]}", flush=True)
        return res

    help_res = cli_check(
        "cli.help", ["--help"],
        "exit 0; help documents four WeMM auto profiles, device match, requested_quant=auto cache isolation and records option",
        lambda r: (all(n in r["output"] for n in ("ane-fp16+cpu-fp32", "ane-w8a16+cpu-fp32", "ane-w8a8+cpu-fp32",
                                                  "ane-w4a16+cpu-fp32", "device", "requested_quant=auto",
                                                  "--ane-quant-records")), "help contains T53d contract"),
        0)
    (evidence_dir / f"{args.prefix}.help.txt").write_text(help_res["output"], encoding="utf-8")
    cli_check("cli.auto_version", ["--ane-quant", "auto", "--version"], "exit 0", lambda r: (r["exit_code"] == 0, "auto accepted in CLI parsing"), 0)
    cli_check("cli.unknown_mode", ["--ane-quant", "bogus", "--version"], "exit 2; unknown --ane-quant value",
              lambda r: ("invalid value for '--ane-quant'" in r["output"], "unknown rejected"), 2)
    cli_check("cli.missing_mode_value", ["--ane-quant"], "exit 2; missing --ane-quant value",
              lambda r: ("--ane-quant" in r["output"], "missing value rejected"), 2)
    cli_check("cli.records_selfcheck", ["--ane-quant", "auto", "--ane-quant-records", "/tmp/x", "--self-check", "-m", str(model_dir)],
              "exit 2; --ane-quant-records is serving-only",
              lambda r: ("only valid in serving mode" in r["output"], "serving-only rejected"), 2)

    print("[T53d] explicit profile measurements", flush=True)
    for prof in PROFILES:
        rid = f"explicit-{prof['key']}"
        run, resps = collect_run(
            rid, exe, str(model_dir), str(cache_root), ["--ane-quant", prof["mode"]],
            evidence_dir / f"{args.prefix}.{rid}.log", env, cases, references_by_kind[prof["reference"]],
            prof, prof["mode"], perf=True)
        explicit[prof["key"]] = run
        responses_all[rid] = resps
        validate_run(checks, run, prof, prof["mode"], rid, explicit_mode=True)
        perf = run.get("perf", {})
        perf_ok = (perf.get("single", {}).get("ok") is True and perf.get("batch", {}).get("ok") is True and
                   perf.get("batch", {}).get("vectors", 0) > 0 and
                   perf.get("batch", {}).get("effective_vectors_per_second", 0) > 0)
        single_srv = perf.get("single", {}).get("server", {})
        batch_srv = perf.get("batch", {}).get("server", {})
        ane_ok = (single_srv.get("ane_layers") == [24] and single_srv.get("ane_kernels") == [prof["ane_kernels"]] and
                  batch_srv.get("ane_layers") == [24] and batch_srv.get("ane_kernels") == [prof["ane_kernels"]] and
                  single_srv.get("profile") == [prof["effective"]] and batch_srv.get("profile") == [prof["effective"]])
        add_check(checks, rid + ".perf", f"40 single + 20 batch(3) ok; server logs show 24 ANE layers and {prof['ane_kernels']} kernels/request",
                  {"single_ok": perf.get("single", {}).get("ok"), "batch_ok": perf.get("batch", {}).get("ok"),
                   "p50_ms": perf.get("single", {}).get("wall_ms", {}).get("p50"),
                   "batch_vectors_per_s": perf.get("batch", {}).get("effective_vectors_per_second"),
                   "ane_layers": single_srv.get("ane_layers"), "ane_kernels": single_srv.get("ane_kernels"),
                   "profile": single_srv.get("profile")}, perf_ok and ane_ok)
        cache = run.get("cache", {})
        manifest = cache.get("manifest", {})
        idx = cache.get("index", {})
        manifest_ok = (cache.get("found") and idx.get("requested_quant") == prof["mode"] and
                       idx.get("profile") == prof["manifest_profile"] and
                       manifest.get("requested_quant") == prof["mode"] and
                       manifest.get("profile") == prof["manifest_profile"] and
                       manifest.get("effective_profile") == prof["effective"] and
                       manifest.get("weight_precision") == prof["weight_precision"] and
                       manifest.get("activation_precision") == prof["activation_precision"] and
                       manifest.get("weight_quantization") == prof["weight_quantization"] and
                       manifest.get("weight_storage") == prof["manifest_weight_storage"])
        add_check(checks, rid + ".manifest", "explicit manifest/index requested_quant/profile/effective/weight fields match actual mode",
                  {"index": idx, "manifest": {k: manifest.get(k) for k in ("requested_quant", "profile", "effective_profile", "weight_precision", "activation_precision", "weight_quantization", "weight_storage")}}, manifest_ok)

    print("[T53d] auto no-records fidelity fallback", flush=True)
    fp16 = BY_KEY["fp16"]
    fallback_sel = {"decision": "fallback-original", "reason": "no-records-source", "records_provided": False,
                    "records_total": 0, "matching_records": 0, "unique_profiles": 0,
                    "qualified_profiles": [], "rejected_count": 0, "selected_is_null": True,
                    "detail_contains": ["no --ane-quant-records source provided"]}
    no_rec, no_rec_resps = collect_run(
        "auto-no-records", exe, str(model_dir), str(cache_root), ["--ane-quant", "auto"],
        evidence_dir / f"{args.prefix}.auto-no-records.log", env, cases, official_refs, fp16, "auto",
        selection_expect=fallback_sel)
    auto["auto-no-records"] = no_rec
    responses_all["auto-no-records"] = no_rec_resps
    validate_run(checks, no_rec, fp16, "auto", "auto-no-records", selection_expect=fallback_sel)
    props = no_rec.get("props") or {}
    sel = props.get("quant_selection") or {}
    device = sel.get("device", "")
    input_version = props.get("weight_source_sha256", "")
    add_check(checks, "auto-no-records.identity", "quant_selection carries runtime device + same 64-hex input_version as props.weight_source_sha256",
              {"device": device, "input_version": input_version, "selection_input_version": sel.get("input_version")},
              bool(device) and len(input_version) == 64 and sel.get("input_version") == input_version and
              props.get("requested_quant") == "auto" and props.get("effective_profile") == fp16["effective"])
    add_check(checks, "auto-no-records.fallback_cache", "auto fp16 fallback cold prepares T32 auto fp16 namespace (wemm-ane-fp16, requested_quant=auto)",
              {"cache_key": (no_rec.get("prepared") or {}).get("cache_key"), "cache_hit": (no_rec.get("prepared") or {}).get("cache_hit"),
               "cache_status": (no_rec.get("prepared") or {}).get("cache_status"),
               "manifest_requested": no_rec.get("cache", {}).get("manifest", {}).get("requested_quant"),
               "manifest_profile": no_rec.get("cache", {}).get("manifest", {}).get("profile")},
              (no_rec.get("prepared") or {}).get("cache_hit") == "false" and
              no_rec.get("cache", {}).get("manifest", {}).get("requested_quant") == "auto" and
              no_rec.get("cache", {}).get("manifest", {}).get("profile") == "ane-fp16")
    auto_scenario_meta["auto-no-records"] = {
        "label": "无 records 源（--ane-quant auto，不传 records）",
        "expected": "fallback-original / no-records-source / ane-fp16+cpu-fp32 / auto fp16 冷缓存",
        "pass": all(c["pass"] for c in checks if c["id"].startswith("auto-no-records")),
    }

    print("[T53d] building records and replayable fixtures", flush=True)
    records = [make_record(prof, explicit[prof["key"]], input_version, device) for prof in PROFILES]
    qualified = [r for r in records if record_qualifies(r)]
    ordered = expected_order(qualified)
    qualified_profiles = [r["effective_profile"] for r in ordered]
    expected_fastest = qualified_profiles[0] if qualified_profiles else fp16["effective"]
    add_check(checks, "records.four_qualified", "all four measured records qualify against their own reference thresholds",
              {"records": len(records), "qualified": qualified_profiles,
               "min_cosines": {r["effective_profile"]: r["accuracy"]["min_cosine"] for r in records},
               "throughputs": {r["effective_profile"]: r["performance"]["throughput_vectors_per_second"] for r in records}},
              len(qualified) == 4)
    measured_path = records_dir / "wemm-measured-records.json"
    write_json(measured_path, record_document(records))
    select_paths = {}
    for prof in PROFILES:
        p = records_dir / f"wemm-select-{prof['key']}.json"
        write_json(p, record_document([next(r for r in records if r["effective_profile"] == prof["effective"])]))
        select_paths[prof["key"]] = p
    empty_path = records_dir / "wemm-empty-records.json"
    write_json(empty_path, record_document([]))
    device_mismatch_path = records_dir / "wemm-device-mismatch.json"
    dev_bad = [dict(r, device=DEVICE_PLACEHOLDER) for r in records]
    write_json(device_mismatch_path, record_document(dev_bad))
    backend_mismatch_path = records_dir / "wemm-backend-mismatch.json"
    gemma_record = {
        "backend": "gemma-coreml", "model": "embeddinggemma-2", "input_version": input_version,
        "requested_quant": "original", "effective_profile": "fp16", "device": device,
        "accuracy": {"min_cosine": 0.9999, "reference": "official-pytorch-fp32", "finite": True,
                     "l2_normalized": True, "per_bucket_dimension_checked": True},
        "performance": {"p50_latency_ms": 0.1, "throughput_vectors_per_second": 99999.0},
    }
    write_json(backend_mismatch_path, record_document([gemma_record]))
    version_mismatch_path = records_dir / "wemm-input-version-mismatch.json"
    ver_bad = [dict(r, input_version="f" * 64) for r in records]
    write_json(version_mismatch_path, record_document(ver_bad))
    accuracy_fail_path = records_dir / "wemm-accuracy-fail.json"
    acc_bad = []
    for r in records:
        rr = json.loads(json.dumps(r))
        eff = r["effective_profile"]
        rr["accuracy"]["min_cosine"] = 0.9989 if eff == fp16["effective"] else 0.9949
        acc_bad.append(rr)
    write_json(accuracy_fail_path, record_document(acc_bad))
    damaged_path = records_dir / "wemm-damaged-records.json"
    damaged = []
    for prof in PROFILES:
        rr = json.loads(json.dumps(next(r for r in records if r["effective_profile"] == prof["effective"])))
        if prof["key"] == "fp16":
            rr.pop("accuracy", None)
        elif prof["key"] == "w8a16":
            rr.pop("performance", None)
        elif prof["key"] == "w8a8":
            rr["performance"]["p50_latency_ms"] = 0.0
        else:
            rr["accuracy"]["finite"] = False
            rr["accuracy"]["l2_normalized"] = False
        damaged.append(rr)
    write_json(damaged_path, record_document(damaged))
    alias_path = records_dir / "wemm-unimplemented-alias.json"
    alias_rec = {
        "backend": "wemm-private-ane", "model": "wemm-embedding-omni-0.9b", "input_version": input_version,
        "requested_quant": "w4a16", "effective_profile": "w4a16", "device": device,
        "accuracy": {"min_cosine": 0.9999, "reference": "same-source-cpu-fp32-dequantized", "finite": True,
                     "l2_normalized": True, "per_bucket_dimension_checked": True},
        "performance": {"p50_latency_ms": 0.1, "throughput_vectors_per_second": 99999.0},
    }
    write_json(alias_path, record_document([alias_rec]))
    malformed_path = records_dir / "wemm-malformed.json"
    malformed_path.write_text("{this is not valid JSON", encoding="utf-8")
    bad_format_path = records_dir / "wemm-bad-format.json"
    write_json(bad_format_path, {"format": "wrong-format", "records": []})

    missing_path = Path(tmpdir) / "t53d-records-that-do-not-exist.json"
    if missing_path.exists():
        missing_path.unlink()
    for cid, path, needle, desc in (
        ("cli.records_missing", missing_path, "cannot read quant records file", "missing records file exits 1 before listen"),
        ("cli.records_malformed", malformed_path, "invalid quant records JSON", "malformed JSON records file exits 1 before listen"),
        ("cli.records_bad_format", bad_format_path, "format", "wrong records format exits 1 before listen"),
    ):
        cli_args = ["-m", str(model_dir), "--host", "127.0.0.1", "--port", str(reserve_port()),
                    "--cache-dir", str(cache_root), "--ane-quant", "auto", "--ane-quant-records", str(path)]
        cli_check(cid, cli_args, "exit 1; " + desc + "; no listening",
                  lambda r, needle=needle: (needle in r["output"] and "listening on" not in r["output"], f"error contains {needle!r}; listening={'listening on' in r['output']}"),
                  1)

    print("[T53d] auto full measured records selection", flush=True)
    fast_prof = BY_EFFECTIVE[expected_fastest]
    full_sel = {
        "decision": "selected" if qualified else "fallback-original",
        "reason": "fastest-qualified-profile" if qualified else "no-qualified-profiles",
        "input_version": input_version, "device": device, "records_provided": True,
        "records_total": 4, "matching_records": 4, "unique_profiles": 4,
        "qualified_profiles": qualified_profiles, "rejected_count": 4 - len(qualified),
        "selected_profile": expected_fastest if qualified else None,
        "selected_is_null": not qualified,
    }
    full_run, full_resps = collect_run(
        "auto-full-measured", exe, str(model_dir), str(cache_root),
        ["--ane-quant", "auto", "--ane-quant-records", str(measured_path)],
        evidence_dir / f"{args.prefix}.auto-full-measured.log", env, cases, references_by_kind[fast_prof["reference"]],
        fast_prof, "auto", selection_expect=full_sel, evidence_dir=evidence_dir,
        ioreg_prefix=args.prefix + ".selected-" + fast_prof["key"])
    auto["auto-full-measured"] = full_run
    responses_all["auto-full-measured"] = full_resps
    full_ok = validate_run(checks, full_run, fast_prof, "auto", "auto-full-measured", selection_expect=full_sel)
    full_prep = full_run.get("prepared", {})
    full_expect_hit = fast_prof["key"] == "fp16"
    full_cache_ok = ((full_prep.get("cache_hit") == "true" and full_prep.get("cache_status") == "hit") if full_expect_hit
                     else (full_prep.get("cache_hit") == "false" and full_prep.get("cache_status") == "miss_prepared"))
    add_check(checks, "auto-full-measured.cache_behavior",
              "full-record run hits auto fp16 if fp16 is fastest, otherwise freshly prepares its own auto cache key under the actual quantized mode root",
              {"effective": fast_prof["effective"], "cache_hit": full_prep.get("cache_hit"),
               "cache_status": full_prep.get("cache_status"), "cache_key": full_prep.get("cache_key")}, full_cache_ok)
    sel_got = selection_summary(full_run)
    order_ok = sel_got["qualified_profiles"] == qualified_profiles
    add_check(checks, "auto-full-measured.fastest", "qualified candidates sorted by measured throughput desc, p50 asc, profile asc; fastest selected",
              {"expected_fastest": expected_fastest, "actual_order": sel_got["qualified_profiles"],
               "candidates": sel_got["qualified_candidates"]}, order_ok and sel_got["selected_profile"] == expected_fastest)
    by_eff = {r["effective_profile"]: r for r in records}
    cand_metrics_ok = bool(sel_got["qualified_candidates"]) and all(
        isinstance(c, dict) and c.get("effective_profile") in by_eff and
        abs(float(c.get("p50_latency_ms", -1)) - float(by_eff[c["effective_profile"]]["performance"]["p50_latency_ms"])) < 1e-9 and
        abs(float(c.get("throughput_vectors_per_second", -1)) - float(by_eff[c["effective_profile"]]["performance"]["throughput_vectors_per_second"])) < 1e-9 and
        c.get("request_names") == [by_eff[c["effective_profile"]]["requested_quant"]]
        for c in sel_got["qualified_candidates"])
    add_check(checks, "auto-full-measured.record_metrics", "quant_selection candidates replay measured p50/throughput and requested_quant provenance exactly",
              {"candidates": sel_got["qualified_candidates"]}, cand_metrics_ok)
    if isinstance(full_run.get("ioreg"), dict):
        ioreg_ok = any(bool(v.get("matched_process_client")) for v in full_run["ioreg"].values() if isinstance(v, dict))
        add_check(checks, "auto-full-measured.ioreg_ane", "ioreg H11ANEIn/H1xANELoadBalancer shows IOUserClientCreator for exact selected auto PID",
                  {cls: {"matched_process_client": v.get("matched_process_client"), "pid": v.get("pid")} for cls, v in full_run["ioreg"].items()}, ioreg_ok)
        full_ok = full_ok and ioreg_ok
    keys_ok, diff = compare_values(full_run, explicit[fast_prof["key"]])
    auto_comparisons["auto-full-measured"] = {"explicit_run": f"explicit-{fast_prof['key']}", "max_abs_diff_vs_explicit": diff,
                                              "note": f"selected fastest {fast_prof['key']}; auto output matches explicit same profile"}
    add_check(checks, "auto-full-measured.matches_explicit", "auto selected output equals explicit same-profile output (max abs diff <= 1e-5)",
              {"max_abs_diff": diff}, keys_ok and diff <= 1e-5)
    auto_scenario_meta["auto-full-measured"] = {
        "label": "全量实测记录（4 档合格，自动选最快）`wemm-measured-records.json`",
        "expected": f"selected / {expected_fastest}（4 档按实测吞吐排序）", "pass": bool(full_ok and keys_ok and diff <= 1e-5 and order_ok),
    }

    print("[T53d] auto selection for each of the four actual profiles", flush=True)
    auto_selected_runs = {}
    warm_runs = {}
    auto_cache_initial = {"fp16": True}
    if fast_prof["key"] != "fp16":
        auto_cache_initial[fast_prof["key"]] = True
    for prof in PROFILES:
        key = prof["key"]
        sel_path = select_paths[key]
        exp = {
            "decision": "selected", "reason": "fastest-qualified-profile", "selected_profile": prof["effective"],
            "input_version": input_version, "device": device, "records_provided": True,
            "records_total": 1, "matching_records": 1, "unique_profiles": 1,
            "qualified_profiles": [prof["effective"]], "rejected_count": 0, "selected_is_null": False,
        }
        rid = f"auto-select-{key}"
        preexisting = auto_cache_initial.get(key, False)
        run, resps = collect_run(
            rid, exe, str(model_dir), str(cache_root),
            ["--ane-quant", "auto", "--ane-quant-records", str(sel_path)],
            evidence_dir / f"{args.prefix}.{rid}.log", env, cases, references_by_kind[prof["reference"]],
            prof, "auto", selection_expect=exp)
        auto[rid] = run
        auto_selected_runs[key] = run
        responses_all[rid] = resps
        validate_run(checks, run, prof, "auto", rid, selection_expect=exp)
        got = selection_summary(run)
        add_check(checks, rid + ".candidate", f"single-record replay selects exactly {prof['effective']}",
                  {"qualified": got["qualified_profiles"], "selected": got["selected_profile"]}, got["qualified_profiles"] == [prof["effective"]] and got["selected_profile"] == prof["effective"])
        prep = run.get("prepared", {})
        if preexisting:
            cache_ok = prep.get("cache_hit") == "true" and prep.get("cache_status") == "hit"
            exp_cache = "auto cache hit (prepared by earlier auto run, same auto key)"
        else:
            cache_ok = prep.get("cache_hit") == "false" and prep.get("cache_status") == "miss_prepared"
            exp_cache = "fresh auto cache miss_prepared under actual profile root (explicit cache is separate)"
        add_check(checks, rid + ".auto_cache", exp_cache,
                  {"cache_hit": prep.get("cache_hit"), "cache_status": prep.get("cache_status"),
                   "cache_key": prep.get("cache_key"), "root": run.get("cache", {}).get("root")}, cache_ok)
        if not preexisting:
            auto_cache_initial[key] = True
            wid = f"auto-select-{key}-warm"
            warm, wresps = collect_run(
                wid, exe, str(model_dir), str(cache_root),
                ["--ane-quant", "auto", "--ane-quant-records", str(sel_path)],
                evidence_dir / f"{args.prefix}.{wid}.log", env, cases, references_by_kind[prof["reference"]],
                prof, "auto", selection_expect=exp)
            auto[wid] = warm
            warm_runs[key] = warm
            responses_all[wid] = wresps
            validate_run(checks, warm, prof, "auto", wid, selection_expect=exp)
            wprep = warm.get("prepared", {})
            add_check(checks, wid + ".hit", "same auto cache key warm hit with exit 0",
                      {"cache_hit": wprep.get("cache_hit"), "key_equal": wprep.get("cache_key") == prep.get("cache_key"),
                       "cache_key": wprep.get("cache_key")},
                      wprep.get("cache_hit") == "true" and wprep.get("cache_status") == "hit" and
                      wprep.get("cache_key") == prep.get("cache_key"))
            keys_ok2, diff2 = compare_values(warm, run)
            add_check(checks, wid + ".stable_output", "warm auto output equals cold auto output (max abs diff <= 1e-5)",
                      {"max_abs_diff": diff2}, keys_ok2 and diff2 <= 1e-5)
            auto_comparisons[wid] = {"explicit_run": f"explicit-{key}", "max_abs_diff_vs_explicit": compare_values(warm, explicit[key])[1],
                                     "note": "warm hit; auto output stable vs cold auto"}
        keys_ok, diff = compare_values(run, explicit[key])
        auto_comparisons[rid] = {"explicit_run": f"explicit-{key}", "max_abs_diff_vs_explicit": diff,
                                 "note": "selected profile auto output matches explicit same profile"}
        add_check(checks, rid + ".matches_explicit", "auto selected output equals explicit same-profile output (max abs diff <= 1e-5)",
                  {"max_abs_diff": diff}, keys_ok and diff <= 1e-5)
        auto_scenario_meta[rid] = {
            "label": f"单档正例 `wemm-select-{key}.json`",
            "expected": f"selected / {prof['effective']}（唯一合格候选）",
            "pass": bool(checks[-1]["pass"] and cache_ok),
        }
        print(f"[T53d] auto select {key}: {got['selected_profile']} cache={prep.get('cache_status')}", flush=True)

    print("[T53d] auto fallback matrix (warm auto-fp16 cache)", flush=True)
    def run_fallback(rid, label, records_path, exp, records_total, matching, unique, rejected_count, rejected_reasons=None, detail_contains=None):
        e = {
            "decision": "fallback-original", "reason": exp["reason"], "selected_profile": None, "selected_is_null": True,
            "input_version": input_version, "device": device, "records_provided": True,
            "records_total": records_total, "matching_records": matching, "unique_profiles": unique,
            "qualified_profiles": [], "rejected_count": rejected_count,
        }
        if rejected_reasons is not None:
            e["rejected_reasons"] = rejected_reasons
        if detail_contains is not None:
            e["detail_contains"] = detail_contains
        run, resps = collect_run(
            rid, exe, str(model_dir), str(cache_root),
            ["--ane-quant", "auto", "--ane-quant-records", str(records_path)],
            evidence_dir / f"{args.prefix}.{rid}.log", env, cases, official_refs, fp16, "auto",
            selection_expect=e)
        auto[rid] = run
        responses_all[rid] = resps
        validate_run(checks, run, fp16, "auto", rid, selection_expect=e)
        prep = run.get("prepared", {})
        add_check(checks, rid + ".fallback_cache", "warm hit on auto-fp16 fidelity fallback entry (unchanged key)",
                  {"cache_hit": prep.get("cache_hit"), "cache_status": prep.get("cache_status"),
                   "key": prep.get("cache_key")},
                  prep.get("cache_hit") == "true" and prep.get("cache_key") == (no_rec.get("prepared") or {}).get("cache_key"))
        keys_ok, diff = compare_values(run, explicit["fp16"])
        auto_comparisons[rid] = {"explicit_run": "explicit-fp16", "max_abs_diff_vs_explicit": diff,
                                 "note": "fallback fidelity output matches explicit fp16"}
        add_check(checks, rid + ".matches_explicit_fp16", "fallback vector equals explicit fp16 (max abs diff <= 1e-5)",
                  {"max_abs_diff": diff}, keys_ok and diff <= 1e-5)
        meta_pass = all(c["pass"] for c in checks if c["id"].startswith(rid))
        auto_scenario_meta[rid] = {"label": label, "expected": exp["expected"], "pass": meta_pass}
        print(f"[T53d] fallback {rid}: {prep.get('cache_status')} pass={meta_pass}", flush=True)
        return run

    run_fallback("auto-empty-records", "空数组 `wemm-empty-records.json`（合法无候选）", empty_path,
                 {"reason": "no-records", "expected": "fallback / no-records / ane-fp16+cpu-fp32 / auto fp16 cache hit"},
                 0, 0, 0, 0)
    run_fallback("auto-device-mismatch", "设备不匹配 `wemm-device-mismatch.json`（device 改为其他设备）", device_mismatch_path,
                 {"reason": "no-matching-records", "expected": "fallback / no-matching-records / ane-fp16+cpu-fp32（不借用他机性能）",
                  "detail_contains": ["device=" + device]},
                 4, 0, 0, 0)
    run_fallback("auto-backend-mismatch", "后端不匹配 `wemm-backend-mismatch.json`（Core ML Gemma 高吞吐记录）", backend_mismatch_path,
                 {"reason": "no-matching-records", "expected": "fallback / no-matching-records / ane-fp16+cpu-fp32（不借用 Core ML 性能）"},
                 1, 0, 0, 0)
    run_fallback("auto-input-version-mismatch", "输入版本不匹配 `wemm-input-version-mismatch.json`", version_mismatch_path,
                 {"reason": "no-matching-records", "expected": "fallback / no-matching-records / ane-fp16+cpu-fp32"},
                 4, 0, 0, 0)
    run_fallback("auto-accuracy-fail", "精度不达标 `wemm-accuracy-fail.json`（四档均低于各自门限）", accuracy_fail_path,
                 {"reason": "no-qualified-profiles", "expected": "fallback / no-qualified-profiles；rejected 四项 accuracy-below-threshold"},
                 4, 4, 4, 4, rejected_reasons={
                     fp16["effective"]: "accuracy-below-threshold",
                     BY_KEY["w8a16"]["effective"]: "accuracy-below-threshold",
                     BY_KEY["w8a8"]["effective"]: "accuracy-below-threshold",
                     BY_KEY["w4a16"]["effective"]: "accuracy-below-threshold",
                 })
    run_fallback("auto-damaged-records", "损坏记录项 `wemm-damaged-records.json`（缺精度/缺性能/零时延/门控失败）", damaged_path,
                 {"reason": "no-qualified-profiles", "expected": "fallback / no-qualified-profiles；rejected 分别为 missing-accuracy、missing-performance、invalid-performance、accuracy-gates-failed"},
                 4, 4, 4, 4, rejected_reasons={
                     fp16["effective"]: "missing-accuracy",
                     BY_KEY["w8a16"]["effective"]: "missing-performance",
                     BY_KEY["w8a8"]["effective"]: "invalid-performance",
                     BY_KEY["w4a16"]["effective"]: "accuracy-gates-failed",
                 })
    run_fallback("auto-unimplemented-alias", "非实际档位名 `wemm-unimplemented-alias.json`（effective_profile=w4a16）", alias_path,
                 {"reason": "no-implemented-profiles", "expected": "fallback / no-implemented-profiles；profile-not-implemented"},
                 1, 1, 1, 1, rejected_reasons={"w4a16": "profile-not-implemented"})

    w4_prof = BY_KEY["w4a16"]
    exp_pri = ["--ane-quant", "w4a16", "--ane-quant-records", str(select_paths["w8a16"])]
    prio, prio_resps = collect_run(
        "explicit-w4a16-ignores-records", exe, str(model_dir), str(cache_root), exp_pri,
        evidence_dir / f"{args.prefix}.explicit-w4a16-ignores-records.log", env, cases, w4_refs, w4_prof, "w4a16")
    auto["explicit-w4a16-ignores-records"] = prio
    responses_all["explicit-w4a16-ignores-records"] = prio_resps
    validate_run(checks, prio, w4_prof, "w4a16", "explicit-w4a16-ignores-records", explicit_mode=True)
    prio["selection"] = {
        "decision": "explicit", "reason": "records-ignored", "selected_profile": None,
        "records_total": 0, "matching_records": 0, "unique_profiles": 0,
        "qualified_candidates": [], "rejected": [],
        "device": None, "input_version": (prio.get("props") or {}).get("weight_source_sha256"),
        "records_source": None,
    }
    same_key = (prio.get("prepared") or {}).get("cache_key") == (explicit["w4a16"].get("prepared") or {}).get("cache_key")
    add_check(checks, "explicit-w4a16-ignores-records.priority",
              "explicit w4a16 ignores faster w8a16 records, reports explicit w4a16, reuses explicit w4 cache key",
              {"requested_quant": (prio.get("props") or {}).get("requested_quant"), "cache_hit": (prio.get("prepared") or {}).get("cache_hit"),
               "key_equal_explicit_w4": same_key},
              same_key and (prio.get("prepared") or {}).get("cache_hit") == "true" and
              "quant_selection" not in (prio.get("props") or {}))
    auto_scenario_meta["explicit-w4a16-ignores-records"] = {
        "label": "显式优先 `--ane-quant w4a16 --ane-quant-records wemm-select-w8a16.json`",
        "expected": "requested_quant=w4a16 / ane-w4a16+cpu-fp32 / 无 quant_selection / 命中显式 w4 缓存",
        "pass": all(c["pass"] for c in checks if c["id"].startswith("explicit-w4a16-ignores-records")),
    }
    keys_ok, diff = compare_values(prio, explicit["w4a16"])
    auto_comparisons["explicit-w4a16-ignores-records"] = {"explicit_run": "explicit-w4a16", "max_abs_diff_vs_explicit": diff, "note": "explicit priority run matches explicit w4a16"}

    print("[T53d] cache/index/signature isolation checks", flush=True)
    cache_isolation = {}
    all_explicit_keys = [(explicit[p["key"]].get("prepared") or {}).get("cache_key") for p in PROFILES]
    all_auto_selected_keys = [(auto_selected_runs[p["key"]].get("prepared") or {}).get("cache_key") for p in PROFILES]
    for prof in PROFILES:
        key = prof["key"]
        er = explicit[key]
        ar = auto_selected_runs[key]
        ec = er.get("cache", {})
        ac = ar.get("cache", {})
        eprep = er.get("prepared", {})
        aprep = ar.get("prepared", {})
        em = ec.get("manifest", {})
        am = ac.get("manifest", {})
        ei = ec.get("index", {})
        ai = ac.get("index", {})
        ci = {
            "root": prof["root"],
            "explicit_root": ec.get("root"), "auto_root": ac.get("root"),
            "explicit_key": eprep.get("cache_key"), "auto_key": aprep.get("cache_key"),
            "explicit_index_file": ec.get("index_file"), "auto_index_file": ac.get("index_file"),
            "key_distinct": bool(eprep.get("cache_key")) and bool(aprep.get("cache_key")) and
                            eprep.get("cache_key") != aprep.get("cache_key") and
                            ec.get("index_file") != ac.get("index_file"),
            "auto_index_requested": ai.get("requested_quant"), "auto_index_profile": ai.get("profile"),
            "auto_manifest_requested": am.get("requested_quant"), "auto_manifest_profile": am.get("profile"),
            "auto_manifest_effective": am.get("effective_profile"),
        }
        auto_meta_ok = (
            bool(ac.get("found")) and bool(ec.get("found")) and
            Path(ec.get("root", "")).name == prof["root"] and Path(ac.get("root", "")).name == prof["root"] and
            ci["key_distinct"] and
            ei.get("requested_quant") == prof["requested"] and ei.get("profile") == prof["manifest_profile"] and
            ai.get("requested_quant") == "auto" and ai.get("profile") == prof["manifest_profile"] and
            am.get("requested_quant") == "auto" and am.get("profile") == prof["manifest_profile"] and
            am.get("effective_profile") == prof["effective"] and
            am.get("weight_precision") == prof["weight_precision"] and
            am.get("activation_precision") == prof["activation_precision"] and
            am.get("weight_quantization") == prof["weight_quantization"] and
            am.get("weight_storage") == prof["manifest_weight_storage"] and
            am.get("cache_key") == aprep.get("cache_key") and am.get("config_sha256") == ei.get("config_sha256") and
            am.get("weights_sha256") == ei.get("weights_sha256") and am.get("kernel_count") == ei.get("kernel_count")
        )
        if prof["key"] == "w8a8":
            auto_meta_ok = auto_meta_ok and bool(ai.get("activation_calibration")) and ai.get("activation_calibration") == ei.get("activation_calibration") and am.get("activation_calibration") == ei.get("activation_calibration")
        ci["pass"] = bool(auto_meta_ok)
        cache_isolation[key] = ci
        add_check(checks, f"cache.{key}.isolated", f"auto {prof['effective']} uses actual root+format but distinct auto key/index/manifest from explicit mode",
                  {k: ci[k] for k in ("root", "explicit_root", "auto_root", "key_distinct", "auto_index_requested", "auto_index_profile", "auto_manifest_requested", "auto_manifest_profile", "auto_manifest_effective")}, auto_meta_ok)
    distinct_explicit = len(set(all_explicit_keys)) == 4 and all(all_explicit_keys)
    distinct_auto = len(set(all_auto_selected_keys)) == 4 and all(all_auto_selected_keys)
    cross = set(all_explicit_keys).isdisjoint(set(all_auto_selected_keys))
    add_check(checks, "cache.keys_unique", "4 explicit keys distinct, 4 auto selected keys distinct, auto set disjoint from explicit set",
              {"explicit": [short_hex(k, 12) for k in all_explicit_keys], "auto": [short_hex(k, 12) for k in all_auto_selected_keys]},
              distinct_explicit and distinct_auto and cross)
    auto_fp16_key = (auto_selected_runs["fp16"].get("prepared") or {}).get("cache_key")
    fallback_key = (no_rec.get("prepared") or {}).get("cache_key")
    explicit_fp16_key = (explicit["fp16"].get("prepared") or {}).get("cache_key")
    fp16_same = bool(auto_fp16_key) and auto_fp16_key == fallback_key and auto_fp16_key != explicit_fp16_key
    add_check(checks, "cache.auto_fp16_fallback", "auto-selected fp16 and auto fallback share auto key; both differ from explicit fp16 key",
              {"auto_fp16": auto_fp16_key, "auto_fallback": fallback_key, "explicit_fp16": explicit_fp16_key}, fp16_same)

    signatures = {"explicit": {}, "auto_selected": {}, "auto_fallback": {}}
    def capture_sig(store, key, run):
        props = run.get("props") or {}
        store[key] = {"index_signature": props.get("index_signature"),
                      "index_signatures": props.get("index_signatures", {}),
                      "index_signature_preimage": props.get("index_signature_preimage")}
    for prof in PROFILES:
        capture_sig(signatures["explicit"], prof["key"], explicit[prof["key"]])
        capture_sig(signatures["auto_selected"], prof["key"], auto_selected_runs[prof["key"]])
    capture_sig(signatures["auto_fallback"], "fp16", no_rec)
    for prof in PROFILES:
        key = prof["key"]
        e = signatures["explicit"][key]
        a = signatures["auto_selected"][key]
        preimage = a.get("index_signature_preimage", "")
        pre_ok = ("|profile=" + prof["effective"]) in preimage and "|requested_quant=auto" in preimage
        explicit_ok = "|requested_quant=auto" not in e.get("index_signature_preimage", "")
        diffs = [d for d in DIMS if e["index_signatures"].get(str(d)) != a["index_signatures"].get(str(d))]
        add_check(checks, f"signature.{key}.isolated", "auto selected signature differs from explicit at all five MRL dims; preimage uses actual profile + requested_quant=auto",
                  {"dimensions_different": diffs, "auto_preimage": preimage}, pre_ok and explicit_ok and diffs == DIMS)
    fallback_sig = signatures["auto_fallback"]["fp16"]
    fp16_selected_sig = signatures["auto_selected"]["fp16"]
    add_check(checks, "signature.auto_fp16_fallback_equal", "auto fallback fp16 signature equals auto selected fp16 signature at all dims",
              all(fallback_sig["index_signatures"].get(str(d)) == fp16_selected_sig["index_signatures"].get(str(d)) for d in DIMS),
              all(fallback_sig["index_signatures"].get(str(d)) == fp16_selected_sig["index_signatures"].get(str(d)) for d in DIMS))
    auto_all_distinct = True
    for d in DIMS:
        vals = [signatures["auto_selected"][p["key"]]["index_signatures"].get(str(d)) for p in PROFILES]
        if len(set(vals)) != 4 or not all(vals):
            auto_all_distinct = False
    add_check(checks, "signature.auto_four_distinct", "four auto selected profiles have distinct IndexSignatures at all five MRL dimensions",
              {str(d): {p["key"]: short_hex(signatures["auto_selected"][p["key"]]["index_signatures"].get(str(d))) for p in PROFILES} for d in DIMS},
              auto_all_distinct)

    source_after = snapshot_tree(model_dir, hash_files=True)
    readonly_unchanged = source_before == source_after
    add_check(checks, "source.readonly_unchanged", "read-only model source snapshot unchanged before/after all phases",
              {"files": len(source_after), "unchanged": readonly_unchanged}, readonly_unchanged)

    all_runs = {f"explicit-{p['key']}": explicit[p["key"]] for p in PROFILES}
    all_runs.update(auto)
    exit_codes = {rid: run.get("exit_code") for rid, run in all_runs.items()}
    exit_codes_ok = all(code == 0 for code in exit_codes.values())
    add_check(checks, "processes.clean_exit", "all real engine child processes exited 0 after exact-PID SIGTERM and wait",
              {"run_count": len(exit_codes), "nonzero": {k: v for k, v in exit_codes.items() if v != 0}}, exit_codes_ok)
    # Final scenario pass flags cover every check emitted for that scenario id.
    for rid, meta in auto_scenario_meta.items():
        meta["pass"] = all(c["pass"] for c in checks if c["id"] == rid or c["id"].startswith(rid + "."))

    failures = sum(1 for c in checks if not c["pass"])
    report.update({
        "readonly_source_before_file_count": len(source_before),
        "readonly_source_after_file_count": len(source_after),
        "readonly_source_unchanged": readonly_unchanged,
        "input_version": input_version,
        "device": device,
        "explicit": {p["key"]: public_run(explicit[p["key"]]) for p in PROFILES},
        "auto": {rid: public_run(run) for rid, run in auto.items()},
        "auto_selected": {p["key"]: public_run(auto_selected_runs[p["key"]]) for p in PROFILES},
        "warm_runs": {k: public_run(v) for k, v in warm_runs.items()},
        "auto_comparisons": auto_comparisons,
        "auto_scenario_meta": auto_scenario_meta,
        "auto_entries": [[rid, auto_scenario_meta[rid]] for rid in auto if rid in auto_scenario_meta],
        "records": {"measured_file": str(measured_path), "measured": records,
                    "qualified_profiles": qualified_profiles, "expected_fastest": expected_fastest,
                    "select_files": {k: str(v) for k, v in select_paths.items()},
                    "fixture_files": {"empty": str(empty_path), "device_mismatch": str(device_mismatch_path),
                                      "backend_mismatch": str(backend_mismatch_path), "input_version_mismatch": str(version_mismatch_path),
                                      "accuracy_fail": str(accuracy_fail_path), "damaged": str(damaged_path),
                                      "unimplemented_alias": str(alias_path), "malformed": str(malformed_path),
                                      "bad_format": str(bad_format_path)}},
        "cache_isolation": cache_isolation,
        "cache_summary": {"auto_keys_distinct_all": distinct_auto,
                          "auto_signatures_differ_from_explicit_all_dims": all(
                              all(signatures["auto_selected"][p["key"]]["index_signatures"].get(str(d)) != signatures["explicit"][p["key"]]["index_signatures"].get(str(d)) for d in DIMS)
                              for p in PROFILES),
                          "auto_fp16_fallback_key_equal": fp16_same},
        "signatures": signatures,
        "exit_codes": exit_codes,
        "summary": {"checks": len(checks), "failures": failures, "exit_codes": exit_codes},
    })
    report_path = evidence_dir / f"{args.prefix}.json"
    write_json(report_path, strip_private(report))
    responses_path = evidence_dir / f"{args.prefix}.responses.json"
    write_json(responses_path, {"collected_at_utc": report["collected_at_utc"], "runs": responses_all})
    cli_path = evidence_dir / f"{args.prefix}.cli.json"
    cli_report = {"collected_at_utc": report["collected_at_utc"], "exe": exe,
                  "checks": [c for c in checks if c["id"].startswith("cli.")]}
    write_json(cli_path, cli_report)
    md_path = evidence_dir / f"{args.prefix}.md"
    md_path.write_text(render_markdown(report), encoding="utf-8")
    print(f"[T53d] report={report_path} markdown={md_path} responses={responses_path}", flush=True)
    print(f"[T53d] {len(checks)} checks, {failures} failures; exit_codes={exit_codes}", flush=True)
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
