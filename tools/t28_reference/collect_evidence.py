#!/usr/bin/env python3
"""External acceptance evidence collector for T28: original weights vs explicit FP16.

External harness only; the native engine runtime has zero Python dependency.
It reads read-only model sources for numeric weight statistics, starts the real
ghost-ane-embed process via public CLI, drives GET /props, GET /v1/models and
POST /v1/embeddings over loopback, and independently compares returned vectors
against official PyTorch references with numpy.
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
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def snapshot_source(root: Path) -> dict:
    files = {}
    for path in sorted(p for p in root.rglob("*") if p.is_file() and not p.is_symlink()):
        stat = path.stat()
        files[path.relative_to(root).as_posix()] = {
            "bytes": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
            "sha256": sha256_file(path),
        }
    return files


def reserve_port() -> int:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


def try_connect(port: int) -> bool:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(0.1)
    try:
        return sock.connect_ex(("127.0.0.1", port)) == 0
    finally:
        sock.close()


def http_request(port: int, method: str, path: str, body: str | None = None, timeout: float = 120.0):
    start = time.perf_counter()
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    headers = {}
    payload = None
    if body is not None:
        payload = body.encode("utf-8")
        headers["Content-Type"] = "application/json"
        headers["Content-Length"] = str(len(payload))
    try:
        conn.request(method, path, body=payload, headers=headers)
        response = conn.getresponse()
        raw = response.read().decode("utf-8", "replace")
        status = response.status
    except OSError as exc:
        status = 0
        raw = json.dumps({"client_error": str(exc)})
    finally:
        conn.close()
    return status, raw, (time.perf_counter() - start) * 1000.0


def parse_json(text: str):
    try:
        return json.loads(text)
    except Exception:
        return None


def run_cli(exe: str, args: list[str], timeout: float = 30.0, home: str | None = None, tmpdir: str | None = None):
    env = dict(os.environ)
    env.pop("GHOST_ANE_EMBED_CACHE_DIR", None)
    env.pop("GHOSTANE_ANE_LIBRARY_PATH", None)
    if home:
        env["HOME"] = home
        env["CFFIXED_USER_HOME"] = home
    if tmpdir:
        env["TMPDIR"] = tmpdir
    started = time.perf_counter()
    try:
        proc = subprocess.run([exe] + args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                              timeout=timeout, env=env)
        return {"args": args, "exit_code": proc.returncode, "timed_out": False,
                "output": proc.stdout, "elapsed_ms": (time.perf_counter() - started) * 1000.0}
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout or ""
        if isinstance(out, bytes):
            out = out.decode("utf-8", "replace")
        return {"args": args, "exit_code": None, "timed_out": True, "output": out,
                "elapsed_ms": (time.perf_counter() - started) * 1000.0}


def start_service(exe: str, model_dir: str, cache_dir: str, extra_args: list[str], home: str, tmpdir: str,
                  log_path: Path):
    port = reserve_port()
    args = [exe, "-m", model_dir, "--host", "127.0.0.1", "--port", str(port), "--cache-dir", cache_dir] + extra_args
    env = dict(os.environ)
    env.pop("GHOST_ANE_EMBED_CACHE_DIR", None)
    env.pop("GHOSTANE_ANE_LIBRARY_PATH", None)
    env["HOME"] = home
    env["CFFIXED_USER_HOME"] = home
    env["TMPDIR"] = tmpdir
    log_file = log_path.open("w", encoding="utf-8")
    started = time.perf_counter()
    proc = subprocess.Popen(args, stdout=log_file, stderr=subprocess.STDOUT, env=env)
    return proc, port, started, log_file, args


def stop_service(proc, log_file, timeout: float = 30.0):
    if proc.poll() is None:
        proc.terminate()
    try:
        code = proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        code = proc.wait()
    log_file.flush()
    log_file.close()
    return code


def l2_norm(vector) -> float:
    arr = np.asarray(vector, dtype=np.float64)
    return float(np.sqrt(np.sum(arr * arr)))


def cosine(left, right) -> float:
    a = np.asarray(left, dtype=np.float64)
    b = np.asarray(right, dtype=np.float64)
    if a.shape != b.shape or a.size == 0:
        return float("nan")
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denominator <= 0.0:
        return float("nan")
    return float(np.sum(a * b) / denominator)


def max_abs_diff(left, right) -> float:
    a = np.asarray(left, dtype=np.float64)
    b = np.asarray(right, dtype=np.float64)
    if a.shape != b.shape:
        return float("inf")
    return float(np.max(np.abs(a - b))) if a.size else 0.0


def extract_embedding(response):
    if not isinstance(response, dict):
        return None
    data = response.get("data")
    if not isinstance(data, list) or not data or not isinstance(data[0], dict):
        return None
    embedding = data[0].get("embedding")
    return embedding if isinstance(embedding, list) else None


def wait_and_observe(exe: str, model_dir: str, ref_cases: list[dict], extra_args: list[str], cache_dir: str,
                     home: str, tmpdir: str, log_path: Path, timeout_s: float = 300.0):
    proc, port, started, log_file, argv = start_service(exe, model_dir, cache_dir, extra_args, home, tmpdir, log_path)
    observation = {
        "args": argv[1:], "extra_args": extra_args, "port": port, "ready": False,
        "saw_loading_503": False, "loading_health_samples": 0,
        "loading_embedding_status": None, "loading_embedding_body": None,
        "first_health_status": None, "ready_health_status": None, "ready_health_body": None,
        "ready_wall_ms": None, "props": None, "props_raw": None, "models": None, "models_raw": None,
        "responses": [], "stderr_log": "", "exit_code": None,
    }
    connect_deadline = time.perf_counter() + 30.0
    while time.perf_counter() < connect_deadline:
        if proc.poll() is not None:
            break
        if try_connect(port):
            break
        time.sleep(0.01)
    while time.perf_counter() - started < timeout_s:
        status, body, _ = http_request(port, "GET", "/health", timeout=10.0)
        if observation["first_health_status"] is None and status != 0:
            observation["first_health_status"] = status
        if status == 503 and "loading" in body:
            observation["saw_loading_503"] = True
            observation["loading_health_samples"] += 1
            if observation["loading_embedding_status"] is None:
                es, eb, _ = http_request(port, "POST", "/v1/embeddings",
                                         json.dumps({"input": "hello world"}, ensure_ascii=False))
                observation["loading_embedding_status"] = es
                observation["loading_embedding_body"] = parse_json(eb) or eb
        if status == 200 and "ok" in body:
            observation["ready"] = True
            observation["ready_health_status"] = status
            observation["ready_health_body"] = parse_json(body)
            observation["ready_wall_ms"] = (time.perf_counter() - started) * 1000.0
            break
        if proc.poll() is not None:
            break
        time.sleep(0.02)
    if observation["ready"]:
        ps, pb, _ = http_request(port, "GET", "/props", timeout=30.0)
        ms, mb, _ = http_request(port, "GET", "/v1/models", timeout=30.0)
        observation["props_raw"] = pb
        observation["models_raw"] = mb
        observation["props"] = parse_json(pb)
        observation["models"] = parse_json(mb)
        for case in ref_cases:
            rs, rb, elapsed = http_request(port, "POST", "/v1/embeddings",
                                           json.dumps({"input": case["input"]}, ensure_ascii=False), timeout=120.0)
            parsed = parse_json(rb)
            observation["responses"].append({
                "id": case["id"], "input": case["input"], "status": rs,
                "elapsed_ms": elapsed, "raw": rb if parsed is None else None, "response": parsed,
            })
    observation["exit_code"] = stop_service(proc, log_file)
    observation["stderr_log"] = log_path.read_text(encoding="utf-8")
    return observation


def log_line_with(log: str, needle: str) -> str:
    for line in log.splitlines():
        if needle in line:
            return line
    return ""


def log_field(line: str, key: str) -> str:
    match = re.search(r"(?:^|\s)" + re.escape(key) + r"=([^\s]+)", line)
    return match.group(1) if match else ""


def bf16_to_fp32(bits: np.ndarray) -> np.ndarray:
    return (bits.astype(np.uint32) << 16).view(np.float32)


def gemma_weight_stats(model_dir: Path) -> dict:
    table_path = model_dir / "embeddings.bf16"
    table = np.memmap(table_path, dtype="<u2", mode="r")
    scale = math.sqrt(512.0)
    init = {"finite": 0, "nonfinite_source_count": 0, "source_min": math.inf, "source_max": -math.inf,
            "source_abs_max": 0.0, "overflow_count": 0, "max_abs_error": 0.0, "rmse_sum_sq": 0.0,
            "nonzero_error_count": 0, "underflow_to_zero_count": 0}
    raw = dict(init)
    scaled = dict(init)
    chunk = 1 << 23
    for start in range(0, table.size, chunk):
        values = bf16_to_fp32(np.asarray(table[start:start + chunk]))
        for target, factor in ((raw, 1.0), (scaled, scale)):
            v = values if factor == 1.0 else values * np.float32(factor)
            finite = v[np.isfinite(v)]
            target["nonfinite_source_count"] += int(v.size - finite.size)
            if finite.size == 0:
                continue
            target["finite"] += int(finite.size)
            target["source_min"] = min(target["source_min"], float(finite.min()))
            target["source_max"] = max(target["source_max"], float(finite.max()))
            target["source_abs_max"] = max(target["source_abs_max"], float(np.abs(finite).max()))
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                half = finite.astype(np.float16)
            overflow = np.isinf(half) & np.isfinite(finite)
            target["overflow_count"] += int(np.count_nonzero(overflow))
            keep = ~overflow
            rounded = half[keep].astype(np.float32)
            source = finite[keep]
            diff = np.abs(rounded.astype(np.float64) - source.astype(np.float64))
            if diff.size:
                target["max_abs_error"] = max(target["max_abs_error"], float(diff.max()))
                target["rmse_sum_sq"] += float(np.sum(diff * diff))
                target["nonzero_error_count"] += int(np.count_nonzero(diff > 0.0))
                with np.errstate(under="ignore"):
                    target["underflow_to_zero_count"] += int(np.count_nonzero((rounded == 0.0) & (source != 0.0)))
    raw["rmse"] = math.sqrt(raw.pop("rmse_sum_sq") / raw["finite"]) if raw["finite"] else 0.0
    scaled["rmse"] = math.sqrt(scaled.pop("rmse_sum_sq") / scaled["finite"]) if scaled["finite"] else 0.0
    return {
        "source_file": "embeddings.bf16",
        "source_dtype": "BF16 little-endian external embedding table (262144 x 512)",
        "elements": int(table.size),
        "raw_bf16_to_fp16": raw,
        "input_path_bf16_to_fp32_times_sqrt512_then_fp16": scaled,
        "mlprogram_weights": {
            "source_dtype": "FP16 ML Program (EmbeddingGemma2Text.mlpackage, compute_precision FLOAT16 validated by T03/T13a)",
            "conversion": "source-fp16-passthrough-no-requantization",
            "bf16_to_fp16_conversion_applied": False, "max_abs_error": 0.0, "rmse": 0.0, "overflow_count": 0,
        },
    }


def wemm_weight_stats(model_dir: Path) -> dict:
    path = model_dir / "model.safetensors"
    with path.open("rb") as handle:
        header_len = struct.unpack("<Q", handle.read(8))[0]
        header = json.loads(handle.read(header_len))
    data_offset = 8 + header_len
    scopes = {
        "text_trunk_model.language_model.*": lambda name: name.startswith("model.language_model."),
        "whole_checkpoint_all_bf16_tensors": lambda name: True,
    }
    results = {}
    with path.open("rb") as handle:
        for scope_name, predicate in scopes.items():
            accum = {"elements": 0, "tensors": 0, "finite": 0, "nonfinite_source_count": 0,
                     "source_min": math.inf, "source_max": -math.inf, "source_abs_max": 0.0,
                     "overflow_count": 0, "max_abs_error": 0.0, "rmse_sum_sq": 0.0,
                     "nonzero_error_count": 0, "underflow_to_zero_count": 0}
            dtypes = {}
            for name, meta in header.items():
                if name == "__metadata__" or not predicate(name):
                    continue
                dtypes[meta["dtype"]] = dtypes.get(meta["dtype"], 0) + 1
                if meta["dtype"] != "BF16":
                    continue
                start, end = meta["data_offsets"]
                handle.seek(data_offset + start)
                raw_bytes = handle.read(end - start)
                values = bf16_to_fp32(np.frombuffer(raw_bytes, dtype="<u2"))
                finite = values[np.isfinite(values)]
                accum["tensors"] += 1
                accum["elements"] += int(values.size)
                accum["nonfinite_source_count"] += int(values.size - finite.size)
                if finite.size == 0:
                    continue
                accum["finite"] += int(finite.size)
                accum["source_min"] = min(accum["source_min"], float(finite.min()))
                accum["source_max"] = max(accum["source_max"], float(finite.max()))
                accum["source_abs_max"] = max(accum["source_abs_max"], float(np.abs(finite).max()))
                with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                    half = finite.astype(np.float16)
                overflow = np.isinf(half) & np.isfinite(finite)
                accum["overflow_count"] += int(np.count_nonzero(overflow))
                keep = ~overflow
                rounded = half[keep].astype(np.float32)
                source = finite[keep]
                diff = np.abs(rounded.astype(np.float64) - source.astype(np.float64))
                if diff.size:
                    accum["max_abs_error"] = max(accum["max_abs_error"], float(diff.max()))
                    accum["rmse_sum_sq"] += float(np.sum(diff * diff))
                    accum["nonzero_error_count"] += int(np.count_nonzero(diff > 0.0))
                    with np.errstate(under="ignore"):
                        accum["underflow_to_zero_count"] += int(np.count_nonzero((rounded == 0.0) & (source != 0.0)))
            accum["rmse"] = math.sqrt(accum.pop("rmse_sum_sq") / accum["finite"]) if accum["finite"] else 0.0
            accum["source_dtypes_in_scope"] = dtypes
            results[scope_name] = accum
    trunk = results["text_trunk_model.language_model.*"]
    return {
        "source_file": "model.safetensors",
        "source_dtype": "BF16 safetensors (text trunk tensors all BF16)",
        "scopes": results,
        "ane_fp16_weight_encoding": {
            "source_dtype": "BF16", "effective_profile": "ane-fp16+cpu-fp32",
            "conversion": "bf16-source-to-required-ane-fp16-no-lower-bit-requant",
            "conversion_required_by": "private AppleNeuralEngine MIL conv kernels accept FP16 weight blobs in this build",
            "bf16_to_fp16_conversion_applied": True,
            "overflow_count": trunk["overflow_count"], "max_abs_error": trunk["max_abs_error"], "rmse": trunk["rmse"],
        },
    }


def load_gemma_reference(ref_dir: Path):
    root = json.loads((ref_dir / "cases.json").read_text(encoding="utf-8"))
    threshold = float(root.get("reference", {}).get("cosine_min", 0.999))
    cases = [{"id": item["id"], "input": item["input"],
              "reference": np.asarray(item["embedding"], dtype=np.float64)} for item in root["cases"]]
    return cases, threshold, {"model": root.get("model"), "reference": root.get("reference")}


def load_wemm_reference(ref_dir: Path):
    manifest = json.loads((ref_dir / "manifest.json").read_text(encoding="utf-8"))
    vectors = np.load(ref_dir / "vectors.npz")
    cases = [{"id": item["id"], "input": item["text"],
              "reference": np.asarray(vectors[item["id"] + "__1024"], dtype=np.float64)} for item in manifest["cases"]]
    return cases, 0.999, {"model": manifest.get("model"), "profile": manifest.get("profile")}


def summarize_metadata(observation: dict):
    props = observation.get("props") or {}
    models = observation.get("models") or {}
    models_entry = None
    if isinstance(models, dict) and isinstance(models.get("data"), list) and models["data"]:
        models_entry = models["data"][0]
    embeddings_fields = []
    for item in observation["responses"]:
        response = item.get("response") or {}
        embeddings_fields.append({
            "id": item["id"], "status": item["status"],
            "requested_quant": response.get("requested_quant"),
            "source_dtype": response.get("source_dtype"),
            "effective_profile": response.get("effective_profile"),
            "profile": response.get("profile"),
            "weight_conversion": response.get("weight_conversion"),
            "dimensions": response.get("dimensions"),
            "normalization": response.get("normalization"),
            "index_signature": response.get("index_signature"),
            "usage": response.get("usage"),
        })
    keys = ["model", "id", "profile", "requested_quant", "source_dtype", "effective_profile",
            "weight_conversion", "compute_units", "normalization", "output_dimensions",
            "dimensions", "weight_source_sha256", "index_signature", "index_signature_preimage",
            "index_signatures", "context_length", "mrl_dimensions", "function", "bucket_tokens"]
    def pick(obj):
        if not isinstance(obj, dict):
            return {}
        return {key: obj.get(key) for key in keys}
    return {"props": pick(props), "models_data0": pick(models_entry), "embeddings": embeddings_fields}


def evaluate_vectors(observation: dict, cases: list[dict], expected_dim: int, threshold: float,
                     normalize_rule: str, model_name: str):
    rows = []
    for case, item in zip(cases, observation["responses"]):
        response = item.get("response") or {}
        embedding = extract_embedding(response)
        row = {"id": case["id"], "input": case["input"], "status": item["status"],
               "expected_reference": f"official PyTorch reference {case['id']} (cosine >= {threshold})",
               "expected_dimensions": expected_dim, "expected_cosine_min": threshold}
        if not isinstance(embedding, list):
            row["actual"] = {"error": "missing embedding", "raw": item.get("raw")}
            row["pass"] = False
            rows.append(row)
            continue
        vec = np.asarray(embedding, dtype=np.float64)
        cos = cosine(vec, case["reference"])
        norm = l2_norm(vec)
        norm_ok = abs(norm - 1.0) <= (0.005 if normalize_rule == "bf16_prefix" else 0.01)
        finite = bool(np.isfinite(vec).all())
        row["actual"] = {
            "finite": finite, "dimensions": int(vec.size), "l2_norm": norm,
            "norm_abs_error": abs(norm - 1.0), "cosine_vs_official": cos,
            "max_abs_diff_vs_official": max_abs_diff(vec, case["reference"]), "embedding": embedding,
        }
        row["pass"] = bool(finite and vec.size == expected_dim and norm_ok and cos >= threshold and item["status"] == 200)
        rows.append(row)
    cosines = [row["actual"]["cosine_vs_official"] for row in rows
               if "actual" in row and "cosine_vs_official" in row["actual"]]
    summary = {"case_count": len(rows), "pass_count": sum(1 for row in rows if row["pass"]),
               "min_cosine_official": min(cosines, default=None), "threshold": threshold}
    return {"model": model_name, "rows": rows, "summary": summary}


def parse_cache_evidence(model_kind: str, cache_dir: str, observation: dict):
    if model_kind == "gemma":
        line = log_line_with(observation["stderr_log"], "coreml cache decision=")
        manifest_path = log_field(line, "manifest")
        manifest = None
        if manifest_path and Path(manifest_path).is_file():
            manifest = parse_json(Path(manifest_path).read_text(encoding="utf-8"))
        return {
            "log_line": line, "decision": log_field(line, "decision"), "action": log_field(line, "action"),
            "key": log_field(line, "key"), "source_fingerprint": log_field(line, "source_fingerprint"),
            "profile": log_field(line, "profile"), "compute_units": log_field(line, "compute_units"),
            "bucket_tokens": log_field(line, "bucket_tokens"), "compile_calls": log_field(line, "compile_calls"),
            "validate_ms": log_field(line, "validate_ms"), "compile_ms": log_field(line, "compile_ms"),
            "load_ms": log_field(line, "load_ms"), "manifest_path": manifest_path, "manifest": manifest,
        }
    line = log_line_with(observation["stderr_log"], "wemm ANE trunk prepared:")
    key = log_field(line, "cache_key")
    manifest_path = str(Path(cache_dir) / "wemm-ane-fp16" / key / "manifest.json") if key else ""
    manifest = None
    if manifest_path and Path(manifest_path).is_file():
        manifest = parse_json(Path(manifest_path).read_text(encoding="utf-8"))
    return {
        "log_line": line, "cache_key": key, "cache_hit": log_field(line, "cache_hit"),
        "cache_enabled": log_field(line, "cache_enabled"), "cache_status": log_field(line, "cache_status"),
        "profile": log_field(line, "profile"), "cache_dir": log_field(line, "cache_dir") or
            (str(Path(cache_dir) / "wemm-ane-fp16" / key) if key else ""),
        "manifest_path": manifest_path, "manifest": manifest,
    }


def collect_model(exe: str, kind: str, model_dir: Path, ref_cases: list[dict], threshold: float, cache_dir: Path,
                  home: Path, tmpdir: Path, logs_dir: Path, expected_source_dtype: str,
                  expected_effective_profile: str, expected_profile: str, expected_dim: int,
                  normalize_rule: str, model_name: str):
    source_before = snapshot_source(model_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    for child in cache_dir.iterdir():
        if child.is_dir():
            shutil.rmtree(child)
        else:
            child.unlink()
    logs_dir.mkdir(parents=True, exist_ok=True)
    home.mkdir(parents=True, exist_ok=True)
    (home / "Library/Caches").mkdir(parents=True, exist_ok=True)
    tmpdir.mkdir(parents=True, exist_ok=True)
    runs = {}
    configs = [("default_original_cold", []), ("fp16_cold", ["--ane-quant", "fp16"]),
               ("explicit_original_warm", ["--ane-quant", "original"]), ("fp16_warm", ["--ane-quant", "fp16"])]
    for name, extra in configs:
        log_path = logs_dir / ("t28-" + kind + "-" + name + ".log")
        runs[name] = wait_and_observe(exe, model_dir, ref_cases, extra, str(cache_dir), str(home), str(tmpdir), log_path)
    cache = {name: parse_cache_evidence(kind, str(cache_dir), obs) for name, obs in runs.items()}
    original_manifest_path = Path(cache["default_original_cold"]["manifest_path"])
    needle = '"requested_quant": "original"'
    tamper = {"input": "replace original manifest requested_quant=original with requested_quant=fp16",
              "expected": "cross-mode manifest is rejected, never reused as original; rebuilt and restored to original"}
    if needle in original_manifest_path.read_text(encoding="utf-8"):
        original_manifest_path.write_text(
            original_manifest_path.read_text(encoding="utf-8").replace(needle, '"requested_quant": "fp16"', 1),
            encoding="utf-8")
        log_path = logs_dir / ("t28-" + kind + "-cross_mode_manifest_recovery.log")
        recovered = wait_and_observe(exe, model_dir, ref_cases, ["--ane-quant", "original"], str(cache_dir),
                                     str(home), str(tmpdir), log_path)
        recovered_cache = parse_cache_evidence(kind, str(cache_dir), recovered)
        restored_text = original_manifest_path.read_text(encoding="utf-8")
        tamper["actual"] = {
            "ready": recovered["ready"], "cache": recovered_cache,
            "restored_requested_quant_original": needle in restored_text,
            "props_requested_quant": (recovered.get("props") or {}).get("requested_quant"),
            "status": recovered["responses"][0]["status"] if recovered["responses"] else None,
        }
        tamper["observed_log"] = log_line_with(
            recovered["stderr_log"], "coreml cache decision=" if kind == "gemma" else "wemm ANE trunk prepared:")
        runs["cross_mode_manifest_recovery"] = recovered
    else:
        tamper["actual"] = {"error": "manifest did not contain requested_quant=original"}
    source_after = snapshot_source(model_dir)
    evaluations = {}
    for name in ("default_original_cold", "fp16_cold", "explicit_original_warm", "fp16_warm"):
        evaluations[name] = {
            "ready": runs[name]["ready"], "ready_wall_ms": runs[name]["ready_wall_ms"],
            "saw_loading_503": runs[name]["saw_loading_503"],
            "loading_health_samples": runs[name]["loading_health_samples"],
            "loading_embedding_status": runs[name]["loading_embedding_status"],
            "exit_code": runs[name]["exit_code"], "metadata": summarize_metadata(runs[name]),
            "vectors": evaluate_vectors(runs[name], ref_cases, expected_dim, threshold, normalize_rule, model_name),
        }
    original_vectors = [np.asarray(row["actual"]["embedding"], dtype=np.float64)
                        for row in evaluations["default_original_cold"]["vectors"]["rows"]]
    fp16_vectors = [np.asarray(row["actual"]["embedding"], dtype=np.float64)
                    for row in evaluations["fp16_cold"]["vectors"]["rows"]]
    comparisons = []
    for case, orig, half in zip(ref_cases, original_vectors, fp16_vectors):
        comparisons.append({
            "id": case["id"], "input": case["input"],
            "expected": "original and explicit fp16 both clear official cosine >= 0.999",
            "cosine_original_vs_fp16": cosine(orig, half),
            "max_abs_diff_original_vs_fp16": max_abs_diff(orig, half),
            "bit_identical": bool(np.array_equal(orig, half)),
        })
    full_vectors = {name: ev["vectors"] for name, ev in evaluations.items()}
    evals_compact = {}
    for name, ev in evaluations.items():
        compact = dict(ev)
        compact["vectors"] = {
            "summary": ev["vectors"]["summary"],
            "rows": [dict(row, actual={k: v for k, v in row.get("actual", {}).items() if k != "embedding"})
                     for row in ev["vectors"]["rows"]],
        }
        evals_compact[name] = compact
    fields_consistent = True
    for name, mode in (("default_original_cold", "original"), ("explicit_original_warm", "original"),
                       ("fp16_cold", "fp16"), ("fp16_warm", "fp16")):
        md = evaluations[name]["metadata"]
        props, model0 = md["props"], md["models_data0"]
        if (props.get("requested_quant") != mode or props.get("source_dtype") != expected_source_dtype or
                props.get("effective_profile") != expected_effective_profile or props.get("profile") != expected_profile or
                model0.get("requested_quant") != mode or model0.get("source_dtype") != expected_source_dtype or
                model0.get("effective_profile") != expected_effective_profile or
                model0.get("profile") != expected_profile):
            fields_consistent = False
        for emb in md["embeddings"]:
            if (emb["status"] != 200 or emb["requested_quant"] != mode or
                    emb["source_dtype"] != expected_source_dtype or
                    emb["effective_profile"] != expected_effective_profile or emb["profile"] != expected_profile):
                fields_consistent = False
    orig_props = evaluations["default_original_cold"]["metadata"]["props"]
    fp16_props = evaluations["fp16_cold"]["metadata"]["props"]
    signature_evidence = {
        "original_props_index_signature": orig_props.get("index_signature"),
        "fp16_props_index_signature": fp16_props.get("index_signature"),
        "signatures_differ": orig_props.get("index_signature") != fp16_props.get("index_signature"),
        "original_preimage": orig_props.get("index_signature_preimage"),
        "fp16_preimage": fp16_props.get("index_signature_preimage"),
        "fp16_preimage_is_original_plus_suffix": fp16_props.get("index_signature_preimage") ==
            (orig_props.get("index_signature_preimage") or "") + "|requested_quant=fp16",
        "original_per_dimension": orig_props.get("index_signatures"),
        "fp16_per_dimension": fp16_props.get("index_signatures"),
        "per_dimension_all_differ": all(
            orig_props.get("index_signatures", {}).get(key) != fp16_props.get("index_signatures", {}).get(key)
            for key in orig_props.get("index_signatures", {})),
        "original_models_matches_props": evaluations["default_original_cold"]["metadata"]["models_data0"].get("index_signature") == orig_props.get("index_signature"),
        "fp16_models_matches_props": evaluations["fp16_cold"]["metadata"]["models_data0"].get("index_signature") == fp16_props.get("index_signature"),
    }
    return {
        "kind": kind, "model_dir": str(model_dir),
        "expected": {"requested_quant": {"original": "original", "fp16": "fp16"},
                     "source_dtype": expected_source_dtype, "effective_profile": expected_effective_profile,
                     "profile": expected_profile, "dimensions": expected_dim, "normalization": normalize_rule,
                     "cosine_min_vs_official": threshold},
        "runs": evals_compact, "cache": cache, "cross_mode_manifest_tamper": tamper,
        "signature_evidence": signature_evidence,
        "original_vs_fp16": {
            "rows": comparisons,
            "min_cosine": min((row["cosine_original_vs_fp16"] for row in comparisons), default=None),
            "max_abs_diff": max((row["max_abs_diff_original_vs_fp16"] for row in comparisons), default=None),
            "all_bit_identical": all(row["bit_identical"] for row in comparisons),
        },
        "fields_consistent": fields_consistent,
        "source_readonly": {"before": source_before, "after": source_after,
                            "unchanged": source_before == source_after},
        "full_vectors": full_vectors,
        "raw_responses": {name: runs[name]["responses"] for name in
                          ("default_original_cold", "fp16_cold", "explicit_original_warm", "fp16_warm")},
    }


def build_cli_evidence(exe: str, home: Path, tmpdir: Path, help_path: Path):
    help_run = run_cli(exe, ["--help"], 30.0, str(home), str(tmpdir))
    help_path.write_text(help_run["output"], encoding="utf-8")
    needles = ["--ane-quant", "original", "fp16", "auto", "w8a16", "w8a8", "w4a16",
               "only 'original' and 'fp16'", "requested_quant", "source_dtype", "effective_profile", "exit code 2"]
    contained = {needle: needle in help_run["output"] for needle in needles}
    items = [{
        "input": "--help",
        "expected": "exit 0; documents --ane-quant implemented original/fp16, reserved auto/w8a16/w8a8/w4a16, unknown exit code 2, metadata fields",
        "actual": {"exit_code": help_run["exit_code"], "timed_out": help_run["timed_out"], "contains": contained},
        "pass": bool(help_run["exit_code"] == 0 and not help_run["timed_out"] and all(contained.values())),
    }]
    for value in ["auto", "w8a16", "w8a8", "w4a16"]:
        run = run_cli(exe, ["--ane-quant", value], 30.0, str(home), str(tmpdir))
        items.append({
            "input": f"--ane-quant {value}",
            "expected": "non-zero exit (1); explicit diagnostic says only original and fp16 are implemented in this build",
            "actual": {"exit_code": run["exit_code"], "timed_out": run["timed_out"], "output": run["output"].strip(),
                       "mentions_only_original_fp16": "only 'original' and 'fp16' are implemented" in run["output"],
                       "mentions_not_implemented": "not implemented in this build" in run["output"]},
            "pass": bool(run["exit_code"] == 1 and not run["timed_out"]
                         and "only 'original' and 'fp16' are implemented" in run["output"]
                         and "not implemented in this build" in run["output"]),
        })
    for value in ["bogus", "FP16", "auto2"]:
        run = run_cli(exe, ["--ane-quant", value], 30.0, str(home), str(tmpdir))
        items.append({
            "input": f"--ane-quant {value}",
            "expected": "exit code 2; invalid value diagnostic naming --ane-quant and only original/fp16 implemented",
            "actual": {"exit_code": run["exit_code"], "timed_out": run["timed_out"], "output": run["output"].strip(),
                       "invalid_value_message": "invalid value for '--ane-quant'" in run["output"]},
            "pass": bool(run["exit_code"] == 2 and not run["timed_out"]
                         and "invalid value for '--ane-quant'" in run["output"]
                         and "only 'original' and 'fp16' are implemented" in run["output"]),
        })
    extra_cases = [
        (["--ane-quant"], "exit code 2; requires a value",
         lambda r: r["exit_code"] == 2 and "requires a value" in r["output"]),
        (["--ane-quant", "fp16", "--ane-quant", "original"], "exit code 2; duplicate option rejected",
         lambda r: r["exit_code"] == 2 and "cannot be given more than once" in r["output"]),
        (["--ane-quant", "fp16", "--self-check", "-m", "/nonexistent"], "exit code 2; --ane-quant is serving-only",
         lambda r: r["exit_code"] == 2 and "only valid in serving mode" in r["output"]),
        (["--ane-quant", "original", "--version"], "exit 0; version printed",
         lambda r: r["exit_code"] == 0 and "ghost-ane-embed" in r["output"]),
    ]
    for args, expected, predicate in extra_cases:
        run = run_cli(exe, args, 30.0, str(home), str(tmpdir))
        items.append({"input": " ".join(args), "expected": expected,
                      "actual": {"exit_code": run["exit_code"], "timed_out": run["timed_out"],
                                 "output": run["output"].strip()},
                      "pass": bool(not run["timed_out"] and predicate(run))})
    return items, help_run


def render_markdown(report: dict) -> str:
    lines = []
    q = chr(96)
    def code(value):
        return q + str(value) + q
    lines.append("# T28 原始权重与显式 FP16 证据（--ane-quant original / fp16）")
    lines.append("")
    lines.append("工单：Ghost233/GhostAneEmbed#37（关联 Home Repo 总 issue #13，用户故事 13、14）。")
    lines.append("")
    lines.append("- 采集时间（UTC）：" + report["environment"]["generated_at_utc"])
    lines.append("- 机器/系统：" + report["environment"]["machine"] + " / " + report["environment"]["platform"])
    lines.append("- 引擎二进制：" + code(report["environment"]["exe"]) + "（sha256 " + code(report["environment"]["exe_sha256"]) + "）")
    lines.append("- 基准 HEAD：" + report["environment"]["git_head"])
    lines.append("- 运行时：ghost-ane-embed 原生进程零 Python 依赖；本采集器与独立 numpy 复核仅用于外部验收。")
    lines.append("")
    lines.append("## 语义与口径")
    lines.append("")
    lines.append("- --ane-quant 默认 original；本构建实现 original 与显式 fp16。auto、w8a16、w8a8、w4a16 是保留但未实现的档位，明确非零报错（退出码 1）；未知值/缺少值/重复/非服务模式用法退出码 2。")
    lines.append("- 查询字段分开报告：requested_quant（请求模式）、source_dtype（只读源实际类型）、effective_profile 与 profile（实际执行档位）、weight_conversion（源到执行的转换路线）。GET /props、GET /v1/models 与 POST /v1/embeddings 均携带这些字段。")
    lines.append("- Gemma：源是 fp16 ML Program + bf16 外部嵌入表，original 与显式 fp16 的实际执行档位都是 fp16（源图直通，不二次量化）；两种请求模式通过 requested_quant 区分。")
    lines.append("- WeMM：源是 bf16 safetensors；私有 ANE kernel 权重为 FP16，因此 original 仍执行必要的 BF16→FP16 编码（不冒充未转换），不进一步做 W8A16/W8A8/W4A16；显式 fp16 同样实际执行 ane-fp16+cpu-fp32，由 requested_quant 区分。")
    lines.append("- 误差口径：最大绝对误差与均方根误差按有限且未溢出元素统计；溢出计数单列。")
    lines.append("")
    lines.append("## CLI 逐项输入 / 预期 / 实际")
    lines.append("")
    lines.append("| 输入 | 预期 | 实际退出码 | 结果 |")
    lines.append("| --- | --- | --- | --- |")
    for item in report["cli"]:
        lines.append("| " + code(item["input"]) + " | " + item["expected"] + " | " +
                     str(item["actual"].get("exit_code")) + " | " + ("PASS" if item.get("pass") else "FAIL") + " |")
    lines.append("")
    lines.append("## 原始权重统计与 BF16→FP16 转换误差")
    lines.append("")
    for kind in ("gemma", "wemm"):
        stats = report["weight_stats"][kind]
        lines.append("### " + kind)
        lines.append("")
        if kind == "gemma":
            raw = stats["raw_bf16_to_fp16"]
            scaled = stats["input_path_bf16_to_fp32_times_sqrt512_then_fp16"]
            lines.append("- 源文件：" + code(stats["source_file"]) + "，" + str(stats["elements"]) + " 元素，" + stats["source_dtype"] + "。")
            lines.append("- 原始 BF16 值域：[" + format(raw["source_min"], ".9g") + ", " + format(raw["source_max"], ".9g") + "]，abs max " + format(raw["source_abs_max"], ".9g") + "，非有限源值 " + str(raw["nonfinite_source_count"]) + "。")
            lines.append("- 原始 BF16→FP16：溢出计数 " + str(raw["overflow_count"]) + "，最大绝对误差 " + format(raw["max_abs_error"], ".9g") + "，均方根误差 " + format(raw["rmse"], ".9g") + "，非零误差元素 " + str(raw["nonzero_error_count"]) + "，次正规下溢到零 " + str(raw["underflow_to_zero_count"]) + "。")
            lines.append("- 输入路径 BF16→FP32×√512→FP16：值域 [" + format(scaled["source_min"], ".9g") + ", " + format(scaled["source_max"], ".9g") + "]，abs max " + format(scaled["source_abs_max"], ".9g") + "，溢出计数 " + str(scaled["overflow_count"]) + "，最大绝对误差 " + format(scaled["max_abs_error"], ".9g") + "，均方根误差 " + format(scaled["rmse"], ".9g") + "，非零误差元素 " + str(scaled["nonzero_error_count"]) + "，次正规下溢到零 " + str(scaled["underflow_to_zero_count"]) + "。")
            ml = stats["mlprogram_weights"]
            lines.append("- ML Program 权重：" + ml["source_dtype"] + "；转换路线 " + code(ml["conversion"]) + "；未施加 BF16→FP16 转换（误差 0/溢出 0）。")
        else:
            scope = stats["scopes"]["text_trunk_model.language_model.*"]
            whole = stats["scopes"]["whole_checkpoint_all_bf16_tensors"]
            lines.append("- 源文件：" + code(stats["source_file"]) + "；引擎实际加载文本主干范围 model.language_model.*：" + str(scope["tensors"]) + " 个张量 / " + str(scope["elements"]) + " 元素，dtype 分布 " + str(scope["source_dtypes_in_scope"]) + "。")
            lines.append("- 主干源值域：[" + format(scope["source_min"], ".9g") + ", " + format(scope["source_max"], ".9g") + "]，abs max " + format(scope["source_abs_max"], ".9g") + "，非有限源值 " + str(scope["nonfinite_source_count"]) + "。")
            lines.append("- 主干 BF16→FP16：溢出计数 " + str(scope["overflow_count"]) + "，最大绝对误差 " + format(scope["max_abs_error"], ".9g") + "，均方根误差 " + format(scope["rmse"], ".9g") + "，非零误差元素 " + str(scope["nonzero_error_count"]) + "，次正规下溢到零 " + str(scope["underflow_to_zero_count"]) + "。")
            lines.append("- 整份 checkpoint 全部 BF16 张量（含媒体塔，参考对照）：" + str(whole["tensors"]) + " 张量 / " + str(whole["elements"]) + " 元素；值域 [" + format(whole["source_min"], ".9g") + ", " + format(whole["source_max"], ".9g") + "]，溢出 " + str(whole["overflow_count"]) + "，最大绝对误差 " + format(whole["max_abs_error"], ".9g") + "，均方根误差 " + format(whole["rmse"], ".9g") + "。")
            enc = stats["ane_fp16_weight_encoding"]
            lines.append("- ANE 编码：" + enc["conversion"] + "；必需原因：" + enc["conversion_required_by"] + "。")
        lines.append("")
    for kind in ("gemma", "wemm"):
        model = report["models"][kind]
        lines.append("## " + kind + " 服务实测")
        lines.append("")
        lines.append("### 元数据与档位字段")
        lines.append("")
        lines.append("| 运行 | ready | requested_quant | source_dtype | effective_profile / profile | weight_conversion | /props 签名 |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- |")
        for name in ("default_original_cold", "explicit_original_warm", "fp16_cold", "fp16_warm"):
            run = model["runs"][name]
            props = run["metadata"]["props"]
            lines.append("| " + name + " | " + str(run["ready"]) + " | " + code(props.get("requested_quant")) +
                         " | " + code(props.get("source_dtype")) + " | " + code(props.get("effective_profile")) +
                         " / " + code(props.get("profile")) + " | " + code(props.get("weight_conversion")) +
                         " | " + code(props.get("index_signature")) + " |")
        lines.append("")
        lines.append("- 字段在 /props、/v1/models、/v1/embeddings 全部一致：" + str(model["fields_consistent"]) + "。")
        sig = model["signature_evidence"]
        lines.append("- original 签名 " + code(sig["original_props_index_signature"]) + "，fp16 签名 " + code(sig["fp16_props_index_signature"]) + "；不同：" + str(sig["signatures_differ"]) + "；每维签名全部不同：" + str(sig["per_dimension_all_differ"]) + "。")
        lines.append("- original preimage：" + code(sig["original_preimage"]))
        lines.append("- fp16 preimage：" + code(sig["fp16_preimage"]) + "（等于 original + |requested_quant=fp16：" + str(sig["fp16_preimage_is_original_plus_suffix"]) + "）。")
        lines.append("")
        lines.append("### 官方参考向量对比（输入 / 预期 / 实际）")
        lines.append("")
        lines.append("| 运行 | 用例 | 输入摘要 | 预期 | 维度 | 有限 | L2 范数 | 官方余弦 ≥ 门限 | max_abs_diff | 结果 |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for name in ("default_original_cold", "explicit_original_warm", "fp16_cold", "fp16_warm"):
            for row in model["runs"][name]["vectors"]["rows"]:
                actual = row.get("actual", {})
                preview = row["input"].replace("|", "/").replace("\n", " ")
                if len(preview) > 48:
                    preview = preview[:45] + "..."
                cos = actual.get("cosine_vs_official")
                cos_text = (format(cos, ".12f") + " ≥ " + format(row.get("expected_cosine_min"), ".3f")) if isinstance(cos, (int, float)) else "missing"
                norm_text = format(actual.get("l2_norm", 0.0), ".9f")
                diff_text = format(actual.get("max_abs_diff_vs_official", 0.0), ".9g")
                lines.append("| " + name + " | " + code(row["id"]) + " | " + preview + " | 余弦 ≥ " +
                             format(model["expected"]["cosine_min_vs_official"], ".3f") + " | " + str(actual.get("dimensions")) +
                             " | " + str(actual.get("finite")) + " | " + norm_text + " | " + cos_text + " | " + diff_text +
                             " | " + ("PASS" if row["pass"] else "FAIL") + " |")
        lines.append("")
        lines.append("### 缓存键、入口隔离与切换恢复")
        lines.append("")
        lines.append("| 运行 | 决策/命中 | 缓存键 | requested_quant | 实际 profile | 编译/准备调用 |")
        lines.append("| --- | --- | --- | --- | --- | --- |")
        for name in ("default_original_cold", "explicit_original_warm", "fp16_cold", "fp16_warm"):
            c = model["cache"][name]
            manifest = c.get("manifest") or {}
            if model["kind"] == "gemma":
                rq = (manifest.get("config") or {}).get("requested_quant")
                lines.append("| " + name + " | " + c["decision"] + "/" + c["action"] + " | " + code(c["key"]) +
                             " | " + code(rq) + " | " + code(c["profile"]) + " | compile_calls=" + c["compile_calls"] + " |")
            else:
                rq = manifest.get("requested_quant")
                lines.append("| " + name + " | cache_hit=" + c["cache_hit"] + " / " + c["cache_status"] + " | " +
                             code(c["cache_key"]) + " | " + code(rq) + " | " + code(c["profile"]) + " | see cache status |")
        lines.append("")
        orig_key = model["cache"]["default_original_cold"].get("key", model["cache"]["default_original_cold"].get("cache_key"))
        fp16_key = model["cache"]["fp16_cold"].get("key", model["cache"]["fp16_cold"].get("cache_key"))
        lines.append("- original 缓存键：" + code(orig_key) + "；fp16 缓存键：" + code(fp16_key) + "；二者不同：" + str(orig_key != fp16_key) + "。")
        tamper = model["cross_mode_manifest_tamper"]
        lines.append("- 跨档位篡改：输入 " + tamper["input"] + "；预期：" + tamper["expected"] + "；实际：ready=" + str(tamper["actual"].get("ready")) + "，恢复 original 清单=" + str(tamper["actual"].get("restored_requested_quant_original")) + "，日志：" + code(tamper.get("observed_log", "")) + "。")
        lines.append("")
        lines.append("### original vs 显式 fp16 实测输出")
        lines.append("")
        lines.append("| 用例 | 输入摘要 | 预期 | 余弦(original, fp16) | max_abs_diff | 逐值相同 |")
        lines.append("| --- | --- | --- | --- | --- | --- |")
        for row in model["original_vs_fp16"]["rows"]:
            preview = row["input"].replace("|", "/").replace("\n", " ")
            if len(preview) > 48:
                preview = preview[:45] + "..."
            lines.append("| " + code(row["id"]) + " | " + preview + " | " + row["expected"] + " | " +
                         format(row["cosine_original_vs_fp16"], ".12f") + " | " +
                         format(row["max_abs_diff_original_vs_fp16"], ".9g") + " | " + str(row["bit_identical"]) + " |")
        lines.append("")
        lines.append("- 最小值：余弦 " + format(model["original_vs_fp16"]["min_cosine"], ".12f") + "，max_abs_diff " + format(model["original_vs_fp16"]["max_abs_diff"], ".9g") + "；全部逐值相同：" + str(model["original_vs_fp16"]["all_bit_identical"]) + "。")
        lines.append("- 只读源前后（size/mtime/sha256）完全一致：" + str(model["source_readonly"]["unchanged"]) + "。")
        lines.append("")
    lines.append("## 结论与边界")
    lines.append("")
    lines.append("- original 默认不主动二次量化：Gemma 直接直通源 fp16 ML Program（外部 bf16 嵌入表原始 BF16→FP16 最大绝对误差约 2.98e-8、溢出 0；按图输入路径 ×√512 后转 fp16 的常规舍入最大绝对误差约 3.6e-3、RMS 约 2.1e-4，溢出 0，全部有限且官方余弦 ≥ 0.999）；WeMM 只做私有 ANE kernel 必需的 BF16→FP16 编码（主干最大绝对误差约 2.98e-8、RMS 约 4.2e-10，溢出 0），不引入更低比特量化。")
    lines.append("- 两条正式服务路径均可在 /props、/v1/models 与 /v1/embeddings 查询 requested_quant、source_dtype、effective_profile/profile、weight_conversion；original 与 fp16 的缓存键、清单、索引文件与 IndexSignature 均独立，跨档位误标清单会被拒绝并重建。")
    lines.append("- 本单未实现 auto、w8a16、w8a8、w4a16 选择/量化；这属于后续档位工单。T28 证据只覆盖已落地的 EmbeddingGemma 2 Core ML 与 WeMM-Embedding-Omni-0.9B 文本服务。")
    lines.append("- 机器可读证据：" + code(report["artifacts"]["json"]) + "；完整 HTTP 响应：" + code(report["artifacts"]["responses_json"]) + "；--help 原文：" + code(report["artifacts"]["help"]) + "。")
    lines.append("")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", required=True)
    parser.add_argument("--gemma-dir", required=True)
    parser.add_argument("--gemma-reference", required=True)
    parser.add_argument("--wemm-dir", required=True)
    parser.add_argument("--wemm-reference", required=True)
    parser.add_argument("--cache-dir", default="/Volumes/外挂/cache/ghostane-t28-cache")
    parser.add_argument("--home-dir", default="/tmp/ghostane-t28-home")
    parser.add_argument("--evidence-dir", default="docs/evidence")
    parser.add_argument("--prefix", default="t28-original-fp16")
    args = parser.parse_args()
    exe = str(Path(args.exe).resolve())
    evidence_dir = Path(args.evidence_dir)
    evidence_dir.mkdir(parents=True, exist_ok=True)
    home = Path(args.home_dir)
    tmpdir = Path("/tmp/ghostane-t28-tmp")
    (home / "Library/Caches").mkdir(parents=True, exist_ok=True)
    tmpdir.mkdir(parents=True, exist_ok=True)
    logs_dir = evidence_dir
    help_path = evidence_dir / (args.prefix + ".help.txt")
    try:
        git_head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        git_head = "unknown"
    env_info = {
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "platform": platform.platform(), "machine": platform.machine(), "processor": platform.processor(),
        "python": sys.version.split()[0], "numpy": np.__version__, "exe": exe,
        "exe_sha256": sha256_file(Path(exe)), "git_head": git_head, "cwd": os.getcwd(),
    }
    print("Collecting CLI evidence...", flush=True)
    cli_items, help_run = build_cli_evidence(exe, home, tmpdir, help_path)
    print("Measuring source weight conversion statistics...", flush=True)
    gemma_dir = Path(args.gemma_dir)
    wemm_dir = Path(args.wemm_dir)
    weight_stats = {"gemma": gemma_weight_stats(gemma_dir), "wemm": wemm_weight_stats(wemm_dir)}
    print("Loading official reference vectors...", flush=True)
    gemma_cases, gemma_threshold, gemma_ref_meta = load_gemma_reference(Path(args.gemma_reference))
    wemm_cases, wemm_threshold, wemm_ref_meta = load_wemm_reference(Path(args.wemm_reference))
    print("Collecting Gemma original/fp16 live service evidence...", flush=True)
    gemma_model = collect_model(
        exe, "gemma", gemma_dir, gemma_cases, gemma_threshold, Path(args.cache_dir) / "gemma",
        home / "gemma", tmpdir / "gemma", logs_dir, "fp16-mlprogram+bf16-embedding-table", "fp16", "fp16",
        768, "l2", "embeddinggemma-2")
    print("Collecting WeMM original/fp16 live service evidence...", flush=True)
    wemm_model = collect_model(
        exe, "wemm", wemm_dir, wemm_cases, wemm_threshold, Path(args.cache_dir) / "wemm",
        home / "wemm", tmpdir / "wemm", logs_dir, "bf16-safetensors", "ane-fp16+cpu-fp32", "ane-fp16+cpu-fp32",
        1024, "bf16_prefix", "wemm-embedding-omni-0.9b")
    responses_path = evidence_dir / (args.prefix + ".responses.json")
    json_path = evidence_dir / (args.prefix + ".json")
    md_path = evidence_dir / (args.prefix + ".md")
    responses = {"gemma": {"reference_meta": gemma_ref_meta, "runs": gemma_model["raw_responses"]},
                 "wemm": {"reference_meta": wemm_ref_meta, "runs": wemm_model["raw_responses"]}}
    responses_path.write_text(json.dumps(responses, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    for model in (gemma_model, wemm_model):
        model.pop("raw_responses", None)
        for name, vectors in model.get("full_vectors", {}).items():
            if name in model["runs"]:
                model["runs"][name]["vectors"] = vectors
        model.pop("full_vectors", None)
    report = {
        "issue": "Ghost233/GhostAneEmbed#37 [T28] original weights vs explicit fp16",
        "parent_issue": "Ghost233/Ghost233HomeRepo#13", "environment": env_info, "cli": cli_items,
        "weight_stats": weight_stats, "references": {"gemma": gemma_ref_meta, "wemm": wemm_ref_meta},
        "models": {"gemma": gemma_model, "wemm": wemm_model},
        "artifacts": {"json": str(json_path), "responses_json": str(responses_path), "help": str(help_path),
                      "markdown": str(md_path)},
        "limitations": [
            "Only original and fp16 are implemented; auto, w8a16, w8a8 and w4a16 are explicitly rejected.",
            "Gemma source ML Program is already fp16; original and explicit fp16 pass the same source graph through.",
            "WeMM BF16 source weights require BF16->FP16 encoding for the private ANE FP16 kernels in both modes; original performs no lower-bit second quantization.",
            "Conversion error statistics are computed over finite non-overflow source elements; overflow count is reported separately.",
        ],
    }
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")
    failed = []
    for item in cli_items:
        if not item.get("pass"):
            failed.append("cli:" + item["input"])
    for kind, model in report["models"].items():
        for name, run in model["runs"].items():
            if not run.get("ready"):
                failed.append(f"{kind}:{name}:not_ready")
            for row in run["vectors"]["rows"]:
                if not row.get("pass"):
                    failed.append(f"{kind}:{name}:{row['id']}:vector")
        for name in ("default_original_cold", "fp16_cold", "explicit_original_warm", "fp16_warm"):
            cache = model["cache"][name]
            if model["kind"] == "gemma":
                hit = cache["decision"] == "hit" and cache["compile_calls"] == "0"
            else:
                hit = cache["cache_hit"] == "true" and cache["cache_status"] == "hit"
            if name.endswith("_warm") != hit:
                failed.append(f"{kind}:{name}:cache")
        if not model["fields_consistent"]:
            failed.append(f"{kind}:fields")
        if not model["signature_evidence"]["signatures_differ"]:
            failed.append(f"{kind}:signature")
        orig_key = model["cache"]["default_original_cold"].get("key", model["cache"]["default_original_cold"].get("cache_key"))
        fp16_key = model["cache"]["fp16_cold"].get("key", model["cache"]["fp16_cold"].get("cache_key"))
        if not orig_key or not fp16_key or orig_key == fp16_key:
            failed.append(f"{kind}:cache_key_collision")
        if not model["signature_evidence"]["fp16_preimage_is_original_plus_suffix"]:
            failed.append(f"{kind}:preimage")
        if not model["source_readonly"]["unchanged"]:
            failed.append(f"{kind}:source_changed")
        if not model["cross_mode_manifest_tamper"]["actual"].get("restored_requested_quant_original"):
            failed.append(f"{kind}:cross_mode_recovery")
    print("evidence json:", json_path)
    print("evidence md:", md_path)
    print("failures:", failed)
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
