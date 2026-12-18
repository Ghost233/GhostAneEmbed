#!/usr/bin/env python3
"""External acceptance evidence collector for T23 WeMM 0.9B formal text service.

This is an external harness, never imported by the native engine runtime. It
starts the real ghost-ane-embed process, drives public HTTP endpoints over
loopback, records readiness, official/reference cosines, rejection/recovery,
latency quantiles, cold/warm prepared-cache startup, T20 CPU vectors and
private-ANE-unavailable diagnostics. Run with the acceptance Python venv.
"""
from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import math
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np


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
        data = response.read().decode("utf-8", "replace")
        status = response.status
    except OSError as exc:
        status = 0
        data = json.dumps({"client_error": str(exc)})
    finally:
        conn.close()
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return status, data, elapsed_ms


def parse_json(text: str):
    try:
        return json.loads(text)
    except Exception:
        return None


def embed_body(text: str) -> str:
    return json.dumps({"input": text}, ensure_ascii=False)


def start_service(exe: str, model_dir: str, cache_dir: str, log_path: Path, env_extra=None, extra_args=None):
    port = reserve_port()
    args = [exe, "-m", model_dir, "--host", "127.0.0.1", "--port", str(port), "--cache-dir", cache_dir]
    if extra_args:
        args.extend(extra_args)
    env = dict(os.environ)
    env.pop("GHOSTANE_ANE_LIBRARY_PATH", None)
    if env_extra:
        env.update(env_extra)
    log_file = open(log_path, "w", encoding="utf-8")
    started = time.perf_counter()
    proc = subprocess.Popen(args, stdout=log_file, stderr=subprocess.STDOUT, env=env)
    return proc, port, started, log_file


def wait_ready(proc, port, timeout_s: float = 240.0):
    obs = {
        "first_health_status": None,
        "first_health_body": None,
        "loading_health_samples": 0,
        "loading_embedding_status": None,
        "loading_embedding_body": None,
        "ready_health_status": None,
        "ready_health_body": None,
        "ready_wall_ms": None,
        "saw_loading_503": False,
    }
    start = time.perf_counter()
    wait_start = time.perf_counter()
    while time.perf_counter() - wait_start < 30.0:
        if proc.poll() is not None:
            return obs
        if try_connect(port):
            break
        time.sleep(0.01)
    else:
        return obs
    while time.perf_counter() - start < timeout_s:
        status, body, _ = http_request(port, "GET", "/health", timeout=10.0)
        if obs["first_health_status"] is None and status != 0:
            obs["first_health_status"] = status
            obs["first_health_body"] = body
        if status == 503 and "loading" in body:
            obs["saw_loading_503"] = True
            obs["loading_health_samples"] += 1
            if obs["loading_embedding_status"] is None:
                es, eb, _ = http_request(port, "POST", "/v1/embeddings", embed_body("hello world"))
                obs["loading_embedding_status"] = es
                obs["loading_embedding_body"] = eb
        if status == 200 and "ok" in body:
            obs["ready_health_status"] = status
            obs["ready_health_body"] = body
            obs["ready_wall_ms"] = (time.perf_counter() - start) * 1000.0
            return obs
        if proc.poll() is not None:
            return obs
        time.sleep(0.02)
    return obs


def stop_service(proc, log_file, timeout_s: float = 30.0):
    if proc.poll() is None:
        proc.terminate()
    try:
        exit_code = proc.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        proc.kill()
        exit_code = proc.wait()
    log_file.flush()
    log_file.close()
    return exit_code


PREPARED_RE = re.compile(
    r"wemm ANE trunk prepared: layers=(\d+) \(gdn=(\d+) full_attention=(\d+)\) kernels=(\d+) "
    r"profile=(\S+) bucket=(\d+) output_dim=(\d+) tokenizer_load_ms=([\d.]+) "
    r"weight_prepare_ms=([\d.]+) ane_compile_ms=([\d.]+) ane_load_ms=([\d.]+) "
    r"total_prepare_ms=([\d.]+) peak_rss_mb=([\d.]+) cache_hit=(true|false) cache_enabled=(\d+) "
    r"cache_status=(\S+) cache_key=(\S+) cache_lookup_ms=([\d.]+) weights_hash_ms=([\d.]+) "
    r"cache_read_ms=([\d.]+) cache_write_ms=([\d.]+) source_weights_sha256=(\S+)"
)
KERNEL_RE = re.compile(
    r"wemm kernel (\d+)/(\d+) (\S+)\s+(\d+)->(\d+) L=(\d+) compile_ms=([\d.]+) load_ms=([\d.]+)"
)
REQUEST_RE = re.compile(
    r"wemm request ok: tokens=(\d+) dim=(\d+) ane_layers=(\d+) ane_kernels=(\d+) "
    r"tokenize_ms=([\d.]+) forward_ms=([\d.]+) total_ms=([\d.]+) ane_eval_ms=([\d.]+) "
    r"ane_pack_ms=([\d.]+) ane_unpack_ms=([\d.]+) cpu_aux_ms=([\d.]+) "
    r"embedding_lookup_ms=([\d.]+) final_norm_pool_ms=([\d.]+) other_ms=([\d.]+) peak_rss_mb=([\d.]+)"
)
REJECT_RE = re.compile(
    r"wemm request rejected: tokens=(\d+) limit=(\d+) tokenize_ms=([\d.]+) total_ms=([\d.]+)"
)


def parse_service_log(text: str):
    result = {"prepared": None, "kernels": [], "requests": [], "rejected": [], "ready_line": None}
    for line in text.splitlines():
        m = PREPARED_RE.search(line)
        if m:
            names = [
                "layers", "gdn_layers", "full_attention_layers", "kernel_count", "profile", "bucket_tokens",
                "output_dimension", "tokenizer_load_ms", "weight_prepare_ms", "ane_compile_ms", "ane_load_ms",
                "total_prepare_ms", "peak_rss_mb", "cache_hit", "cache_enabled", "cache_status", "cache_key",
                "cache_lookup_ms", "weights_hash_ms", "cache_read_ms", "cache_write_ms", "source_weights_sha256",
            ]
            vals = list(m.groups())
            for key in names[7:]:
                if key not in ("profile", "cache_hit", "cache_status", "cache_key", "source_weights_sha256"):
                    idx = names.index(key)
                    vals[idx] = float(vals[idx]) if "." in vals[idx] or key.endswith("_ms") else int(vals[idx])
            for idx in range(4):
                vals[idx] = int(vals[idx])
            vals[5] = int(vals[5])
            vals[6] = int(vals[6])
            vals[names.index("cache_hit")] = vals[names.index("cache_hit")] == "true"
            vals[names.index("cache_enabled")] = int(vals[names.index("cache_enabled")])
            result["prepared"] = dict(zip(names, vals))
            continue
        m = KERNEL_RE.search(line)
        if m:
            result["kernels"].append({
                "index": int(m.group(1)), "total": int(m.group(2)), "tag": m.group(3),
                "input_features": int(m.group(4)), "output_features": int(m.group(5)),
                "spatial_length": int(m.group(6)), "compile_ms": float(m.group(7)), "load_ms": float(m.group(8)),
            })
            continue
        m = REQUEST_RE.search(line)
        if m:
            result["requests"].append({
                "tokens": int(m.group(1)), "dim": int(m.group(2)), "ane_layers": int(m.group(3)),
                "ane_kernels": int(m.group(4)), "tokenize_ms": float(m.group(5)), "forward_ms": float(m.group(6)),
                "total_ms": float(m.group(7)), "ane_eval_ms": float(m.group(8)), "ane_pack_ms": float(m.group(9)),
                "ane_unpack_ms": float(m.group(10)), "cpu_aux_ms": float(m.group(11)),
                "embedding_lookup_ms": float(m.group(12)), "final_norm_pool_ms": float(m.group(13)),
                "other_ms": float(m.group(14)), "peak_rss_mb": float(m.group(15)),
            })
            continue
        m = REJECT_RE.search(line)
        if m:
            result["rejected"].append({
                "tokens": int(m.group(1)), "limit": int(m.group(2)),
                "tokenize_ms": float(m.group(3)), "total_ms": float(m.group(4)),
            })
            continue
        if "embedding engine ready: model=wemm-embedding-omni-0.9b" in line:
            result["ready_line"] = line.strip()
    return result


def quantiles(values):
    if not values:
        return None
    arr = np.asarray(values, dtype=np.float64)
    return {
        "n": int(arr.size),
        "min": float(np.min(arr)),
        "mean": float(np.mean(arr)),
        "p50": float(np.percentile(arr, 50)),
        "p90": float(np.percentile(arr, 90)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "max": float(np.max(arr)),
    }


def l2(v):
    arr = np.asarray(v, dtype=np.float64)
    return float(np.sqrt(np.sum(arr * arr)))


def cosine(a, b):
    left = np.asarray(a, dtype=np.float64)
    right = np.asarray(b, dtype=np.float64)
    if left.shape != right.shape or left.size == 0:
        return float("nan")
    return float(np.sum(left * right) / (np.linalg.norm(left) * np.linalg.norm(right)))


def max_abs(a, b):
    left = np.asarray(a, dtype=np.float64)
    right = np.asarray(b, dtype=np.float64)
    return float(np.max(np.abs(left - right))) if left.shape == right.shape else float("inf")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", default="./build/ghost-ane-embed")
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--reference-dir", default="tools/wemm_reference/references/WeMM-Embedding-Omni-0.9B")
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--evidence-dir", default="docs/evidence")
    parser.add_argument("--prefix", default="t23-wemm-0.9b-text-service")
    parser.add_argument("--samples", type=int, default=31)
    args = parser.parse_args()

    exe = str(Path(args.exe).resolve())
    model_dir = str(Path(args.model_dir).resolve())
    reference_dir = Path(args.reference_dir).resolve()
    cache_dir = str(Path(args.cache_dir).resolve())
    evidence_dir = Path(args.evidence_dir).resolve()
    evidence_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.prefix
    temp_root = Path(tempfile.mkdtemp(prefix="ghostane-t23-evidence-", dir="/tmp"))
    tmp_for_services = temp_root / "tmp"
    tmp_for_services.mkdir()

    manifest = json.loads((reference_dir / "manifest.json").read_text(encoding="utf-8"))
    vectors = np.load(reference_dir / "vectors.npz")
    cases = []
    for entry in manifest["cases"]:
        case_id = entry["id"]
        case_npz = np.load(reference_dir / f"{case_id}.npz")
        token_ids = [int(round(float(x))) for x in case_npz["tokenization/input_ids"].reshape(-1)]
        cases.append({
            "id": case_id, "input": entry["text"], "official_token_ids": token_ids,
            "official_1024": vectors[f"{case_id}__1024"].astype(np.float64),
        })

    before_snapshot = {
        p.name: [p.stat().st_size, p.stat().st_mtime_ns] for p in sorted(Path(model_dir).iterdir())
    }

    # ------------------------------------------------------------------ cold service run
    cold_log_path = evidence_dir / f"{prefix}.service-cold.log"
    cold_proc, cold_port, cold_started, cold_log_file = start_service(
        exe, model_dir, cache_dir, cold_log_path, env_extra={"TMPDIR": str(tmp_for_services)})
    cold_ready = wait_ready(cold_proc, cold_port, 240.0)
    cold_order = []
    if cold_ready.get("ready_health_status") == 200:
        def cold_post(label: str, body: str):
            status, text, elapsed = http_request(cold_port, "POST", "/v1/embeddings", body)
            if status == 200:
                cold_order.append({"label": label, "status": status, "client_ms": elapsed, "raw": text})
            return status, text, elapsed

        official_cases = []
        for case in cases:
            status, text, elapsed = cold_post("official:" + case["id"], embed_body(case["input"]))
            root = parse_json(text)
            official_cases.append({
                "id": case["id"], "input": case["input"], "http_status": status,
                "client_ms": elapsed, "response": root, "raw_error": None if root and "error" not in root else text[:500],
            })
        responses_doc = {
            "model": "wemm-embedding-omni-0.9b",
            "endpoint": "POST /v1/embeddings",
            "cases": [{"id": c["id"], "input": c["input"], "http": c["http_status"], "response": c["response"]}
                      for c in official_cases],
        }
        (evidence_dir / f"{prefix}.responses.json").write_text(
            json.dumps(responses_doc, ensure_ascii=False, indent=2), encoding="utf-8")

        # Request options: explicit model echo, encoding_format=float, input_type=raw.
        option_status, option_text, option_ms = cold_post(
            "options", json.dumps({"input": cases[0]["input"], "model": "my-wemm-index",
                                   "encoding_format": "float", "input_type": "raw"}, ensure_ascii=False))

        # Rejections.
        rejects = [
            ("batch-string-array", json.dumps({"input": ["hello", "world"]}), "single string"),
            ("empty-array", json.dumps({"input": []}), "single string"),
            ("messages", json.dumps({"messages": [{"role": "user", "content": "hi"}]}), "messages"),
            ("dimensions-mrl", json.dumps({"input": "hi", "dimensions": 256}), "dimensions"),
            ("encoding-base64", json.dumps({"input": "hi", "encoding_format": "base64"}), "only 'float'"),
            ("input-type-query", json.dumps({"input": "hi", "input_type": "query"}), "raw"),
            ("input-type-document", json.dumps({"input": "hi", "input_type": "document"}), "raw"),
            ("unknown-field", json.dumps({"input": "hi", "nope": 1}), "unknown field"),
            ("malformed-json", "{not json", "invalid JSON"),
            ("missing-input", json.dumps({"model": "x"}), "input"),
            ("numeric-input", json.dumps({"input": 42}), "string"),
        ]
        rejection_results = []
        for name, body, needle in rejects:
            status, text, elapsed = http_request(cold_port, "POST", "/v1/embeddings", body)
            root = parse_json(text) or {}
            error = root.get("error") if isinstance(root, dict) else None
            rejection_results.append({
                "case": name, "request": body, "status": status, "error": error,
                "expected_needle": needle, "needle_present": bool(error and needle in error),
                "client_ms": elapsed,
            })
        overflow_text = "word " * 80
        try:
            from tokenizers import Tokenizer as HFTokenizer
            hf_tok = HFTokenizer.from_file(str(Path(model_dir) / "tokenizer.json"))
            rendered = "\n<|im_start|>user\n" + overflow_text.strip() + "<|im_end|>\n"
            overflow_expected_tokens = len(hf_tok.encode(rendered, add_special_tokens=False).ids) + 1
        except Exception:
            overflow_expected_tokens = None
        over_status, over_text, over_elapsed = cold_post("overflow", embed_body(overflow_text))
        over_root = parse_json(over_text) or {}
        over_error = over_root.get("error") if isinstance(over_root, dict) else None
        rejection_results.append({
            "case": "overlong-64-token-bucket", "request": embed_body(overflow_text), "status": over_status,
            "error": over_error, "expected_needle": "too long", "needle_present": bool(over_error and "too long" in over_error),
            "expected_token_count": overflow_expected_tokens,
            "reports_real_token_count": bool(over_error and overflow_expected_tokens is not None and
                                              str(overflow_expected_tokens) in over_error),
            "reports_limit_64": bool(over_error and "64" in over_error),
            "client_ms": over_elapsed,
        })
        get_status, get_text, get_ms = http_request(cold_port, "GET", "/v1/embeddings")
        rejection_results.append({"case": "GET-method", "request": "GET /v1/embeddings", "status": get_status,
                                  "error": get_text[:300], "expected_needle": "405", "needle_present": get_status == 405,
                                  "client_ms": get_ms})
        tok_status, tok_text, _ = http_request(cold_port, "POST", "/tokenize", json.dumps({"content": "hello world"}))
        detok_status, detok_text, _ = http_request(cold_port, "POST", "/detokenize", json.dumps({"tokens": [1, 2]}))
        rejection_results.append({"case": "tokenize-weMM-501", "request": "POST /tokenize", "status": tok_status,
                                  "error": tok_text[:300], "expected_needle": "not implemented for WeMM",
                                  "needle_present": "not implemented for WeMM" in tok_text})
        rejection_results.append({"case": "detokenize-weMM-501", "request": "POST /detokenize", "status": detok_status,
                                  "error": detok_text[:300], "expected_needle": "not implemented for WeMM",
                                  "needle_present": "not implemented for WeMM" in detok_text})

        # Recovery after rejections (same official en vector expected bit-identical).
        rec_status, rec_text, rec_ms = cold_post("recovery:" + cases[0]["id"], embed_body(cases[0]["input"]))
        recovery_response = parse_json(rec_text)

        # Warm-up then latency samples.
        warmup = []
        for case in cases:
            st, _, ms = cold_post("warmup:" + case["id"], embed_body(case["input"]))
            warmup.append({"case": case["id"], "status": st, "client_ms": ms})
        for case in cases:
            for sample in range(args.samples):
                status, text, elapsed = cold_post(f"latency:{case['id']}:{sample}", embed_body(case["input"]))

    cold_exit = stop_service(cold_proc, cold_log_file)
    cold_log_text = cold_log_path.read_text(encoding="utf-8")
    cold_parsed = parse_service_log(cold_log_text)
    # Map recorded client requests to server request log lines in order.
    ok_logs = cold_parsed["requests"]
    if len(ok_logs) == len(cold_order):
        for entry, server in zip(cold_order, ok_logs):
            entry["server"] = server
    latency_summary = {}
    latency_entries = [e for e in cold_order if e["label"].startswith("latency:")]
    for case in cases:
        entries = [e for e in latency_entries if e["label"].startswith("latency:" + case["id"] + ":")]
        if not entries:
            continue
        summary = {"n": len(entries), "statuses_all_200": all(e["status"] == 200 for e in entries),
                   "client_ms": quantiles([e["client_ms"] for e in entries])}
        for key in ["forward_ms", "total_ms", "ane_eval_ms", "ane_pack_ms", "ane_unpack_ms", "cpu_aux_ms",
                    "tokenize_ms", "embedding_lookup_ms", "final_norm_pool_ms", "other_ms"]:
            vals = [e["server"][key] for e in entries if "server" in e]
            if vals:
                summary[key] = quantiles(vals)
        latency_summary[case["id"]] = summary

    # ------------------------------------------------------------------ warm cache service run
    warm_log_path = evidence_dir / f"{prefix}.service-warm.log"
    warm_proc, warm_port, warm_started, warm_log_file = start_service(
        exe, model_dir, cache_dir, warm_log_path, env_extra={"TMPDIR": str(tmp_for_services)})
    warm_ready = wait_ready(warm_proc, warm_port, 240.0)
    warm_request = None
    if warm_ready.get("ready_health_status") == 200:
        st, text, ms = http_request(warm_port, "POST", "/v1/embeddings", embed_body(cases[0]["input"]))
        warm_request = {"status": st, "client_ms": ms, "response": parse_json(text)}
    warm_exit = stop_service(warm_proc, warm_log_file)
    warm_log_text = warm_log_path.read_text(encoding="utf-8")
    warm_parsed = parse_service_log(warm_log_text)

    # ------------------------------------------------------------------ T20 CPU FP32 reference
    t20_report_path = evidence_dir / f"{prefix}.t20-cpu-report.json"
    env_t20 = dict(os.environ)
    env_t20.pop("GHOSTANE_ANE_LIBRARY_PATH", None)
    t20 = subprocess.run(
        [exe, "-m", model_dir, "--self-check", "--reference-dir", str(reference_dir),
         "--self-check-output", str(t20_report_path)],
        capture_output=True, text=True, timeout=300, env=env_t20)
    (evidence_dir / f"{prefix}.t20-cpu.stdout.txt").write_text(t20.stdout, encoding="utf-8")
    (evidence_dir / f"{prefix}.t20-cpu.stderr.txt").write_text(t20.stderr, encoding="utf-8")
    t20_vectors = {}
    if t20.returncode == 0 and t20_report_path.exists():
        t20_doc = json.loads(t20_report_path.read_text(encoding="utf-8"))
        for entry in t20_doc.get("results", []):
            if entry.get("dimension") == 1024:
                t20_vectors[entry["case"]] = np.asarray(entry["embedding"], dtype=np.float64)

    # ------------------------------------------------------------------ metric comparison
    official_metrics = []
    for case in cases:
        resp = next(c for c in official_cases if c["id"] == case["id"])
        root = resp.get("response") or {}
        data = root.get("data") if isinstance(root, dict) else None
        emb = data[0]["embedding"] if data and len(data) == 1 and isinstance(data[0], dict) else None
        usage = root.get("usage", {}) if isinstance(root, dict) else {}
        entry = {
            "case": case["id"], "input": case["input"], "http_status": resp["http_status"],
            "client_ms": resp["client_ms"],
            "expected_tokens": len(case["official_token_ids"]),
            "actual_prompt_tokens": usage.get("prompt_tokens"), "actual_total_tokens": usage.get("total_tokens"),
            "response_model": root.get("model") if isinstance(root, dict) else None,
            "response_object": root.get("object") if isinstance(root, dict) else None,
            "data_length": len(data) if isinstance(data, list) else None,
            "embedding_dimension": len(emb) if isinstance(emb, list) else None,
        }
        if isinstance(emb, list):
            vec = np.asarray(emb, dtype=np.float64)
            entry.update({
                "finite": bool(np.isfinite(vec).all()),
                "l2_norm": l2(vec),
                "l2_norm_abs_error": abs(l2(vec) - 1.0),
                "cosine_official_t19": cosine(vec, case["official_1024"]),
                "max_abs_diff_official_t19": max_abs(vec, case["official_1024"]),
            })
            if case["id"] in t20_vectors:
                entry.update({
                    "cosine_t20_cpu_fp32": cosine(vec, t20_vectors[case["id"]]),
                    "max_abs_diff_t20_cpu_fp32": max_abs(vec, t20_vectors[case["id"]]),
                })
        official_metrics.append(entry)

    option_root = parse_json(option_text) or {}
    option_emb = None
    if isinstance(option_root, dict):
        data = option_root.get("data")
        if data and isinstance(data[0], dict):
            option_emb = data[0].get("embedding")
    recovery_emb = None
    if isinstance(recovery_response, dict):
        data = recovery_response.get("data")
        if data and isinstance(data[0], dict):
            recovery_emb = data[0].get("embedding")
    option_vector_identical = bool(option_emb is not None and official_cases and
                                    option_emb == official_cases[0]["response"]["data"][0]["embedding"])
    recovery_vector_identical = bool(recovery_emb is not None and
                                     recovery_emb == official_cases[0]["response"]["data"][0]["embedding"])
    warm_vector_identical = bool(
        warm_request and warm_request.get("response") and isinstance(warm_request["response"], dict) and
        warm_request["response"].get("data") and
        warm_request["response"]["data"][0].get("embedding") ==
        official_cases[0]["response"]["data"][0]["embedding"])

    # ------------------------------------------------------------------ negative ANE diagnostics
    negative = []
    for label, lib_path in [
        ("dlopen", str(temp_root / "missing" / "AppleNeuralEngine.framework" / "AppleNeuralEngine")),
        ("resolve_classes", "/usr/lib/libSystem.B.dylib"),
    ]:
        env_bad = dict(os.environ)
        env_bad["GHOSTANE_ANE_LIBRARY_PATH"] = lib_path
        env_bad["TMPDIR"] = str(tmp_for_services)
        port = reserve_port()
        started = time.perf_counter()
        try:
            proc = subprocess.run(
                [exe, "-m", model_dir, "--host", "127.0.0.1", "--port", str(port), "--cache-dir", cache_dir],
                capture_output=True, text=True, timeout=90, env=env_bad)
            exit_code, out, err = proc.returncode, proc.stdout, proc.stderr
            timed_out = False
        except subprocess.TimeoutExpired as exc:
            exit_code, out, err = None, exc.stdout or "", exc.stderr or ""
            timed_out = True
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        neg_file = evidence_dir / f"{prefix}.negative-{label}.txt"
        neg_file.write_text(
            f"$ GHOSTANE_ANE_LIBRARY_PATH={lib_path} {exe} -m {model_dir} --host 127.0.0.1 --port {port} --cache-dir {cache_dir}\n"
            f"[exit_code={exit_code} timed_out={timed_out} elapsed_ms={elapsed_ms:.1f}]\n"
            f"--- stderr ---\n{err}\n--- stdout ---\n{out}\n", encoding="utf-8")
        negative.append({
            "case": label, "library_path": lib_path, "exit_code": exit_code, "timed_out": timed_out,
            "elapsed_ms": elapsed_ms,
            "has_stage": f"stage={label}" in err,
            "states_no_cpu_fallback": "never falls back to CPU" in err,
            "no_ready_log": "embedding engine ready" not in err,
            "log_file": neg_file.name,
        })

    # ------------------------------------------------------------------ help / host / source
    help_run = subprocess.run([exe, "--help"], capture_output=True, text=True, timeout=30)
    (evidence_dir / f"{prefix}.help.txt").write_text(
        f"[exit_code={help_run.returncode}]\n{help_run.stdout}\n--- stderr ---\n{help_run.stderr}", encoding="utf-8")

    def sysctl(name: str):
        try:
            return subprocess.run(["sysctl", "-n", name], capture_output=True, text=True, timeout=5).stdout.strip()
        except Exception:
            return None

    after_snapshot = {
        p.name: [p.stat().st_size, p.stat().st_mtime_ns] for p in sorted(Path(model_dir).iterdir())
    }
    cache_files = [p for p in Path(cache_dir).rglob("*") if p.is_file()] if Path(cache_dir).exists() else []
    cache_bytes = sum(p.stat().st_size for p in cache_files)

    evidence = {
        "tool": "ghost-ane-embed",
        "task": "T23 WeMM-Embedding-Omni-0.9B formal text service",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "host": {
            "chip": sysctl("machdep.cpu.brand_string"), "model": sysctl("hw.model"),
            "memory_bytes": int(sysctl("hw.memsize") or 0), "os_version": sysctl("kern.osproductversion"),
            "os_build": sysctl("kern.osversion"), "python": sys.version.split()[0],
            "numpy": np.__version__,
        },
        "model": {
            "id": manifest["model"]["id"], "revision": manifest["model"]["revision"],
            "directory": model_dir, "source_weights_sha256": cold_parsed["prepared"]["source_weights_sha256"]
            if cold_parsed["prepared"] else None,
            "manifest_files": manifest["model"].get("files"),
            "directory_before": before_snapshot, "directory_after": after_snapshot,
            "source_read_only_unchanged": before_snapshot == after_snapshot,
        },
        "reference": {
            "directory": str(reference_dir), "profile": manifest["profile"],
            "manifest_sha256": hashlib.sha256((reference_dir / "manifest.json").read_bytes()).hexdigest(),
            "thresholds": {"fp16_vs_high_precision_source": 0.999, "bf16_prefix_norm_atol": 0.005},
        },
        "runtime_profile": {
            "model_name": "wemm-embedding-omni-0.9b", "output_dimension": 1024,
            "bucket_tokens": 64, "layers": 24, "gdn_layers": 18, "full_attention_layers": 6,
            "ane_kernel_count": 96, "ane_profile": "ane-fp16",
            "gdn_state_dtype": "fp32", "cpu_auxiliary": "full-attention softmax, RoPE, RMSNorm, gating, residual adds, embedding lookup, pooling",
            "tokenizer_template": "native WeMM user-turn template + trailing <embedding> 248077",
            "pooling": "native bf16_prefix L2 normalize (1024-d)",
        },
        "loading": {
            "cold": cold_ready, "warm": warm_ready,
            "loading_embedding_503": cold_ready.get("loading_embedding_status") == 503,
        },
        "service_cold": {
            "exit_code": cold_exit, "log_file": cold_log_path.name,
            "prepared": cold_parsed["prepared"], "kernels": cold_parsed["kernels"],
            "ready_line": cold_parsed["ready_line"],
            "request_log_count": len(cold_parsed["requests"]),
            "first_server_request": cold_parsed["requests"][0] if cold_parsed["requests"] else None,
            "peak_rss_mb_after_requests": cold_parsed["requests"][-1]["peak_rss_mb"] if cold_parsed["requests"] else None,
        },
        "service_warm": {
            "exit_code": warm_exit, "log_file": warm_log_path.name,
            "prepared": warm_parsed["prepared"], "ready_line": warm_parsed["ready_line"],
            "request": {
                "status": warm_request["status"] if warm_request else None,
                "client_ms": warm_request["client_ms"] if warm_request else None,
                "server": warm_parsed["requests"][0] if warm_parsed["requests"] else None,
                "vector_identical_to_cold": warm_vector_identical,
            },
        },
        "cache": {
            "directory": cache_dir, "prepared_dir": cold_parsed["prepared"].get("cache_key") if cold_parsed["prepared"] else None,
            "cold_hit": cold_parsed["prepared"].get("cache_hit") if cold_parsed["prepared"] else None,
            "warm_hit": warm_parsed["prepared"].get("cache_hit") if warm_parsed["prepared"] else None,
            "cold_status": cold_parsed["prepared"].get("cache_status") if cold_parsed["prepared"] else None,
            "warm_status": warm_parsed["prepared"].get("cache_status") if warm_parsed["prepared"] else None,
            "cached_files": len(cache_files), "cached_bytes": cache_bytes,
        },
        "official_cases": official_metrics,
        "request_options": {
            "status": option_status, "model_echo": option_root.get("model") if isinstance(option_root, dict) else None,
            "vector_identical_to_default": option_vector_identical, "client_ms": option_ms,
            "response_raw_error": None if option_status == 200 else option_text[:300],
        },
        "rejections": rejection_results,
        "recovery": {
            "status": rec_status, "client_ms": rec_ms,
            "vector_identical_to_baseline": recovery_vector_identical,
        },
        "warmup": warmup,
        "latency": latency_summary,
        "t20_cpu_reference": {
            "exit_code": t20.returncode, "report_file": t20_report_path.name,
            "stdout_file": f"{prefix}.t20-cpu.stdout.txt", "stderr_file": f"{prefix}.t20-cpu.stderr.txt",
            "vector_cases_1024": sorted(t20_vectors.keys()),
        },
        "private_ane_unavailable": negative,
        "help_file": f"{prefix}.help.txt",
        "responses_file": f"{prefix}.responses.json",
    }
    evidence_path = evidence_dir / f"{prefix}.json"
    evidence_path.write_text(json.dumps(evidence, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "evidence": str(evidence_path),
        "cold_ready_ms": cold_ready.get("ready_wall_ms"),
        "warm_ready_ms": warm_ready.get("ready_wall_ms"),
        "cold_cache": evidence["cache"]["cold_status"],
        "warm_cache": evidence["cache"]["warm_status"],
        "min_cosine_official": min((c.get("cosine_official_t19", -1) for c in official_metrics), default=None),
        "min_cosine_t20": min((c.get("cosine_t20_cpu_fp32", -1) for c in official_metrics), default=None),
    }, ensure_ascii=False, indent=2))
    shutil.rmtree(temp_root, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
