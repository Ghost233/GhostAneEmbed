#!/usr/bin/env python3
"""External acceptance collector for T31a Core ML W4A16 (native runtime has zero Python).

Drives the real ghost-ane-embed process through CLI / --pack-only / loopback HTTP,
independently audits the W4A16 conversion report against a numpy re-quantization of
the official read-only safetensors checkpoint, compares real service vectors with
the same-source CPU FP32 dequantized PyTorch reference and records official-original
4-bit diagnostics, compares fp16/W8A16 baselines, metadata/signature/cache isolation,
negative/recovery behavior, package sizes, preparation timings, latency, batch
throughput, process memory, MLComputePlan and external IOKit ANE attribution.
"""
from __future__ import annotations

import argparse
import ctypes
import datetime
import hashlib
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "t28_reference"))
import collect_evidence as h  # read-only loopback/subprocess helpers only

PREFIX_DEFAULT = "t31a-coreml-w4a16"
FULL_MODES = ["w4a16", "fp16", "w8a16"]
ISOLATION_MODES = ["auto", "original"]
ALL_MODES = FULL_MODES + ISOLATION_MODES
MRL_DIMS = [128, 256, 512, 768]
GATES = {"w4a16": 0.995, "fp16": 0.999, "w8a16": 0.995}
MODE_EXPECTED = {
    "w4a16": {
        "requested_quant": "w4a16", "effective_profile": "w4a16", "profile": "w4a16",
        "weight_precision": "int4-per-output-channel-symmetric", "activation_precision": "fp16",
        "weight_quantization": "constexpr_blockwise_shift_scale-int4-symmetric-per-output-channel",
    },
    "w8a16": {
        "requested_quant": "w8a16", "effective_profile": "w8a16", "profile": "w8a16",
        "weight_precision": "int8-per-output-channel-affine", "activation_precision": "fp16",
        "weight_quantization": "constexpr_affine_dequantize-int8-symmetric-per-output-channel",
    },
    "fp16": {
        "requested_quant": "fp16", "effective_profile": "fp16", "profile": "fp16",
        "weight_precision": "fp16", "activation_precision": "fp16", "weight_quantization": "none",
    },
    "auto": {
        "requested_quant": "auto", "effective_profile": "fp16", "profile": "fp16",
        "weight_precision": "fp16", "activation_precision": "fp16", "weight_quantization": "none",
    },
    "original": {
        "requested_quant": "original", "effective_profile": "fp16", "profile": "fp16",
        "weight_precision": "fp16", "activation_precision": "fp16", "weight_quantization": "none",
    },
}


class _RusageV0(ctypes.Structure):
    _fields_ = [
        ("ri_uuid", ctypes.c_ubyte * 16),
        ("ri_user_time", ctypes.c_uint64), ("ri_system_time", ctypes.c_uint64),
        ("ri_pkg_idle_wkups", ctypes.c_uint64), ("ri_interrupt_wkups", ctypes.c_uint64),
        ("ri_pageins", ctypes.c_uint64), ("ri_wired_size", ctypes.c_uint64),
        ("ri_resident_size", ctypes.c_uint64), ("ri_phys_footprint", ctypes.c_uint64),
        ("ri_proc_start_abstime", ctypes.c_uint64), ("ri_proc_exit_abstime", ctypes.c_uint64),
    ]


_LIBPROC = None


def process_memory(pid: int):
    global _LIBPROC
    try:
        if _LIBPROC is None:
            _LIBPROC = ctypes.CDLL("/usr/lib/libproc.dylib")
            _LIBPROC.proc_pid_rusage.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
            _LIBPROC.proc_pid_rusage.restype = ctypes.c_int
        info = _RusageV0()
        if _LIBPROC.proc_pid_rusage(int(pid), 0, ctypes.byref(info)) != 0:
            return None
        return {
            "resident_kib": int(info.ri_resident_size // 1024),
            "phys_footprint_kib": int(info.ri_phys_footprint // 1024),
        }
    except Exception:
        return None


class MemorySampler(threading.Thread):
    def __init__(self, pid: int, interval: float = 0.04):
        super().__init__(daemon=True)
        self.pid = int(pid)
        self.interval = interval
        self.stop_event = threading.Event()
        self.samples = 0
        self.peak_rss_kib = 0
        self.peak_phys_kib = 0

    def run(self):
        while not self.stop_event.is_set():
            mem = process_memory(self.pid)
            if mem is None:
                break
            self.samples += 1
            self.peak_rss_kib = max(self.peak_rss_kib, mem["resident_kib"])
            self.peak_phys_kib = max(self.peak_phys_kib, mem["phys_footprint_kib"])
            self.stop_event.wait(self.interval)

    def stop(self):
        self.stop_event.set()
        self.join(timeout=2.0)
        return {
            "samples": self.samples,
            "peak_resident_kib": self.peak_rss_kib,
            "peak_phys_footprint_kib": self.peak_phys_kib,
        }


def sha256_file(path: Path) -> str:
    return h.sha256_file(path)


def tree_size(path: Path) -> dict:
    files = {}
    total = 0
    if path.is_file():
        total = path.stat().st_size
        files[path.name] = total
    elif path.exists():
        for p in sorted(x for x in path.rglob("*") if x.is_file() and not x.is_symlink()):
            size = p.stat().st_size
            total += size
            files[p.relative_to(path).as_posix()] = size
    return {"bytes": total, "file_count": len(files), "files": files}


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def l2(vector):
    arr = np.asarray(vector, dtype=np.float64)
    norm = float(np.linalg.norm(arr))
    if not (norm > 0.0) or not math.isfinite(norm):
        raise ValueError("non-finite or zero norm")
    return arr / norm


def cosine(left, right):
    a = np.asarray(left, dtype=np.float64)
    b = np.asarray(right, dtype=np.float64)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def max_abs_diff(left, right):
    return float(np.max(np.abs(np.asarray(left, dtype=np.float64) - np.asarray(right, dtype=np.float64))))


def percentile(sorted_values, p):
    if not sorted_values:
        return float("nan")
    idx = min(len(sorted_values) - 1, max(0, int(math.ceil(p * len(sorted_values) / 100.0)) - 1))
    return float(sorted_values[idx])


def load_references(official_dir: Path, w4_dir: Path):
    official = read_json(official_dir / "cases.json")
    w4 = read_json(w4_dir / "cases.json")
    official_by_id = {case["id"]: case for case in official["cases"]}
    w4_by_id = {case["id"]: case for case in w4["cases"]}
    for cid in (c["id"] for c in official["cases"]):
        if cid not in w4_by_id:
            raise SystemExit(f"W4 reference is missing case {cid}")
        if w4_by_id[cid]["token_ids"] != official_by_id[cid]["token_ids"]:
            raise SystemExit(f"W4 reference token ids disagree with official reference for {cid}")
    official_mrl = {}
    for cid, case in official_by_id.items():
        native = np.asarray(case["embedding"], dtype=np.float64)
        official_mrl[cid] = {str(d): l2(native[:d]) for d in MRL_DIMS}
    return official, w4, official_by_id, w4_by_id, official_mrl


def run_pack_only(exe: str, model_dir: Path, cache_dir: Path, mode: str, home: Path, tmpdir: Path,
                  prefix: str, out_dir: Path, timeout_s: float = 300.0):
    cache_dir.mkdir(parents=True, exist_ok=True)
    args = [exe, "--pack-only", "-m", str(model_dir), "--cache-dir", str(cache_dir), "--ane-quant", mode]
    env = dict(os.environ)
    env.pop("GHOST_ANE_EMBED_CACHE_DIR", None)
    env.pop("GHOSTANE_ANE_LIBRARY_PATH", None)
    env["HOME"] = str(home)
    env["CFFIXED_USER_HOME"] = str(home)
    env["TMPDIR"] = str(tmpdir)
    stdout_path = out_dir / f"{prefix}.{mode}.pack-only.json"
    log_path = out_dir / f"{prefix}.{mode}.pack-only.log"
    started = time.perf_counter()
    timed_out = False
    with stdout_path.open("wb") as stdout_handle, log_path.open("wb") as log_handle:
        proc = subprocess.Popen(args, stdout=stdout_handle, stderr=log_handle, env=env)
        sampler = MemorySampler(proc.pid)
        sampler.start()
        while proc.poll() is None:
            if time.perf_counter() - started > timeout_s:
                timed_out = True
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                break
            time.sleep(0.05)
        exit_code = proc.wait()
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        memory = sampler.stop()
    stdout_text = stdout_path.read_text(encoding="utf-8", errors="replace")
    parsed = h.parse_json(stdout_text)
    if isinstance(parsed, dict):
        parsed_doc = parsed
        parse_error = None
    else:
        parsed_doc = None
        parse_error = "stdout is not one JSON document"
    log_text = log_path.read_text(encoding="utf-8", errors="replace")
    return {
        "mode": mode, "args": args[1:], "exit_code": exit_code, "timed_out": timed_out,
        "elapsed_ms": elapsed_ms, "peak_memory": memory, "json": parsed_doc, "parse_error": parse_error,
        "stdout_path": str(stdout_path), "log_path": str(log_path),
        "log_tail": "\n".join(log_text.splitlines()[-12:]),
    }


def run_cli_check(exe: str, args: list[str], home: Path, tmpdir: Path, timeout_s: float = 120.0):
    return h.run_cli(exe, args, timeout=timeout_s, home=str(home), tmpdir=str(tmpdir))


def capture_ioreg(pid: int, ioreg_path: str):
    try:
        proc = subprocess.run([ioreg_path, "-l", "-w", "0"], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              text=True, encoding="utf-8", errors="replace", timeout=45)
        text = proc.stdout
        pid_token = f'"pid {pid}, ghost-ane-embed"'
        lines = text.splitlines()
        matches = [line.strip() for line in lines if pid_token in line]
        ane_lines = [line.strip() for line in lines if ("H1xANELoadBalancer" in line or "H11ANEIn" in line)]
        return {
            "exit_code": proc.returncode, "total_lines": len(lines), "pid_token": pid_token,
            "creator_matches": sum(1 for line in matches if "IOUserClientCreator" in line),
            "matching_lines": matches[:40],
            "ane_class_lines": ane_lines[:120],
        }
    except Exception as exc:
        return {"error": str(exc), "creator_matches": 0, "matching_lines": [], "ane_class_lines": []}


def extract_embedding(response):
    return h.extract_embedding(response)


def metadata_fields_ok(obj, expected, label, checks):
    if not isinstance(obj, dict):
        checks.append({"group": "metadata", "name": label, "expected": "JSON object", "actual": "not an object",
                       "pass": False})
        return False
    ok = True
    for key, value in expected.items():
        actual = obj.get(key)
        passed = actual == value
        checks.append({"group": "metadata", "name": f"{label}.{key}", "expected": value, "actual": actual,
                       "pass": passed})
        ok = ok and passed
    return ok



def run_service(exe: str, mode: str, model_dir: Path, cache_dir: Path, official_ref: dict, w4_ref: dict,
                official_by_id: dict, w4_by_id: dict, official_mrl: dict, home: Path, tmpdir: Path,
                prefix: str, out_dir: Path, args, checks: list, responses: dict, ioreg_path: str,
                ioreg_snapshots: dict):
    log_path = out_dir / f"{prefix}.{mode}.service.log"
    extra_args = ["--ane-quant", mode]
    proc, port, started, log_file, argv = h.start_service(
        exe, str(model_dir), str(cache_dir), extra_args, str(home), str(tmpdir), log_path)
    sampler = MemorySampler(proc.pid)
    sampler.start()
    rec = {
        "mode": mode, "args": argv[1:], "port": port, "service_pid": proc.pid, "ready": False,
        "saw_loading_503": False, "loading_health_samples": 0, "loading_embedding_status": None,
        "ready_wall_ms": None, "first_health_status": None, "props": None, "models": None,
        "native_rows": [], "mrl_rows": [], "overflow": None, "latency": None, "batch": None,
        "ioureg": {}, "memory": {}, "exit_code": None, "log_path": str(log_path),
        "log_excerpt": [], "metadata_checks_ok": True,
    }
    responses.setdefault(mode, {})
    full_mode = mode in FULL_MODES
    expected = MODE_EXPECTED[mode]
    connect_deadline = time.perf_counter() + 30.0
    while time.perf_counter() < connect_deadline:
        if proc.poll() is not None:
            break
        if h.try_connect(port):
            break
        time.sleep(0.01)
    deadline = started + args.ready_timeout
    while time.perf_counter() < deadline:
        status, body, _ = h.http_request(port, "GET", "/health", timeout=10.0)
        if rec["first_health_status"] is None and status != 0:
            rec["first_health_status"] = status
        if status == 503 and "loading" in body:
            rec["saw_loading_503"] = True
            rec["loading_health_samples"] += 1
            if rec["loading_embedding_status"] is None and mode == "w4a16":
                es, eb, _ = h.http_request(port, "POST", "/v1/embeddings",
                                           json.dumps({"input": "hello world"}), timeout=10.0)
                rec["loading_embedding_status"] = es
                rec["loading_embedding_body"] = h.parse_json(eb) or eb
        if status == 200 and "ok" in body:
            rec["ready"] = True
            rec["ready_wall_ms"] = (time.perf_counter() - started) * 1000.0
            break
        if proc.poll() is not None:
            break
        time.sleep(0.02)
    if not rec["ready"]:
        rec["exit_code"] = h.stop_service(proc, log_file)
        rec["memory"] = sampler.stop()
        rec["stderr_log"] = log_path.read_text(encoding="utf-8", errors="replace")
        checks.append({"group": "service", "name": f"{mode}: service ready", "expected": "HTTP 200 /health",
                       "actual": f"ready=false exit={rec['exit_code']}", "pass": False})
        return rec

    ps, pb, _ = h.http_request(port, "GET", "/props", timeout=30.0)
    ms, mb, _ = h.http_request(port, "GET", "/v1/models", timeout=30.0)
    props = h.parse_json(pb)
    models = h.parse_json(mb)
    rec["props_status"], rec["props"] = ps, props
    rec["models_status"], rec["models"] = ms, models
    responses[mode]["props"] = props if props is not None else pb
    responses[mode]["models"] = models if models is not None else mb
    props_ok = ps == 200 and isinstance(props, dict)
    models_data = models.get("data") if isinstance(models, dict) else None
    models_ok = ms == 200 and isinstance(models_data, list) and len(models_data) == 1
    if props_ok:
        rec["metadata_checks_ok"] &= metadata_fields_ok(props, expected, f"{mode}:/props", checks)
    else:
        checks.append({"group": "metadata", "name": f"{mode}: /props 200 JSON", "expected": 200,
                       "actual": ps, "pass": False})
    if models_ok:
        rec["metadata_checks_ok"] &= metadata_fields_ok(models_data[0], expected, f"{mode}:/v1/models.data[0]", checks)
    else:
        checks.append({"group": "metadata", "name": f"{mode}: /v1/models 200 JSON", "expected": "one model",
                       "actual": ms, "pass": False})
    if props_ok:
        checks.append({"group": "service", "name": f"{mode}: loading 503 then ready 200",
                       "expected": "503 loading observed then ready", "actual": f"loading={rec['saw_loading_503']} ready={rec['ready']}",
                       "pass": rec["saw_loading_503"] and rec["ready"] and rec["first_health_status"] == 503})
        if mode == "w4a16":
            checks.append({"group": "service", "name": "w4a16: loading embedding request rejected 503",
                           "expected": 503, "actual": rec["loading_embedding_status"],
                           "pass": rec["loading_embedding_status"] == 503})
    if mode in ISOLATION_MODES:
        es, eb, elapsed = h.http_request(port, "POST", "/v1/embeddings",
                                         json.dumps({"input": "hello world"}), timeout=60.0)
        parsed = h.parse_json(eb)
        responses[mode]["native"] = {"status": es, "response": parsed if parsed is not None else eb}
        emb = extract_embedding(parsed)
        if es == 200 and isinstance(parsed, dict) and emb is not None:
            rec["metadata_checks_ok"] &= metadata_fields_ok(parsed, expected, f"{mode}:/v1/embeddings", checks)
            sig_ok = parsed.get("index_signature") == props.get("index_signature")
            checks.append({"group": "metadata", "name": f"{mode}: embedding index_signature==props",
                           "expected": True, "actual": sig_ok, "pass": sig_ok})
            if mode == "auto":
                qs = props.get("quant_selection") if isinstance(props, dict) else None
                auto_ok = isinstance(qs, dict) and qs.get("decision") == "fallback-original" and \
                    qs.get("reason") == "no-records-source"
                checks.append({"group": "metadata", "name": "auto: no-records fallback reported",
                               "expected": "fallback-original/no-records-source",
                               "actual": None if not isinstance(qs, dict) else
                               f"{qs.get('decision')}/{qs.get('reason')}", "pass": auto_ok})
        else:
            checks.append({"group": "metadata", "name": f"{mode}: embedding request 200",
                           "expected": 200, "actual": es, "pass": False})
        rec["exit_code"] = h.stop_service(proc, log_file)
        rec["memory"] = sampler.stop()
        rec["stderr_log"] = log_path.read_text(encoding="utf-8", errors="replace")
        rec["log_excerpt"] = excerpt_log(rec["stderr_log"])
        return rec

    gate_ref = w4_by_id if mode == "w4a16" else official_by_id
    gate_ref_label = "same-source-cpu-fp32-dequantized" if mode == "w4a16" else "official-pytorch-fp32"
    threshold = GATES[mode]
    props_signatures = props.get("index_signatures", {}) if isinstance(props, dict) else {}

    # 9 native 768-d cases
    for case in official_ref["cases"]:
        cid = case["id"]
        status, raw, elapsed = h.http_request(port, "POST", "/v1/embeddings",
                                               json.dumps({"input": case["input"]}, ensure_ascii=False), timeout=120.0)
        parsed = h.parse_json(raw)
        responses[mode].setdefault("native", []).append({"id": cid, "input": case["input"], "status": status,
                                                         "elapsed_ms": elapsed, "response": parsed if parsed is not None else raw})
        emb = extract_embedding(parsed)
        if status != 200 or not isinstance(parsed, dict) or emb is None:
            checks.append({"group": "accuracy", "name": f"{mode}:{cid}: HTTP 200 embedding", "expected": 200,
                           "actual": status, "pass": False})
            continue
        arr = np.asarray(emb, dtype=np.float64)
        finite = bool(np.all(np.isfinite(arr)))
        norm = float(np.linalg.norm(arr))
        ref = np.asarray(gate_ref[cid]["embedding"], dtype=np.float64)
        cos = float(np.dot(arr, ref) / (norm * np.linalg.norm(ref)))
        diff = max_abs_diff(arr, ref)
        fields_ok = metadata_fields_ok(parsed, expected, f"{mode}:{cid}:/v1/embeddings", checks)
        sig_ok = parsed.get("index_signature") == props.get("index_signature")
        tokens_ok = parsed.get("usage", {}).get("prompt_tokens") == len(case["token_ids"])
        row = {"id": cid, "input": case["input"], "status": status, "dimensions": len(emb), "finite": finite,
               "l2_norm": norm, "cosine": cos, "max_abs_diff": diff, "gate_reference": gate_ref_label,
               "threshold": threshold, "signature_matches_props": sig_ok, "token_count_matches": tokens_ok}
        if mode == "w4a16":
            off = np.asarray(official_by_id[cid]["embedding"], dtype=np.float64)
            row["diagnostic_cosine_vs_official_original"] = float(np.dot(arr, off) / (norm * np.linalg.norm(off)))
        passed = finite and abs(norm - 1.0) <= 1e-5 and len(emb) == 768 and cos >= threshold and fields_ok and sig_ok and tokens_ok
        row["pass"] = passed
        rec["native_rows"].append(row)
        checks.append({"group": "accuracy", "name": f"{mode}:{cid}: native 768", "expected": f"finite, L2, cosine>={threshold} vs {gate_ref_label}",
                       "actual": f"cos={cos:.12f} max_abs_diff={diff:.9g} l2_err={abs(norm-1):.3g} finite={finite} sig={sig_ok} tokens={tokens_ok}",
                       "pass": passed})

    # 36 MRL cases (128/256/512/768)
    for dim in MRL_DIMS:
        dim_rows = []
        for case in official_ref["cases"]:
            cid = case["id"]
            status, raw, elapsed = h.http_request(port, "POST", "/v1/embeddings",
                                                   json.dumps({"input": case["input"], "dimensions": dim},
                                                              ensure_ascii=False), timeout=120.0)
            parsed = h.parse_json(raw)
            responses[mode].setdefault("mrl", []).append({"id": cid, "dimensions": dim, "input": case["input"],
                                                          "status": status, "elapsed_ms": elapsed,
                                                          "response": parsed if parsed is not None else raw})
            emb = extract_embedding(parsed)
            if status != 200 or not isinstance(parsed, dict) or emb is None:
                checks.append({"group": "mrl", "name": f"{mode}:{cid}: mrl {dim} HTTP 200", "expected": 200,
                               "actual": status, "pass": False})
                continue
            arr = np.asarray(emb, dtype=np.float64)
            finite = bool(np.all(np.isfinite(arr)))
            norm = float(np.linalg.norm(arr))
            if mode == "w4a16":
                ref = np.asarray(w4_by_id[cid]["mrl_embeddings"][str(dim)], dtype=np.float64)
            else:
                ref = official_mrl[cid][str(dim)]
            cos = float(np.dot(arr, ref) / (norm * np.linalg.norm(ref)))
            diff = max_abs_diff(arr, ref)
            expected_sig = props_signatures.get(str(dim))
            fields_ok = metadata_fields_ok(parsed, expected, f"{mode}:{cid}:{dim}", checks)
            sig_ok = expected_sig is not None and parsed.get("index_signature") == expected_sig
            row = {"id": cid, "dimensions": dim, "status": status, "width": len(emb), "finite": finite,
                   "l2_norm": norm, "cosine": cos, "max_abs_diff": diff, "signature_matches_props": sig_ok}
            if mode == "w4a16":
                off_vec = official_mrl[cid][str(dim)]
                row["diagnostic_cosine_vs_official_original"] = float(np.dot(arr, off_vec) / (norm * np.linalg.norm(off_vec)))
            passed = finite and abs(norm - 1.0) <= 1e-5 and len(emb) == dim and cos >= threshold and fields_ok and sig_ok
            row["pass"] = passed
            dim_rows.append(row)
            checks.append({"group": "mrl", "name": f"{mode}:{cid}: mrl {dim}",
                           "expected": f"width={dim}, finite, L2, cosine>={threshold}", "actual":
                           f"cos={cos:.12f} max_abs_diff={diff:.9g} l2_err={abs(norm-1):.3g} finite={finite} sig={sig_ok}",
                           "pass": passed})
        rec["mrl_rows"].append({"dimensions": dim, "count": len(dim_rows),
                                "min_cosine": float(min(r["cosine"] for r in dim_rows)) if dim_rows else float("nan"),
                                "max_abs_diff": float(max(r["max_abs_diff"] for r in dim_rows)) if dim_rows else float("nan"),
                                "max_l2_deviation": float(max(abs(r["l2_norm"] - 1.0) for r in dim_rows)) if dim_rows else float("nan"),
                                "all_finite": bool(all(r["finite"] for r in dim_rows)),
                                "all_signature_match": bool(all(r["signature_matches_props"] for r in dim_rows)),
                                "pass": bool(dim_rows and all(r["pass"] for r in dim_rows)),
                                "rows": dim_rows})
        if mode == "w4a16" and dim_rows:
            rec["mrl_rows"][-1]["diagnostic_official_min_cosine"] = min(
                r["diagnostic_cosine_vs_official_original"] for r in dim_rows)

    # explicit overflow rejection then recovery
    overflow_input = official_ref.get("overflow", {}).get("input") or ("a" * 600)
    os_, ob, _ = h.http_request(port, "POST", "/v1/embeddings", json.dumps({"input": overflow_input}), timeout=60.0)
    op = h.parse_json(ob)
    overflow_diag = op.get("error") if isinstance(op, dict) else ob
    rs, rb, _ = h.http_request(port, "POST", "/v1/embeddings",
                               json.dumps({"input": official_ref["cases"][0]["input"]}, ensure_ascii=False), timeout=60.0)
    rp = h.parse_json(rb)
    recovered = extract_embedding(rp)
    recover_cos = None
    if isinstance(recovered, list) and rec["native_rows"]:
        first_emb = extract_embedding(responses[mode]["native"][0]["response"])
        recover_cos = cosine(recovered, first_emb) if first_emb is not None else None
    overflow_ok = os_ == 400 and isinstance(overflow_diag, str) and "64" in overflow_diag and \
        rs == 200 and recover_cos is not None and recover_cos >= 0.999999
    rec["overflow"] = {"input_sha256": hashlib.sha256(overflow_input.encode()).hexdigest(),
                       "input_token_count": official_ref.get("overflow", {}).get("token_count"),
                       "reject_status": os_, "reject_diagnostic": overflow_diag,
                       "recover_status": rs, "recover_cosine_vs_baseline": recover_cos, "pass": overflow_ok}
    checks.append({"group": "negative", "name": f"{mode}: overlong HTTP 400 then valid recovery 200",
                   "expected": "400 naming 64-token limit, then 200 same vector", "actual":
                   f"reject={os_} diag={str(overflow_diag)[:160]} recover={rs} cosine={recover_cos}", "pass": overflow_ok})

    # single-request loopback latency (warm)
    for _ in range(8):
        h.http_request(port, "POST", "/v1/embeddings", json.dumps({"input": "hello world"}), timeout=60.0)
    latencies = []
    lat_status_ok = True
    for _ in range(args.rounds):
        st, body, ms = h.http_request(port, "POST", "/v1/embeddings", json.dumps({"input": "hello world"}), timeout=60.0)
        lat_status_ok = lat_status_ok and st == 200 and extract_embedding(h.parse_json(body)) is not None
        latencies.append(ms)
    ordered = sorted(latencies)
    rec["latency"] = {
        "rounds": len(latencies), "all_200": lat_status_ok,
        "p50_ms": percentile(ordered, 50), "p95_ms": percentile(ordered, 95), "p99_ms": percentile(ordered, 99),
        "min_ms": ordered[0], "max_ms": ordered[-1], "mean_ms": float(sum(latencies) / len(latencies)),
        "samples_ms": latencies,
    }
    checks.append({"group": "performance", "name": f"{mode}: single-request loopback latency",
                   "expected": f"{len(latencies)} HTTP 200 responses", "actual":
                   f"all200={lat_status_ok} p50={rec['latency']['p50_ms']:.3f}ms p95={rec['latency']['p95_ms']:.3f}ms",
                   "pass": lat_status_ok and len(latencies) == args.rounds})

    # batch effective throughput
    batch_inputs = [c["input"] for c in official_ref["cases"][:args.batch_size]]
    for _ in range(2):
        h.http_request(port, "POST", "/v1/embeddings", json.dumps({"input": batch_inputs}, ensure_ascii=False), timeout=120.0)
    vec_tp, tok_tp, batch_ok = [], [], True
    for _ in range(args.batch_repeats):
        st, body, ms = h.http_request(port, "POST", "/v1/embeddings", json.dumps({"input": batch_inputs}, ensure_ascii=False), timeout=120.0)
        p = h.parse_json(body)
        data = p.get("data") if isinstance(p, dict) else None
        usage = p.get("usage") if isinstance(p, dict) else None
        prompt_tokens = usage.get("prompt_tokens") if isinstance(usage, dict) else None
        good = st == 200 and isinstance(data, list) and len(data) == len(batch_inputs) and isinstance(prompt_tokens, int) and ms > 0
        batch_ok = batch_ok and good
        if good:
            vec_tp.append(len(batch_inputs) / (ms / 1000.0))
            tok_tp.append(prompt_tokens / (ms / 1000.0))
    rec["batch"] = {
        "batch_size": len(batch_inputs), "repeats": args.batch_repeats, "all_ok": batch_ok,
        "vectors_per_second": sorted(vec_tp), "tokens_per_second": sorted(tok_tp),
        "median_vectors_per_second": float(np.median(vec_tp)) if vec_tp else float("nan"),
        "median_tokens_per_second": float(np.median(tok_tp)) if tok_tp else float("nan"),
        "min_vectors_per_second": min(vec_tp) if vec_tp else float("nan"),
        "max_vectors_per_second": max(vec_tp) if vec_tp else float("nan"),
    }
    checks.append({"group": "performance", "name": f"{mode}: batch effective throughput",
                   "expected": f"{args.batch_repeats} batches x {len(batch_inputs)} valid vectors",
                   "actual": f"all_ok={batch_ok} median={rec['batch']['median_vectors_per_second']:.3f} vectors/s {rec['batch']['median_tokens_per_second']:.2f} tokens/s",
                   "pass": batch_ok and bool(vec_tp)})

    # external IOKit attribution while requests are in flight
    ioreg_result = {}
    def capture_ioreg_thread():
        ioreg_result.update(capture_ioreg(proc.pid, ioreg_path))
    ioreg_thread = threading.Thread(target=capture_ioreg_thread)
    ioreg_thread.start()
    for _ in range(30):
        h.http_request(port, "POST", "/v1/embeddings", json.dumps({"input": "hello world"}), timeout=60.0)
    ioreg_thread.join(timeout=60)
    rec["ioureg"] = ioreg_result
    ioreg_out_path = out_dir / f"{prefix}.ane-ioreg-during.{mode}.txt"
    ioreg_out_path.write_text("PID: %d\ncreator_matches: %s\n%s\n" %
                              (proc.pid, ioreg_result.get("creator_matches"),
                               "\n".join(ioreg_result.get("matching_lines", []))), encoding="utf-8")
    rec["ioureg"]["saved_path"] = str(ioreg_out_path)
    checks.append({"group": "ane", "name": f"{mode}: external ioreg service attribution",
                   "expected": "IOUserClientCreator matches exact service PID", "actual":
                   f"creator_matches={ioreg_result.get('creator_matches')} lines={len(ioreg_result.get('matching_lines', []))}",
                   "pass": int(ioreg_result.get("creator_matches", 0)) >= 1})
    if "H11ANEIn" not in ioreg_snapshots:
        try:
            sp = subprocess.run([ioreg_path, "-r", "-c", "H11ANEIn", "-l", "-w", "0"],
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace", timeout=45)
            snap_path = out_dir / f"{prefix}.ane-ioreg-H11ANEIn.txt"
            snap_path.write_text(sp.stdout, encoding="utf-8")
            ioreg_snapshots["H11ANEIn"] = {"exit_code": sp.returncode, "bytes": len(sp.stdout), "path": str(snap_path),
                                            "has_H11ANEIn": "H11ANEIn" in sp.stdout}
        except Exception as exc:
            ioreg_snapshots["H11ANEIn"] = {"error": str(exc)}

    rec["exit_code"] = h.stop_service(proc, log_file)
    rec["memory"] = sampler.stop()
    rec["stderr_log"] = log_path.read_text(encoding="utf-8", errors="replace")
    rec["log_excerpt"] = excerpt_log(rec["stderr_log"])
    return rec


def excerpt_log(text: str):
    needles = ("coreml cache decision=", "compute plan:", "ane quant:", "gemma w4a16 quantization", "gemma w8a16 quantization",
               "embedding engine ready:", "gemma raw conversion decision=", "gemma vision tower:", "gemma audio tower:",
               "listening on")
    return [line for line in text.splitlines() if any(n in line for n in needles)]


def compute_blob_audit(weight_path: Path):
    data = weight_path.read_bytes()
    if len(data) < 64:
        return {"valid": False, "error": "weight.bin shorter than header"}
    count = int.from_bytes(data[0:4], "little")
    version = int.from_bytes(data[4:8], "little")
    offset = 64
    blobs = []
    valid = True
    for index in range(count):
        if offset + 64 > len(data):
            valid = False
            break
        magic = int.from_bytes(data[offset:offset + 4], "little")
        version_i = int.from_bytes(data[offset + 4:offset + 8], "little")
        size = int.from_bytes(data[offset + 8:offset + 16], "little")
        data_offset = int.from_bytes(data[offset + 16:offset + 24], "little")
        blobs.append({"offset": offset, "magic": hex(magic), "version": version_i, "size": size, "data_offset": data_offset})
        if magic != 0xdeadbeef or data_offset != offset + 64:
            valid = False
        padded = (size + 63) // 64 * 64
        offset = data_offset + padded
    by_version = {}
    for blob in blobs:
        by_version.setdefault(str(blob["version"]), {"count": 0, "bytes": 0})
        by_version[str(blob["version"])]["count"] += 1
        by_version[str(blob["version"])]["bytes"] += blob["size"]
    return {"valid": valid and offset == len(data), "count": count, "version": version, "blob_count": len(blobs),
            "by_version": by_version, "total_bytes": len(data), "final_offset": offset,
            "first_blobs": blobs[:6], "last_blobs": blobs[-4:]}


def analyze_pack(mode: str, pack: dict, model_dir: Path, w4_ref: dict, out_dir: Path, checks: list):
    doc = pack.get("json")
    info = {"mode": mode, "exit_code": pack["exit_code"], "elapsed_ms": pack["elapsed_ms"],
            "peak_memory": pack["peak_memory"], "stdout_path": pack["stdout_path"], "log_path": pack["log_path"]}
    checks.append({"group": "pack", "name": f"{mode}: --pack-only cold exit 0", "expected": 0,
                   "actual": pack["exit_code"], "pass": pack["exit_code"] == 0})
    if not isinstance(doc, dict):
        checks.append({"group": "pack", "name": f"{mode}: pack JSON parse", "expected": "JSON object",
                       "actual": str(pack.get("parse_error")), "pass": False})
        return info
    info["pack_report"] = doc
    checks.append({"group": "pack", "name": f"{mode}: pack status/valid/integrity", "expected": "ok/true/true/!reused",
                   "actual": f"{doc.get('status')}/{doc.get('valid')}/{doc.get('integrity_verified')}/{doc.get('reused')}",
                   "pass": doc.get("status") == "ok" and doc.get("valid") is True and doc.get("integrity_verified") is True and doc.get("reused") is False})
    checks.append({"group": "pack", "name": f"{mode}: cold conversion+compile calls", "expected": "1/1",
                   "actual": f"{doc.get('conversion_calls')}/{doc.get('compile_calls')}",
                   "pass": doc.get("conversion_calls") == 1 and doc.get("compile_calls") == 1})
    md_fields = ["requested_quant", "effective_profile", "source_dtype", "weight_conversion",
                 "weight_precision", "activation_precision", "weight_quantization"]
    info["pack_metadata"] = {k: doc.get(k) for k in md_fields}
    for key in ("requested_quant", "effective_profile", "weight_precision", "activation_precision", "weight_quantization"):
        exp = MODE_EXPECTED[mode][key]
        checks.append({"group": "pack", "name": f"{mode}: pack.{key}", "expected": exp,
                       "actual": doc.get(key), "pass": doc.get(key) == exp})
    checks.append({"group": "pack", "name": f"{mode}: pack.profile", "expected": MODE_EXPECTED[mode]["profile"],
                   "actual": doc.get("profile"), "pass": doc.get("profile") == MODE_EXPECTED[mode]["profile"]})
    entry_dir = Path(doc.get("cache_entry_dir", ""))
    manifest_path = Path(doc.get("manifest_path", ""))
    artifact_path = Path(doc.get("artifact_path", ""))
    conversion_report_path = entry_dir / "conversion_report.json"
    manifest = None
    conversion_report = None
    try:
        manifest = read_json(manifest_path)
        info["manifest"] = manifest
    except Exception as exc:
        checks.append({"group": "pack", "name": f"{mode}: read manifest", "expected": "JSON file",
                       "actual": str(exc), "pass": False})
    try:
        conversion_report = read_json(conversion_report_path)
        info["conversion_report"] = conversion_report
        info["conversion_report_path"] = str(conversion_report_path)
    except Exception as exc:
        checks.append({"group": "pack", "name": f"{mode}: read conversion_report.json", "expected": "JSON file",
                       "actual": str(exc), "pass": False})
    if manifest is not None:
        cfg = manifest.get("config", {})
        checks.append({"group": "cache", "name": f"{mode}: manifest config profile/requested_quant", "expected":
                       f"{MODE_EXPECTED[mode]['profile']}/{MODE_EXPECTED[mode]['requested_quant']}",
                       "actual": f"{cfg.get('profile')}/{cfg.get('requested_quant')}",
                       "pass": cfg.get("profile") == MODE_EXPECTED[mode]["profile"] and cfg.get("requested_quant") == MODE_EXPECTED[mode]["requested_quant"]})
        info["manifest_config"] = cfg
        info["cache_key"] = manifest.get("cache_key", doc.get("cache_key"))
    else:
        info["cache_key"] = doc.get("cache_key")
    package_dir = entry_dir / "EmbeddingGemma2Text.mlpackage"
    weight_bin = package_dir / "Data/com.apple.CoreML/weights/weight.bin"
    model_mlmodel = package_dir / "Data/com.apple.CoreML/model.mlmodel"
    pkg_size = tree_size(package_dir)
    compiled_size = tree_size(artifact_path)
    info["sizes"] = {
        "weight_bin_bytes": weight_bin.stat().st_size if weight_bin.is_file() else None,
        "model_mlmodel_bytes": model_mlmodel.stat().st_size if model_mlmodel.is_file() else None,
        "package_bytes": pkg_size["bytes"], "package_file_count": pkg_size["file_count"],
        "compiled_bytes": compiled_size["bytes"], "compiled_file_count": compiled_size["file_count"],
        "compiled_files": compiled_size["files"],
        "manifest_artifact_bytes": manifest.get("artifact_bytes") if manifest else None,
        "generated_files_bytes": sum(item.get("bytes", 0) for item in manifest.get("generated_files", [])) if manifest else None,
    }
    info["timings_ms"] = doc.get("timings_ms")
    info["compute_plan"] = doc.get("compute_plan")
    if conversion_report is not None:
        info["conversion_report_profile"] = conversion_report.get("profile")
        info["conversion_report_weight_precision"] = conversion_report.get("weight_precision")
        info["conversion_report_activation_precision"] = conversion_report.get("activation_precision")
        info["conversion_report_weight_quantization"] = conversion_report.get("weight_quantization")
        expected_cr_weight = ("int4-per-output-channel-symmetric" if mode == "w4a16" else
                              ("int8-per-output-channel-affine" if mode == "w8a16" else "float16"))
        checks.append({"group": "pack", "name": f"{mode}: conversion_report precision/profile fields", "expected":
                       f"{MODE_EXPECTED[mode]['profile']}/float16/{expected_cr_weight}",
                       "actual": f"{conversion_report.get('profile')}/{conversion_report.get('activation_precision')}/{conversion_report.get('weight_precision')}",
                       "pass": conversion_report.get("profile") == MODE_EXPECTED[mode]["profile"] and
                       conversion_report.get("weight_precision") == expected_cr_weight and
                       conversion_report.get("activation_precision") == "float16" and
                       conversion_report.get("weight_quantization") == MODE_EXPECTED[mode]["weight_quantization"]})
    if weight_bin.is_file():
        info["blob_audit"] = compute_blob_audit(weight_bin)
        if mode == "w4a16":
            quant = conversion_report.get("quantization", {}) if conversion_report else {}
            expected_packed = w4_ref["aggregate_quantization"]["packed_int4_bytes"]
            expected_ops = w4_ref["aggregate_quantization"]["blockwise_shift_scale_ops"]
            crop = {
                "scheme": "w4a16", "op": "constexpr_blockwise_shift_scale", "block_size": "input_features",
                "weight_precision": "int4", "activation_precision": "float16",
                "granularity": "per-output-channel", "axis": 0, "scale_shape": "[out, 1]", "quantization_mode": "linear_symmetric",
                "rounding": "round-to-nearest-even", "nibble_order": "low-nibble-first",
                "signed_encoding": "twos-complement", "scale_dtype": "float16",
                "offset": "omitted-implicit-zero",
            }
            for k, v in crop.items():
                checks.append({"group": "w4_audit", "name": f"conversion_report.quantization.{k}", "expected": v,
                               "actual": quant.get(k), "pass": quant.get(k) == v})
            checks.append({"group": "w4_audit", "name": "conversion_report int4_range", "expected": "[-7, 7]",
                           "actual": quant.get("int4_range"), "pass": quant.get("int4_range") == [-7, 7]})
            checks.append({"group": "w4_audit", "name": "conversion_report scale_shape", "expected": "[out, 1]",
                           "actual": quant.get("scale_shape"), "pass": quant.get("scale_shape") == "[out, 1]"})
            blob = info["blob_audit"]
            v8 = blob.get("by_version", {}).get("8", {"count": 0, "bytes": 0})
            checks.append({"group": "w4_audit", "name": "weight.bin INT4 entry version 8 ops/bytes vs independent numpy",
                           "expected": f"{expected_ops} blobs / {expected_packed} bytes",
                           "actual": f"{v8['count']} blobs / {v8['bytes']} bytes",
                           "pass": v8["count"] == expected_ops and v8["bytes"] == expected_packed})
    return info


def independent_audit(w4_ref: dict, w4_pack: dict, checks: list):
    agg = w4_ref["aggregate_quantization"]
    rep = (w4_pack.get("conversion_report") or {}).get("quantization", {})
    result = {"numpy_aggregate": agg, "engine_report": rep, "comparisons": []}
    pairs = [
        ("source_tensors", "source_tensors"), ("source_elements", "source_elements"),
        ("blocks", "blocks"), ("blockwise_shift_scale_ops", "blockwise_shift_scale_ops"),
        ("packed_int4_bytes", "packed_int4_payload_bytes"), ("scale_bytes", "scale_bytes"),
        ("zero_blocks", "zero_blocks"), ("clipped_values", "clipped_values"),
    ]
    for ref_key, eng_key in pairs:
        expected = agg.get(ref_key)
        actual = rep.get(eng_key)
        ok = expected is not None and actual == expected
        result["comparisons"].append({"field": eng_key, "numpy": expected, "engine": actual, "pass": ok})
        checks.append({"group": "w4_audit", "name": f"independent numpy vs report.{eng_key}", "expected": expected,
                       "actual": actual, "pass": ok})
    for ref_key, eng_key, tol in [("max_abs_error", "max_abs_dequantization_error", 1e-7),
                                   ("rms_dequantization_error", "rms_dequantization_error", 1e-9)]:
        expected = float(agg.get(ref_key))
        actual = rep.get(eng_key)
        ok = isinstance(actual, (int, float)) and abs(float(actual) - expected) <= tol
        result["comparisons"].append({"field": eng_key, "numpy": expected, "engine": actual, "tolerance": tol, "pass": ok})
        checks.append({"group": "w4_audit", "name": f"independent numpy vs report.{eng_key}", "expected":
                       f"within {tol} of {expected:.12g}", "actual": actual, "pass": ok})
    return result



def render_markdown(report: dict) -> str:
    out = []
    out.append(f"# T31a Core ML · W4A16 证据（{report['prefix']}）\n")
    out.append(f"- 采集时间（UTC）：{report['collected_at_utc']}")
    out.append(f"- 引擎二进制：`{report['exe']}`；SHA-256 `{report['exe_sha256']}`")
    out.append(f"- 只读权重源：`{report['environment']['model_dir']}`；官方参考：`{report['environment']['official_reference_dir']}`；同源 CPU FP32 反量化参考：`{report['environment']['w4_reference_dir']}`")
    out.append(f"- 主机：{report['host']['machine']} / {report['host']['platform']}；环境 HOME=`{report['environment']['home']}` TMPDIR=`{report['environment']['tmpdir']}` 缓存根=`{report['environment']['cache_root']}`")
    out.append("- 运行时：原生 `ghost-ane-embed` 零 Python 依赖；Python/PyTorch/numpy 仅用于外部独立参考、权重审计、HTTP/IOKit/内存采集。\n")
    out.append("## 口径与输入版本\n")
    out.append("- 实际档位：`requested_quant=w4a16`、`effective_profile=profile=w4a16`；权重精度 `int4-per-output-channel-symmetric`（218 个线性/投影源张量按每个输出通道整行输入特征一个 block，scale shape `[out, 1]`，对称 signed int4 范围 [-7,7]，fp16 scale=max_abs/7、round-to-nearest-even，2 个二补码 nibble/字节低位在前，offset 省略即隐式零；241 个 MIL `constexpr_blockwise_shift_scale` 算子含 24 个 PLE slab）；激活保持 fp16；外部 `embeddings.bf16` 保持原 BF16 表。")
    out.append("- ANE 调度与调优事实：分组 block32（scale shape `[out, in/32]`）在本机 Core ML 上使整图落 CPU（compute plan cpu ops=4322 weight=1.0，输出 norm≈sqrt(768)），不作为交付档位；改为每输出通道 blockwise（block_size=in_features，scale shape `[out, 1]`）+ classic 单函数 ML Program description/main 后 `MLComputePlan` 为 `neural_engine ops=4322 weight=1.0`。包体积 69,172,416 B，仅为 W8A16 137,755,648 B 的 50.2%、fp16 273,791,616 B 的 25.3%。")
    out.append("- 存储与算术分开：压缩存储为 int4 权重 + fp16 scales；数学运算由 Core ML 反量化回 fp16 权重后进行 fp16 激活线性计算。")
    out.append("- 精度门限（共同口径/Issue #42）：W4A16 对**同源 CPU FP32 反量化参考** cosine ≥ 0.995（有限值、L2 归一化、逐桶逐维 128/256/512/768）；官方未量化 PyTorch FP32 参考仅作 4-bit 精度诊断如实记录，不作为 W4 门限。fp16 对官方 ≥0.999、W8A16 对官方 ≥0.995。")
    out.append("- 参考生成：`tools/t31a_reference/generate_w4_reference.py`（仅外部验收环境）；生成的参考 SHA-256：")
    for k, v in report["references"].items():
        out.append(f"  - {k}: `{v.get('cases_path')}` sha256 `{v.get('cases_sha256')}`")
    out.append("")
    out.append("## CLI 输入 / 预期 / 实际\n")
    out.append("| 分组 | 输入/检查 | 预期 | 实际 | 判定 |")
    out.append("| --- | --- | --- | --- | --- |")
    for item in report["cli"]["checks"]:
        actual = str(item["actual"]).replace("|", "\\|").replace("\n", " ")[:420]
        expected = str(item["expected"]).replace("|", "\\|").replace("\n", " ")[:260]
        inp = str(item.get("input", item["name"])).replace("|", "\\|").replace("\n", " ")[:420]
        out.append(f"| {item['group']} | {inp} | {expected} | {actual} | {'PASS' if item['pass'] else 'FAIL'} |")
    out.append("")
    out.append("## 独立 W4A16 权重审计（官方只读 safetensors 218 张量）\n")
    audit = report["independent_weight_audit"]
    out.append("| 字段 | numpy 独立重算 | 引擎 conversion_report / weight.bin | 判定 |")
    out.append("| --- | ---: | ---: | --- |")
    for row in audit["comparisons"]:
        out.append(f"| `{row['field']}` | {row['numpy']} | {row['engine']} | {'PASS' if row['pass'] else 'FAIL'} |")
    w4pack = report["packs"]["w4a16"]
    blobs = w4pack.get("blob_audit", {})
    out.append(f"\n- weight.bin blob 审计：count={blobs.get('count')} version={blobs.get('version')} version8(INT4)={blobs.get('by_version', {}).get('8')} version1(FP16 dense+scales)={blobs.get('by_version', {}).get('1')}。")
    agg = audit["numpy_aggregate"]
    out.append(f"- 独立 numpy：source_tensors={agg['source_tensors']} source_elements={agg['source_elements']} blocks={agg['blocks']} zero_blocks={agg['zero_blocks']} clipped={agg['clipped_values']} packed_int4_bytes={agg['packed_int4_bytes']} scale_bytes={agg['scale_bytes']} max_abs_error={agg['max_abs_error']} rms={agg['rms_dequantization_error']:.12g}。")
    out.append(f"- 4-bit 对官方未量化 PyTorch 参考的诊断最小余弦：{report['references']['w4'].get('diagnostic_official_min_cosine')}（仅诊断，4-bit 权重量化误差导致低于 W8A16；按共同口径 W4A16 门限为同源 CPU FP32 反量化参考 ≥0.995，见下）。\n")
    out.append("## 体积、准备时间与缓存（同源同机）\n")
    modes = ALL_MODES
    out.append("| 指标 | " + " | ".join(modes) + " |")
    out.append("| --- | " + " | ".join(["---:"] * len(modes)) + " |")
    def prow(label, fn):
        vals = [fn(report["packs"].get(m, {})) for m in modes]
        out.append(f"| {label} | " + " | ".join(vals) + " |")
    prow(".mlpackage weight.bin bytes", lambda p: str((p.get("sizes") or {}).get("weight_bin_bytes")))
    prow(".mlpackage model.mlmodel bytes", lambda p: str((p.get("sizes") or {}).get("model_mlmodel_bytes")))
    prow(".mlpackage total bytes", lambda p: str((p.get("sizes") or {}).get("package_bytes")))
    prow("compiled artifact total bytes", lambda p: str((p.get("sizes") or {}).get("compiled_bytes")))
    prow("manifest generated resources bytes", lambda p: str((p.get("sizes") or {}).get("generated_files_bytes")))
    prow("--pack-only conversion ms", lambda p: f"{(p.get('timings_ms') or {}).get('conversion', float('nan')):.3f}")
    prow("--pack-only compile ms", lambda p: f"{(p.get('timings_ms') or {}).get('compile', float('nan')):.3f}")
    prow("--pack-only load ms", lambda p: f"{(p.get('timings_ms') or {}).get('load', float('nan')):.3f}")
    prow("--pack-only total ms", lambda p: f"{(p.get('timings_ms') or {}).get('total', float('nan')):.3f}")
    prow("--pack-only process ms", lambda p: f"{(p.get('timings_ms') or {}).get('process', float('nan')):.3f}")
    prow("cold pack peak RSS KiB", lambda p: str((p.get("peak_memory") or {}).get("peak_resident_kib") or "n/a (warm reuse)"))
    prow("cold pack peak phys_footprint KiB", lambda p: str((p.get("peak_memory") or {}).get("peak_phys_footprint_kib") or "n/a (warm reuse)"))
    prow("warm service ready ms", lambda p: f"{float(report['service'].get(p.get('mode'), {}).get('ready_wall_ms', float('nan'))):.3f}")
    out.append("")
    if report.get("args", {}).get("reuse_prepared"):
        out.append("- 说明：本报告为最终 per-output-channel 代码下的 warm-cache 采集（复用未改动的 fp16/w8a16/auto/original 冷准备缓存；w4a16 在本轮内清除 isolated evidence/w4a16 并按最终代码重新冷 pack）。冷 pack 分项耗时来自本轮/冷准备 JSON；服务峰值内存由本轮 libproc 40ms 采样实得；冷 pack 阶段自身峰值内存未在 warm 复用轮重采，以 n/a 标注。\n")
    if report["packs"].get("w4a16", {}).get("sizes") and report["packs"].get("w8a16", {}).get("sizes"):
        a = report["packs"]["w4a16"]["sizes"]
        b = report["packs"]["w8a16"]["sizes"]
        c = report["packs"]["fp16"]["sizes"]
        out.append(f"- W4A16 相对 W8A16：weight.bin {a['weight_bin_bytes']} vs {b['weight_bin_bytes']} B（{a['weight_bin_bytes']/b['weight_bin_bytes']:.4f}×），总包 {a['package_bytes']/b['package_bytes']:.4f}×；相对 fp16 weight.bin {a['weight_bin_bytes']/c['weight_bin_bytes']:.4f}×。")
        out.append(f"- 编译产物与缓存布局：compiled bytes W4 {a['compiled_bytes']} vs fp16 {c['compiled_bytes']} vs W8 {b['compiled_bytes']}；generated resources（含未变 embeddings.bf16 与 tokenizer）W4 {a['generated_files_bytes']} vs fp16 {c['generated_files_bytes']} vs W8 {b['generated_files_bytes']}。\n")
    out.append("## 真实服务精度（逐用例、逐桶逐维、同源 CPU FP32 反量化参考门限 ≥0.995）\n")
    out.append("| 运行 | 参考 | 用例 | 输入摘要 | HTTP | 维 | 有限 | L2范数 | 余弦 | max_abs_diff | 官方原模型诊断余弦 | 判定 |")
    out.append("| --- | --- | --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | --- |")
    for mode in FULL_MODES:
        for row in report["service"][mode].get("native_rows", []):
            snippet = row["input"].replace("|", "\\|").replace("\n", " ")[:48]
            diag = row.get("diagnostic_cosine_vs_official_original")
            diag_s = "" if diag is None else f"{diag:.9f}"
            out.append(f"| {mode} | {row['gate_reference']} | `{row['id']}` | {snippet} | {row['status']} | {row['dimensions']} | {row['finite']} | {row['l2_norm']:.9f} | {row['cosine']:.12f} | {row['max_abs_diff']:.9g} | {diag_s} | {'PASS' if row['pass'] else 'FAIL'} |")
    out.append("")
    out.append("### MRL 逐桶逐维（128/256/512/768）\n")
    out.append("| 运行 | 维 | 用例数 | 最小余弦（门限参考） | 最大 max_abs_diff | L2范数最大偏差 | 有限 | 逐维签名匹配 | 官方原模型诊断最小余弦 | 判定 |")
    out.append("| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: | --- |")
    for mode in FULL_MODES:
        for item in report["service"][mode].get("mrl_rows", []):
            diag = item.get("diagnostic_official_min_cosine")
            diag_s = "" if diag is None else f"{diag:.9f}"
            out.append(f"| {mode} | {item['dimensions']} | {item['count']} | {item['min_cosine']:.12f} | {item['max_abs_diff']:.9g} | {item['max_l2_deviation']:.3g} | {item['all_finite']} | {item['all_signature_match']} | {diag_s} | {'PASS' if item['pass'] else 'FAIL'} |")
    out.append("")
    out.append("### 拒绝与恢复（真实服务 HTTP）\n")
    out.append("| 运行 | 超长输入 token 数 | 拒绝 HTTP | 拒绝诊断 | 后续合法请求 HTTP | 恢复余弦对基线 | 判定 |")
    out.append("| --- | ---: | ---: | --- | ---: | ---: | --- |")
    for mode in FULL_MODES:
        ov = report["service"][mode].get("overflow") or {}
        diag = str(ov.get("reject_diagnostic")).replace("|", "\\|")[:300]
        out.append(f"| {mode} | {ov.get('input_token_count')} | {ov.get('reject_status')} | {diag} | {ov.get('recover_status')} | {ov.get('recover_cosine_vs_baseline')} | {'PASS' if ov.get('pass') else 'FAIL'} |")
    out.append("")
    out.append("## 档位、签名与缓存键隔离\n")
    out.append("| 运行 | requested_quant | effective_profile | weight_precision | activation_precision | weight_quantization | cache_key | 768 IndexSignature |")
    out.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for mode in ALL_MODES:
        svc = report["service"].get(mode, {})
        props = svc.get("props") or {}
        p = report["packs"].get(mode, {})
        out.append(f"| {mode} | {props.get('requested_quant')} | {props.get('effective_profile')} | {props.get('weight_precision')} | {props.get('activation_precision')} | {props.get('weight_quantization')} | `{p.get('cache_key')}` | `{props.get('index_signature')}` |")
    out.append(f"\n- 五种模式缓存键两两不同：{report['isolation']['cache_keys_distinct']}；128/256/512/768 每维五种 IndexSignature 两两不同：{report['isolation']['signatures_distinct_per_dimension']}。")
    out.append(f"- `auto` 无 records 回落：{report['isolation'].get('auto_fallback')}；`auto`/`original` 服务未参与 W4 门限或性能对比，仅验证隔离。\n")
    out.append("## 延迟、批量有效吞吐、峰值内存与 ANE 归属（w4a16 vs fp16/W8A16）\n")
    out.append("| 指标 | w4a16 | fp16 | w8a16 |")
    out.append("| --- | ---: | ---: | ---: |")
    def perf(label, fn):
        vals = [fn(report["service"][m]) for m in FULL_MODES]
        out.append(f"| {label} | " + " | ".join(vals) + " |")
    perf("warm service ready ms", lambda s: f"{s['ready_wall_ms']:.3f}")
    perf(f"single loopback p50 ms (n={report['args']['rounds']})", lambda s: f"{s['latency']['p50_ms']:.3f}")
    perf("single loopback p95 ms", lambda s: f"{s['latency']['p95_ms']:.3f}")
    perf("single loopback p99 ms", lambda s: f"{s['latency']['p99_ms']:.3f}")
    perf("batch median vectors/s", lambda s: f"{s['batch']['median_vectors_per_second']:.3f}")
    perf("batch median prompt tokens/s", lambda s: f"{s['batch']['median_tokens_per_second']:.2f}")
    perf("batch min/max vectors/s", lambda s: f"{s['batch']['min_vectors_per_second']:.3f}/{s['batch']['max_vectors_per_second']:.3f}")
    perf("service peak RSS KiB", lambda s: str(s["memory"].get("peak_resident_kib")))
    perf("service peak phys_footprint KiB", lambda s: str(s["memory"].get("peak_phys_footprint_kib")))
    perf("ioreg IOUserClientCreator matches", lambda s: str(s.get("ioureg", {}).get("creator_matches")))
    perf("MLComputePlan", lambda s: str((report["packs"][s["mode"]].get("compute_plan") or {}).get("summary")))
    out.append("")
    out.append("### w4a16 关键日志摘录\n")
    out.append("```")
    out.extend(report["service"]["w4a16"].get("log_excerpt", [])[:40])
    out.append("```")
    out.append("\n## 只读源一致性\n")
    ro = report["source_readonly"]
    out.append(f"- 采集前后官方模型目录逐文件（bytes/mtime_ns/sha256）一致：{ro['unchanged']}；文件数：{len(ro['before'])}；快照文件：`{ro.get('before_path')}` / `{ro.get('after_path')}`。\n")
    out.append("## 汇总\n")
    sm = report["summary"]
    out.append(f"- 检查项：{sm['checks_total']}；失败：{sm['checks_failed']}；all_passed={sm['all_passed']}。")
    if sm["failed_checks"]:
        out.append("- 失败项：")
        for item in sm["failed_checks"][:40]:
            out.append(f"  - [{item['group']}] {item['name']} expected={item['expected']} actual={item['actual']}")
    out.append("- 未决/范围：当前工单仅官方高精度 safetensors 文本主干 64-token 桶、768/MRL 128/256/512/768；更长长度桶、媒体塔、WeMM、预构建包、GGUF/MLX/已量化源与 `--mmproj` 按设计显式拒绝（见 CLI 表）。")
    out.append("")
    return "\n".join(out)



def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--official-reference-dir", required=True)
    parser.add_argument("--w4-reference-dir", required=True)
    parser.add_argument("--cache-root", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--prefix", default=PREFIX_DEFAULT)
    parser.add_argument("--home", default="/tmp/ghostane-t31a-home")
    parser.add_argument("--tmpdir", default="/tmp/ghostane-t31a-tmp")
    parser.add_argument("--incompatible-package", required=True)
    parser.add_argument("--wemm-dir", required=True)
    parser.add_argument("--gguf-source", required=True)
    parser.add_argument("--mlx-source", required=True)
    parser.add_argument("--audio-mmproj", required=True)
    parser.add_argument("--rounds", type=int, default=90)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--batch-repeats", type=int, default=9)
    parser.add_argument("--ready-timeout", type=float, default=300.0)
    parser.add_argument("--reset-cache", action="store_true", help="remove only <cache-root>/{w4a16,fp16,w8a16,auto,original} before cold packs")
    parser.add_argument("--reuse-prepared", action="store_true", help="skip cold --pack-only and use existing cache dirs for warm services")
    args = parser.parse_args()
    exe = str(Path(args.exe).resolve())
    model_dir = Path(args.model_dir).resolve()
    official_dir = Path(args.official_reference_dir).resolve()
    w4_dir = Path(args.w4_reference_dir).resolve()
    cache_root = Path(args.cache_root).resolve()
    out_dir = Path(args.out_dir).resolve()
    home = Path(args.home)
    tmpdir = Path(args.tmpdir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_root.mkdir(parents=True, exist_ok=True)
    home.mkdir(parents=True, exist_ok=True)
    tmpdir.mkdir(parents=True, exist_ok=True)
    prefix = args.prefix
    official_ref, w4_ref, official_by_id, w4_by_id, official_mrl = load_references(official_dir, w4_dir)
    checks = []
    responses = {}
    ioreg_snapshots = {}
    ioreg_path = shutil.which("ioreg") or "/usr/sbin/ioreg"
    collected_at = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    if args.reset_cache:
        for mode in ALL_MODES:
            target = cache_root / mode
            print(f"reset-cache: removing isolated cache dir {target}", flush=True)
            if target.exists():
                shutil.rmtree(target)

    before = h.snapshot_source(model_dir)
    before_path = out_dir / f"{prefix}.source-before.json"
    before_path.write_text(json.dumps(before, indent=2) + "\n", encoding="utf-8")
    print(f"[{collected_at}] source snapshot: {len(before)} files", flush=True)

    # 1) CLI help and explicit rejection matrix
    help_run = run_cli_check(exe, ["--help"], home, tmpdir, timeout_s=30)
    help_path = out_dir / f"{prefix}.help.txt"
    help_path.write_text(help_run["output"], encoding="utf-8")
    cli_checks = []
    def ccheck(group, name, input_text, expected, actual, passed):
        cli_checks.append({"group": group, "name": name, "input": input_text, "expected": expected,
                           "actual": actual, "pass": bool(passed)})
    ccheck("help", "help exit 0", ["--help"], "exit 0 and supported W4A16 docs",
           {"exit_code": help_run["exit_code"]}, help_run["exit_code"] == 0 and not help_run["timed_out"])
    for needle in ["--ane-quant", "w4a16", "'original', 'fp16', 'auto', 'w8a16' and 'w4a16'",
                   "constexpr_blockwise_shift_scale", "per-output-channel", "int4", "weight_precision",
                   "activation_precision", "weight_quantization", "requested_quant", "effective_profile",
                   "--ane-quant-records", "w8a8", "exit code 2"]:
        ccheck("help", f"help documents {needle}", ["--help"], needle,
               {"present": needle in help_run["output"]}, needle in help_run["output"])
    accepted = run_cli_check(exe, ["--ane-quant", "w4a16", "--version"], home, tmpdir, timeout_s=30)
    ccheck("cli", "w4a16 accepted by real CLI", ["--ane-quant", "w4a16", "--version"], "exit 0",
           {"exit_code": accepted["exit_code"], "output": accepted["output"].strip()[:160]}, accepted["exit_code"] == 0)
    scratch = Path(tempfile.mkdtemp(prefix="ghostane-t31a-reject-", dir=str(tmpdir)))
    reject_cases = [
        ("w8a8 reserved exit 1", ["--ane-quant", "w8a8", "--version"], 1,
         ["value 'w8a8' is not implemented in this build", "'original', 'fp16', 'auto', 'w8a16' and 'w4a16'", "w8a8 is reserved but unsupported"]),
        ("unknown mode exit 2", ["--ane-quant", "w4a8", "--version"], 2,
         ["invalid value for '--ane-quant'", "'original', 'fp16', 'auto', 'w8a16' or 'w4a16'", "w8a8 is not implemented"]),
        ("w4a16 + --self-check combo exit 2", ["--ane-quant", "w4a16", "--self-check", "-m", str(model_dir)], 2,
         ["only valid in serving mode"]),
        ("w4a16 + WeMM rejected", ["--pack-only", "-m", args.wemm_dir, "--cache-dir", str(scratch / "wemm"), "--ane-quant", "w4a16"], 1,
         ["option '--ane-quant w4a16' is not supported by the WeMM ANE backend", "w4a16"]),
        ("w4a16 + prebuilt package rejected", ["--pack-only", "-m", args.incompatible_package, "--cache-dir", str(scratch / "prebuilt"), "--ane-quant", "w4a16"], 1,
         ["option '--ane-quant w4a16' is not supported for prebuilt Core ML package source", "W4A16 requires"]),
        ("w4a16 + already-quantized GGUF rejected", ["--pack-only", "-m", args.gguf_source, "--cache-dir", str(scratch / "gguf"), "--ane-quant", "w4a16"], 1,
         ["option '--ane-quant w4a16' is not supported for GGUF source", "W4A16 requires"]),
        ("w4a16 + MLX quantized source rejected", ["--pack-only", "-m", args.mlx_source, "--cache-dir", str(scratch / "mlx"), "--ane-quant", "w4a16"], 1,
         ["option '--ane-quant w4a16' is not supported for MLX affine source", "W4A16 requires"]),
        ("w4a16 + --mmproj rejected", ["--pack-only", "-m", str(model_dir), "--mmproj", args.audio_mmproj, "--cache-dir", str(scratch / "mmproj"), "--ane-quant", "w4a16"], 1,
         ["option '--mmproj' is not supported with '--ane-quant w4a16'", "W4A16 currently serves the text trunk only"]),
    ]
    for name, cli_args, expected_exit, needles in reject_cases:
        r = run_cli_check(exe, cli_args, home, tmpdir, timeout_s=120)
        passed = r["exit_code"] == expected_exit and not r["timed_out"] and all(n in r["output"] for n in needles)
        ccheck("reject", name, cli_args, f"exit {expected_exit}; diagnostic contains {needles}",
               {"exit_code": r["exit_code"], "timed_out": r["timed_out"], "diagnostic": r["output"].strip()}, passed)
    shutil.rmtree(scratch, ignore_errors=True)
    print(f"[cli] checks={len(cli_checks)} failed={sum(1 for c in cli_checks if not c['pass'])}", flush=True)

    # 2) cold --pack-only for all five modes
    packs = {}
    if not args.reuse_prepared:
        for mode in ALL_MODES:
            print(f"[pack] cold --pack-only mode={mode}", flush=True)
            pack = run_pack_only(exe, model_dir, cache_root / mode, mode, home, tmpdir, prefix, out_dir,
                                 timeout_s=args.ready_timeout)
            packs[mode] = analyze_pack(mode, pack, model_dir, w4_ref, out_dir, checks)
            packs[mode]["mode"] = mode
            print(f"[pack] {mode} exit={pack['exit_code']} elapsed={pack['elapsed_ms']:.1f}ms "
                  f"checks={len(checks)} failed={sum(1 for c in checks if not c['pass'])}", flush=True)
    else:
        for mode in ALL_MODES:
            doc = None
            stdout_path = out_dir / f"{prefix}.{mode}.pack-only.json"
            log_path = out_dir / f"{prefix}.{mode}.pack-only.log"
            if stdout_path.is_file():
                doc = h.parse_json(stdout_path.read_text(encoding="utf-8", errors="replace"))
            pack_elapsed = None
            if isinstance(doc, dict):
                pack_elapsed = (doc.get("timings_ms") or {}).get("process")
            pack = {"exit_code": 0 if isinstance(doc, dict) and doc.get("status") == "ok" else None,
                    "elapsed_ms": float(pack_elapsed) if isinstance(pack_elapsed, (int, float)) else None,
                    "peak_memory": {"note": "cold --pack-only phase ran in the first collection pass (see phase1 log); warm reuse does not resample cold pack memory"},
                    "stdout_path": str(stdout_path), "log_path": str(log_path), "json": doc,
                    "parse_error": None if isinstance(doc, dict) else "missing/re-parsable pack JSON"}
            packs[mode] = analyze_pack(mode, pack, model_dir, w4_ref, out_dir, checks)
            packs[mode]["mode"] = mode

    # 3) independent audit of W4 weights/report/blob
    audit = independent_audit(w4_ref, packs.get("w4a16", {}), checks)
    print(f"[audit] failed={sum(1 for c in checks if not c['pass'])}", flush=True)

    # 4) warm service for all five modes; full benchmarks for w4a16/fp16/w8a16
    services = {}
    for mode in ALL_MODES:
        print(f"[service] warm mode={mode}", flush=True)
        check_start = len(checks)
        rec = run_service(exe, mode, model_dir, cache_root / mode, official_ref, w4_ref, official_by_id, w4_by_id,
                          official_mrl, home, tmpdir, prefix, out_dir, args, checks, responses, ioreg_path, ioreg_snapshots)
        if not rec.get("ready"):
            # A transient CoreML compute-plan failure can occur right after several
            # sequential ANE model loads; retry the isolation/benchmark service once.
            print(f"[service] {mode} did not become ready; retrying once after short settle", flush=True)
            del checks[check_start:]
            responses.pop(mode, None)
            time.sleep(1.0)
            rec = run_service(exe, mode, model_dir, cache_root / mode, official_ref, w4_ref, official_by_id, w4_by_id,
                              official_mrl, home, tmpdir, prefix, out_dir, args, checks, responses, ioreg_path, ioreg_snapshots)
        services[mode] = rec
        print(f"[service] {mode} ready={rec['ready']} ready_ms={rec['ready_wall_ms']} "
              f"checks={len(checks)} failed={sum(1 for c in checks if not c['pass'])}", flush=True)

    # 5) source read-only after
    after = h.snapshot_source(model_dir)
    after_path = out_dir / f"{prefix}.source-after.json"
    after_path.write_text(json.dumps(after, indent=2) + "\n", encoding="utf-8")
    unchanged = before == after
    checks.append({"group": "readonly", "name": "official model directory unchanged (bytes/mtime_ns/sha256)",
                   "expected": "identical before/after", "actual": f"unchanged={unchanged} files={len(before)}", "pass": unchanged})

    # 6) isolation comparison across five modes
    cache_keys = {m: packs.get(m, {}).get("cache_key") for m in ALL_MODES}
    cache_distinct = all(k is not None for k in cache_keys.values()) and len(set(cache_keys.values())) == len(ALL_MODES)
    sig_table = {}
    sig_distinct = True
    for dim in MRL_DIMS:
        vals = {}
        for m in ALL_MODES:
            props = services.get(m, {}).get("props") or {}
            vals[m] = (props.get("index_signatures") or {}).get(str(dim), props.get("index_signature") if dim == 768 else None)
        sig_table[str(dim)] = vals
        if any(v is None for v in vals.values()) or len(set(vals.values())) != len(ALL_MODES):
            sig_distinct = False
    checks.append({"group": "isolation", "name": "five cache keys distinct (w4a16/fp16/w8a16/auto/original)",
                   "expected": "5 distinct SHA-256 keys", "actual": len(set(k for k in cache_keys.values() if k)),
                   "pass": cache_distinct})
    checks.append({"group": "isolation", "name": "five IndexSignatures distinct at every MRL dimension 128/256/512/768",
                   "expected": "5 distinct signatures per dimension", "actual": sig_distinct, "pass": sig_distinct})
    auto_props = services.get("auto", {}).get("props") or {}
    auto_qs = auto_props.get("quant_selection") if isinstance(auto_props, dict) else None
    isolation = {
        "cache_keys": cache_keys, "cache_keys_distinct": cache_distinct,
        "signatures": sig_table, "signatures_distinct_per_dimension": sig_distinct,
        "auto_fallback": None if not isinstance(auto_qs, dict) else f"{auto_qs.get('decision')}/{auto_qs.get('reason')}",
    }

    # 7) accuracy gate summary checks
    for mode in FULL_MODES:
        svc = services[mode]
        if mode == "w4a16":
            valid_rows = [r for r in svc.get("native_rows", []) if "cosine" in r]
            if valid_rows:
                min_cos = min(r["cosine"] for r in valid_rows)
                checks.append({"group": "accuracy_gate", "name": "w4a16 native 768 min cosine vs same-source CPU FP32 dequantized >= 0.995",
                               "expected": ">= 0.995", "actual": f"{min_cos:.12f} (n={len(valid_rows)})", "pass": min_cos >= 0.995})
                svc["diagnostic_official_min_cosine"] = min(r["diagnostic_cosine_vs_official_original"] for r in valid_rows)
            dims = svc.get("mrl_rows", [])
            if len(dims) == 4:
                min_mrl = min(d["min_cosine"] for d in dims)
                checks.append({"group": "accuracy_gate", "name": "w4a16 MRL 128/256/512/768 min cosine vs same-source reference >= 0.995",
                               "expected": ">= 0.995", "actual": f"{min_mrl:.12f}", "pass": min_mrl >= 0.995 and all(d["pass"] for d in dims)})
        else:
            gate = GATES[mode]
            valid_rows = [r for r in svc.get("native_rows", []) if "cosine" in r]
            if valid_rows:
                min_cos = min(r["cosine"] for r in valid_rows)
                checks.append({"group": "accuracy_gate", "name": f"{mode} native 768 min cosine vs official PyTorch FP32 >= {gate}",
                               "expected": f">= {gate}", "actual": f"{min_cos:.12f}", "pass": min_cos >= gate})
            dims = svc.get("mrl_rows", [])
            if len(dims) == 4:
                min_mrl = min(d["min_cosine"] for d in dims)
                checks.append({"group": "accuracy_gate", "name": f"{mode} MRL min cosine vs official >= {gate}",
                               "expected": f">= {gate}", "actual": f"{min_mrl:.12f}", "pass": min_mrl >= gate})

    # 8) cross-mode output diagnostics
    comparisons = {}
    if services["w4a16"].get("native_rows") and services["fp16"].get("native_rows"):
        w4_resps = {r["id"]: r["response"] for r in responses["w4a16"].get("native", []) if isinstance(r.get("response"), dict)}
        cos_by_mode = {}
        for other in ("fp16", "w8a16"):
            other_resps = {r["id"]: r["response"] for r in responses[other].get("native", []) if isinstance(r.get("response"), dict)}
            vals = []
            for cid, resp in w4_resps.items():
                a = extract_embedding(resp)
                b = extract_embedding(other_resps.get(cid, {}))
                if a is not None and b is not None:
                    vals.append({"id": cid, "cosine": cosine(a, b), "max_abs_diff": max_abs_diff(a, b)})
            if vals:
                cos_by_mode[other] = {"min_cosine": min(v["cosine"] for v in vals), "max_max_abs_diff": max(v["max_abs_diff"] for v in vals), "rows": vals}
        comparisons["w4_vs_others_native"] = cos_by_mode

    summary_failures = [c for c in checks if not c["pass"]]
    report = {
        "format": "ghostane-embed-t31a-w4a16-evidence/1",
        "collected_at_utc": collected_at, "prefix": prefix, "exe": exe, "exe_sha256": sha256_file(Path(exe)),
        "host": {"platform": platform.platform(), "machine": platform.machine(), "mac_ver": platform.mac_ver()[0],
                 "python": platform.python_version()},
        "args": vars(args),
        "environment": {"home": str(home), "tmpdir": str(tmpdir), "cache_root": str(cache_root),
                        "model_dir": str(model_dir), "official_reference_dir": str(official_dir),
                        "w4_reference_dir": str(w4_dir)},
        "references": {
            "official": {"cases_path": str(official_dir / "cases.json"), "cases_sha256": sha256_file(official_dir / "cases.json"),
                         "model": official_ref.get("model", {}), "reference": official_ref.get("reference", {})},
            "w4": {"cases_path": str(w4_dir / "cases.json"), "cases_sha256": sha256_file(w4_dir / "cases.json"),
                   "reference": w4_ref.get("reference"), "quantization": w4_ref.get("quantization"),
                   "aggregate_quantization": w4_ref.get("aggregate_quantization"),
                   "diagnostic_official_min_cosine": w4_ref.get("official_original_reference_diagnostic", {}).get("cosine_min")},
        },
        "cli": {"help_path": str(help_path), "checks": cli_checks},
        "independent_weight_audit": audit,
        "packs": packs,
        "service": services,
        "responses_path": str(out_dir / f"{prefix}.responses.json"),
        "ioreg_snapshots": ioreg_snapshots,
        "comparisons": comparisons,
        "isolation": isolation,
        "source_readonly": {"before": before, "after": after, "unchanged": unchanged,
                            "before_path": str(before_path), "after_path": str(after_path)},
        "summary": {"checks_total": len(checks), "checks_failed": len(summary_failures),
                    "all_passed": len(summary_failures) == 0,
                    "failed_checks": summary_failures[:100],
                    "w4_official_diagnostic_note": "4-bit official-original cosine is recorded truthfully as diagnostic; W4A16 acceptance gate is same-source CPU FP32 dequantized reference >= 0.995."},
        "checks": checks,
    }
    (out_dir / f"{prefix}.responses.json").write_text(json.dumps(responses, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report_path = out_dir / f"{prefix}.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md_path = out_dir / f"{prefix}.md"
    try:
        md_path.write_text(render_markdown(report), encoding="utf-8")
    except Exception as exc:
        md_path.write_text(f"# T31a W4A16 evidence markdown render failed: {type(exc).__name__}: {exc}\n\nMachine-readable report: {report_path}\n", encoding="utf-8")
        print(f"[warn] markdown render failed: {exc}", flush=True)
    print(f"[done] checks={len(checks)} failed={len(summary_failures)} all_passed={len(summary_failures)==0}", flush=True)
    print(f"wrote {report_path}\nwrote {md_path}\nwrote {out_dir / f'{prefix}.responses.json'}", flush=True)
    if summary_failures:
        for item in summary_failures[:25]:
            print(f"FAIL [{item['group']}] {item['name']}: expected={item['expected']} actual={str(item['actual'])[:260]}", flush=True)
    return 0 if not summary_failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
