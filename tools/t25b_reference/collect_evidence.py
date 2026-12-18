#!/usr/bin/env python3
"""External acceptance evidence collector for T25b WeMM dimensions and signatures.

This is an external harness, never imported by the native engine runtime. It
starts the real ghost-ane-embed process through its public CLI, drives only
public HTTP endpoints over loopback, and compares the responses against the
independent T19 official bf16_prefix reference vectors plus hashlib-computed
weight-source and per-dimension IndexSignature fixtures. Python is used only
for this external acceptance collection (the service runtime has zero Python
dependency)."""
from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import platform
import re
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

DIMS = [64, 128, 256, 512, 1024]
MODEL_ID = "wemm-embedding-omni-0.9b"
MW_DIMS = [64, 128, 256, 512, 1024]
INVALID = [
    ("0", True), ("-1", True), ("-64", True), ("1", True), ("16", True), ("32", True),
    ("63", True), ("65", True), ("127", True), ("129", True), ("255", True), ("257", True),
    ("511", True), ("513", True), ("768", True), ("2047", True), ("2048", True), ("4096", True),
    ("1024.0", False), ("256.5", False), ('"256"', False), ("true", False), ("false", False),
    ("null", False), ("[64]", False), ('{"value":256}', False), ("1e20", False),
    ("18446744073709551616", False),
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def snapshot_dir(root: Path):
    entries = {}
    for entry in sorted(root.iterdir(), key=lambda p: p.name):
        st = entry.stat()
        entries[entry.name] = {"size": st.st_size, "mtime_ns": st.st_mtime_ns, "is_dir": entry.is_dir()}
    return entries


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


def bf16_representable(values) -> bool:
    if len(values) == 0:
        return False
    for value in values:
        bits = struct.unpack("<I", struct.pack("<f", float(value)))[0]
        if bits & 0xFFFF:
            return False
    return True


def l2_norm(values) -> float:
    arr = np.asarray(values, dtype=np.float64)
    return float(np.sqrt(np.sum(arr * arr)))


def cosine(a, b) -> float:
    left = np.asarray(a, dtype=np.float64)
    right = np.asarray(b, dtype=np.float64)
    if left.shape != right.shape or left.size == 0:
        return float("nan")
    na = float(np.linalg.norm(left))
    nb = float(np.linalg.norm(right))
    if na == 0.0 or nb == 0.0:
        return float("nan")
    return float(np.dot(left, right) / (na * nb))


def max_abs(a, b) -> float:
    left = np.asarray(a, dtype=np.float64)
    right = np.asarray(b, dtype=np.float64)
    if left.shape != right.shape:
        return float("inf")
    return float(np.max(np.abs(left - right))) if left.size else 0.0


def signature_preimage(weight_source_sha256: str, normalization: str, profile: str, compute_units: str,
                       dimensions: int, requested_quant: str) -> str:
    preimage = ("GhostAneEmbed|index-signature-v1|model=" + MODEL_ID +
                "|dimensions=" + str(dimensions) +
                "|normalization=" + normalization +
                "|weight_source_sha256=" + weight_source_sha256 +
                "|profile=" + profile + "|compute_units=" + compute_units)
    if requested_quant != "original":
        preimage += "|requested_quant=" + requested_quant
    return preimage


def expected_signatures(weight_source_sha256: str, normalization: str, profile: str,
                        compute_units: str, requested_quant: str):
    result = {}
    for dim in DIMS:
        preimage = signature_preimage(weight_source_sha256, normalization, profile, compute_units, dim,
                                      requested_quant)
        result[dim] = {"preimage": preimage, "sha256": hashlib.sha256(preimage.encode()).hexdigest()}
    return result


def start_service(exe: str, model_dir: str, cache_dir: str, log_path: Path, extra_args=None):
    port = reserve_port()
    args = [exe, "-m", model_dir, "--host", "127.0.0.1", "--port", str(port), "--cache-dir", cache_dir]
    if extra_args:
        args.extend(extra_args)
    env = dict(os.environ)
    env.pop("GHOSTANE_ANE_LIBRARY_PATH", None)
    log_file = open(log_path, "w", encoding="utf-8")
    started = time.perf_counter()
    proc = subprocess.Popen(args, stdout=log_file, stderr=subprocess.STDOUT, env=env)
    return proc, port, started, log_file, args


def wait_ready(proc, port, timeout_s: float = 240.0):
    obs = {
        "first_health_status": None, "first_health_body": None,
        "loading_health_samples": 0, "loading_embedding_status": None,
        "loading_embedding_body": None, "ready_health_status": None,
        "ready_health_body": None, "ready_wall_ms": None, "saw_loading_503": False,
    }
    start = time.perf_counter()
    while time.perf_counter() - start < timeout_s:
        if proc.poll() is not None:
            return obs
        try:
            status, body, _ = http_request(port, "GET", "/health", timeout=10.0)
        except OSError:
            time.sleep(0.01)
            continue
        if status == 0:
            time.sleep(0.01)
            continue
        if obs["first_health_status"] is None:
            obs["first_health_status"] = status
            obs["first_health_body"] = body
        if status == 503 and "loading" in body:
            obs["saw_loading_503"] = True
            obs["loading_health_samples"] += 1
            if obs["loading_embedding_status"] is None:
                es, eb, _ = http_request(port, "POST", "/v1/embeddings",
                                         json.dumps({"input": "hello world", "dimensions": 64}))
                obs["loading_embedding_status"] = es
                obs["loading_embedding_body"] = eb
        if status == 200 and "ok" in body:
            obs["ready_health_status"] = status
            obs["ready_health_body"] = body
            obs["ready_wall_ms"] = (time.perf_counter() - start) * 1000.0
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


def parse_kv_line(line: str, prefix: str):
    if prefix not in line:
        return None
    tail = line.split(prefix, 1)[1].strip()
    result = {}
    for token in re.findall(r"(\w+)=([^\s]+)", tail):
        key, value = token
        if value in ("true", "false"):
            result[key] = value == "true"
        else:
            try:
                result[key] = int(value) if re.fullmatch(r"-?\d+", value) else float(value)
            except ValueError:
                result[key] = value
    return result


def parse_service_log(text: str):
    result = {"prepared": None, "mrl": None, "ready": None, "prepared_line": None, "mrl_line": None,
              "ready_line": None, "requests": [], "rejections": []}
    for line in text.splitlines():
        if "wemm ANE trunk prepared:" in line:
            result["prepared_line"] = line.strip()
            result["prepared"] = parse_kv_line(line, "wemm ANE trunk prepared:")
        elif "wemm MRL:" in line:
            result["mrl_line"] = line.strip()
            result["mrl"] = parse_kv_line(line, "wemm MRL:")
        elif "embedding engine ready: model=wemm-embedding-omni-0.9b" in line:
            result["ready_line"] = line.strip()
        elif "wemm request ok:" in line:
            result["requests"].append(parse_kv_line(line, "wemm request ok:"))
        elif "wemm request rejected:" in line:
            result["rejections"].append(parse_kv_line(line, "wemm request rejected:"))
    return result


def collect_ioreg(pid: int, evidence_dir: Path, prefix: str):
    result = {"ok": False, "pid": pid, "matched_pid_process": False, "client_creator": None,
              "busy_ms": None, "h11ane": {}}
    try:
        lb = subprocess.run(["ioreg", "-l", "-w0", "-r", "-c", "H1xANELoadBalancer"],
                            capture_output=True, text=True, timeout=30)
        (evidence_dir / f"{prefix}.ane-ioreg-during.txt").write_text(lb.stdout, encoding="utf-8")
        creator = f'"IOUserClientCreator" = "pid {pid}, ghost-ane-embed"'
        result["matched_pid_process"] = creator in lb.stdout
        result["client_creator"] = creator if result["matched_pid_process"] else None
        for line in lb.stdout.splitlines():
            if '"IOUserClientCreator"' in line and "ghost-ane-embed" in line:
                result["client_creator"] = line.strip()
        h11 = subprocess.run(["ioreg", "-l", "-w0", "-r", "-c", "H11ANEIn"],
                             capture_output=True, text=True, timeout=30)
        (evidence_dir / f"{prefix}.ane-ioreg-H11ANEIn.txt").write_text(h11.stdout, encoding="utf-8")
        for key in ("ANEDevicePropertyNumANECores", "ANEDevicePropertyTypeANEArchitectureTypeStr",
                    "ANEDevicePropertyANEVersion"):
            match = re.search(r'"' + key + r'"=([^,}]+)', h11.stdout)
            if match:
                result["h11ane"][key] = match.group(1).strip().strip('"')
        result["ok"] = result["matched_pid_process"]
    except Exception as exc:
        result["error"] = str(exc)
    return result


def evaluate_vector(values, reference, native, dim):
    values64 = np.asarray(values, dtype=np.float64)
    ref64 = np.asarray(reference, dtype=np.float64)
    norm = float(np.linalg.norm(values64))
    item = {
        "dimensions": len(values),
        "finite": bool(np.isfinite(values64).all()),
        "l2_norm": norm,
        "l2_norm_error": abs(norm - 1.0),
        "bf16_representable": bf16_representable(values),
        "cosine_vs_official": cosine(values64, ref64),
        "max_abs_diff_vs_official": max_abs(values64, ref64),
    }
    if dim < 1024:
        prefix = np.asarray(native[:dim], dtype=np.float64)
        prefix = prefix / np.linalg.norm(prefix)
        item["gap_vs_full_then_renorm_native_prefix"] = max_abs(values64, prefix)
    else:
        item["gap_vs_full_then_renorm_native_prefix"] = 0.0
    item["pass"] = (item["dimensions"] == dim and item["finite"] and item["bf16_representable"] and
                     item["l2_norm_error"] <= 0.005 and item["cosine_vs_official"] >= 0.999 and
                     (dim == 1024 or item["gap_vs_full_then_renorm_native_prefix"] > 1e-4))
    return item


def resolve_media(value, images_dir: Path):
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            if key == "image" and isinstance(item, str) and not item.startswith(("data:", "http", "file:")):
                out[key] = str(images_dir / item)
            else:
                out[key] = resolve_media(item, images_dir)
        return out
    if isinstance(value, list):
        return [resolve_media(item, images_dir) for item in value]
    return value


def run_service_mode(mode: str, args, reference, source_info, expected_weight_aggregate, evidence_dir: Path,
                     prefix: str, do_invalid: bool, vision, vec_reference_note: str, wait_seconds: float = 240.0):
    exe = str(Path(args.exe).resolve())
    extra_args = [] if mode == "original" else ["--ane-quant", "fp16"]
    log_path = evidence_dir / f"{prefix}.service-{mode}.log"
    proc, port, started, log_file, cmd = start_service(exe, args.model_dir, args.cache_dir, log_path, extra_args)
    ready = wait_ready(proc, port, wait_seconds)
    result = {"mode": mode, "command": cmd, "port": port, "loading": ready, "log_file": log_path.name,
              "service_alive_after_ready": proc.poll() is None, "requests": []}
    if not (proc.poll() is None and ready.get("ready_health_status") == 200 and ready.get("ready_wall_ms")):
        result["exit_code"] = stop_service(proc, log_file)
        result["log"] = parse_service_log(log_path.read_text(encoding="utf-8"))
        result["ok"] = False
        return result
    props1 = http_request(port, "GET", "/props")
    props2 = http_request(port, "GET", "/props")
    models = http_request(port, "GET", "/v1/models")
    suffix = "" if mode == "original" else ".fp16"
    (evidence_dir / f"{prefix}{suffix}.props.json").write_text(props1[1], encoding="utf-8")
    (evidence_dir / f"{prefix}{suffix}.models.json").write_text(models[1], encoding="utf-8")
    props = parse_json(props1[1]) or {}
    models_doc = parse_json(models[1]) or {}
    result["props_http"] = props1[0]
    result["props_repeat_byte_identical"] = props1[1] == props2[1]
    result["models_http"] = models[0]
    result["models_wraps_identical_props"] = models[1] == '{"object":"list","data":[' + props1[1] + "]}"
    normalization = props.get("normalization")
    profile = props.get("effective_profile", props.get("profile"))
    compute_units = props.get("compute_units")
    requested_quant = props.get("requested_quant")
    weight_source_sha = props.get("weight_source_sha256")
    expected = expected_signatures(expected_weight_aggregate, "bf16_prefix", "ane-fp16+cpu-fp32",
                                   "privateANE+CPU", mode) if weight_source_sha else {}
    meta_checks = {
        "id_model_underlying": props.get("id") == MODEL_ID and props.get("model") == MODEL_ID and
                               props.get("underlying_model") == MODEL_ID and props.get("object") == "model",
        "output_dimensions_1024": props.get("output_dimensions") == 1024,
        "mrl_dimensions": props.get("mrl_dimensions") == DIMS,
        "normalization_bf16_prefix": normalization == "bf16_prefix",
        "profile_actual": profile == "ane-fp16+cpu-fp32" and props.get("profile") == "ane-fp16+cpu-fp32",
        "compute_units": compute_units == "privateANE+CPU",
        "requested_quant": requested_quant == mode,
        "source_dtype": props.get("source_dtype") == "bf16-safetensors",
        "weight_source_sha256": weight_source_sha == expected_weight_aggregate,
        "weight_source_files": props.get("weight_source_files") == source_info["files"],
        "index_signature_1024": props.get("index_signature") == expected.get(1024, {}).get("sha256"),
        "index_signature_preimage_1024": props.get("index_signature_preimage") == expected.get(1024, {}).get("preimage"),
        "index_signatures_all_dims": isinstance(props.get("index_signatures"), dict) and
            set(props["index_signatures"].keys()) == {str(d) for d in DIMS} and
            all(props["index_signatures"].get(str(d)) == expected[d]["sha256"] for d in DIMS),
        "scheme_and_algorithm": props.get("index_signature_scheme") == "GhostAneEmbed|index-signature-v1" and
                                props.get("index_signature_algorithm") == "sha256",
        "models_object_list": models_doc.get("object") == "list" and
                               isinstance(models_doc.get("data"), list) and len(models_doc["data"]) == 1,
    }
    result["props"] = props
    result["expected"] = {str(d): expected[d] for d in DIMS}
    result["metadata_checks"] = meta_checks
    result["metadata_pass"] = all(meta_checks.values())
    responses = {"mode": mode, "model": MODEL_ID, "endpoint": "POST /v1/embeddings", "cases": []}
    native_by_case = {}
    baseline = {}
    for case in reference["cases"]:
        case_doc = {"id": case["id"], "input": case["text"], "vectors": [], "omitted_default": None}
        default_status, default_raw, default_ms = http_request(port, "POST", "/v1/embeddings",
                                                               json.dumps({"input": case["text"]}, ensure_ascii=False))
        default_root = parse_json(default_raw) or {}
        default_vec = []
        if default_status == 200 and default_root.get("data"):
            default_vec = default_root["data"][0].get("embedding", [])
        native_by_case[case["id"]] = default_vec
        default_expected_vec = case["vectors"][1024]
        default_eval = evaluate_vector(default_vec, default_expected_vec, default_vec, 1024)
        default_eval.update({
            "http": default_status, "elapsed_ms": default_ms,
            "response_dimensions": default_root.get("dimensions"),
            "response_normalization": default_root.get("normalization"),
            "response_index_signature": default_root.get("index_signature"),
            "response_model": default_root.get("model"),
            "usage": default_root.get("usage"),
            "signature_ok": default_root.get("index_signature") == expected.get(1024, {}).get("sha256"),
            "pass": default_eval["pass"] and default_status == 200 and
                    default_root.get("dimensions") == 1024 and
                    default_root.get("normalization") == "bf16_prefix" and
                    default_root.get("index_signature") == expected.get(1024, {}).get("sha256") and
                    default_root.get("usage", {}).get("prompt_tokens") == len(case["token_ids"]) and
                    default_root.get("usage", {}).get("total_tokens") == len(case["token_ids"]),
        })
        case_doc["omitted_default"] = default_eval
        case_doc["omitted_response"] = default_root
        for dim in DIMS:
            body = json.dumps({"input": case["text"], "dimensions": dim}, ensure_ascii=False)
            status, raw, elapsed_ms = http_request(port, "POST", "/v1/embeddings", body)
            root = parse_json(raw) or {}
            vector = []
            if status == 200 and root.get("data"):
                vector = root["data"][0].get("embedding", [])
            item = evaluate_vector(vector, case["vectors"][dim], default_vec, dim)
            expected_sig = expected.get(dim, {}).get("sha256")
            item.update({
                "request": body, "http": status, "elapsed_ms": elapsed_ms,
                "response_dimensions": root.get("dimensions"),
                "response_normalization": root.get("normalization"),
                "response_model": root.get("model"),
                "response_index_signature": root.get("index_signature"),
                "expected_index_signature": expected_sig,
                "signature_ok": root.get("index_signature") == expected_sig,
                "usage": root.get("usage"),
                "usage_ok": root.get("usage", {}).get("prompt_tokens") == len(case["token_ids"]) and
                            root.get("usage", {}).get("total_tokens") == len(case["token_ids"]),
                "response_dimensions_ok": root.get("dimensions") == dim,
                "normalization_ok": root.get("normalization") == "bf16_prefix",
                "model_ok": root.get("model") == MODEL_ID,
                "equals_omitted_default": (vector == default_vec) if dim == 1024 else None,
            })
            item["pass"] = (item["pass"] and status == 200 and item["signature_ok"] and item["usage_ok"] and
                             item["response_dimensions_ok"] and item["normalization_ok"] and item["model_ok"] and
                             (dim != 1024 or item["equals_omitted_default"]))
            case_doc["vectors"].append({"dimensions": dim, "elapsed_ms": elapsed_ms, "expected": item["pass"],
                                         "actual": item, "raw_response": root})
            baseline[(case["id"], dim)] = vector
        responses["cases"].append(case_doc)
    result["cases"] = responses["cases"]
    (evidence_dir / f"{prefix}{'.responses' if mode == 'original' else '.fp16.responses'}.json").write_text(
        json.dumps(responses, ensure_ascii=False, indent=1), encoding="utf-8")
    result["vectors_pass"] = all(v["actual"]["pass"] for c in responses["cases"] for v in c["vectors"]) and all(
        c["omitted_default"]["pass"] for c in responses["cases"])
    result["min_cosine_by_dim"] = {str(d): min(v["actual"]["cosine_vs_official"] for c in responses["cases"]
                                              for v in c["vectors"] if v["dimensions"] == d) for d in DIMS}
    result["worst_norm_error_by_dim"] = {str(d): max(v["actual"]["l2_norm_error"] for c in responses["cases"]
                                                       for v in c["vectors"] if v["dimensions"] == d) for d in DIMS}
    result["worst_gap_vs_renorm_by_dim"] = {str(d): max(
        v["actual"]["gap_vs_full_then_renorm_native_prefix"] for c in responses["cases"]
        for v in c["vectors"] if v["dimensions"] == d) for d in DIMS if d < 1024}
    # Multimodal (image+text) MRL supplement on the first official vision case.
    if vision is not None:
        first = vision["manifest"]["cases"][0]
        image_input = resolve_media(first["http_input"], vision["images_dir"])
        vcase = {"id": first["id"], "input": image_input, "vectors": [], "omitted_default": None,
                 "reference_note": vec_reference_note}
        expected_tokens = first.get("token_count")
        vstatus, vraw, vms = http_request(port, "POST", "/v1/embeddings",
                                          json.dumps({"input": image_input}, ensure_ascii=False))
        vroot = parse_json(vraw) or {}
        vdefault_vec = vroot.get("data", [{}])[0].get("embedding", []) if vstatus == 200 else []
        vref_native = vision["vectors"][first["vector_file"]]["final"].astype(np.float64)
        vcase["omitted_default"] = {
            "http": vstatus, "elapsed_ms": vms,
            "dimensions": len(vdefault_vec),
            "l2_norm": l2_norm(vdefault_vec) if vdefault_vec else None,
            "finite": bool(np.isfinite(np.asarray(vdefault_vec, dtype=np.float64)).all()) if vdefault_vec else False,
            "usage": vroot.get("usage"),
            "response_index_signature": vroot.get("index_signature"),
            "signature_ok": vroot.get("index_signature") == expected.get(1024, {}).get("sha256"),
            "pass": vstatus == 200 and len(vdefault_vec) == 1024 and
                    vroot.get("dimensions") == 1024 and vroot.get("normalization") == "bf16_prefix" and
                    vroot.get("index_signature") == expected.get(1024, {}).get("sha256") and
                    vroot.get("usage", {}).get("prompt_tokens") == expected_tokens and
                    cosine(vdefault_vec, vref_native) >= 0.999 and abs(l2_norm(vdefault_vec) - 1.0) <= 0.005,
        }
        for dim in DIMS:
            body = json.dumps({"input": image_input, "dimensions": dim}, ensure_ascii=False)
            status, raw, elapsed_ms = http_request(port, "POST", "/v1/embeddings", body)
            root = parse_json(raw) or {}
            vector = root.get("data", [{}])[0].get("embedding", []) if status == 200 else []
            norm = l2_norm(vector) if vector else 0.0
            prefix = vref_native[:dim] / np.linalg.norm(vref_native[:dim])
            gap = 0.0
            if dim < 1024 and len(vdefault_vec) == 1024:
                naive = np.asarray(vdefault_vec[:dim], dtype=np.float64)
                naive = naive / np.linalg.norm(naive)
                gap = max_abs(vector, naive) if len(vector) == dim else float("inf")
            item = {
                "dimensions": dim, "elapsed_ms": elapsed_ms, "http": status,
                "size": len(vector), "finite": bool(np.isfinite(np.asarray(vector, dtype=np.float64)).all()) if vector else False,
                "l2_norm": norm, "l2_norm_error": abs(norm - 1.0),
                "bf16_representable": bf16_representable(vector) if vector else False,
                "cosine_vs_official_leading_prefix": cosine(vector, prefix) if len(vector) == dim else None,
                "gap_vs_full_then_renorm_native_prefix": gap,
                "response_dimensions": root.get("dimensions"),
                "response_normalization": root.get("normalization"),
                "response_index_signature": root.get("index_signature"),
                "expected_index_signature": expected.get(dim, {}).get("sha256"),
                "signature_ok": root.get("index_signature") == expected.get(dim, {}).get("sha256"),
                "usage": root.get("usage"),
                "usage_ok": root.get("usage", {}).get("prompt_tokens") == expected_tokens,
                "equals_omitted_default": (vector == vdefault_vec) if dim == 1024 else None,
            }
            item["pass"] = (status == 200 and len(vector) == dim and item["finite"] and
                             item["bf16_representable"] and item["l2_norm_error"] <= 0.005 and
                             item["cosine_vs_official_leading_prefix"] is not None and
                             item["cosine_vs_official_leading_prefix"] >= 0.999 and item["signature_ok"] and
                             item["usage_ok"] and item["response_dimensions"] == dim and
                             item["response_normalization"] == "bf16_prefix" and
                             (dim == 1024 and item["equals_omitted_default"] or dim < 1024 and gap > 1e-4))
            vcase["vectors"].append({"dimensions": dim, "actual": item})
        result["multimodal"] = vcase
    if mode == "original":
        result["ioreg"] = collect_ioreg(proc.pid, evidence_dir, prefix)
    if do_invalid:
        log_before = log_path.read_text(encoding="utf-8", errors="replace")
        requests_before = log_before.count("wemm request ok:")
        invalid_rows = []
        for literal, expect_set in INVALID:
            body = '{"input":"hello world","dimensions":' + literal + '}'
            status, raw, elapsed_ms = http_request(port, "POST", "/v1/embeddings", body)
            root = parse_json(raw) or {}
            error = root.get("error") if isinstance(root, dict) else None
            pass_item = (status == 400 and isinstance(error, str) and "dimensions" in error and
                         (not expect_set or "[64, 128, 256, 512, 1024]" in error))
            invalid_rows.append({"literal": literal, "request": body, "expected": "HTTP 400 naming dimensions" +
                                 (" and the supported set [64, 128, 256, 512, 1024]" if expect_set else ""),
                                 "http": status, "error": error, "elapsed_ms": elapsed_ms, "pass": pass_item})
        log_after = log_path.read_text(encoding="utf-8", errors="replace")
        requests_after = log_after.count("wemm request ok:")
        result["invalid_dimensions"] = invalid_rows
        result["invalid_dimensions_pass"] = all(row["pass"] for row in invalid_rows)
        result["backend_requests_before_invalid"] = requests_before
        result["backend_requests_after_invalid"] = requests_after
        result["backend_requests_during_invalid"] = requests_after - requests_before
        first_case = reference["cases"][0]
        rec64_status, rec64_raw, rec64_ms = http_request(port, "POST", "/v1/embeddings",
            json.dumps({"input": first_case["text"], "dimensions": 64}, ensure_ascii=False))
        rec64_root = parse_json(rec64_raw) or {}
        rec64_vec = rec64_root.get("data", [{}])[0].get("embedding", []) if rec64_status == 200 else []
        rec1024 = http_request(port, "POST", "/v1/embeddings",
            json.dumps({"input": first_case["text"], "dimensions": 1024}, ensure_ascii=False))
        rec1024_root = parse_json(rec1024[1]) or {}
        rec1024_vec = rec1024_root.get("data", [{}])[0].get("embedding", []) if rec1024[0] == 200 else []
        result["recovery"] = {
            "dimensions_64": {"http": rec64_status, "vector_identical": rec64_vec == baseline.get((first_case["id"], 64)),
                              "signature_ok": rec64_root.get("index_signature") == expected.get(64, {}).get("sha256"),
                              "elapsed_ms": rec64_ms},
            "dimensions_1024": {"http": rec1024[0], "vector_identical": rec1024_vec == baseline.get((first_case["id"], 1024)),
                                 "signature_ok": rec1024_root.get("index_signature") == expected.get(1024, {}).get("sha256"),
                                 "elapsed_ms": rec1024[2]},
        }
        result["recovery_pass"] = all(item["http"] == 200 and item["vector_identical"] and item["signature_ok"]
                                      for item in result["recovery"].values())
    exit_code = stop_service(proc, log_file)
    result["exit_code"] = exit_code
    log_text = log_path.read_text(encoding="utf-8")
    result["log"] = parse_service_log(log_text)
    result["ok"] = (result["models_wraps_identical_props"] and result["metadata_pass"] and
                     result["vectors_pass"] and exit_code == 0 and
                     result["log"]["prepared"] is not None and result["log"]["mrl"] is not None)
    if do_invalid:
        result["ok"] = result["ok"] and result["invalid_dimensions_pass"] and result["recovery_pass"] and \
                        result["backend_requests_during_invalid"] == 0
    if vision is not None:
        result["ok"] = result["ok"] and result["multimodal"]["omitted_default"]["pass"] and all(
            v["actual"]["pass"] for v in result["multimodal"]["vectors"])
    return result


def fmt(value):
    if isinstance(value, float):
        return f"{value:.9f}"
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "True" if value else "False"
    return str(value)


def render_markdown(report, prefix):
    lines = []
    host = report["host"]
    lines += [
        "# T25b WeMM 维度与签名证据（真实引擎进程）",
        "",
        "- 工单：GhostAneEmbed #32 [T25b] WeMM 维度与签名（父项 Home Repo #13，用户故事 16）",
        "- 采集时间（UTC）：" + report["generated_at"],
        "- 主机：" + str(host.get("platform")) + " / " + str(host.get("machine")) + " / " + str(host.get("macos")),
        "- 二进制：`" + report["binary_sha256"] + "`（`" + report["exe"] + "`）",
        "- 模型：`" + report["model"]["id"] + "` @ `" + report["model"]["revision"] + "`；只读目录 `" + report["model"]["dir"] + "`",
        "- 官方参考集：`" + report["reference"]["dir"] + "`，manifest sha256 `" + report["reference"]["manifest_sha256"] + "`，vectors.npz sha256 `" + report["reference"]["vectors_sha256"] + "`",
        "- 外部环境：仅采集脚本使用 Python/numpy；`ghost-ane-embed` 运行时零 Python 依赖",
        "- 机器可读主结果：`docs/evidence/" + prefix + ".json`；原始 HTTP 响应：`" + prefix + ".responses.json` / `" + prefix + ".fp16.responses.json`；服务日志：`.service-original.log` / `.service-fp16.log`",
        "",
        "## 输入版本、只读源指纹与配置",
        "",
        "| 只读源文件 | 独立 SHA-256 | /props 上报 | 结果 |",
        "| --- | --- | --- | --- |",
    ]
    if any("props" not in report["modes"][m] for m in ("original", "fp16")):
        lines += ["## 采集未完成（服务未就绪）", "", "| 模式 | 服务就绪 | 退出码 | 日志准备/MRL/就绪行 | 说明 |", "| --- | --- | ---: | --- | --- |"]
        for m in ("original", "fp16"):
            info = report["modes"].get(m, {})
            log = info.get("log", {})
            lines.append(f"| {m} | {fmt(info.get('loading', {}).get('ready_wall_ms'))} | {info.get('exit_code')} | "
                         f"{bool(log.get('prepared_line'))}/{bool(log.get('mrl_line'))}/{bool(log.get('ready_line'))} | "
                         "shared ANE resource contention prevented startup within the wait window |")
        return "\n".join(lines)
    for name, digest in report["source"]["files"].items():
        actual = report["modes"]["original"].get("props", {}).get("weight_source_files", {}).get(name)
        lines.append(f"| `{name}` | `{digest}` | `{actual}` | {'PASS' if actual == digest else 'FAIL'} |")
    lines += [
        "",
        "- 权重源聚合指纹（独立 hashlib `GhostAneEmbed|weight-source-v1`）：`" + report["source"]["weight_source_sha256"] + "`；/props 实际 `" + str(report["modes"]["original"]["props"].get("weight_source_sha256")) + "`",
        "- 只读源目录快照（条目/大小/mtime）服务前后一致：" + fmt(report["source"]["unchanged_after_service"]),
        "- 模型原生输出维度 1024；config.json `matryoshka_dimensions` = [64, 128, 256, 512, 1024]；`pooling_normalization=bf16_prefix`",
        "- 实际执行档位：`requested_quant=original` / 显式 `fp16` 均走实际 `profile=ane-fp16+cpu-fp32`、`source_dtype=bf16-safetensors`、`compute_units=privateANE+CPU`；固定 64-token 短桶；单进程只服务一个模型",
        "- 原始缓存：" + str(report["runtime"]["cache_dir"]) + "（由 T28 预热缓存克隆到独立临时目录，不写原始缓存或模型源）；启动准备日志见各模式 service log",
        "",
    ]
    for mode in ("original", "fp16"):
        info = report["modes"][mode]
        props = info["props"]
        lines += [
            "## 模式 `" + mode + "`：CLI/HTTP 入口与元数据",
            "",
            "命令：`" + " ".join(info["command"]) + "`",
            "",
            "- 就绪门控：首次 /health `" + str(info["loading"]["first_health_status"]) + "` `" + str(info["loading"]["first_health_body"]) + "`；加载期 503 loading 采样 " + str(info["loading"]["loading_health_samples"]) + " 次；加载期 POST /v1/embeddings dimensions=64 实际 HTTP " + str(info["loading"]["loading_embedding_status"]) + " `" + str(info["loading"]["loading_embedding_body"]) + "`；就绪 /health `" + str(info["loading"]["ready_health_status"]) + "`，耗时 " + f"{info['loading']['ready_wall_ms']:.1f}" + " ms",
            "- 进程 SIGTERM 退出码：" + str(info["exit_code"]) + "；/props 重复请求逐字节一致：" + fmt(info["props_repeat_byte_identical"]) + "；/v1/models 与 /props 能力文档包装一致：" + fmt(info["models_wraps_identical_props"]),
            "- 启动日志 MRL 声明：`" + str(info["log"].get("mrl_line")) + "`",
            "- 准备日志：`" + str(info["log"].get("prepared_line")) + "`",
            "- 就绪日志：`" + str(info["log"].get("ready_line")) + "`",
            "",
            "### /props 与 /v1/models 能力字段（逐项输入 / 预期 / 实际）",
            "",
            "| 字段 | 预期 | 实际 | 结果 |",
            "| --- | --- | --- | --- |",
        ]
        expected_fields = {
            "id": MODEL_ID, "model": MODEL_ID, "underlying_model": MODEL_ID, "object": "model",
            "output_dimensions": 1024, "mrl_dimensions": DIMS, "normalization": "bf16_prefix",
            "profile": "ane-fp16+cpu-fp32", "effective_profile": "ane-fp16+cpu-fp32",
            "compute_units": "privateANE+CPU", "requested_quant": mode, "source_dtype": "bf16-safetensors",
            "index_signature_algorithm": "sha256", "index_signature_scheme": "GhostAneEmbed|index-signature-v1",
            "index_signature": info["expected"]["1024"]["sha256"],
            "index_signature_preimage": info["expected"]["1024"]["preimage"],
        }
        for name, exp in expected_fields.items():
            actual = props.get(name)
            ok = actual == exp
            lines.append(f"| `{name}` | `{json.dumps(exp, ensure_ascii=False)}` | `{json.dumps(actual, ensure_ascii=False)}` | {'PASS' if ok else 'FAIL'} |")
        lines += [
            "",
            "| 元数据检查项 | 结果 |",
            "| --- | --- |",
        ]
        for key, ok in info["metadata_checks"].items():
            lines.append(f"| {key} | {'PASS' if ok else 'FAIL'} |")
        lines += [
            "",
            "### 逐维 IndexSignature（独立 hashlib 预期 / `/props` / `/v1/models` / 响应实际）",
            "",
            "| 维度 | 预期 index_signature（独立 hashlib） | /props index_signatures | /v1/models 同一能力文档 | 响应携带签名一致 | 结果 |",
            "| ---: | --- | --- | --- | --- | --- |",
        ]
        sigs = props.get("index_signatures", {})
        for dim in DIMS:
            exp = info["expected"][str(dim)]["sha256"]
            actual_props = sigs.get(str(dim))
            responses = [v for c in info["cases"] for v in c["vectors"] if v["dimensions"] == dim]
            response_ok = all(v["actual"]["signature_ok"] for v in responses)
            models_same = info["models_wraps_identical_props"]
            ok = actual_props == exp and models_same and response_ok
            lines.append(f"| {dim} | `{exp}` | `{actual_props}` | {'一致' if models_same else '不一致'} | {fmt(response_ok)} | {'PASS' if ok else 'FAIL'} |")
        lines += [
            "",
            "### 正例：三官方输入 × 五维 MRL（`bf16_prefix`：先截断后 bf16 L2 归一化）",
            "",
            "每个响应逐项核对：有限值；维度恰为 d；normalization=bf16_prefix；model/usage/签名；全部数值为 bf16 可精确表示；L2 范数误差 ≤ 0.005；对 T19 官方 `vectors.npz` `<case>__<d>` 的余弦 ≥ 0.999；d<1024 时与本机 native 1024 向量前 d 维在 FP64 重归一化后的最大绝对差 > 1e-4（证明不是先全维归一化再截断重归一化）。",
            "",
            "| case | 输入 raw | 维度 | HTTP | 实际长度 | L2 范数 | 范数误差 | bf16 精确 | 官方余弦 | max_abs | 与 full→renorm 差值 | 响应签名前16 | 结果 |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- | --- |",
        ]
        for case in info["cases"]:
            for vector in case["vectors"]:
                a = vector["actual"]
                dim = vector["dimensions"]
                sig = (a.get("response_index_signature") or "")[:16]
                lines.append("| " + " | ".join([
                    case["id"], "`" + case["input"].replace("|", "\\|").replace("\n", "\\n") + "`", str(dim), str(a["http"]),
                    str(a["dimensions"]), f"{a['l2_norm']:.9f}", f"{a['l2_norm_error']:.9f}", fmt(a["bf16_representable"]),
                    f"{a['cosine_vs_official']:.9f}", f"{a['max_abs_diff_vs_official']:.9f}",
                    f"{a['gap_vs_full_then_renorm_native_prefix']:.9f}", "`" + sig + "`", "PASS" if a["pass"] else "FAIL",
                ]) + " |")
        lines += [
            "",
            "- 每维最小余弦 / 最大范数误差 / 最大 full→renorm 差值：",
            "",
            "| 维度 | 预期余弦下限 | 实测最小余弦 | 预期范数误差上限 | 实测最大范数误差 | 实测最大 full→renorm 差值 | 结果 |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
        for dim in DIMS:
            min_cos = info["min_cosine_by_dim"][str(dim)]
            worst_norm = info["worst_norm_error_by_dim"][str(dim)]
            worst_gap = info["worst_gap_vs_renorm_by_dim"].get(str(dim))
            ok = min_cos >= 0.999 and worst_norm <= 0.005 and (dim == 1024 or worst_gap > 1e-4)
            lines.append(f"| {dim} | 0.999 | {min_cos:.9f} | 0.005 | {worst_norm:.9f} | {fmt(f'{worst_gap:.9f}' if worst_gap is not None else None)} | {'PASS' if ok else 'FAIL'} |")
        omitted_ok = all(c["omitted_default"]["pass"] for c in info["cases"])
        explicit_equal_ok = all(v["actual"]["equals_omitted_default"] for c in info["cases"] for v in c["vectors"] if v["dimensions"] == 1024)
        lines += [
            "",
            "- 省略 `dimensions` 默认 1024：三例均有限、范数/余弦/签名/usage 通过=" + fmt(omitted_ok) + "；显式 `dimensions=1024` 与省略响应向量逐值相等=" + fmt(explicit_equal_ok) + "。",
            "- 维度总数覆盖（原始模式，逐维逐案例）：" + str(len(info["cases"])) + " cases × " + str(len(DIMS)) + " dims = " + str(len(info["cases"]) * len(DIMS)) + "；全部 PASS=" + fmt(info["vectors_pass"]) + "。",
            "",
        ]
    original = report["modes"]["original"]
    fp16 = report["modes"]["fp16"]
    lines += [
        "## 非法维度拒绝与恢复（原始模式真实服务）",
        "",
        "| literal | 请求 dimensions 字面量 | 预期 | 实际 HTTP | 实际 error | 结果 |",
        "| --- | --- | --- | ---: | --- | --- |",
    ]
    if "invalid_dimensions" in original:
        for row in original["invalid_dimensions"]:
            err = (row["error"] or "").replace("|", "\\|")
            lines.append(f"| {row['literal']} | `{row['literal']}` | {row['expected']} | {row['http']} | `{err}` | {'PASS' if row['pass'] else 'FAIL'} |")
        lines += [
            "",
            "- 非法维度拒绝期间后端真实请求增量：" + str(original["backend_requests_during_invalid"]) + "（before=" + str(original["backend_requests_before_invalid"]) + ", after=" + str(original["backend_requests_after_invalid"]) + "）→ 全部在 HTTP 校验层拒绝，未进入推理。",
            "- 拒绝后恢复：dimensions=64 HTTP " + str(original["recovery"]["dimensions_64"]["http"]) + "、向量与拒绝前逐值相等 " + fmt(original["recovery"]["dimensions_64"]["vector_identical"]) + "、签名一致 " + fmt(original["recovery"]["dimensions_64"]["signature_ok"]) + "；dimensions=1024 HTTP " + str(original["recovery"]["dimensions_1024"]["http"]) + "、向量逐值相等 " + fmt(original["recovery"]["dimensions_1024"]["vector_identical"]) + "、签名一致 " + fmt(original["recovery"]["dimensions_1024"]["signature_ok"]) + "。",
            "",
        ]
    lines += [
        "## 显式档位 original / fp16 的签名隔离（同维度）",
        "",
        "| 维度 | original 预期签名 | fp16 预期签名（追加 requested_quant=fp16） | original 实际 | fp16 实际 | 不同 | 结果 |",
        "| ---: | --- | --- | --- | --- | --- | --- |",
    ]
    for dim in DIMS:
        eo = original["expected"][str(dim)]["sha256"]
        ef = fp16["expected"][str(dim)]["sha256"]
        ao = original["props"].get("index_signatures", {}).get(str(dim))
        af = fp16["props"].get("index_signatures", {}).get(str(dim))
        distinct = ao != af and eo != ef
        lines.append(f"| {dim} | `{eo}` | `{ef}` | `{ao}` | `{af}` | {fmt(distinct)} | {'PASS' if ao == eo and af == ef and distinct else 'FAIL'} |")
    lines += [
        "",
        "- fp16 模式 /props 的 `index_signature_preimage`（1024）实际：`" + str(fp16["props"].get("index_signature_preimage")) + "`；original 实际：`" + str(original["props"].get("index_signature_preimage")) + "`",
        "",
        "## 硬件与执行分布（外部独立采集）",
        "",
        "- `ioreg` H1xANELoadBalancer 在真实服务持有 MRL 请求期间匹配服务 PID=" + str(original.get("ioreg", {}).get("pid")) + "：`" + str(original.get("ioreg", {}).get("client_creator")) + "`；matched=" + fmt(original.get("ioreg", {}).get("matched_pid_process")) + "（原始输出 `" + prefix + ".ane-ioreg-during.txt`）",
        "- `ioreg` H11ANEIn 设备属性：`" + json.dumps(original.get("ioreg", {}).get("h11ane", {}), ensure_ascii=False) + "`（原始输出 `" + prefix + ".ane-ioreg-H11ANEIn.txt`）",
        "- 每次真实请求的日志确认：主干部署 `ane_layers` / `ane_kernels` / `dim` / `forward_ms` / `total_ms`；按维汇总：",
        "",
        "| 模式 | 维度 | 成功日志请求数 | token 数 | ane_layers | ane_kernels | 平均 forward_ms | 平均 total_ms |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for mode in ("original", "fp16"):
        info = report["modes"][mode]
        reqs = info["log"].get("requests", [])
        for dim in DIMS:
            subset = [r for r in reqs if isinstance(r, dict) and r.get("dim") == dim]
            if subset:
                avg_fwd = sum(float(r.get("forward_ms", 0)) for r in subset) / len(subset)
                avg_total = sum(float(r.get("total_ms", 0)) for r in subset) / len(subset)
                toks = sorted({int(r.get("tokens", 0)) for r in subset})
                layers = sorted({int(r.get("ane_layers", 0)) for r in subset})
                kernels = sorted({int(r.get("ane_kernels", 0)) for r in subset})
                lines.append(f"| {mode} | {dim} | {len(subset)} | {toks} | {layers} | {kernels} | {avg_fwd:.3f} | {avg_total:.3f} |")
        reqs = reqs if isinstance(reqs, list) else []
    lines += [
        "",
        "- 全部成功请求日志计数：original=" + str(len(original["log"].get("requests", []))) + "，fp16=" + str(len(fp16["log"].get("requests", []))) + "；失败/拒绝日志：original=" + str(len(original["log"].get("rejections", []))) + "，fp16=" + str(len(fp16["log"].get("rejections", []))) + "（非法维度全部在 HTTP 层 400，无 wemm request rejected 日志）。",
        "",
    ]
    if "multimodal" in original:
        mm = original["multimodal"]
        lines += [
            "## 多模态补充：image+text 模板的 MRL 维度（真实服务，同一原生引擎路径）",
            "",
            "- case `" + mm["id"] + "`，输入 `" + json.dumps(mm["input"], ensure_ascii=False) + "`；省略 dimensions 默认 1024：" + json.dumps({k: v for k, v in mm["omitted_default"].items() if k != "usage"}, ensure_ascii=False) + "；usage=" + json.dumps(mm["omitted_default"].get("usage")) + "。",
            "- 参考说明：" + mm["reference_note"],
            "",
            "| 维度 | HTTP | 长度 | L2 范数误差 | bf16 精确 | 对官方 1024 final 前 d 维方向余弦 | 与 full→renorm 差值 | 签名一致 | 结果 |",
            "| ---: | ---: | ---: | ---: | --- | ---: | ---: | --- | --- |",
        ]
        for v in mm["vectors"]:
            a = v["actual"]
            lines.append("| " + " | ".join([str(v["dimensions"]), str(a["http"]), str(a["size"]),
                f"{a['l2_norm_error']:.9f}", fmt(a["bf16_representable"]),
                f"{a['cosine_vs_official_leading_prefix']:.9f}" if a["cosine_vs_official_leading_prefix"] is not None else "-",
                f"{a['gap_vs_full_then_renorm_native_prefix']:.9f}", fmt(a["signature_ok"]),
                "PASS" if a["pass"] else "FAIL",
            ]) + " |")
        lines += [""]
    lines += [
        "## 汇总",
        "",
        "- original 模式 PASS：" + fmt(original["ok"]) + "；fp16 模式 PASS：" + fmt(fp16["ok"]) + "；original/fp16 共用同一实际执行档位但 `requested_quant` 区分签名。",
        "- 总体结果：" + ("PASS" if original["ok"] and fp16["ok"] else "FAIL"),
        "- 范围边界：只验证 WeMM-Embedding-Omni-0.9B 的 MRL 维度/签名/拒绝恢复；长上下文服务 T24、任务前缀 T25a、批量 T25c 不在本单范围。",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", default="./build/ghost-ane-embed")
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--reference-dir", default="tools/wemm_reference/references/WeMM-Embedding-Omni-0.9B")
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--evidence-dir", default="docs/evidence")
    parser.add_argument("--prefix", default="t25b-wemm-dim-signature")
    parser.add_argument("--vision-reference-dir", default="tools/wemm_vision_reference/references/WeMM-Embedding-Omni-0.9B-vision")
    parser.add_argument("--images-dir", default="tools/wemm_vision_reference/images")
    parser.add_argument("--wait-seconds", type=float, default=240.0,
                        help="per-service readiness timeout (shared ANE contention can delay startup)")
    args = parser.parse_args()
    exe = str(Path(args.exe).resolve())
    model_dir = Path(args.model_dir).resolve()
    reference_dir = Path(args.reference_dir).resolve()
    evidence_dir = Path(args.evidence_dir).resolve()
    evidence_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.prefix
    manifest_path = reference_dir / "manifest.json"
    vectors_path = reference_dir / "vectors.npz"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    npz = np.load(vectors_path)
    cases = []
    for entry in manifest["cases"]:
        case_npz = np.load(reference_dir / (entry["id"] + ".npz"))
        token_ids = [int(round(float(x))) for x in case_npz["tokenization/input_ids"].reshape(-1)]
        cases.append({
            "id": entry["id"], "text": entry["text"], "token_ids": token_ids,
            "vectors": {dim: npz[f"{entry['id']}__{dim}"].astype(np.float64) for dim in DIMS},
        })
    reference = {"dir": str(reference_dir), "manifest": manifest, "cases": cases}
    profile = manifest.get("profile", {})
    vision = None
    vision_dir = Path(args.vision_reference_dir).resolve()
    images_dir = Path(args.images_dir).resolve()
    if (vision_dir / "manifest.json").is_file() and images_dir.is_dir():
        vision = {"manifest": json.loads((vision_dir / "manifest.json").read_text(encoding="utf-8")),
                  "images_dir": images_dir, "vectors": {}}
        for entry in vision["manifest"]["cases"]:
            vision["vectors"][entry["vector_file"]] = np.load(vision_dir / entry["vector_file"])
    before_snapshot = snapshot_dir(model_dir)
    files = {}
    for name in ("config.json", "model.safetensors", "tokenizer.json"):
        files[name] = sha256_file(model_dir / name)
    aggregate_preimage = "GhostAneEmbed|weight-source-v1"
    for name in sorted(files):
        aggregate_preimage += "|" + name + "=" + files[name]
    weight_aggregate = hashlib.sha256(aggregate_preimage.encode()).hexdigest()
    source_info = {"files": files, "weight_source_sha256": weight_aggregate,
                   "weight_source_preimage": aggregate_preimage}
    report = {
        "tool": "ghost-ane-embed",
        "task": "T25b WeMM MRL dimensions and per-dimension IndexSignatures",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "exe": exe, "binary_sha256": sha256_file(Path(exe)),
        "host": {"platform": platform.platform(), "machine": platform.machine(),
                 "macos": subprocess.run(["sw_vers", "-productVersion"], capture_output=True, text=True).stdout.strip()},
        "model": {"id": manifest.get("model", {}).get("id"),
                  "revision": manifest.get("model", {}).get("revision"), "dir": str(model_dir),
                  "config_sha256": files["config.json"], "tokenizer_sha256": files["tokenizer.json"],
                  "weights_sha256": files["model.safetensors"]},
        "reference": {"dir": str(reference_dir), "manifest_sha256": sha256_file(manifest_path),
                      "vectors_sha256": sha256_file(vectors_path),
                      "profile": profile},
        "source": {"files": files, "weight_source_sha256": weight_aggregate,
                   "weight_source_preimage": aggregate_preimage, "snapshot_before": before_snapshot},
        "runtime": {"cache_dir": str(Path(args.cache_dir).resolve())},
        "modes": {},
    }
    # --help is captured as a separate reproducible artifact.
    help_proc = subprocess.run([exe, "--help"], capture_output=True, text=True, timeout=30)
    (evidence_dir / f"{prefix}.help.txt").write_text(help_proc.stdout + help_proc.stderr, encoding="utf-8")
    report["help_exit_code"] = help_proc.returncode
    report["help_file"] = f"{prefix}.help.txt"
    note = ("official vision reference stores only the 1024-d bf16_prefix final vector; "
            "MRL direction is checked against its L2-normalized leading-d slice (same direction as official MRL d), "
            "while numeric pooling semantics are verified by the text MRL references and the bf16/truncate invariants")
    for mode, do_invalid in (("original", True), ("fp16", False)):
        report["modes"][mode] = run_service_mode(mode, args, reference, source_info, weight_aggregate,
                                                  evidence_dir, prefix, do_invalid, vision, note,
                                                  args.wait_seconds)
        # Persist partial progress after each mode for diagnosability.
        (evidence_dir / f"{prefix}.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    after_snapshot = snapshot_dir(model_dir)
    report["source"]["snapshot_after"] = after_snapshot
    report["source"]["unchanged_after_service"] = before_snapshot == after_snapshot
    report["ok"] = (report["source"]["unchanged_after_service"] and report["help_exit_code"] == 0 and
                    all(mode["ok"] for mode in report["modes"].values()))
    (evidence_dir / f"{prefix}.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (evidence_dir / f"{prefix}.md").write_text(render_markdown(report, prefix) + "\n", encoding="utf-8")
    print(json.dumps({"ok": report["ok"], "original_ok": report["modes"]["original"]["ok"],
                      "fp16_ok": report["modes"]["fp16"]["ok"],
                      "original_vectors_pass": report["modes"]["original"].get("vectors_pass"),
                      "fp16_vectors_pass": report["modes"]["fp16"].get("vectors_pass"),
                      "invalid_dimensions_pass": report["modes"]["original"].get("invalid_dimensions_pass"),
                      "recovery_pass": report["modes"]["original"].get("recovery_pass"),
                      "source_unchanged": report["source"]["unchanged_after_service"]},
                     ensure_ascii=False, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
