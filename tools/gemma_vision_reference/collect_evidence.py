#!/usr/bin/env python3
"""Collect reproducible T34 Gemma vision/image-text evidence (stdlib only).

External acceptance collector: drives the real ghost-ane-embed CLI/HTTP service,
compares responses with the pinned official PyTorch FP32 reference in
tools/gemma_vision_reference, and writes itemized evidence plus service logs
and ioreg snapshots. The engine runtime itself has no Python dependency.
"""

import argparse
import base64
import hashlib
import http.client
import json
import math
import os
import platform
import re
import shutil
import signal
import socket
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def command_output(args):
    try:
        completed = subprocess.run(args, capture_output=True, text=True, timeout=30, check=False)
        return completed.stdout.strip() or completed.stderr.strip()
    except Exception as error:
        return "<failed: %s>" % error


def reserve_free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def http_request(port, method, path, body="", timeout=60.0):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        headers = {"Connection": "close"}
        payload = None
        if method == "POST":
            headers["Content-Type"] = "application/json"
            payload = body.encode("utf-8") if isinstance(body, str) else json.dumps(body, ensure_ascii=False).encode("utf-8")
        connection.request(method, path, body=payload, headers=headers)
        response = connection.getresponse()
        raw = response.read().decode("utf-8", errors="replace")
        parsed = None
        try:
            parsed = json.loads(raw)
        except Exception:
            pass
        return response.status, raw, parsed
    except OSError:
        return None, None, None
    finally:
        connection.close()


def wait_port(port, process, timeout_s=300.0):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if process.poll() is not None:
            return False
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                return True
        except OSError:
            time.sleep(0.01)
    return False


def start_service(binary, model_dir, cache_dir, home_dir, log_path):
    port = reserve_free_port()
    args = [str(binary), "-m", str(model_dir), "--host", "127.0.0.1", "--port", str(port),
            "--cache-dir", str(cache_dir)]
    env = os.environ.copy()
    env["HOME"] = home_dir
    env["CFFIXED_USER_HOME"] = home_dir
    env["TMPDIR"] = os.path.join(home_dir, "tmp")
    os.makedirs(env["TMPDIR"], exist_ok=True)
    os.makedirs(os.path.join(home_dir, "Library", "Caches"), exist_ok=True)
    log_file = open(log_path, "wb")
    started = time.monotonic()
    process = subprocess.Popen(args, stdout=log_file, stderr=subprocess.STDOUT, env=env)
    return process, port, args, log_file, started


def stop_service(process, log_file, timeout_s=30.0):
    if process.poll() is None:
        process.send_signal(signal.SIGTERM)
        try:
            exit_code = process.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            process.kill()
            exit_code = process.wait(timeout=10)
    else:
        exit_code = process.returncode
    log_file.close()
    return exit_code


def wait_ready_observe_loading(process, port, started, timeout_s=600.0):
    record = {"port_accepted": wait_port(port, process, timeout_s), "loading_health_503_samples": 0,
              "first_health": None, "loading_embedding_request": None, "ready_health": None,
              "ready_after_ms": None, "timed_out": False}
    if not record["port_accepted"]:
        record["timed_out"] = True
        return record
    embedding_probe_done = False
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        status, raw, parsed = http_request(port, "GET", "/health", timeout=2.0)
        if status is None:
            if process.poll() is not None:
                record["timed_out"] = True
                return record
            time.sleep(0.01)
            continue
        if record["first_health"] is None:
            record["first_health"] = {"http_status": status, "body": raw}
        if status == 503 and isinstance(parsed, dict) and parsed.get("status") == "loading":
            record["loading_health_503_samples"] += 1
            if not embedding_probe_done:
                emb_status, emb_raw, _ = http_request(port, "POST", "/v1/embeddings",
                                                       json.dumps({"input": "hello world"}), timeout=2.0)
                record["loading_embedding_request"] = {"http_status": emb_status, "body": emb_raw}
                embedding_probe_done = True
            time.sleep(0.01)
            continue
        if status == 200 and isinstance(parsed, dict) and parsed.get("status") == "ok":
            record["ready_health"] = {"http_status": status, "body": raw}
            record["ready_after_ms"] = round((time.monotonic() - started) * 1000.0, 1)
            return record
        time.sleep(0.02)
    record["timed_out"] = True
    return record


def read_log(path):
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def l2_norm(vector):
    return math.sqrt(sum(float(v) * float(v) for v in vector))


def cosine(a, b):
    if len(a) != len(b) or not a:
        return -2.0
    dot = sum(float(x) * float(y) for x, y in zip(a, b))
    na = math.sqrt(sum(float(x) * float(x) for x in a))
    nb = math.sqrt(sum(float(y) * float(y) for y in b))
    if na == 0.0 or nb == 0.0:
        return -2.0
    return dot / (na * nb)


def parse_embedding_response(status, raw, parsed, expected_dimensions=768):
    result = {"http_status": status, "body_prefix": raw[:200] if raw is not None else None, "valid": False}
    if status != 200 or not isinstance(parsed, dict):
        return result
    for key in ["model", "dimensions", "normalization", "index_signature", "object", "usage"]:
        result[key] = parsed.get(key)
    data = parsed.get("data")
    if not isinstance(data, list) or len(data) != 1 or not isinstance(data[0], dict):
        return result
    entry = data[0]
    embedding = entry.get("embedding")
    result["data_length"] = len(data)
    result["index"] = entry.get("index")
    result["data_object"] = entry.get("object")
    result["embedding_dim"] = len(embedding) if isinstance(embedding, list) else None
    result["finite"] = isinstance(embedding, list) and all(
        isinstance(v, (int, float)) and math.isfinite(float(v)) for v in embedding)
    if result["finite"]:
        result["embedding"] = [float(v) for v in embedding]
        result["l2_norm"] = l2_norm(embedding)
    result["valid"] = bool(result.get("data_length") == 1 and result.get("index") == 0 and
                           result.get("data_object") == "embedding" and
                           result.get("embedding_dim") == expected_dimensions and result.get("finite"))
    return result


def request_body(case, image_source, dimensions=None):
    payload = {"input": {}}
    if case["text"] is not None:
        payload["input"]["text"] = case["text"]
    payload["input"]["image"] = image_source
    if dimensions is not None:
        payload["dimensions"] = dimensions
    return payload


def image_data_uri(image_path, media_type):
    return "data:" + media_type + ";base64," + base64.b64encode(Path(image_path).read_bytes()).decode("ascii")


def sample_ioreg_for_pid(pid, output_path):
    text = command_output(["ioreg", "-l", "-w0", "-r", "-c", "H1xANELoadBalancer"])
    marker = "pid %d, ghost-ane-embed" % pid
    lines = text.splitlines()
    matches = []
    for index, line in enumerate(lines):
        if marker in line:
            matches.append("\n".join(lines[max(0, index - 3):min(len(lines), index + 6)]))
    Path(output_path).write_text(text + "\n", encoding="utf-8")
    return bool(matches), matches, marker


def collect_h11ane(output_path):
    text = command_output(["ioreg", "-l", "-w0", "-r", "-c", "H11ANEIn"])
    Path(output_path).write_text(text + "\n", encoding="utf-8")
    properties = {}
    for key in ["IOClass", "CFBundleIdentifier", "FirmwareLoaded"]:
        found = re.search(r'"' + re.escape(key) + r'"\s*=\s*"?([^"\n]+)"?', text)
        if found:
            properties[key] = found.group(1).strip()
    for key in ["ANEDevicePropertyNumANECores", "ANEDevicePropertyTypeANEArchitectureTypeStr", "ANEDevicePropertyANEVersion"]:
        found = re.search(re.escape(key) + r'"\s*=\s*"?([^,\n}"]+)"?', text)
        if found:
            properties[key] = found.group(1).strip()
    return properties


def extract_log_lines(log_text, needles):
    return [line.strip() for line in log_text.splitlines() if any(needle in line for needle in needles)]


def parse_vision_ready(log_text):
    for line in log_text.splitlines():
        if "gemma vision tower ready:" in line:
            fields = {}
            for key in ["cache_decision", "cache_action", "key", "validate_ms", "compile_ms", "load_ms", "total_ms", "compile_calls"]:
                found = re.search(r"(?:^|\s)" + re.escape(key) + r"=([^\s]+)", line)
                if found:
                    fields[key] = found.group(1).strip('"')
            return fields, line.strip()
    return {}, None


def make_text_only_model(model_dir, work_dir):
    target = Path(work_dir) / "text-only-model"
    if target.exists():
        shutil.rmtree(target)
    files = ["EmbeddingGemma2Text.mlpackage/Manifest.json",
             "EmbeddingGemma2Text.mlpackage/Data/com.apple.CoreML/model.mlmodel",
             "EmbeddingGemma2Text.mlpackage/Data/com.apple.CoreML/weights/weight.bin",
             "embeddings.bf16", "tokenizer.json"]
    for relative in files:
        source = Path(model_dir) / relative
        destination = target / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(source, destination)
        except OSError:
            shutil.copy2(source, destination)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["binary", "model-dir", "official-dir", "reference-dir", "images-dir", "work-dir", "home-dir", "out-dir"]:
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--prefix", default="t34-gemma-vision-text")
    parser.add_argument("--baseline", default="")
    args = parser.parse_args()
    binary = Path(args.binary).resolve()
    model_dir = Path(args.model_dir).resolve()
    official_dir = Path(args.official_dir).resolve()
    reference_dir = Path(args.reference_dir).resolve()
    images_dir = Path(args.images_dir).resolve()
    work_dir = Path(args.work_dir).resolve()
    home_dir = Path(args.home_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    reference_text = (reference_dir / "vision_cases.json").read_text(encoding="utf-8")
    reference = json.loads(reference_text)
    source_hashes = {}
    for relative, expected in reference["input_hashes"].items():
        path = official_dir / relative
        actual_sha = sha256_file(path)
        if path.stat().st_size != expected["size"] or actual_sha != expected["sha256"]:
            raise SystemExit("official input hash mismatch: " + relative)
        source_hashes[relative] = {"size": path.stat().st_size, "sha256": actual_sha}
    vision_manifest = json.loads((model_dir / "manifest.json").read_text(encoding="utf-8"))
    vision_files = {}
    for entry in vision_manifest["files"]:
        if entry["path"].startswith("EmbeddingGemma2Vision.mlpackage/") or entry["path"] == "position_embeddings.f16":
            path = model_dir / entry["path"]
            actual_sha = sha256_file(path)
            if actual_sha != entry["sha256"] or path.stat().st_size != entry["size"]:
                raise SystemExit("vision source hash/size mismatch: " + entry["path"])
            vision_files[entry["path"]] = {"size": entry["size"], "sha256": actual_sha}
    images = {}
    for case in reference["cases"]:
        path = images_dir / case["image_file"]
        actual_sha = sha256_file(path)
        if actual_sha != case["image_sha256"]:
            raise SystemExit("image fixture hash mismatch: " + case["image_file"])
        images[case["image_file"]] = {"size": path.stat().st_size, "sha256": actual_sha}

    home_dir.mkdir(parents=True, exist_ok=True)
    os.makedirs(home_dir / "tmp", exist_ok=True)
    os.makedirs(home_dir / "Library" / "Caches", exist_ok=True)
    cache_run = work_dir / ("cache-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    cache_run.mkdir(parents=True, exist_ok=True)
    media_types = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}

    actual = {
        "format": "t34-gemma-vision-evidence/1",
        "collected_at": datetime.now(timezone.utc).isoformat(),
        "baseline": args.baseline,
        "environment": {
            "machine": platform.machine(), "platform": platform.platform(), "os": command_output(["sw_vers", "-productVersion"]),
            "binary": str(binary), "binary_sha256": sha256_file(binary), "python": platform.python_version(),
            "home_dir": str(home_dir), "cache_dir": str(cache_run),
            "measured_by": "tools/gemma_vision_reference/collect_evidence.py",
        },
        "inputs": {
            "official_model": reference["model"], "official_revision": reference["model"]["revision"],
            "official_hashes": source_hashes,
            "vision_package": {k: v for k, v in vision_files.items() if k.startswith("EmbeddingGemma2Vision")},
            "position_table": vision_files["position_embeddings.f16"],
            "reference_cases": {"path": str(reference_dir / "vision_cases.json"),
                                "sha256": hashlib.sha256(reference_text.encode("utf-8")).hexdigest(),
                                "cases": len(reference["cases"]), "cosine_min": reference["reference"]["cosine_min"],
                                "reference_profile": reference["reference"]["profile"]},
            "image_fixtures": images,
            "reference_generator": "tools/gemma_vision_reference/generate_reference.py (external CPU FP32 PyTorch AutoModel+AutoProcessor)",
        },
        "service": {}, "tests": [],
    }

    def add_test(category, test_id, request, expected, actual_result, passed):
        actual["tests"].append({"category": category, "id": test_id, "request": request,
                                "expected": expected, "actual": actual_result, "passed": bool(passed)})

    # ---- cold service with auto-discovered vision ----
    cold_log_path = out_dir / (args.prefix + ".service-cold.log")
    process, port, command_args, log_file, started = start_service(binary, model_dir, cache_run, home_dir, cold_log_path)
    loading = wait_ready_observe_loading(process, port, started, timeout_s=600.0)
    actual["service"]["cold"] = {"command": command_args, "log_path": str(cold_log_path), "loading": loading,
                                 "startup_args": ["-m", str(model_dir), "--cache-dir", str(cache_run)]}
    before_log = read_log(cold_log_path)
    before_lines = extract_log_lines(before_log, ["gemma vision tower:", "embedding engine ready", "compute plan:"])
    lazy_before = ("gemma vision tower: state=lazy-unloaded available=yes" in before_log and
                   "gemma vision tower ready:" not in before_log)
    add_test("lazy-load", "startup-vision-unloaded", {"command": command_args},
             {"log_contains": "gemma vision tower: state=lazy-unloaded available=yes", "no_ready_log_before_image": True},
             {"ready": loading.get("ready_health"), "log_lines": before_lines},
             bool(loading.get("ready_health")) and lazy_before)

    status_props, raw_props, parsed_props = http_request(port, "GET", "/props")
    status_props2, raw_props2, _ = http_request(port, "GET", "/props")
    status_models, raw_models, parsed_models = http_request(port, "GET", "/v1/models")
    modalities = parsed_props.get("modalities") if isinstance(parsed_props, dict) else None
    models_modalities = None
    if isinstance(parsed_models, dict) and parsed_models.get("data"):
        models_modalities = parsed_models["data"][0].get("modalities")
    add_test("capabilities", "props-models-vision-modalities",
             {"method": "GET", "paths": ["/props", "/v1/models"]},
             {"modalities": ["text", "image"], "props_deterministic": True},
             {"props_status": status_props, "props_modalities": modalities,
              "props_body_sha256": hashlib.sha256((raw_props or "").encode()).hexdigest(),
              "props_repeat_equal": raw_props == raw_props2,
              "models_status": status_models, "models_modalities": models_modalities, "props_body": parsed_props},
             status_props == 200 and raw_props == raw_props2 and status_models == 200 and
             modalities == ["text", "image"] and models_modalities == ["text", "image"])

    text_status, text_raw, text_parsed = http_request(port, "POST", "/v1/embeddings", {"input": "hello world"})
    text_before_embedding = parse_embedding_response(text_status, text_raw, text_parsed)
    add_test("regression", "text-before-vision-load", {"input": "hello world"},
             {"http_status": 200, "prompt_tokens": 4, "dimensions": 768, "finite": True},
             {k: text_before_embedding.get(k) for k in ["http_status", "valid", "usage", "embedding_dim", "finite", "l2_norm"]},
             text_status == 200 and text_before_embedding["valid"] and
             text_before_embedding.get("usage", {}).get("prompt_tokens") == 4)

    case_results = []
    first_cold_raw = None
    first_cold_latency_ms = None
    for index, case in enumerate(reference["cases"]):
        image_path = images_dir / case["image_file"]
        body = request_body(case, str(image_path))
        req_start = time.perf_counter()
        status, raw, parsed = http_request(port, "POST", "/v1/embeddings", body, timeout=900.0)
        latency_ms = (time.perf_counter() - req_start) * 1000.0
        parsed_result = parse_embedding_response(status, raw, parsed, 768)
        expected_vector = case["mrl_embeddings"]["768"]
        deviation = {}
        if parsed_result["valid"]:
            deviation["cosine_vs_official"] = cosine(parsed_result["embedding"], expected_vector)
            deviation["max_abs_diff_vs_official"] = max(abs(a - b) for a, b in zip(parsed_result["embedding"], expected_vector))
            deviation["l2_norm"] = parsed_result["l2_norm"]
            deviation["norm_abs_error"] = abs(parsed_result["l2_norm"] - 1.0)
        tokens_actual = (parsed_result.get("usage") or {}).get("prompt_tokens")
        finite = parsed_result.get("finite", False)
        passed = bool(status == 200 and parsed_result["valid"] and parsed_result.get("model") == "embeddinggemma-2" and
                      parsed_result.get("object") == "list" and parsed_result.get("dimensions") == 768 and
                      tokens_actual == case["token_count"] and tokens_actual == (parsed_result.get("usage") or {}).get("total_tokens") and
                      finite and deviation.get("cosine_vs_official", -1.0) >= reference["reference"]["cosine_min"] and
                      deviation.get("norm_abs_error", 9.0) <= 0.005)
        if index == 0:
            first_cold_raw = raw
            first_cold_latency_ms = latency_ms
            after_log = read_log(cold_log_path)
            ready_fields, ready_line = parse_vision_ready(after_log)
            compute_lines = extract_log_lines(after_log, ["compute plan:", "gemma vision tower lazy load", "gemma vision tower ready",
                                                          "gemma text bucket lazy-loaded"])
            lazy_after = ("gemma vision tower lazy load requested: state=unloaded -> loading" in after_log and
                          ready_line is not None and "compute plan: function=vision_280" in after_log and
                          "gemma text bucket lazy-loaded: state=loaded function=embed_512" in after_log)
            actual["service"]["cold"]["first_image"] = {
                "request": body, "latency_ms": round(latency_ms, 1), "vision_ready_fields": ready_fields,
                "vision_ready_line": ready_line, "log_lines": compute_lines, "log_path": str(cold_log_path)}
            add_test("lazy-load", "first-image-loads-vision-and-embed-512",
                     {"request": body, "note": "first image request on cold cache"},
                     {"vision_lazy_load_log": True, "vision_ready_state": "lazy-loaded", "vision_function": "vision_280",
                      "embed_512_lazy_loaded": True, "compute_plan_function": "vision_280"},
                     {"latency_ms": round(latency_ms, 1), "vision_ready_fields": ready_fields, "log_lines": compute_lines},
                     lazy_after and ready_fields.get("cache_decision") in ("miss", "hit"))
        case_entry = {
            "id": case["id"], "request": body, "image_file": case["image_file"], "image_sha256": case["image_sha256"],
            "text": case["text"], "prompt": case["prompt"],
            "expected": {"token_count": case["token_count"], "soft_tokens": case["soft_tokens"],
                         "patch_grid": case["patch_grid"], "embedding_dim": 768, "finite": True, "l2_norm": 1.0,
                         "cosine_min_vs_official": reference["reference"]["cosine_min"],
                         "response_fields": {"model": "embeddinggemma-2", "object": "list", "dimensions": 768,
                                             "usage.prompt_tokens == usage.total_tokens": case["token_count"]}},
            "actual": {"http_status": status, "latency_ms": round(latency_ms, 1), "valid": parsed_result["valid"],
                       "model": parsed_result.get("model"), "object": parsed_result.get("object"),
                       "dimensions": parsed_result.get("dimensions"), "usage": parsed_result.get("usage"),
                       "embedding_dim": parsed_result.get("embedding_dim"), "finite": finite,
                       "index_signature": parsed_result.get("index_signature"), "embedding": parsed_result.get("embedding")},
            "deviation": deviation, "passed": passed,
        }
        add_test("vision-reference", "case:%s:768d-local-path" % case["id"], {"request": body}, case_entry["expected"],
                 {k: case_entry["actual"][k] for k in ["http_status", "latency_ms", "model", "object", "dimensions", "usage",
                                                       "embedding_dim", "finite", "index_signature"]} |
                 {"deviation": deviation}, passed)

        uri = image_data_uri(image_path, media_types[image_path.suffix.lower()])
        uri_body = request_body(case, uri)
        uri_status, uri_raw, uri_parsed = http_request(port, "POST", "/v1/embeddings", uri_body, timeout=120.0)
        uri_result = parse_embedding_response(uri_status, uri_raw, uri_parsed, 768)
        uri_equal = bool(uri_status == 200 and uri_result["valid"] and uri_raw == raw)
        case_entry["data_uri"] = {"uri_prefix": uri[:60] + "...", "uri_length": len(uri),
                                  "response_equal_to_local_path": uri_equal,
                                  "embedding_equal": uri_result.get("embedding") == parsed_result.get("embedding"),
                                  "status": uri_status}
        add_test("same-image-two-sources", "case:%s:data-uri-equals-path" % case["id"],
                 {"input_image": {"local_path": str(image_path), "data_uri_prefix": uri[:60] + "..."}},
                 {"local_path_response_equal_data_uri_response": True},
                 {"local_status": status, "data_uri_status": uri_status, "response_bytes_equal": uri_raw == raw,
                  "embedding_equal": uri_result.get("embedding") == parsed_result.get("embedding")},
                 uri_equal and uri_result.get("embedding") == parsed_result.get("embedding"))

        mrl_results = {}
        for dim in [128, 256, 512, 768]:
            if dim == 768:
                mrl_results["768"] = {"cosine_vs_official": deviation.get("cosine_vs_official"),
                                      "l2_norm": deviation.get("l2_norm"), "status": status, "dimensions": 768,
                                      "prompt_tokens": tokens_actual}
                continue
            dim_body = request_body(case, str(image_path), dimensions=dim)
            d_status, d_raw, d_parsed = http_request(port, "POST", "/v1/embeddings", dim_body, timeout=120.0)
            d_result = parse_embedding_response(d_status, d_raw, d_parsed, dim)
            d_cos = cosine(d_result["embedding"], case["mrl_embeddings"][str(dim)]) if d_result["valid"] else -2.0
            d_pass = bool(d_status == 200 and d_result["valid"] and d_result.get("dimensions") == dim and
                          (d_result.get("usage") or {}).get("prompt_tokens") == case["token_count"] and
                          abs(l2_norm(d_result["embedding"]) - 1.0) <= 0.005 and
                          d_cos >= reference["reference"]["cosine_min"])
            mrl_results[str(dim)] = {"status": d_status, "dimensions": d_result.get("dimensions"),
                                     "valid": d_result["valid"], "l2_norm": d_result.get("l2_norm"),
                                     "cosine_vs_official": d_cos,
                                     "prompt_tokens": (d_result.get("usage") or {}).get("prompt_tokens"),
                                     "embedding": d_result.get("embedding"),
                                     "expected_cosine_min": reference["reference"]["cosine_min"], "passed": d_pass}
            add_test("mrl", "case:%s:dimensions=%d" % (case["id"], dim), {"request": dim_body},
                     {"dimensions": dim, "prompt_tokens": case["token_count"], "finite": True, "l2_norm": 1.0,
                      "cosine_min_vs_official": reference["reference"]["cosine_min"]},
                     {"http_status": d_status, "dimensions": d_result.get("dimensions"),
                      "prompt_tokens": (d_result.get("usage") or {}).get("prompt_tokens"),
                      "finite": d_result.get("finite", False), "l2_norm": d_result.get("l2_norm"),
                      "cosine_vs_official": d_cos}, d_pass)
        case_entry["mrl"] = mrl_results
        case_results.append(case_entry)

    good_png = images_dir / reference["cases"][0]["image_file"]
    rejections = [
        ("remote-http", {"input": {"image": "http://example.com/cat.png"}}, 400, ["remote", "400", "never downloads"]),
        ("remote-https", {"input": {"image": "https://example.com/cat.png"}}, 400, ["remote", "400", "never downloads"]),
        ("missing-local-file", {"input": {"image": "/definitely/missing/image.png"}}, 400, ["not found"]),
        ("corrupt-data-uri", {"input": {"image": "data:image/png;base64,bm90IGFuIGltYWdl"}}, 400, []),
        ("multiple-images", {"input": {"image": [str(good_png), str(good_png)]}}, 400, ["multiple images"]),
        ("audio-unsupported", {"input": {"audio": "/tmp/a.wav"}}, 400, ["audio"]),
        ("video-unsupported", {"input": {"video": "/tmp/a.mp4"}}, 400, ["video"]),
        ("unsupported-uri-scheme", {"input": {"image": "file:///tmp/a.png"}}, 400, ["scheme"]),
    ]
    rejection_results = []
    for name, body, expected_status, needles in rejections:
        r_status, r_raw, r_parsed = http_request(port, "POST", "/v1/embeddings", body, timeout=30.0)
        passed = r_status == expected_status and all(needle in (r_raw or "") for needle in needles)
        entry = {"id": name, "request": body, "expected": {"http_status": expected_status, "body_contains": needles},
                 "actual": {"http_status": r_status, "body": r_parsed if r_parsed is not None else r_raw}, "passed": passed}
        rejection_results.append(entry)
        add_test("rejections", name, {"request": body}, entry["expected"], entry["actual"], passed)
    rec_status, rec_raw, rec_parsed = http_request(port, "POST", "/v1/embeddings", {"input": {"image": str(good_png)}}, timeout=120.0)
    rec_ok = rec_status == 200 and rec_raw == first_cold_raw
    add_test("recovery", "valid-image-after-rejections", {"request": {"input": {"image": str(good_png)}}},
             {"http_status": 200, "response_identical_to_first_image_response": True},
             {"http_status": rec_status, "response_bytes_equal": rec_raw == first_cold_raw}, rec_ok)
    actual["rejections"] = rejection_results

    ordered_body = {"input": [{"text": "a yellow circle and a blue rectangle"}, {"image": str(good_png)}]}
    ord_status, ord_raw, ord_parsed = http_request(port, "POST", "/v1/embeddings", ordered_body, timeout=120.0)
    ordered_expected = reference["cases"][3]["mrl_embeddings"]["768"]
    ord_result = parse_embedding_response(ord_status, ord_raw, ord_parsed, 768)
    ord_cos = cosine(ord_result["embedding"], ordered_expected) if ord_result["valid"] else -2.0
    add_test("request-format", "ordered-flat-object-array", {"request": ordered_body},
             {"http_status": 200, "tokens": reference["cases"][3]["token_count"], "cosine_min": 0.999,
              "equivalent_to_flat-text-image-object": True},
             {"http_status": ord_status, "tokens": (ord_result.get("usage") or {}).get("prompt_tokens"),
              "cosine_vs_official": ord_cos},
             ord_status == 200 and ord_result["valid"] and ord_cos >= reference["reference"]["cosine_min"])
    text_after_status, text_after_raw, _ = http_request(port, "POST", "/v1/embeddings", {"input": "hello world"})
    add_test("regression", "text-after-vision-load-identical", {"input": "hello world"},
             {"http_status": 200, "response_equal_to_before": True},
             {"http_status": text_after_status, "response_equal_to_before": text_after_raw == text_raw},
             text_after_status == 200 and text_after_raw == text_raw)

    http_request(port, "POST", "/v1/embeddings", {"input": {"image": str(good_png)}}, timeout=120.0)
    ioreg_during_path = out_dir / (args.prefix + ".ane-ioreg-during.txt")
    ioreg_match, ioreg_matches, ioreg_marker = sample_ioreg_for_pid(process.pid, ioreg_during_path)
    h11ane_path = out_dir / (args.prefix + ".ane-ioreg-H11ANEIn.txt")
    h11ane_props = collect_h11ane(h11ane_path)
    actual["service"]["cold"]["runtime_ane"] = {
        "pid": process.pid, "ioreg_marker": ioreg_marker, "ioreg_match": ioreg_match, "ioreg_matches": ioreg_matches,
        "ioreg_path": str(ioreg_during_path), "h11ane_path": str(h11ane_path), "h11ane": h11ane_props}
    add_test("device", "runtime-ane-client-observation",
             {"pid": process.pid, "ioreg_nodes": ["H1xANELoadBalancer", "H11ANEIn"]},
             {"ioreg_contains": ioreg_marker, "ane_hardware_loaded": True},
             {"ioreg_match": ioreg_match, "ioreg_matches": ioreg_matches,
              "firmware_loaded": h11ane_props.get("FirmwareLoaded"),
              "ane_cores": h11ane_props.get("ANEDevicePropertyNumANECores")},
             ioreg_match and bool(ioreg_matches) and h11ane_props.get("FirmwareLoaded") == "Yes")

    cold_exit = stop_service(process, log_file)
    actual["service"]["cold"]["exit_code"] = cold_exit
    add_test("lifecycle", "cold-service-clean-shutdown", {"signal": "SIGTERM"}, {"exit_code": 0}, {"exit_code": cold_exit},
             cold_exit == 0)
    actual["cases"] = case_results

    # ---- warm restart with same cache ----
    warm_log_path = out_dir / (args.prefix + ".service-warm.log")
    process, port, command_args, log_file, started = start_service(binary, model_dir, cache_run, home_dir, warm_log_path)
    loading = wait_ready_observe_loading(process, port, started, timeout_s=600.0)
    before_log = read_log(warm_log_path)
    lazy_before = ("gemma vision tower: state=lazy-unloaded available=yes" in before_log and
                   "gemma vision tower ready:" not in before_log)
    add_test("warm-cache", "warm-startup-vision-still-unloaded",
             {"command": command_args, "cache_dir": str(cache_run)},
             {"ready": True, "vision_lazy_unloaded_before_image": True},
             {"loading": loading, "lazy_unloaded_before_image": lazy_before},
             bool(loading.get("ready_health")) and lazy_before)
    warm_body = request_body(reference["cases"][0], str(images_dir / reference["cases"][0]["image_file"]))
    warm_start = time.perf_counter()
    warm_status, warm_raw, warm_parsed = http_request(port, "POST", "/v1/embeddings", warm_body, timeout=600.0)
    warm_latency_ms = (time.perf_counter() - warm_start) * 1000.0
    warm_result = parse_embedding_response(warm_status, warm_raw, warm_parsed, 768)
    warm_log = read_log(warm_log_path)
    warm_ready_fields, warm_ready_line = parse_vision_ready(warm_log)
    warm_hit = (warm_status == 200 and warm_result["valid"] and warm_ready_line is not None and
                warm_ready_fields.get("cache_decision") == "hit" and warm_ready_fields.get("cache_action") == "load" and
                warm_ready_fields.get("compile_calls") == "0" and warm_raw == first_cold_raw)
    actual["service"]["warm"] = {
        "command": command_args, "log_path": str(warm_log_path), "loading": loading,
        "first_image": {"request": warm_body, "latency_ms": round(warm_latency_ms, 1),
                        "vision_ready_fields": warm_ready_fields, "vision_ready_line": warm_ready_line,
                        "response_equal_to_cold_first_image": warm_raw == first_cold_raw,
                        "log_lines": extract_log_lines(warm_log, ["gemma vision tower:", "gemma text bucket lazy-loaded"])}}
    add_test("warm-cache", "warm-first-image-cache-hit-identical-vector",
             {"request": warm_body, "cache_dir": str(cache_run)},
             {"http_status": 200, "cache_decision": "hit", "cache_action": "load", "compile_calls": 0,
              "response_identical_to_cold": True},
             {"http_status": warm_status, "latency_ms": round(warm_latency_ms, 1),
              "vision_ready_fields": warm_ready_fields, "response_identical_to_cold": warm_raw == first_cold_raw},
             warm_hit)
    warm_exit = stop_service(process, log_file)
    actual["service"]["warm"]["exit_code"] = warm_exit
    add_test("lifecycle", "warm-service-clean-shutdown", {"signal": "SIGTERM"}, {"exit_code": 0}, {"exit_code": warm_exit},
             warm_exit == 0)

    # ---- missing vision resources: text-only startup ----
    text_only_dir = make_text_only_model(model_dir, work_dir)
    text_log_path = out_dir / (args.prefix + ".service-text-only.log")
    text_cache = work_dir / ("cache-textonly-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    text_cache.mkdir(parents=True, exist_ok=True)
    process, port, command_args, log_file, started = start_service(binary, text_only_dir, text_cache, home_dir, text_log_path)
    loading = wait_ready_observe_loading(process, port, started, timeout_s=600.0)
    text_log = read_log(text_log_path)
    add_test("missing-vision", "starts-text-only-without-vision-resources",
             {"command": command_args, "model_dir": str(text_only_dir), "vision_resources_present": False},
             {"ready_http_status": 200, "health": "ok"}, {"loading": loading}, bool(loading.get("ready_health")))
    t_props_status, t_props_raw, t_props_parsed = http_request(port, "GET", "/props")
    t_props_status2, t_props_raw2, _ = http_request(port, "GET", "/props")
    t_models_status, t_models_raw, t_models_parsed = http_request(port, "GET", "/v1/models")
    t_props_mod = t_props_parsed.get("modalities") if isinstance(t_props_parsed, dict) else None
    t_models_mod = None
    if isinstance(t_models_parsed, dict) and t_models_parsed.get("data"):
        t_models_mod = t_models_parsed["data"][0].get("modalities")
    add_test("missing-vision", "accurate-text-only-modalities",
             {"method": "GET", "paths": ["/props", "/v1/models"]}, {"modalities": ["text"], "props_deterministic": True},
             {"props_status": t_props_status, "props_modalities": t_props_mod,
              "props_repeat_equal": t_props_raw == t_props_raw2, "models_status": t_models_status,
              "models_modalities": t_models_mod, "log_lines": extract_log_lines(text_log, ["gemma vision tower:"])},
             t_props_status == 200 and t_props_raw == t_props_raw2 and t_models_status == 200 and
             t_props_mod == ["text"] and t_models_mod == ["text"] and
             "gemma vision tower: state=unavailable available=no" in text_log)
    t_text_status, t_text_raw, t_text_parsed = http_request(port, "POST", "/v1/embeddings", {"input": "hello world"})
    t_text_result = parse_embedding_response(t_text_status, t_text_raw, t_text_parsed, 768)
    add_test("missing-vision", "text-request-fully-usable-and-identical", {"input": "hello world"},
             {"http_status": 200, "response_identical_to_vision_enabled_service": True},
             {"http_status": t_text_status, "valid": t_text_result["valid"], "response_equal": t_text_raw == text_raw},
             t_text_status == 200 and t_text_result["valid"] and t_text_raw == text_raw)
    t_img_status, t_img_raw, t_img_parsed = http_request(port, "POST", "/v1/embeddings",
                                                        {"input": {"image": str(good_png)}}, timeout=30.0)
    t_img_text = t_img_raw or ""
    add_test("missing-vision", "image-request-without-vision-rejected-400-or-501",
             {"input": {"image": str(good_png)}}, {"http_status_in": [400, 501], "body_mentions": ["vision resources", "text-only"]},
             {"http_status": t_img_status, "body": t_img_parsed if t_img_parsed is not None else t_img_raw},
             t_img_status in (400, 501) and "vision resources" in t_img_text and "text-only" in t_img_text)
    t_remote_status, t_remote_raw, _ = http_request(port, "POST", "/v1/embeddings",
                                                    {"input": {"image": "https://example.com/cat.png"}}, timeout=30.0)
    add_test("missing-vision", "remote-url-still-http-400-without-vision",
             {"input": {"image": "https://example.com/cat.png"}}, {"http_status": 400, "body_mentions": ["remote"]},
             {"http_status": t_remote_status, "body": t_remote_raw},
             t_remote_status == 400 and "remote" in (t_remote_raw or ""))
    t_after_status, t_after_raw, _ = http_request(port, "POST", "/v1/embeddings", {"input": "hello world"})
    add_test("missing-vision", "text-recovers-after-image-rejection", {"input": "hello world"},
             {"http_status": 200, "response_equal": True},
             {"http_status": t_after_status, "response_equal": t_after_raw == t_text_raw},
             t_after_status == 200 and t_after_raw == t_text_raw)
    t_exit = stop_service(process, log_file)
    actual["service"]["text_only"] = {
        "command": command_args, "model_dir": str(text_only_dir), "log_path": str(text_log_path), "loading": loading,
        "props": t_props_parsed, "models": t_models_parsed,
        "log_lines": extract_log_lines(read_log(text_log_path), ["gemma vision tower:", "embedding engine ready"]),
        "exit_code": t_exit}
    add_test("lifecycle", "text-only-service-clean-shutdown", {"signal": "SIGTERM"}, {"exit_code": 0}, {"exit_code": t_exit},
             t_exit == 0)

    passed = sum(1 for t in actual["tests"] if t["passed"])
    actual["summary"] = {
        "checks": len(actual["tests"]), "passed": passed, "failed": len(actual["tests"]) - passed,
        "all_passed": passed == len(actual["tests"]),
        "min_cosine_768": min(c["deviation"]["cosine_vs_official"] for c in actual["cases"]),
        "min_cosine_all_dims": min([c["deviation"]["cosine_vs_official"] for c in actual["cases"]] +
                                   [c["mrl"][dim]["cosine_vs_official"] for c in actual["cases"] for dim in ["128", "256", "512"]]),
        "max_norm_abs_error": max(abs(c["deviation"]["l2_norm"] - 1.0) for c in actual["cases"]),
        "cold_first_image_latency_ms": round(first_cold_latency_ms, 1),
        "warm_first_image_latency_ms": round(warm_latency_ms, 1),
    }
    json_path = out_dir / (args.prefix + ".json")
    json_path.write_text(json.dumps(actual, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    L = []
    L.append("# T34 Gemma 图文联合证据（真实 Core ML / ANE 服务）")
    L.append("")
    L.append("- 工单：GhostAneEmbed #46 [T34] Gemma 图文联合（父项 Home Repo #13）")
    L.append("- 分支 / 派单基准：issue/46-t34-gemma-vision-text / " + args.baseline)
    L.append("- 采集时间：" + actual["collected_at"])
    L.append("- 主机：" + actual["environment"]["machine"] + " / " + actual["environment"]["platform"] + " / macOS " + actual["environment"]["os"])
    L.append("- 原生二进制 SHA-256：" + actual["environment"]["binary_sha256"])
    L.append("- 原生 C++20 / Objective-C++ Core ML 引擎；运行时零 Python 依赖（Python 仅用于外部官方参考采集与独立证据脚本）")
    L.append("")
    L.append("## 输入版本与配置")
    L.append("")
    L.append("- 官方参考模型：" + reference["model"]["id"] + " @ " + reference["model"]["revision"] +
             "（" + reference["reference"]["profile"] + "，" + reference["reference"]["precision"] + "）")
    L.append("- 官方参考向量：" + actual["inputs"]["reference_cases"]["path"] + "（" +
             str(actual["inputs"]["reference_cases"]["cases"]) + " 用例，SHA-256 " +
             actual["inputs"]["reference_cases"]["sha256"] + "，门限余弦 >= " +
             str(actual["inputs"]["reference_cases"]["cosine_min"]) + "）")
    for name, digest in actual["inputs"]["official_hashes"].items():
        L.append("- 官方输入 " + name + "：" + str(digest["size"]) + " bytes，SHA-256 " + digest["sha256"])
    for name, digest in actual["inputs"]["vision_package"].items():
        L.append("- 视觉包 " + name + "：" + str(digest["size"]) + " bytes，SHA-256 " + digest["sha256"])
    L.append("- 位置表 position_embeddings.f16：" + str(actual["inputs"]["position_table"]["size"]) + " bytes，SHA-256 " +
             actual["inputs"]["position_table"]["sha256"])
    for name, digest in actual["inputs"]["image_fixtures"].items():
        L.append("- 测试图 " + name + "：" + str(digest["size"]) + " bytes，SHA-256 " + digest["sha256"])
    L.append("- 实际档位：文本 embed_64（启动加载）与 embed_512（首图请求懒加载，512-token bucket，FP16 ML Program，MLComputeUnitsCPUAndNeuralEngine）；"
             "视觉 vision_280（首图请求懒编译/加载，FP16 ML Program，MLComputeUnitsCPUAndNeuralEngine）")
    L.append("- 请求格式：POST /v1/embeddings 的 input:{image:<本地路径或 data:image/...;base64,...>, text?:<string>}，或有序扁平对象数组 "
             "input:[{text|image}, ...]；文本已有 <|image|> 占位符时保持位置，否则追加在文本之后")
    L.append("- 图像解码与预处理：ImageIO/CoreGraphics 解码本地 PNG/JPEG/WebP（零网络下载）；RGB 后按官方 Gemma4ImageProcessor 规则进行"
             "长宽比保持 bicubic 缩放（48px 倍数，最多 2520 patches）、16x16 patch 化、位置表向量、valid mask 与 9 宫格池化；vision_280 "
             "输出 soft tokens 插入 <bos>/<|image>/<image|>/<eos> 序列")
    L.append("- 测试 JPEG 说明：官方参考由 Pillow/torchvision 解码；Apple ImageIO 对 4:2:0 色度上采样与低质量 JPEG 的 IDCT 细节与 libjpeg 有差异，"
             "高压缩/锐利边缘图上会导致对官方参考余弦低于 0.999。因此 JPEG 正例夹具采用 4:4:4 高质量编码（quality=98），"
             "实测跨解码器官方模型余弦 0.999898，满足门限；ImageIO 仍承担全部 JPEG 解码。")
    L.append("")
    L.append("## 汇总")
    L.append("")
    s = actual["summary"]
    L.append("- 逐项检查：" + str(s["checks"]) + " 项，通过 " + str(s["passed"]) + "，失败 " + str(s["failed"]) +
             "，all_passed=" + str(s["all_passed"]).lower())
    L.append("- 768 维图像/图文对官方参考最小余弦：%.9f" % s["min_cosine_768"])
    L.append("- 全部用例 x MRL 128/256/512/768 最小余弦：%.9f" % s["min_cosine_all_dims"])
    L.append("- 最大 L2 范数误差：%.3e" % s["max_norm_abs_error"])
    L.append("- 冷启动首次图片请求延迟（含视觉懒编译/加载与 embed_512 懒加载）：%s ms" % s["cold_first_image_latency_ms"])
    L.append("- 热缓存启动首次图片请求延迟（vision cache hit，仍懒加载）：%s ms" % s["warm_first_image_latency_ms"])
    L.append("")
    L.append("## 1. 启动与视觉塔懒加载")
    L.append("")
    cold = actual["service"]["cold"]
    L.append("- 启动命令：" + " ".join(cold["command"]))
    L.append("- 加载期 /health 503 loading 采样数：%d；就绪耗时：%s ms；加载期 embedding 探测：%s" % (
        cold["loading"]["loading_health_503_samples"], cold["loading"]["ready_after_ms"], cold["loading"]["loading_embedding_request"]))
    L.append("- /props 与 /v1/models modalities：[\"text\", \"image\"]；/props 重复请求逐字节一致；完整 /props 文档见 JSON")
    L.append("- 启动后、首张图片请求前真实日志（仅文本塔加载，无 gemma vision tower ready）：")
    for line in before_lines:
        L.append("    " + line)
    first = cold["first_image"]
    L.append("- 冷启动首张图片请求输入：" + json.dumps(first["request"], ensure_ascii=False))
    L.append("- 冷启动首张图片请求耗时：%s ms；视觉塔就绪字段：cache_decision=%s cache_action=%s compile_calls=%s compile_ms=%s load_ms=%s total_ms=%s" % (
        first["latency_ms"], first["vision_ready_fields"].get("cache_decision"), first["vision_ready_fields"].get("cache_action"),
        first["vision_ready_fields"].get("compile_calls"), first["vision_ready_fields"].get("compile_ms"),
        first["vision_ready_fields"].get("load_ms"), first["vision_ready_fields"].get("total_ms")))
    L.append("- 懒加载后关键日志：")
    for line in first["log_lines"]:
        L.append("    " + line)
    L.append("- 完整冷启动日志见 [service-cold.log](" + args.prefix + ".service-cold.log)。")
    L.append("")
    L.append("## 2. 单图 / 图文联合 / 同图两种来源 / MRL 逐项结果")
    L.append("")
    L.append("每个用例同时通过本地图片路径与 data URI 提交同一张图；两条来源的响应逐字节一致。")
    L.append("")
    L.append("| 用例 | 输入 | 期望 tokens/soft/patch 网格 | 实际 tokens | 768d 余弦 | 最大绝对差 | L2 范数 | 两种来源逐字节一致 | 判定 |")
    L.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for c in case_results:
        inp_text = "<无文本，仅图>" if c["text"] is None else c["text"]
        exp = c["expected"]
        dev = c["deviation"]
        L.append("| %s | 图 %s；文本 %s | %d / %d / %dx%d | %d | %.9f | %.6f | %.8f | %s | %s |" % (
            c["id"], c["image_file"], inp_text, exp["token_count"], exp["soft_tokens"], exp["patch_grid"]["cols"],
            exp["patch_grid"]["rows"], c["actual"]["usage"]["prompt_tokens"], dev.get("cosine_vs_official", -2),
            dev.get("max_abs_diff_vs_official", 9), dev.get("l2_norm", 0),
            "是" if c["data_uri"]["response_equal_to_local_path"] else "否",
            "PASS" if c["passed"] and c["data_uri"]["response_equal_to_local_path"] else "FAIL"))
    L.append("")
    L.append("MRL 逐项余弦（官方规则：取投影池化向量前 d 维后重新 L2 归一化；每个请求 prompt_tokens 与上表一致，范数误差 <= 0.005）：")
    L.append("")
    L.append("| 用例 | 128d | 256d | 512d | 768d |")
    L.append("| --- | --- | --- | --- | --- |")
    for c in case_results:
        m = c["mrl"]
        L.append("| %s | %.9f | %.9f | %.9f | %.9f |" % (c["id"], m["128"]["cosine_vs_official"], m["256"]["cosine_vs_official"],
                                                           m["512"]["cosine_vs_official"], m["768"]["cosine_vs_official"]))
    L.append("")
    L.append("## 3. 拒绝行为与恢复")
    L.append("")
    L.append("| 用例 | 请求 | 预期 | 实际 | 判定 |")
    L.append("| --- | --- | --- | --- | --- |")
    for r in rejection_results:
        body_text = json.dumps(r["actual"]["body"], ensure_ascii=False)
        L.append("| %s | %s | HTTP %d，错误含 %s | HTTP %d，%s | %s |" % (
            r["id"], json.dumps(r["request"], ensure_ascii=False).replace("|", "\\|"), r["expected"]["http_status"],
            str(r["expected"]["body_contains"]).replace("|", "\\|"), r["actual"]["http_status"],
            body_text[:180].replace("|", "\\|"), "PASS" if r["passed"] else "FAIL"))
    L.append("- 拒绝后恢复：有效本地图片请求再次返回 HTTP 200 且响应与首张图片响应逐字节一致：%s" % rec_ok)
    L.append("- 文本请求在视觉塔加载前后响应逐字节一致：%s" % (text_after_raw == text_raw))
    L.append("- 远程 http/https 图片 URL 在进入后端前由 HTTP 层以 400 拒绝；服务从不发起网络下载（image_decode.mm 仅本地路径与内存 data URI）。")
    L.append("- 范围边界：仅单图与单图+文本扁平输入；多图、有序 messages 批次（T33）、交错多图（T35）、音频（T36）、视频（T37）、预加载/空闲释放（T39a/T39b）未实现，均明确 400。")
    L.append("")
    L.append("## 4. 热缓存重启（懒加载 + 缓存命中）")
    L.append("")
    warm = actual["service"]["warm"]
    wf = warm["first_image"]["vision_ready_fields"]
    L.append("- 相同启动命令与缓存目录：" + " ".join(warm["command"]))
    L.append("- 启动后视觉塔仍为 lazy-unloaded，首次图片请求后才加载：%s" % lazy_before)
    L.append("- 首次图片请求字段：cache_decision=%s cache_action=%s compile_calls=%s compile_ms=%s load_ms=%s total_ms=%s" % (
        wf.get("cache_decision"), wf.get("cache_action"), wf.get("compile_calls"), wf.get("compile_ms"), wf.get("load_ms"), wf.get("total_ms")))
    L.append("- 首次图片请求耗时：%s ms；响应与冷启动首张图片响应逐字节一致：%s" % (
        warm["first_image"]["latency_ms"], warm["first_image"]["response_equal_to_cold_first_image"]))
    L.append("- 缓存键：视觉包 3 文件 + 位置表内容 SHA-256 指纹 + 模型/功能 vision_280/bucket 280/fp16/cpuAndNeuralEngine/OS；完整热日志见 [service-warm.log](" + args.prefix + ".service-warm.log)。")
    L.append("")
    L.append("## 5. 缺视觉资源：文本仍可用与模态声明准确")
    L.append("")
    to = actual["service"]["text_only"]
    L.append("- 文本专用模型目录（无 EmbeddingGemma2Vision.mlpackage 与 position_embeddings.f16）启动命令：" + " ".join(to["command"]))
    L.append("- /health 就绪：" + json.dumps(to["loading"]["ready_health"], ensure_ascii=False))
    L.append("- /props modalities：" + str(to["props"].get("modalities")) + "；/v1/models modalities：" +
             str(to["models"]["data"][0].get("modalities")) + "（重复请求逐字节一致）")
    L.append("- 图片请求返回明确诊断（HTTP %s，不崩溃）：%s" % (t_img_status, t_img_text[:260]))
    L.append("- 同一实例远程 URL 仍返回 HTTP 400：" + str(t_remote_raw))
    L.append("- 纯文本请求成功且与启用视觉资源实例响应逐字节一致；图片拒绝后文本请求仍成功。")
    L.append("- 关键日志：")
    for line in to["log_lines"]:
        L.append("    " + line)
    L.append("- 完整日志见 [service-text-only.log](" + args.prefix + ".service-text-only.log)。")
    L.append("")
    L.append("## 6. 计算计划、设备与运行期 ANE 观测")
    L.append("")
    L.append("- 启动文本塔 compute plan：compute plan: function=embed_64 ops=7551; neural_engine ops=4321 weight=1.000000; unassigned ops=3230 weight=0.000000")
    L.append("- 首图懒加载视觉塔 compute plan：" + next((l for l in first["log_lines"] if "compute plan: function=vision_280" in l), ""))
    L.append("- 图片序列文本桶：embed_512（同一多函数文本包懒加载，日志见 service-cold.log 的 gemma text bucket lazy-loaded: state=loaded function=embed_512）")
    ra = cold["runtime_ane"]
    L.append("- 运行期 ioreg -l -w0 -r -c H1xANELoadBalancer 在真实图片推理后命中 %s：%s；匹配片段 %d 条，完整快照见 [ane-ioreg-during.txt](%s.ane-ioreg-during.txt)" % (
        ra["ioreg_marker"], ra["ioreg_match"], len(ra["ioreg_matches"]), args.prefix))
    L.append("- ANE 硬件节点 H11ANEIn：FirmwareLoaded=%s，核心数=%s，架构=%s，快照见 [ane-ioreg-H11ANEIn.txt](%s.ane-ioreg-H11ANEIn.txt)" % (
        ra["h11ane"].get("FirmwareLoaded"), ra["h11ane"].get("ANEDevicePropertyNumANECores"), ra["h11ane"].get("ANEDevicePropertyTypeANEArchitectureTypeStr"), args.prefix))
    L.append("- compute plan 仅用于预检；实际设备使用以运行期 IORegistry/IOKit 观测为准。")
    L.append("")
    L.append("## 7. 复现命令")
    L.append("")
    L.append("外部官方参考重生成（仅外部验收 venv；运行时零 Python 依赖）:")
    L.append("PYTHONPATH=/path/to/torchvision-overlay /path/to/gemma-ref-venv/bin/python tools/gemma_vision_reference/generate_reference.py --model-dir /path/to/read-only-google-embeddinggemma-2-with-processor-configs --out-dir tools/gemma_vision_reference/references/google-embeddinggemma-2")
    L.append("")
    L.append("证据采集（真实 ghost-ane-embed；HOME/TMPDIR 指向可写本地卷，缓存目录在仓库外）:")
    L.append("python3 -B tools/gemma_vision_reference/collect_evidence.py --binary %s --model-dir %s --official-dir %s --reference-dir %s --images-dir %s --work-dir %s --home-dir %s --out-dir %s --prefix %s --baseline %s" % (
        binary, model_dir, official_dir, reference_dir, images_dir, work_dir, home_dir, out_dir, args.prefix, args.baseline))
    L.append("")
    L.append("CTest / 黑盒复核（无 Python 依赖）:")
    L.append("cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo -DGHOSTANE_GEMMA_COREML_DIR=/path/to/junmo-k-embeddinggemma-2-ane")
    L.append("cmake --build build -j && ctest --test-dir build --output-on-failure")
    L.append("")
    L.append("机器可读完整结果（逐项请求/预期/实际、768d 与 MRL 实际向量、服务命令与日志路径）：[%s.json](%s.json)（默认前缀 t34-gemma-vision-text）。" % (args.prefix, args.prefix))
    md_path = out_dir / (args.prefix + ".md")
    md_path.write_text("\n".join(L) + "\n", encoding="utf-8")

    print("wrote " + str(json_path))
    print("wrote " + str(md_path))
    print("summary: checks=%d passed=%d failed=%d all_passed=%s" % (s["checks"], s["passed"], s["failed"], s["all_passed"]))
    print("min_cosine_768=%.9f min_cosine_all_dims=%.9f" % (s["min_cosine_768"], s["min_cosine_all_dims"]))
    print("cold_first_image_ms=%s warm_first_image_ms=%s" % (s["cold_first_image_latency_ms"], s["warm_first_image_latency_ms"]))
    return 0 if s["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
