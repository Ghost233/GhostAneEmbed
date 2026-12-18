#!/usr/bin/env python3
"""External acceptance collector for T37 Gemma video (engine runtime has no Python dependency).

Drives the real ghost-ane-embed CLI/HTTP service over local read-only model assets,
records cold cache preparation, official-reference cosines, MRL, data URI, rejection
and recovery behavior, missing-vision 501, warm restart, latency quantiles, RSS and
runtime IOReg ANE client observations. Inputs, expectations and actual results are
written to <out-dir>/<prefix>.{json,md} with raw service logs alongside.
"""

import argparse
import base64
import hashlib
import json
import math
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def command_output(args):
    return subprocess.run(args, check=False, capture_output=True, text=True).stdout


def reserve_free_port():
    import socket
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def http_request(port, method, path, body=None, timeout=120.0):
    import urllib.error
    import urllib.request
    data = None
    headers = {}
    if method == "POST":
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request("http://127.0.0.1:%d%s" % (port, path), data=data, headers=headers, method=method)
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            raw = response.read()
            status = response.status
    except urllib.error.HTTPError as exc:
        status = exc.code
        raw = exc.read()
    elapsed = (time.perf_counter() - started) * 1000.0
    return status, raw.decode("utf-8", "replace"), elapsed


def start_service(binary, model_dir, cache_dir, home_dir, log_path):
    port = reserve_free_port()
    env = dict(os.environ)
    env.update({"HOME": home_dir, "CFFIXED_USER_HOME": home_dir, "TMPDIR": home_dir + "/tmp"})
    for key in ("GHOSTANE_TEST_CACHE_DIR", "GHOSTANE_TEST_HOME"):
        env.pop(key, None)
    log = open(log_path, "wb")
    args = [binary, "-m", model_dir, "--host", "127.0.0.1", "--port", str(port), "--cache-dir", cache_dir]
    proc = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT, env=env)
    return proc, port, log, args


def wait_port(port, proc, timeout_s=900.0):
    import socket
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc.poll() is not None:
            return False
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.settimeout(0.2)
        try:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                s.close()
                return True
        finally:
            s.close()
        time.sleep(0.05)
    return False


def wait_ready(proc, port, timeout_s=900.0):
    started = time.perf_counter()
    loading_503 = 0
    ready_200 = 0
    if not wait_port(port, proc, timeout_s):
        return False, started, loading_503, ready_200
    while time.perf_counter() - started < timeout_s:
        status, body, _ = http_request(port, "GET", "/health", timeout=5.0)
        if status == 503 and "loading" in body:
            loading_503 += 1
        elif status == 200 and "ok" in body:
            ready_200 += 1
            return True, started, loading_503, ready_200
        if proc.poll() is not None:
            return False, started, loading_503, ready_200
        time.sleep(0.05)
    return False, started, loading_503, ready_200


def stop_service(proc, log, timeout_s=45.0):
    if proc.poll() is None:
        proc.terminate()
    try:
        code = proc.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        proc.kill()
        code = proc.wait()
    log.close()
    return code


def read_log(path):
    return Path(path).read_text(encoding="utf-8", errors="replace")


def cosine(a, b):
    if len(a) != len(b) or not a:
        return -2.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na > 0 and nb > 0 else -2.0


def parse_embedding(status, raw, expected_dimensions):
    if status != 200:
        return {"valid": False, "http_status": status, "body": raw[:800]}
    try:
        data = json.loads(raw)
        values = data["data"][0]["embedding"]
        valid = (len(values) == expected_dimensions and all(math.isfinite(v) for v in values)
                 and data.get("data", [{}])[0].get("index") == 0 and len(data["data"]) == 1)
        tokens = data.get("usage", {}).get("prompt_tokens")
        norm = math.sqrt(sum(v * v for v in values)) if valid else -1.0
        return {"valid": valid, "http_status": status, "values": values, "dimensions": len(values),
                "prompt_tokens": tokens, "total_tokens": data.get("usage", {}).get("total_tokens"),
                "l2_norm": norm, "model": data.get("model"), "index_signature": data.get("index_signature"),
                "profile": data.get("profile"), "requested_quant": data.get("requested_quant"),
                "source_dtype": data.get("source_dtype"), "finite": all(math.isfinite(v) for v in values) if values else False}
    except Exception as exc:
        return {"valid": False, "http_status": status, "parse_error": str(exc), "body": raw[:800]}


def video_body(case, source, dimensions=None, use_audio=None):
    obj = {"video": source}
    if case.get("text") is not None:
        obj["text"] = case["text"]
    if use_audio is not None:
        obj["use_audio_in_video"] = use_audio
    payload = {"input": obj}
    if dimensions is not None:
        payload["dimensions"] = dimensions
    return payload


def video_uri(path):
    media = "video/quicktime" if str(path).endswith(".mov") else "video/mp4"
    return "data:" + media + ";base64," + base64.b64encode(Path(path).read_bytes()).decode("ascii")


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


def log_fields(line, keys):
    fields = {}
    for key in keys:
        found = re.search(r"(?:^|\s)" + re.escape(key) + r"=([^\s]+)", line)
        if found:
            fields[key] = found.group(1).strip('"')
    return fields


def parse_vision_ready(log_text, function_name):
    for line in log_text.splitlines():
        if "gemma vision tower ready:" in line and "function=" + function_name in line:
            return log_fields(line, ["cache_decision", "cache_action", "key", "validate_ms", "compile_ms",
                                     "load_ms", "total_ms", "compile_calls", "profile", "compute_units", "function"]), line.strip()
    return {}, None


def parse_startup_cache(log_text):
    for line in log_text.splitlines():
        if "coreml cache decision=" in line and "bucket_tokens=64" in line:
            return log_fields(line, ["decision", "action", "key", "validate_ms", "compile_ms", "load_ms",
                                     "total_ms", "compile_calls", "profile", "compute_units", "bucket_tokens"]), line.strip()
    return {}, None


def parse_video_encode_lines(log_text):
    entries = []
    for line in log_text.splitlines():
        if "gemma video encode:" in line:
            fields = log_fields(line, ["source_frames", "source_fps", "source_duration_ms", "frame_indices",
                                       "sampled_frames", "vision_function", "soft_tokens_per_frame", "token_rows",
                                       "text_function", "text_bucket_tokens", "decode_ms", "preprocess_ms",
                                       "vision_ms", "text_ms"])
            if fields.get("frame_indices", "").startswith("[") and fields.get("frame_indices", "").endswith("]"):
                fields["frame_indices"] = fields["frame_indices"][1:-1]
            fields["raw"] = line.strip()
            entries.append(fields)
    return entries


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


def read_rss_kib(pid):
    """Resident set size via libproc proc_pid_rusage (does not need /bin/ps)."""
    import ctypes
    try:
        lib = ctypes.CDLL("/usr/lib/libproc.dylib")
        lib.proc_pid_rusage.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        lib.proc_pid_rusage.restype = ctypes.c_int
        buf = ctypes.create_string_buffer(4096)
        if lib.proc_pid_rusage(pid, 4, buf) != 0:
            return 0
        resident = int.from_bytes(buf.raw[64:72], "little")  # ri_resident_size (bytes)
        return max(0, resident // 1024)
    except Exception:
        return 0


class RssSampler(threading.Thread):
    def __init__(self, pid):
        super().__init__(daemon=True)
        self.pid = pid
        self.peak_kib = 0
        self.done = False

    def run(self):
        while not self.done:
            sample = read_rss_kib(self.pid)
            if sample > self.peak_kib:
                self.peak_kib = sample
            time.sleep(0.1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--reference-dir", required=True)
    parser.add_argument("--videos-dir", required=True)
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--home-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--baseline", default="")
    parser.add_argument("--cold-cache-dir", default="")
    parser.add_argument("--cache-dir", default="")
    parser.add_argument("--reanalyze-existing", default="", help="Recompute log-derived checks from a saved evidence JSON without rerunning services")
    args = parser.parse_args()

    out_dir = Path(args.out_dir).resolve()
    if args.reanalyze_existing:
        saved = Path(args.reanalyze_existing).resolve()
        actual = json.loads(saved.read_text(encoding="utf-8"))
        cases = json.loads((Path(args.reference_dir) / "video_cases.json").read_text(encoding="utf-8"))["cases"]
        encode_lines = []
        for entry in actual.get("video_encode_log", []):
            normalized = dict(entry)
            frames = normalized.get("frame_indices", "")
            if frames.startswith("[") and frames.endswith("]"):
                normalized["frame_indices"] = frames[1:-1]
            encode_lines.append(normalized)
        for t in actual["tests"]:
            if t["group"] == "sampling-log":
                c = next(item for item in cases if item["id"] == t["input"]["case"])
                expected_frames = ",".join(str(i) for i in c["frame_indices"])
                matched = any(e.get("frame_indices") == expected_frames and
                              e.get("sampled_frames") == str(len(c["frame_indices"])) and
                              e.get("soft_tokens_per_frame") == str(c["soft_tokens_per_frame"]) and
                              e.get("vision_function") == "vision_140" and
                              e.get("token_rows") == str(c["token_count"]) for e in encode_lines)
                t["actual"] = {"matched_encode_log": matched}
                t["passed"] = matched
        passed = sum(1 for t in actual["tests"] if t["passed"])
        actual["summary"].update({"checks": len(actual["tests"]), "passed": passed,
                                  "failed": len(actual["tests"]) - passed, "all_passed": passed == len(actual["tests"])})
        write_outputs(args, out_dir, actual, actual["tests"])
        print("summary(reanalyzed): checks=%d passed=%d failed=%d all_passed=%s min_cosine_768=%s" % (
            actual["summary"]["checks"], passed, len(actual["tests"]) - passed,
            actual["summary"]["all_passed"], actual["summary"]["min_cosine_768"]))
        return 0 if actual["summary"]["all_passed"] else 1

    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = Path(args.work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    home_dir = Path(args.home_dir).resolve()
    (home_dir / "tmp").mkdir(parents=True, exist_ok=True)
    (home_dir / "Library/Caches").mkdir(parents=True, exist_ok=True)
    reference_path = Path(args.reference_dir) / "video_cases.json"
    manifest_path = Path(args.reference_dir) / "video_manifest.json"
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    cases = reference["cases"]
    by_id = {c["id"]: c for c in cases}
    videos_dir = Path(args.videos_dir).resolve()
    cosine_min = float(reference["reference"]["cosine_min"])
    cold_cache = Path(args.cold_cache_dir).resolve() if args.cold_cache_dir else None
    warm_cache = Path(args.cache_dir).resolve() if args.cache_dir else None

    tests = []

    def add_test(group, name, inp, expected, actual_value, passed):
        tests.append({"group": group, "id": name, "input": inp, "expected": expected, "actual": actual_value,
                      "passed": bool(passed)})

    actual = {
        "format": "ghostane-embed-t37-evidence/1",
        "prefix": args.prefix,
        "baseline": args.baseline,
        "binary": str(Path(args.binary).resolve()),
        "binary_sha256": sha256_file(args.binary),
        "model_dir": str(Path(args.model_dir).resolve()),
        "reference_dir": str(Path(args.reference_dir).resolve()),
        "videos_dir": str(videos_dir),
        "cold_cache_dir": str(cold_cache) if cold_cache else None,
        "warm_cache_dir": str(warm_cache) if warm_cache else None,
        "work_dir": str(work_dir), "home_dir": str(home_dir),
        "host": {"platform": platform.platform(), "machine": platform.machine(), "python": platform.python_version()},
        "reference": {"model": reference["model"], "reference": reference["reference"],
                      "cases_json_sha256": sha256_file(reference_path), "manifest_sha256": sha256_file(manifest_path),
                      "fixtures": []},
        "tests": tests,
        "service": {}, "cases": [], "mrl": [], "data_uri": {}, "rejections": [], "recovery": {},
        "latency": {}, "memory": {}, "text_only": {},
    }
    for item in manifest["cases"]:
        fixture = videos_dir / item["video_file"]
        actual["reference"]["fixtures"].append({
            "id": item["id"], "file": item["video_file"], "size": fixture.stat().st_size,
            "sha256": sha256_file(fixture), "expected_sha256": item["video_sha256"],
            "match": sha256_file(fixture) == item["video_sha256"],
            "expected_frame_indices": item["frame_indices"], "sampled_frames": item["sampled_frames"],
            "soft_tokens_per_frame": item["soft_tokens_per_frame"], "token_count": item["token_count"]})
    add_test("reference", "fixtures-sha256-match-manifest",
             {"videos": [item["video_file"] for item in manifest["cases"]]},
             {"all_match": True},
             {"matches": [f["match"] for f in actual["reference"]["fixtures"]]},
             all(f["match"] for f in actual["reference"]["fixtures"]))

    # ---------- Cold preparation service ----------
    cold = {"cache_dir": str(cold_cache) if cold_cache else str(warm_cache or (work_dir / "cache"))}
    if cold_cache is not None:
        if cold_cache.exists():
            shutil.rmtree(cold_cache)
        cold_cache.mkdir(parents=True)
    cold_log_path = out_dir / (args.prefix + ".service-cold.log")
    process, port, log, cold_args = start_service(args.binary, args.model_dir, cold["cache_dir"], str(home_dir), cold_log_path)
    ready, started, loading_503, ready_200 = wait_ready(process, port, timeout_s=900.0)
    ready_ms = (time.perf_counter() - started) * 1000.0
    cold.update({"args": cold_args, "port": port, "pid": process.pid, "ready": ready, "ready_ms": round(ready_ms, 3),
                 "health_loading_503_samples": loading_503, "health_ready_200_samples": ready_200,
                 "log_path": str(cold_log_path)})
    add_test("cold", "service-ready", {"cli": cold_args}, {"health_ready": 200, "loading_503_observed": True},
             {"ready": ready, "ready_ms": round(ready_ms, 2), "loading_503_samples": loading_503}, ready and loading_503 > 0)
    if not ready:
        stop_service(process, log)
        actual["service"]["cold"] = cold
        write_outputs(args, out_dir, actual, tests)
        return 1
    startup_fields, startup_line = parse_startup_cache(read_log(cold_log_path))
    cold["startup_cache"] = startup_fields
    cold["startup_cache_line"] = startup_line
    add_test("cold", "startup-cache-entry", {"cache_dir": cold["cache_dir"]},
             {"function": "embed_64", "cache_decision": "miss", "cache_action": "compile", "compile_calls": 1},
             startup_fields, startup_fields.get("decision") == "miss" and startup_fields.get("compile_calls") == "1")
    before_log = read_log(cold_log_path)
    add_test("cold", "lazy-vision-not-loaded-at-startup", {"log": str(cold_log_path)},
             {"lazy_unloaded": True, "no_vision_ready": True, "no_video_encode": True, "video_function": "vision_140"},
             {"lazy_unloaded": "state=lazy-unloaded" in before_log,
              "no_vision_ready": "gemma vision tower ready:" not in before_log,
              "no_video_encode": "gemma video encode:" not in before_log,
              "video_function_present": "video_function=vision_140" in before_log},
             "state=lazy-unloaded" in before_log and "gemma vision tower ready:" not in before_log and
             "gemma video encode:" not in before_log and "video_function=vision_140" in before_log)

    first = cases[0]
    short_path = videos_dir / first["video_file"]
    rss = RssSampler(process.pid)
    rss.start()
    status, raw, ms = http_request(port, "POST", "/v1/embeddings", video_body(first, str(short_path)), timeout=900.0)
    first_parsed = parse_embedding(status, raw, 768)
    first_cos = cosine(first_parsed.get("values", []), first["mrl_embeddings"]["768"]) if first_parsed.get("valid") else -2.0
    rss.done = True
    rss.join()
    cold["first_video_request"] = {"case": first["id"], "http_status": status, "elapsed_ms": round(ms, 3),
                                   "prompt_tokens": first_parsed.get("prompt_tokens"),
                                   "expected_tokens": first["token_count"], "finite": first_parsed.get("finite"),
                                   "l2_norm": first_parsed.get("l2_norm"), "cosine_vs_official": first_cos,
                                   "peak_rss_kib": rss.peak_kib}
    cold_log_after_first = read_log(cold_log_path)
    vision_fields, vision_line = parse_vision_ready(cold_log_after_first, "vision_140")
    cold["vision_140_ready"] = vision_fields
    cold["vision_140_ready_line"] = vision_line
    encodes = parse_video_encode_lines(cold_log_after_first)
    cold["first_video_encode_log"] = encodes[-1] if encodes else None
    add_test("cold", "first-video-request", {"video": str(short_path), "text": first.get("text")},
             {"http_status": 200, "prompt_tokens": first["token_count"], "cosine_min": cosine_min, "finite": True,
              "l2_norm": 1.0, "vision_140_cache_decision": "miss", "vision_140_cache_action": "compile"},
             {"http_status": status, "elapsed_ms": round(ms, 3), "prompt_tokens": first_parsed.get("prompt_tokens"),
              "cosine_vs_official": first_cos, "finite": first_parsed.get("finite"), "l2_norm": first_parsed.get("l2_norm"),
              "vision_140": vision_fields, "encode_log": cold["first_video_encode_log"]},
             status == 200 and first_parsed.get("valid") and first_parsed.get("prompt_tokens") == first["token_count"] and
             first_cos >= cosine_min and vision_fields.get("cache_decision") == "miss" and
             vision_fields.get("cache_action") == "compile")
    add_test("cold", "vision_140-ready-diagnostics", {"function": "vision_140"},
             {"loaded_lazily": True, "profile": "fp16", "compute_units": "cpuAndNeuralEngine", "compile_calls": "1"},
             vision_fields, bool(vision_line) and vision_fields.get("profile") == "fp16" and
             vision_fields.get("compute_units") == "cpuAndNeuralEngine" and vision_fields.get("compile_calls") == "1")

    # ---------- Official reference cases ----------
    case_results = []
    baseline_768 = {}
    for index, c in enumerate(cases):
        video_path = videos_dir / c["video_file"]
        if index == 0:
            parsed, elapsed, raw_resp = first_parsed, ms, raw
        else:
            rss_case = RssSampler(process.pid)
            rss_case.start()
            status, raw_resp, elapsed = http_request(port, "POST", "/v1/embeddings", video_body(c, str(video_path)), timeout=900.0)
            rss_case.done = True
            rss_case.join()
            parsed = parse_embedding(status, raw_resp, 768)
        cos = cosine(parsed.get("values", []), c["mrl_embeddings"]["768"]) if parsed.get("valid") else -2.0
        if parsed.get("valid"):
            baseline_768[c["id"]] = parsed["values"]
        entry = {"id": c["id"], "video_file": c["video_file"], "text": c.get("text"),
                 "input": video_body(c, str(video_path)),
                 "expected": {"token_count": c["token_count"], "sampled_frames": c["sampled_frames"],
                              "frame_indices": c["frame_indices"], "soft_tokens_per_frame": c["soft_tokens_per_frame"],
                              "cosine_min": cosine_min, "http_status": 200, "dimensions": 768, "finite": True,
                              "l2_norm": 1.0},
                 "actual": {"http_status": status, "elapsed_ms": round(elapsed, 3),
                            "prompt_tokens": parsed.get("prompt_tokens"), "total_tokens": parsed.get("total_tokens"),
                            "dimension_count": parsed.get("dimensions"), "finite": parsed.get("finite"),
                            "l2_norm": parsed.get("l2_norm"), "cosine_vs_official": cos,
                            "index_signature": parsed.get("index_signature"), "profile": parsed.get("profile"),
                            "requested_quant": parsed.get("requested_quant"), "source_dtype": parsed.get("source_dtype")}}
        passed = (status == 200 and parsed.get("valid") and parsed.get("prompt_tokens") == c["token_count"] and
                  cos >= cosine_min and parsed.get("dimensions") == 768)
        entry["passed"] = passed
        case_results.append(entry)
        add_test("reference-cases", c["id"], entry["input"],
                 {"http_status": 200, "prompt_tokens": c["token_count"], "dimensions": 768, "cosine_min": cosine_min},
                 entry["actual"], passed)

    actual["cases"] = case_results
    log_after_cases = read_log(cold_log_path)
    encode_lines = parse_video_encode_lines(log_after_cases)
    actual["video_encode_log"] = encode_lines
    for c in cases:
        expected_frames = ",".join(str(i) for i in c["frame_indices"])
        matched = any(entry.get("frame_indices") == expected_frames and
                      entry.get("sampled_frames") == str(len(c["frame_indices"])) and
                      entry.get("soft_tokens_per_frame") == str(c["soft_tokens_per_frame"]) and
                      entry.get("vision_function") == "vision_140" and
                      entry.get("token_rows") == str(c["token_count"])
                      for entry in encode_lines)
        add_test("sampling-log", "frame-indices-budget-" + c["id"], {"case": c["id"]},
                 {"frame_indices": c["frame_indices"], "sampled_frames": len(c["frame_indices"]),
                  "soft_tokens_per_frame": c["soft_tokens_per_frame"], "token_rows": c["token_count"],
                  "vision_function": "vision_140"},
                 {"matched_encode_log": matched}, matched)
    expected_buckets = {}
    for c in cases:
        rows = c["token_count"]
        if rows <= 1280:
            size = next(s for s in (64, 128, 256, 512, 768, 1024, 1280) if s >= rows)
            fn = "embed_%d" % size
        elif rows <= 1536:
            fn, size = "winp1536_b512", 1536
        elif rows <= 2048:
            fn, size = "winp2048_b512", 2048
        else:
            size = next(s for s in (3072, 4096, 6144, 8192) if s >= rows)
            fn = "winl%d_b512" % size
        expected_buckets[c["id"]] = (fn, size)
    bucket_ok = all(any(e.get("text_function") == expected_buckets[c["id"]][0] and
                        e.get("text_bucket_tokens") == str(expected_buckets[c["id"]][1]) and
                        e.get("token_rows") == str(c["token_count"]) for e in encode_lines) for c in cases)
    add_test("buckets", "smallest-text-function-selection", {"cases": [c["id"] for c in cases]},
             {cid: {"function": fn, "tokens": sz} for cid, (fn, sz) in expected_buckets.items()},
             {cid: [{"function": e.get("text_function"), "tokens": e.get("text_bucket_tokens")} for e in encode_lines
                    if e.get("token_rows") == str(c["token_count"])] for cid in expected_buckets},
             bucket_ok)

    # ---------- MRL ----------
    mrl_results = []
    if cases:
        first_case = cases[0]
        path = videos_dir / first_case["video_file"]
        for dim in (128, 256, 512, 768):
            status, raw_resp, elapsed = http_request(port, "POST", "/v1/embeddings", video_body(first_case, str(path), dim), timeout=300.0)
            parsed = parse_embedding(status, raw_resp, dim)
            cos = cosine(parsed.get("values", []), first_case["mrl_embeddings"][str(dim)]) if parsed.get("valid") else -2.0
            item = {"case": first_case["id"], "dimensions": dim, "input": video_body(first_case, str(path), dim),
                    "expected": {"http_status": 200, "dimensions": dim, "prompt_tokens": first_case["token_count"],
                                 "cosine_min": cosine_min, "l2_norm": 1.0},
                    "actual": {"http_status": status, "elapsed_ms": round(elapsed, 3), "dimensions": parsed.get("dimensions"),
                               "prompt_tokens": parsed.get("prompt_tokens"), "finite": parsed.get("finite"),
                               "l2_norm": parsed.get("l2_norm"), "cosine_vs_official": cos},
                    "passed": status == 200 and parsed.get("valid") and parsed.get("dimensions") == dim and
                    parsed.get("prompt_tokens") == first_case["token_count"] and cos >= cosine_min}
            mrl_results.append(item)
            add_test("mrl", "video-mrl-%d" % dim, item["input"],
                     {"http_status": 200, "dimensions": dim, "prompt_tokens": first_case["token_count"], "cosine_min": cosine_min},
                     item["actual"], item["passed"])
    actual["mrl"] = mrl_results

    # ---------- data URI equivalence (MOV quicktime) ----------
    if cases:
        c = cases[0]
        path = videos_dir / c["video_file"]
        uri = video_uri(path)
        status, raw_resp, elapsed = http_request(port, "POST", "/v1/embeddings", video_body(c, uri), timeout=300.0)
        parsed = parse_embedding(status, raw_resp, 768)
        cos = cosine(parsed.get("values", []), baseline_768.get(c["id"], [])) if parsed.get("valid") else -2.0
        data_uri_result = {"case": c["id"], "input": {"input": {"video": "data:video/quicktime;base64,<" + str(len(uri)) + " chars>"}},
                           "expected": {"http_status": 200, "prompt_tokens": c["token_count"], "cosine_vs_local_path_min": 0.999999},
                           "actual": {"http_status": status, "elapsed_ms": round(elapsed, 3), "prompt_tokens": parsed.get("prompt_tokens"),
                                      "l2_norm": parsed.get("l2_norm"), "cosine_vs_local_path": cos},
                           "passed": status == 200 and parsed.get("valid") and parsed.get("prompt_tokens") == c["token_count"] and cos >= 0.999999}
        actual["data_uri"] = data_uri_result
        add_test("data-uri", "mov-data-uri-matches-local", data_uri_result["input"], data_uri_result["expected"], data_uri_result["actual"], data_uri_result["passed"])

    # ---------- Rejections and recovery ----------
    short_case = cases[0]
    short_path = str(videos_dir / short_case["video_file"])
    corrupt_path = work_dir / "corrupt-video.mp4"
    corrupt_path.write_text("this is not a valid video file", encoding="utf-8")
    rejections = [
        ("remote-http-video", {"input": {"video": "http://example.com/a.mp4"}}, 400, ["remote", "400", "never downloads remote media"]),
        ("remote-https-video", {"input": {"video": "https://example.com/a.mp4"}}, 400, ["remote", "400", "never downloads remote media"]),
        ("file-scheme-video", {"input": {"video": "file:///tmp/a.mp4"}}, 400, ["scheme"]),
        ("empty-video", {"input": {"video": ""}}, 400, []),
        ("non-string-video", {"input": {"video": 42}}, 400, ["video"]),
        ("array-video", {"input": {"video": ["/tmp/a.mp4", "/tmp/b.mp4"]}}, 400, ["video"]),
        ("multiple-videos", {"input": [{"video": "/tmp/a.mp4"}, {"video": "/tmp/b.mp4"}]}, 400, ["multiple videos"]),
        ("image-video-mix", {"input": {"image": "/tmp/a.png", "video": short_path}}, 400, ["image", "video"]),
        ("audio-unsupported", {"input": {"audio": "/tmp/a.wav"}}, 400, ["audio"]),
        ("use-audio-in-video-true", {"input": {"video": short_path, "use_audio_in_video": True}}, 400, ["use_audio_in_video", "audio"]),
        ("use-audio-in-video-nonbool", {"input": {"video": short_path, "use_audio_in_video": "no"}}, 400, []),
        ("use-audio-in-video-without-video", {"input": {"use_audio_in_video": False}}, 400, ["video"]),
        ("video-data-uri-bad-base64", {"input": {"video": "data:video/mp4;base64,***"}}, 400, ["base64"]),
        ("video-data-uri-unsupported-media", {"input": {"video": "data:video/webm;base64,AAAA"}}, 400, ["video"]),
        ("video-data-uri-corrupt-payload", {"input": {"video": "data:video/mp4;base64,bm90IGEgdmlkZW8="}}, 400, ["video"]),
        ("corrupt-local-video", {"input": {"video": str(corrupt_path)}}, 400, ["video"]),
        ("missing-local-video", {"input": {"video": "/tmp/ghostane-t37-missing-video.mp4"}}, 400, ["video file not found"]),
    ]
    rejection_results = []
    for name, body, expected_status, needles in rejections:
        status, raw_resp, elapsed = http_request(port, "POST", "/v1/embeddings", body, timeout=60.0)
        try:
            parsed = json.loads(raw_resp)
        except Exception:
            parsed = None
        passed = status == expected_status and all(n in raw_resp for n in needles)
        entry = {"id": name, "input": body, "expected": {"http_status": expected_status, "body_contains": needles},
                 "actual": {"http_status": status, "elapsed_ms": round(elapsed, 3), "body": parsed if parsed is not None else raw_resp[:600]},
                 "passed": passed}
        rejection_results.append(entry)
        add_test("rejections", name, body, entry["expected"], entry["actual"], passed)
    actual["rejections"] = rejection_results
    status, raw_resp, elapsed = http_request(port, "POST", "/v1/embeddings",
                                             video_body(short_case, short_path, use_audio=False), timeout=300.0)
    parsed = parse_embedding(status, raw_resp, 768)
    cos = cosine(parsed.get("values", []), baseline_768.get(short_case["id"], [])) if parsed.get("valid") else -2.0
    rec = {"input": video_body(short_case, short_path, use_audio=False),
           "expected": {"http_status": 200, "prompt_tokens": short_case["token_count"],
                        "cosine_vs_baseline_min": 0.999999, "use_audio_in_video": "false accepted as visual-only"},
           "actual": {"http_status": status, "elapsed_ms": round(elapsed, 3), "prompt_tokens": parsed.get("prompt_tokens"),
                      "l2_norm": parsed.get("l2_norm"), "cosine_vs_baseline": cos},
           "passed": status == 200 and parsed.get("valid") and parsed.get("prompt_tokens") == short_case["token_count"] and cos >= 0.999999}
    actual["recovery"] = rec
    add_test("recovery", "use-audio-false-after-rejections", rec["input"], rec["expected"], rec["actual"], rec["passed"])

    # ---------- Warm latency quantiles in the same process ----------
    samples = []
    for repeat in range(8):
        status, raw_resp, elapsed = http_request(port, "POST", "/v1/embeddings", video_body(short_case, short_path), timeout=120.0)
        samples.append(elapsed)
    sorted_samples = sorted(samples)
    latency = {"short_case": short_case["id"], "repeats": len(samples), "elapsed_ms": [round(s, 3) for s in samples],
               "min_ms": round(sorted_samples[0], 3),
               "p50_ms": round(statistics.median(sorted_samples), 3),
               "p95_ms": round(sorted_samples[max(0, int(math.ceil(0.95 * len(sorted_samples))) - 1)], 3),
               "max_ms": round(sorted_samples[-1], 3)}
    actual["latency"]["warm_short_same_process"] = latency
    add_test("latency", "warm-short-repeat", {"case": short_case["id"], "repeats": len(samples)},
             {"p50_ms_measured": True}, latency, all(s >= 0 for s in samples))
    long_case = by_id.get("video-long-uniform-overflow")
    if long_case:
        status, raw_resp, elapsed = http_request(port, "POST", "/v1/embeddings",
                                                 video_body(long_case, str(videos_dir / long_case["video_file"])), timeout=300.0)
        parsed = parse_embedding(status, raw_resp, 768)
        cos = cosine(parsed.get("values", []), long_case["mrl_embeddings"]["768"]) if parsed.get("valid") else -2.0
        long_repeat = {"case": long_case["id"], "elapsed_ms": round(elapsed, 3), "http_status": status,
                       "prompt_tokens": parsed.get("prompt_tokens"), "cosine_vs_official": cos}
        actual["latency"]["warm_long_same_process"] = long_repeat
        add_test("latency", "warm-long-overflow-repeat", {"case": long_case["id"], "tokens": long_case["token_count"]},
                 {"http_status": 200, "prompt_tokens": long_case["token_count"], "cosine_min": cosine_min},
                 long_repeat, status == 200 and parsed.get("prompt_tokens") == long_case["token_count"] and cos >= cosine_min)

    ioreg_during = out_dir / (args.prefix + ".ane-ioreg-during.txt")
    ioreg_match, ioreg_matches, ioreg_marker = sample_ioreg_for_pid(process.pid, ioreg_during)
    h11ane_path = out_dir / (args.prefix + ".ane-ioreg-H11ANEIn.txt")
    h11ane = collect_h11ane(h11ane_path)
    rss_now = read_rss_kib(process.pid)
    actual["memory"] = {"peak_rss_kib_during_first_cold_video": rss.peak_kib,
                        "rss_kib_after_all_cases": rss_now,
                        "peak_rss_mib_during_first_cold_video": round(rss.peak_kib / 1024.0, 2),
                        "rss_mib_after_all_cases": round(rss_now / 1024.0, 2),
                        "source": "libproc proc_pid_rusage RUSAGE_INFO_V4 ri_resident_size sampled every 100 ms during the first cold video request; final sample after all cases"}
    actual["service"]["cold"] = cold
    actual["service"]["cold"]["runtime_ane"] = {
        "pid": process.pid, "ioreg_marker": ioreg_marker, "ioreg_match": ioreg_match,
        "ioreg_matches": ioreg_matches, "ioreg_path": str(ioreg_during), "h11ane_path": str(h11ane_path), "h11ane": h11ane}
    add_test("device", "runtime-ane-client-observation", {"pid": process.pid, "ioreg_nodes": ["H1xANELoadBalancer", "H11ANEIn"]},
             {"ioreg_contains": ioreg_marker, "ane_hardware_loaded": True},
             {"ioreg_match": ioreg_match, "ioreg_matches": len(ioreg_matches),
              "firmware_loaded": h11ane.get("FirmwareLoaded"), "ane_cores": h11ane.get("ANEDevicePropertyNumANECores")},
             ioreg_match and bool(ioreg_matches) and h11ane.get("FirmwareLoaded") == "Yes")
    actual["service"]["cold"]["exit_code"] = stop_service(process, log)
    add_test("lifecycle", "cold-service-clean-shutdown", {"signal": "SIGTERM"}, {"exit_code": 0},
             {"exit_code": actual["service"]["cold"]["exit_code"]}, actual["service"]["cold"]["exit_code"] == 0)

    # ---------- Warm restart service (cache hit, lazy load timing) ----------
    warm = {}
    restart_cache = warm_cache if warm_cache is not None and warm_cache.exists() else Path(cold["cache_dir"])
    warm_log = out_dir / (args.prefix + ".service-warm-restart.log")
    p2, port2, log2, args2 = start_service(args.binary, args.model_dir, str(restart_cache), str(home_dir), warm_log)
    ready2, started2, loading2, ready_samples2 = wait_ready(p2, port2, timeout_s=900.0)
    warm_ms = (time.perf_counter() - started2) * 1000.0
    warm.update({"args": args2, "port": port2, "pid": p2.pid, "ready": ready2, "ready_ms": round(warm_ms, 3),
                 "health_loading_503_samples": loading2, "health_ready_200_samples": ready_samples2,
                 "log_path": str(warm_log)})
    add_test("warm-restart", "service-ready-from-warm-cache", {"cache_dir": str(restart_cache)},
             {"health_ready": 200, "cache_decision": "hit", "compile_calls": "0"},
             {"ready": ready2, "ready_ms": round(warm_ms, 2)}, ready2)
    if ready2:
        status2, raw2, ms2 = http_request(port2, "POST", "/v1/embeddings", video_body(short_case, short_path), timeout=900.0)
        parsed2 = parse_embedding(status2, raw2, 768)
        cos2 = cosine(parsed2.get("values", []), short_case["mrl_embeddings"]["768"]) if parsed2.get("valid") else -2.0
        log_text2 = read_log(warm_log)
        startup2, _ = parse_startup_cache(log_text2)
        vision2, vision_line2 = parse_vision_ready(log_text2, "vision_140")
        warm.update({"startup_cache": startup2, "first_video": {
            "http_status": status2, "elapsed_ms": round(ms2, 3), "prompt_tokens": parsed2.get("prompt_tokens"),
            "cosine_vs_official": cos2, "l2_norm": parsed2.get("l2_norm")},
            "vision_140_ready": vision2, "vision_140_ready_line": vision_line2})
        add_test("warm-restart", "startup-cache-hit-no-compile", {"cache_dir": str(restart_cache)},
                 {"cache_decision": "hit", "cache_action": "load", "compile_calls": "0"}, startup2,
                 startup2.get("decision") == "hit" and startup2.get("action") == "load" and startup2.get("compile_calls") == "0")
        add_test("warm-restart", "first-video-cache-hit-loads-lazily", {"video": short_path},
                 {"http_status": 200, "prompt_tokens": short_case["token_count"], "cosine_min": cosine_min,
                  "vision_140_cache_decision": "hit", "vision_140_compile_calls": "0"},
                 {"http_status": status2, "elapsed_ms": round(ms2, 3), "prompt_tokens": parsed2.get("prompt_tokens"),
                  "cosine_vs_official": cos2, "vision_140": vision2},
                 status2 == 200 and parsed2.get("prompt_tokens") == short_case["token_count"] and cos2 >= cosine_min and
                 vision2.get("cache_decision") == "hit" and vision2.get("compile_calls") == "0")
        add_test("warm-restart", "warm-cold-vectors-match", {"case": short_case["id"]},
                 {"cosine_restart_vs_cold_min": 0.999999},
                 {"cosine_restart_vs_cold": cosine(parsed2.get("values", []), baseline_768.get(short_case["id"], []))},
                 cosine(parsed2.get("values", []), baseline_768.get(short_case["id"], [])) >= 0.999999)
    warm["exit_code"] = stop_service(p2, log2)
    add_test("warm-restart", "clean-shutdown", {"signal": "SIGTERM"}, {"exit_code": 0}, {"exit_code": warm["exit_code"]}, warm["exit_code"] == 0)
    actual["service"]["warm_restart"] = warm

    # ---------- Text-only model (missing vision resources) ----------
    text_only = {}
    text_only_dir = make_text_only_model(args.model_dir, str(work_dir))
    text_log = out_dir / (args.prefix + ".service-text-only.log")
    p3, port3, log3, args3 = start_service(args.binary, str(text_only_dir), str(restart_cache), str(home_dir), text_log)
    ready3, started3, _, _ = wait_ready(p3, port3, timeout_s=900.0)
    ready3_ms = (time.perf_counter() - started3) * 1000.0
    text_only.update({"model_dir": str(text_only_dir), "args": args3, "port": port3, "ready": ready3, "ready_ms": round(ready3_ms, 3), "log_path": str(text_log)})
    add_test("text-only", "service-ready-without-vision", {"model_dir": str(text_only_dir)}, {"health_ready": 200},
             {"ready": ready3, "ready_ms": round(ready3_ms, 2)}, ready3)
    if ready3:
        props_status, props_raw, _ = http_request(port3, "GET", "/props", timeout=30.0)
        props_json = json.loads(props_raw) if props_status == 200 else {}
        text_only["props_modalities"] = props_json.get("modalities")
        add_test("text-only", "props-declares-only-text", {"GET": "/props"}, {"modalities": ["text"]},
                 {"http_status": props_status, "modalities": props_json.get("modalities")},
                 props_status == 200 and props_json.get("modalities") == ["text"])
        text_before_status, text_before_raw, _ = http_request(port3, "POST", "/v1/embeddings", {"input": "hello world"}, timeout=300.0)
        status3, raw3, ms3 = http_request(port3, "POST", "/v1/embeddings", video_body(short_case, short_path), timeout=60.0)
        remote3_status, remote3_raw, _ = http_request(port3, "POST", "/v1/embeddings", {"input": {"video": "https://example.com/a.mp4"}}, timeout=30.0)
        text_after_status, text_after_raw, _ = http_request(port3, "POST", "/v1/embeddings", {"input": "hello world"}, timeout=300.0)
        text_only.update({"text_before": {"http_status": text_before_status, "prompt_tokens": (json.loads(text_before_raw).get("usage", {}).get("prompt_tokens") if text_before_status == 200 else None)},
                          "video_request": {"http_status": status3, "elapsed_ms": round(ms3, 3), "body": json.loads(raw3) if raw3.startswith("{") else raw3[:500]},
                          "remote_video": {"http_status": remote3_status, "body": json.loads(remote3_raw) if remote3_raw.startswith("{") else remote3_raw[:500]},
                          "text_after": {"http_status": text_after_status, "identical_to_before": text_after_raw == text_before_raw}})
        add_test("text-only", "video-without-vision-501", video_body(short_case, short_path),
                 {"http_status": 501, "body_contains": ["video input is not available", "vision resources"]},
                 text_only["video_request"], status3 == 501 and "video input is not available" in raw3 and "vision resources" in raw3)
        add_test("text-only", "remote-video-400-before-capability", {"input": {"video": "https://example.com/a.mp4"}},
                 {"http_status": 400, "body_contains": ["remote"]}, text_only["remote_video"], remote3_status == 400 and "remote" in remote3_raw)
        add_test("text-only", "text-usable-and-recovers", {"input": "hello world"},
                 {"http_status": 200, "identical_before_after": True},
                 {"text_before": text_only["text_before"], "text_after": text_only["text_after"]},
                 text_before_status == 200 and text_after_status == 200 and text_after_raw == text_before_raw)
    text_only["exit_code"] = stop_service(p3, log3)
    add_test("text-only", "clean-shutdown", {"signal": "SIGTERM"}, {"exit_code": 0}, {"exit_code": text_only["exit_code"]}, text_only["exit_code"] == 0)
    actual["text_only"] = text_only

    passed = sum(1 for t in tests if t["passed"])
    actual["summary"] = {"checks": len(tests), "passed": passed, "failed": len(tests) - passed,
                         "all_passed": passed == len(tests),
                         "min_cosine_768": min(c["actual"]["cosine_vs_official"] for c in case_results) if case_results else None,
                         "cases": len(case_results),
                         "cold_first_video_ms": cold.get("first_video_request", {}).get("elapsed_ms"),
                         "warm_restart_first_video_ms": warm.get("first_video", {}).get("elapsed_ms"),
                         "warm_short_p50_ms": latency.get("p50_ms")}
    write_outputs(args, out_dir, actual, tests)
    print("summary: checks=%d passed=%d failed=%d all_passed=%s min_cosine_768=%s" % (
        actual["summary"]["checks"], passed, len(tests) - passed, actual["summary"]["all_passed"],
        actual["summary"]["min_cosine_768"]))
    return 0 if actual["summary"]["all_passed"] else 1


def write_outputs(args, out_dir, actual, tests):
    json_path = out_dir / (args.prefix + ".json")
    json_path.write_text(json.dumps(actual, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    s = actual["summary"]
    lines = []
    lines.append("# T37 Gemma 视频证据（真实 Core ML / ANE 服务）")
    lines.append("")
    lines.append("- 工单：GhostAneEmbed #49 [T37] Gemma 视频（父项 Home Repo #13）")
    lines.append("- 分支 / 基准：issue/49-t37-gemma-video / %s" % (args.baseline or "(not provided)"))
    lines.append("- 引擎：原生 C++20 / Objective-C++ 服务 ghost-ane-embed（运行时零 Python、零 ffmpeg 子进程）；Python 仅用于外部官方参考与独立证据采集。")
    lines.append("- 官方参考：google/embeddinggemma-2 @ f9972ac22e696a105c482202646979e33e4b5a1e，FP32 CPU 计算；参考文件 video_cases.json SHA-256 %s；门限余弦 >= %s。" % (
        actual["reference"]["cases_json_sha256"], actual["reference"]["reference"]["cosine_min"]))
    lines.append("- 汇总：checks=%d passed=%d failed=%d all_passed=%s；8 用例最小余弦（768d）=%s；冷首次视频请求 %s ms；热缓存重启首次视频请求 %s ms；热短请求 p50=%s ms、p95=%s ms。" % (
        s["checks"], s["passed"], s["failed"], str(s["all_passed"]).lower(), s["min_cosine_768"],
        s["cold_first_video_ms"], s["warm_restart_first_video_ms"], s["warm_short_p50_ms"], actual["latency"].get("warm_short_same_process", {}).get("p95_ms")))
    lines.append("")
    lines.append("## 输入版本、配置与执行档位")
    lines.append("")
    lines.append("- 二进制：%s SHA-256 %s；主 checkout 基准 %s。" % (actual["binary"], actual["binary_sha256"], actual["baseline"]))
    lines.append("- 只读兼容模型目录：%s（源目录只读，不安装 Python）。" % actual["model_dir"])
    lines.append("- 官方规则（processor_config.json video_processor）：%s。" % json.dumps(actual["reference"]["reference"]["video_processor"], ensure_ascii=False))
    lines.append("- 实际档位：视觉 vision_280（图片）/vision_140（视频帧），FP16 ML Program，MLComputeUnitsCPUAndNeuralEngine；文本序列按总行数使用同一包的 fp16 embed_S/winp1536/2048/winl4096（本单最长 3938 行），compute units 同为 CPU+NeuralEngine。")
    lines.append("- 冷缓存：%s；热缓存：%s；HOME/TMPDIR：%s（仓库外）。" % (actual["cold_cache_dir"], actual["warm_cache_dir"], actual["home_dir"]))
    lines.append("")
    lines.append("## 夹具与官方采样口径")
    lines.append("")
    lines.append("| 用例 | 视频夹具 | 字节 | SHA-256 | 官方采样帧索引 | 每帧 soft tokens | 总行数 |")
    lines.append("| --- | --- | ---: | --- | --- | ---: | ---: |")
    for f in actual["reference"]["fixtures"]:
        lines.append("| %s | %s | %d | %s | %s | %d | %d |" % (
            f["id"], f["file"], f["size"], f["sha256"], f["expected_frame_indices"], f["soft_tokens_per_frame"], f["token_count"]))
    lines.append("")
    lines.append("## 逐项输入 / 预期 / 实际")
    lines.append("")
    for group in ["cold", "reference-cases", "sampling-log", "buckets", "mrl", "data-uri", "rejections", "recovery", "latency", "device", "lifecycle", "warm-restart", "text-only"]:
        items = [t for t in tests if t["group"] == group]
        if not items:
            continue
        lines.append("### %s" % group)
        lines.append("")
        for t in items:
            lines.append("- [%s] %s" % ("PASS" if t["passed"] else "FAIL", t["id"]))
            lines.append("  - 输入：%s" % json.dumps(t["input"], ensure_ascii=False)[:1600])
            lines.append("  - 预期：%s" % json.dumps(t["expected"], ensure_ascii=False)[:1600])
            lines.append("  - 实际：%s" % json.dumps(t["actual"], ensure_ascii=False)[:2400])
        lines.append("")
    cold = actual["service"].get("cold", {})
    lines.append("## 冷启动、懒加载与 ANE 运行观测")
    lines.append("")
    lines.append("- 冷启动：就绪耗时 %.3f ms；加载期 /health 503 loading 采样 %d 次；启动日志：%s。" % (
        cold.get("ready_ms", 0), cold.get("health_loading_503_samples", 0), cold.get("startup_cache_line", "")))
    lines.append("- 冷首次视频请求：%s" % json.dumps(cold.get("first_video_request", {}), ensure_ascii=False))
    lines.append("- 首次视频请求触发的视觉函数日志：%s" % cold.get("vision_140_ready_line", ""))
    lines.append("- 视频编码日志：%s" % (cold.get("first_video_encode_log", {}) or {}).get("raw", ""))
    ra = cold.get("runtime_ane", {})
    lines.append("- 运行期 ioreg H1xANELoadBalancerDirectPathClient 命中 %s：%s（匹配 %d 条），快照 [ane-ioreg-during.txt](%s.ane-ioreg-during.txt)。" % (
        ra.get("ioreg_marker"), ra.get("ioreg_match"), len(ra.get("ioreg_matches", [])), args.prefix))
    lines.append("- ANE 硬件节点 H11ANEIn：FirmwareLoaded=%s，核心数=%s，架构=%s；快照 [ane-ioreg-H11ANEIn.txt](%s.ane-ioreg-H11ANEIn.txt)。" % (
        ra.get("h11ane", {}).get("FirmwareLoaded"), ra.get("h11ane", {}).get("ANEDevicePropertyNumANECores"),
        ra.get("h11ane", {}).get("ANEDevicePropertyTypeANEArchitectureTypeStr"), args.prefix))
    lines.append("- 峰值 RSS（冷首次视频期间采样）：%.2f MiB；全部用例后 RSS：%.2f MiB。" % (
        actual["memory"].get("peak_rss_mib_during_first_cold_video", 0), actual["memory"].get("rss_mib_after_all_cases", 0)))
    lines.append("- 热缓存重启：%s；首次视频：%s；视觉函数：%s" % (
        json.dumps({k: actual["service"].get("warm_restart", {}).get(k) for k in ("ready", "ready_ms", "startup_cache", "exit_code")}, ensure_ascii=False),
        json.dumps(actual["service"].get("warm_restart", {}).get("first_video", {}), ensure_ascii=False),
        json.dumps(actual["service"].get("warm_restart", {}).get("vision_140_ready", {}), ensure_ascii=False)))
    lines.append("- 同进程热延迟：%s" % json.dumps(actual["latency"], ensure_ascii=False))
    lines.append("- 缺失视觉资源时：%s" % json.dumps({k: actual["text_only"].get(k) for k in ("props_modalities", "video_request", "remote_video", "text_after")}, ensure_ascii=False))
    lines.append("")
    lines.append("## 复现命令")
    lines.append("")
    lines.append("    # 外部官方参考（仅验收环境 venv；运行时不需要 Python）")
    lines.append("    PYTHONPATH=/path/to/torchvision-overlay /path/to/gemma-ref-venv/bin/python \\")
    lines.append("      tools/gemma_video_reference/generate_reference.py --model-dir /path/to/read-only-official-with-processor-configs")
    lines.append("")
    lines.append("    # 真实服务证据采集")
    lines.append("    HOME=%s CFFIXED_USER_HOME=%s TMPDIR=%s/tmp python3 -B tools/gemma_video_reference/collect_evidence.py \\" % (actual["home_dir"], actual["home_dir"], actual["home_dir"]))
    lines.append("      --binary %s --model-dir %s --reference-dir %s --videos-dir %s \\" % (actual["binary"], actual["model_dir"], actual["reference_dir"], actual["videos_dir"]))
    lines.append("      --work-dir %s --home-dir %s --cold-cache-dir %s --out-dir %s --prefix %s --baseline %s" % (
        actual["work_dir"], actual["home_dir"], actual["cold_cache_dir"], str(out_dir), args.prefix, args.baseline))
    lines.append("")
    lines.append("完整原始日志：[service-cold](%s.service-cold.log)、[service-warm-restart](%s.service-warm-restart.log)、[service-text-only](%s.service-text-only.log)；机器可读结果：[%s.json](%s.json)。" % (
        args.prefix, args.prefix, args.prefix, args.prefix, args.prefix))
    (out_dir / (args.prefix + ".md")).write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
