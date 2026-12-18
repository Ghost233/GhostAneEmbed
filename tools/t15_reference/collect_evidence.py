#!/usr/bin/env python3
"""External acceptance evidence collector for T15 high-precision GGUF import.

External harness only; the native engine runtime has zero Python dependency.
It drives the real ghost-ane-embed process through CLI/HTTP, independently
compares vectors with the pinned official PyTorch references, captures Core ML
cache assets/manifests/reports, ANE IOKit attribution, rejection diagnostics and
read-only source snapshots.
"""
import argparse
import datetime
import hashlib
import http.client
import json
import math
import os
import re
import shutil
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def file_snapshot(path):
    stat = os.stat(path)
    return {"path": str(path), "bytes": stat.st_size, "inode": stat.st_ino,
            "mtime_ns": stat.st_mtime_ns, "sha256": sha256_file(path)}


def reserve_port():
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


def http_request(port, method, path, body=None, timeout=180.0):
    started = time.perf_counter()
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    payload = body.encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    try:
        connection.request(method, path, body=payload, headers=headers)
        response = connection.getresponse()
        raw = response.read().decode("utf-8", "replace")
        status = response.status
    except OSError as exc:
        status, raw = 0, json.dumps({"client_error": str(exc)})
    finally:
        connection.close()
    return status, raw, (time.perf_counter() - started) * 1000.0


def try_json(text):
    try:
        return json.loads(text)
    except Exception:
        return None


def child_env(home):
    env = dict(os.environ)
    env.pop("GHOST_ANE_EMBED_CACHE_DIR", None)
    env["HOME"] = str(home)
    env["CFFIXED_USER_HOME"] = str(home)
    env["TMPDIR"] = "/tmp"
    return env


def run_command(args, timeout=120.0, env=None):
    try:
        proc = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                              timeout=timeout, env=env)
        return proc.returncode, proc.stdout
    except subprocess.TimeoutExpired as exc:
        return None, (exc.stdout or "") if isinstance(exc.stdout, str) else (exc.stdout or b"").decode("utf-8", "replace")
    except OSError as exc:
        return None, str(exc)


class Service:
    def __init__(self, exe, model_path, cache_dir, home, log_path):
        self.port = reserve_port()
        self.log_path = Path(log_path)
        self._log_handle = open(self.log_path, "wb")
        args = [str(exe), "-m", str(model_path), "--host", "127.0.0.1", "--port", str(self.port),
                "--cache-dir", str(cache_dir)]
        self.started = time.perf_counter()
        self.proc = subprocess.Popen(args, stdout=self._log_handle, stderr=subprocess.STDOUT,
                                     env=child_env(home))

    def wait_ready(self, timeout=360.0):
        loading_samples = 0
        ready = False
        last = (0, "")
        while time.perf_counter() - self.started < timeout:
            if self.proc.poll() is not None:
                break
            status, raw, _ = http_request(self.port, "GET", "/health", timeout=5.0)
            last = (status, raw)
            if status == 503 and "loading" in raw:
                loading_samples += 1
            if status == 200 and '"ok"' in raw:
                ready = True
                break
            time.sleep(0.02)
        ready_ms = (time.perf_counter() - self.started) * 1000.0
        time.sleep(0.15)
        return {"ready": ready, "ready_ms": ready_ms, "loading_samples": loading_samples,
                "last_health": {"status": last[0], "body": last[1]}}

    def log(self):
        return self.log_path.read_text(errors="replace")

    def stop(self):
        try:
            self.proc.terminate()
            self.proc.wait(timeout=10)
        except Exception:
            self.proc.kill()
            self.proc.wait(timeout=5)
        self._log_handle.close()
        return {"exit_code": self.proc.returncode, "clean_sigterm_exit_zero": self.proc.returncode == 0}


def field(line, key):
    match = re.search(r"(?:^| )" + re.escape(key) + r"=([^ ]+)", line)
    return match.group(1) if match else ""


def find_log_line(log, needle):
    for line in log.splitlines():
        if needle in line:
            return line
    return ""


def cosine(a, b):
    if len(a) != len(b) or not a:
        return -2.0
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a)
    nb = sum(y * y for y in b)
    return dot / math.sqrt(na * nb) if na > 0 and nb > 0 else -2.0


def request_embedding(port, text, dimensions=None):
    body = {"input": text, "model": "embeddinggemma-2", "encoding_format": "float"}
    if dimensions is not None:
        body["dimensions"] = dimensions
    status, raw, elapsed_ms = http_request(port, "POST", "/v1/embeddings", json.dumps(body))
    parsed = try_json(raw)
    vector, prompt_tokens, model = [], 0, ""
    if isinstance(parsed, dict):
        model = parsed.get("model", "")
        prompt_tokens = int(parsed.get("usage", {}).get("prompt_tokens", 0))
        data = parsed.get("data", [])
        if isinstance(data, list) and len(data) == 1:
            vector = data[0].get("embedding", [])
    return status, raw, elapsed_ms, vector, prompt_tokens, model


def verify_vectors(port, reference_dir, label):
    cases_doc = json.loads((Path(reference_dir) / "cases.json").read_text())
    mrl_doc = json.loads((Path(reference_dir) / "mrl_cases.json").read_text())
    threshold = float(cases_doc.get("reference", {}).get("cosine_min", 0.999))
    native_rows = []
    first_vector = []
    for case in cases_doc["cases"]:
        status, _, elapsed_ms, vector, tokens, model = request_embedding(port, case["input"])
        finite = bool(vector) and all(math.isfinite(x) for x in vector)
        norm = math.sqrt(sum(x * x for x in vector)) if vector else 0.0
        cos = cosine(vector, case["embedding"])
        max_diff = max((abs(x - y) for x, y in zip(vector, case["embedding"])), default=-1.0)
        ok = (status == 200 and len(vector) == 768 and finite and abs(norm - 1.0) <= 0.005 and
              cos >= threshold and tokens == int(case.get("token_count", -1)) and model == "embeddinggemma-2")
        if not first_vector and vector:
            first_vector = vector
        native_rows.append({"id": case["id"], "input": case["input"], "dimensions": 768,
                            "http_status": status, "prompt_tokens_expected": int(case.get("token_count", -1)),
                            "prompt_tokens_actual": tokens, "finite": finite, "l2_norm": norm,
                            "cosine": cos, "max_abs_diff": max_diff, "threshold": threshold,
                            "elapsed_ms": elapsed_ms, "result": "PASS" if ok else "FAIL"})
    mrl_rows = []
    for case in mrl_doc["cases"]:
        for dim in (128, 256, 512, 768):
            status, _, elapsed_ms, vector, tokens, model = request_embedding(port, case["input"], dim)
            expected = case["mrl_embeddings"][str(dim)]
            finite = bool(vector) and all(math.isfinite(x) for x in vector)
            norm = math.sqrt(sum(x * x for x in vector)) if vector else 0.0
            cos = cosine(vector, expected)
            max_diff = max((abs(x - y) for x, y in zip(vector, expected)), default=-1.0)
            ok = (status == 200 and len(vector) == dim and finite and abs(norm - 1.0) <= 0.005 and cos >= 0.999)
            mrl_rows.append({"id": case["id"], "input": case["input"], "dimensions": dim,
                             "http_status": status, "returned_dimensions": len(vector), "finite": finite,
                             "l2_norm": norm, "cosine": cos, "max_abs_diff": max_diff,
                             "threshold": 0.999, "elapsed_ms": elapsed_ms, "result": "PASS" if ok else "FAIL"})
    native_ok = all(row["result"] == "PASS" for row in native_rows) and len(native_rows) == 9
    mrl_ok = all(row["result"] == "PASS" for row in mrl_rows) and len(mrl_rows) == 36
    summary = {"source": label, "native_count": len(native_rows), "native_all_pass": native_ok,
               "native_min_cosine": min(row["cosine"] for row in native_rows),
               "native_max_abs_diff": max(row["max_abs_diff"] for row in native_rows),
               "native_all_finite": all(row["finite"] for row in native_rows),
               "native_max_abs_l2_error": max(abs(row["l2_norm"] - 1.0) for row in native_rows),
               "mrl_count": len(mrl_rows), "mrl_all_pass": mrl_ok, "mrl_all_finite": all(row["finite"] for row in mrl_rows),
               "mrl_min_cosine_by_dim": {str(dim): min(row["cosine"] for row in mrl_rows if row["dimensions"] == dim)
                                         for dim in (128, 256, 512, 768)},
               "mrl_max_abs_l2_error": max(abs(row["l2_norm"] - 1.0) for row in mrl_rows)}
    overflow_input = cases_doc.get("overflow", {}).get("input", "")
    status, raw, _ = http_request(port, "POST", "/v1/embeddings", json.dumps({"input": overflow_input}))
    overflow = {"input_tokens": 77, "http_status": status, "body": raw,
                "expected_status": 400, "result": "PASS" if status == 400 and "77 tokens" in raw and
                "exceeds" in raw and "64-token" in raw else "FAIL"}
    return {"summary": summary, "native": native_rows, "mrl": mrl_rows, "overflow": overflow, "first_vector": first_vector}


def verify_tokenizer(port, tokenizer_cases_path):
    doc = json.loads(Path(tokenizer_cases_path).read_text())
    ids_by_case = {item["id"]: item["expected_ids"] for item in doc["tokenize_cases"]}
    tokenize_failures = []
    for item in doc["tokenize_cases"]:
        body = {"content": item["text"], "add_special": item["add_special"],
                "parse_special": item["parse_special"]}
        status, raw, _ = http_request(port, "POST", "/tokenize", json.dumps(body))
        parsed = try_json(raw)
        actual = parsed.get("tokens") if isinstance(parsed, dict) else None
        if status != 200 or actual != item["expected_ids"]:
            tokenize_failures.append({"id": item["id"], "status": status, "expected": item["expected_ids"], "actual": actual})
    detokenize_failures = []
    for item in doc["detokenize_cases"]:
        if "from_tokenize" in item:
            ids = ids_by_case.get(item["from_tokenize"])
        else:
            ids = item.get("ids")
        body = {"tokens": ids, "skip_special_tokens": item["skip_special_tokens"]}
        status, raw, _ = http_request(port, "POST", "/detokenize", json.dumps(body))
        parsed = try_json(raw)
        actual = parsed.get("content") if isinstance(parsed, dict) else None
        if status != 200 or actual != item["expected_text"]:
            detokenize_failures.append({"id": item["id"], "status": status, "expected": item["expected_text"], "actual": actual})
    return {"tokenize_cases": len(doc["tokenize_cases"]),
            "tokenize_pass": len(doc["tokenize_cases"]) - len(tokenize_failures),
            "tokenize_failures": tokenize_failures[:5],
            "detokenize_cases": len(doc["detokenize_cases"]),
            "detokenize_pass": len(doc["detokenize_cases"]) - len(detokenize_failures),
            "detokenize_failures": detokenize_failures[:5],
            "all_pass": not tokenize_failures and not detokenize_failures}


def capture_ioreg(class_name):
    rc, output = run_command(["ioreg", "-l", "-w0", "-r", "-c", class_name], timeout=30)
    return {"class": class_name, "exit_code": rc, "output": output}


def run_workload(port, sample_input):
    statuses, latencies = [], []
    for index in range(60):
        dim = (0, 128, 256, 512, 768)[index % 5]
        status, _, elapsed, _, _, _ = request_embedding(port, sample_input, None if dim == 0 else dim)
        statuses.append(status)
        latencies.append(elapsed)
    ordered = sorted(latencies)
    return {"requests": len(statuses), "all_http_200": all(x == 200 for x in statuses),
            "total_ms": sum(latencies), "mean_ms": sum(latencies) / len(latencies),
            "p50_ms": ordered[len(ordered) // 2], "p95_ms": ordered[int(len(ordered) * 0.95) - 1],
            "max_ms": max(ordered), "statuses": statuses}


def snapshots_text(snapshots):
    return "\n".join(f"{item['sha256']}  {item['bytes']}  {item['path']}" for item in snapshots) + "\n"


def stats_text(snapshots):
    return "\n".join(f"inode={item['inode']} mtime_ns={item['mtime_ns']} size={item['bytes']} {item['path']}" for item in snapshots) + "\n"


def parse_gguf_header(path, read_limit=64 << 20):
    with open(path, "rb") as handle:
        data = handle.read(read_limit)
    if data[:4] != b"GGUF":
        raise ValueError("not GGUF")
    version, tensor_count, kv_count = struct.unpack_from("<IQQ", data, 4)
    pos = 24
    scalar = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    kv_entries = {}
    def read_string(offset):
        length = struct.unpack_from("<Q", data, offset)[0]
        return data[offset + 8:offset + 8 + length], offset + 8 + length
    def skip_value(offset, value_type):
        if value_type == 8:
            return read_string(offset)[1]
        if value_type == 9:
            element_type, count = struct.unpack_from("<IQ", data, offset)
            offset += 12
            if element_type == 9:
                for _ in range(count):
                    offset = skip_value(offset, 9)
                return offset
            if element_type == 8:
                for _ in range(count):
                    offset = read_string(offset)[1]
                return offset
            return offset + count * scalar[element_type]
        return offset + scalar[value_type]
    for _ in range(kv_count):
        key, pos = read_string(pos)
        value_type = struct.unpack_from("<I", data, pos)[0]
        pos += 4
        kv_entries[key.decode("utf-8", "replace")] = pos
        if key == b"general.architecture":
            str_len = struct.unpack_from("<Q", data, pos)[0]
            kv_entries["__architecture_value_offset__"] = pos + 8
            kv_entries["__architecture_value_length__"] = str_len
        pos = skip_value(pos, value_type)
    tensors = {}
    for _ in range(tensor_count):
        name_bytes, pos = read_string(pos)
        name = name_bytes.decode("utf-8")
        ndims = struct.unpack_from("<I", data, pos)[0]
        dims_offset = pos + 4
        dims = list(struct.unpack_from("<" + "Q" * ndims, data, dims_offset))
        pos = dims_offset + 8 * ndims
        ggml_type = struct.unpack_from("<I", data, pos)[0]
        offset = struct.unpack_from("<Q", data, pos + 4)[0]
        tensors[name] = {"name_offset": data.find(name_bytes, max(0, dims_offset - 8 - len(name_bytes) - 16)),
                        "dims_offset": dims_offset, "dims": dims, "type_offset": pos, "ggml_type": ggml_type,
                        "offset": offset, "offset_offset": pos + 4}
        pos += 12
    alignment = 32
    if "general.alignment" in kv_entries:
        alignment = struct.unpack_from("<I", data, kv_entries["general.alignment"])[0]
    header_end = (pos + alignment - 1) // alignment * alignment
    return {"data": data, "header_end": header_end, "alignment": alignment, "tensors": tensors,
            "kv": kv_entries, "version": version, "tensor_count": tensor_count}


def write_derived(path, base, mutate):
    header = bytearray(base["data"][:base["header_end"]])
    mutate(header, base)
    with open(path, "wb") as handle:
        handle.write(header)
    os.truncate(path, os.path.getsize(base["source_path"]))


def verify_rejections(exe, source_path, source_dtype, label, scratch, home, cache_dir, out_dir, evidence):
    base = parse_gguf_header(source_path)
    base["source_path"] = source_path
    f16 = source_dtype == "f16-gguf"
    scratch = Path(scratch)
    scratch.mkdir(parents=True, exist_ok=True)
    rows = []
    def run(name, derived_path, needles, expected_description):
        env = child_env(home)
        rc, log = run_command([str(exe), "-m", str(derived_path), "--host", "127.0.0.1", "--port",
                               str(reserve_port()), "--cache-dir", str(cache_dir)], timeout=30, env=env)
        log_name = f"t15-gguf-high-precision.reject-{label}-{name}.log"
        (Path(out_dir) / log_name).write_text(log)
        ok = rc is not None and rc != 0 and all(needle in log for needle in needles)
        rows.append({"source": label, "scenario": name, "derived_copy": str(derived_path),
                     "expected": expected_description, "required_diagnostics": needles,
                     "exit_code": rc, "diagnostic": log.strip(), "log_file": log_name,
                     "result": "PASS" if ok else "FAIL"})
    def tensor(name):
        return base["tensors"][name]
    path = scratch / f"{label}-missing.gguf"
    info = tensor("blk.0.proj.weight")
    def mutate_missing(header, _):
        old, new = b"blk.0.proj.weight", b"blk.0.pr0j.weight"
        pos = header.find(old)
        header[pos:pos + len(old)] = new
    write_derived(path, base, mutate_missing)
    run("missing-tensor", path, ["blk.0.proj.weight", "language_model.layers.0.ple_block.per_layer_projection.weight", "missing tensor"],
        "missing tensor named with GGUF name and canonical slot; exit non-zero")
    path = scratch / f"{label}-shape.gguf"
    info = tensor("blk.0.ffn_down.weight")
    def mutate_shape(header, _):
        struct.pack_into("<Q", header, info["dims_offset"], 1024)
    write_derived(path, base, mutate_shape)
    run("wrong-shape", path, ["blk.0.ffn_down.weight", "[1024, 512]", "[2048, 512]", "expected"],
        "wrong tensor shape named with actual [1024, 512] and expected [2048, 512]; exit non-zero")
    path = scratch / f"{label}-type.gguf"
    info = tensor("blk.0.attn_v.weight")
    def mutate_type(header, _):
        struct.pack_into("<I", header, info["type_offset"], 30 if f16 else 1)
    write_derived(path, base, mutate_type)
    run("incompatible-type", path, ["blk.0.attn_v.weight", "BF16" if f16 else "F16", source_dtype,
                                    "expects F16 or F32" if f16 else "expects BF16 or F32"],
        "wrong high-precision type named with actual type and expected source-compatible types; exit non-zero")
    path = scratch / f"{label}-q4k.gguf"
    info = tensor("blk.0.attn_q.weight")
    def mutate_q4k(header, _):
        struct.pack_into("<I", header, info["type_offset"], 12)
    write_derived(path, base, mutate_q4k)
    run("unsupported-q4k", path, ["blk.0.attn_q.weight", "Q4_K", "unsupported ggml type", "F32, F16 and BF16"],
        "unsupported quantized type named with Q4_K; exit non-zero")
    path = scratch / f"{label}-misaligned.gguf"
    info = tensor("blk.0.attn_k.weight")
    def mutate_misaligned(header, _):
        struct.pack_into("<Q", header, info["offset_offset"], info["offset"] + 1)
    write_derived(path, base, mutate_misaligned)
    run("misaligned-offset", path, ["blk.0.attn_k.weight", "not aligned to 32 bytes"],
        "misaligned tensor data offset named with alignment rule; exit non-zero")
    path = scratch / f"{label}-oob.gguf"
    info = tensor("blk.0.attn_k.weight")
    def mutate_oob(header, _):
        struct.pack_into("<Q", header, info["offset_offset"], (os.path.getsize(source_path) // 32 + 16) * 32)
    write_derived(path, base, mutate_oob)
    run("out-of-bounds-offset", path, ["blk.0.attn_k.weight", "out of bounds"],
        "out-of-bounds tensor data offset named with tensor and file size; exit non-zero")
    path = scratch / f"{label}-arch.gguf"
    def mutate_arch(header, _):
        offset = base["kv"]["__architecture_value_offset__"]
        length = base["kv"]["__architecture_value_length__"]
        replacement = b"gemma-embeddingX"
        assert len(replacement) == length
        header[offset:offset + length] = replacement
    write_derived(path, base, mutate_arch)
    run("architecture-mismatch", path, ["general.architecture", "gemma-embeddingX", "gemma-embedding2"],
        "architecture metadata mismatch named with actual and expected architecture; exit non-zero")
    path = scratch / f"{label}-truncated.gguf"
    with open(source_path, "rb") as handle:
        Path(path).write_bytes(handle.read(32))
    run("truncated-header", path, ["unexpected end of file"], "truncated GGUF header rejected; exit non-zero")
    path = scratch / f"{label}-not-gguf.bin"
    Path(path).write_text("this is not a gguf file\n")
    run("non-gguf", path, ["not a GGUF file", "bad magic"], "non-GGUF file rejected with bad magic; exit non-zero")
    evidence.extend(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exe", default="build/ghost-ane-embed")
    parser.add_argument("--f16", required=True)
    parser.add_argument("--bf16", required=True)
    parser.add_argument("--reference-dir", default="tools/gemma_embedding_reference/references/google-embeddinggemma-2")
    parser.add_argument("--tokenizer-cases", default="tools/gemma_tokenizer_reference/references/google-embeddinggemma-2/cases.json")
    parser.add_argument("--cache-dir", default="/tmp/ghostane-t15-evidence-cache")
    parser.add_argument("--out-dir", default="docs/evidence")
    args = parser.parse_args()
    exe = Path(args.exe).resolve()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    home = Path("/tmp/ghostane-t15-home")
    home.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.datetime.now(datetime.timezone.utc).isoformat()
    binary_sha = sha256_file(exe)
    otool_rc, otool = run_command(["otool", "-L", str(exe)])
    (out_dir / "t15-gguf-high-precision.otool-L.txt").write_text(otool)
    _, hardware = run_command(["ioreg", "-l", "-w0", "-r", "-c", "H11ANEIn"])
    (out_dir / "t15-gguf-high-precision.ane-ioreg-H11ANEIn.txt").write_text(hardware)
    _, uname = run_command(["uname", "-a"])
    _, sw_vers = run_command(["sw_vers"])
    sources = [("F16", args.f16, "f16-gguf"), ("BF16", args.bf16, "bf16-gguf")]
    before = [file_snapshot(path) for _, path, _ in sources]
    (out_dir / "t15-gguf-high-precision.source-sha256-before.txt").write_text(snapshots_text(before))
    (out_dir / "t15-gguf-high-precision.source-stat-before.txt").write_text(stats_text(before))
    results = {"format": "ghostane-t15-gguf-high-precision-evidence/1", "timestamp_utc": timestamp,
               "binary": str(exe), "binary_sha256": binary_sha, "host": {"uname": uname, "sw_vers": sw_vers},
               "engine_dependency_check": {"otool_L_exit": otool_rc, "contains_python": "Python" in otool,
                                           "otool_L": otool.strip().splitlines()},
               "inputs_before": before, "sources": {}, "rejections": [], "hardware": {"H11ANEIn": hardware}}
    known_entries = set()
    for label, path, dtype in sources:
        print(f"collecting {label} {dtype}: {path}", flush=True)
        cold_log = out_dir / f"t15-gguf-high-precision.cold-{label}.log"
        cold = Service(exe, path, cache_dir, home, cold_log)
        cold_ready = cold.wait_ready()
        cold_log_text = cold.log()
        entry_dir = ""
        coreml_dir = cache_dir / "coreml"
        if coreml_dir.exists():
            for candidate in coreml_dir.iterdir():
                if candidate.is_dir() and (candidate / "manifest.json").is_file() and str(candidate) not in known_entries:
                    entry_dir = str(candidate)
        known_entries.add(entry_dir)
        cold_cache_line = find_log_line(cold_log_text, "coreml cache decision=")
        cold_convert_line = find_log_line(cold_log_text, "gemma gguf conversion decision=")
        cold_plan_line = find_log_line(cold_log_text, "compute plan: function=embed_64")
        prop_status, prop_raw, _ = http_request(cold.port, "GET", "/props")
        models_status, models_raw, _ = http_request(cold.port, "GET", "/v1/models")
        tokenizer_result = verify_tokenizer(cold.port, args.tokenizer_cases)
        cold_vectors = verify_vectors(cold.port, args.reference_dir, label + "/cold")
        ioreg_result = {}
        ioreg_box = {}
        ioreg_thread = threading.Thread(target=lambda: ioreg_box.update(capture_ioreg("H1xANELoadBalancer")))
        workload_holder = {}
        def workload_thread():
            workload_holder.update(run_workload(cold.port, cold_vectors["native"][0]["input"]))
        thread = threading.Thread(target=workload_thread)
        ioreg_thread.start()
        thread.start()
        thread.join()
        ioreg_thread.join()
        ioreg_result = ioreg_box
        ioreg_text = ioreg_result.get("output", "")
        ioreg_file = f"t15-gguf-high-precision.{label}.ane-ioreg-during.txt"
        (out_dir / ioreg_file).write_text(ioreg_text)
        pid_marker = f"pid {cold.proc.pid}, ghost-ane-embed"
        ioreg_match = [line.strip() for line in ioreg_text.splitlines() if "IOUserClientCreator" in line and pid_marker in line]
        cold_stop = cold.stop()
        manifest_path = Path(entry_dir) / "manifest.json"
        report_path = Path(entry_dir) / "conversion_report.json"
        manifest = try_json(manifest_path.read_text()) if manifest_path.is_file() else None
        report = try_json(report_path.read_text()) if report_path.is_file() else None
        if manifest is not None:
            (out_dir / f"t15-gguf-high-precision.{label}.manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        if report is not None:
            (out_dir / f"t15-gguf-high-precision.{label}.conversion-report.json").write_text(json.dumps(report, indent=2) + "\n")
        manifest_before_warm = manifest_path.read_text() if manifest_path.is_file() else ""
        warm_log = out_dir / f"t15-gguf-high-precision.warm-{label}.log"
        warm = Service(exe, path, cache_dir, home, warm_log)
        warm_ready = warm.wait_ready(180.0)
        warm_log_text = warm.log()
        warm_cache_line = find_log_line(warm_log_text, "coreml cache decision=")
        warm_convert_line = find_log_line(warm_log_text, "gemma gguf conversion decision=")
        warm_vectors = verify_vectors(warm.port, args.reference_dir, label + "/warm")
        warm_stop = warm.stop()
        manifest_after_warm = manifest_path.read_text() if manifest_path.is_file() else ""
        warm_max_diff = max((abs(x - y) for x, y in zip(cold_vectors["first_vector"], warm_vectors["first_vector"])), default=1.0)
        source_result = {
            "label": label, "path": path, "expected_source_dtype": dtype,
            "entry_dir": entry_dir, "cold": {"service": cold_ready, "log_file": cold_log.name,
                    "cache_decision": cold_cache_line, "conversion": cold_convert_line,
                    "cache_key": field(cold_cache_line, "key"), "cache_decision_value": field(cold_cache_line, "decision"),
                    "cache_action": field(cold_cache_line, "action"), "compile_calls": field(cold_cache_line, "compile_calls"),
                    "compile_ms": field(cold_cache_line, "compile_ms"), "load_ms": field(cold_cache_line, "load_ms"),
                    "total_cache_ms": field(cold_cache_line, "total_ms"),
                    "conversion_decision": field(cold_convert_line, "decision"), "conversion_calls": field(cold_convert_line, "calls"),
                    "conversion_ms": field(cold_convert_line, "conversion_ms"), "converted_source_dtype": field(cold_convert_line, "source_dtype"),
                    "source_gguf_sha256_logged": field(cold_convert_line, "source_gguf_sha256"),
                    "weight_tensors": field(cold_convert_line, "weight_tensors"), "weight_elements": field(cold_convert_line, "weight_elements"),
                    "overflow": field(cold_convert_line, "overflow"), "nonfinite": field(cold_convert_line, "nonfinite"),
                    "max_abs": field(cold_convert_line, "max_abs"), "plan_line": cold_plan_line,
                    "props_status": prop_status, "props": try_json(prop_raw), "models_status": models_status,
                    "models": try_json(models_raw), "tokenizer": tokenizer_result, "vectors": cold_vectors,
                    "workload": workload_holder, "ioreg_class": "H1xANELoadBalancer", "ioreg_exit": ioreg_result.get("exit_code"),
                    "ioreg_file": ioreg_file, "server_pid": cold.proc.pid, "ioreg_pid_match": ioreg_match,
                    "ioreg_pid_attributed": bool(ioreg_match), "stop": cold_stop},
            "warm": {"service": warm_ready, "log_file": warm_log.name, "cache_decision": warm_cache_line,
                     "conversion": warm_convert_line, "cache_key": field(warm_cache_line, "key"),
                     "cache_decision_value": field(warm_cache_line, "decision"), "cache_action": field(warm_cache_line, "action"),
                     "compile_calls": field(warm_cache_line, "compile_calls"), "compile_ms": field(warm_cache_line, "compile_ms"),
                     "load_ms": field(warm_cache_line, "load_ms"), "total_cache_ms": field(warm_cache_line, "total_ms"),
                     "conversion_decision": field(warm_convert_line, "decision"), "conversion_calls": field(warm_convert_line, "calls"),
                     "conversion_ms": field(warm_convert_line, "conversion_ms"),
                     "manifest_unchanged": manifest_before_warm == manifest_after_warm,
                     "max_abs_diff_vs_cold": warm_max_diff, "vectors": warm_vectors, "stop": warm_stop},
            "manifest": manifest, "conversion_report": report,
            "entry_inventory": sorted(str(p.relative_to(entry_dir)) for p in Path(entry_dir).rglob("*") if p.is_file()) if entry_dir else [],
        }
        results["sources"][label] = source_result
        after = file_snapshot(path)
        results.setdefault("sources_after_cold_warm", []).append(after)
    print("collecting rejection diagnostics for both sources", flush=True)
    reject_cache = "/tmp/ghostane-t15-evidence-reject-cache"
    for label, path, dtype in sources:
        verify_rejections(exe, path, dtype, label, f"/tmp/ghostane-t15-rejects-{os.getpid()}", home, reject_cache, out_dir,
                          results["rejections"])
    after_all = [file_snapshot(path) for _, path, _ in sources]
    results["inputs_after"] = after_all
    results["inputs_unchanged"] = all(a == b for a, b in zip(before, after_all))
    (out_dir / "t15-gguf-high-precision.source-sha256-after.txt").write_text(snapshots_text(after_all))
    (out_dir / "t15-gguf-high-precision.source-stat-after.txt").write_text(stats_text(after_all))
    (out_dir / "t15-gguf-high-precision.json").write_text(json.dumps(results, indent=2) + "\n")
    shutil.rmtree(f"/tmp/ghostane-t15-rejects-{os.getpid()}", ignore_errors=True)
    print("wrote", out_dir / "t15-gguf-high-precision.json", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
