#!/usr/bin/env python3
"""Collect reproducible live-service evidence for T02 Gemma tokenizer.

Only the Python standard library is required. The script starts the real
native ghost-ane-embed process with -m <model.gguf>, drives it over its public
HTTP endpoints, compares every result with the pinned official reference in
cases.json, and writes actual.json plus report.md into the output directory.
It never relies on Python tokenizers at verification time.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import platform
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def free_port() -> int:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


def port_accepting(port: int, timeout: float = 15.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(0.2)
        try:
            if sock.connect_ex(("127.0.0.1", port)) == 0:
                return True
        finally:
            sock.close()
        time.sleep(0.02)
    return False


def http_call(port: int, method: str, path: str, raw_body: bytes | None = None, timeout: float = 60.0):
    url = "http://127.0.0.1:%d%s" % (port, path)
    headers = {}
    data = None
    if raw_body is not None:
        headers["Content-Type"] = "application/json"
        data = raw_body
    request = urllib.request.Request(url, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body_bytes = response.read()
            status = response.status
    except urllib.error.HTTPError as error:
        status = error.code
        body_bytes = error.read()
    try:
        body = json.loads(body_bytes.decode("utf-8"))
    except Exception:
        body = body_bytes.decode("utf-8", "replace")
    return status, body


def post_json(port: int, path: str, payload: dict):
    return http_call(port, "POST", path, json.dumps(payload, ensure_ascii=False).encode("utf-8"))


def json_value(value) -> str:
    return json.dumps(value, ensure_ascii=False)


def md_inline(value) -> str:
    return "`" + json_value(value) + "`"


def md_value(label: str, value) -> str:
    encoded = json_value(value)
    if len(encoded) <= 360 and "\n" not in encoded:
        return "- " + label + ": " + md_inline(value)
    return "- " + label + ":\n\n```json\n" + encoded + "\n```\n"


def run_cli(binary: str, args: list[str], timeout: float = 15.0):
    process = subprocess.run([binary] + args, capture_output=True, text=True, timeout=timeout)
    return {"command": [binary] + args, "exit_code": process.returncode, "output": process.stdout + process.stderr}


def gguf_u32(value: int) -> bytes:
    return value.to_bytes(4, "little")


def gguf_u64(value: int) -> bytes:
    return value.to_bytes(8, "little")


def gguf_str(value: str) -> bytes:
    data = value.encode("utf-8")
    return gguf_u64(len(data)) + data


def gguf_key_string(key: str, value: str) -> bytes:
    return gguf_str(key) + gguf_u32(8) + gguf_str(value)


def gguf_key_bool(key: str, value: bool) -> bytes:
    return gguf_str(key) + gguf_u32(7) + bytes([1 if value else 0])


def gguf_key_i32(key: str, value: int) -> bytes:
    return gguf_str(key) + gguf_u32(5) + gguf_u32(value & 0xFFFFFFFF)


def gguf_key_string_array(key: str, values: list[str]) -> bytes:
    out = gguf_str(key) + gguf_u32(9) + gguf_u32(8) + gguf_u64(len(values))
    return out + b"".join(gguf_str(value) for value in values)


def gguf_key_i32_array(key: str, values: list[int]) -> bytes:
    out = gguf_str(key) + gguf_u32(9) + gguf_u32(5) + gguf_u64(len(values))
    return out + b"".join(gguf_u32(value & 0xFFFFFFFF) for value in values)


def make_gguf(kv: bytes, kv_count: int) -> bytes:
    return b"GGUF" + gguf_u32(3) + gguf_u64(0) + gguf_u64(kv_count) + kv


def wait_for_listen(port: int, process: subprocess.Popen, timeout: float = 15.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if process.poll() is not None:
            return False
        if port_accepting(port, 0.2):
            return True
    return False


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--cases", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--service-log", default="service.log")
    args = parser.parse_args()

    binary = str(args.binary.resolve())
    model = args.model
    cases_doc = json.loads(args.cases.read_text(encoding="utf-8"))
    reference = cases_doc["reference"]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    model_stat_before = model.stat()
    model_sha = sha256_file(model)
    cases_sha = sha256_file(args.cases)
    binary_sha = sha256_file(Path(binary))
    version_run = subprocess.run([binary, "--version"], capture_output=True, text=True, timeout=10)

    tokenize_cases = cases_doc["tokenize_cases"]
    detokenize_cases = cases_doc["detokenize_cases"]
    tokenize_by_id = {case["id"]: case for case in tokenize_cases}

    items: list[dict] = []

    def record(item_id: str, kind: str, category: str, description: str, request, expected, actual, passed: bool,
               status=None, extra=None):
        item = {
            "id": item_id,
            "kind": kind,
            "category": category,
            "description": description,
            "input": request,
            "expected": expected,
            "actual": actual,
            "status": status,
            "pass": bool(passed),
        }
        if extra:
            item.update(extra)
        items.append(item)
        return item

    # ---------- live service with -m model ----------
    port = free_port()
    service_log_path = args.out_dir / args.service_log
    service_log = service_log_path.open("w", encoding="utf-8")
    service_args = [binary, "-m", str(model), "--host", "127.0.0.1", "--port", str(port)]
    process = subprocess.Popen(service_args, stdout=service_log, stderr=subprocess.STDOUT)
    service_log.flush()
    try:
        if not wait_for_listen(port, process):
            raise SystemExit("service did not begin listening; see " + str(service_log_path))

        status, body = http_call(port, "GET", "/health")
        record(
            "health-with-tokenizer", "health", "readiness",
            "Tokenizer loaded but inference model is not loaded; /health must not claim ready",
            {"method": "GET", "path": "/health"},
            {"http_status": 503, "body": {"status": "not_loaded"}},
            {"http_status": status, "body": body},
            status == 503 and isinstance(body, dict) and body.get("status") == "not_loaded",
            status,
        )

        status, body = http_call(port, "GET", "/tokenize")
        record(
            "get-tokenize-rejected", "rejection", "http",
            "Wrong HTTP method on /tokenize",
            {"method": "GET", "path": "/tokenize"},
            {"http_status": 405},
            {"http_status": status, "body": body},
            status == 405,
            status,
        )

        status, body = http_call(port, "POST", "/tokenize", b'{"content":')
        record(
            "malformed-json-rejected", "rejection", "http",
            "Malformed JSON body on /tokenize",
            {"method": "POST", "path": "/tokenize", "raw_body": '{"content":'},
            {"http_status": 400},
            {"http_status": status, "body": body},
            status == 400,
            status,
        )

        status, body = post_json(port, "/tokenize", {"content": 123})
        record(
            "non-string-content-rejected", "rejection", "http",
            "Non-string content on /tokenize",
            {"method": "POST", "path": "/tokenize", "body": {"content": 123}},
            {"http_status": 400},
            {"http_status": status, "body": body},
            status == 400,
            status,
        )

        status, body = post_json(port, "/detokenize", {"tokens": [262144]})
        record(
            "out-of-range-token-id-rejected", "rejection", "http",
            "Token id equal to vocabulary size is rejected",
            {"method": "POST", "path": "/detokenize", "body": {"tokens": [262144]}},
            {"http_status": 400},
            {"http_status": status, "body": body},
            status == 400 and "262144" in json_value(body),
            status,
        )

        status, body = post_json(port, "/detokenize", {"tokens": [-1]})
        record(
            "negative-token-id-rejected", "rejection", "http",
            "Negative token id is rejected",
            {"method": "POST", "path": "/detokenize", "body": {"tokens": [-1]}},
            {"http_status": 400},
            {"http_status": status, "body": body},
            status == 400 and "-1" in json_value(body),
            status,
        )

        # ---------- tokenize cases ----------
        for case in tokenize_cases:
            text = case["text"]
            add_special = case["add_special"]
            parse_special = case["parse_special"]
            expected_ids = case["expected_ids"]
            payload = {"content": text, "add_special": add_special, "parse_special": parse_special}
            status, body = post_json(port, "/tokenize", payload)
            actual_ids = body.get("tokens") if isinstance(body, dict) else body
            passed = status == 200 and actual_ids == expected_ids
            extra = {}

            if add_special and parse_special:
                default_status, default_body = post_json(port, "/tokenize", {"content": text})
                default_ids = default_body.get("tokens") if isinstance(default_body, dict) else default_body
                extra["default_call"] = {
                    "request": {"content": text},
                    "actual": default_ids,
                    "pass": default_status == 200 and default_ids == expected_ids,
                }
                passed = passed and extra["default_call"]["pass"]

            if case.get("check_pieces"):
                expected_pieces = case.get("expected_pieces")
                piece_status, piece_body = post_json(
                    port, "/tokenize", dict(payload, with_pieces=True)
                )
                actual_pieces = piece_body.get("tokens") if isinstance(piece_body, dict) else piece_body
                expected_entries = [{"id": i, "piece": p} for i, p in zip(expected_ids, expected_pieces)]
                extra["pieces"] = {
                    "request": dict(payload, with_pieces=True),
                    "expected": expected_entries,
                    "actual": actual_pieces,
                    "pass": piece_status == 200 and actual_pieces == expected_entries,
                }
                passed = passed and extra["pieces"]["pass"]

            record(
                case["id"], "tokenize", case["category"], case["description"], payload,
                {"tokens": expected_ids}, {"tokens": actual_ids}, passed, status, extra,
            )

        # ---------- detokenize cases ----------
        for case in detokenize_cases:
            if "from_tokenize" in case:
                source = tokenize_by_id[case["from_tokenize"]]
                ids = source["expected_ids"]
                input_ref = {"from_tokenize": case["from_tokenize"], "ids": ids}
            else:
                ids = case["ids"]
                input_ref = {"ids": ids}
            skip = case["skip_special_tokens"]
            payload = {"tokens": ids, "skip_special_tokens": skip}
            status, body = post_json(port, "/detokenize", payload)
            actual_text = body.get("content") if isinstance(body, dict) else body
            passed = status == 200 and actual_text == case["expected_text"]
            extra = {}
            if skip:
                default_status, default_body = post_json(port, "/detokenize", {"tokens": ids})
                default_text = default_body.get("content") if isinstance(default_body, dict) else default_body
                extra["default_call"] = {
                    "request": {"tokens": ids},
                    "actual": default_text,
                    "pass": default_status == 200 and default_text == case["expected_text"],
                }
                passed = passed and extra["default_call"]["pass"]
            record(
                case["id"], "detokenize", case["category"], case["description"],
                dict(input_ref, skip_special_tokens=skip),
                {"content": case["expected_text"]}, {"content": actual_text}, passed, status, extra,
            )

        # ---------- explicit plain-text round trips ----------
        plain_texts = [
            "hello world",
            "中文分词测试",
            "GhostAneEmbed 在 Apple Silicon 上运行 EmbeddingGemma 2。",
            "Hello, 世界! 🌍",
            "  leading   trailing  ",
            "line1\n\tline2\n",
            "",
        ]
        for index, text in enumerate(plain_texts):
            tok_status, tok_body = post_json(port, "/tokenize", {"content": text})
            ids = tok_body.get("tokens") if isinstance(tok_body, dict) else tok_body
            if tok_status == 200:
                detok_status, detok_body = post_json(port, "/detokenize", {"tokens": ids})
            else:
                detok_status, detok_body = 0, {}
            decoded = detok_body.get("content") if isinstance(detok_body, dict) else detok_body
            record(
                "roundtrip-%d" % index, "roundtrip", "roundtrip",
                "Default /tokenize then default /detokenize restores the exact input text",
                {"content": text},
                {"content": text},
                {"tokens": ids, "content": decoded},
                tok_status == 200 and detok_status == 200 and decoded == text,
                [tok_status, detok_status],
            )

        process.send_signal(signal.SIGTERM)
        try:
            exit_code = process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            exit_code = process.wait(timeout=5)
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=5)
        service_log.close()

    service_log_text = service_log_path.read_text(encoding="utf-8", errors="replace")

    # ---------- unloaded service (no -m) ----------
    unloaded_port = free_port()
    unloaded_args = [binary, "--host", "127.0.0.1", "--port", str(unloaded_port)]
    unloaded = subprocess.Popen(unloaded_args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        if wait_for_listen(unloaded_port, unloaded):
            health_status, health_body = http_call(unloaded_port, "GET", "/health")
            tok_status, tok_body = post_json(unloaded_port, "/tokenize", {"content": "hello"})
            detok_status, detok_body = post_json(unloaded_port, "/detokenize", {"tokens": [2, 1]})
            unloaded.send_signal(signal.SIGTERM)
            try:
                unloaded_exit = unloaded.wait(timeout=5)
            except subprocess.TimeoutExpired:
                unloaded.kill()
                unloaded_exit = unloaded.wait(timeout=5)
            unloaded_output = unloaded.stdout.read() if unloaded.stdout else ""
            record(
                "unloaded-health", "readiness", "no-model",
                "Without -m the service shell still starts and reports not_loaded",
                {"command": unloaded_args, "request": "GET /health"},
                {"http_status": 503, "status": "not_loaded", "exit_code": 0},
                {"http_status": health_status, "body": health_body, "exit_code": unloaded_exit, "log": unloaded_output},
                health_status == 503 and isinstance(health_body, dict) and health_body.get("status") == "not_loaded"
                and unloaded_exit == 0,
                health_status,
            )
            record(
                "unloaded-tokenize", "rejection", "no-model",
                "/tokenize without -m returns 503 with a diagnostic",
                {"command": unloaded_args, "request": {"method": "POST", "path": "/tokenize", "body": {"content": "hello"}}},
                {"http_status": 503, "error_contains": "tokenizer not loaded"},
                {"http_status": tok_status, "body": tok_body},
                tok_status == 503 and "tokenizer not loaded" in json_value(tok_body),
                tok_status,
            )
            record(
                "unloaded-detokenize", "rejection", "no-model",
                "/detokenize without -m returns 503 with a diagnostic",
                {"command": unloaded_args, "request": {"method": "POST", "path": "/detokenize", "body": {"tokens": [2, 1]}}},
                {"http_status": 503, "error_contains": "tokenizer not loaded"},
                {"http_status": detok_status, "body": detok_body},
                detok_status == 503 and "tokenizer not loaded" in json_value(detok_body),
                detok_status,
            )
        else:
            record("unloaded-service", "readiness", "no-model", "Start service without -m",
                   {"command": unloaded_args}, {"listening": True}, {"listening": False}, False, None)
    finally:
        if unloaded.poll() is None:
            unloaded.kill()
            unloaded.wait(timeout=5)

    # ---------- CLI diagnostics for missing and malformed resources ----------
    nonexistent = "/tmp/ghostane-evidence-missing-%d.gguf" % os.getpid()
    try:
        os.unlink(nonexistent)
    except FileNotFoundError:
        pass
    cli_missing = run_cli(binary, ["-m", nonexistent, "--port", str(free_port())])
    record(
        "cli-missing-resource", "rejection", "cli",
        "-m pointing at a missing GGUF file fails with a diagnostic naming the path",
        {"args": cli_missing["command"]},
        {"exit_code_nonzero": True, "output_contains": [nonexistent, "cannot open model file"]},
        {"exit_code": cli_missing["exit_code"], "output": cli_missing["output"]},
        cli_missing["exit_code"] != 0 and nonexistent in cli_missing["output"] and "cannot open model file" in cli_missing["output"],
        cli_missing["exit_code"],
    )
    with tempfile.NamedTemporaryFile("w", suffix=".gguf", delete=False) as handle:
        handle.write("this is not a gguf file\n")
        plain_file = handle.name
    try:
        cli_plain = run_cli(binary, ["-m", plain_file, "--port", str(free_port())])
        record(
            "cli-non-gguf", "rejection", "cli",
            "-m pointing at a non-GGUF file fails with a diagnostic",
            {"args": cli_plain["command"]},
            {"exit_code_nonzero": True, "output_contains": [plain_file, "not a GGUF file"]},
            {"exit_code": cli_plain["exit_code"], "output": cli_plain["output"]},
            cli_plain["exit_code"] != 0 and plain_file in cli_plain["output"] and "not a GGUF file" in cli_plain["output"],
            cli_plain["exit_code"],
        )
    finally:
        os.unlink(plain_file)
    with tempfile.TemporaryDirectory(prefix="ghostane-evidence-dir-") as temp_dir:
        cli_dir = run_cli(binary, ["-m", temp_dir, "--port", str(free_port())])
        record(
            "cli-directory-not-supported", "rejection", "cli",
            "-m pointing at a directory (no tokenizer.json support in T02) fails clearly",
            {"args": cli_dir["command"]},
            {"exit_code_nonzero": True, "output_contains": [temp_dir, "is a directory"]},
            {"exit_code": cli_dir["exit_code"], "output": cli_dir["output"]},
            cli_dir["exit_code"] != 0 and temp_dir in cli_dir["output"] and "is a directory" in cli_dir["output"],
            cli_dir["exit_code"],
        )

    def bad_gguf_case(item_id: str, description: str, data: bytes, needles: list[str]):
        with tempfile.NamedTemporaryFile("wb", suffix=".gguf", delete=False) as handle:
            handle.write(data)
            temp_path = handle.name
        try:
            result = run_cli(binary, ["-m", temp_path, "--port", str(free_port())])
            record(
                item_id, "rejection", "cli", description,
                {"args": result["command"], "input_bytes": len(data)},
                {"exit_code_nonzero": True, "output_contains": needles},
                {"exit_code": result["exit_code"], "output": result["output"]},
                result["exit_code"] != 0 and all(needle in result["output"] for needle in needles),
                result["exit_code"],
            )
        finally:
            os.unlink(temp_path)

    bad_gguf_case(
        "cli-truncated-gguf", "Truncated GGUF header fails with an EOF diagnostic",
        b"GGUF" + gguf_u32(3) + gguf_u64(0) + gguf_u64(4) + b"\x99",
        ["unexpected end of file"],
    )
    bad_gguf_case(
        "cli-missing-tokenizer-tokens",
        "GGUF with tokenizer.ggml.model but no tokenizer.ggml.tokens",
        make_gguf(
            gguf_key_string("general.name", "missing-tokenizer")
            + gguf_key_string("tokenizer.ggml.model", "gemma4")
            + gguf_key_string("tokenizer.ggml.tokens2", "typo")
            + gguf_key_bool("tokenizer.ggml.add_bos_token", True),
            4,
        ),
        ["tokenizer.ggml.tokens"],
    )
    tiny_tokens = ["<pad>", "<eos>", "<bos>", "<unk>", "▁", "a", "b", "ab"]
    bad_gguf_case(
        "cli-unsupported-tokenizer-model",
        "GGUF whose tokenizer.ggml.model is not gemma4",
        make_gguf(
            gguf_key_string("tokenizer.ggml.model", "llama")
            + gguf_key_string_array("tokenizer.ggml.tokens", tiny_tokens)
            + gguf_key_i32_array("tokenizer.ggml.token_type", [3, 3, 3, 3, 1, 1, 1, 1])
            + gguf_key_string_array("tokenizer.ggml.merges", ["a b"]),
            4,
        ),
        ["unsupported tokenizer model", "gemma4"],
    )
    bad_gguf_case(
        "cli-bad-merge",
        "GGUF merge referencing a token absent from the vocabulary",
        make_gguf(
            gguf_key_string("tokenizer.ggml.model", "gemma4")
            + gguf_key_string_array("tokenizer.ggml.tokens", tiny_tokens)
            + gguf_key_i32_array("tokenizer.ggml.token_type", [3, 3, 3, 3, 1, 1, 1, 1])
            + gguf_key_string_array("tokenizer.ggml.merges", ["a missing-token"])
            + gguf_key_i32("tokenizer.ggml.bos_token_id", 2)
            + gguf_key_i32("tokenizer.ggml.eos_token_id", 1)
            + gguf_key_bool("tokenizer.ggml.add_bos_token", True),
            7,
        ),
        ["merge", "unknown token"],
    )
    bad_gguf_case(
        "cli-token-type-mismatch",
        "GGUF token_type length does not match tokens length",
        make_gguf(
            gguf_key_string("tokenizer.ggml.model", "gemma4")
            + gguf_key_string_array("tokenizer.ggml.tokens", tiny_tokens)
            + gguf_key_i32_array("tokenizer.ggml.token_type", [3, 3, 3])
            + gguf_key_string_array("tokenizer.ggml.merges", ["a b"]),
            4,
        ),
        ["token_type"],
    )

    model_stat_after = model.stat()
    source_unchanged = (
        model_stat_before.st_size == model_stat_after.st_size
        and model_stat_before.st_mtime_ns == model_stat_after.st_mtime_ns
    )

    metadata = {
        "schema": "ghostane.gemma_tokenizer_evidence.v1",
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "task": "T02 Gemma 文本分词往返",
        "environment": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "uname": " ".join(os.uname()),
            "device_execution": "host CPU (tokenizer only; no ANE inference performed or claimed)",
            "actual_profile": "not applicable: tokenizer-only stage, no inference model loaded",
            "health_status_with_tokenizer": 503,
        },
        "binary": {
            "path": binary,
            "sha256": binary_sha,
            "version_output": version_run.stdout.strip(),
        },
        "service": {
            "argv": service_args,
            "log": service_log_text,
            "exit_code": exit_code,
        },
        "model_source": {
            "path": str(model),
            "bytes": model_stat_before.st_size,
            "sha256": model_sha,
            "mtime_ns_before": model_stat_before.st_mtime_ns,
            "mtime_ns_after": model_stat_after.st_mtime_ns,
            "source_unchanged": source_unchanged,
            "read_only": True,
        },
        "official_reference": reference,
        "cases_file": {"path": str(args.cases), "sha256": cases_sha},
        "summary": {
            "total": len(items),
            "passed": sum(1 for item in items if item["pass"]),
            "failed": sum(1 for item in items if not item["pass"]),
            "tokenize_cases": len(tokenize_cases),
            "detokenize_cases": len(detokenize_cases),
        },
        "items": items,
    }
    (args.out_dir / "actual.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    # ---------- report.md ----------
    BT = chr(96)
    FENCE = BT * 3
    lines: list[str] = []
    lines.append("# T02 · Gemma 文本分词往返 · 可复现证据")
    lines.append("")
    lines.append("本报告由 " + BT + "tools/gemma_tokenizer_reference/collect_evidence.py" + BT +
                 " 驱动真实原生进程 " + BT + "ghost-ane-embed -m <model.gguf>" + BT +
                 "，通过公开 HTTP 接口逐项采集实际结果，并与固定版本的官方 " +
                 BT + "google/embeddinggemma-2" + BT + " tokenizer 参考逐项比较生成。")
    lines.append("")
    lines.append("## 输入版本、配置与环境")
    lines.append("")
    lines.append("- 官方参考模型: " + md_inline(reference["model"] + "@" + reference["revision"]))
    lines.append("- 官方 tokenizer.json sha256: " + md_inline(reference["tokenizer_json_sha256"]))
    lines.append("- 官方 tokenizer_config.json sha256: " + md_inline(reference["tokenizer_config_sha256"]))
    lines.append("- 官方参考库: " + md_inline("tokenizers==" + reference["tokenizers_version"]) +
                 "（仅用于外部独立生成 cases.json，验证运行时不需要 Python 包）")
    lines.append("- 官方分词调用: " + md_inline(reference["tokenize_call"]))
    lines.append("- 官方解码调用: " + md_inline(reference["decode_call"]))
    lines.append("- 实际权重源（只读）: " + md_inline(str(model)) + "，size=" + str(model_stat_before.st_size) +
                 " bytes，sha256=" + md_inline(model_sha))
    lines.append("- 原生二进制: " + md_inline(binary) + "，sha256=" + md_inline(binary_sha) +
                 "，版本: " + md_inline(version_run.stdout.strip()))
    lines.append("- 启动命令: " + md_inline(" ".join(service_args)))
    lines.append("- 实际档位: tokenizer-only；未加载推理模型；/health 返回 503 " + md_inline("not_loaded") +
                 "（不冒充 T03 推理就绪）")
    lines.append("- 设备: 宿主 CPU 执行分词（" + platform.platform() + " / " + platform.machine() +
                 "）；本工单不声称任何 ANE 计算")
    lines.append("- 采集时间 (UTC): " + md_inline(metadata["generated_at_utc"]))
    lines.append("- 源文件只读检查: size/mtime before=after -> " + md_inline(source_unchanged))
    lines.append("- 服务日志:")
    lines.append("")
    lines.append(FENCE + "text")
    lines.append(service_log_text.rstrip())
    lines.append(FENCE)
    lines.append("")
    summary = metadata["summary"]
    lines.append("## 汇总")
    lines.append("")
    lines.append("- 总检查项: " + str(summary["total"]) + "，通过: " + str(summary["passed"]) +
                 "，失败: " + str(summary["failed"]))
    lines.append("- 官方 /tokenize 用例: " + str(summary["tokenize_cases"]) + "（含 with_pieces 与默认参数调用）")
    lines.append("- 官方 /detokenize 用例: " + str(summary["detokenize_cases"]) +
                 "（含 skip_special_tokens true/false 与默认参数调用）")
    lines.append("- cases.json sha256: " + md_inline(cases_sha) + "；逐项完整实际值另见 " + md_inline("actual.json"))
    lines.append("")

    sections = [
        ("tokenize", "一、/tokenize 逐项结果（输入 → 预期 token ids vs 实际 token ids）"),
        ("detokenize", "二、/detokenize 逐项结果（输入 token ids → 预期文本 vs 实际文本）"),
        ("roundtrip", "三、明文往返（默认 /tokenize → 默认 /detokenize 还原原文）"),
        ("health", "四、就绪语义"),
        ("rejection", "五、拒绝与缺资源/坏资源诊断"),
        ("readiness", "六、未加载模型的服务壳"),
    ]
    for kind, title in sections:
        subset = [item for item in items if item["kind"] == kind]
        if not subset:
            continue
        lines.append("## " + title)
        lines.append("")
        for item in subset:
            verdict = "PASS" if item["pass"] else "FAIL"
            lines.append("### " + md_inline(item["id"]) + " — " + verdict)
            lines.append("")
            lines.append("- 类别: " + md_inline(item["category"]) + "；" + item["description"])
            if item.get("status") is not None:
                lines.append("- HTTP/进程状态: " + md_inline(item["status"]))
            if kind == "tokenize":
                payload = item["input"]
                lines.append("- 请求: " + json_value(payload))
                lines.append(md_value("预期 tokens", item["expected"]["tokens"]))
                lines.append(md_value("实际 tokens", item["actual"]["tokens"]))
                if "default_call" in item:
                    lines.append("- 默认参数请求: " + json_value(item["default_call"]["request"]))
                    lines.append(md_value("默认调用 预期 tokens", item["expected"]["tokens"]))
                    lines.append(md_value("默认调用 实际 tokens", item["default_call"]["actual"]))
                    lines.append("- 默认调用判定: " + md_inline("PASS" if item["default_call"]["pass"] else "FAIL"))
                if "pieces" in item:
                    lines.append("- with_pieces=true 请求: " + json_value(item["pieces"]["request"]))
                    lines.append(md_value("预期 pieces", item["pieces"]["expected"]))
                    lines.append(md_value("实际 pieces", item["pieces"]["actual"]))
                    lines.append("- with_pieces 判定: " + md_inline("PASS" if item["pieces"]["pass"] else "FAIL"))
                lines.append("- 判定: " + md_inline(verdict))
            elif kind == "detokenize":
                lines.append("- 请求选项: skip_special_tokens=" + json_value(item["input"]["skip_special_tokens"]))
                if "from_tokenize" in item["input"]:
                    lines.append("- 输入 token ids 来源: tokenize 用例 " + md_inline(item["input"]["from_tokenize"]))
                lines.append(md_value("输入 token ids", item["input"]["ids"]))
                lines.append(md_value("预期文本", item["expected"]["content"]))
                lines.append(md_value("实际文本", item["actual"]["content"]))
                if "default_call" in item:
                    lines.append("- 默认参数请求: skip_special_tokens 省略（默认 true）")
                    lines.append(md_value("默认调用 预期文本", item["expected"]["content"]))
                    lines.append(md_value("默认调用 实际文本", item["default_call"]["actual"]))
                    lines.append("- 默认调用判定: " + md_inline("PASS" if item["default_call"]["pass"] else "FAIL"))
                lines.append("- 判定: " + md_inline(verdict))
            elif kind == "roundtrip":
                lines.append(md_value("输入文本", item["input"]["content"]))
                lines.append(md_value("实际 tokens", item["actual"]["tokens"]))
                lines.append(md_value("预期还原文本", item["expected"]["content"]))
                lines.append(md_value("实际还原文本", item["actual"]["content"]))
                lines.append("- 判定: " + md_inline(verdict))
            else:
                lines.append("- 输入: " + json_value(item["input"]))
                lines.append(md_value("预期", item["expected"]))
                lines.append(md_value("实际", item["actual"]))
                lines.append("- 判定: " + md_inline(verdict))
            lines.append("")
    (args.out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")

    print("collected %d checks: %d passed, %d failed" % (summary["total"], summary["passed"], summary["failed"]))
    print("wrote", args.out_dir / "actual.json")
    print("wrote", args.out_dir / "report.md")
    return 0 if summary["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
