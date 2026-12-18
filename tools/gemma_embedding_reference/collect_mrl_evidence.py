#!/usr/bin/env python3
"""Collect reproducible T06 evidence for MRL dimensions and index signatures (stdlib only)."""

import argparse
import hashlib
import json
import math
import os
import platform
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from collect_evidence import (  # noqa: E402
    collect_h11ane,
    command_output,
    cosine,
    http_request,
    l2_norm,
    reserve_free_port,
    sample_ioreg_for_pid,
    sha256_file,
    stop_service,
    wait_port,
)

BT = chr(96)
MODEL_ID = "embeddinggemma-2"
MODEL_REVISION = "f9972ac22e696a105c482202646979e33e4b5a1e"
DIMENSIONS = [128, 256, 512, 768]
EXPECTED_COMPONENT_HASHES = {
    "EmbeddingGemma2Text.mlpackage/Manifest.json": "d1e7de8b974456250e398a86cdb62b9c2bfc6fd41bc63da63c311a3a386d1dc3",
    "EmbeddingGemma2Text.mlpackage/Data/com.apple.CoreML/model.mlmodel": "2f6f3333c9c6e6ac6d5fc15c7c8cb0c866c463cf34ad75b1cf0fd44355d6d430",
    "EmbeddingGemma2Text.mlpackage/Data/com.apple.CoreML/weights/weight.bin": "44cdb8da93ec8c128e4a00972179a9551773a3c14b7db06374fa79deca01583d",
    "embeddings.bf16": "56ebbdbfd706c827f3fae1d97aa39135c7ddc0f1e6d9b12f8565f84bbfbda877",
    "tokenizer.json": "4d777ef5bdc1aa36227abdfb77c3e49e7b9c892d16e1b6bda41c393504828be4",
}


def code(value):
    return BT + str(value) + BT


def component_hashes(model_dir: Path) -> dict:
    result = {}
    for relative in sorted(EXPECTED_COMPONENT_HASHES):
        path = model_dir / relative
        if not path.is_file():
            raise SystemExit(f"missing read-only model source file: {path}")
        result[relative] = sha256_file(path)
    return result


def source_fingerprint(components: dict) -> str:
    preimage = "GhostAneEmbed|weight-source-v1|" + "|".join(
        f"{name}={components[name]}" for name in sorted(components))
    return hashlib.sha256(preimage.encode("utf-8")).hexdigest()


def signature_preimage(dimension: int, fingerprint: str) -> str:
    return ("GhostAneEmbed|index-signature-v1|model=embeddinggemma-2|"
            f"dimensions={dimension}|normalization=l2|weight_source_sha256={fingerprint}|"
            "profile=fp16|compute_units=cpuAndNeuralEngine")


def expected_signature(dimension: int, fingerprint: str) -> str:
    return hashlib.sha256(signature_preimage(dimension, fingerprint).encode("utf-8")).hexdigest()


def expected_metadata(components: dict) -> dict:
    fingerprint = source_fingerprint(components)
    signatures = {str(dim): expected_signature(dim, fingerprint) for dim in DIMENSIONS}
    return {
        "object": "model",
        "id": MODEL_ID,
        "model": MODEL_ID,
        "owned_by": "ghostane",
        "context_length": 64,
        "modalities": ["text"],
        "output_dimensions": 768,
        "mrl_dimensions": DIMENSIONS,
        "normalization": "l2",
        "profile": "fp16",
        "compute_units": "cpuAndNeuralEngine",
        "function": "embed_64",
        "bucket_tokens": 64,
        "weight_source_sha256": fingerprint,
        "weight_source_files": components,
        "index_signature_algorithm": "sha256",
        "index_signature_scheme": "GhostAneEmbed|index-signature-v1",
        "index_signature": signatures["768"],
        "index_signature_preimage": signature_preimage(768, fingerprint),
        "index_signatures": signatures,
    }


def fields_match(expected: dict, actual: dict, prefix: str):
    rows = []
    for key, expected_value in expected.items():
        actual_value = actual.get(key) if isinstance(actual, dict) else None
        passed = actual_value == expected_value
        rows.append({
            "id": f"{prefix}.{key}",
            "endpoint": prefix,
            "field": key,
            "expected": expected_value,
            "actual": actual_value,
            "passed": passed,
        })
    return rows


def start_process(binary: Path, args, log_path: Path):
    log_file = log_path.open("wb")
    process = subprocess.Popen([str(binary), *args], stdout=log_file, stderr=subprocess.STDOUT)
    return process, log_file


def probe_unloaded(binary: Path, log_path: Path):
    port = reserve_free_port()
    process, log_file = start_process(binary, ["--host", "127.0.0.1", "--port", str(port)], log_path)
    accepted = wait_port(port, process, 10.0)
    record = {"argv_role": "no -m (unloaded service shell)", "port": port, "port_accepted": accepted, "items": []}
    if accepted:
        for method, path, body, expected in [
            ("GET", "/health", "", "HTTP 503 status not_loaded"),
            ("GET", "/props", "", "HTTP 503 status not_loaded ready=false and no index_signature"),
            ("GET", "/v1/models", "", "HTTP 503 status not_loaded ready=false and no index_signature"),
            ("POST", "/v1/embeddings", json.dumps({"input": "hello world", "dimensions": 128}),
             "HTTP 503; inference not available before a model is loaded"),
        ]:
            status, raw, parsed = http_request(port, method, path, body, timeout=3.0)
            if path == "/health":
                passed = status == 503 and isinstance(parsed, dict) and parsed.get("status") == "not_loaded"
            elif path in ("/props", "/v1/models"):
                passed = (status == 503 and isinstance(parsed, dict) and parsed.get("status") == "not_loaded" and
                          parsed.get("ready") is False and "index_signature" not in (raw or ""))
            else:
                passed = status == 503
            record["items"].append({
                "id": f"unloaded.{method} {path}",
                "request": f"{method} {path}" + (f" body={body}" if body else ""),
                "expected": expected,
                "actual": {"http_status": status, "body": raw},
                "passed": passed,
            })
    record["exit_code"] = stop_service(process, log_file)
    record["passed"] = bool(accepted and record["exit_code"] == 0 and all(i["passed"] for i in record["items"]))
    return record


def observe_startup(process, port: int, started: float, timeout_s: float = 360.0):
    record = {
        "port_accepted": False,
        "loading_health_503_samples": 0,
        "loading_probes": [],
        "ready_health": None,
        "ready_after_ms": None,
        "timed_out": False,
    }
    accepted = wait_port(port, process, timeout_s)
    record["port_accepted"] = accepted
    if not accepted:
        record["timed_out"] = True
        return record
    probes_done = False
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        status, raw, parsed = http_request(port, "GET", "/health", timeout=2.0)
        if status is None:
            if process.poll() is not None:
                record["timed_out"] = True
                return record
            time.sleep(0.005)
            continue
        if status == 503 and isinstance(parsed, dict) and parsed.get("status") == "loading":
            record["loading_health_503_samples"] += 1
            if not probes_done:
                probes_done = True
                for method, path, body, needle in [
                    ("GET", "/props", "", "\"status\":\"loading\""),
                    ("GET", "/v1/models", "", "\"status\":\"loading\""),
                    ("POST", "/v1/embeddings", json.dumps({"input": "hello world", "dimensions": 128}),
                     "model is loading"),
                ]:
                    p_status, p_raw, _ = http_request(port, method, path, body, timeout=2.0)
                    passed = p_status == 503 and needle in (p_raw or "")
                    if path in ("/props", "/v1/models"):
                        passed = passed and "\"ready\":false" in (p_raw or "")
                    record["loading_probes"].append({
                        "id": f"loading.{method} {path}",
                        "request": f"{method} {path}" + (f" body={body}" if body else ""),
                        "expected": f"HTTP 503 status loading ready=false ({needle})",
                        "actual": {"http_status": p_status, "body": p_raw},
                        "passed": passed,
                    })
            time.sleep(0.005)
            continue
        if status == 200 and isinstance(parsed, dict) and parsed.get("status") == "ok":
            record["ready_health"] = {"http_status": status, "body": raw}
            record["ready_after_ms"] = round((time.monotonic() - started) * 1000.0, 1)
            return record
        time.sleep(0.01)
    record["timed_out"] = True
    return record


def parse_embedding_response(status, raw, parsed, expected_dim: int):
    result = {
        "http_status": status,
        "body_prefix": (raw or "")[:200],
        "valid": False,
    }
    if status != 200 or not isinstance(parsed, dict):
        return result
    result["model"] = parsed.get("model")
    result["object"] = parsed.get("object")
    result["dimensions"] = parsed.get("dimensions")
    result["normalization"] = parsed.get("normalization")
    result["index_signature"] = parsed.get("index_signature")
    result["usage"] = parsed.get("usage")
    data = parsed.get("data")
    if not isinstance(data, list) or len(data) != 1 or not isinstance(data[0], dict):
        return result
    entry = data[0]
    embedding = entry.get("embedding")
    result["data_length"] = len(data)
    result["index"] = entry.get("index")
    result["data_object"] = entry.get("object")
    result["has_encoding_format_field"] = "encoding_format" in entry
    result["embedding_dim"] = len(embedding) if isinstance(embedding, list) else None
    result["finite"] = isinstance(embedding, list) and all(
        isinstance(v, (int, float)) and math.isfinite(float(v)) for v in embedding)
    if result["finite"]:
        result["embedding"] = [float(v) for v in embedding]
        result["l2_norm"] = l2_norm(embedding)
    result["valid"] = bool(result.get("data_length") == 1 and result.get("index") == 0 and
                           result.get("data_object") == "embedding" and
                           result.get("embedding_dim") == expected_dim and result.get("finite"))
    return result


def embed_request(port: int, payload: dict, expected_dim: int):
    body = json.dumps(payload, ensure_ascii=False)
    started = time.perf_counter()
    status, raw, parsed = http_request(port, "POST", "/v1/embeddings", body)
    latency_ms = (time.perf_counter() - started) * 1000.0
    return parse_embedding_response(status, raw, parsed, expected_dim), raw, body, latency_ms


def truncate_normalize(vector, dim: int):
    leading = [float(v) for v in vector[:dim]]
    norm = l2_norm(leading)
    return [v / norm for v in leading]


def service_log_info(log_text: str) -> dict:
    lines = log_text.splitlines()
    return {
        "loaded_line": next((line for line in lines if "embedding model loaded:" in line), ""),
        "cache_line": next((line for line in lines if "compiled Core ML model cache:" in line), ""),
        "compute_plan_line": next((line for line in lines if "compute plan:" in line), ""),
        "ready_line": next((line for line in lines if "embedding engine ready:" in line), ""),
    }


def prepare_variant(model_dir: Path, temp_root: Path) -> dict:
    package_name = "EmbeddingGemma2Text.mlpackage"
    os.symlink(model_dir / package_name, temp_root / package_name)
    os.symlink(model_dir / "tokenizer.json", temp_root / "tokenizer.json")
    destination = temp_root / "embeddings.bf16"
    shutil.copyfile(model_dir / "embeddings.bf16", destination)
    with destination.open("r+b") as handle:
        handle.seek(-1, os.SEEK_END)
        original = handle.read(1)
        handle.seek(-1, os.SEEK_END)
        handle.write(bytes([original[0] ^ 0xFF]))
    return {"dir": str(temp_root), "modified_file": "embeddings.bf16", "original_last_byte": original[0],
            "modified_last_byte": original[0] ^ 0xFF}


def build_report(actual: dict) -> str:
    env = actual["environment"]
    meta = actual["expected_metadata"]
    lines = [
        "# T06 维度与索引签名证据（真实 Core ML / ANE 服务）",
        "",
        "- 工单：GhostAneEmbed #7 [T06] 维度与索引签名（父项 Home Repo #13；用户故事 16、18）",
        f"- 分支 / 派单基准：{code(actual['branch'])} / {code(actual['baseline'])}",
        f"- 采集时间：{actual['collected_at']}",
        f"- 主机：{env['machine']} / {env['os']} / binary sha256 {code(env['binary_sha256'])}",
        "- 原生 C++20 / Objective-C++ Core ML 引擎进程；运行时零 Python 依赖（Python 仅用于外部官方参考采集与本证据脚本）",
        "",
        "## 输入版本、配置与实际档位",
        "",
        f"- 官方参考模型：{code(actual['reference']['model_id'])} @ {code(actual['reference']['model_revision'])}",
        f"- T03 全维参考：{code('cases.json')} sha256 {code(actual['reference']['cases_sha256'])}",
        f"- T06 MRL 官方参考：{code('mrl_cases.json')} sha256 {code(actual['reference']['mrl_cases_sha256'])}（外部 PyTorch FP32，9 cases × 4 维，768 维与 T03 cases.json 最大绝对差 {actual['reference']['mrl_768_max_abs_diff_vs_t03']}）",
        f"- 参考环境：{actual['reference']['reference']['profile']}（torch {actual['reference']['reference']['torch']} / transformers {actual['reference']['reference']['transformers']}，{actual['reference']['reference']['precision']}）",
        "- 模型：embeddinggemma-2；文本模态，短桶 64 tokens（embed_64），默认输出 768 维，MRL 可选 [128, 256, 512, 768]，归一化 l2。",
        "- 实际档位：fp16 ML Program（compute_precision FLOAT16），MLComputeUnitsCPUAndNeuralEngine；输出 float32 向量由宿主按官方 MRL 规则截断前 d 维并在 FP64 精度下重新 L2 归一化。",
        f"- 只读权重源指纹（SHA-256，覆盖 5 个只读源文件）：{code(meta['weight_source_sha256'])}",
        "",
        "| 只读源文件 | 实际 SHA-256 | 预期 SHA-256 | 结果 |",
        "| --- | --- | --- | --- |",
    ]
    for name in sorted(meta["weight_source_files"]):
        exp = EXPECTED_COMPONENT_HASHES[name]
        got = actual["source_components"][name]
        lines.append(f"| {code(name)} | {code(got)} | {code(exp)} | {'PASS' if got == exp else 'FAIL'} |")
    lines += [
        "",
        f"- 源目录只读哈希在服务与变体测试后复核保持不变：{actual['source_unchanged_after_runs']}",
        f"- 首次就绪启动耗时（缓存编译选择）：{actual['service']['startup']['ready_after_ms']} ms；加载期 /health 503 loading 采样 {actual['service']['startup']['loading_health_503_samples']} 次。",
        f"- 启动日志：{code(actual['service']['log']['loaded_line'])}",
        f"- 缓存：{code(actual['service']['log']['cache_line'])}",
        f"- Core ML compute plan 预检：{code(actual['service']['log']['compute_plan_line'])}",
        f"- 就绪日志：{code(actual['service']['log']['ready_line'])}",
        f"- 运行期 ANE 观测（ioreg H1xANELoadBalancer）：{actual['ane_runtime']['summary']}",
        f"- 硬件节点（ioreg H11ANEIn）：ANE cores={actual['ane_runtime']['h11ane'].get('ANEDevicePropertyNumANECores')}，architecture={actual['ane_runtime']['h11ane'].get('ANEDevicePropertyTypeANEArchitectureTypeStr')}，FirmwareLoaded={actual['ane_runtime']['h11ane'].get('FirmwareLoaded')}。",
        "",
        "## 索引签名口径",
        "",
        "- 权重源聚合：" + code("SHA256(GhostAneEmbed|weight-source-v1| + 按相对路径排序的 label=sha256 以 | 连接)") + " = " + code(meta["weight_source_sha256"]) + "。",
        "- 单维度签名：" + code("SHA256(GhostAneEmbed|index-signature-v1|model=embeddinggemma-2|dimensions=d|normalization=l2|weight_source_sha256=...|profile=fp16|compute_units=cpuAndNeuralEngine)") + "。",
        f"- 768 维签名 preimage 由 {code('/props')} 直接给出：{code(meta['index_signature_preimage'])}。",
        "",
        "| 维度 | 预期 index_signature（独立 hashlib） | /props 实际 | /v1/models 实际 | POST /v1/embeddings 响应实际 | 结果 |",
        "| ---: | --- | --- | --- | --- | --- |",
    ]
    sigs_actual = actual["signatures"]["actual"]
    for dim in DIMENSIONS:
        exp = meta["index_signatures"][str(dim)]
        got_props = sigs_actual["props"][str(dim)]
        got_models = sigs_actual["models"][str(dim)]
        got_response = sigs_actual["mrl_responses"].get(str(dim))
        ok = exp == got_props == got_models == got_response
        lines.append(f"| {dim} | {code(exp)} | {code(got_props)} | {code(got_models)} | {code(got_response)} | {'PASS' if ok else 'FAIL'} |")
    lines += [
        "",
        "## 就绪门控与模型能力（逐项输入 / 预期 / 实际）",
        "",
        "| 项 | 请求 | 预期 | 实际 HTTP / status / ready | 结果 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for item in actual["unloaded"]["items"] + actual["service"]["startup"]["loading_probes"]:
        parsed = item["actual"].get("body")
        lines.append(f"| {item['id']} | {code(item['request'])} | {item['expected']} | HTTP {item['actual']['http_status']} {code(str(parsed)[:140])} | {'PASS' if item['passed'] else 'FAIL'} |")
    lines += [
        "",
        "### GET /props 字段核对（就绪 200）",
        "",
        "| 字段 | 预期 | 实际 | 结果 |",
        "| --- | --- | --- | --- |",
    ]
    for row in actual["metadata_fields"]:
        if row["endpoint"] != "props":
            continue
        actual_preview = json.dumps(row["actual"], ensure_ascii=False)
        if len(actual_preview) > 180:
            actual_preview = actual_preview[:177] + "..."
        lines.append(f"| {code(row['field'])} | {code(str(row['expected'])[:180])} | {code(actual_preview)} | {'PASS' if row['passed'] else 'FAIL'} |")
    lines += [
        "",
        "### GET /v1/models 字段核对（就绪 200；object=list, data[0]=同一能力文档）",
        "",
        "| 字段 | 预期 | 实际 | 结果 |",
        "| --- | --- | --- | --- |",
    ]
    for row in actual["metadata_fields"]:
        if row["endpoint"] != "models":
            continue
        actual_preview = json.dumps(row["actual"], ensure_ascii=False)
        if len(actual_preview) > 180:
            actual_preview = actual_preview[:177] + "..."
        lines.append(f"| {code(row['field'])} | {code(str(row['expected'])[:180])} | {code(actual_preview)} | {'PASS' if row['passed'] else 'FAIL'} |")
    lines += [
        "",
        f"- GET /props 重复请求逐字节一致：{actual['service']['props_deterministic']}；GET /v1/models 重复请求逐字节一致：{actual['service']['models_deterministic']}。",
        f"- 重启真实服务进程后 /props 与首个进程逐字节一致：{actual['service']['restart_props_identical']}（重启就绪耗时 {actual['service']['restart_ready_after_ms']} ms）。",
        f"- 非 GET 方法（POST /props）：HTTP {actual['service']['post_props']['http_status']} {code(actual['service']['post_props']['body'])}，PASS={actual['service']['post_props']['passed']}。",
        "",
        "## MRL 128 / 256 / 512 / 768 对照官方 PyTorch FP32 参考（逐项输入 / 预期 / 实际）",
        "",
        f"- 门限：有限值；|L2 范数 - 1| <= 1e-5；对官方 MRL 参考 cosine >= {actual['reference']['reference']['cosine_min']}；响应携带对应维度签名。",
        f"- 实测最小余弦：{json.dumps(actual['summary']['min_cosine_by_dim'])}；36 项全部 PASS={actual['summary']['mrl_all_passed']}。",
        "",
        "| case | 输入（raw） | 请求维度 | 预期维度 / 预期余弦下限 | HTTP | 实际维度 | 实际 L2 范数 | 实际余弦 | max_abs_diff | 响应签名（前 16 hex） | 有限值 | usage(prompt/total) | 结果 |",
        "| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- | --- |",
    ]
    for r in actual["mrl_results"]:
        actual_data = r["actual"]
        usage = actual_data.get("usage") or {}
        lines.append(
            f"| {r['id']} | {code(r['input'][:80])} | {r['request']['dimensions']} | {r['expected']['embedding_dim']} / >= {r['expected']['cosine_min']} | "
            f"{actual_data.get('http_status')} | {actual_data.get('embedding_dim')} | {r['deviation'].get('l2_norm', 0):.9f} | "
            f"{r['deviation'].get('cosine_vs_official', -1):.9f} | {r['deviation'].get('max_abs_diff_vs_official', -1):.6f} | "
            f"{code(actual_data.get('index_signature', '')[:16])} | {actual_data.get('finite')} | {usage.get('prompt_tokens')}/{usage.get('total_tokens')} | {'PASS' if r['passed'] else 'FAIL'} |")
    lines += [
        "",
        "### 默认维度与截断关系",
        "",
        f"- 省略 dimensions：HTTP {actual['default_dimensions']['actual'].get('http_status')}，响应 dimensions={actual['default_dimensions']['actual'].get('dimensions')}，与显式 dimensions=768 向量逐值相等={actual['default_dimensions']['matches_explicit_768']}，签名正确={actual['default_dimensions']['signature_matches']}，PASS={actual['default_dimensions']['passed']}。",
        f"- 每个 case 的 d=128/256/512 实际向量等于实际 768 维向量前 d 维重新 L2 归一化（最大绝对差 <= 1e-5）：{actual['summary']['truncation_relation_all_passed']}（全局最大差 {actual['summary']['truncation_max_abs_diff']:.3e}）。",
        "",
        "## 非法维度拒绝与恢复（逐项输入 / 预期 / 实际）",
        "",
        "| 用例 | 请求 dimensions 字面量 | 预期 | 实际 HTTP | 实际错误 | 结果 |",
        "| --- | --- | --- | ---: | --- | --- |",
    ]
    for item in actual["invalid_dimensions"]:
        lines.append(f"| {item['id']} | {code(item['dimensions_literal'])} | {item['expected']} | {item['actual']['http_status']} | {code(item['actual']['body'][:140])} | {'PASS' if item['passed'] else 'FAIL'} |")
    lines += [
        "",
        f"- 拒绝全部发生后恢复：合法 dimensions=128 返回 HTTP {actual['recovery']['actual'].get('http_status')}，向量与拒绝前基线逐值相等={actual['recovery']['matches_baseline']}，签名正确={actual['recovery']['signature_matches']}，PASS={actual['recovery']['passed']}。",
        "",
        "## 源目录 / 维度变化导致签名确定性变化",
        "",
        f"- 替换源目录：在 {code(actual['source_change']['variant']['dir'])} 临时目录中，Core ML 包与 tokenizer 只读符号链接，复制 {code('embeddings.bf16')} 并翻转末字节（{actual['source_change']['variant']['original_last_byte']} → {actual['source_change']['variant']['modified_last_byte']}）；非破坏性，原始源目录未改动。",
        f"- 原始源目录指纹：{code(actual['expected_metadata']['weight_source_sha256'])}；变体源目录独立重算指纹：{code(actual['source_change']['expected']['weight_source_sha256'])}；实际 /props：{code(actual['source_change']['actual']['weight_source_sha256'])}；指纹变化={actual['source_change']['fingerprint_changed']}；5 个源文件中仅 embeddings.bf16 哈希变化={actual['source_change']['only_embeddings_changed']}。",
        "",
        "| 维度 | 原始签名 | 变体预期签名（独立 hashlib） | 变体实际 /props 签名 | 与原始不同 | 与预期一致 | 结果 |",
        "| ---: | --- | --- | --- | --- | --- | --- |",
    ]
    originals = actual["expected_metadata"]["index_signatures"]
    variants_expected = actual["source_change"]["expected"]["index_signatures"]
    variants_actual = actual["source_change"]["actual"]["index_signatures"]
    for dim in DIMENSIONS:
        d = str(dim)
        diff = originals[d] != variants_actual[d]
        match = variants_expected[d] == variants_actual[d]
        lines.append(f"| {dim} | {code(originals[d])} | {code(variants_expected[d])} | {code(variants_actual[d])} | {diff} | {match} | {'PASS' if diff and match else 'FAIL'} |")
    lines += [
        "",
        f"- 变体服务响应 POST /v1/embeddings dimensions=128 签名与变体 /props 一致：{actual['source_change']['response_signature_matches_variant_props']}。",
        f"- 时长与内存补充：首次就绪 {actual['service']['startup']['ready_after_ms']} ms；缓存命中重启 {actual['service']['restart_ready_after_ms']} ms；源变体（同一缓存目录）就绪 {actual['source_change']['ready_after_ms']} ms。",
        "",
        "## 汇总",
        "",
        f"- 检查项总数：{actual['summary']['checks_total']}；通过：{actual['summary']['checks_passed']}；失败：{actual['summary']['checks_failed']}。",
        "- 未覆盖：长文本桶 128–8192（T07）、批量输入（T08）、媒体模态、WeMM 签名（T25b）不在本工单范围。",
        f"- 总体结果：{'PASS' if actual['summary']['all_passed'] else 'FAIL'}。",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--reference-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--prefix", default="t06-dimensions-signature")
    parser.add_argument("--baseline", default="97853b6c893211c0920773f803d95b79354c8339b4e8e8d52c9e93c7b68b0ea0")
    parser.add_argument("--branch", default="issue/7-t06-dimensions-signature")
    args = parser.parse_args()

    binary = Path(args.binary).resolve()
    model_dir = Path(args.model_dir).resolve()
    cache_dir = Path(args.cache_dir).resolve()
    reference_dir = Path(args.reference_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.prefix

    mrl_path = reference_dir / "mrl_cases.json"
    mrl_manifest_path = reference_dir / "mrl_manifest.json"
    cases_path = reference_dir / "cases.json"
    mrl_manifest = json.loads(mrl_manifest_path.read_text(encoding="utf-8"))
    mrl_reference = json.loads(mrl_path.read_text(encoding="utf-8"))
    cases_reference = json.loads(cases_path.read_text(encoding="utf-8"))
    mrl_sha = sha256_file(mrl_path)
    if mrl_sha != mrl_manifest["cases_json"]["sha256"]:
        raise SystemExit("mrl_cases.json hash does not match mrl_manifest.json")
    if mrl_reference["model"]["id"] != "google/embeddinggemma-2" or mrl_reference["model"]["revision"] != MODEL_REVISION:
        raise SystemExit("MRL reference is not pinned to google/embeddinggemma-2 revision")
    for name in EXPECTED_COMPONENT_HASHES:
        official = mrl_reference["input_hashes"].get(name)
        if official is not None and official["sha256"] != EXPECTED_COMPONENT_HASHES[name]:
            raise SystemExit(f"reference input hash mismatch for {name}")

    components = component_hashes(model_dir)
    for name, expected in EXPECTED_COMPONENT_HASHES.items():
        if components[name] != expected:
            raise SystemExit(f"model source hash mismatch for {name}: {components[name]}")
    expected_meta = expected_metadata(components)

    reference_info = {
        "model_id": mrl_reference["model"]["id"],
        "model_revision": mrl_reference["model"]["revision"],
        "cases_sha256": sha256_file(cases_path),
        "mrl_cases_sha256": mrl_sha,
        "mrl_manifest_sha256": sha256_file(mrl_manifest_path),
        "mrl_768_max_abs_diff_vs_t03": mrl_reference["reference"]["t03_cases_json"]["max_abs_diff_768"],
        "reference": mrl_reference["reference"],
        "cases_count": len(mrl_reference["cases"]),
    }

    environment = {
        "machine": platform.machine(),
        "os": f"{command_output(['sw_vers', '-productVersion'])} (build {command_output(['sw_vers', '-buildVersion'])})",
        "hostname": platform.node(),
        "binary": str(binary),
        "binary_size": binary.stat().st_size,
        "binary_sha256": sha256_file(binary),
        "model_dir": str(model_dir),
        "cache_dir": str(cache_dir),
        "HOME": os.environ.get("HOME"),
        "CFFIXED_USER_HOME": os.environ.get("CFFIXED_USER_HOME"),
        "TMPDIR": os.environ.get("TMPDIR"),
        "python": platform.python_version(),
        "note": "Core ML internal caches use HOME; this run redirects HOME/CFFIXED_USER_HOME/TMPDIR to a local writable /tmp directory while the compiled model cache uses --cache-dir explicitly.",
    }

    all_checks = []

    # --- unloaded service shell ---
    unloaded_log = out_dir / f"{prefix}.service-unloaded.log"
    unloaded = probe_unloaded(binary, unloaded_log)
    all_checks.extend(unloaded["items"])

    # --- first ready service ---
    log_ready = out_dir / f"{prefix}.service-ready.log"
    port = reserve_free_port()
    service_args = ["-m", str(model_dir), "--host", "127.0.0.1", "--port", str(port), "--cache-dir", str(cache_dir)]
    started = time.monotonic()
    process, log_file = start_process(binary, service_args, log_ready)
    startup = observe_startup(process, port, started)
    all_checks.extend(startup["loading_probes"])
    if startup["ready_health"] is None:
        stop_service(process, log_file)
        print("service failed to become ready; see", log_ready)
        return 1

    props_status, props_raw, props = http_request(port, "GET", "/props")
    props_again_status, props_again_raw, _ = http_request(port, "GET", "/props")
    models_status, models_raw, models = http_request(port, "GET", "/v1/models")
    models_again_status, models_again_raw, _ = http_request(port, "GET", "/v1/models")
    post_props_status, post_props_raw, _ = http_request(port, "POST", "/props", "")

    props_entry = props if isinstance(props, dict) else {}
    models_entry = models.get("data", [{}])[0] if isinstance(models, dict) and isinstance(models.get("data"), list) and models.get("data") else {}
    metadata_fields = fields_match(expected_meta, props_entry, "props") + fields_match(expected_meta, models_entry, "models")
    models_wrapper_ok = bool(models_status == 200 and isinstance(models, dict) and models.get("object") == "list" and
                             isinstance(models.get("data"), list) and len(models["data"]) == 1)
    metadata_fields.append({
        "id": "models.wrapper", "endpoint": "models", "field": "object/data",
        "expected": {"object": "list", "data_length": 1},
        "actual": {"object": models.get("object") if isinstance(models, dict) else None,
                   "data_length": len(models.get("data", [])) if isinstance(models, dict) and isinstance(models.get("data"), list) else None},
        "passed": models_wrapper_ok,
    })
    all_checks.extend(metadata_fields)
    post_props = {"http_status": post_props_status, "body": post_props_raw,
                  "passed": post_props_status == 405 and "method not allowed" in (post_props_raw or "")}
    service_record = {
        "argv": service_args,
        "log_file": str(log_ready),
        "startup": startup,
        "props_status": props_status,
        "models_status": models_status,
        "props_deterministic": props_raw == props_again_raw and props_status == 200,
        "models_deterministic": models_raw == models_again_raw and models_status == 200,
        "post_props": post_props,
    }

    # --- MRL positive cases against official PyTorch reference ---
    mrl_results = []
    actual_vectors = {}
    min_cosine_by_dim = {str(d): 1.0 for d in DIMENSIONS}
    for case in mrl_reference["cases"]:
        actual_by_dim = {}
        for dim in DIMENSIONS:
            payload = {"input": case["input"], "dimensions": dim}
            actual, raw, body, latency_ms = embed_request(port, payload, dim)
            expected = {
                "embedding_dim": dim,
                "finite": True,
                "normalization": "l2",
                "l2_norm_abs_error_max": 1e-5,
                "cosine_min": mrl_reference["reference"]["cosine_min"],
                "dimensions": dim,
                "index_signature": expected_meta["index_signatures"][str(dim)],
                "usage": {"prompt_tokens": len(case["token_ids"]), "total_tokens": len(case["token_ids"])},
                "model": "embeddinggemma-2",
                "normalization_field": "l2",
            }
            official = case["mrl_embeddings"][str(dim)]
            deviation = {}
            if actual.get("valid"):
                deviation["cosine_vs_official"] = cosine(actual["embedding"], official)
                deviation["max_abs_diff_vs_official"] = max(abs(a - b) for a, b in zip(actual["embedding"], official))
                deviation["l2_norm"] = actual["l2_norm"]
                deviation["norm_abs_error"] = abs(actual["l2_norm"] - 1.0)
                actual_by_dim[dim] = actual["embedding"]
            usage = actual.get("usage") if isinstance(actual.get("usage"), dict) else {}
            passed = bool(
                actual.get("valid") and actual.get("model") == "embeddinggemma-2" and
                actual.get("object") == "list" and actual.get("index") == 0 and
                actual.get("data_object") == "embedding" and actual.get("dimensions") == dim and
                actual.get("normalization") == "l2" and actual.get("index_signature") == expected["index_signature"] and
                usage.get("prompt_tokens") == expected["usage"]["prompt_tokens"] and
                usage.get("total_tokens") == expected["usage"]["total_tokens"] and
                deviation.get("cosine_vs_official", -1.0) >= expected["cosine_min"] and
                deviation.get("norm_abs_error", 9.0) <= 1e-5 and
                not actual.get("has_encoding_format_field"))
            if deviation:
                min_cosine_by_dim[str(dim)] = min(min_cosine_by_dim[str(dim)], deviation["cosine_vs_official"])
            mrl_results.append({
                "id": f"{case['id']}-d{dim}",
                "case_id": case["id"],
                "input": case["input"],
                "token_ids": case["token_ids"],
                "request": payload,
                "request_body": body,
                "expected": expected,
                "actual": actual,
                "deviation": deviation,
                "latency_ms": round(latency_ms, 3),
                "passed": passed,
            })
        actual_vectors[case["id"]] = actual_by_dim

    truncation_checks = []
    max_trunc_diff = 0.0
    for case in mrl_reference["cases"]:
        by_dim = actual_vectors.get(case["id"], {})
        if 768 not in by_dim:
            truncation_checks.append({"id": case["id"], "passed": False, "max_abs_diff": None})
            continue
        for dim in [128, 256, 512]:
            if dim not in by_dim:
                truncation_checks.append({"id": case["id"], "dim": dim, "passed": False, "max_abs_diff": None})
                continue
            expected_vec = truncate_normalize(by_dim[768], dim)
            diff = max(abs(a - b) for a, b in zip(by_dim[dim], expected_vec))
            max_trunc_diff = max(max_trunc_diff, diff)
            truncation_checks.append({"id": case["id"], "dim": dim, "max_abs_diff": diff, "passed": diff <= 1e-5})
    all_checks.extend({"id": f"truncate.{c['id']}.d{c['dim']}", "expected": "max abs diff <= 1e-5 vs normalized 768 prefix",
                       "actual": c.get("max_abs_diff"), "passed": c["passed"]} for c in truncation_checks if "dim" in c)

    first_case = mrl_reference["cases"][0]
    default_actual, default_raw, _, _ = embed_request(port, {"input": first_case["input"]}, 768)
    explicit_768 = actual_vectors.get(first_case["id"], {}).get(768)
    default_record = {
        "request": {"input": first_case["input"]},
        "expected": {"dimensions": 768, "normalization": "l2",
                     "index_signature": expected_meta["index_signatures"]["768"], "embedding_equals_explicit_768": True},
        "actual": default_actual,
        "matches_explicit_768": bool(default_actual.get("embedding") == explicit_768),
        "signature_matches": default_actual.get("index_signature") == expected_meta["index_signatures"]["768"],
    }
    default_record["passed"] = bool(default_record["actual"].get("http_status") == 200 and
                                    default_record["actual"].get("dimensions") == 768 and
                                    default_record["actual"].get("normalization") == "l2" and
                                    default_record["matches_explicit_768"] and default_record["signature_matches"])
    all_checks.append({"id": "default_dimensions", "expected": default_record["expected"],
                       "actual": {k: default_record[k] for k in ("matches_explicit_768", "signature_matches")},
                       "passed": default_record["passed"]})

    # --- invalid dimensions and recovery ---
    invalid_literals = ["0", "-1", "-128", "64", "127", "257", "384", "513", "1024",
                        "128.0", "256.5", "\"256\"", "true", "false", "null", "[256]", "{\"value\":256}",
                        "1e20", "18446744073709551616"]
    invalid_results = []
    for literal in invalid_literals:
        body = "{\"input\":\"hello world\",\"dimensions\":" + literal + "}"
        status, raw, parsed = http_request(port, "POST", "/v1/embeddings", body)
        error_text = parsed.get("error", raw) if isinstance(parsed, dict) else raw
        passed = bool(status == 400 and isinstance(error_text, str) and "dimensions" in error_text)
        item = {
            "id": f"invalid-dimensions-{literal}",
            "request_body": body,
            "dimensions_literal": literal,
            "expected": "HTTP 400 JSON error mentioning dimensions; rejected before backend call",
            "actual": {"http_status": status, "body": raw},
            "passed": passed,
        }
        invalid_results.append(item)
        all_checks.append({"id": item["id"], "expected": item["expected"], "actual": item["actual"], "passed": passed})
    baseline128 = actual_vectors[first_case["id"]][128]
    recovery_actual, _, _, _ = embed_request(port, {"input": first_case["input"], "dimensions": 128}, 128)
    recovery = {
        "request": {"input": first_case["input"], "dimensions": 128},
        "expected": {"http_status": 200, "embedding_equals_baseline": True,
                     "index_signature": expected_meta["index_signatures"]["128"]},
        "actual": {k: recovery_actual.get(k) for k in ("http_status", "embedding_dim", "l2_norm", "index_signature")},
        "matches_baseline": bool(recovery_actual.get("embedding") == baseline128),
        "signature_matches": recovery_actual.get("index_signature") == expected_meta["index_signatures"]["128"],
    }
    recovery["passed"] = bool(recovery_actual.get("http_status") == 200 and recovery["matches_baseline"] and
                              recovery["signature_matches"])
    all_checks.append({"id": "recovery-after-invalid", "expected": recovery["expected"], "actual": recovery["actual"],
                       "passed": recovery["passed"]})

    # --- runtime ANE observation while serving ---
    during_file = out_dir / f"{prefix}.ane-ioreg-during.txt"
    h11_file = out_dir / f"{prefix}.ane-ioreg-H11ANEIn.txt"
    burst_ok = 0
    for _ in range(20):
        probe, _, _, _ = embed_request(port, {"input": first_case["input"], "dimensions": 128}, 128)
        if probe.get("http_status") == 200 and probe.get("valid"):
            burst_ok += 1
    observed, snippets, marker = sample_ioreg_for_pid(process.pid, during_file)
    h11ane = collect_h11ane(h11_file)
    ane_runtime = {
        "observed": bool(observed),
        "client_class": "H1xANELoadBalancerDirectPathClient" if observed else None,
        "creator": marker if observed else None,
        "matched_while_serving": bool(observed),
        "burst_requests": 20,
        "burst_success": burst_ok,
        "snippet": snippets[0] if snippets else None,
        "h11ane": h11ane,
        "during_file": str(during_file),
        "h11ane_file": str(h11_file),
        "summary": (f"进程存活并完成 20 次真实 MRL 推理请求，ioreg 观察到 {marker} 对应的 H1xANELoadBalancerDirectPathClient"
                    if observed else "未观察到该 pid 的 ANE load balancer 客户端"),
    }
    all_checks.append({"id": "ane-runtime-observed", "expected": True, "actual": bool(observed),
                       "passed": bool(observed and burst_ok == 20)})

    log_text = log_ready.read_text(encoding="utf-8", errors="replace")
    service_record["log"] = service_log_info(log_text)
    first_exit = stop_service(process, log_file)
    service_record["exit_code"] = first_exit
    all_checks.append({"id": "service-clean-exit", "expected": 0, "actual": first_exit, "passed": first_exit == 0})

    # --- restart determinism ---
    restart_log = out_dir / f"{prefix}.service-restart.log"
    port2 = reserve_free_port()
    restart_args = ["-m", str(model_dir), "--host", "127.0.0.1", "--port", str(port2), "--cache-dir", str(cache_dir)]
    restart_started = time.monotonic()
    restart_process, restart_log_file = start_process(binary, restart_args, restart_log)
    restart_startup = observe_startup(restart_process, port2, restart_started)
    restart_props_status, restart_props_raw, _ = http_request(port2, "GET", "/props") if restart_startup["ready_health"] else (0, "", None)
    restart_exit = stop_service(restart_process, restart_log_file)
    service_record["restart_props_identical"] = bool(restart_props_status == 200 and restart_props_raw == props_raw)
    service_record["restart_ready_after_ms"] = restart_startup["ready_after_ms"]
    service_record["restart_exit_code"] = restart_exit
    all_checks.append({"id": "restart-deterministic-signature", "expected": "GET /props byte-identical after process restart",
                       "actual": service_record["restart_props_identical"], "passed": service_record["restart_props_identical"]})
    all_checks.append({"id": "restart-clean-exit", "expected": 0, "actual": restart_exit, "passed": restart_exit == 0})

    # --- source directory change changes signatures deterministically ---
    temp_root = Path(tempfile.mkdtemp(prefix="ghostane-t06-source-"))
    variant_log = out_dir / f"{prefix}.service-source-variant.log"
    try:
        variant = prepare_variant(model_dir, temp_root)
        variant_components = component_hashes(temp_root)
        variant_expected = expected_metadata(variant_components)
        variant_changed_files = [name for name in sorted(EXPECTED_COMPONENT_HASHES)
                                  if variant_components[name] != components[name]]
        variant_port = reserve_free_port()
        variant_args = ["-m", variant["dir"], "--host", "127.0.0.1", "--port", str(variant_port),
                        "--cache-dir", str(cache_dir)]
        variant_started = time.monotonic()
        variant_process, variant_log_file = start_process(binary, variant_args, variant_log)
        variant_startup = observe_startup(variant_process, variant_port, variant_started)
        variant_props_status, variant_props_raw, variant_props = http_request(variant_port, "GET", "/props")
        variant_props_status_2, variant_props_raw_2, _ = http_request(variant_port, "GET", "/props")
        variant_resp, _, _, _ = embed_request(variant_port, {"input": first_case["input"], "dimensions": 128}, 128) if variant_startup["ready_health"] else ({}, "", "", 0.0)
        variant_exit = stop_service(variant_process, variant_log_file)
        variant_props_entry = variant_props if isinstance(variant_props, dict) else {}
        variant_fields = fields_match(variant_expected, variant_props_entry, "source_variant.props")
        all_checks.extend(variant_fields)
        signature_checks_ok = all(
            variant_props_entry.get("index_signatures", {}).get(str(dim)) == variant_expected["index_signatures"][str(dim)] and
            variant_props_entry.get("index_signatures", {}).get(str(dim)) != expected_meta["index_signatures"][str(dim)]
            for dim in DIMENSIONS)
        response_sig_matches = bool(variant_resp.get("index_signature") == variant_expected["index_signatures"]["128"])
        source_change = {
            "variant": variant,
            "expected": variant_expected,
            "actual": variant_props_entry,
            "actual_status": variant_props_status,
            "deterministic": variant_props_raw == variant_props_raw_2 and variant_props_status == 200,
            "changed_source_files": variant_changed_files,
            "only_embeddings_changed": variant_changed_files == ["embeddings.bf16"],
            "fingerprint_changed": variant_props_entry.get("weight_source_sha256") != expected_meta["weight_source_sha256"],
            "expected_fingerprint_changed": variant_expected["weight_source_sha256"] != expected_meta["weight_source_sha256"],
            "all_dimensions_changed_and_match": signature_checks_ok,
            "response_signature_matches_variant_props": response_sig_matches,
            "ready_after_ms": variant_startup["ready_after_ms"],
            "log_file": str(variant_log),
            "exit_code": variant_exit,
            "response": variant_resp,
        }
        source_change["passed"] = bool(
            variant_startup["ready_health"] is not None and variant_props_status == 200 and
            source_change["deterministic"] and source_change["only_embeddings_changed"] and
            source_change["fingerprint_changed"] and source_change["expected_fingerprint_changed"] and
            source_change["all_dimensions_changed_and_match"] and source_change["response_signature_matches_variant_props"] and
            variant_exit == 0 and all(f["passed"] for f in variant_fields))
        all_checks.append({"id": "source-variant-changes-signatures", "expected": "all four signatures change and match independent recomputation",
                           "actual": {"fingerprint_changed": source_change["fingerprint_changed"],
                                      "all_dimensions_changed_and_match": signature_checks_ok,
                                      "response_signature_matches_variant_props": response_sig_matches},
                           "passed": source_change["passed"]})
    finally:
        shutil.rmtree(temp_root, ignore_errors=True)

    original_after = component_hashes(model_dir)
    source_unchanged = original_after == components
    all_checks.append({"id": "readonly-source-unchanged", "expected": components, "actual": original_after,
                       "passed": source_unchanged})

    signatures_actual = {
        "props": props_entry.get("index_signatures", {}),
        "models": models_entry.get("index_signatures", {}),
        "mrl_responses": {str(dim): next((r["actual"].get("index_signature") for r in mrl_results if r["actual"].get("embedding_dim") == dim), None) for dim in DIMENSIONS},
    }
    signatures_checks_ok = bool(
        props_entry.get("index_signature") == expected_meta["index_signature"] and
        models_entry.get("index_signature") == expected_meta["index_signature"] and
        all(signatures_actual["props"].get(str(d)) == expected_meta["index_signatures"][str(d)] ==
            signatures_actual["models"].get(str(d)) == signatures_actual["mrl_responses"][str(d)] for d in DIMENSIONS))
    all_checks.append({"id": "per-dimension-signatures-consistent", "expected": expected_meta["index_signatures"],
                       "actual": signatures_actual, "passed": signatures_checks_ok})

    checks_total = len(all_checks)
    checks_passed = sum(1 for c in all_checks if c.get("passed"))
    mrl_all_passed = all(r["passed"] for r in mrl_results)
    truncation_all_passed = all(c["passed"] for c in truncation_checks)
    all_passed = bool(checks_total > 0 and checks_passed == checks_total and mrl_all_passed and
                      truncation_all_passed and source_change.get("passed") and source_unchanged and
                      observed and burst_ok == 20)
    summary = {
        "checks_total": checks_total,
        "checks_passed": checks_passed,
        "checks_failed": checks_total - checks_passed,
        "mrl_cases_total": len(mrl_results),
        "mrl_cases_passed": sum(1 for r in mrl_results if r["passed"]),
        "mrl_all_passed": mrl_all_passed,
        "min_cosine_by_dim": min_cosine_by_dim,
        "truncation_relation_all_passed": truncation_all_passed,
        "truncation_max_abs_diff": max_trunc_diff,
        "metadata_fields_passed": all(r["passed"] for r in metadata_fields),
        "per_dimension_signatures_consistent": signatures_checks_ok,
        "source_change_passed": source_change["passed"],
        "ane_runtime_observed": bool(observed),
        "all_passed": all_passed,
    }
    actual = {
        "format": "gemma-mrl-dimensions-signature-evidence/1",
        "issue": "GhostAneEmbed#7 [T06] dimensions and index signature",
        "collected_at": datetime.now(timezone.utc).isoformat(),
        "branch": args.branch,
        "baseline": args.baseline,
        "environment": environment,
        "reference": reference_info,
        "source_components": components,
        "expected_metadata": expected_meta,
        "unloaded": unloaded,
        "service": service_record,
        "metadata_fields": metadata_fields,
        "signatures": {"expected": expected_meta["index_signatures"], "actual": signatures_actual,
                       "consistent": signatures_checks_ok},
        "mrl_results": mrl_results,
        "default_dimensions": default_record,
        "truncation_checks": truncation_checks,
        "invalid_dimensions": invalid_results,
        "recovery": recovery,
        "source_change": source_change,
        "source_unchanged_after_runs": source_unchanged,
        "ane_runtime": ane_runtime,
        "checks": all_checks,
        "summary": summary,
    }
    actual_path = out_dir / f"{prefix}.json"
    actual_path.write_text(json.dumps(actual, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report_path = out_dir / f"{prefix}.md"
    report_path.write_text(build_report(actual), encoding="utf-8")
    print(f"wrote {actual_path}")
    print(f"wrote {report_path}")
    print(json.dumps(summary, ensure_ascii=False))
    return 0 if summary["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
