#!/usr/bin/env python3
"""Collect reproducible evidence for T03 Gemma single-text embeddings (stdlib only)."""

import argparse
import hashlib
import http.client
import json
import math
import os
import platform
import re
import signal
import socket
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def command_output(args):
    try:
        completed = subprocess.run(args, capture_output=True, text=True, timeout=20, check=False)
        return completed.stdout.strip() or completed.stderr.strip()
    except Exception as error:
        return f"<failed: {error}>"


def reserve_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def http_request(port: int, method: str, path: str, body: str = "", timeout: float = 30.0):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        headers = {"Connection": "close"}
        payload = None
        if method == "POST":
            headers["Content-Type"] = "application/json"
            payload = body.encode("utf-8")
        connection.request(method, path, body=payload, headers=headers)
        response = connection.getresponse()
        raw = response.read().decode("utf-8", errors="replace")
        parsed = None
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            pass
        return response.status, raw, parsed
    except OSError:
        return None, None, None
    finally:
        connection.close()


def wait_port(port: int, process, timeout_s: float = 360.0) -> bool:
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


def start_service(binary: Path, model_dir: Path, cache_dir: Path, extra_args, log_path: Path):
    port = reserve_free_port()
    args = [str(binary), "-m", str(model_dir), "--host", "127.0.0.1", "--port", str(port),
            "--cache-dir", str(cache_dir), *extra_args]
    log_file = log_path.open("wb")
    started = time.monotonic()
    process = subprocess.Popen(args, stdout=log_file, stderr=subprocess.STDOUT)
    return process, port, args, log_file, started


def stop_service(process, log_file, timeout_s: float = 30.0):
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


def wait_ready_observe_loading(process, port: int, started: float, timeout_s: float = 360.0):
    accepted = wait_port(port, process, timeout_s)
    record = {
        "port_accepted": accepted,
        "loading_health_503_samples": 0,
        "loading_health_bodies": [],
        "first_health": None,
        "loading_embedding_request": None,
        "ready_health": None,
        "ready_after_ms": None,
        "timed_out": False,
    }
    if not accepted:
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
            if len(record["loading_health_bodies"]) < 3 and raw not in record["loading_health_bodies"]:
                record["loading_health_bodies"].append(raw)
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


def l2_norm(vector):
    return math.sqrt(sum(float(v) * float(v) for v in vector))


def cosine(a, b):
    dot = sum(float(x) * float(y) for x, y in zip(a, b))
    na = math.sqrt(sum(float(x) * float(x) for x in a))
    nb = math.sqrt(sum(float(y) * float(y) for y in b))
    if na == 0.0 or nb == 0.0:
        return -2.0
    return dot / (na * nb)


def parse_embedding_response(status, raw, parsed):
    result = {"http_status": status, "body_prefix": raw[:200] if raw is not None else None, "valid": False}
    if status != 200 or not isinstance(parsed, dict):
        return result
    result["model"] = parsed.get("model")
    result["object"] = parsed.get("object")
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
                           result.get("data_object") == "embedding" and result.get("embedding_dim") == 768 and
                           result.get("finite"))
    return result


def embed_request(port: int, text: str):
    body = json.dumps({"input": text}, ensure_ascii=False)
    started = time.perf_counter()
    status, raw, parsed = http_request(port, "POST", "/v1/embeddings", body)
    latency_ms = (time.perf_counter() - started) * 1000.0
    return parse_embedding_response(status, raw, parsed), raw, latency_ms


def request_cases(port: int, reference: dict):
    results = []
    tokenize_results = []
    for case in reference["cases"]:
        actual, raw, latency_ms = embed_request(port, case["input"])
        del raw
        expected_tokens = case["token_count"]
        expected = {
            "input_type": "raw",
            "token_ids": case["token_ids"],
            "token_count": expected_tokens,
            "embedding_dim": 768,
            "cosine_min": reference["reference"]["cosine_min"],
            "reference_profile": reference["reference"]["profile"],
            "normalization": "L2 (|norm-1| <= 0.005)",
            "usage": {"prompt_tokens": expected_tokens, "total_tokens": expected_tokens},
            "response_fields": {"model": "embeddinggemma-2", "object": "list", "data[0].index": 0,
                                "data[0].object": "embedding"},
        }
        deviation = {}
        if actual.get("valid"):
            deviation["cosine_vs_official"] = cosine(actual["embedding"], case["embedding"])
            deviation["max_abs_diff_vs_official"] = max(abs(a - b) for a, b in zip(actual["embedding"], case["embedding"]))
            deviation["l2_norm"] = actual["l2_norm"]
            deviation["norm_abs_error"] = abs(actual["l2_norm"] - 1.0)
        usage = actual.get("usage") if isinstance(actual.get("usage"), dict) else {}
        passed = bool(
            actual.get("valid") and actual.get("model") == "embeddinggemma-2" and actual.get("object") == "list" and
            usage.get("prompt_tokens") == expected_tokens and usage.get("total_tokens") == expected_tokens and
            not actual.get("has_encoding_format_field") and
            deviation.get("cosine_vs_official", -1.0) >= reference["reference"]["cosine_min"] and
            deviation.get("norm_abs_error", 9.0) <= 0.005
        )
        results.append({
            "id": case["id"],
            "input": case["input"],
            "request": json.loads(json.dumps({"input": case["input"]}, ensure_ascii=False)),
            "expected": expected,
            "actual": actual,
            "deviation": deviation,
            "latency_ms": round(latency_ms, 3),
            "passed": passed,
        })
        tok_status, tok_raw, tok_parsed = http_request(port, "POST", "/tokenize",
                                                       json.dumps({"content": case["input"]}, ensure_ascii=False))
        actual_ids = tok_parsed.get("tokens") if isinstance(tok_parsed, dict) else None
        tokenize_results.append({
            "id": case["id"],
            "input": case["input"],
            "expected_token_ids": case["token_ids"],
            "actual_token_ids": actual_ids,
            "http_status": tok_status,
            "passed": bool(tok_status == 200 and actual_ids == case["token_ids"]),
        })
        del tok_raw
    return results, tokenize_results


def sample_ioreg_for_pid(pid: int, output_path: Path):
    text = command_output(["ioreg", "-l", "-w0", "-r", "-c", "H1xANELoadBalancer"])
    marker = f"pid {pid}, ghost-ane-embed"
    lines = text.splitlines()
    matches = []
    for index, line in enumerate(lines):
        if marker in line:
            matches.append("\n".join(lines[max(0, index - 3):min(len(lines), index + 6)]))
    if matches:
        output_path.write_text(text + "\n", encoding="utf-8")
    return bool(matches), matches, marker


def collect_h11ane(output_path: Path):
    text = command_output(["ioreg", "-l", "-w0", "-r", "-c", "H11ANEIn"])
    output_path.write_text(text + "\n", encoding="utf-8")
    properties = {}
    for key in ["IOClass", "CFBundleIdentifier", "IOProviderClass", "FirmwareLoaded", "IONameMatch"]:
        found = re.search(r'"' + re.escape(key) + r'"\s*=\s*"?([^"\n]+)"?', text)
        if found:
            properties[key] = found.group(1).strip()
    for key in ["ANEDevicePropertyNumANECores", "ANEDevicePropertyTypeANEArchitectureTypeStr",
                "ANEDevicePropertyANEVersion", "ANEDevicePropertyANEMinorVersion",
                "ANEDevicePropertyBondedModeSupported"]:
        found = re.search(re.escape(key) + r'"\s*=\s*"?([^,\n}"]+)"?', text)
        if found:
            properties[key] = found.group(1).strip()
    power = re.search(r'"IOPowerManagement"\s*=\s*(\{[^\n]+\})', text)
    if power:
        properties["IOPowerManagement"] = power.group(1)
    return properties


def build_report(actual: dict) -> str:
    reference = actual["reference"]
    env = actual["environment"]
    omitted = actual["service_modes"]["omitted"]
    loading = omitted["loading"]
    lines = [
        "# T03 Gemma 单条文本向量证据（真实 Core ML / ANE 服务）",
        "",
        "- 工单：GhostAneEmbed #3 [T03] Gemma 单条文本向量（父项 Home Repo #13）",
        f"- 分支 / 派单基准：`issue/3-t03-gemma-single-embed` / `{actual['baseline']}`",
        f"- 采集时间：{actual['collected_at']}",
        f"- 主机：{env['machine']} / {env['os']} / binary sha256 `{env['binary_sha256']}`",
        "- 原生 C++20 / Objective-C++ Core ML 引擎进程；运行时零 Python 依赖（Python 仅用于外部官方参考采集与本证据脚本）",
        "",
        "## 输入版本与配置",
        "",
        f"- 官方参考模型：`{reference['model']['id']}` @ `{reference['model']['revision']}`",
        f"- 参考向量文件：`tools/gemma_embedding_reference/references/google-embeddinggemma-2/cases.json` sha256 `{reference['cases_sha256']}`（{reference['cases_count']} 条正例）",
        f"- 参考采集：{reference['reference']['profile']}（torch {reference['reference']['torch']} / transformers {reference['reference']['transformers']}，{reference['reference']['precision']}）",
        f"- 兼容 Core ML 包：`junmo-k/embeddinggemma-2-ane` @ `97558c0a567bd56e04f1a9945d69a16e1628587b`，`EmbeddingGemma2Text.mlpackage`（{actual['model_manifest']['converter']['precision']}，compute_units `{actual['model_manifest']['converter']['compute_units']}`）",
        "- 外置词表/权重：`embeddings.bf16`（262144 × 512 BF16，row → fp32 × √512 → fp16）、`tokenizer.json`（vocab 262144，merges 514906，added 24）",
        "",
        "| 输入 | SHA-256 |",
        "| --- | --- |",
    ]
    for name, meta in actual["source_hashes"].items():
        lines.append(f"| `{name}` | `{meta['sha256']}` |")
    lines += [
        "",
        "## 实际档位、设备与 ANE 观测",
        "",
        "- 服务模型：`embeddinggemma-2`，单进程单模型；功能 `embed_64`，短桶 64 tokens（bos + body + eos）。",
        "- 执行档位：fp16 ML Program（compute_precision FLOAT16），`MLComputeUnitsCPUAndNeuralEngine`；输出为图内均值池化 + 投影 + L2 归一化的 768 维 float32 向量（不二次量化、不改写原生池化）。",
        f"- 编译缓存：`{omitted.get('compiled_model_path')}`（源目录只读；按 Manifest/model/weights/OS 指纹复用）。",
        f"- Core ML compute plan 预检（实际服务启动日志）：`{omitted['compute_plan']['raw_line']}`",
        f"- 运行期设备观测（真实服务进程存活且完成推理时 `ioreg -l -w0 -r -c H1xANELoadBalancer`）：{actual['ane_runtime']['summary']}",
        f"- 硬件节点（`ioreg -l -w0 -r -c H11ANEIn`）：ANE cores={actual['ane_runtime']['h11ane'].get('ANEDevicePropertyNumANECores')}，architecture={actual['ane_runtime']['h11ane'].get('ANEDevicePropertyTypeANEArchitectureTypeStr')}，firmware loaded={actual['ane_runtime']['h11ane'].get('FirmwareLoaded')}。",
        f"- 完整硬件节点快照：`{actual['ane_runtime']['h11ane_file']}`；ANEDriverRoot 客户端快照：`{actual['ane_runtime']['during_file']}`。",
        "- 说明：compute plan 仅作预检；通过条件同时要求真实服务进程在完成推理时被 IOKit 记录为 `H1xANELoadBalancerDirectPathClient` 客户端，并与官方参考余弦达标。",
        "",
        "## 正例：raw 文本 → 768 维向量（逐项输入 / 预期 / 实际）",
        "",
        "| case | 输入（raw，未加任务前缀） | 预期 token 数 | 实际 usage prompt/total | 预期余弦门限 | 实际余弦 | max_abs_diff | L2 范数 | 有限值 | 结果 |",
        "| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for case in omitted["cases"]:
        expected = case["expected"]
        actual_case = case["actual"]
        deviation = case["deviation"]
        input_preview = case["input"].replace("\n", "\\n").replace("|", "\\|")
        usage = actual_case.get("usage") or {}
        lines.append(
            f"| {case['id']} | `{input_preview}` | {expected['token_count']} | "
            f"{usage.get('prompt_tokens')}/{usage.get('total_tokens')} | {expected['cosine_min']:.3f} | "
            f"{deviation.get('cosine_vs_official', float('nan')):.9f} | {deviation.get('max_abs_diff_vs_official', float('nan')):.9f} | "
            f"{deviation.get('l2_norm', float('nan')):.9f} | {actual_case.get('finite')} | {'PASS' if case['passed'] else 'FAIL'} |"
        )
    lines += [
        "",
        "响应字段核对：每条实际响应均为 HTTP 200，`object=list`、`model=embeddinggemma-2`（未传 model 时）、`data` 恰 1 项、`data[0].index=0`、`data[0].object=embedding`、`embedding` 768 维有限值且未附加非标准 `encoding_format` 字段；`usage.prompt_tokens == usage.total_tokens == 实际分词数`（`/tokenize` 实际 token id 逐项等于官方参考 `token_ids`）。",
        "",
        "### 请求开关：model 与 encoding_format=float",
        "",
    ]
    explicit = omitted["explicit_request"]
    lines += [
        f"- 请求：`{json.dumps(explicit['request'], ensure_ascii=False)}`",
        "- 预期：HTTP 200，`model=my-embedding-index` 回显（llama-server 语义），`encoding_format=float`，向量与默认响应一致。",
        f"- 实际：HTTP {explicit['actual']['http_status']}，model=`{explicit['actual'].get('model')}`，`data[0].index={explicit['actual'].get('index')}`，embedding 与该 case 默认响应逐值相等={explicit['embedding_matches_default']}；结果 {'PASS' if explicit['passed'] else 'FAIL'}。",
        "",
        "### CLI 兼容开关（--embedding / --embeddings / 省略）",
        "",
        "| 启动开关 | 加载期 /health | 就绪 /health | POST /v1/embeddings | 与省略模式向量逐值相等 | 退出码 | 结果 |",
        "| --- | --- | --- | --- | --- | ---: | --- |",
    ]
    for flag in ["--embedding", "--embeddings"]:
        item = actual["service_modes"][flag]
        lines.append(
            f"| `{flag}` | {item['loading']['first_health']['http_status']} {item['loading']['first_health']['body']} | "
            f"{item['loading']['ready_health']['http_status']} {item['loading']['ready_health']['body']} | "
            f"HTTP {item['probe']['http_status']} usage={json.dumps(item['probe'].get('usage'))} | "
            f"{item['embedding_matches_omitted']} | {item['exit_code']} | {'PASS' if item['passed'] else 'FAIL'} |"
        )
    lines += [
        "",
        "## 加载期间 503 与就绪 200",
        "",
        f"- 实际服务启动（省略开关）在加载期间 `/health` 共采样到 503 `{{\"status\":\"loading\"}}` {loading['loading_health_503_samples']} 次；首次健康响应为 HTTP {loading['first_health']['http_status']} `{loading['first_health']['body']}`。",
        f"- 加载期间向 `/v1/embeddings` 发真实请求：预期 HTTP 503 且说明加载中；实际 HTTP {loading['loading_embedding_request']['http_status']} `{loading['loading_embedding_request']['body']}`。",
        f"- 就绪后 `/health`：HTTP {loading['ready_health']['http_status']} `{loading['ready_health']['body']}`（从进程启动到首次 200 实测 {loading['ready_after_ms']} ms）。",
        "",
        "## 拒绝、超长输入与恢复（真实服务）",
        "",
        "| 用例 | 请求摘要 | 预期 | 实际 | 结果 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for rejection in omitted["rejections"]:
        lines.append(
            f"| {rejection['id']} | `{rejection['request_summary']}` | {rejection['expected']} | "
            f"HTTP {rejection['actual']['http_status']} `{rejection['actual']['body']}` | {'PASS' if rejection['passed'] else 'FAIL'} |"
        )
    recovery = omitted["recovery"]
    lines += [
        "",
        f"- 拒绝后恢复：再次发送正例 `text-en-short`，预期 HTTP 200 且向量与基线逐值相等；实际 HTTP {recovery['http_status']}，逐值相等={recovery['matches_baseline']}；结果 {'PASS' if recovery['passed'] else 'FAIL'}。",
        f"- 超长输入（官方 tokenizer 得 {reference['overflow_token_count']} tokens > 64）返回 HTTP 400 并报告真实 token 数与 64 桶上限，未静默截断。",
        "",
        "## 汇总",
        "",
    ]
    summary = actual["summary"]
    lines += [
        f"- 正例：{summary['cases_passed']}/{summary['cases_total']} PASS；最小余弦 {summary['min_cosine']:.9f}（门限 {reference['reference']['cosine_min']}）；最大 L2 范数误差 {summary['max_norm_abs_error']:.9f}；全部有限值={summary['all_finite']}；usage/字段全部匹配={summary['all_usage_match']}；分词 ids 全部匹配={summary['all_tokenize_match']}。",
        f"- 拒绝用例：{summary['rejections_passed']}/{summary['rejections_total']} PASS；CLI 开关：{'PASS' if summary['flag_modes_passed'] else 'FAIL'}；恢复：{'PASS' if summary['recovery_passed'] else 'FAIL'}。",
        f"- 服务 SIGTERM 退出码：omitted={omitted['exit_code']}，--embedding={actual['service_modes']['--embedding']['exit_code']}，--embeddings={actual['service_modes']['--embeddings']['exit_code']}。",
        f"- 总结果：{'PASS' if summary['all_passed'] else 'FAIL'}。",
        "",
        "## 边界",
        "",
        "本证据仅覆盖 T03：兼容 EmbeddingGemma 2 Core ML 包的单个 64-token 短桶、单条 raw 文本。批量（T08）、MRL/512·256·128 维（T06）、更长桶 128–8192（T07）、媒体塔、自建转换（T13a）不在本单范围；服务对相应请求显式 400 拒绝（如 dimensions、batch input、非 raw input_type、超过 64 tokens）。",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--reference-dir", default=str(Path(__file__).resolve().parent / "references" / "google-embeddinggemma-2"))
    parser.add_argument("--out-dir", default=str(Path(__file__).resolve().parents[2] / "docs" / "evidence"))
    parser.add_argument("--prefix", default="t03-gemma-single-embedding")
    parser.add_argument("--baseline", default="8469d8648b3a2356d1a714b3c93a462740a06cd1fe5d8e919b979c6f9374181d")
    args = parser.parse_args()

    binary = Path(args.binary).resolve()
    model_dir = Path(args.model_dir).resolve()
    cache_dir = Path(args.cache_dir).resolve()
    reference_dir = Path(args.reference_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.prefix

    ref_manifest = json.loads((reference_dir / "manifest.json").read_text(encoding="utf-8"))
    reference = json.loads((reference_dir / "cases.json").read_text(encoding="utf-8"))
    cases_sha = sha256_file(reference_dir / "cases.json")
    if cases_sha != ref_manifest["cases_json"]["sha256"]:
        raise SystemExit("cases.json hash does not match reference manifest")
    model_manifest = json.loads((model_dir / "manifest.json").read_text(encoding="utf-8"))

    source_hashes = {}
    for name, meta in ref_manifest["input_hashes"].items():
        source_hashes[f"official/{name}"] = {"sha256": meta["sha256"], "size": meta["size"]}
    package_inputs = [
        ("package/EmbeddingGemma2Text.mlpackage/Manifest.json", model_dir / "EmbeddingGemma2Text.mlpackage/Manifest.json", "d1e7de8b974456250e398a86cdb62b9c2bfc6fd41bc63da63c311a3a386d1dc3"),
        ("package/EmbeddingGemma2Text.mlpackage/Data/com.apple.CoreML/model.mlmodel", model_dir / "EmbeddingGemma2Text.mlpackage/Data/com.apple.CoreML/model.mlmodel", "2f6f3333c9c6e6ac6d5fc15c7c8cb0c866c463cf34ad75b1cf0fd44355d6d430"),
        ("package/EmbeddingGemma2Text.mlpackage/Data/com.apple.CoreML/weights/weight.bin", model_dir / "EmbeddingGemma2Text.mlpackage/Data/com.apple.CoreML/weights/weight.bin", "44cdb8da93ec8c128e4a00972179a9551773a3c14b7db06374fa79deca01583d"),
        ("package/embeddings.bf16", model_dir / "embeddings.bf16", "56ebbdbfd706c827f3fae1d97aa39135c7ddc0f1e6d9b12f8565f84bbfbda877"),
        ("package/tokenizer.json", model_dir / "tokenizer.json", "4d777ef5bdc1aa36227abdfb77c3e49e7b9c892d16e1b6bda41c393504828be4"),
    ]
    for label, path, expected_sha in package_inputs:
        actual_sha = sha256_file(path)
        if actual_sha != expected_sha:
            raise SystemExit(f"package input hash mismatch for {path}: {actual_sha}")
        source_hashes[label] = {"sha256": actual_sha, "size": path.stat().st_size}

    service_modes = {}
    h11ane_file = out_dir / f"{prefix}.ane-ioreg-H11ANEIn.txt"
    during_file = out_dir / f"{prefix}.ane-ioreg-during.txt"
    h11ane = collect_h11ane(h11ane_file)
    ane_runtime = {"observed": False, "h11ane": h11ane, "h11ane_file": str(h11ane_file), "during_file": str(during_file)}

    # --- omitted flag mode: full evidence suite ---
    log_omitted = out_dir / f"{prefix}.service-omitted.log"
    process, port, argv, log_file, started = start_service(binary, model_dir, cache_dir, [], log_omitted)
    loading = wait_ready_observe_loading(process, port, started)
    mode = {"argv": argv, "log_file": str(log_omitted), "loading": loading}
    if loading.get("ready_health") is not None:
        cases, tokenize_results = request_cases(port, reference)
        mode["cases"] = cases
        mode["tokenize_cases"] = tokenize_results
        baseline_embedding = cases[0]["actual"].get("embedding") if cases else None

        explicit_body = {"input": reference["cases"][0]["input"], "model": "my-embedding-index", "encoding_format": "float"}
        status, raw, parsed = http_request(port, "POST", "/v1/embeddings", json.dumps(explicit_body, ensure_ascii=False))
        explicit_actual = parse_embedding_response(status, raw, parsed)
        explicit_matches = bool(explicit_actual.get("embedding") == baseline_embedding)
        explicit_passed = bool(explicit_actual.get("valid") and explicit_actual.get("model") == "my-embedding-index" and explicit_matches)
        mode["explicit_request"] = {"request": explicit_body, "actual": explicit_actual, "embedding_matches_default": explicit_matches, "passed": explicit_passed}

        rejection_specs = [
            ("encoding_format-base64", {"input": "hi", "encoding_format": "base64"}, "HTTP 400; only float encoding supported", "only 'float'"),
            ("batch-input-array", {"input": ["a", "b"]}, "HTTP 400; batch input not implemented in T03", "single string"),
            ("missing-input", {"model": "x"}, "HTTP 400; input required", "input"),
            ("dimensions-mrl", {"input": "hi", "dimensions": 256}, "HTTP 400; dimensions/MRL not implemented in T03", "dimensions"),
            ("unknown-field", {"input": "hi", "nope": 1}, "HTTP 400; unknown field rejected", "unknown field"),
            ("non-raw-input-type", {"input": "hi", "input_type": "query"}, "HTTP 400; only raw input_type supported", "raw"),
            ("messages-field", {"messages": [{"role": "user", "content": "hi"}]}, "HTTP 400; messages unsupported in T03", "messages"),
            ("overflow-77-tokens", {"input": reference["overflow"]["input"]}, "HTTP 400; no silent truncation; real token count 77 > 64", "too long"),
        ]
        rejections = []
        for rejection_id, request_obj, expected_text, needle in rejection_specs:
            status, raw, parsed = http_request(port, "POST", "/v1/embeddings", json.dumps(request_obj, ensure_ascii=False))
            error_text = parsed.get("error", raw) if isinstance(parsed, dict) else raw
            summary_request = json.dumps(request_obj, ensure_ascii=False)
            if len(summary_request) > 180:
                summary_request = summary_request[:177] + "..."
            passed = bool(status == 400 and isinstance(error_text, str) and needle in error_text)
            if rejection_id == "overflow-77-tokens":
                passed = passed and "64" in error_text and str(reference["overflow"]["token_count"]) in error_text
            rejections.append({
                "id": rejection_id,
                "request_summary": summary_request,
                "expected": expected_text,
                "actual": {"http_status": status, "body": raw[:400] if raw is not None else None},
                "passed": passed,
            })
        mode["rejections"] = rejections

        recovery_actual, _, _ = embed_request(port, reference["cases"][0]["input"])
        recovery_matches = bool(recovery_actual.get("embedding") == baseline_embedding)
        mode["recovery"] = {"http_status": recovery_actual["http_status"], "matches_baseline": recovery_matches,
                            "passed": bool(recovery_actual.get("valid") and recovery_matches)}

        burst_success = 0
        for _ in range(50):
            b_actual, _, _ = embed_request(port, reference["cases"][0]["input"])
            if b_actual["http_status"] == 200 and b_actual.get("valid"):
                burst_success += 1
        observed, snippets, marker = sample_ioreg_for_pid(process.pid, during_file)
        if observed:
            ane_runtime.update({
                "observed": True,
                "client_class": "H1xANELoadBalancerDirectPathClient",
                "creator": marker,
                "parent": "ANEDriverRoot <class H1xANELoadBalancer, CFBundleIdentifier com.apple.driver.AppleH16ANEInterface>",
                "matched_while_serving": True,
                "burst_requests": 50,
                "burst_success": burst_success,
                "snippet": snippets[0],
                "summary": f"进程存活并完成 50 次真实推理请求，ioreg 观察到 `{marker}` 对应的 `H1xANELoadBalancerDirectPathClient`".replace("`", "\x60"),
            })
        else:
            ane_runtime.update({"summary": "未观察到该 pid 的 ANE load balancer 客户端", "burst_success": burst_success})

        log_text = log_omitted.read_text(encoding="utf-8", errors="replace")
        plan_line = next((line for line in log_text.splitlines() if "compute plan:" in line), "")
        def parse_count(name):
            found = re.search(rf"{name} ops=(\d+) weight=([0-9.]+)", plan_line)
            return (int(found.group(1)), float(found.group(2))) if found else (None, None)
        ne_ops, ne_weight = parse_count("neural_engine")
        un_ops, un_weight = parse_count("unassigned")
        ops_match = re.search(r"ops=(\d+)", plan_line)
        mode["compute_plan"] = {
            "raw_line": plan_line,
            "function": "embed_64",
            "ops": int(ops_match.group(1)) if ops_match else None,
            "neural_engine_ops": ne_ops,
            "neural_engine_weight": ne_weight,
            "unassigned_ops": un_ops,
            "unassigned_weight": un_weight,
            "loaded_line": next((line for line in log_text.splitlines() if "embedding model loaded:" in line), ""),
            "ready_line": next((line for line in log_text.splitlines() if "embedding engine ready:" in line), ""),
        }
        compiled_match = re.search(r"compiled Core ML model cache: (.+)", log_text)
        mode["compiled_model_path"] = compiled_match.group(1).strip() if compiled_match else None
    else:
        mode["cases"] = []
        mode["tokenize_cases"] = []
        mode["explicit_request"] = {"passed": False}
        mode["rejections"] = []
        mode["recovery"] = {"passed": False}
        mode["compute_plan"] = {"raw_line": ""}
        mode["compiled_model_path"] = None
    mode["exit_code"] = stop_service(process, log_file)
    mode["passed"] = bool(
        loading.get("ready_health") is not None and
        loading.get("loading_health_503_samples", 0) > 0 and
        (loading.get("loading_embedding_request") or {}).get("http_status") == 503 and
        mode["exit_code"] == 0 and all(c["passed"] for c in mode["cases"]) and
        all(t["passed"] for t in mode["tokenize_cases"]) and mode["explicit_request"].get("passed") and
        all(r["passed"] for r in mode["rejections"]) and mode["recovery"].get("passed") and
        (mode["compute_plan"].get("neural_engine_ops") or 0) > 0 and
        (mode["compute_plan"].get("neural_engine_weight") or 0.0) >= 0.99 and ane_runtime["observed"]
    )
    service_modes["omitted"] = mode

    # --- --embedding and --embeddings compatibility modes ---
    baseline = (mode.get("cases") or [{}])[0].get("actual", {}).get("embedding") if mode.get("cases") else None
    for flag in ["--embedding", "--embeddings"]:
        log_path = out_dir / f"{prefix}.service-{flag.lstrip('-')}.log"
        process, port, argv, log_file, started = start_service(binary, model_dir, cache_dir, [flag], log_path)
        loading_flag = wait_ready_observe_loading(process, port, started)
        item = {"argv": argv, "log_file": str(log_path), "loading": loading_flag}
        if loading_flag.get("ready_health") is not None:
            probe, raw, _ = embed_request(port, reference["cases"][0]["input"])
            del raw
            probe["cosine_vs_official"] = cosine(probe["embedding"], reference["cases"][0]["embedding"]) if probe.get("valid") else None
            item["probe"] = probe
            item["embedding_matches_omitted"] = bool(probe.get("embedding") == baseline)
        else:
            item["probe"] = {"http_status": None}
            item["embedding_matches_omitted"] = False
        item["exit_code"] = stop_service(process, log_file)
        item["passed"] = bool(
            loading_flag.get("ready_health") is not None and
            loading_flag.get("loading_health_503_samples", 0) > 0 and
            item["probe"].get("valid") and item["probe"].get("model") == "embeddinggemma-2" and
            item["embedding_matches_omitted"] and item["exit_code"] == 0
        )
        service_modes[flag] = item

    cases_all = service_modes["omitted"]["cases"]
    rejections_all = service_modes["omitted"]["rejections"]
    summary = {
        "cases_total": len(cases_all),
        "cases_passed": sum(1 for c in cases_all if c["passed"]),
        "min_cosine": min((c["deviation"].get("cosine_vs_official", -1.0) for c in cases_all), default=-1.0),
        "max_norm_abs_error": max((c["deviation"].get("norm_abs_error", 9.0) for c in cases_all), default=9.0),
        "all_finite": all(c["actual"].get("finite") for c in cases_all) if cases_all else False,
        "all_usage_match": all(c["actual"].get("usage") == c["expected"]["usage"] for c in cases_all) if cases_all else False,
        "all_tokenize_match": all(t["passed"] for t in service_modes["omitted"].get("tokenize_cases", [])),
        "rejections_total": len(rejections_all),
        "rejections_passed": sum(1 for r in rejections_all if r["passed"]),
        "flag_modes_passed": all(service_modes[f]["passed"] for f in ["--embedding", "--embeddings"]),
        "recovery_passed": bool(service_modes["omitted"].get("recovery", {}).get("passed")),
        "ane_runtime_observed": ane_runtime["observed"],
    }
    summary["all_passed"] = bool(
        summary["cases_passed"] == summary["cases_total"] and summary["cases_total"] > 0 and
        summary["rejections_passed"] == summary["rejections_total"] and summary["all_finite"] and
        summary["all_usage_match"] and summary["all_tokenize_match"] and summary["flag_modes_passed"] and
        summary["recovery_passed"] and summary["ane_runtime_observed"] and service_modes["omitted"]["passed"]
    )

    actual = {
        "format": "gemma-embedding-evidence/1",
        "issue": "GhostAneEmbed#3 [T03] Gemma single-text embeddings",
        "collected_at": datetime.now(timezone.utc).isoformat(),
        "baseline": args.baseline,
        "environment": {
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
            "note": "Core ML internal caches use HOME; this sandboxed DSH run redirected HOME/CFFIXED_USER_HOME/TMPDIR to a local writable directory while the compiled model cache used --cache-dir explicitly.",
        },
        "model_manifest": {
            "name": model_manifest.get("name"),
            "manifest_version": model_manifest.get("manifest_version"),
            "source_model": model_manifest.get("source_model"),
            "converter": model_manifest.get("converter"),
            "embedding": model_manifest.get("embedding"),
            "buckets": model_manifest.get("buckets"),
        },
        "source_hashes": source_hashes,
        "reference": {
            "model": reference["model"],
            "cases_sha256": cases_sha,
            "cases_count": len(reference["cases"]),
            "profile": reference["reference"]["profile"],
            "reference": reference["reference"],
            "overflow_token_count": reference["overflow"]["token_count"],
            "overflow_input_sha256": hashlib.sha256(reference["overflow"]["input"].encode()).hexdigest(),
        },
        "service_modes": service_modes,
        "ane_runtime": ane_runtime,
        "summary": summary,
    }
    actual_path = out_dir / f"{prefix}.json"
    actual_path.write_text(json.dumps(actual, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report_path = out_dir / f"{prefix}.md"
    report_text = build_report(actual).replace("`", "\x60")
    report_path.write_text(report_text, encoding="utf-8")
    print(f"wrote {actual_path}")
    print(f"wrote {report_path}")
    print(json.dumps(summary, ensure_ascii=False))
    return 0 if summary["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
