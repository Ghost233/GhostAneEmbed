#!/usr/bin/env python3
"""Collect T25a WeMM task-semantics evidence from real ghost-ane-embed processes.

Offline acceptance tool only (never used by the native engine). It drives the
public CLI/HTTP interface, compares responses against independent official
PyTorch FP32 references, writes machine-readable JSON plus per-case Markdown,
and keeps the real service stderr logs. Configured-prompt cases use a temporary
test config_sentence_transformers.json over symlinks to read-only official
weights; the official model directory is never modified.
"""
from __future__ import annotations

import argparse
import http.client
import json
import math
import os
import shutil
import socket
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np


BOUNDARY = " ".join(["hello world"] * 26)


def reserved_port() -> int:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


def wait_ready(proc: subprocess.Popen, port: int, timeout: float = 180.0) -> float:
    start = time.monotonic()
    while time.monotonic() - start < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"service exited before ready with code {proc.returncode}")
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
            conn.request("GET", "/health")
            response = conn.getresponse()
            body = response.read().decode("utf-8", "replace")
            conn.close()
            if response.status == 200 and '"ok"' in body:
                return (time.monotonic() - start) * 1000.0
        except OSError:
            pass
        time.sleep(0.05)
    raise RuntimeError("service did not become ready in time")


def stop_service(proc: subprocess.Popen, timeout: float = 30.0) -> int:
    if proc.poll() is None:
        proc.terminate()
    try:
        status = proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        status = proc.wait(timeout=10)
    return status


def post_json(port: int, request: dict) -> tuple[int, str, dict]:
    payload = json.dumps(request, ensure_ascii=False).encode("utf-8")
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
    conn.request("POST", "/v1/embeddings", body=payload, headers={"Content-Type": "application/json"})
    response = conn.getresponse()
    raw = response.read().decode("utf-8", "replace")
    conn.close()
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        parsed = {}
    return response.status, raw, parsed


def cosine(a: list[float], b: list[float]) -> float:
    if len(a) != len(b) or not a:
        return -2.0
    na = sum(x * x for x in a)
    nb = sum(x * x for x in b)
    if na <= 0.0 or nb <= 0.0:
        return -2.0
    return sum(x * y for x, y in zip(a, b)) / math.sqrt(na * nb)


def max_abs_diff(a: list[float], b: list[float]) -> float | None:
    if len(a) != len(b):
        return None
    return max((abs(x - y) for x, y in zip(a, b)), default=0.0)


def vector_of(reply: dict) -> list[float]:
    try:
        return list(map(float, reply["data"][0]["embedding"]))
    except (KeyError, TypeError, ValueError, IndexError):
        return []


def evaluate(case: dict, status: int, raw: str, reply: dict, *, vectors: dict[str, list[float]],
             t25a_vectors: dict[str, list[float]], official_raw: list[float]) -> dict:
    actual: dict = {"status": status, "json_ok": bool(reply)}
    passed = True
    reasons: list[str] = []
    vector = vector_of(reply) if status == 200 else []
    if status == 200:
        usage = reply.get("usage", {}) if isinstance(reply.get("usage"), dict) else {}
        tokens = usage.get("prompt_tokens")
        total = usage.get("total_tokens")
        norm = math.sqrt(sum(x * x for x in vector)) if vector else 0.0
        finite = bool(vector) and all(math.isfinite(x) for x in vector)
        data = reply.get("data") if isinstance(reply.get("data"), list) else []
        entry = data[0] if data and isinstance(data[0], dict) else {}
        actual.update({"model": reply.get("model"), "object": reply.get("object"),
                       "index": entry.get("index"), "entry_object": entry.get("object"),
                       "dimension": len(vector), "finite": finite, "l2_norm": norm,
                       "prompt_tokens": tokens, "total_tokens": total})
        passed = passed and bool(reply) and reply.get("model") == "wemm-embedding-omni-0.9b" and reply.get("object") == "list"
        passed = passed and actual["index"] == 0 and actual["entry_object"] == "embedding" and len(vector) == 1024
        passed = passed and finite and abs(norm - 1.0) <= 0.005 and tokens == total
        if "tokens" in case:
            passed = passed and tokens == case["tokens"]
            if not passed: reasons.append(f"expected usage {case['tokens']} tokens, got {tokens}/{total}")
        if case.get("ref_t19_raw"):
            cos = cosine(vector, official_raw)
            actual["cosine_vs_t19_official_fp32_raw"] = cos
            passed = passed and cos >= 0.999
            if cos < 0.999: reasons.append(f"cosine vs T19 raw {cos}")
        if "reference_key" in case:
            cos = cosine(vector, t25a_vectors[case["reference_key"]])
            actual["cosine_vs_official_fp32_configured"] = cos
            actual["reference_key"] = case["reference_key"]
            passed = passed and cos >= 0.999
            if cos < 0.999: reasons.append(f"cosine vs configured reference {cos}")
        if "same_as" in case:
            diff = max_abs_diff(vector, vectors[case["same_as"]])
            actual["same_as"] = case["same_as"]; actual["max_abs_diff"] = diff
            passed = passed and diff is not None and diff <= 1e-6
            if not passed: reasons.append(f"diff vs {case['same_as']} {diff}")
        for other in case.get("distinct_from", []):
            cos = cosine(vector, vectors[other]); diff = max_abs_diff(vector, vectors[other])
            actual.setdefault("cosine_distinct", {})[other] = cos
            actual.setdefault("max_abs_diff_distinct", {})[other] = diff
            passed = passed and cos < 0.99 and diff is not None and diff > 0.01
            if not (cos < 0.99 and diff is not None and diff > 0.01): reasons.append(f"not distinct from {other}: cos={cos} diff={diff}")
        actual["embedding"] = vector
        actual["raw_response"] = raw[:400] if len(raw) <= 400 else None
    else:
        error = reply.get("error", "") if isinstance(reply, dict) else ""
        actual.update({"error": error, "raw_response": raw[:800]})
        passed = passed and status == case.get("status", 400) and bool(error)
        for needle in case.get("error_contains", []):
            passed = passed and needle in error
            if needle not in error: reasons.append(f"error missing {needle!r}")
    if passed and case.get("status", 200) != status:
        passed = False
    case["actual"] = actual
    case["reasons"] = reasons
    case["passed"] = passed
    return case


def run_service(exe: str, model_dir: Path, cache_dir: Path, tmp_dir: Path, log_path: Path,
                cases: list[dict], t25a_vectors: dict[str, list[float]], official_raw: list[float]) -> tuple[list[dict], dict]:
    port = reserved_port()
    env = dict(os.environ)
    env["TMPDIR"] = str(tmp_dir)
    args = [exe, "-m", str(model_dir), "--host", "127.0.0.1", "--port", str(port), "--cache-dir", str(cache_dir)]
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("wb") as log_file:
        proc = subprocess.Popen(args, stdout=log_file, stderr=subprocess.STDOUT, env=env)
        try:
            ready_ms = wait_ready(proc, port)
            result: dict = {"pid": proc.pid, "port": port, "ready_ms": ready_ms, "model_dir": str(model_dir),
                            "cache_dir": str(cache_dir), "cases": []}
            vectors: dict[str, list[float]] = {}
            for case in cases:
                status, raw, reply = post_json(port, case["request"])
                if isinstance(case["request"].get("input"), str) and len(case["request"]["input"]) > 200:
                    case["display_input"] = f"{case.get('display_kind', 'long text')} ({len(case['request']['input'])} chars)"
                evaluate(case, status, raw, reply, vectors=vectors, t25a_vectors=t25a_vectors, official_raw=official_raw)
                if status == 200 and vector_of(reply):
                    vectors[case["id"]] = vector_of(reply)
                result["cases"].append(case)
            result["success_count"] = sum(1 for c in cases if c["actual"]["status"] == 200)
        finally:
            status = stop_service(proc)
        log_text = log_path.read_text(encoding="utf-8", errors="replace")
        result["request_ok_log_lines"] = log_text.count("wemm request ok:")
        result["marker_match_log_lines"] = log_text.count("final_token_id=248077 final_token_matches=true")
        result["exit_code"] = status
        result["log_file"] = str(log_path)
    return cases, result


def build_official_cases() -> list[dict]:
    wrapped = "\n\n<|im_start|>user\nhello world<|im_end|>\n<embedding>"
    wrapped_no_marker = "<|im_start|>user\nhello world<|im_end|>\n"
    return [
        {"id": "official/raw-default", "request": {"input": "hello world"}, "tokens": 7, "ref_t19_raw": True,
         "expected": "HTTP 200；prompts={} 原生 raw，7 tokens，与官方 PyTorch FP32 raw 参考余弦≥0.999"},
        {"id": "official/raw-explicit", "request": {"input": "hello world", "input_type": "raw"}, "tokens": 7,
         "same_as": "official/raw-default", "expected": "HTTP 200；显式 raw 等同省略，7 tokens、向量相同"},
        {"id": "official/query", "request": {"input": "hello world", "input_type": "query"}, "tokens": 7,
         "same_as": "official/raw-default", "ref_t19_raw": True,
         "expected": "HTTP 200；官方 prompts={} 无虚构前缀，7 tokens、与 raw 相同且匹配官方 FP32"},
        {"id": "official/document", "request": {"input": "hello world", "input_type": "document"}, "tokens": 7,
         "same_as": "official/raw-default", "ref_t19_raw": True,
         "expected": "HTTP 200；官方 prompts={} 无虚构前缀，7 tokens、与 raw 相同且匹配官方 FP32"},
        {"id": "official/flat-object-query", "request": {"input": {"text": "hello world", "input_type": "query"}}, "tokens": 7,
         "same_as": "official/raw-default", "expected": "HTTP 200；扁平纯文本对象 input_type 路径亦等同 raw"},
        {"id": "official/prerendered-raw", "request": {"input": wrapped}, "tokens": 7, "same_as": "official/raw-default",
         "expected": "HTTP 200；官方 _plain_text 拆包并重渲一次，无双层 user 前缀/双 <embedding>"},
        {"id": "official/prerendered-raw-no-marker", "request": {"input": wrapped_no_marker}, "tokens": 7,
         "same_as": "official/raw-default", "expected": "HTTP 200；不要求输入必须带尾随 <embedding>，补恰一个"},
        {"id": "official/prerendered-query", "request": {"input": wrapped, "input_type": "query"}, "tokens": 7,
         "same_as": "official/raw-default", "expected": "HTTP 200；已包装 raw 输入在空模板目录下仍与 raw 相同"},
        {"id": "official/boundary-raw-57", "request": {"input": BOUNDARY}, "tokens": 57,
         "display_kind": "26 × hello world",
         "expected": "HTTP 200；官方分词 57 tokens 在 64 桶内，usage=57"},
        {"id": "official/unknown-prompt-name", "request": {"input": "hello world", "prompt_name": "NoSuchTask"}, "status": 400,
         "error_contains": ["prompt_name", "NoSuchTask", "no non-empty prompts"],
         "expected": "HTTP 400；未配置 prompt_name 点名值与空目录"},
        {"id": "official/empty-prompt-name", "request": {"input": "hello world", "prompt_name": ""}, "status": 400,
         "error_contains": ["prompt_name", "non-empty"], "expected": "HTTP 400；空 prompt_name 在前端拒绝"},
        {"id": "official/conflict", "request": {"input": "hello world", "input_type": "query", "prompt_name": "query"}, "status": 400,
         "error_contains": ["prompt_name", "input_type", "cannot be combined"],
         "expected": "HTTP 400；non-raw input_type 与 prompt_name 冲突"},
        {"id": "official/invalid-type-string", "request": {"input": "hello world", "input_type": "clustering"}, "status": 400,
         "error_contains": ["input_type", "clustering"], "expected": "HTTP 400；未知 input_type 点名非法值"},
        {"id": "official/invalid-type-number", "request": {"input": "hello world", "input_type": 7}, "status": 400,
         "error_contains": ["input_type"], "expected": "HTTP 400；非字符串 input_type"},
        {"id": "official/invalid-type-bool", "request": {"input": "hello world", "input_type": True}, "status": 400,
         "error_contains": ["input_type"], "expected": "HTTP 400；布尔 input_type"},
        {"id": "official/malformed-missing-close", "request": {"input": "<|im_start|>user\nhello world<|im_end|>\nextra"}, "status": 400,
         "error_contains": ["Embedding chat requires one user turn without a generation prompt"],
         "expected": "HTTP 400；已包装输入缺少合法 <|im_end|> 闭合，官方诊断原文"},
        {"id": "official/recovery", "request": {"input": "hello world"}, "tokens": 7, "same_as": "official/raw-default",
         "expected": "HTTP 200；全部拒绝后立即恢复，向量逐值等于基线"},
    ]


def build_configured_cases(prompts: dict[str, str]) -> list[dict]:
    q = prompts["query"]
    d = prompts["document"]
    c = prompts["Classification"]
    wrapped_query = "\n\n<|im_start|>user\nhello world<|im_end|>\n<embedding>"
    return [
        {"id": "configured/raw-default", "request": {"input": "hello world"}, "tokens": 7, "ref_t19_raw": True,
         "expected": "HTTP 200；raw 不注入配置模板，7 tokens，匹配 T19 官方 raw FP32"},
        {"id": "configured/query", "request": {"input": "hello world", "input_type": "query"}, "tokens": 16,
         "reference_key": "query-hello-configured", "distinct_from": ["configured/raw-default"],
         "expected": "HTTP 200；注入 config prompts.query + 换行，16 tokens，与官方 processor(instruction=...) FP32 余弦≥0.999，明确区别于 raw"},
        {"id": "configured/document", "request": {"input": "hello world", "input_type": "document"}, "tokens": 14,
         "reference_key": "document-hello-configured", "distinct_from": ["configured/raw-default", "configured/query"],
         "expected": "HTTP 200；注入 config prompts.document + 换行，14 tokens，匹配官方 FP32，区别于 raw/query"},
        {"id": "configured/classification", "request": {"input": "hello world", "prompt_name": "Classification"}, "tokens": 14,
         "reference_key": "classification-hello-configured",
         "distinct_from": ["configured/raw-default", "configured/query", "configured/document"],
         "expected": "HTTP 200；prompt_name 选择任意已配置键，14 tokens，匹配官方 FP32，区别于 raw/query/document"},
        {"id": "configured/explicit-raw-classification", "request": {"input": "hello world", "input_type": "raw", "prompt_name": "Classification"},
         "tokens": 14, "same_as": "configured/classification",
         "expected": "HTTP 200；显式 raw + prompt_name 等同省略 input_type"},
        {"id": "configured/prompt-name-query", "request": {"input": "hello world", "prompt_name": "query"}, "tokens": 16,
         "same_as": "configured/query", "reference_key": "query-hello-configured",
         "expected": "HTTP 200；prompt_name=query 与 input_type=query 选择同一配置模板"},
        {"id": "configured/prerendered-query-plain", "request": {"input": wrapped_query, "input_type": "query"}, "tokens": 16,
         "same_as": "configured/query", "expected": "HTTP 200；已渲染 raw 用户轮拆包后应用 query 一次，16 tokens，无重复标记"},
        {"id": "configured/already-prefixed-query", "request": {"input": q + "\nhello world", "input_type": "query"}, "tokens": 16,
         "same_as": "configured/query", "expected": "HTTP 200；已带配置 query 前缀不再叠加，16 tokens，向量等于规范请求"},
        {"id": "configured/prerendered-already-prefixed-query",
         "request": {"input": "\n<|im_start|>user\n" + q + "\nhello world<|im_end|>\n<embedding>", "input_type": "query"},
         "tokens": 16, "same_as": "configured/query", "expected": "HTTP 200；已包装且已有 query 前缀，拆包/防重复后仍单前缀单标记"},
        {"id": "configured/already-prefixed-document", "request": {"input": d + "\nhello world", "input_type": "document"},
         "tokens": 14, "same_as": "configured/document", "expected": "HTTP 200；已带配置 document 前缀不再叠加"},
        {"id": "configured/already-prefixed-classification",
         "request": {"input": c + "\nhello world", "prompt_name": "Classification"}, "tokens": 14,
         "same_as": "configured/classification", "expected": "HTTP 200；prompt_name 内容已带同前缀不再叠加"},
        {"id": "configured/conflict", "request": {"input": "hello world", "input_type": "query", "prompt_name": "Classification"},
         "status": 400, "error_contains": ["prompt_name", "input_type", "cannot be combined", "query", "Classification"],
         "expected": "HTTP 400；non-raw input_type + prompt_name 冲突"},
        {"id": "configured/unknown-prompt-name", "request": {"input": "hello world", "prompt_name": "NoSuchTask"},
         "status": 400, "error_contains": ["prompt_name", "NoSuchTask", "Classification", "query", "document"],
         "expected": "HTTP 400；未知/未配置 prompt_name 点名值及已配置键"},
        {"id": "configured/empty-prompt-name", "request": {"input": "hello world", "prompt_name": ""}, "status": 400,
         "error_contains": ["prompt_name", "non-empty"], "expected": "HTTP 400；空 prompt_name"},
        {"id": "configured/malformed-wrapper", "request": {"input": "\n<|im_start|>user\nhello world", "input_type": "document"},
         "status": 400, "error_contains": ["Embedding chat requires one user turn without a generation prompt"],
         "expected": "HTTP 400；缺少闭合的已包装用户轮被拒绝"},
        {"id": "configured/boundary-raw-57", "request": {"input": BOUNDARY}, "tokens": 57,
         "display_kind": "26 × hello world",
         "expected": "HTTP 200；raw 57 tokens（64 桶内），不截断"},
        {"id": "configured/boundary-query-66", "request": {"input": BOUNDARY, "input_type": "query"}, "status": 400,
         "display_kind": "26 × hello world", "error_contains": ["too long", "64", "66"],
         "expected": "HTTP 400；配置 query 模板计入真实预算 66 tokens > 64，报告真实计数且不截断"},
        {"id": "configured/boundary-classification-64", "request": {"input": BOUNDARY, "prompt_name": "Classification"},
         "tokens": 64, "display_kind": "26 × hello world",
         "expected": "HTTP 200；Classification 模板恰好计入 64 tokens，边界通过"},
        {"id": "configured/recovery-after-rejects", "request": {"input": "hello world", "input_type": "query"}, "tokens": 16,
         "same_as": "configured/query", "expected": "HTTP 200；超限/非法请求后立即恢复并等于 query 基线"},
    ]


def md_escape(value: str) -> str:
    return value.replace("|", "\\|").replace("\n", "\\n").replace("\r", "\\r")


def write_markdown(path: Path, report: dict) -> None:
    b = chr(96)
    lines = [
        "# T25a「WeMM 输入任务语义」可复现证据", "",
        f"- 结论：{'通过' if report['all_passed'] else '未通过'}；机器可读主证据 {b}{path.with_suffix('.json').name}{b}。",
        f"- 官方模型：{b}tencent/WeMM-Embedding-Omni-0.9B{b} @ {b}027287f57de3d701f73361bfd35a141c997ebd81{b}，只读目录 {b}"
        + report["model_dir"] + b + "。",
        f"- 官方配置事实：{b}config_sentence_transformers.json{b} 中 {b}prompts={{}}{b}；官方 SentenceTransformer 的 {b}encode(){b} / {b}encode_query(){b} / {b}encode_document(){b} 对该模型均不添加任务前缀，仅用 WeMM 原生用户轮模板加末尾 {b}<embedding>{b}(248077)。因此正式目录的 raw/query/document 返回同一官方向量；**不编造非官方前缀**。",
        f"- 配置模板验证：第二段真实服务使用临时目录（只读权重/配置符号链接 + 临时 {b}config_sentence_transformers.json{b}）注入测试用 {b}query{b}/{b}document{b}/{b}Classification{b} 指令，仅验证数据驱动、幂等与预算能力，不宣称这些是官方模型随附模板。其独立官方参考由 {b}tools/t25a_reference/generate_reference.py{b} 调官方 {b}processor.prepare({{text,instruction}}){b} + PyTorch FP32 {b}AutoModel{b} 生成。",
        f"- 实际档位：{b}requested_quant=original{b}，{b}profile=ane-fp16+cpu-fp32{b}，私有 ANE 24 层主干 + CPU FP32 辅助；真实服务日志见同前缀 {b}.official-service.log{b} / {b}.configured-service.log{b}，逐请求 {b}final_token_id=248077 final_token_matches=true{b} 与 {b}wemm request ok{b} 计数与成功请求一致。",
        "- README/运行时零 Python 依赖；本采集器、官方参考生成器只在验收 Python venv 中运行。",
        "",
    ]
    for service in report["services"]:
        lines += [
            f"## {service['label']} 服务逐项结果", "",
            f"- 模型目录：{b}{service['model_dir']}{b}；缓存：{b}{service['cache_dir']}{b}；PID {service['pid']}；就绪 {service['ready_ms']:.0f} ms；SIGTERM 退出码 {service['exit_code']}。",
            f"- 成功请求 {service['success_count']}；日志 {b}wemm request ok:{b} {service['request_ok_log_lines']} 行；末尾标记匹配 {service['marker_match_log_lines']} 行。",
            "", f"| 输入/任务 | 输入 | 预期 | 实际结果 | 判定 |", "| --- | --- | --- | --- | --- |",
        ]
        for case in service["cases"]:
            a = case["actual"]
            req = case["request"]
            input_desc = case.get("display_input") or json.dumps(req, ensure_ascii=False)
            if len(input_desc) > 220:
                input_desc = input_desc[:217] + "..."
            if a["status"] == 200:
                pieces = [f"HTTP 200", f"{a.get('prompt_tokens')}/{a.get('total_tokens')} tokens",
                          f"{a.get('dimension')} 维", f"L2范数 {a.get('l2_norm', 0):.6f}"]
                if "cosine_vs_t19_official_fp32_raw" in a:
                    pieces.append(f"cos(T19 raw)={a['cosine_vs_t19_official_fp32_raw']:.6f}")
                if "cosine_vs_official_fp32_configured" in a:
                    pieces.append(f"cos(official configured)={a['cosine_vs_official_fp32_configured']:.6f}")
                if "max_abs_diff" in a:
                    pieces.append(f"maxdiff({a['same_as']})={a['max_abs_diff']:.3g}")
                if a.get("cosine_distinct"):
                    pieces.append("distinct cosines=" + ", ".join(f"{k}={v:.4f}" for k, v in a["cosine_distinct"].items()))
                actual_text = "; ".join(pieces)
            else:
                actual_text = f"HTTP {a['status']}; {a.get('error', '')}"
            verdict = "PASS" if case["passed"] else "FAIL: " + "; ".join(case["reasons"])
            lines.append(f"| {b}{case['id']}{b} | {b}{md_escape(input_desc)}{b} | {md_escape(case['expected'])} | {md_escape(actual_text)} | {md_escape(verdict)} |")
        lines.append("")
    lines += [
        "## 重放与回归", "",
        f"- 官方参考（配置模板三例）由 {b}generate_reference.py{b} 离线生成：{b}tools/t25a_reference/references/WeMM-Embedding-Omni-0.9B-t25a/{b}。",
        f"- 真实进程黑盒：{b}wemm_task_blackbox_tests{b} 执行同口径双服务断言，输出见 {b}docs/evidence/t25a-wemm-task-semantics.blackbox-tests.txt{b}。",
        f"- 纯单测：{b}wemm_task_prompt_tests{b}（配置文件/数据驱动/幂等/官方诊断/精确官方 token id 含 57、64、66 边界）、{b}wemm_tokenizer_tests{b}、{b}embedding_http_tests{b}、{b}wemm_tests{b}，输出见同前缀 {b}.unit-tests.txt{b}。",
        f"- 只读源：正式服务前后目录条目/大小/mtime 与 {b}config_sentence_transformers.json{b} SHA-256 不变，由黑盒断言。",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--t19-reference-dir", type=Path, required=True)
    parser.add_argument("--t25a-reference-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--evidence-dir", type=Path, required=True)
    parser.add_argument("--prefix", default="t25a-wemm-task-semantics")
    args = parser.parse_args()
    exe = str(args.exe.resolve())
    model_dir = args.model_dir.resolve()
    t25a_dir = args.t25a_reference_dir.resolve()
    args.evidence_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((t25a_dir / "manifest.json").read_text(encoding="utf-8"))
    t25a_vectors = json.loads((t25a_dir / "vectors.json").read_text(encoding="utf-8"))
    prompts = manifest["test_prompts"]
    official_raw = np.load(args.t19_reference_dir / "vectors.npz")["text-en-basic__1024"].astype(float).tolist()

    tmp_parent = os.environ.get("TMPDIR", "/tmp")
    Path(tmp_parent).mkdir(parents=True, exist_ok=True)
    temp_root = Path(tempfile.mkdtemp(prefix="ghostane-t25a-collect-", dir=tmp_parent))
    service_tmp = temp_root / "tmp"
    service_tmp.mkdir()
    results = []
    try:
        official_cases = build_official_cases()
        official_log = args.evidence_dir / f"{args.prefix}.official-service.log"
        _, official_result = run_service(exe, model_dir, args.cache_dir, service_tmp, official_log,
                                         official_cases, t25a_vectors, official_raw)
        official_result["label"] = "A. 官方 prompts={}（原始只读目录）"
        results.append(official_result)

        custom_dir = temp_root / "configured-model"
        custom_dir.mkdir()
        for name in ("config.json", "tokenizer.json", "model.safetensors"):
            (custom_dir / name).symlink_to(model_dir / name)
        config = {"model_type": "SentenceTransformer", "prompts": prompts}
        (custom_dir / "config_sentence_transformers.json").write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        configured_cases = build_configured_cases(prompts)
        configured_log = args.evidence_dir / f"{args.prefix}.configured-service.log"
        _, configured_result = run_service(exe, custom_dir, args.cache_dir, service_tmp, configured_log,
                                           configured_cases, t25a_vectors, official_raw)
        configured_result["label"] = "B. 临时配置模板（官方权重只读符号链接 + 测试 prompts）"
        configured_result["temporary_config"] = config
        results.append(configured_result)
    finally:
        shutil.rmtree(temp_root, ignore_errors=True)

    all_cases = [case for service in results for case in service["cases"]]
    all_passed = all(case["passed"] for case in all_cases)
    for service in results:
        all_passed = all_passed and service["exit_code"] == 0
        all_passed = all_passed and service["request_ok_log_lines"] == service["success_count"]
        all_passed = all_passed and service["marker_match_log_lines"] == service["success_count"]
    report = {
        "task": "T25a WeMM 输入任务语义", "model_id": "tencent/WeMM-Embedding-Omni-0.9B",
        "revision": "027287f57de3d701f73361bfd35a141c997ebd81", "model_dir": str(model_dir),
        "official_config_sentence_transformers": json.loads((model_dir / "config_sentence_transformers.json").read_text(encoding="utf-8")),
        "configured_test_prompts": prompts,
        "all_passed": all_passed, "checks": len(all_cases),
        "passed_checks": sum(1 for c in all_cases if c["passed"]), "services": results,
    }
    json_path = args.evidence_dir / f"{args.prefix}.json"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_markdown(args.evidence_dir / f"{args.prefix}.md", report)
    print(json.dumps({"all_passed": all_passed, "checks": len(all_cases),
                      "passed": report["passed_checks"], "json": str(json_path),
                      "services": [{"label": s["label"], "exit_code": s["exit_code"], "success": s["success_count"],
                                    "ok_log": s["request_ok_log_lines"], "marker_log": s["marker_match_log_lines"]}
                                   for s in results]}))
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
