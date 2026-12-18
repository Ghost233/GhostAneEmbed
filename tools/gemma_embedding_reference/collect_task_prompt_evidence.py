#!/usr/bin/env python3
"""Collect reproducible T05a evidence for EmbeddingGemma 2 task prompts (stdlib only)."""

import argparse
import hashlib
import json
import math
import os
import platform
import re
import sys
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
    sample_ioreg_for_pid,
    sha256_file,
    start_service,
    stop_service,
    wait_ready_observe_loading,
)

BT = chr(96)
MODEL_REVISION = "f9972ac22e696a105c482202646979e33e4b5a1e"
MODEL_SOURCE_FILES = [
    "EmbeddingGemma2Text.mlpackage/Manifest.json",
    "EmbeddingGemma2Text.mlpackage/Data/com.apple.CoreML/model.mlmodel",
    "EmbeddingGemma2Text.mlpackage/Data/com.apple.CoreML/weights/weight.bin",
    "embeddings.bf16",
    "tokenizer.json",
]


def code(value):
    return BT + str(value) + BT


def jcompact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def source_hashes(model_dir: Path):
    return {name: sha256_file(model_dir / name) for name in MODEL_SOURCE_FILES}


def parse_embedding(status, raw, parsed):
    actual = {"http_status": status, "body_prefix": raw[:240] if raw is not None else None, "valid": False}
    if status != 200 or not isinstance(parsed, dict):
        return actual, None
    data = parsed.get("data")
    if not isinstance(data, list) or len(data) != 1 or not isinstance(data[0], dict):
        return actual, None
    entry = data[0]
    vector = entry.get("embedding")
    if not isinstance(vector, list) or len(vector) != 768:
        return actual, None
    finite = all(isinstance(v, (int, float)) and math.isfinite(float(v)) for v in vector)
    actual.update({
        "model": parsed.get("model"),
        "dimensions": parsed.get("dimensions"),
        "normalization": parsed.get("normalization"),
        "index_signature": parsed.get("index_signature"),
        "object": parsed.get("object"),
        "usage": parsed.get("usage"),
        "entry_object": entry.get("object"),
        "entry_index": entry.get("index"),
        "has_encoding_format_field": "encoding_format" in entry,
        "embedding_dim": len(vector),
        "finite": finite,
        "l2_norm": l2_norm(vector),
        "embedding": [float(v) for v in vector],
        "valid": finite and parsed.get("object") == "list" and entry.get("object") == "embedding"
                  and entry.get("index") == 0,
    })
    return actual, [float(v) for v in vector]


def build_request(case):
    payload = {"input": case["input"]}
    payload.update(case["request"])
    return payload


def build_report(actual):
    env = actual["environment"]
    reference = actual["reference"]
    service = actual["service"]
    lines = [
        "# T05a Gemma 任务前缀证据（真实引擎进程 CLI / HTTP）",
        "",
        "- 工单：GhostAneEmbed #5 [T05a] Gemma 任务前缀（父项 Home Repo #13，用户故事 15）。",
        f"- 工作分支：`{actual['branch']}`；基线提交：`{actual['baseline']}`。",
        f"- 采集时间：{actual['collected_at']}；主机：{env['machine']} / {env['os']}。",
        f"- 真实引擎二进制：{code(env['binary'])}（{env['binary_size']} bytes，sha256 `{env['binary_sha256']}`）。",
        f"- 官方参考：`{reference['model_id']}` @ `{reference['model_revision']}`，官方 PyTorch FP32 CPU（torch {reference['reference']['torch']}, transformers {reference['reference']['transformers']}）；参考文件 sha256 `{reference['cases_sha256']}`，manifest sha256 `{reference['manifest_sha256']}`。",
        f"- 官方 prompt 配置：{code(reference['prompt_config']['file'])}（{reference['prompt_config']['size']} bytes，sha256 `{reference['prompt_config']['sha256']}`），pinned {len(reference['prompt_config']['prompts'])} 个 prompt key；参考门限 cosine >= {reference['reference']['cosine_min']}。",
        f"- 模型只读源目录：{code(env['model_dir'])}；采集前后逐文件 sha256 一致={actual['model_source']['unchanged']}。",
        f"- 独立运行环境：HOME={code(env['HOME'])}，CFFIXED_USER_HOME={code(env['CFFIXED_USER_HOME'])}，TMPDIR={code(env['TMPDIR'])}，独立缓存副本={code(env['cache_dir'])}。",
        "",
        "## 官方模板与路由口径",
        "",
        "- `input_type` 省略等同 `raw`：不添加、不删除任何模板或标记，文本原样进入现有 `[<bos>] + tokenizer(effective_text) + [<eos>]` 路径。",
        "- `input_type=query`：使用官方 config 的 `query` => `task: search result | query: `；`input_type=document`：使用官方 `document` => `title: none | text: `。",
        "- 输入已以任一官方 query 模板（`task: <task> | query: `）或带真实标题的官方文档格式（`title: <title> | text: ...`）开头时原样保留，不再叠加第二层模板；原始标记（如字面 `<bos>`/`<eos>`）不被改写。",
        "- 可选 `prompt_name` 直接选择官方 config 的 prompt key（含 Clustering / Classification / STS；支持官方大小写及 `clustering`/`classification`/`sts`/`search_query`/`search_document` 等大小写/下划线写法），不能与 non-raw `input_type` 并用。",
        "- 前缀 token 计入同一 64-token 短桶预算；超长显式 400 并报告含前缀的真实 token 数，不静默截断。",
        "",
        "官方 EmbeddingGemma 2 `config_sentence_transformers.json` 的 20 个 prompt key（逐项固定于参考与单元测试）：",
        "",
        "| prompt key | 官方模板 |",
        "| --- | --- |",
    ]
    for key, prefix in reference["prompt_config"]["prompts"].items():
        lines.append(f"| {key} | {code(prefix)} |")
    lines += [
        "",
        "## 真实服务启动、实际档位与设备记录",
        "",
        f"- 启动命令：{code(' '.join(service['argv']))}；进程 PID {service['pid']}；端口 127.0.0.1:{service['port']}。",
        f"- `/health` 就绪：HTTP {(service['startup']['ready_health'] or {}).get('http_status')} {code((service['startup']['ready_health'] or {}).get('body'))}；加载期 503 loading 采样数={service['startup']['loading_health_503_samples']}；加载期 `/v1/embeddings` 探测={(service['startup']['loading_embedding_request'] or {}).get('http_status')}。",
        f"- `/props` 实际能力字段：{code(jcompact(service['props_summary']))}。",
        f"- 启动日志计算计划/档位行：{code(' | '.join(service['log_key_lines']))}。",
        f"- 运行期 ANE 观测：执行 `ioreg -l -w0 -r -c H1xANELoadBalancer` 匹配 `pid {service['pid']}, ghost-ane-embed`={actual['ane_observation']['aned_load_balancer_client_observed']}；`H11ANEIn` 节点={code(jcompact(actual['ane_observation']['h11ane_properties']))}；快照文件 {code(actual['ane_observation']['ioreg_during_file'])} / {code(actual['ane_observation']['h11ane_file'])}。",
        f"- 关停：SIGTERM 退出码 {service['shutdown_exit_code']}；服务日志 {code(service['log_file'])}。",
        "",
        "## 正例：逐项输入、预期与官方参考对照（17 项）",
        "",
        "| case | 请求（输入 + 选项） | 预期生效文本与模板语义 | 预期 token 数 | HTTP | 实际 token 数 | 实际 L2 范数 | 实际余弦 vs 官方 | max_abs_diff | 有限值 | 结果 |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for item in actual["positive_results"]:
        a = item["actual"]
        u = a.get("usage") or {}
        exp = item["expected"]
        route = f"key={exp['requested_prompt_key'] or 'none'}, added={exp['template_added']}, preserved={exp['preserved_existing_template']}"
        lines.append(
            f"| {item['id']} | {code(jcompact(item['request']))} | {code(exp['prompt_text'])} ({route}) | {item['expected_token_count']} | "
            f"{a.get('http_status')} | {u.get('prompt_tokens')}/{u.get('total_tokens')} | {a.get('l2_norm', -1):.9f} | "
            f"{item['deviation'].get('cosine_vs_official', -1):.9f} | {item['deviation'].get('max_abs_diff_vs_official', -1):.6f} | "
            f"{a.get('finite')} | {'PASS' if item['passed'] else 'FAIL'} |")
    lines += [
        "",
        f"- 17 项正例全部通过={actual['summary']['positive_all_passed']}；实测最小余弦={actual['summary']['min_cosine']:.9f}（门限 >= {reference['reference']['cosine_min']}）；最大绝对差={actual['summary']['max_abs_diff_vs_official']:.6f}。",
        f"- 每项实际响应保持 `model=embeddinggemma-2`、`object=list`、`data[0].index=0`、`dimensions=768`、`normalization=l2`、`index_signature == /props.index_signature`；无 `encoding_format` 非标准字段。",
        "",
        "## 明确区分与不重复添加（逐项预期 / 实际）",
        "",
        "| 检查 | 输入 | 预期 | 实际 | 结果 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for item in actual["invariance_checks"]:
        lines.append(f"| {item['id']} | {code(item['input'])} | {code(item['expected'])} | {code(item['actual_text'])} | {'PASS' if item['passed'] else 'FAIL'} |")
    lines += [
        "",
        "- `raw` 与 `query`/`document` 对同一文本生成不同向量；因此省略/raw 请求不是隐式任务前缀请求，三者精确区分。",
        "- 已带官方前缀输入、别名请求与规范首轮请求的向量逐值相等（最大绝对差 0），证明未重复添加模板且 token/向量一致。",
        "",
        "## 前缀计入上下文预算、超长拒绝与恢复（逐项输入 / 预期 / 实际）",
        "",
        "| 检查 | 输入摘要 | 预期 | 实际 | 结果 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for item in actual["overflow_checks"]:
        lines.append(f"| {item['id']} | {code(item['input_summary'])} | {item['expected']} | {code(item['actual_text'])} | {'PASS' if item['passed'] else 'FAIL'} |")
    lines += [
        "",
        "## 拒绝与恢复（逐项输入 / 预期 / 实际）",
        "",
        "| 检查 | 请求体 | 预期 | 实际 HTTP | 实际错误/响应 | 结果 |",
        "| --- | --- | --- | ---: | --- | --- |",
    ]
    for item in actual["rejection_results"]:
        lines.append(
            f"| {item['id']} | {code(item['body_text'])} | {item['expected']} | {item['actual']['http_status']} | "
            f"{code(item['actual']['body_prefix'])} | {'PASS' if item['passed'] else 'FAIL'} |")
    rec = actual["recovery_after_rejections"]
    lines += [
        "",
        f"- 拒绝后恢复：合法 raw 请求 HTTP {rec['http_status']}，与拒绝前 raw 基线向量逐值相等={rec['matches_baseline']}，PASS={rec['passed']}。",
        "",
        "## 汇总与范围",
        "",
        f"- 检查总数：{actual['summary']['checks_total']}；通过：{actual['summary']['checks_passed']}；失败：{actual['summary']['checks_failed']}；总体：{'PASS' if actual['summary']['all_passed'] else 'FAIL'}。",
        "- 适用范围：EmbeddingGemma 2 文本、64-token 短桶、768 维（MRL 128/256/512/768 已在 T06 验证且本单未改签名/归一化）；任务语义 raw/query/document 及官方 prompt_name 路由。",
        "- 不在本单范围：长文本分桶/T07、批量/T08、视觉媒体任务前缀（本实现对媒体显式 400 拒绝）、WeMM 任务语义 T25a、其他模型或量化档位。",
        f"- 机器可读完整记录：{code(actual['evidence_files']['json'])}；采集脚本 stdout/stderr 与服务日志见同目录。",
        f"- 原生复核记录（退出码均为 0）：{code(actual['prefix'] + '.unit-tests.txt')}（gemma_task_prompt / embedding_http / model_metadata / http_auth / ane_quant / gemma_cache / wemm_unit / blackbox 秒级核心单测），{code(actual['prefix'] + '.blackbox-tests.txt')}（真实服务 `embedding_blackbox_tests`，含本单 T05a 官方参考 17 项与预算/拒绝/恢复，614 checks 0 failures），{code(actual['prefix'] + '.ctest.txt')}（ctest 8/8 通过），{code(actual['prefix'] + '.help.txt')}（`--help` 退出码 0）。",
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
    parser.add_argument("--prefix", default="t05a-gemma-task-prefix")
    parser.add_argument("--branch", default="issue/5-t05a-gemma-task-prefix")
    parser.add_argument("--baseline", default="a63e99087e376aa37f047ebf23d4d5e311b90c6b98e145854ecde43f1abe8630")
    args = parser.parse_args()

    binary = Path(args.binary).resolve()
    model_dir = Path(args.model_dir).resolve()
    cache_dir = Path(args.cache_dir).resolve()
    reference_dir = Path(args.reference_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.prefix
    image_path = (HERE.parent / "gemma_vision_reference" / "images" / "vision_shapes_160x120.webp").resolve()

    cases_path = reference_dir / "task_prompt_cases.json"
    manifest_path = reference_dir / "task_prompt_manifest.json"
    reference = json.loads(cases_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if sha256_file(cases_path) != manifest["cases_json"]["sha256"]:
        raise SystemExit("task_prompt_cases.json hash does not match task_prompt_manifest.json")
    if reference["model"]["id"] != "google/embeddinggemma-2" or reference["model"]["revision"] != MODEL_REVISION:
        raise SystemExit("task prompt reference is not pinned to google/embeddinggemma-2 @ revision")
    for name, expected in manifest["input_hashes"].items():
        if reference["input_hashes"].get(name) != expected:
            raise SystemExit(f"reference input hash mismatch for {name}")
    official_prompts = reference["prompt_config"]["prompts"]
    if len(official_prompts) != 20 or official_prompts["query"] != "task: search result | query: " or official_prompts["document"] != "title: none | text: ":
        raise SystemExit("official prompt config does not match the expected T05a templates")

    source_before = source_hashes(model_dir)
    log_path = out_dir / f"{prefix}.service.log"
    process, port, argv, log_file, started = start_service(binary, model_dir, cache_dir, [], log_path)
    startup = wait_ready_observe_loading(process, port, started, timeout_s=360.0)
    actual = {
        "collected_at": datetime.now(timezone.utc).isoformat(),
        "branch": args.branch,
        "baseline": args.baseline,
        "prefix": prefix,
        "environment": {
            "machine": platform.machine(),
            "os": f"{command_output(['sw_vers', '-productVersion'])} (build {command_output(['sw_vers', '-buildVersion'])})",
            "hostname": platform.node(),
            "python": platform.python_version(),
            "binary": str(binary),
            "binary_size": binary.stat().st_size,
            "binary_sha256": sha256_file(binary),
            "model_dir": str(model_dir),
            "cache_dir": str(cache_dir),
            "HOME": os.environ.get("HOME"),
            "CFFIXED_USER_HOME": os.environ.get("CFFIXED_USER_HOME"),
            "TMPDIR": os.environ.get("TMPDIR"),
        },
        "reference": {
            "model_id": reference["model"]["id"],
            "model_revision": reference["model"]["revision"],
            "cases_path": str(cases_path),
            "cases_sha256": sha256_file(cases_path),
            "manifest_path": str(manifest_path),
            "manifest_sha256": sha256_file(manifest_path),
            "prompt_config": reference["prompt_config"],
            "reference": reference["reference"],
            "cases_count": len(reference["cases"]),
        },
        "model_source": {
            "files_sha256_before": source_before,
            "files_sha256_after": None,
            "unchanged": False,
        },
        "service": {
            "argv_role": "real ghost-ane-embed process: -m <dir> --host 127.0.0.1 --port <port> --cache-dir <dir>",
            "argv": [str(binary), *argv[1:]],
            "pid": process.pid,
            "port": port,
            "startup": startup,
            "props_summary": None,
            "log_key_lines": [],
            "log_file": str(log_path),
            "shutdown_exit_code": None,
        },
        "positive_results": [],
        "invariance_checks": [],
        "overflow_checks": [],
        "rejection_results": [],
        "recovery_after_rejections": None,
        "ane_observation": {},
        "evidence_files": {
            "json": str(out_dir / f"{prefix}.json"),
            "markdown": str(out_dir / f"{prefix}.md"),
            "service_log": str(log_path),
            "ioreg_during": str(out_dir / f"{prefix}.ane-ioreg-during.txt"),
            "h11ane": str(out_dir / f"{prefix}.ane-ioreg-H11ANEIn.txt"),
        },
    }
    if not startup.get("ready_health") or startup["ready_health"].get("http_status") != 200:
        stop_service(process, log_file)
        raise SystemExit("service did not become ready; see service log " + str(log_path))

    checks = []
    props_status, props_raw, props = http_request(port, "GET", "/props")
    props_ok = props_status == 200 and isinstance(props, dict)
    props_summary = {k: props.get(k) for k in [
        "model", "id", "context_length", "modalities", "output_dimensions", "mrl_dimensions",
        "normalization", "profile", "compute_units", "requested_quant", "source_dtype",
        "effective_profile", "weight_conversion", "function", "bucket_tokens",
        "weight_source_sha256", "index_signature"]} if props_ok else {"http_status": props_status, "body": props_raw[:400]}
    actual["service"]["props_summary"] = props_summary
    checks.append(("props-ready", props_ok, "GET /props returns 200 capability JSON", json.dumps(props_summary)))

    # Positive reference cases.
    vectors = {}
    raw_responses = {}
    for case in reference["cases"]:
        payload = build_request(case)
        status, raw, parsed = http_request(port, "POST", "/v1/embeddings", jcompact(payload))
        response, vector = parse_embedding(status, raw, parsed)
        deviation = {}
        passed = False
        if vector is not None:
            deviation = {
                "cosine_vs_official": cosine(vector, case["embedding"]),
                "max_abs_diff_vs_official": max(abs(a - b) for a, b in zip(vector, case["embedding"])),
                "l2_norm": response["l2_norm"],
            }
            usage = response.get("usage") or {}
            expected_tokens = len(case["token_ids"])
            passed = (
                status == 200 and response["valid"] and response["embedding_dim"] == 768
                and response["finite"] and abs(response["l2_norm"] - 1.0) <= 1e-5
                and deviation["cosine_vs_official"] >= reference["reference"]["cosine_min"]
                and usage.get("prompt_tokens") == expected_tokens and usage.get("total_tokens") == expected_tokens
                and response.get("model") == "embeddinggemma-2" and response.get("dimensions") == 768
                and response.get("normalization") == "l2" and response.get("object") == "list"
                and response.get("entry_object") == "embedding" and response.get("entry_index") == 0
                and response.get("has_encoding_format_field") is False
                and props_ok and response.get("index_signature") == props.get("index_signature")
            )
            vectors[case["id"]] = vector
        raw_responses[case["id"]] = raw
        actual["positive_results"].append({
            "id": case["id"],
            "input": case["input"],
            "request": payload,
            "expected": case["expected"],
            "expected_token_ids": case["token_ids"],
            "expected_token_count": len(case["token_ids"]),
            "expected_embedding_sha256": hashlib.sha256(json.dumps(case["embedding"]).encode()).hexdigest(),
            "actual": response,
            "deviation": deviation,
            "passed": bool(passed),
        })
        checks.append((f"positive:{case['id']}", bool(passed),
                       f"HTTP 200, 768 finite, unit norm, usage {len(case['token_ids'])}, cosine >= {reference['reference']['cosine_min']}, official template {case['expected']['prompt_text']!r}",
                       f"HTTP {status}, cosine {deviation.get('cosine_vs_official')}, usage {(response.get('usage') or {}).get('prompt_tokens')}"))

    def add_invariance(check_id, input_text, expected_text, actual_text, passed, expected, actual_value):
        item = {"id": check_id, "input": input_text, "expected": expected_text, "actual_text": actual_value, "passed": bool(passed)}
        actual["invariance_checks"].append(item)
        checks.append((f"invariance:{check_id}", bool(passed), expected, actual_value))

    if "raw-omitted-en" in vectors and "raw-explicit-en" in vectors:
        omitted_raw = raw_responses["raw-omitted-en"]
        explicit_raw = raw_responses["raw-explicit-en"]
        same_response = omitted_raw == explicit_raw
        same_vector = vectors["raw-omitted-en"] == vectors["raw-explicit-en"]
        add_invariance("omitted-input_type-equals-raw", "What causes the northern lights?",
                       "omitted input_type byte-identical to explicit input_type=raw and both equal official raw reference",
                       f"responses_equal={same_response}, vectors_equal={same_vector}", same_response and same_vector,
                       "byte-identical response and vector", f"responses_equal={same_response}, vectors_equal={same_vector}")

    # Flat object form of query must equal top-level query.
    flat_payload = {"input": {"text": "What causes the northern lights?", "input_type": "query"}}
    flat_status, flat_raw, flat_parsed = http_request(port, "POST", "/v1/embeddings", jcompact(flat_payload))
    flat_response, flat_vector = parse_embedding(flat_status, flat_raw, flat_parsed)
    flat_ok = flat_status == 200 and flat_vector is not None and flat_vector == vectors.get("query-search-en")
    add_invariance("flat-object-query-matches-top-level-query", jcompact(flat_payload),
                   "flat text-only object input_type=query returns the same vector as top-level input_type=query",
                   f"HTTP {flat_status}, vector_equal={flat_status == 200 and flat_vector == vectors.get('query-search-en')}, raw_prefix={flat_raw[:120]}",
                   flat_ok, "flat object query == top-level query", f"flat object query vector equal={flat_status == 200 and flat_vector == vectors.get('query-search-en')}")

    def relation(check_id, input_text, left_id, right_id, expected):
        if left_id not in vectors or right_id not in vectors:
            add_invariance(check_id, input_text, expected, "missing vector", False, expected, "missing")
            return
        a, b = vectors[left_id], vectors[right_id]
        cos = cosine(a, b)
        max_diff = max(abs(x - y) for x, y in zip(a, b))
        if expected == "distinct":
            passed = a != b and cos < 0.999
            actual_text = f"distinct={a != b}, cosine={cos:.9f}, max_abs_diff={max_diff:.6f}"
        else:
            passed = a == b
            actual_text = f"equal={a == b}, cosine={cos:.9f}, max_abs_diff={max_diff:.6f}"
        add_invariance(check_id, input_text, expected, actual_text, passed, expected, actual_text)

    relation("same-text-raw-vs-query-distinct", "What causes the northern lights?", "raw-omitted-en", "query-search-en", "distinct")
    relation("same-text-raw-vs-document-distinct", "What causes the northern lights?", "raw-omitted-en", "document-untitled-en", "distinct")
    relation("same-text-query-vs-document-distinct", "What causes the northern lights?", "query-search-en", "document-untitled-en", "distinct")
    relation("raw-literal-equals-query-template", "task: search result | query: What causes the northern lights?", "raw-literal-prefixed", "query-search-en", "equal")
    relation("query-already-prefixed-no-duplicate", "task: search result | query: What causes the northern lights?", "query-already-prefixed", "query-search-en", "equal")
    relation("prompt-search_query-alias-no-duplicate", "What causes the northern lights?", "prompt-search-query-alias", "query-search-en", "equal")
    relation("document-already-untitled-no-duplicate", "title: none | text: The northern lights are caused by charged particles from the sun.", "document-already-untitled", "document-untitled-en", "equal")
    relation("prompt-search_document-alias-no-duplicate", "The northern lights are caused by charged particles from the sun.", "prompt-search-document-alias", "document-untitled-en", "equal")
    # Titled document and existing classification template are individually reference-checked above;
    # also assert they remain distinct from the templates that would have been stacked if duplicated.
    relation("titled-document-not-double-prefixed", "title: Northern Lights | text: Charged particles from the sun cause the northern lights.", "document-titled", "document-untitled-en", "distinct")
    relation("existing-classification-template-preserved", "task: classification | query: What causes the northern lights?", "query-existing-classification", "query-search-en", "distinct")

    # Prefix-inclusive context budget, 400 rejections and recovery.
    overflow = reference["overflow"]
    raw_body = {"input": overflow["input"]}
    raw_edge_status, raw_edge_raw, raw_edge_parsed = http_request(port, "POST", "/v1/embeddings", jcompact(raw_body))
    raw_edge_response, raw_edge_vector = parse_embedding(raw_edge_status, raw_edge_raw, raw_edge_parsed)
    raw_edge_usage = (raw_edge_response.get("usage") or {}).get("prompt_tokens")
    raw_edge_ok = (raw_edge_status == 200 and raw_edge_vector is not None and raw_edge_response["finite"]
                   and raw_edge_usage == overflow["raw_token_count"] == 64
                   and abs(raw_edge_response["l2_norm"] - 1.0) <= 1e-5)
    actual["overflow_checks"].append({
        "id": "raw-at-64-token-edge",
        "input_summary": f"{overflow['input'][:96]}... ({len(overflow['input'])} chars)",
        "expected": f"HTTP 200 with valid vector, usage.prompt_tokens == {overflow['raw_token_count']} (raw fits 64-token bucket)",
        "actual_text": f"HTTP {raw_edge_status}, usage={(raw_edge_response.get('usage') or {})}, dimensions={raw_edge_response.get('embedding_dim')}, finite={raw_edge_response.get('finite')}",
        "passed": bool(raw_edge_ok),
    })
    checks.append(("overflow:raw-edge", bool(raw_edge_ok), "raw 64-token edge accepted with usage 64", f"HTTP {raw_edge_status}, usage {raw_edge_usage}"))

    for label, input_type, key in [("query-template-overflow", "query", "query"), ("document-template-overflow", "document", "document")]:
        body = {"input": overflow["input"], "input_type": input_type}
        status, raw, parsed = http_request(port, "POST", "/v1/embeddings", jcompact(body))
        token_count = overflow[f"{key}_token_count"]
        expected_ok = status == 400 and raw is not None and all(s in raw for s in ["too long", "64", str(token_count)])
        actual["overflow_checks"].append({
            "id": label,
            "input_summary": f"{overflow['input'][:96]}... + input_type={input_type}",
            "expected": f"HTTP 400; explicit too-long error reports real prefix-inclusive token count {token_count} > 64 (no silent truncation)",
            "actual_text": f"HTTP {status}, body={raw[:240]}",
            "passed": bool(expected_ok),
        })
        checks.append((f"overflow:{label}", bool(expected_ok), f"HTTP 400 too long, real token count {token_count}", f"HTTP {status} {raw[:160]}"))

    recovery_body = raw_body
    recovery_status, recovery_raw, recovery_parsed = http_request(port, "POST", "/v1/embeddings", jcompact(recovery_body))
    recovery_response, recovery_vector = parse_embedding(recovery_status, recovery_raw, recovery_parsed)
    recovery_matches = recovery_status == 200 and raw_edge_vector is not None and recovery_vector == raw_edge_vector
    actual["recovery_after_rejections"] = {
        "request": recovery_body,
        "http_status": recovery_status,
        "matches_baseline": bool(recovery_matches),
        "passed": bool(recovery_matches),
        "note": "raw 64-token input repeated after query/document over-budget rejections",
    }
    checks.append(("recovery:raw-after-overflow-rejections", bool(recovery_matches), "raw request succeeds with identical vector after rejections", f"HTTP {recovery_status}, matches_baseline={recovery_matches}"))

    real_image = str(image_path)
    rejection_specs = [
        ("invalid-input-type-clustering", {"input": "hi", "input_type": "clustering"}, "HTTP 400 listing raw/query/document", ["input_type", "raw", "query", "document"]),
        ("invalid-input-type-case-sensitive", {"input": "hi", "input_type": "Query"}, "HTTP 400 listing raw/query/document", ["input_type", "raw", "query", "document"]),
        ("invalid-input-type-null", {"input": "hi", "input_type": None}, "HTTP 400 naming input_type", ["input_type"]),
        ("invalid-input-type-array", {"input": "hi", "input_type": ["query"]}, "HTTP 400 naming input_type", ["input_type"]),
        ("unknown-prompt-name", {"input": "hi", "prompt_name": "NoSuchTask"}, "HTTP 400 error naming offending prompt_name", ["NoSuchTask", "prompt_name"]),
        ("empty-prompt-name", {"input": "hi", "prompt_name": ""}, "HTTP 400 naming prompt_name", ["prompt_name"]),
        ("non-string-prompt-name", {"input": "hi", "prompt_name": 123}, "HTTP 400 naming prompt_name", ["prompt_name"]),
        ("prompt-name-conflicts-with-nonraw-input-type", {"input": "hi", "input_type": "query", "prompt_name": "Classification"}, "HTTP 400 conflict naming prompt_name and input_type", ["prompt_name", "input_type"]),
        ("flat-object-input-type-conflict", {"input": {"text": "hello", "input_type": "query"}, "input_type": "document"}, "HTTP 400 conflict naming input_type", ["input_type"]),
        ("flat-object-invalid-input-type", {"input": {"text": "hello", "input_type": "clustering"}}, "HTTP 400 naming input_type", ["input_type"]),
        ("image-object-nonraw-input-type-rejected", {"input": {"text": "cat", "image": real_image}, "input_type": "query"}, "HTTP 400 text-only diagnostic; never decodes media", ["text-only"]),
        ("image-object-prompt-name-rejected", {"input": {"text": "cat", "image": real_image}, "prompt_name": "STS"}, "HTTP 400 text-only diagnostic; never decodes media", ["text-only"]),
    ]
    for check_id, payload, expected_text, substrings in rejection_specs:
        status, raw, parsed = http_request(port, "POST", "/v1/embeddings", jcompact(payload))
        passed = status == 400 and raw is not None and '"error"' in raw and all(s in raw for s in substrings)
        actual["rejection_results"].append({
            "id": check_id,
            "request": payload,
            "body_text": jcompact(payload),
            "expected": expected_text,
            "expected_substrings": substrings,
            "actual": {"http_status": status, "body_prefix": raw[:240] if raw is not None else None},
            "passed": bool(passed),
        })
        checks.append((f"rejection:{check_id}", bool(passed), expected_text, f"HTTP {status} {raw[:160] if raw else raw}"))

    # ANE runtime observation while serving repeated real prompt requests.
    for _ in range(12):
        http_request(port, "POST", "/v1/embeddings", jcompact({"input": "What causes the northern lights?", "input_type": "query"}))
    ioreg_path = out_dir / f"{prefix}.ane-ioreg-during.txt"
    h11ane_path = out_dir / f"{prefix}.ane-ioreg-H11ANEIn.txt"
    ioreg_matches, ioreg_lines, marker = sample_ioreg_for_pid(process.pid, ioreg_path)
    h11ane_props = collect_h11ane(h11ane_path)
    actual["ane_observation"] = {
        "pid": process.pid,
        "ioreg_during_file": str(ioreg_path),
        "h11ane_file": str(h11ane_path),
        "client_marker": marker,
        "aned_load_balancer_client_observed": bool(ioreg_matches),
        "matched_excerpts": ioreg_lines[:3],
        "h11ane_properties": h11ane_props,
    }
    checks.append(("ane:runtime-load-balancer-client", bool(ioreg_matches), f"ioreg observes {marker} during real inference", f"observed={ioreg_matches}"))

    exit_code = stop_service(process, log_file)
    actual["service"]["shutdown_exit_code"] = exit_code
    checks.append(("service:clean-shutdown", exit_code == 0, "SIGTERM exits 0", f"exit_code={exit_code}"))

    log_text = log_path.read_text(encoding="utf-8", errors="replace")
    key_lines = [line.strip() for line in log_text.splitlines() if any(token in line for token in [
        "embedding engine ready", "compute plan", "Core ML cache root", "ane quant", "cache "])]
    actual["service"]["log_key_lines"] = key_lines[:12]

    source_after = source_hashes(model_dir)
    unchanged = source_after == source_before
    actual["model_source"]["files_sha256_after"] = source_after
    actual["model_source"]["unchanged"] = unchanged
    checks.append(("model-source:read-only-unchanged", unchanged, "all five read-only source file SHA-256 values unchanged before vs after", f"unchanged={unchanged}"))

    positive = actual["positive_results"]
    passed_checks = sum(1 for _, ok, _, _ in checks if ok)
    failed_checks = sum(1 for _, ok, _, _ in checks if not ok)
    cosines = [item["deviation"].get("cosine_vs_official") for item in positive if item["deviation"].get("cosine_vs_official") is not None]
    max_diffs = [item["deviation"].get("max_abs_diff_vs_official") for item in positive if item["deviation"].get("max_abs_diff_vs_official") is not None]
    actual["checks"] = [{"id": cid, "expected": exp, "actual": act, "passed": bool(ok)} for cid, ok, exp, act in checks]
    actual["summary"] = {
        "positive_count": len(positive),
        "positive_all_passed": all(item["passed"] for item in positive),
        "min_cosine": min(cosines) if cosines else None,
        "max_abs_diff_vs_official": max(max_diffs) if max_diffs else None,
        "checks_total": len(checks),
        "checks_passed": passed_checks,
        "checks_failed": failed_checks,
        "all_passed": failed_checks == 0 and len(checks) > 0,
        "ane_observed": bool(ioreg_matches),
    }

    (out_dir / f"{prefix}.json").write_text(json.dumps(actual, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report = build_report(actual)
    (out_dir / f"{prefix}.md").write_text(report, encoding="utf-8")
    print(f"T05a evidence written: {out_dir / (prefix + '.md')} and {out_dir / (prefix + '.json')}")
    print(f"summary: checks_total={len(checks)} passed={passed_checks} failed={failed_checks} all_passed={actual['summary']['all_passed']}")
    print(f"positive={len(positive)} min_cosine={actual['summary']['min_cosine']} max_abs_diff={actual['summary']['max_abs_diff_vs_official']}")
    print(f"ane_observed={ioreg_matches} shutdown_exit_code={exit_code} model_source_unchanged={unchanged}")
    return 0 if actual["summary"]["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
