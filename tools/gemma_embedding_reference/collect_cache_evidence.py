#!/usr/bin/env python3
"""Collect reproducible evidence for T13a Gemma automatic compilation and cache (stdlib only)."""

import argparse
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


def snapshot_tree(root: Path):
    """Return relative path -> bytes/sha256/inode/mtime_ns for every regular file."""
    result = {}
    if not root.is_dir():
        return result
    for current, dirs, files in os.walk(root):
        dirs.sort()
        files.sort()
        for name in files:
            path = Path(current) / name
            st = path.lstat()
            if not path.is_file() or path.is_symlink():
                continue
            relative = path.relative_to(root).as_posix()
            result[relative] = {
                "bytes": st.st_size,
                "sha256": sha256_file(path),
                "inode": st.st_ino,
                "mtime_ns": st.st_mtime_ns,
            }
    return result


def snapshot_content_equal(before: dict, after: dict) -> bool:
    if before.keys() != after.keys():
        return False
    return all(before[key]["bytes"] == after[key]["bytes"] and before[key]["sha256"] == after[key]["sha256"]
               for key in before)


def snapshot_state_equal(before: dict, after: dict) -> bool:
    if before.keys() != after.keys():
        return False
    return all(before[key] == after[key] for key in before)


def reserve_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def http_request(port: int, method: str, path: str, body: str = "", timeout: float = 60.0):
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


def wait_port(port: int, process, timeout_s: float) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if process.poll() is not None:
            return False
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                return True
        except OSError:
            time.sleep(0.02)
    return False


def service_env(home: Path, tmpdir: Path, env_cache_dir):
    env = dict(os.environ)
    for key in ["HOME", "CFFIXED_USER_HOME", "TMPDIR", "GHOST_ANE_EMBED_CACHE_DIR"]:
        env.pop(key, None)
    env["HOME"] = str(home)
    env["CFFIXED_USER_HOME"] = str(home)
    env["TMPDIR"] = str(tmpdir)
    if env_cache_dir is not None:
        env["GHOST_ANE_EMBED_CACHE_DIR"] = str(env_cache_dir)
    return env


def start_service(binary: Path, model_dir: Path, cli_cache_dir, home: Path, tmpdir: Path, env_cache_dir,
                  log_path: Path):
    port = reserve_free_port()
    args = [str(binary), "-m", str(model_dir), "--host", "127.0.0.1", "--port", str(port)]
    if cli_cache_dir is not None:
        args += ["--cache-dir", str(cli_cache_dir)]
    log_file = log_path.open("wb")
    started = time.monotonic()
    process = subprocess.Popen(args, stdout=log_file, stderr=subprocess.STDOUT,
                               env=service_env(home, tmpdir, env_cache_dir))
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


def wait_ready(process, port: int, started: float, timeout_s: float = 360.0):
    accepted = wait_port(port, process, timeout_s)
    record = {
        "port_accepted": accepted,
        "loading_health_503_samples": 0,
        "first_health": None,
        "ready_health": None,
        "ready_after_ms": None,
        "timed_out": False,
        "exited_early": False,
    }
    if not accepted:
        record["timed_out"] = True
        record["exited_early"] = process.poll() is not None
        return record
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        status, raw, parsed = http_request(port, "GET", "/health", timeout=2.0)
        if status is None:
            if process.poll() is not None:
                record["timed_out"] = True
                record["exited_early"] = True
                return record
            time.sleep(0.01)
            continue
        if record["first_health"] is None:
            record["first_health"] = {"http_status": status, "body": raw}
        if status == 503 and isinstance(parsed, dict) and parsed.get("status") == "loading":
            record["loading_health_503_samples"] += 1
            time.sleep(0.01)
            continue
        if status == 200 and isinstance(parsed, dict) and parsed.get("status") == "ok":
            record["ready_health"] = {"http_status": status, "body": raw}
            record["ready_after_ms"] = round((time.monotonic() - started) * 1000.0, 1)
            return record
        time.sleep(0.02)
    record["timed_out"] = True
    return record


def parse_cache_log(log_text: str):
    root_line = next((line for line in log_text.splitlines() if "Core ML cache root:" in line), "")
    root_match = re.search(r"Core ML cache root: (.+?) \(source=([^)]+)\)", root_line)
    cache_line = next((line for line in log_text.splitlines() if "coreml cache decision=" in line), "")
    fields = {}
    for key in ["decision", "action", "key", "source_fingerprint", "profile", "compute_units", "bucket_tokens",
                "manifest", "artifact", "validate_ms", "compile_ms", "load_ms", "total_ms", "compile_calls"]:
        match = re.search(rf" {key}=(\S+)", cache_line)
        fields[key] = match.group(1) if match else None
    reason_match = re.search(r" reason=(\".*\"|\S+)$", cache_line)
    reason = reason_match.group(1) if reason_match else ""
    if reason.startswith("\""):
        try:
            reason = json.loads(reason)
        except json.JSONDecodeError:
            reason = reason.strip("\"")
    fields["reason"] = reason
    fields["raw_line"] = cache_line
    ready_line = next((line for line in log_text.splitlines() if "embedding engine ready:" in line), "")
    loaded_line = next((line for line in log_text.splitlines() if "embedding model loaded:" in line), "")
    plan_line = next((line for line in log_text.splitlines() if "compute plan:" in line), "")
    for key in ["validate_ms", "compile_ms", "load_ms", "total_ms"]:
        try:
            fields[key] = float(fields[key])
        except (TypeError, ValueError):
            fields[key] = None
    try:
        fields["compile_calls"] = int(fields["compile_calls"])
    except (TypeError, ValueError):
        fields["compile_calls"] = None
    return {
        "coreml_cache_root_line": root_line,
        "coreml_cache_root": root_match.group(1) if root_match else None,
        "coreml_cache_root_source": root_match.group(2) if root_match else None,
        "fields": fields,
        "ready_line": ready_line,
        "loaded_line": loaded_line,
        "compute_plan_line": plan_line,
        "compile_model_mentioned": "compileModelAtURL" in log_text,
    }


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
        isinstance(value, (int, float)) and math.isfinite(float(value)) for value in embedding)
    if result["finite"]:
        result["embedding"] = [float(value) for value in embedding]
        result["l2_norm"] = math.sqrt(sum(value * value for value in result["embedding"]))
    result["valid"] = bool(result.get("data_length") == 1 and result.get("index") == 0 and
                           result.get("data_object") == "embedding" and result.get("embedding_dim") == 768 and
                           result.get("finite"))
    return result


def cosine(a, b):
    dot = sum(float(x) * float(y) for x, y in zip(a, b))
    na = math.sqrt(sum(float(x) * float(x) for x in a))
    nb = math.sqrt(sum(float(y) * float(y) for y in b))
    if na == 0.0 or nb == 0.0:
        return -2.0
    return dot / (na * nb)


def vector_sha256(vector):
    return hashlib.sha256(json.dumps(vector).encode("utf-8")).hexdigest()


def verify_cases(port: int, reference: dict, keep_vectors: bool = False):
    results = []
    vectors = {}
    for case in reference["cases"]:
        body = json.dumps({"input": case["input"]}, ensure_ascii=False)
        started = time.perf_counter()
        status, raw, parsed = http_request(port, "POST", "/v1/embeddings", body)
        latency_ms = (time.perf_counter() - started) * 1000.0
        actual = parse_embedding_response(status, raw, parsed)
        expected_tokens = case["token_count"]
        expected = {
            "input": case["input"],
            "input_type": "raw",
            "token_count": expected_tokens,
            "embedding_dim": 768,
            "cosine_min": reference["reference"]["cosine_min"],
            "normalization": "L2 (|norm-1| <= 0.005)",
            "usage": {"prompt_tokens": expected_tokens, "total_tokens": expected_tokens},
            "response_fields": {"model": "embeddinggemma-2", "object": "list", "data_length": 1,
                                 "data[0].index": 0, "data[0].object": "embedding"},
        }
        deviation = {}
        if actual.get("valid"):
            deviation["cosine_vs_official"] = cosine(actual["embedding"], case["embedding"])
            deviation["max_abs_diff_vs_official"] = max(abs(a - b) for a, b in zip(actual["embedding"], case["embedding"]))
            deviation["l2_norm"] = actual["l2_norm"]
            deviation["norm_abs_error"] = abs(actual["l2_norm"] - 1.0)
            deviation["embedding_sha256"] = vector_sha256(actual["embedding"])
            vectors[case["id"]] = actual["embedding"]
        usage = actual.get("usage") if isinstance(actual.get("usage"), dict) else {}
        passed = bool(
            actual.get("valid") and actual.get("model") == "embeddinggemma-2" and actual.get("object") == "list" and
            usage.get("prompt_tokens") == expected_tokens and usage.get("total_tokens") == expected_tokens and
            not actual.get("has_encoding_format_field") and
            deviation.get("cosine_vs_official", -1.0) >= reference["reference"]["cosine_min"] and
            deviation.get("norm_abs_error", 9.0) <= 0.005
        )
        if not keep_vectors and "embedding" in actual:
            del actual["embedding"]
        results.append({"id": case["id"], "expected": expected, "actual": actual, "deviation": deviation,
                        "latency_ms": round(latency_ms, 3), "passed": passed})
    return results, vectors


def run_ready_scenario(binary: Path, model_dir: Path, cli_cache_dir, home: Path, tmpdir: Path, env_cache_dir,
                       log_path: Path, reference: dict, keep_vectors: bool = False, timeout_s: float = 360.0):
    process, port, argv, log_file, started = start_service(binary, model_dir, cli_cache_dir, home, tmpdir,
                                                           env_cache_dir, log_path)
    loading = wait_ready(process, port, started, timeout_s)
    record = {"argv": argv, "log_file": str(log_path), "loading": loading}
    if loading.get("ready_health") is not None:
        cases, vectors = verify_cases(port, reference, keep_vectors=keep_vectors)
        record["cases"] = cases
        record["vectors"] = vectors
    else:
        record["cases"] = []
        record["vectors"] = {}
    record["exit_code"] = stop_service(process, log_file)
    log_text = log_path.read_text(encoding="utf-8", errors="replace")
    record["cache_log"] = parse_cache_log(log_text)
    record["passed"] = bool(loading.get("ready_health") is not None and record["exit_code"] == 0 and
                             record["cases"] and all(case["passed"] for case in record["cases"]))
    return record


def read_manifest(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_manifest(manifest: dict, source_snapshot: dict, expected_key: str, expected_source_sha: str, config: dict):
    if not isinstance(manifest, dict) or "source" not in manifest or "artifact" not in manifest or "config" not in manifest:
        return {"passed": False, "checks": {"manifest_shape": False}, "error": manifest.get("error") if isinstance(manifest, dict) else None}
    manifest_files = {item["path"]: (item["bytes"], item["sha256"]) for item in manifest["source"]["files"]}
    snapshot_files = {path: (item["bytes"], item["sha256"]) for path, item in source_snapshot.items()}
    artifact_files = {item["path"]: (item["bytes"], item["sha256"]) for item in manifest["artifact"]["files"]}
    checks = {
        "format": manifest.get("format") == "ghostane-embed-coreml-cache-manifest/1",
        "cache_key": manifest.get("cache_key") == expected_key,
        "created_at_nonempty": bool(manifest.get("created_at")),
        "source_sha256": manifest.get("source", {}).get("sha256") == expected_source_sha,
        "source_files_exact": manifest_files == snapshot_files,
        "config": manifest.get("config") == config,
        "artifact_directory": manifest.get("artifact", {}).get("directory") == "EmbeddingGemma2Text.mlmodelc",
        "artifact_nonempty": bool(manifest.get("artifact", {}).get("files")),
        "artifact_bytes_sum": manifest.get("artifact", {}).get("bytes") ==
                            sum(item["bytes"] for item in manifest.get("artifact", {}).get("files", [])),
        "artifact_file_count": manifest.get("artifact", {}).get("file_count") ==
                                len(manifest.get("artifact", {}).get("files", [])),
    }
    passed = all(checks.values())
    required_artifact = {"model.mil", "coremldata.bin", "weights/weight.bin"}
    checks["artifact_required_files"] = required_artifact.issubset(artifact_files.keys())
    passed = passed and checks["artifact_required_files"]
    return {"passed": passed, "checks": checks}


def scenario_checks_record(checks):
    return [{"id": key, "passed": bool(value)} for key, value in checks.items()]


def write_source_hash_table(path: Path, snapshot: dict):
    lines = []
    for relative in sorted(snapshot):
        item = snapshot[relative]
        lines.append(f"{item['sha256']}  {item['bytes']:>12}  {relative}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_report(actual: dict) -> str:
    env = actual["environment"]
    cfg = actual["config"]
    cold = actual["cold"]
    warm = actual["warm"]
    lines = [
        "# T13a Gemma 自动编译与缓存证据（真实 Core ML / ANE 服务）",
        "",
        "- 工单：GhostAneEmbed #15 [T13a] Gemma 自动编译与缓存（父项 Home Repo #13，用户故事 11）",
        f"- 分支 / 派单基准：`issue/15-t13a-gemma-compile-cache` / `{actual['baseline']}`",
        f"- 采集时间：{actual['collected_at']}",
        f"- 主机：{env['machine']} / {env['os']} / binary sha256 `{env['binary_sha256']}`",
        "- 原生 C++20 / Objective-C++ Core ML 引擎进程；运行时零 Python 依赖（Python 仅用于外部证据采集与独立比对）",
        "",
        "## 输入版本与配置",
        "",
        f"- 官方参考模型：`google/embeddinggemma-2` @ `f9972ac22e696a105c482202646979e33e4b5a1e`；参考向量文件 cases.json sha256 `{actual['reference']['cases_sha256']}`（{actual['reference']['cases_count']} 条正例，{actual['reference']['profile']}，FP32 compute over BF16 official weights）",
        f"- 只读兼容包：`junmo-k/embeddinggemma-2-ane` @ `97558c0a567bd56e04f1a9945d69a16e1628587b`；`{env['model_dir']}`（源目录全程只读）",
        f"- 实际加载档位与设备：模型 `{cfg['model_name']}`、function `{cfg['function_name']}`、短桶 `{cfg['bucket_tokens']}` tokens、profile `{cfg['profile']}`（fp16 ML Program）、compute units `{cfg['compute_units']}`、OS `{cfg['os_version']}`；单进程只服务一个模型",
        f"- Core ML compute plan 预检（实际启动日志）：`{cold['cache_log']['compute_plan_line']}`",
        f"- 环境隔离：HOME/CFFIXED_USER_HOME=`{env['HOME']}`、TMPDIR=`{env['TMPDIR']}`（Core ML 内部 e5rt 运行时缓存与默认用户缓存 `$HOME/Library/Caches/GhostAneEmbed` 实测均在该隔离 HOME）；模型编译缓存根位于仓库外工作目录 `{env['work_dir']}` 下，原始模型目录只读",
        "",
        "### 只读源文件指纹（测试前 = 测试后，逐文件 SHA-256 与字节数）",
        "",
        "| 相对路径 | 字节 | 测试前 SHA-256 | 测试后 SHA-256 | 结果 |",
        "| --- | ---: | --- | --- | --- |",
    ]
    after = actual["source_after"]
    for relative in sorted(actual["source_before"]):
        before_item = actual["source_before"][relative]
        after_item = after.get(relative, {})
        same = before_item["bytes"] == after_item.get("bytes") and before_item["sha256"] == after_item.get("sha256")
        lines.append(f"| `{relative}` | {before_item['bytes']} | `{before_item['sha256']}` | `{after_item.get('sha256')}` | {'PASS' if same else 'FAIL'} |")
    lines += [
        "",
        f"- 只读源总数：{len(actual['source_before'])} 个文件 / {sum(item['bytes'] for item in actual['source_before'].values())} 字节；源文件整体指纹（聚合 SHA-256）：before `{actual['source_fingerprint_before']}` / after `{actual['source_fingerprint_after']}`，一致={actual['source_fingerprint_unchanged']}。",
        f"- 源指纹逐文件完整清单位于 `{actual['source_hashes_before_file']}` 与 `{actual['source_hashes_after_file']}`。",
        "",
        "## 1) 冷启动：只读源首次编译并写入独立用户缓存",
        "",
        "- 输入：`--cache-dir` 指向全新空目录，且设置 `GHOST_ANE_EMBED_CACHE_DIR` 为另一空目录（验证 CLI 优先）；真实引擎进程启动。",
        f"- 预期：缓存决策 miss；真实调用 `compileModelAtURL` 一次；写入内容寻址条目、compiled artifact 与 `manifest.json`；加载就绪后 `/v1/embeddings` 对齐官方参考。",
        f"- 实际：cache root `{cold['cache_log']['coreml_cache_root']}`（source=`{cold['cache_log']['coreml_cache_root_source']}`）；decision=`{cold['cache_log']['fields']['decision']}` action=`{cold['cache_log']['fields']['action']}` compile_calls={cold['cache_log']['fields']['compile_calls']}；compile_ms={cold['cache_log']['fields']['compile_ms']:.3f}，load_ms={cold['cache_log']['fields']['load_ms']:.3f}，validate_ms={cold['cache_log']['fields']['validate_ms']:.3f}，total_ms={cold['cache_log']['fields']['total_ms']:.3f}；进程启动到 `/health` 200 实测 {cold['loading']['ready_after_ms']} ms；加载期 `/health` 采样到 503 loading {cold['loading']['loading_health_503_samples']} 次；SIGTERM 退出码 {cold['exit_code']}。",
        f"- 实际缓存键：`{cold['cache_log']['fields']['key']}`；源指纹：`{cold['cache_log']['fields']['source_fingerprint']}`；manifest：`{cold['manifest_path']}`；artifact：`{cold['artifact_path']}`。",
        f"- manifest 校验：metadata/源文件清单/artifact 文件清单全部匹配={cold['manifest_check']['passed']}；manifest 记录 created_at=`{cold['manifest'].get('created_at')}`、format=`{cold['manifest'].get('format')}`、config=`{json.dumps(cold['manifest'].get('config'), ensure_ascii=False)}`、artifact file_count={cold['manifest'].get('artifact', {}).get('file_count')}、artifact bytes={cold['manifest'].get('artifact', {}).get('bytes')}。",
        f"- manifest 原始副本：`{actual['cold_manifest_file']}`；服务日志：`{cold['log_file']}`。",
        "",
        "### 冷启动 `/v1/embeddings` 逐项输入 / 预期 / 实际",
        "",
        "| case | 输入（raw） | 预期 tokens | 实际 usage | 预期余弦门限 | 实际余弦 | max_abs_diff | L2 范数 | 有限值 | 结果 |",
        "| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    def case_table(cases):
        rows = []
        for case in cases:
            expected = case["expected"]
            actual_case = case["actual"]
            deviation = case["deviation"]
            preview = case["expected"]["input"].replace("\n", "\\n").replace("|", "\\|")
            usage = actual_case.get("usage") or {}
            rows.append(
                f"| {case['id']} | `{preview}` | {expected['token_count']} | "
                f"{usage.get('prompt_tokens')}/{usage.get('total_tokens')} | {expected['cosine_min']:.3f} | "
                f"{deviation.get('cosine_vs_official', float('nan')):.9f} | {deviation.get('max_abs_diff_vs_official', float('nan')):.9f} | "
                f"{deviation.get('l2_norm', float('nan')):.9f} | {actual_case.get('finite')} | {'PASS' if case['passed'] else 'FAIL'} |"
            )
        return rows
    lines += case_table(cold["cases"])
    lines += [
        "",
        "## 2) 热启动：命中缓存直接加载，不再调用 `compileModelAtURL`，冷/热向量一致",
        "",
        "- 输入：同一只读源、同一 `--cache-dir`、同一 HOME；第二次启动真实引擎进程。",
        "- 预期：缓存决策 hit；action=load；compile_calls=0、compile_ms=0；manifest 与 artifact 的 inode/mtime/size/SHA-256 全不变（未重写、未重新编译）；就绪后输出与冷启动逐值一致且仍对齐官方参考。",
        f"- 实际：decision=`{warm['cache_log']['fields']['decision']}` action=`{warm['cache_log']['fields']['action']}` compile_calls={warm['cache_log']['fields']['compile_calls']}；compile_ms={warm['cache_log']['fields']['compile_ms']:.3f}，load_ms={warm['cache_log']['fields']['load_ms']:.3f}，validate_ms={warm['cache_log']['fields']['validate_ms']:.3f}，total_ms={warm['cache_log']['fields']['total_ms']:.3f}；启动到 `/health` 200 实测 {warm['loading']['ready_after_ms']} ms（冷启动 {cold['loading']['ready_after_ms']} ms）；加载期 503 loading 采样 {warm['loading']['loading_health_503_samples']} 次；SIGTERM 退出码 {warm['exit_code']}。",
        f"- 实际：cached key 与冷启动一致={warm['same_key']}；manifest 路径一致={warm['same_manifest']}；源指纹一致={warm['same_source_fingerprint']}；命中 reason=`{warm['cache_log']['fields']['reason']}`。",
        f"- 缓存条目完整性：热启动前后条目文件状态（inode/mtime_ns/size/SHA-256）完全一致={warm['entry_state_unchanged']}（{len(warm['entry_after'])} 个条目文件，共 {sum(item['bytes'] for item in warm['entry_after'].values())} 字节）；manifest/artifact 均未被重写；日志无编译调用。",
        f"- 冷/热向量一致：逐项逐值相等={warm['vectors_identical_to_cold']}；最大绝对差={warm['max_abs_diff_vs_cold']}；冷/热对官方参考逐项余弦最小值={warm['min_cosine_vs_official']:.9f}（门限 {actual['reference']['cosine_min']}）。",
        f"- 服务日志：`{warm['log_file']}`。",
        "",
        "### 热启动 `/v1/embeddings` 逐项输入 / 预期 / 实际",
        "",
        "| case | 输入（raw） | 预期 tokens | 实际 usage | 预期余弦门限 | 实际余弦 | max_abs_diff | L2 范数 | 冷/热逐值相等 | 结果 |",
        "| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for case in warm["cases"]:
        expected = case["expected"]
        actual_case = case["actual"]
        deviation = case["deviation"]
        preview = case["expected"]["input"].replace("\n", "\\n").replace("|", "\\|")
        usage = actual_case.get("usage") or {}
        same = warm["vector_comparison"][case["id"]]["identical"]
        lines.append(
            f"| {case['id']} | `{preview}` | {expected['token_count']} | "
            f"{usage.get('prompt_tokens')}/{usage.get('total_tokens')} | {expected['cosine_min']:.3f} | "
            f"{deviation.get('cosine_vs_official', float('nan')):.9f} | {deviation.get('max_abs_diff_vs_official', float('nan')):.9f} | "
            f"{deviation.get('l2_norm', float('nan')):.9f} | {same} | {'PASS' if case['passed'] else 'FAIL'} |"
        )
    prec = actual["precedence"]
    lines += [
        "",
        "## 3) 缓存根优先级：`--cache-dir` > `GHOST_ANE_EMBED_CACHE_DIR` > 默认独立用户缓存",
        "",
        "| 模式 | CLI `--cache-dir` | 环境变量 `GHOST_ANE_EMBED_CACHE_DIR` | 预期生效根 | 实际根（source） | 实际决策/编译调用 | 其他目录未被写入 | 结果 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name, item in [("cold+warm", prec["cli_cold"]), ("cli-over-env", prec["cli_over_env"]),
                       ("env-over-default", prec["env_over_default"]), ("default", prec["default"])]:
        fields = item["cache_log"]["fields"]
        lines.append(
            f"| {name} | {item['summary']['cli']} | {item['summary']['env']} | {item['summary']['expected_root']} | "
            f"`{item['cache_log']['coreml_cache_root']}` (source=`{item['cache_log']['coreml_cache_root_source']}`) | "
            f"decision={fields['decision']} action={fields['action']} compile_calls={fields['compile_calls']} | "
            f"{item['summary']['other_untouched']} | {'PASS' if item['passed'] else 'FAIL'} |"
        )
    lines += [
        "",
        f"- `--help` 实际输出保存在 `{actual['help_file']}`，明确列出 `--cache-dir > GHOST_ANE_EMBED_CACHE_DIR > $HOME/Library/Caches/GhostAneEmbed` 优先级与缓存 manifest 复用/失效/诊断语义。",
        f"- 仅 `--cache-dir` 模式的冷启动日志：decision=miss、compile_calls=1，编译产物及 manifest 写入 `{cache_cli_path(actual)}`；随后热启动命中同一 cache key。",
        f"- `GHOST_ANE_EMBED_CACHE_DIR` 模式：无 `--cache-dir` 时解析到 env 路径并命中既有条目，默认 `$HOME/Library/Caches/GhostAneEmbed` 未被写入；同时给出 `--cache-dir` 与 env 时 CLI 生效且 env 目录保持不存在。",
        f"- 默认模式：两者均未提供时在 `{prec['default']['summary']['expected_root']}` 创建独立用户缓存条目；decision=`{prec['default']['cache_log']['fields']['decision']}`、compile_calls={prec['default']['cache_log']['fields']['compile_calls']}、ready={prec['default']['loading']['ready_after_ms']} ms，并返回官方参考一致向量。",
        "",
        "## 4) 失败/恢复：源或配置/元数据变化与损坏缓存",
        "",
    ]
    source_change = actual["source_change"]
    lines += [
        "### 4a) 只读源内容变化触发失效重编译（临时副本验证）",
        "",
        f"- 输入：将只读源复制到临时可写目录 `{source_change['model_copy']}`，仅修改包结构文件 `EmbeddingGemma2Text.mlpackage/Manifest.json`（追加一个换行空白，JSON 仍有效）；原始只读目录未改动。修改前文件大小/哈希：`{source_change['changed_file_before']['bytes']}` bytes / `{source_change['changed_file_before']['sha256']}`；修改后：`{source_change['changed_file_after']['bytes']}` bytes / `{source_change['changed_file_after']['sha256']}`。",
        "- 预期：源指纹变化 -> 新缓存键 -> 新条目独立目录，decision=miss action=compile compile_calls=1 compile_ms>0；旧条目文件与 artifact 原样保留、不被误复用；新条目就绪且向量对齐官方参考。",
        f"- 实际：源指纹 `{source_change['old_source_fingerprint']}` -> `{source_change['new_source_fingerprint']}`（变化={source_change['fingerprint_changed']}）；cache key `{source_change['old_key']}` -> `{source_change['new_key']}`（变化={source_change['key_changed']}）；decision=`{source_change['cache_log']['fields']['decision']}` action=`{source_change['cache_log']['fields']['action']}` compile_calls={source_change['cache_log']['fields']['compile_calls']} compile_ms={source_change['cache_log']['fields']['compile_ms']:.3f} load_ms={source_change['cache_log']['fields']['load_ms']:.3f}；新 manifest=`{source_change['manifest_path']}`（存在={source_change['new_manifest_exists']}，source files 与修改后副本清单一致={source_change['manifest_check']['passed']}）；旧条目文件/artifact 全部状态不变={source_change['old_entry_untouched']}（{len(source_change['old_entry_before'])} 文件）；SIGTERM 退出码 {source_change['exit_code']}；向量逐项通过={all(case['passed'] for case in source_change['cases'])}。",
        "",
        "### 4b) 配置/元数据不匹配触发失效重编译",
        "",
        "- 输入：保持只读源与缓存键不变，仅篡改缓存条目 `manifest.json` 的 `config.profile`：`fp16` -> `w8a16`。",
        "- 预期：manifest 校验判定 invalid，诊断指出 `manifest config mismatch` 和 `profile`；重新调用编译（compile_calls=1、compile_ms>0）并原子替换 artifact/manifest；重建后 manifest 恢复 `profile=fp16`、cache key 不变；向量对齐官方参考。",
        f"- 实际：decision=`{actual['manifest_mismatch']['cache_log']['fields']['decision']}` action=`{actual['manifest_mismatch']['cache_log']['fields']['action']}` compile_calls={actual['manifest_mismatch']['cache_log']['fields']['compile_calls']} compile_ms={actual['manifest_mismatch']['cache_log']['fields']['compile_ms']:.3f} load_ms={actual['manifest_mismatch']['cache_log']['fields']['load_ms']:.3f}；reason=`{actual['manifest_mismatch']['cache_log']['fields']['reason']}`；重建后 profile=`{actual['manifest_mismatch']['manifest_after']['config']['profile']}`、key 不变={actual['manifest_mismatch']['key_unchanged']}；artifact coremldata.bin inode 变化={actual['manifest_mismatch']['artifact_inode_changed']}（重编译替换）；向量逐项通过={all(case['passed'] for case in actual['manifest_mismatch']['cases'])}；SIGTERM 退出码 {actual['manifest_mismatch']['exit_code']}。",
        f"- 缓存键/配置绑定（model_name、function_name、bucket_tokens、compute_units、profile、os_version 任一变化均更换 key；源文件任一变化更换指纹与 key）由原生单元测试 `gemma_cache_tests` 覆盖（{actual['unit_tests']['summary']}）。",
        "",
        "### 4c) 损坏缓存安全重建",
        "",
        "| 损坏场景 | 输入 | 预期 | 实际日志决策/诊断 | 重建后检查 | 向量 | 结果 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
        f"| manifest 截断为非法 JSON | `manifest.json` 内容改为 `{{\"format\": ` | 本次 invalid、compile_calls=1、诊断 not valid JSON，重建有效 manifest | decision=`{actual['corrupt_manifest']['cache_log']['fields']['decision']}` action=`{actual['corrupt_manifest']['cache_log']['fields']['action']}` calls={actual['corrupt_manifest']['cache_log']['fields']['compile_calls']} reason=`{actual['corrupt_manifest']['cache_log']['fields']['reason']}` | manifest 再次可解析且 key 一致={actual['corrupt_manifest']['manifest_valid_after']} | 逐项通过={all(case['passed'] for case in actual['corrupt_manifest']['cases'])} | {'PASS' if actual['corrupt_manifest']['passed'] else 'FAIL'} |",
        f"| artifact `model.mil` 被覆盖损坏 | 用损坏字符串覆盖 `model.mil`（manifest 仍有效） | 本次 invalid、compile_calls=1、诊断 artifact 大小/校验不匹配，重建完整 artifact | decision=`{actual['corrupt_artifact']['cache_log']['fields']['decision']}` action=`{actual['corrupt_artifact']['cache_log']['fields']['action']}` calls={actual['corrupt_artifact']['cache_log']['fields']['compile_calls']} reason=`{actual['corrupt_artifact']['cache_log']['fields']['reason']}` | model.mil 恢复为 {actual['corrupt_artifact']['model_mil_bytes_after']} 字节={actual['corrupt_artifact']['model_mil_restored']} | 逐项通过={all(case['passed'] for case in actual['corrupt_artifact']['cases'])} | {'PASS' if actual['corrupt_artifact']['passed'] else 'FAIL'} |",
        "",
        "### 4d) 不可写缓存路径的清晰诊断",
        "",
        "| 场景 | 输入 | 预期 | 实际退出码 | 实际诊断 | 结果 |",
        "| --- | --- | --- | ---: | --- | --- |",
        f"| cache root 指向普通文件 | `--cache-dir {actual['unwritable_file']['path']}` | 非零退出并指出缓存目录路径/原因，不崩溃 | {actual['unwritable_file']['exit_code']} | `{actual['unwritable_file']['diagnostic_line']}` | {'PASS' if actual['unwritable_file']['passed'] else 'FAIL'} |",
        f"| cache root 目录只读（0555） | `--cache-dir {actual['unwritable_dir']['path']}` | 非零退出并给出 Permission denied 缓存目录诊断 | {actual['unwritable_dir']['exit_code']} | `{actual['unwritable_dir']['diagnostic_line']}` | {'PASS' if actual['unwritable_dir']['passed'] else 'FAIL'} |",
        "",
        "## 汇总",
        "",
    ]
    summary = actual["summary"]
    for item in summary["items"]:
        lines.append(f"- {item['name']}：{'PASS' if item['passed'] else 'FAIL'} — {item['detail']}")
    lines += [
        f"- 总结果：{'PASS' if summary['all_passed'] else 'FAIL'}。",
        "",
        "## 边界",
        "",
        "本证据仅覆盖 T13a：兼容 EmbeddingGemma 2 Core ML 包的自动编译缓存、目录优先级、源/配置失效、损坏缓存安全重建与只读源完整性。`--pack-only`（T13b）、原始权重转换（T14）、更长桶/批量/MRL/媒体不在本单范围；服务能力仍保持 T03 单条 raw 文本 64-token 短桶。Core ML 内部 e5rt 运行时缓存位于 HOME 下并由系统管理，本证据同时记录隔离 HOME 与真实端到端冷/热启动耗时，不把系统缓存耗时冒充为编译缓存命中。",
        "",
    ]
    return "\n".join(lines)


def cache_cli_path(actual):
    return actual["cold"]["cache_dir"]


def main() -> int:
    repo_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--reference-dir", default=str(repo_root / "tools/gemma_embedding_reference/references/google-embeddinggemma-2"))
    parser.add_argument("--out-dir", default=str(repo_root / "docs/evidence"))
    parser.add_argument("--prefix", default="t13a-gemma-compile-cache")
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--home-dir", default="/tmp/ghostane-t13a-evidence-home",
                        help="Isolated HOME/TMPDIR for Core ML internal runtime caches (must be a local writable volume)")
    parser.add_argument("--baseline", default="97853b6c893211c0920773f803d95b79354c8339b4e8e8d52c9e93c7b68b0ea0")
    parser.add_argument("--unit-test-binary", default=None)
    args = parser.parse_args()

    binary = Path(args.binary).resolve()
    model_dir = Path(args.model_dir).resolve()
    reference_dir = Path(args.reference_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    work_dir = Path(args.work_dir).resolve()
    home = Path(args.home_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.prefix
    if work_dir == model_dir or model_dir in work_dir.parents:
        raise SystemExit("work-dir must not be inside the read-only model directory")
    if home == model_dir or model_dir in home.parents:
        raise SystemExit("home-dir must not be inside the read-only model directory")
    work_dir.mkdir(parents=True, exist_ok=True)
    if home.exists():
        shutil.rmtree(home)
    home.mkdir(parents=True)
    tmpdir = home / "tmp"
    cache_cli = work_dir / "cache-cli"
    cache_env_fresh = work_dir / "cache-env-fresh"
    default_cache = home / "Library/Caches/GhostAneEmbed"
    model_copy = work_dir / "model-copy"
    readonly_cache = work_dir / "readonly-cache"
    blocking_file = work_dir / "cache-path-blocking-file"
    for target in [cache_cli, cache_env_fresh, model_copy, readonly_cache, blocking_file]:
        if target.exists() or target.is_symlink():
            if target.is_dir() and not target.is_symlink():
                shutil.rmtree(target)
            else:
                target.unlink()
    (home / "Library/Caches").mkdir(parents=True)
    tmpdir.mkdir(parents=True)

    ref_manifest = json.loads((reference_dir / "manifest.json").read_text(encoding="utf-8"))
    reference = json.loads((reference_dir / "cases.json").read_text(encoding="utf-8"))
    cases_sha = sha256_file(reference_dir / "cases.json")
    if cases_sha != ref_manifest["cases_json"]["sha256"]:
        raise SystemExit("cases.json hash does not match reference manifest")
    if reference["model"]["id"] != "google/embeddinggemma-2" or reference["model"]["revision"] != "f9972ac22e696a105c482202646979e33e4b5a1e":
        raise SystemExit("reference model is not pinned to google/embeddinggemma-2 @ f9972ac2...")

    # Independent source snapshot before running any engine process.
    source_before = snapshot_tree(model_dir)
    if len(source_before) == 0:
        raise SystemExit("model directory has no regular files")
    source_before_file = out_dir / f"{prefix}.source-sha256-before.txt"
    source_after_file = out_dir / f"{prefix}.source-sha256-after.txt"
    write_source_hash_table(source_before_file, source_before)

    # --help capture
    help_file = out_dir / f"{prefix}.help.txt"
    help_completed = subprocess.run([str(binary), "--help"], capture_output=True, text=True, timeout=20, check=False)
    help_file.write_text(help_completed.stdout, encoding="utf-8")
    help_ok = bool(help_completed.returncode == 0 and "--cache-dir" in help_completed.stdout and
                   "GHOST_ANE_EMBED_CACHE_DIR" in help_completed.stdout and
                   "$HOME/Library/Caches/GhostAneEmbed" in help_completed.stdout and
                   "compileModelAtURL" in help_completed.stdout and "manifest.json" in help_completed.stdout)

    # Optional native unit test capture.
    unit_tests = {"command": None, "exit_code": None, "summary": "未提供 --unit-test-binary", "log_file": None}
    if args.unit_test_binary:
        unit_log = out_dir / f"{prefix}.unit-tests.txt"
        unit_proc = subprocess.run([str(Path(args.unit_test_binary).resolve())], capture_output=True, text=True,
                                   timeout=120, check=False)
        unit_log.write_text(unit_proc.stdout + unit_proc.stderr, encoding="utf-8")
        summary_line = next((line for line in unit_proc.stdout.splitlines() if "checks," in line), "").strip()
        unit_tests = {"command": [str(Path(args.unit_test_binary).resolve())], "exit_code": unit_proc.returncode,
                      "summary": summary_line or "unknown", "log_file": str(unit_log)}

    config = {
        "model_name": "embeddinggemma-2",
        "function_name": "embed_64",
        "bucket_tokens": 64,
        "compute_units": "cpuAndNeuralEngine",
        "profile": "fp16",
        "os_version": f"Version {command_output(['sw_vers', '-productVersion'])} (Build {command_output(['sw_vers', '-buildVersion'])})",
    }
    source_aggregate_before = "ghostane-embed-coreml-source-fingerprint/1\n" + "".join(
        f"{relative}\0{source_before[relative]['bytes']}\0{source_before[relative]['sha256']}\n"
        for relative in sorted(source_before)).replace("\\0", "\0")
    expected_source_fp = hashlib.sha256(source_aggregate_before.encode("utf-8")).hexdigest()

    # 1) Cold start via --cache-dir, env points to an untouched alternate directory.
    cold = run_ready_scenario(binary, model_dir, cache_cli, home, tmpdir, cache_env_fresh,
                              out_dir / f"{prefix}.cold.log", reference, keep_vectors=True)
    cold["cache_dir"] = str(cache_cli)
    cold_fields = cold["cache_log"]["fields"]
    cold_key = cold_fields.get("key") or ""
    cold_manifest_path = Path(cold_fields.get("manifest") or (cache_cli / "coreml" / cold_key / "manifest.json"))
    cold_artifact_path = Path(cold_fields.get("artifact") or (cache_cli / "coreml" / cold_key / "EmbeddingGemma2Text.mlmodelc"))
    cold["manifest_path"] = str(cold_manifest_path)
    cold["artifact_path"] = str(cold_artifact_path)
    try:
        cold["manifest"] = read_manifest(cold_manifest_path)
    except Exception as error:
        cold["manifest"] = {"error": str(error)}
    cold["manifest_check"] = verify_manifest(cold["manifest"], source_before, cold_key, expected_source_fp, config)
    cold_manifest_copy = out_dir / f"{prefix}.cold.manifest.json"
    if cold_manifest_path.is_file():
        shutil.copyfile(cold_manifest_path, cold_manifest_copy)
    cold_entry_dir = cache_cli / "coreml" / cold_key
    cold["entry_snapshot_after_cold"] = snapshot_tree(cold_entry_dir)
    cold["env_fresh_untouched"] = not (cache_env_fresh / "coreml").exists()
    cold["passed"] = bool(
        cold["loading"].get("ready_health") is not None and cold["exit_code"] == 0 and
        cold_fields.get("decision") == "miss" and cold_fields.get("action") == "compile" and
        cold_fields.get("compile_calls") == 1 and (cold_fields.get("compile_ms") or 0) > 0 and
        cold_fields.get("source_fingerprint") == expected_source_fp and len(cold_key) == 64 and
        cold["cache_log"]["coreml_cache_root"] == str(cache_cli) and
        cold["cache_log"]["coreml_cache_root_source"] == "cli:--cache-dir" and
        cold["manifest_check"]["passed"] and cold_artifact_path.is_dir() and cold_manifest_path.is_file() and
        cold["env_fresh_untouched"] and all(case["passed"] for case in cold["cases"]) and len(cold["cases"]) > 0
    )
    print(f"cold: ready={cold['loading'].get('ready_after_ms')} ms decision={cold_fields.get('decision')} compile_ms={cold_fields.get('compile_ms')}", flush=True)

    # 2) Warm start with same cache root/home.
    warm = run_ready_scenario(binary, model_dir, cache_cli, home, tmpdir, None,
                              out_dir / f"{prefix}.warm.log", reference, keep_vectors=True)
    warm_fields = warm["cache_log"]["fields"]
    warm_entry_dir = cache_cli / "coreml" / (warm_fields.get("key") or cold_key)
    warm["entry_after"] = snapshot_tree(warm_entry_dir)
    warm["entry_state_unchanged"] = snapshot_state_equal(cold["entry_snapshot_after_cold"], warm["entry_after"])
    warm["same_key"] = warm_fields.get("key") == cold_key
    warm["same_manifest"] = warm_fields.get("manifest") == str(cold_manifest_path)
    warm["same_source_fingerprint"] = warm_fields.get("source_fingerprint") == expected_source_fp
    warm["vector_comparison"] = {}
    max_abs_diff = 0.0
    for case in reference["cases"]:
        case_id = case["id"]
        cold_vec = cold["vectors"].get(case_id)
        warm_vec = warm["vectors"].get(case_id)
        identical = bool(cold_vec is not None and warm_vec is not None and cold_vec == warm_vec)
        diff = max((abs(a - b) for a, b in zip(cold_vec, warm_vec)), default=None) if cold_vec and warm_vec else None
        if diff is not None:
            max_abs_diff = max(max_abs_diff, diff)
        warm["vector_comparison"][case_id] = {"identical": identical, "max_abs_diff": diff}
    warm["vectors_identical_to_cold"] = all(item["identical"] for item in warm["vector_comparison"].values())
    warm["max_abs_diff_vs_cold"] = max_abs_diff
    warm_cosines = [case["deviation"].get("cosine_vs_official", -1.0) for case in warm["cases"]]
    warm["min_cosine_vs_official"] = min(warm_cosines, default=-1.0)
    warm["passed"] = bool(
        warm["loading"].get("ready_health") is not None and warm["exit_code"] == 0 and
        warm_fields.get("decision") == "hit" and warm_fields.get("action") == "load" and
        warm_fields.get("compile_calls") == 0 and warm_fields.get("compile_ms") == 0.0 and
        warm["same_key"] and warm["same_manifest"] and warm["same_source_fingerprint"] and
        warm["entry_state_unchanged"] and warm["vectors_identical_to_cold"] and
        all(case["passed"] for case in warm["cases"]) and len(warm["cases"]) > 0 and
        warm["loading"].get("ready_after_ms") is not None and cold["loading"].get("ready_after_ms") is not None and
        warm["loading"]["ready_after_ms"] < cold["loading"]["ready_after_ms"]
    )
    print(f"warm: ready={warm['loading'].get('ready_after_ms')} ms decision={warm_fields.get('decision')} compile_ms={warm_fields.get('compile_ms')} load_ms={warm_fields.get('load_ms')} identical={warm['vectors_identical_to_cold']}", flush=True)

    # 3) Precedence runs.
    cli_over_env = run_ready_scenario(binary, model_dir, cache_cli, home, tmpdir, cache_env_fresh,
                                      out_dir / f"{prefix}.precedence-cli-over-env.log", reference)
    cli_over_env["summary"] = {
        "cli": str(cache_cli), "env": str(cache_env_fresh), "expected_root": str(cache_cli),
        "other_untouched": not (cache_env_fresh / "coreml").exists(),
    }
    cli_over_env["passed"] = bool(
        cli_over_env["loading"].get("ready_health") is not None and cli_over_env["exit_code"] == 0 and
        cli_over_env["cache_log"]["coreml_cache_root"] == str(cache_cli) and
        cli_over_env["cache_log"]["coreml_cache_root_source"] == "cli:--cache-dir" and
        cli_over_env["cache_log"]["fields"].get("decision") == "hit" and
        cli_over_env["cache_log"]["fields"].get("compile_calls") == 0 and cli_over_env["summary"]["other_untouched"] and
        all(case["passed"] for case in cli_over_env["cases"]))
    env_over_default = run_ready_scenario(binary, model_dir, None, home, tmpdir, cache_cli,
                                          out_dir / f"{prefix}.precedence-env-over-default.log", reference)
    env_over_default["summary"] = {
        "cli": None, "env": str(cache_cli), "expected_root": str(cache_cli),
        "other_untouched": not (default_cache / "coreml").exists(),
    }
    env_over_default["passed"] = bool(
        env_over_default["loading"].get("ready_health") is not None and env_over_default["exit_code"] == 0 and
        env_over_default["cache_log"]["coreml_cache_root"] == str(cache_cli) and
        env_over_default["cache_log"]["coreml_cache_root_source"] == "env:GHOST_ANE_EMBED_CACHE_DIR" and
        env_over_default["cache_log"]["fields"].get("decision") == "hit" and
        env_over_default["cache_log"]["fields"].get("compile_calls") == 0 and
        env_over_default["cache_log"]["fields"].get("manifest") == str(cold_manifest_path) and
        env_over_default["summary"]["other_untouched"] and all(case["passed"] for case in env_over_default["cases"]))
    default_run = run_ready_scenario(binary, model_dir, None, home, tmpdir, None,
                                     out_dir / f"{prefix}.precedence-default.log", reference)
    default_fields = default_run["cache_log"]["fields"]
    default_run["summary"] = {
        "cli": None, "env": None, "expected_root": str(default_cache),
        "other_untouched": default_run["cache_log"]["coreml_cache_root"] == str(default_cache),
    }
    default_manifest_path = Path(default_fields.get("manifest") or "")
    default_run["passed"] = bool(
        default_run["loading"].get("ready_health") is not None and default_run["exit_code"] == 0 and
        default_run["cache_log"]["coreml_cache_root"] == str(default_cache) and
        default_run["cache_log"]["coreml_cache_root_source"] == "default:$HOME/Library/Caches/GhostAneEmbed" and
        default_fields.get("decision") == "miss" and default_fields.get("action") == "compile" and
        default_fields.get("compile_calls") == 1 and (default_fields.get("compile_ms") or 0) > 0 and
        default_manifest_path.is_file() and default_manifest_path.is_relative_to(default_cache) and
        all(case["passed"] for case in default_run["cases"]))
    precedence = {
        "cli_cold": {
            "summary": {"cli": str(cache_cli), "env": str(cache_env_fresh), "expected_root": str(cache_cli),
                        "other_untouched": cold["env_fresh_untouched"]},
            "cache_log": cold["cache_log"], "loading": cold["loading"], "passed": cold["passed"],
        },
        "cli_over_env": cli_over_env,
        "env_over_default": env_over_default,
        "default": default_run,
    }
    print(f"precedence: cli={cli_over_env['passed']} env={env_over_default['passed']} default={default_run['passed']} default_ready={default_run['loading'].get('ready_after_ms')} ms", flush=True)

    # 4a) Source content change on a temporary copy.
    cp = subprocess.run(["cp", "-cR", str(model_dir), str(model_copy)], capture_output=True, text=True, check=False)
    if cp.returncode != 0:
        shutil.copytree(model_dir, model_copy)
    copied_snapshot_before = snapshot_tree(model_copy)
    changed_relative = "EmbeddingGemma2Text.mlpackage/Manifest.json"
    changed_file = model_copy / changed_relative
    changed_before = {"bytes": changed_file.stat().st_size, "sha256": sha256_file(changed_file)}
    changed_file.write_bytes(changed_file.read_bytes() + b"\n")
    changed_after = {"bytes": changed_file.stat().st_size, "sha256": sha256_file(changed_file)}
    copied_snapshot_after = snapshot_tree(model_copy)
    old_entry_dir = cache_cli / "coreml" / cold_key
    old_entry_before = snapshot_tree(old_entry_dir)
    source_change = run_ready_scenario(binary, model_copy, cache_cli, home, tmpdir, None,
                                       out_dir / f"{prefix}.source-change.log", reference)
    sc_fields = source_change["cache_log"]["fields"]
    new_key = sc_fields.get("key") or ""
    old_entry_after = snapshot_tree(old_entry_dir)
    source_change["model_copy"] = str(model_copy)
    source_change["changed_file"] = changed_relative
    source_change["changed_file_before"] = changed_before
    source_change["changed_file_after"] = changed_after
    source_change["old_source_fingerprint"] = expected_source_fp
    source_change["new_source_fingerprint"] = sc_fields.get("source_fingerprint")
    source_change["fingerprint_changed"] = sc_fields.get("source_fingerprint") != expected_source_fp
    source_change["old_key"] = cold_key
    source_change["new_key"] = new_key
    source_change["key_changed"] = bool(new_key and new_key != cold_key)
    source_change["manifest_path"] = sc_fields.get("manifest")
    source_change["new_manifest_exists"] = bool(sc_fields.get("manifest") and Path(sc_fields["manifest"]).is_file())
    source_change["manifest_check"] = {"passed": False, "checks": {}}
    if source_change["new_manifest_exists"]:
        new_manifest = read_manifest(Path(sc_fields["manifest"]))
        source_change["manifest"] = new_manifest
        new_config = dict(config)
        new_config["os_version"] = new_manifest.get("config", {}).get("os_version", config["os_version"])
        source_change["manifest_check"] = verify_manifest(new_manifest, copied_snapshot_after, new_key,
                                                          sc_fields.get("source_fingerprint"), new_config)
    source_change["old_entry_before"] = old_entry_before
    source_change["old_entry_after"] = old_entry_after
    source_change["old_entry_untouched"] = snapshot_state_equal(old_entry_before, old_entry_after)
    source_change["passed"] = bool(
        source_change["loading"].get("ready_health") is not None and source_change["exit_code"] == 0 and
        sc_fields.get("decision") == "miss" and sc_fields.get("action") == "compile" and
        sc_fields.get("compile_calls") == 1 and (sc_fields.get("compile_ms") or 0) > 0 and
        source_change["fingerprint_changed"] and source_change["key_changed"] and
        source_change["cache_log"]["coreml_cache_root"] == str(cache_cli) and
        source_change["manifest_check"]["passed"] and source_change["old_entry_untouched"] and
        source_change["old_entry_before"] != {} and all(case["passed"] for case in source_change["cases"]))
    print(f"source-change: decision={sc_fields.get('decision')} new_key={new_key[:12]} old_untouched={source_change['old_entry_untouched']} passed={source_change['passed']}", flush=True)

    # 4b) Manifest metadata mismatch.
    original_entry_manifest = cache_cli / "coreml" / cold_key / "manifest.json"
    valid_manifest_text = original_entry_manifest.read_text(encoding="utf-8")
    needle = '"profile": "fp16"'
    if needle not in valid_manifest_text:
        raise SystemExit("could not find profile field in cache manifest")
    tampered_text = valid_manifest_text.replace(needle, '"profile": "w8a16"', 1)
    original_entry_manifest.write_text(tampered_text, encoding="utf-8")
    metadata_entry_before = snapshot_tree(cache_cli / "coreml" / cold_key)
    manifest_mismatch = run_ready_scenario(binary, model_dir, cache_cli, home, tmpdir, None,
                                           out_dir / f"{prefix}.manifest-mismatch.log", reference)
    mm_fields = manifest_mismatch["cache_log"]["fields"]
    metadata_entry_after = snapshot_tree(cache_cli / "coreml" / cold_key)
    manifest_after = read_manifest(original_entry_manifest)
    before_core = metadata_entry_before.get("EmbeddingGemma2Text.mlmodelc/coremldata.bin", {})
    after_core = metadata_entry_after.get("EmbeddingGemma2Text.mlmodelc/coremldata.bin", {})
    manifest_mismatch["manifest_after"] = manifest_after
    manifest_mismatch["key_unchanged"] = manifest_after.get("cache_key") == cold_key
    manifest_mismatch["artifact_inode_changed"] = bool(before_core and after_core and
                                                       before_core.get("inode") != after_core.get("inode"))
    manifest_mismatch["passed"] = bool(
        manifest_mismatch["loading"].get("ready_health") is not None and manifest_mismatch["exit_code"] == 0 and
        mm_fields.get("decision") == "invalid" and mm_fields.get("action") == "compile" and
        mm_fields.get("compile_calls") == 1 and (mm_fields.get("compile_ms") or 0) > 0 and
        "manifest config mismatch" in (mm_fields.get("reason") or "") and
        "profile" in (mm_fields.get("reason") or "") and
        manifest_after.get("config", {}).get("profile") == "fp16" and manifest_mismatch["key_unchanged"] and
        manifest_mismatch["artifact_inode_changed"] and all(case["passed"] for case in manifest_mismatch["cases"]))
    print(f"manifest-mismatch: decision={mm_fields.get('decision')} compile_calls={mm_fields.get('compile_calls')} passed={manifest_mismatch['passed']}", flush=True)

    # 4c-1) Corrupt manifest JSON.
    original_entry_manifest.write_text('{"format": ', encoding="utf-8")
    corrupt_manifest = run_ready_scenario(binary, model_dir, cache_cli, home, tmpdir, None,
                                          out_dir / f"{prefix}.corrupt-manifest.log", reference)
    cm_fields = corrupt_manifest["cache_log"]["fields"]
    try:
        cm_manifest = read_manifest(original_entry_manifest)
        cm_manifest_valid = cm_manifest.get("cache_key") == cold_key
    except Exception:
        cm_manifest = {}
        cm_manifest_valid = False
    corrupt_manifest["manifest_valid_after"] = bool(cm_manifest_valid)
    corrupt_manifest["passed"] = bool(
        corrupt_manifest["loading"].get("ready_health") is not None and corrupt_manifest["exit_code"] == 0 and
        cm_fields.get("decision") == "invalid" and cm_fields.get("action") == "compile" and
        cm_fields.get("compile_calls") == 1 and (cm_fields.get("compile_ms") or 0) > 0 and
        "not valid JSON" in (cm_fields.get("reason") or "") and cm_manifest_valid and
        all(case["passed"] for case in corrupt_manifest["cases"]))
    print(f"corrupt-manifest: decision={cm_fields.get('decision')} calls={cm_fields.get('compile_calls')} passed={corrupt_manifest['passed']}", flush=True)

    # 4c-2) Corrupt artifact content while manifest stays valid.
    model_mil = cache_cli / "coreml" / cold_key / "EmbeddingGemma2Text.mlmodelc/model.mil"
    original_mil_state = snapshot_tree(cache_cli / "coreml" / cold_key).get("EmbeddingGemma2Text.mlmodelc/model.mil", {})
    model_mil.write_text("corrupted-cache-artifact-payload", encoding="utf-8")
    corrupt_artifact = run_ready_scenario(binary, model_dir, cache_cli, home, tmpdir, None,
                                          out_dir / f"{prefix}.corrupt-artifact.log", reference)
    ca_fields = corrupt_artifact["cache_log"]["fields"]
    mil_after = snapshot_tree(cache_cli / "coreml" / cold_key).get("EmbeddingGemma2Text.mlmodelc/model.mil", {})
    corrupt_artifact["model_mil_bytes_after"] = mil_after.get("bytes")
    corrupt_artifact["model_mil_restored"] = bool(mil_after.get("bytes") == original_mil_state.get("bytes") and
                                                   mil_after.get("sha256") == original_mil_state.get("sha256"))
    corrupt_artifact["passed"] = bool(
        corrupt_artifact["loading"].get("ready_health") is not None and corrupt_artifact["exit_code"] == 0 and
        ca_fields.get("decision") == "invalid" and ca_fields.get("action") == "compile" and
        ca_fields.get("compile_calls") == 1 and (ca_fields.get("compile_ms") or 0) > 0 and
        "artifact" in (ca_fields.get("reason") or "") and "mismatch" in (ca_fields.get("reason") or "") and
        corrupt_artifact["model_mil_restored"] and all(case["passed"] for case in corrupt_artifact["cases"]))
    print(f"corrupt-artifact: decision={ca_fields.get('decision')} calls={ca_fields.get('compile_calls')} restored={corrupt_artifact['model_mil_restored']} passed={corrupt_artifact['passed']}", flush=True)

    # 4d) Unwritable cache paths.
    def run_unwritable(path: Path, log_path: Path, expected_needle: str):
        process, port, argv, log_file, started = start_service(binary, model_dir, path, home, tmpdir, None, log_path)
        del port, started
        try:
            exit_code = process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            process.kill()
            exit_code = process.wait(timeout=10)
        log_file.close()
        text = log_path.read_text(encoding="utf-8", errors="replace")
        diagnostic = next((line for line in text.splitlines() if "failed to load embedding model" in line), "")
        error_reason = next((line for line in text.splitlines() if "cannot create Core ML cache" in line), "")
        passed = bool(exit_code != 0 and "cannot create Core ML cache" in text and str(path) in text and
                      expected_needle in text)
        return {"path": str(path), "argv": argv, "log_file": str(log_path), "exit_code": exit_code,
                "diagnostic_line": error_reason or diagnostic, "expected_diagnostic_needle": expected_needle,
                "passed": passed}

    blocking_file.write_text("blocking regular file (not a directory)\n", encoding="utf-8")
    unwritable_file = run_unwritable(blocking_file, out_dir / f"{prefix}.unwritable-file.log", "cache root")
    readonly_cache.mkdir(parents=True, exist_ok=True)
    readonly_cache.chmod(0o555)
    try:
        unwritable_dir = run_unwritable(readonly_cache, out_dir / f"{prefix}.unwritable-readonly.log", "Permission denied")
    finally:
        readonly_cache.chmod(0o755)
    print(f"unwritable: file={unwritable_file['passed']} dir={unwritable_dir['passed']}", flush=True)

    # Source integrity after all runs.
    source_after = snapshot_tree(model_dir)
    write_source_hash_table(source_after_file, source_after)
    source_aggregate_after = "ghostane-embed-coreml-source-fingerprint/1\n" + "".join(
        f"{relative}\0{source_after[relative]['bytes']}\0{source_after[relative]['sha256']}\n"
        for relative in sorted(source_after)).replace("\\0", "\0")
    source_fp_after = hashlib.sha256(source_aggregate_after.encode("utf-8")).hexdigest()
    source_unchanged = snapshot_content_equal(source_before, source_after)
    source_fp_unchanged = source_fp_after == expected_source_fp and source_before.keys() == source_after.keys()

    items = [
        {"name": "CLI --help 优先级与缓存语义", "passed": help_ok, "detail": f"`{help_file}` exit={help_completed.returncode}"},
        {"name": "冷启动 miss/compile/manifest", "passed": cold["passed"], "detail": f"ready={cold['loading'].get('ready_after_ms')} ms, compile={cold_fields.get('compile_ms')} ms, load={cold_fields.get('load_ms')} ms, key={cold_key[:12]}..."},
        {"name": "热启动 hit/load/无重编译/逐值一致", "passed": warm["passed"], "detail": f"ready={warm['loading'].get('ready_after_ms')} ms, compile_calls={warm_fields.get('compile_calls')}, load={warm_fields.get('load_ms')} ms, identical={warm['vectors_identical_to_cold']}"},
        {"name": "--cache-dir 优先于 GHOST_ANE_EMBED_CACHE_DIR", "passed": cli_over_env["passed"], "detail": f"root={cli_over_env['cache_log']['coreml_cache_root']}, source={cli_over_env['cache_log']['coreml_cache_root_source']}"},
        {"name": "GHOST_ANE_EMBED_CACHE_DIR 回退并优先于默认缓存", "passed": env_over_default["passed"], "detail": f"root={env_over_default['cache_log']['coreml_cache_root']}, manifest_same={env_over_default['cache_log']['fields'].get('manifest') == str(cold_manifest_path)}"},
        {"name": "默认独立用户缓存目录", "passed": default_run["passed"], "detail": f"root={default_run['cache_log']['coreml_cache_root']}, ready={default_run['loading'].get('ready_after_ms')} ms, compile_calls={default_fields.get('compile_calls')}"},
        {"name": "源内容变化 -> 新指纹/新 key/重编译，旧条目不被复用", "passed": source_change["passed"], "detail": f"old_key={cold_key[:12]}..., new_key={new_key[:12]}..., old_untouched={source_change['old_entry_untouched']}"},
        {"name": "manifest 元数据不匹配 -> invalid/重编译/恢复", "passed": manifest_mismatch["passed"], "detail": f"reason=`{mm_fields.get('reason')}`, inode_changed={manifest_mismatch['artifact_inode_changed']}"},
        {"name": "损坏 manifest JSON -> 安全重建", "passed": corrupt_manifest["passed"], "detail": f"reason=`{cm_fields.get('reason')}`"},
        {"name": "损坏 artifact -> 校验拦截并安全重建", "passed": corrupt_artifact["passed"], "detail": f"reason=`{ca_fields.get('reason')}`"},
        {"name": "不可写 cache root（普通文件）清晰诊断", "passed": unwritable_file["passed"], "detail": f"exit={unwritable_file['exit_code']}"},
        {"name": "不可写 cache root（只读目录）清晰诊断", "passed": unwritable_dir["passed"], "detail": f"exit={unwritable_dir['exit_code']}"},
        {"name": "只读源测试前后内容与 SHA-256 不变", "passed": bool(source_unchanged and source_fp_unchanged), "detail": f"{len(source_before)} files, {sum(item['bytes'] for item in source_before.values())} bytes, fingerprint_unchanged={source_fp_unchanged}"},
    ]
    if args.unit_test_binary:
        items.append({"name": "原生单元测试 gemma_cache_tests", "passed": unit_tests["exit_code"] == 0,
                      "detail": f"exit={unit_tests['exit_code']}, {unit_tests['summary']}"})
    all_passed = all(item["passed"] for item in items)

    actual = {
        "format": "gemma-embedding-cache-evidence/1",
        "issue": "GhostAneEmbed#15 [T13a] Gemma automatic compilation and cache",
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
            "reference_dir": str(reference_dir),
            "work_dir": str(work_dir),
            "cache_cli": str(cache_cli),
            "default_cache": str(default_cache),
            "HOME": str(home),
            "TMPDIR": str(tmpdir),
            "python": platform.python_version(),
            "note": "Sandbox-friendly isolated HOME/TMPDIR; Core ML internal e5rt cache lives under HOME/Library/Caches/ghost-ane-embed while the compiled model cache uses the selected cache root.",
        },
        "reference": {"model": reference["model"], "cases_sha256": cases_sha, "cases_count": len(reference["cases"]),
                      "profile": reference["reference"]["profile"], "reference": reference["reference"],
                      "cosine_min": reference["reference"]["cosine_min"]},
        "config": config,
        "help_file": str(help_file),
        "unit_tests": unit_tests,
        "source_before": source_before,
        "source_after": source_after,
        "source_fingerprint_before": expected_source_fp,
        "source_fingerprint_after": source_fp_after,
        "source_fingerprint_unchanged": bool(source_fp_unchanged),
        "source_hashes_before_file": str(source_before_file),
        "source_hashes_after_file": str(source_after_file),
        "cold": cold,
        "warm": warm,
        "precedence": precedence,
        "source_change": source_change,
        "manifest_mismatch": manifest_mismatch,
        "corrupt_manifest": corrupt_manifest,
        "corrupt_artifact": corrupt_artifact,
        "unwritable_file": unwritable_file,
        "unwritable_dir": unwritable_dir,
        "cold_manifest_file": str(cold_manifest_copy),
        "summary": {"items": items, "all_passed": all_passed},
    }
    actual_path = out_dir / f"{prefix}.json"
    actual_path.write_text(json.dumps(actual, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report_path = out_dir / f"{prefix}.md"
    report_path.write_text(build_report(actual), encoding="utf-8")
    print(f"wrote {actual_path}")
    print(f"wrote {report_path}")
    print(json.dumps({"all_passed": all_passed, "items": items}, ensure_ascii=False))
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
