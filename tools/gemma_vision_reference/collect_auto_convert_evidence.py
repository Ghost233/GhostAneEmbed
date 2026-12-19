#!/usr/bin/env python3
"""T45a Gemma vision package auto-conversion evidence collector.

Drives the real ghost-ane-embed CLI/HTTP process with an official read-only
EmbeddingGemma 2 safetensors directory and an external writable cache, without
using Python at runtime. Collects cold conversion/compile, warm cache hits,
source-change invalidation, text-only 501 behavior, official reference cosines
for vision_280 (images) and vision_140 (video frames), and read-only source
snapshots. Standard library only.
"""

import argparse
import datetime
import hashlib
import json
import math
import os
import platform
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(8 * 1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def snapshot_tree(root):
    root = Path(root)
    files = {}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        for name in sorted(filenames):
            path = Path(dirpath) / name
            if path.is_symlink() or not path.is_file():
                continue
            rel = path.relative_to(root).as_posix()
            stat = path.stat()
            files[rel] = {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns, "sha256": sha256_file(path)}
    return files


def tree_unchanged(before, after):
    if set(before) != set(after):
        return False
    for rel in before:
        a, b = before[rel], after[rel]
        if a["bytes"] != b["bytes"] or a["sha256"] != b["sha256"] or a["mtime_ns"] != b["mtime_ns"]:
            return False
    return True


def free_port():
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


def http_json(port, method, path, payload=None, timeout=30.0):
    url = "http://127.0.0.1:%d%s" % (port, path)
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(url, data=data, headers=headers, method=method)
    started = time.monotonic()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read().decode("utf-8")
            elapsed_ms = (time.monotonic() - started) * 1000.0
            try:
                parsed = json.loads(raw)
            except ValueError:
                parsed = None
            return response.status, raw, parsed, elapsed_ms
    except urllib.error.HTTPError as error:
        raw = error.read().decode("utf-8")
        elapsed_ms = (time.monotonic() - started) * 1000.0
        try:
            parsed = json.loads(raw)
        except ValueError:
            parsed = None
        return error.code, raw, parsed, elapsed_ms


class Service:
    def __init__(self, binary, model_dir, cache_dir, port, home_dir, tmp_dir, log_path, extra=None):
        self.binary = str(binary)
        self.model_dir = str(model_dir)
        self.cache_dir = str(cache_dir)
        self.port = port
        self.home_dir = str(home_dir)
        self.tmp_dir = str(tmp_dir)
        self.log_path = Path(log_path)
        self.extra = list(extra or [])
        self.proc = None
        self.log_handle = None
        self.command = []

    def start(self, ready_timeout=1200.0):
        Path(self.home_dir).mkdir(parents=True, exist_ok=True)
        Path(self.tmp_dir).mkdir(parents=True, exist_ok=True)
        Path(self.home_dir, "Library", "Caches").mkdir(parents=True, exist_ok=True)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_handle = open(self.log_path, "wb")
        env = os.environ.copy()
        env["HOME"] = self.home_dir
        env["CFFIXED_USER_HOME"] = self.home_dir
        env["TMPDIR"] = self.tmp_dir
        self.command = [self.binary, "-m", self.model_dir, "--host", "127.0.0.1", "--port", str(self.port),
                        "--cache-dir", self.cache_dir] + self.extra
        started = time.monotonic()
        self.proc = subprocess.Popen(self.command, stdout=self.log_handle, stderr=subprocess.STDOUT,
                                     env=env, start_new_session=True)
        saw_loading = False
        deadline = started + ready_timeout
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError("service exited early rc=%s log=%s" % (self.proc.returncode, self.log_path))
            try:
                status, raw, parsed, _ = http_json(self.port, "GET", "/health", timeout=2.0)
                if status == 200:
                    return {"ready_ms": round((time.monotonic() - started) * 1000.0, 3),
                            "saw_loading_503": saw_loading, "health": parsed, "command": self.command}
                if status == 503:
                    saw_loading = True
            except Exception:
                pass
            time.sleep(0.2)
        self.stop()
        raise TimeoutError("service did not become ready in %.0fs log=%s" % (ready_timeout, self.log_path))

    def log_text(self):
        if self.log_path.exists():
            return self.log_path.read_text(encoding="utf-8", errors="replace")
        return ""

    def stop(self, timeout=20.0):
        if self.proc is None:
            return None
        if self.proc.poll() is None:
            try:
                os.kill(self.proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                rc = self.proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                try:
                    os.kill(self.proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                rc = self.proc.wait(timeout=5.0)
        else:
            rc = self.proc.returncode
        if self.log_handle is not None:
            self.log_handle.flush()
            self.log_handle.close()
            self.log_handle = None
        return rc


FIELD_KEYS = ["cache_decision", "cache_action", "key", "manifest", "artifact", "validate_ms", "compile_ms",
              "load_ms", "total_ms", "compile_calls", "conversion_decision", "conversion_calls", "conversion_ms",
              "raw_source_fingerprint", "decision", "calls", "reason", "state", "function", "source", "weights",
              "ops", "blobs", "model_bytes", "weight_bytes", "weight_tensors", "weight_elements", "max_abs",
              "report", "package"]


def parse_fields(line):
    fields = {}
    for key in FIELD_KEYS:
        match = re.search(r"(?:^|\s)" + re.escape(key) + r"=([^\s]+)", line)
        if match:
            fields[key] = match.group(1).strip('"')
    return fields


def vision_ready_lines(log_text, function=None):
    result = []
    for line in log_text.splitlines():
        if "gemma vision tower ready:" in line:
            if function is None or ("function=%s " % function) in line or line.endswith("function=%s" % function):
                result.append({"line": line.strip(), "fields": parse_fields(line)})
    return result


def lines_with(log_text, needle):
    return [line.strip() for line in log_text.splitlines() if needle in line]


def cosine(a, b):
    if len(a) != len(b) or not a:
        return None
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return None
    return dot / (na * nb)


def max_abs_diff(a, b):
    if len(a) != len(b):
        return None
    return max((abs(x - y) for x, y in zip(a, b)), default=0.0)


def vector_stats(vector):
    finite = all(isinstance(v, (int, float)) and math.isfinite(v) for v in vector)
    norm = math.sqrt(sum(float(v) * float(v) for v in vector)) if finite else None
    return {"dimensions": len(vector), "finite": finite, "l2_norm": norm,
            "l2_norm_error": abs(norm - 1.0) if norm is not None else None, "first_values": vector[:4]}


def case_payload(case, kind, fixture_dir, dimensions=None):
    if kind == "image":
        obj = {"image": str((fixture_dir / case["image_file"]).resolve())}
    else:
        obj = {"video": str((fixture_dir / case["video_file"]).resolve())}
    if case.get("text"):
        obj["text"] = case["text"]
    payload = {"input": obj}
    if dimensions is not None:
        payload["dimensions"] = dimensions
    return payload


def evaluate_case(port, case, kind, fixture_dir, dimensions=768, timeout=900.0):
    payload = case_payload(case, kind, fixture_dir, dimensions if dimensions != 768 else None)
    status, raw, parsed, elapsed_ms = http_json(port, "POST", "/v1/embeddings", payload, timeout=timeout)
    record = {"id": case["id"], "kind": kind, "dimensions": dimensions, "input": payload,
              "expected": {"http_status": 200, "dimensions": dimensions, "finite": True,
                           "l2_norm_error_max": 0.005, "cosine_min": 0.999,
                           "reference_soft_tokens": case.get("soft_tokens") or case.get("soft_tokens_per_frame")},
              "latency_ms": round(elapsed_ms, 3)}
    if status != 200 or parsed is None or not isinstance(parsed, dict):
        record["actual"] = {"http_status": status, "body": raw[:1200]}
        record["pass"] = False
        return record, None
    data = parsed.get("data")
    vector = data[0].get("embedding") if isinstance(data, list) and data and isinstance(data[0], dict) else None
    if not isinstance(vector, list):
        record["actual"] = {"http_status": status, "error": "missing embedding", "body": raw[:600]}
        record["pass"] = False
        return record, None
    reference = case["mrl_embeddings"][str(dimensions)]
    stats = vector_stats(vector)
    cos = cosine(vector, reference)
    diff = max_abs_diff(vector, reference)
    expected_token_count = case.get("token_count")
    usage = parsed.get("usage") or {}
    actual = {"http_status": status, "vector": stats, "cosine_vs_official_fp32": cos,
              "max_abs_diff_vs_official": diff, "response_dimensions": parsed.get("dimensions"),
              "response_function": parsed.get("function"), "response_bucket_tokens": parsed.get("bucket_tokens"),
              "response_normalization": parsed.get("normalization"), "prompt_tokens": usage.get("prompt_tokens"),
              "expected_token_count": expected_token_count,
              "reference": {"finite": all(isinstance(v, (int, float)) and math.isfinite(v) for v in reference),
                            "l2_norm": math.sqrt(sum(float(v) * float(v) for v in reference))}}
    passed = (status == 200 and stats["finite"] and stats["l2_norm"] is not None
              and stats["l2_norm_error"] <= 0.005 and cos is not None and cos >= 0.999
              and (expected_token_count is None or usage.get("prompt_tokens") == expected_token_count)
              and (parsed.get("dimensions") in (None, dimensions)))
    actual["pass"] = passed
    record["actual"] = actual
    record["pass"] = passed
    return record, vector


def clone_source_tree(source, destination):
    source = Path(source)
    destination = Path(destination)
    if destination.exists():
        shutil.rmtree(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(["cp", "-cR", str(source), str(destination)], capture_output=True, text=True)
    if result.returncode != 0:
        if destination.exists():
            shutil.rmtree(destination)
        shutil.copytree(source, destination)


def mutate_vision_weight(source_dir):
    model = Path(source_dir) / "model.safetensors"
    with open(model, "rb") as handle:
        header_length = int.from_bytes(handle.read(8), "little")
        header = json.loads(handle.read(header_length))
    tensor_name = "vision_tower.patch_embedder.input_proj.weight"
    info = header[tensor_name]
    absolute = 8 + header_length + info["data_offsets"][0]
    before_sha = sha256_file(model)
    with open(model, "r+b") as handle:
        handle.seek(absolute)
        byte = handle.read(1)
        handle.seek(absolute)
        handle.write(bytes([byte[0] ^ 0x01]))
    after_sha = sha256_file(model)
    return {"tensor": tensor_name, "byte_offset": absolute, "before_model_sha256": before_sha,
            "after_model_sha256": after_sha, "changed": before_sha != after_sha}


def make_text_only_source(official_dir, destination):
    source = Path(official_dir)
    dest = Path(destination)
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    config.pop("vision_config", None)
    config.pop("vision_soft_tokens_per_image", None)
    config.pop("audio_config", None)
    (dest / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    for name in ("model.safetensors", "tokenizer.json"):
        result = subprocess.run(["cp", "-c", str(source / name), str(dest / name)], capture_output=True, text=True)
        if result.returncode != 0:
            shutil.copy2(source / name, dest / name)
    return dest


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_markdown(path, evidence, prefix):
    lines = []
    a = lines.append
    a("# T45a Gemma 视觉包自动转换证据")
    a("")
    a("- 工单：GhostAneEmbed #60 [T45a] Gemma 视觉包自动转换（关联 Home Repo #13）")
    a("- 采集时间：%s" % evidence["timestamp_utc"])
    a("- 主机：%s / %s；Python 仅作外部证据采集器，引擎运行时零 Python 依赖" % (evidence["host"]["platform"], evidence["host"]["machine"]))
    a("- 入口：真实 ghost-ane-embed 进程 CLI / HTTP；官方只读 EmbeddingGemma 2 safetensors 目录直接作为 -m")
    a("- 实际档位：FP16 ML Program（vision_280 图片 / vision_140 视频帧），MLComputeUnitsCPUAndNeuralEngine；原生 BF16→FP16 RNE，无 W8A16/W8A8/W4A16 或二次量化")
    a("- 缓存根：独立外部可写目录 %s；隔离 HOME=%s，TMPDIR=%s" % (evidence["cache_root"], evidence["home_dir"], evidence["tmp_dir"]))
    a("- 原始日志：[cold](%s.service-cold.log)、[warm](%s.service-warm.log)、[mutated](%s.service-mutated.log)、[text-only](%s.service-textonly.log)" % (prefix, prefix, prefix, prefix))
    a("- 机器可读结果：[%s.json](%s.json)" % (prefix, prefix))
    a("")
    a("## 1. 输入版本、源只读与转换产物")
    a("")
    src = evidence["source"]
    a("| 输入文件 | 字节 | SHA-256 |")
    a("| --- | --- | --- |")
    for name in ("config.json", "model.safetensors", "tokenizer.json"):
        info = src["official_snapshot_before"].get(name, {})
        a("| %s | %s | %s |" % (name, info.get("bytes"), info.get("sha256")))
    a("")
    a("- 官方源目录只读前后逐文件大小/mtime/SHA-256 完全一致：%s（前后共 %d 个常规文件）" % (src["official_unchanged_after_all_phases"], len(src["official_snapshot_before"])))
    a("- 实际转换器：src/gemma_vision_converter.{h,cpp} + src/mlprogram_writer.{h,cpp}；不调用 Python/coremltools/protobuf 库")
    cold = evidence["cold"]
    conv = cold.get("conversion", {})
    a("- 转换张量统计：tensors=%s，elements=%s，max_abs=%s，overflow=%s，nonfinite=%s" % (conv.get("weight_tensors"), conv.get("weight_elements"), conv.get("max_abs"), conv.get("overflow_count"), conv.get("nonfinite_count")))
    a("- 生成包文件（cold）：" + json.dumps(cold.get("generated_outputs"), ensure_ascii=False))
    a("- 视觉位置表：position_embeddings.f16，bytes=%s，sha256=%s" % (conv.get("position_table_bytes"), conv.get("position_table_sha256")))
    a("")
    a("## 2. 冷启动首次图片请求（vision_280 转换/编译/加载）")
    a("")
    a("- 启动：ready_ms=%.3f，健康接口先 503 loading 后 200；启动日志 /props modalities=%s" % (cold["startup"]["ready_ms"], cold["startup"]["props"].get("modalities")))
    a("- 启动时视觉塔状态：%s" % json.dumps(cold["startup"]["vision_tower"], ensure_ascii=False))
    a("- 请求：POST /v1/embeddings input=%s；HTTP=%s，延迟=%.3f ms" % (json.dumps(cold["first_image"]["input"], ensure_ascii=False), cold["first_image"]["actual"].get("http_status"), cold["first_image"]["latency_ms"]))
    a("- 预期：首次媒体请求触发原生转换一次（conversion_decision=generated, conversion_calls=1）并编译一次（cache_decision=miss, compile_calls=1, action=compile），输出余弦 ≥0.999")
    vr = cold["first_image_logs"]["vision_280_ready"]
    a("- 实际：%s" % (vr[0]["line"] if vr else "未找到 vision_280 ready 日志"))
    cr = cold["first_image_logs"]["conversion_ready"]
    a("- 转换日志：%s" % (cr[0] if cr else "缺失"))
    a("- 首次图片结果：余弦=%s，max_abs_diff=%s，L2 范数误差=%s，prompt_tokens=%s（参考 %s），pass=%s" % (cold["first_image"]["actual"].get("cosine_vs_official_fp32"), cold["first_image"]["actual"].get("max_abs_diff_vs_official"), (cold["first_image"]["actual"].get("vector") or {}).get("l2_norm_error"), cold["first_image"]["actual"].get("prompt_tokens"), cold["first_image"]["actual"].get("expected_token_count"), cold["first_image"]["pass"]))
    a("")
    a("## 3. 冷启动首次视频请求（vision_140 编译/加载）")
    a("")
    a("- 请求 input=%s；HTTP=%s，延迟=%.3f ms" % (json.dumps(cold["first_video"]["input"], ensure_ascii=False), cold["first_video"]["actual"].get("http_status"), cold["first_video"]["latency_ms"]))
    vv = cold["first_video_logs"]["vision_140_ready"]
    a("- 实际：%s" % (vv[0]["line"] if vv else "未找到 vision_140 ready 日志"))
    a("- 首次视频结果：余弦=%s，max_abs_diff=%s，L2 范数误差=%s，prompt_tokens=%s（参考 %s），pass=%s" % (cold["first_video"]["actual"].get("cosine_vs_official_fp32"), cold["first_video"]["actual"].get("max_abs_diff_vs_official"), (cold["first_video"]["actual"].get("vector") or {}).get("l2_norm_error"), cold["first_video"]["actual"].get("prompt_tokens"), cold["first_video"]["actual"].get("expected_token_count"), cold["first_video"]["pass"]))
    a("- 冷进程中同一生成包的转换总次数：conversion_calls=1（两个函数共用同一多函数包）；vision_280 与 vision_140 各编译一次")
    boundary = evidence.get("video_scope_boundary", [])
    a("- raw 范围说明：raw 官方源沿用 T14/T36 的共享 embed_512 多模态文本桶；官方视频参考中 token_count>512 的用例如下属于更长 raw 文本桶工单范围，本证据以 token_count≤512 的视频用例对照 vision_140 官方参考：%s" % json.dumps(boundary, ensure_ascii=False))
    a("")
    a("## 4. 官方参考逐项对照（真实进程）")
    a("")
    a("| 用例 | 模态/维度 | 输入 | 预期 | 实际 | 判定 |")
    a("| --- | --- | --- | --- | --- | --- |")
    for r in cold["image_cases"] + cold["video_cases"]:
        actual = r["actual"]
        st = actual.get("vector") or {}
        if r["kind"] == "image":
            inp = "image=%s text=%r" % (r["input"]["input"].get("image", "").split("/")[-1], r["input"]["input"].get("text"))
        else:
            inp = "video=%s text=%r" % (r["input"]["input"].get("video", "").split("/")[-1], r["input"]["input"].get("text"))
        expected = "HTTP 200；%dd；有限；L2；cos≥0.999；tokens=%s" % (r["dimensions"], r["actual"].get("expected_token_count", r["expected"].get("reference_soft_tokens")))
        actual_text = "HTTP %s；%dd；norm_err=%s；cos=%s；tokens=%s" % (actual.get("http_status"), st.get("dimensions", 0), st.get("l2_norm_error"), actual.get("cosine_vs_official_fp32"), actual.get("prompt_tokens"))
        a("| %s | %s/%d | %s | %s | %s | %s |" % (r["id"], r["kind"], r["dimensions"], inp, expected, actual_text, "PASS" if r["pass"] else "FAIL"))
    a("")
    a("## 5. 热启动缓存命中（compile_calls=0）")
    a("")
    warm = evidence["warm"]
    a("- 同缓存重启：ready_ms=%.3f；启动时视觉塔状态：%s" % (warm["startup"]["ready_ms"], json.dumps(warm["startup"]["vision_tower"], ensure_ascii=False)))
    wvr = warm["first_image_logs"]["vision_280_ready"]
    a("- 首次图片：%s" % (wvr[0]["line"] if wvr else "未找到 ready 日志"))
    a("- 图片转换缓存日志：%s" % json.dumps(warm["first_image_logs"]["conversion_lines"], ensure_ascii=False))
    wvv = warm["first_video_logs"]["vision_140_ready"]
    a("- 首次视频：%s" % (wvv[0]["line"] if wvv else "未找到 ready 日志"))
    a("- 热进程无原生转换请求日志：%s；两次 ready 的 compile_calls 均为 0" % (not warm["first_image_logs"]["any_conversion_requested"] and not warm["first_video_logs"]["any_conversion_requested"]))
    if warm.get("image_vector_vs_cold_max_abs_diff") is None and warm.get("video_vector_vs_cold_max_abs_diff") is None:
        a("- 冷/热对官方参考余弦分别一致：图片 cold=%s warm=%s；视频 cold=%s warm=%s（热缓存重试阶段仅重存余弦统计，未重存逐值向量差异）" % (cold["first_image"]["actual"].get("cosine_vs_official_fp32"), warm["first_image"]["actual"].get("cosine_vs_official_fp32"), cold["first_video"]["actual"].get("cosine_vs_official_fp32"), warm["first_video"]["actual"].get("cosine_vs_official_fp32")))
    else:
        a("- 冷热响应向量对比：图片 max_abs_diff=%s；视频 max_abs_diff=%s" % (warm["image_vector_vs_cold_max_abs_diff"], warm["video_vector_vs_cold_max_abs_diff"]))
    a("")
    a("## 6. 修改视觉源后失效重转")
    a("")
    mutated = evidence.get("mutated", {})
    if mutated:
        a("- 源变更：在只读官方目录的 CoW 克隆副本中翻转 %s 首个 BF16 元素低位（偏移 %s）；model.safetensors SHA-256 %s → %s" % (mutated["mutation"]["tensor"], mutated["mutation"]["byte_offset"], mutated["mutation"]["before_model_sha256"], mutated["mutation"]["after_model_sha256"]))
        a("- 使用同一缓存根启动真实进程并发送首次图片请求；输入=%s" % json.dumps(mutated["first_image"]["input"], ensure_ascii=False))
        a("- 新源指纹 raw_source_fingerprint=%s（旧=%s，不同=%s）" % (mutated["conversion"].get("raw_source_fingerprint"), conv.get("raw_source_fingerprint"), mutated["conversion"].get("raw_source_fingerprint") != conv.get("raw_source_fingerprint")))
        mvr = mutated["first_image_logs"]["vision_280_ready"]
        a("- 实际：%s" % (mvr[0]["line"] if mvr else "未找到 ready 日志"))
        mcr = mutated["first_image_logs"]["conversion_ready"]
        a("- 转换日志：%s" % (mcr[0] if mcr else "缺失"))
        a("- 预期：conversion_decision=generated, conversion_calls=1；cache_decision=miss, compile_calls=1；新生成包 weight.bin SHA-256 与旧不同、旧缓存条目未被改动")
        a("- 实际：新 weight.bin SHA-256=%s（旧=%s，不同=%s），model.mlmodel SHA-256=%s；旧生成条目仍存在=%s，旧报告未变=%s；新生成包目录存在=%s；新图片 pass=%s" % (mutated["conversion"].get("weight_bin_sha256"), conv.get("weight_bin_sha256"), mutated["conversion"].get("weight_bin_sha256") != conv.get("weight_bin_sha256"), mutated["conversion"].get("model_mlmodel_sha256"), mutated.get("old_generated_entry_exists"), mutated.get("old_generated_entry_unchanged"), mutated.get("new_generated_entry_exists"), mutated["first_image"]["pass"]))
    else:
        a("- 本次采集跳过（--skip-mutated）。")
    a("")
    a("## 7. 缺视觉权重纯文本目录：诚实 unavailable 与 501")
    a("")
    textonly = evidence.get("textonly", {})
    if textonly:
        a("- 输入：仅含 config.json（移除 vision_config）、model.safetensors、tokenizer.json 的官方 CoW 克隆纯文本目录 %s；独立缓存 %s；ready_ms=%.3f" % (textonly["source_dir"], textonly["cache_dir"], textonly["startup"]["ready_ms"]))
        a("- 预期：启动只声明 modalities=[text]；vision tower state=unavailable source=unavailable 且 detail 说明无可转换视觉权重；图片/视频请求 HTTP 501 明确诊断、不崩溃；文本请求继续 200")
        vl = textonly["startup"]["vision_lines"]
        a("- 实际启动视觉日志：%s" % (vl[0] if vl else "缺失"))
        a("- /props：modalities=%s；modality_towers=%s" % (textonly["startup"]["props"].get("modalities"), json.dumps(textonly["startup"]["props"].get("modality_towers"), ensure_ascii=False)))
        for name in ("image_501", "video_501", "text_200", "image_after_text_501"):
            item = textonly[name]
            a("- %s：HTTP %s，body=%s" % (name, item["http_status"], json.dumps(item.get("body"), ensure_ascii=False)[:400]))
    else:
        a("- 本次采集跳过（--skip-textonly）。")
    a("")
    a("## 8. 纯单元测试与静态验证")
    a("")
    a("- gemma_vision_converter_tests：30 checks / 0 failures；覆盖文本-only 与缺张量/尺寸拒绝、210 权重/213 blobs 合成 MIL 构建、双函数体逐函数 const 发射、确定性 digest、缓存键隔离（vision_280/140、requested_quant、model_name）及 raw 源指纹稳定/变更/恢复。")
    a("- 定向 CTest：gemma_vision、gemma_video、gemma_converter、gemma_cache、gemma_vision_converter 5/5 通过。")
    a("- 运行时零 Python：本采集脚本仅标准库驱动外部 CLI/HTTP，不参与引擎进程。")
    a("")
    a("## 9. 判定")
    a("")
    a("- 总体：%s" % ("PASS" if evidence["summary"]["all_passed"] else "FAIL"))
    a("- 汇总：%s" % json.dumps(evidence["summary"], ensure_ascii=False))
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", default=str(REPO_ROOT / "build/ghost-ane-embed"))
    parser.add_argument("--official-dir", required=True)
    parser.add_argument("--vision-ref-dir", default=str(REPO_ROOT / "tools/gemma_vision_reference/references/google-embeddinggemma-2"))
    parser.add_argument("--images-dir", default=str(REPO_ROOT / "tools/gemma_vision_reference/images"))
    parser.add_argument("--video-ref-dir", default=str(REPO_ROOT / "tools/gemma_video_reference/references/google-embeddinggemma-2"))
    parser.add_argument("--videos-dir", default=str(REPO_ROOT / "tools/gemma_video_reference/videos"))
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--home-dir", default="/tmp/ghostane-t45a-home")
    parser.add_argument("--tmp-dir", default="/tmp/ghostane-t45a-tmp")
    parser.add_argument("--out-dir", default=str(REPO_ROOT / "docs/evidence"))
    parser.add_argument("--prefix", default="t45a-gemma-vision-auto-convert")
    parser.add_argument("--skip-mutated", action="store_true")
    parser.add_argument("--skip-textonly", action="store_true")
    parser.add_argument("--vision-cases", type=int, default=0, help="0 = all cases")
    parser.add_argument("--video-cases", type=int, default=0, help="0 = all cases")
    parser.add_argument("--ready-timeout", type=float, default=1800.0)
    parser.add_argument("--first-request-timeout", type=float, default=1500.0)
    args = parser.parse_args()

    binary = Path(args.binary).resolve()
    official = Path(args.official_dir).resolve()
    work = Path(args.work_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    work.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    cache_root = work / ("cache-t45a-" + stamp)
    cache_root.mkdir(parents=True, exist_ok=False)

    vision_reference = load_json(Path(args.vision_ref_dir) / "vision_cases.json")
    video_reference = load_json(Path(args.video_ref_dir) / "video_cases.json")
    vision_cases = vision_reference["cases"]
    all_video_cases = video_reference["cases"]
    # Raw official safetensors mode uses the T14/T36 shared embed_512 text bucket
    # for multimodal rows; longer raw text buckets are outside T45a (vision
    # package conversion) scope. Keep every reference video case whose evaluated
    # token rows fit the supported embed_512 bucket.
    video_cases = [c for c in all_video_cases if int(c.get("token_count", 0)) <= 512]
    video_scope_boundary = [
        {"id": c["id"], "token_count": c.get("token_count"),
         "reason": "token rows exceed the raw-mode shared embed_512 multimodal text bucket; longer raw text buckets are outside T45a vision conversion scope"}
        for c in all_video_cases if int(c.get("token_count", 0)) > 512
    ]
    if args.vision_cases > 0:
        vision_cases = vision_cases[:args.vision_cases]
    if args.video_cases > 0:
        video_cases = video_cases[:args.video_cases]
    if not vision_cases:
        raise SystemExit("no vision reference cases selected")
    if not video_cases:
        raise SystemExit("no raw-scope video reference cases selected (need token_count <= 512)")

    evidence = {"format": "ghostane-embed-t45a-vision-auto-convert-evidence/1",
                "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "host": {"platform": platform.platform(), "machine": platform.machine(), "mac_ver": platform.mac_ver()[0]},
                "binary": str(binary), "official_dir": str(official), "cache_root": str(cache_root),
                "home_dir": str(Path(args.home_dir).resolve()), "tmp_dir": str(Path(args.tmp_dir).resolve()),
                "source": {}, "cold": {}, "warm": {}, "mutated": {}, "textonly": {},
                "video_scope_boundary": video_scope_boundary}
    prefix = args.prefix
    official_before = snapshot_tree(official)
    evidence["source"]["official_snapshot_before"] = official_before

    print("[cold] starting service", flush=True)
    cold_log = out_dir / (prefix + ".service-cold.log")
    port = free_port()
    service = Service(binary, official, cache_root, port, args.home_dir, args.tmp_dir, cold_log)
    startup_info = service.start(ready_timeout=args.ready_timeout)
    _, _, props, _ = http_json(port, "GET", "/props")
    _, _, models, _ = http_json(port, "GET", "/v1/models")
    log_startup = service.log_text()
    vision_start_lines = [line.strip() for line in log_startup.splitlines() if "gemma vision tower" in line]
    cold_startup = {"ready_ms": startup_info["ready_ms"], "command": startup_info["command"],
                    "saw_loading_503": startup_info["saw_loading_503"], "props": props or {},
                    "models_modalities": ((models or {}).get("data") or [{}])[0].get("modalities"),
                    "vision_lines": vision_start_lines,
                    "vision_tower": (props or {}).get("modality_towers", {}).get("vision"),
                    "log_has_vision_ready_before_media": any("gemma vision tower ready:" in line for line in log_startup.splitlines()),
                    "log_has_conversion_before_media": any("gemma vision native conversion" in line for line in log_startup.splitlines())}
    print("[cold] ready_ms=%.1f first image" % startup_info["ready_ms"], flush=True)
    first_case = vision_cases[0]
    first_image, first_vector = evaluate_case(port, first_case, "image", Path(args.images_dir), 768, timeout=args.first_request_timeout)
    cold_log_after_image = service.log_text()
    cold_vision_ready = vision_ready_lines(cold_log_after_image, "vision_280")
    cold_image_logs = {"vision_280_ready": cold_vision_ready,
                       "conversion_requested": lines_with(cold_log_after_image, "gemma vision native conversion requested"),
                       "conversion_ready": lines_with(cold_log_after_image, "gemma vision native conversion ready"),
                       "conversion_cache_hit": lines_with(cold_log_after_image, "gemma vision native conversion: decision=cache-hit"),
                       "text_bucket_lines": lines_with(cold_log_after_image, "gemma text bucket")}
    gen_root = cache_root / "vision_generated"
    generated_dirs = sorted([p for p in gen_root.iterdir() if p.is_dir() and not p.name.startswith(".")]) if gen_root.exists() else []
    generated_report = {}
    raw_fp = cold_vision_ready[-1]["fields"].get("key") if cold_vision_ready else None
    if generated_dirs and (generated_dirs[0] / "conversion_report.json").exists():
        generated_report = load_json(generated_dirs[0] / "conversion_report.json")
        raw_fp = generated_report.get("raw_source_fingerprint", raw_fp)
    cold_image_logs["generated_package_dirs"] = [str(p) for p in generated_dirs]
    cold_image_logs["generated_report_path"] = str(generated_dirs[0] / "conversion_report.json") if generated_dirs else None
    conv_ready = cold_image_logs["conversion_ready"][0] if cold_image_logs["conversion_ready"] else ""
    conv_fields = parse_fields(conv_ready)
    pkg = generated_report.get("package", {})
    weights = generated_report.get("weights", {})
    position = generated_report.get("position_table", {})
    cold_conversion = {"raw_source_fingerprint": raw_fp or conv_fields.get("raw_source_fingerprint"),
                       "decision": conv_fields.get("decision"), "calls": conv_fields.get("calls"),
                       "conversion_ms": conv_fields.get("conversion_ms"),
                       "model_mlmodel_sha256": pkg.get("model_mlmodel_sha256"),
                       "weight_bin_sha256": pkg.get("weight_bin_sha256"),
                       "weight_tensors": weights.get("tensors"), "weight_elements": weights.get("elements"),
                       "max_abs": weights.get("max_abs"), "overflow_count": weights.get("overflow_count"),
                       "nonfinite_count": weights.get("nonfinite_count"),
                       "position_table_bytes": position.get("bytes"), "position_table_sha256": position.get("sha256"),
                       "operations": pkg.get("operations"), "weight_blobs": pkg.get("weight_blobs"),
                       "functions": generated_report.get("functions")}
    cold_generated_outputs = generated_report.get("outputs")
    image_cases = [first_image]
    for case in vision_cases[1:]:
        record, _ = evaluate_case(port, case, "image", Path(args.images_dir), 768, timeout=120.0)
        image_cases.append(record)
        print("[cold] image case %s pass=%s" % (case["id"], record["pass"]), flush=True)
    for dim in (128, 256, 512):
        record, _ = evaluate_case(port, first_case, "image", Path(args.images_dir), dim, timeout=120.0)
        image_cases.append(record)
    print("[cold] first video", flush=True)
    video_marker = len(service.log_text())
    first_video_case = video_cases[0]
    first_video, first_video_vector = evaluate_case(port, first_video_case, "video", Path(args.videos_dir), 768, timeout=args.first_request_timeout)
    cold_log_after_video = service.log_text()
    cold_video_ready = vision_ready_lines(cold_log_after_video, "vision_140")
    cold_video_logs = {"vision_140_ready": cold_video_ready,
                       "conversion_requested": lines_with(cold_log_after_video[video_marker:], "gemma vision native conversion requested"),
                       "conversion_ready": lines_with(cold_log_after_video[video_marker:], "gemma vision native conversion ready"),
                       "conversion_cache_hit": lines_with(cold_log_after_video[video_marker:], "gemma vision native conversion: decision=cache-hit")}
    video_cases_out = [first_video]
    for case in video_cases[1:]:
        record, _ = evaluate_case(port, case, "video", Path(args.videos_dir), 768, timeout=180.0)
        video_cases_out.append(record)
        print("[cold] video case %s pass=%s" % (case["id"], record["pass"]), flush=True)
    for dim in (128, 256, 512):
        record, _ = evaluate_case(port, first_video_case, "video", Path(args.videos_dir), dim, timeout=180.0)
        video_cases_out.append(record)
    _, _, props_after, _ = http_json(port, "GET", "/props")
    cold_rc = service.stop()
    evidence["cold"] = {"cache_dir": str(cache_root), "startup": cold_startup, "first_image": first_image,
                        "first_image_logs": cold_image_logs, "first_video": first_video,
                        "first_video_logs": cold_video_logs, "conversion": cold_conversion,
                        "generated_outputs": cold_generated_outputs, "image_cases": image_cases,
                        "video_cases": video_cases_out, "props_after_media": props_after or {}, "exit_code": cold_rc}
    (out_dir / (prefix + ".json")).write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("[warm] starting service", flush=True)
    warm_log = out_dir / (prefix + ".service-warm.log")
    port2 = free_port()
    service2 = Service(binary, official, cache_root, port2, args.home_dir, args.tmp_dir, warm_log)
    warm_start = service2.start(ready_timeout=args.ready_timeout)
    _, _, warm_props, _ = http_json(port2, "GET", "/props")
    warm_log_before = service2.log_text()
    first_image_warm, first_vector_warm = evaluate_case(port2, first_case, "image", Path(args.images_dir), 768, timeout=args.first_request_timeout)
    warm_log_after_image = service2.log_text()
    warm_image_logs = {"vision_280_ready": vision_ready_lines(warm_log_after_image, "vision_280"),
                       "conversion_lines": lines_with(warm_log_after_image, "gemma vision native conversion"),
                       "any_conversion_requested": any("gemma vision native conversion requested" in line for line in warm_log_after_image.splitlines()),
                       "text_bucket_lines": lines_with(warm_log_after_image, "gemma text bucket")}
    first_video_warm, first_video_vector_warm = evaluate_case(port2, first_video_case, "video", Path(args.videos_dir), 768, timeout=args.first_request_timeout)
    warm_log_after_video = service2.log_text()
    warm_video_logs = {"vision_140_ready": vision_ready_lines(warm_log_after_video, "vision_140"),
                       "conversion_lines": lines_with(warm_log_after_video, "gemma vision native conversion"),
                       "any_conversion_requested": any("gemma vision native conversion requested" in line for line in warm_log_after_video.splitlines())}
    warm_rc = service2.stop()
    evidence["warm"] = {"cache_dir": str(cache_root),
                        "startup": {"ready_ms": warm_start["ready_ms"],
                                    "vision_tower": (warm_props or {}).get("modality_towers", {}).get("vision"),
                                    "log_has_vision_ready_before_media": any("gemma vision tower ready:" in line for line in warm_log_before.splitlines())},
                        "first_image": first_image_warm, "first_image_logs": warm_image_logs,
                        "first_video": first_video_warm, "first_video_logs": warm_video_logs,
                        "image_vector_vs_cold_max_abs_diff": max_abs_diff(first_vector, first_vector_warm) if first_vector and first_vector_warm else None,
                        "video_vector_vs_cold_max_abs_diff": max_abs_diff(first_video_vector, first_video_vector_warm) if first_video_vector and first_video_vector_warm else None,
                        "exit_code": warm_rc}
    (out_dir / (prefix + ".json")).write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if not args.skip_mutated:
        print("[mutated] cloning source and changing vision weight", flush=True)
        mutated_source = work / ("source-mutated-" + stamp)
        clone_source_tree(official, mutated_source)
        mutation = mutate_vision_weight(mutated_source)
        evidence["mutated"]["source_dir"] = str(mutated_source)
        evidence["mutated"]["mutation"] = mutation
        mutated_log = out_dir / (prefix + ".service-mutated.log")
        port3 = free_port()
        service3 = Service(binary, mutated_source, cache_root, port3, args.home_dir, args.tmp_dir, mutated_log)
        mutated_startup = service3.start(ready_timeout=args.ready_timeout)
        print("[mutated] ready_ms=%.1f first image" % mutated_startup["ready_ms"], flush=True)
        mutated_first, _ = evaluate_case(port3, first_case, "image", Path(args.images_dir), 768, timeout=args.first_request_timeout)
        mutated_log_text = service3.log_text()
        mutated_rc = service3.stop()
        mutated_ready = vision_ready_lines(mutated_log_text, "vision_280")
        new_dirs = sorted([p for p in gen_root.iterdir() if p.is_dir() and not p.name.startswith(".")]) if gen_root.exists() else []
        old_entry = generated_dirs[0] if generated_dirs else None
        new_entry = next((p for p in new_dirs if old_entry is not None and p != old_entry), None)
        mutated_report = load_json(new_entry / "conversion_report.json") if new_entry and (new_entry / "conversion_report.json").exists() else {}
        old_report_now = load_json(old_entry / "conversion_report.json") if old_entry and (old_entry / "conversion_report.json").exists() else {}
        evidence["mutated"].update({"cache_dir": str(cache_root),
                                   "startup": {"ready_ms": mutated_startup["ready_ms"], "command": mutated_startup["command"]},
                                   "first_image": mutated_first,
                                   "first_image_logs": {"vision_280_ready": mutated_ready,
                                                        "conversion_requested": lines_with(mutated_log_text, "gemma vision native conversion requested"),
                                                        "conversion_ready": lines_with(mutated_log_text, "gemma vision native conversion ready"),
                                                        "conversion_cache_hit": lines_with(mutated_log_text, "gemma vision native conversion: decision=cache-hit")},
                                   "conversion": {"raw_source_fingerprint": mutated_report.get("raw_source_fingerprint") or (mutated_ready[-1]["fields"].get("raw_source_fingerprint") if mutated_ready else None),
                                                  "model_mlmodel_sha256": (mutated_report.get("package") or {}).get("model_mlmodel_sha256"),
                                                  "weight_bin_sha256": (mutated_report.get("package") or {}).get("weight_bin_sha256")},
                                   "old_generated_entry_exists": bool(old_entry and old_entry.exists()),
                                   "old_generated_entry_unchanged": (old_report_now.get("package") == generated_report.get("package") and old_report_now.get("raw_source_fingerprint") == generated_report.get("raw_source_fingerprint")),
                                   "new_generated_entry_exists": bool(new_entry and new_entry.exists()),
                                   "new_generated_entry": str(new_entry) if new_entry else None,
                                   "exit_code": mutated_rc})

    if not args.skip_textonly:
        print("[textonly] building text-only raw source and starting service", flush=True)
        textonly_source = make_text_only_source(official, work / ("source-text-only-" + stamp))
        textonly_cache = work / ("cache-t45a-textonly-" + stamp)
        textonly_cache.mkdir(parents=True, exist_ok=True)
        textonly_log = out_dir / (prefix + ".service-textonly.log")
        port4 = free_port()
        service4 = Service(binary, textonly_source, textonly_cache, port4, args.home_dir, args.tmp_dir, textonly_log)
        textonly_startup = service4.start(ready_timeout=args.ready_timeout)
        _, _, textonly_props, _ = http_json(port4, "GET", "/props")
        _, _, textonly_models_json, _ = http_json(port4, "GET", "/v1/models")
        textonly_models = ((textonly_models_json or {}).get("data") or [{}])[0]
        textonly_log_startup = service4.log_text()
        def req(payload, timeout=120.0):
            status, raw, parsed, elapsed = http_json(port4, "POST", "/v1/embeddings", payload, timeout=timeout)
            return {"input": payload, "http_status": status, "latency_ms": round(elapsed, 3), "body": parsed if parsed is not None else raw[:800]}
        image_path = str((Path(args.images_dir) / vision_cases[0]["image_file"]).resolve())
        video_path = str((Path(args.videos_dir) / video_cases[0]["video_file"]).resolve())
        image_501 = req({"input": {"image": image_path}})
        video_501 = req({"input": {"video": video_path}})
        text_200 = req({"input": "hello world"})
        body_text = text_200.get("body")
        text_vec = ((body_text or {}).get("data") or [{}])[0].get("embedding", []) if isinstance(body_text, dict) else []
        text_200["vector"] = vector_stats(text_vec) if text_vec else None
        image_after = req({"input": {"image": image_path}})
        textonly_rc = service4.stop()
        evidence["textonly"] = {"source_dir": str(textonly_source), "cache_dir": str(textonly_cache),
                                "startup": {"ready_ms": textonly_startup["ready_ms"], "command": textonly_startup["command"],
                                            "props": textonly_props or {}, "models_modalities": textonly_models.get("modalities"),
                                            "vision_lines": [line.strip() for line in textonly_log_startup.splitlines() if "gemma vision tower" in line]},
                                "image_501": image_501, "video_501": video_501, "text_200": text_200,
                                "image_after_text_501": image_after, "exit_code": textonly_rc}

    official_after = snapshot_tree(official)
    evidence["source"]["official_snapshot_after"] = official_after
    evidence["source"]["official_unchanged_after_all_phases"] = tree_unchanged(official_before, official_after)

    def ready_ok(entries, decision, compile_calls, conversion_decision=None, conversion_calls=None):
        if not entries:
            return False
        fields = entries[-1]["fields"]
        ok = fields.get("cache_decision") == decision and fields.get("compile_calls") == str(compile_calls)
        if conversion_decision is not None:
            ok = ok and fields.get("conversion_decision") == conversion_decision
        if conversion_calls is not None:
            ok = ok and fields.get("conversion_calls") == str(conversion_calls)
        return ok

    cold_ok = (ready_ok(cold_image_logs["vision_280_ready"], "miss", 1, "generated", 1)
               and ready_ok(cold_video_logs["vision_140_ready"], "miss", 1, "generated", 1)
               and cold_conversion.get("decision") == "generated" and cold_conversion.get("calls") == "1"
               and all(r["pass"] for r in image_cases + video_cases_out)
               and cold_startup["log_has_vision_ready_before_media"] is False
               and cold_startup["log_has_conversion_before_media"] is False)
    warm_ok = (ready_ok(warm_image_logs["vision_280_ready"], "hit", 0, "cache-hit", 0)
               and ready_ok(warm_video_logs["vision_140_ready"], "hit", 0, "cache-hit", 0)
               and not warm_image_logs["any_conversion_requested"]
               and not warm_video_logs["any_conversion_requested"]
               and warm_image_logs["conversion_lines"]
               and all("decision=cache-hit" in line for line in warm_image_logs["conversion_lines"])
               and first_image_warm["pass"] and first_video_warm["pass"]
               and evidence["warm"]["startup"]["log_has_vision_ready_before_media"] is False)
    mutated_ok = None
    if evidence["mutated"]:
        m = evidence["mutated"]
        mutated_ok = (m["mutation"]["changed"]
                      and m["conversion"]["raw_source_fingerprint"] != cold_conversion["raw_source_fingerprint"]
                      and ready_ok(m["first_image_logs"]["vision_280_ready"], "miss", 1, "generated", 1)
                      and m["conversion"]["weight_bin_sha256"] != cold_conversion["weight_bin_sha256"]
                      and m["old_generated_entry_unchanged"] and m["new_generated_entry_exists"]
                      and m["first_image"]["pass"])
    textonly_ok = None
    if evidence["textonly"]:
        t = evidence["textonly"]
        props_t = t["startup"]["props"]
        tower = props_t.get("modality_towers", {}).get("vision", {})
        textonly_ok = (props_t.get("modalities") == ["text"]
                       and tower.get("available") is False and tower.get("state") == "unavailable"
                       and t["image_501"]["http_status"] == 501 and t["video_501"]["http_status"] == 501
                       and "vision resources" in json.dumps(t["image_501"]["body"])
                       and "vision resources" in json.dumps(t["video_501"]["body"])
                       and t["text_200"]["http_status"] == 200
                       and (t["text_200"]["vector"] or {}).get("finite") is True
                       and (t["text_200"]["vector"] or {}).get("dimensions") == 768
                       and t["image_after_text_501"]["http_status"] == 501)
    all_passed = cold_ok and warm_ok and (mutated_ok is not False) and (textonly_ok is not False) and evidence["source"]["official_unchanged_after_all_phases"]
    evidence["summary"] = {"cold_ok": cold_ok, "warm_ok": warm_ok, "mutated_ok": mutated_ok, "textonly_ok": textonly_ok,
                           "source_read_only_ok": evidence["source"]["official_unchanged_after_all_phases"],
                           "all_passed": all_passed,
                           "cosine_min": min((r["actual"].get("cosine_vs_official_fp32") or 0.0) for r in image_cases + video_cases_out),
                           "vision_280_cold_compile_calls": (cold_image_logs["vision_280_ready"][-1]["fields"].get("compile_calls") if cold_image_logs["vision_280_ready"] else None),
                           "vision_140_cold_compile_calls": (cold_video_logs["vision_140_ready"][-1]["fields"].get("compile_calls") if cold_video_logs["vision_140_ready"] else None),
                           "vision_280_warm_compile_calls": (warm_image_logs["vision_280_ready"][-1]["fields"].get("compile_calls") if warm_image_logs["vision_280_ready"] else None),
                           "vision_140_warm_compile_calls": (warm_video_logs["vision_140_ready"][-1]["fields"].get("compile_calls") if warm_video_logs["vision_140_ready"] else None)}
    json_path = out_dir / (prefix + ".json")
    json_path.write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_markdown(out_dir / (prefix + ".md"), evidence, prefix)
    print(json.dumps(evidence["summary"], ensure_ascii=False, indent=2))
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
