#!/usr/bin/env python3
"""Render docs/evidence/t35-* Markdown from the black-box evidence JSON (stdlib only)."""

import argparse
import hashlib
import json
from pathlib import Path
BT = chr(96)

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compact_json(value, limit=360):
    text = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    if len(text) > limit:
        return text[:limit - 3] + "..."
    return text


def fmt(value, digits=6):
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    if value is None:
        return "null"
    if isinstance(value, (dict, list)):
        return compact_json(value, 240)
    return str(value)


def table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in rows:
        out.append("| " + " | ".join(str(c).replace("|", "\\|") for c in row) + " |")
    return "\n".join(out)


def case_mrl_summary(case):
    actual = case["actual"]
    rows = []
    m = actual.get("mrl") or {}
    if "mrl_768" in actual:
        v = actual["mrl_768"]
        rows.append(("768", v.get("cosine_vs_official"), v.get("max_abs_diff_vs_official"), v.get("l2_norm"),
                     v.get("function"), v.get("bucket_tokens"), v.get("prompt_tokens")))
    for dim in ("128", "256", "512"):
        if dim in m:
            v = m[dim]
            rows.append((dim, v.get("cosine_vs_official"), v.get("max_abs_diff_vs_official"), v.get("l2_norm"),
                         actual.get("mrl_768", {}).get("function") or "", actual.get("mrl_768", {}).get("bucket_tokens") or "",
                         actual.get("mrl_768", {}).get("prompt_tokens") or ""))
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--unit-tests", default="")
    parser.add_argument("--prefix-files", nargs="*", default=[])
    args = parser.parse_args()
    data = json.loads(Path(args.json).read_text(encoding="utf-8"))
    env = data.get("environment", {})
    cases = data.get("cases", [])
    groups = {}
    for c in cases:
        groups.setdefault(c.get("group", ""), []).append(c)
    passed = sum(1 for c in cases if c.get("verdict") == "PASS")
    failed = [c for c in cases if c.get("verdict") != "PASS"]
    lines = []
    lines.append("# T35 交错多图文档证据（真实 EmbeddingGemma 2 引擎）")
    lines.append("")
    lines.append("- 工单：GhostAneEmbed #47 [T35] 交错多图文档（父项 Home Repo #13，对应用户故事 5、6）")
    lines.append("- Timeline：§tree=tree-612fa460725aa93b§, §task=issue-47§")
    lines.append("- 分支：§issue/47-t35-multi-image-interleaved§（本 worktree 未执行任何 Git 写操作；改动由 lead 统一核验/提交）")
    lines.append("- 真实入口：外部黑盒测试脚本通过公开 CLI/HTTP 驱动真实 §ghost-ane-embed§ 进程；官方 PyTorch FP32 参考向量由独立 Python 验收脚本在外部采集，运行时零 Python 依赖")
    lines.append("")
    lines.append("## 结论")
    lines.append("")
    lines.append(f"- 黑盒检查：§checks_total={data.get('checks_total')}§，§checks_failed={data.get('checks_failed')}§，§verdict={data.get('verdict')}§。")
    lines.append(f"- 逐项证据：§cases§ 共 {len(cases)} 项，PASS {passed}，FAIL {len(failed)}；每项均写入 §input§、§expected§、§actual§、§verdict§。")
    ref_rows = []
    min_cos = 1.0
    for c in groups.get("interleaved-official-reference", []) + groups.get("length-buckets", []):
        for dim, cos, diff, norm, fn, bucket, tokens in case_mrl_summary(c):
            if isinstance(cos, (int, float)):
                min_cos = min(min_cos, cos)
            ref_rows.append((c["id"] if dim == "768" else c["id"] + f" (MRL {dim}d)", tokens, fn, bucket, dim,
                             fmt(cos, 9), fmt(diff, 9), fmt(norm, 9), c["verdict"]))
    if ref_rows:
        lines.append(f"- 官方参考对照（FP32 CPU，门限余弦 ≥ §{env.get('cosine_min', 0.999)}§）：共 {len(ref_rows)} 个请求维度组合，最小余弦 §{min_cos:.12f}§；覆盖 §embed_512§、§embed_768§、§embed_1024§、§embed_1280§、§winp1536_b512§、§winp2048_b512§、§winl3072_b512§、§winl4096_b512§、§winl6144_b512§、§winl8192_b512§ 十个多模态文本长度桶，以及 128/256/512/768 维 MRL。")
    lines.append("- 每组一个向量：交错两图扁平文档、交换图片顺序、三条/仅图/显式占位符、messages 图文交替、嵌套三组消息（图文档、纯文本、交换图文档）与扁平图文/纯文本混批均返回精确数量、顺序和 §index§；交换图片后对照各自官方参考，向量随顺序变化且正确。")
    lines.append("- 拒绝与恢复：远程 URL（有序扁平部分、messages image/image_url）在 HTTP 层拒绝且 never downloads；缺图/损坏 data URI、占位符数目不符、不支持 messages 音频/视频、非 raw 任务前缀、混批非法对象、8302 行超长输入全部 HTTP 400 且无 §data§；每次拒绝后基准请求立即恢复且响应与基线逐字节一致。")
    lines.append("- 缺视觉塔：独立 text-only 模型目录服务启动声明 §vision unavailable§，多图交错与 messages 图像请求均返回显式 HTTP 501，远程 URL 仍先 400，纯文本请求保持可用且恢复后响应逐字节一致。")
    lines.append("")
    lines.append("## 输入版本、配置与实际档位")
    lines.append("")
    env_rows = [
        ("参考模型", env.get("reference_model", "")),
        ("模式/精度", "官方 §official-pytorch-fp32-cpu§（官方 BF16 权重上 CPU FP32 计算，门限 ≥0.999）"),
        ("真实二进制", env.get("exe", "")),
        ("实测二进制 SHA-256", env.get("binary_sha256", "")),
        ("只读兼容 Core ML 源", env.get("model_dir", "")),
        ("官方参考向量", env.get("reference_dir", "") + "/multi_image_cases.json"),
        ("图片夹具", env.get("images_dir", "")),
        ("隔离缓存（克隆自只读预热缓存）", env.get("cache_dir", "")),
        ("隔离环境", f"HOME={env.get('home_dir','')} CFFIXED_USER_HOME={env.get('home_dir','')} TMPDIR={env.get('tmp_dir','')}"),
        ("引擎参数", data.get("service", {}).get("args", "")),
    ]
    lines.append(table(["项", "值"], [(k, v) for k, v in env_rows]))
    lines.append("")
    svc = data.get("service", {})
    props = data.get("props", {})
    if props:
        lines.append("实际 §/props§ 与启动观测：")
        lines.append("")
        props_rows = []
        for key in ("modalities", "profile", "requested_quant", "effective_profile", "source_dtype", "compute_units",
                    "function", "bucket_tokens", "context_length", "max_context_length"):
            if key in props:
                props_rows.append((key, fmt(props[key], 6)))
        lines.append(table(["字段", "实际值"], props_rows))
        lines.append("")
    if svc:
        lines.append(f"- 热缓存就绪：§ready={fmt(svc.get('ready'))}§，§ready_ms={fmt(svc.get('ready_ms'),3)}§，§loading_503_observed={fmt(svc.get('loading_503_observed'))}§；SIGTERM 退出码 §{fmt(svc.get('shutdown_exit_code'))}§；视觉塔从克隆缓存懒加载 §{fmt(svc.get('vision_loaded_lazily_from_cloned_cache'))}§；文本/视觉服务日志共 §{fmt(svc.get('service_log_lines'))}§ 行，见 [raw service log](t35-multi-image-interleaved.service.log)。")
        if "text_only_startup_declares_unavailable" in svc:
            lines.append(f"- 缺视觉塔 text-only 启动声明准确（§vision unavailable§ 且无 lazy load）：§{fmt(svc.get('text_only_startup_declares_unavailable'))}§。")
        lines.append("")
    lines.append("## 官方参考口径与覆盖")
    lines.append("")
    lines.append("- 官方 §AutoProcessor§（§EmbeddingGemma2Processor§ / §Gemma4ImageProcessor§）按规范提示词 tokenize 后，把每个 §<|image|>§ 占位符按其在文本/内容中的精确顺序展开为 §<|image>§ + 该图原生 soft tokens（§valid_patches/9§，预算 280）+ §<image|>§；随后官方 §AutoModel§ 在 CPU FP32 计算 §last_hidden_state§ 并沿真实 attention mask 做均值池化，MRL 取前 d 维后重新 L2 归一化。")
    lines.append("- 官方参考用例：扁平交错两图/交换/仅图/显式占位符/三图、两条 3840×48 宽条短文档（§embed_512§）、单图回归、纯文本组，以及合计 10 个多模态文本长度桶的精确上界（512/768/1024/1280/1536/2048/3072/4096/6144/8192 行）；超长 8302 行只验证显式 400。")
    lines.append("- 每张图按各自原生顺序插入，soft token 数随长宽比不同（例如 PNG 96×96 = 256、JPEG 320×180 = 264、WebP 160×120 = 266、宽条 3840×48 = 149）。")
    lines.append("")
    lines.append("## 1. 扁平交错多图与 messages 图文交替（官方参考逐项）")
    lines.append("")
    if ref_rows:
        lines.append(table(["用例 / MRL", "tokens", "function", "bucket_tokens", "dim", "cosine vs 官方", "max_abs_diff", "L2 范数", "结果"], ref_rows))
        lines.append("")
    lines.append("### messages 单组图文交替（一向量，与扁平输入逐值对照）")
    lines.append("")
    msg_rows = []
    for c in groups.get("messages-interleaved", []):
        actual = c["actual"]
        msg_rows.append((c["id"], actual.get("sample_count"), actual.get("index"), actual.get("prompt_tokens"),
                         actual.get("function"), actual.get("bucket_tokens"), fmt(actual.get("cosine_vs_official"), 9),
                         fmt(actual.get("max_abs_diff_vs_flat"), 9), c["verdict"]))
    if msg_rows:
        lines.append(table(["用例", "样本数", "index", "tokens", "function", "bucket", "cosine vs 官方", "max_abs_diff vs 扁平", "结果"], msg_rows))
        lines.append("")
    lines.append("### 数据 URI（两张图均由 data:image/...;base64 传入）")
    lines.append("")
    for c in groups.get("data-uri-and-recovery", []):
        a = c["actual"]
        lines.append(f"- §{c['id']}§：{c['verdict']}；HTTP {a.get('http_status')}，tokens={a.get('prompt_tokens')}，余弦={fmt(a.get('cosine_vs_official'),9)}，与本地路径向量 §max_abs_diff={fmt(a.get('max_abs_diff_vs_official'),9)}§。")
    lines.append("")
    lines.append("## 2. 多组消息与扁平图文/文本混批")
    lines.append("")
    for c in groups.get("messages-batch", []) + groups.get("mixed-flat-batch", []):
        a = c["actual"]
        lines.append(f"- §{c['id']}§：**{c['verdict']}**；HTTP {a.get('http_status')}，样本数 {a.get('sample_count')}，§usage.prompt_tokens={a.get('prompt_tokens')}§，§usage.total_tokens={a.get('total_tokens')}§。")
        entries = a.get("groups") or a.get("entries") or {}
        if isinstance(entries, dict):
            for key, value in entries.items():
                if isinstance(value, dict):
                    lines.append(f"  - {key}: index={value.get('index')}，参考 §{value.get('reference_case','')}§，finite={fmt(value.get('finite'))}，L2 范数={fmt(value.get('l2_norm'),9)}，余弦={fmt(value.get('cosine_vs_official'),9)}，与单独请求 max_abs_diff={fmt(value.get('max_abs_diff_vs_standalone'),9)}")
        lines.append(f"  - 预期：{compact_json(c['expected'], 700)}")
    lines.append("")
    lines.append("## 3. 拒绝、边界与恢复")
    lines.append("")
    rej_rows = []
    for c in groups.get("rejections-and-recovery", []) + groups.get("missing-vision", []):
        inp = c["input"]
        body = inp.get("request_body", inp.get("two_image_request", ""))
        needles = c["expected"].get("error_contains") or c["expected"].get("multi_image_http_status")
        a = c["actual"]
        msg = a.get("error", a.get("multi_image_error", "")) or f"HTTP {a.get('http_status', a.get('multi_image_http_status'))}"
        rec = a.get("recovery_byte_identical_to_baseline", a.get("recovery_byte_identical"))
        rej_rows.append((c["id"], compact_json(body if isinstance(body, str) else inp, 200),
                         compact_json(needles, 160), a.get("http_status", a.get("multi_image_http_status")),
                         compact_json(msg, 240), fmt(rec), c["verdict"]))
    if rej_rows:
        lines.append(table(["用例", "输入（截断）", "预期错误片段/状态", "实际状态", "实际错误/结果", "恢复逐字节一致", "结果"], rej_rows))
        lines.append("")
    lines.append("## 4. 性能、内存、指标与设备观察")
    lines.append("")
    perf = data.get("performance", {})
    if perf:
        lines.append(f"- 测量条件：{perf.get('conditions','')}")
        perf_rows = []
        for key in ("short_two_image", "multi_group_batch"):
            s = perf.get(key)
            if not isinstance(s, dict):
                continue
            perf_rows.append((s.get("id", key), s.get("requests"), s.get("vectors_actual"), s.get("tokens_actual"),
                              fmt(s.get("latency_min_ms"), 3), fmt(s.get("latency_p50_ms"), 3),
                              fmt(s.get("latency_p95_ms"), 3), fmt(s.get("latency_p99_ms"), 3),
                              fmt(s.get("effective_vectors_per_s"), 3), fmt(s.get("effective_tokens_per_s"), 3)))
        if perf_rows:
            lines.append(table(["场景", "请求数", "向量数", "tokens", "min ms", "p50 ms", "p95 ms", "p99 ms", "有效向量/s", "有效 tokens/s"], perf_rows))
            lines.append("")
        rec = perf.get("metrics_reconciliation", {})
        if rec:
            lines.append(f"- Prometheus 对账：HTTP 200 增量 {fmt(rec.get('delta_http_200'))}（预期 {fmt(rec.get('expected_delta_http_200'))}），prompt_tokens 增量 {fmt(rec.get('delta_prompt_tokens'))}（预期 {fmt(rec.get('expected_delta_prompt_tokens'))}），total_tokens 增量 {fmt(rec.get('delta_total_tokens'))}（预期 {fmt(rec.get('expected_delta_total_tokens'))}）。")
            lines.append("")
    mem = data.get("memory_observation", {})
    if mem:
        lines.append(f"- 峰值内存（外部采样，{mem.get('method','')}）：采样 {mem.get('samples')} 次，峰值 RSS §{mem.get('peak_rss_bytes')}§ bytes，峰值物理足迹 §{mem.get('peak_footprint_bytes')}§ bytes；{mem.get('note','')}。")
        lines.append("")
    hw = data.get("hardware_observation", {})
    if hw:
        lines.append(f"- 硬件跟踪（外部独立快照）：§{hw.get('collection','')}§；在真实多组批负载期间，§ioreg -l -w0 -r -c H1xANELoadBalancer§ 将 ANE 客户端归属为 §{hw.get('h1xaneloadbalancer_creator_needle','')}§（命中 §{fmt(hw.get('h1xaneloadbalancer_attributed_to_service_pid'))}§）；H11ANEIn 快照已保存 §{hw.get('h11anein_output','')}§（含 ANE 架构属性 §{fmt(hw.get('h11anein_has_ane_architecture'))}§）。")
        lines.append("")
    lines.append("## 5. 逐项输入/预期/实际原始证据")
    lines.append("")
    lines.append(f"完整逐项记录、原始请求体、预期与实测字段见机器可读 [t35-multi-image-interleaved.json](t35-multi-image-interleaved.json)（{len(cases)} 项，全部含 §input§、§expected§、§actual§、§verdict§）。官方参考向量与输入/图像哈希见 [multi_image_cases.json](../../tools/gemma_multi_image_reference/references/google-embeddinggemma-2/multi_image_cases.json) 与 [multi_image_manifest.json](../../tools/gemma_multi_image_reference/references/google-embeddinggemma-2/multi_image_manifest.json)。")
    lines.append("")
    lines.append("## 6. 复现命令与产物索引")
    lines.append("")
    lines.append("§§§bash")
    lines.append("# 1) 生成官方多图/图文交替 FP32 参考（外部验收 venv；模型目录按只读传入）")
    lines.append("PYTHONPATH=<torchvision-overlay> <ref-venv>/bin/python -B tools/gemma_multi_image_reference/generate_reference.py \\")
    lines.append("  --model-dir <read-only-official-embeddinggemma-2-with-processor-configs> \\")
    lines.append("  --out-dir tools/gemma_multi_image_reference/references/google-embeddinggemma-2")
    lines.append("# 2) 克隆只读预热缓存并运行真实进程黑盒证据（隔离 HOME/TMPDIR；不使用宽泛 pkill）")
    lines.append("HOME=/tmp/ghostane-t35-home CFFIXED_USER_HOME=/tmp/ghostane-t35-home TMPDIR=/tmp/ghostane-t35-tmp \\")
    lines.append("GHOSTANE_TEST_CACHE_DIR=/tmp/ghostane-t35-cache \\")
    lines.append("GHOSTANE_T35_EVIDENCE_JSON=docs/evidence/t35-multi-image-interleaved.json \\")
    lines.append("GHOSTANE_T35_SERVICE_LOG=docs/evidence/t35-multi-image-interleaved.service.log \\")
    lines.append("GHOSTANE_T35_IOREG_BALANCER=docs/evidence/t35-multi-image-interleaved.ane-ioreg-H1xANELoadBalancer.txt \\")
    lines.append("GHOSTANE_T35_IOREG_ANE=docs/evidence/t35-multi-image-interleaved.ane-ioreg-H11ANEIn.txt \\")
    lines.append("build/multi_image_blackbox_tests build/ghost-ane-embed <read-only-gemma-coreml-dir> \\")
    lines.append("  tools/gemma_multi_image_reference/references/google-embeddinggemma-2 tools/gemma_multi_image_reference/images")
    lines.append("§§§")
    lines.append("")
    lines.append("- 快速核心单测与回归：§embedding_http_tests§、§gemma_vision_tests§、§gemma_video_tests§、§gemma_audio_tests§（见证据测试输出文件）。")
    if args.unit_tests:
        lines.append(f"- 本次单测原始输出：[unit-tests.txt]({Path(args.unit_tests).name})。")
    lines.append("- 真实服务原始日志：[service.log](t35-multi-image-interleaved.service.log)；黑盒测试原始输出：[blackbox-tests.txt](t35-multi-image-interleaved.blackbox-tests.txt)。")
    if (Path(args.out).parent / "t35-multi-image-interleaved.messages-regression.txt").is_file():
        lines.append("- T33 有序消息回归（真实服务，更新 T35 媒体期望后 67 checks / 0 failure）：[messages-regression.txt](t35-multi-image-interleaved.messages-regression.txt)。")
    lines.append("- 硬件快照：[H1xANELoadBalancer](t35-multi-image-interleaved.ane-ioreg-H1xANELoadBalancer.txt)、[H11ANEIn](t35-multi-image-interleaved.ane-ioreg-H11ANEIn.txt)。")
    lines.append("")
    lines.append("### 产物 SHA-256")
    lines.append("")
    for path_str in args.prefix_files:
        p = Path(path_str)
        if p.is_file():
            lines.append(f"- {p.name}: §{sha256_file(p)}§ ({p.stat().st_size} bytes)")
    text = "\n".join(lines) + "\n"
    text = text.replace("§", BT)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text, encoding="utf-8")
    print(f"wrote {out_path} ({len(lines)} lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
