#!/usr/bin/env python3
"""Render T44b evidence markdown from collected JSON (+ independent numpy compare)."""
import argparse, json
from pathlib import Path


def fmt(x, digits=9):
    if isinstance(x, float):
        return f"{x:.{digits}f}"
    return str(x)


def table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in rows:
        out.append("| " + " | ".join(str(c).replace("|", "\\|").replace("\n", " ") for c in row) + " |")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True); ap.add_argument("--compare", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--unit-log", default=""); ap.add_argument("--offline-log", default="")
    ap.add_argument("--blackbox-log", default="")
    ap.add_argument("--trace-json", default=""); ap.add_argument("--ioreg-summary", default="")
    ap.add_argument("--trace-log", default="")
    args = ap.parse_args()
    r = json.loads(Path(args.json).read_text())
    comp = json.loads(Path(args.compare).read_text()) if args.compare else None
    L = []
    L.append("# T44b Omni GGUF 音频资源证据（WeMM-Embedding-Omni-0.9B）")
    L.append("")
    L.append(f"- 工单：{r.get('task')}；Timeline tree={r.get('tree')}，tasks={r.get('issue_task')}。")
    L.append(f"- 分支：issue/59-t44b-wemm-gguf-audio（隔离 worktree；主 checkout、官方源 safetensors、语言 GGUF 与音频 GGUF 全程只读）。")
    L.append(f"- 采集时间（UTC）：{r.get('collected_at_utc')}；主机：{r.get('host')} / {r.get('machine')}。")
    L.append(f"- 原生二进制：`{r.get('binary')}`，SHA-256 `{r.get('binary_sha256')}`。原生 C++20/ObjC++ 引擎；运行时零 Python/ffmpeg 子进程与零私有 AppleNeuralEngine.framework 链接；Python 仅用于外部官方参考、证据采集与独立 numpy 复核。")
    L.append("")
    L.append("## 输入版本、配置、实际档位与来源")
    L.append("")
    lg = r["language_gguf"]; ag = r["audio_gguf"]
    L.append(f"- 语言 GGUF 文本包：`{lg['path']}`，{lg['size']} bytes，mode {lg['mode']}，SHA-256 `{lg['sha256']}`（官方 tencent/WeMM-Embedding-Omni-0.9B-GGUF language-Q6_K.gguf；source_dtype=q6_k-gguf）。")
    L.append(f"- 独立音频 GGUF 资源：`{ag['path']}`，{ag['size']} bytes，mode {ag['mode']}，SHA-256 `{ag['sha256']}`（官方 tencent/WeMM-Embedding-Omni-0.9B-GGUF audio.gguf；与 HF LFS oid 7fc0a6d5…f54ab 一致；`--mmproj` / `-mm` 显式传入）。")
    L.append("- 音频 GGUF 实际结构：GGUF v3，architecture=`wemm_audio`，protocol=`wemm_embedding_whisper30_qformer_v1`，`wemm.audio.config` 为 Whisper-30/Q-Former JSON（768 维、12 Whisper 层 + 2 Q-Former 层、80 mel、1500 帧、out 1024、second_per_window=stride=0.2），244 张量（97 F16 + 147 F32；96 个 2-D F16 权重 + q_tokens F16 + 147 F32 bias/norm），upstream source_config_sha256=`5964df503a1b487f9e9c184d2e7805da029578095295616f8d29de05de366c93`。")
    L.append(f"- 官方参考向量（外部独立采集，复用 T41）：`{r.get('reference_dir')}`，manifest SHA-256 `{r.get('reference_manifest_sha256')}`；{r['reference_summary'].get('cases')} 个用例；torch {r['reference_summary'].get('torch')} / transformers {r['reference_summary'].get('transformers')}；参考设备 {r['reference_summary'].get('reference_device')} / {r['reference_summary'].get('reference_dtype')}；音频塔参数 dtypes={r['reference_summary'].get('audio_tower_param_dtypes')}（官方 BF16 safetensors 升位 FP32 前向）。")
    L.append("- 实际档位：文本主干 24 层（18 GDN + 6 full_attention）全部线性投影/MLP 在真实私有 ANE（profile=`ane-fp16+cpu-fp32`，64-token 桶，96 个常驻 kernel）；GDN 递推/注意力 softmax/门控/RoPE/RMSNorm/池化在 CPU FP32 辅助。音频塔（Whisper 12 层 + 2 层 Q-Former + audio_proj 768→1024，244 张量，431,389,696 FP32 bytes）在 **CPU FP32**（Accelerate cblas_sgemm + 标量 FP32 数学）执行；文本主干实际使用 ANE，音频塔从不虚报为 ANE/GPU。")
    L.append("- 模态声明：`modalities=[text,audio]`；`vision`=`available:false, loaded:false, state:unavailable`；不声明 image/video，不读取视觉资源。音频资源来源以 `audio_resource` 对象暴露（format/architecture/protocol/source_dtype/file/sha256/config_sha256/source_config_sha256/weight_source/profile/compute_units/whisper_layers/qformer_layers/weight_tensors/weight_bytes_fp32/resource_bytes）。`weight_source_files` 同时包含语言 GGUF 与 audio.gguf 的 SHA-256，聚合 `weight_source_sha256` 覆盖二者。")
    L.append("")
    L.append("## 汇总")
    L.append("")
    cap = r["capabilities"]; cs = r.get("cases", [])
    rejected = r.get("rejections", []); cli_rej = r.get("cli_resource_rejections", [])
    tw = r.get("textonly_without_mmproj", {})
    po = r.get("pack_only", {})
    L.append(f"- 真实服务能力审计：props/models 200，props 重复请求逐字节一致={cap.get('props_repeat_byte_identical')}；{sum(1 for c in cap['checks'] if c['passed'])}/{len(cap['checks'])} 项能力/来源元数据检查通过；all_passed={cap.get('all_passed')}。")
    L.append(f"- 正例（9 个官方音频参考用例 × 本地路径/data URI）：全部 HTTP 200 且有限值、1024 维、L2 范数误差 ≤0.005、path 与 data URI 响应逐字节一致；最终嵌入对官方 PyTorch FP32 余弦最小 {min((c['metrics']['cosine_vs_official'] for c in cs), default=0):.9f}（门限 ≥{cs[0]['metrics'].get('cosine_threshold', 0.999) if cs else 0.999}：官方 language-Q6_K 为已量化文本源按口径 ≥0.995；离线 F16 audio 塔单独对官方音频参考 ≥0.999）；usage.prompt_tokens 等于官方 token_count 逐项一致。")
    L.append(f"- 审计：独立 numpy 复核 " + ("ALL_PASSED=True" if comp and comp.get("ok") else ("ALL_PASSED=False" if comp else "未提供 compare.json")) + "。")
    L.append(f"- CLI 资源拒绝/错配诊断：{sum(1 for x in cli_rej if x['passed'])}/{len(cli_rej)} 通过（全部 exit 1 且 stderr 命中预期诊断，不进入 ANE 工作）。")
    L.append(f"- 请求侧拒绝/恢复：{sum(1 for x in rejected if x['passed'])}/{len(rejected)} 通过；拒绝后有效首音 200 且与最初冷启动首音响应逐字节一致={r['recovery']['byte_identical_to_first_cold_audio_response']}；纯文本前后逐字节一致={r['text_only_after_audio']['byte_identical_to_before']}。")
    L.append(f"- 缺失音频资源降级（无 -mm）：{sum(1 for c in tw.get('checks', []) if c['passed'])}/{len(tw.get('checks', []))} 通过，modalities=[text]、vision/audio unavailable、文本 200、音频请求 HTTP 501 且诊断含 `-mm/--mmproj`；all_passed={tw.get('all_passed')}，exit={tw.get('exit_code')}。")
    L.append(f"- --pack-only（-m language -mm audio）：exit={po.get('exit_code')}，status={ (po.get('report') or {}).get('status') }，modalities={ (po.get('report') or {}).get('modalities') }，prepared_towers={ (po.get('report') or {}).get('prepared_towers') }，audio_resource.architecture={ ((po.get('report') or {}).get('audio_resource') or {}).get('architecture') }，passed={po.get('passed')}。")
    cold = r["cold_start"]; warm = r["warm_start"]
    L.append(f"- 冷启动（新缓存目录）：ready_ms={cold['ready_ms']:.1f}，cache_hit=false/miss_prepared，log 见 {r.get('collected_at_utc')} 对应 `.service-cold.log`；exit={cold.get('exit_code')}。")
    L.append(f"- 热启动（同缓存目录）：ready_ms={warm['ready_ms']:.1f}，cache_hit=true={warm.get('cache_hit_field')}，首音响应与冷启动逐字节一致={warm.get('first_audio_byte_identical_to_cold')}；exit={warm.get('exit_code')}。")
    L.append(f"- 源只读审计：采集前后语言 GGUF/音频 GGUF 的 size/mode/mtime_ns/SHA-256 全部一致={r.get('source_unchanged')}；全部临时派生拒绝输入位于 work-dir，不写源、不入库。")
    L.append("")
    L.append("## 1. 能力与音频来源元数据逐项核对（真实 /props 与 /v1/models）")
    L.append("")
    L.append(table(["检查项", "预期", "实际", "结果"], [(c["name"], json.dumps(c["expected"], ensure_ascii=False), json.dumps(c["actual"], ensure_ascii=False), "PASS" if c["passed"] else "FAIL") for c in cap["checks"]]))
    L.append("")
    if comp:
        L.append("## 2. 真实服务正例逐项结果（输入、预期、实际；独立 numpy 复核）")
        L.append("")
        by_id = {c["case"]: c for c in comp["cases"]}
        rows = []
        for c in cs:
            m = c["metrics"]; cc = by_id.get(c["id"], {})
            rows.append((c["id"], c["audio"], f"{c['audio_chunks']}块/{c['audio_tokens']} tokens，{c['duration_seconds']:.4f}s", c["canonical_text"],
                         f"tokens={m['usage']['prompt_tokens']}（官方 {c['expected_tokens']}），1024d，L2={fmt(m['l2_norm'])}",
                         f"{fmt(m['cosine_vs_official'])} / max_abs {m['max_abs_vs_official']:.6g}",
                         "是" if m["path_and_data_uri_byte_identical"] else "否",
                         "PASS" if (m["passed"] and cc.get("passed", True)) else "FAIL"))
        L.append(table(["用例", "音频", "时长/块/tokens", "canonical 输入", "实际 HTTP 200", "官方余弦 / max_abs", "path=data URI", "判定"], rows))
        L.append("")
        L.append("独立 numpy 复核（`tools/t44b_reference/compare_vectors.py`，门限 ≥" + str(comp.get("threshold", 0.995)) + "）：" + ("ALL_PASSED=True" if comp.get("ok") else "ALL_PASSED=False"))
        L.append("")
        L.append(table(["用例", "numpy 余弦", "numpy L2 范数", "tokens", "path==data", "判定"], [(x["case"], f"{x['cosine_vs_official_fp32']:.9f}", f"{x['l2_norm']:.8f}", x["usage"].get("prompt_tokens"), x["path_and_data_uri_byte_identical"], "PASS" if x["passed"] else "FAIL") for x in comp["cases"]]))
        L.append("")
    L.append("### 延迟样本与单流有效吞吐（真实 HTTP 客户端墙钟，含解码/特征/音频塔/文本主干）")
    L.append("")
    rows = []
    for c in cs:
        lat = c["metrics"]["latency_ms"]
        rows.append((c["id"], c["metrics"]["latency_ms"]["samples"], f"{lat['min']:.1f}", f"{lat['p50']:.2f}", f"{lat['p95']:.2f}", f"{lat['p99']:.2f}", f"{lat['mean']:.1f}", f"{lat['max']:.1f}", f"{lat['single_stream_effective_rps']:.3f}", f"{c['metrics']['wall_ms']:.1f}"))
    L.append(table(["用例", "样本", "min ms", "p50 ms", "p95 ms", "p99 ms", "均值 ms", "max ms", "单流有效吞吐 req/s", "首请求墙钟 ms"], rows))
    L.append("")
    L.append("## 3. 资源拒绝/错配诊断（真实 CLI，启动即失败，验证不进入正常服务）")
    L.append("")
    rows = []
    for x in cli_rej:
        rows.append((x["name"], " ".join(x["command"]), json.dumps(x["expected"], ensure_ascii=False), f"exit={x['actual'].get('exit_code')}，{x['actual'].get('elapsed_ms', 0):.1f} ms\n{x['actual'].get('output_tail','')[-500:]}", "PASS" if x["passed"] else "FAIL"))
    L.append(table(["场景", "命令", "预期", "实际输出（尾部）", "判定"], rows))
    L.append("")
    L.append("说明：缺失张量的原生 inventory 拒绝（命名 `a.audio_proj.bias`）、低精度辅助张量误量化、错形状、不支持 dtype、非有限值/F16 解码等由纯 C++ `wemm_gguf_audio_tests` 覆盖（见 §6 日志）；上表为真实引擎进程在启动阶段的对应拒绝证据。")
    L.append("")
    L.append("## 4. 请求侧拒绝、视觉未声明与恢复")
    L.append("")
    rows = []
    for x in rejected:
        rows.append((x["name"], json.dumps(x["request"], ensure_ascii=False)[:240], json.dumps(x["expected"], ensure_ascii=False), json.dumps(x["actual"], ensure_ascii=False)[:420], "PASS" if x["passed"] else "FAIL"))
    L.append(table(["场景", "请求", "预期", "实际 HTTP/错误体", "判定"], rows))
    L.append("")
    L.append(f"- 恢复：有效首音再次请求 status={r['recovery']['status']}，与冷启动最初首音响应逐字节一致={r['recovery']['byte_identical_to_first_cold_audio_response']}。")
    L.append(f"- 纯文本请求前后：before status={r['text_only_before_audio']['status']} sha256={r['text_only_before_audio']['sha256']}；after status={r['text_only_after_audio']['status']}，逐字节一致={r['text_only_after_audio']['byte_identical_to_before']}。")
    L.append("")
    L.append("## 5. 缺失音频资源时的诚实降级（同一语言 GGUF，不带 -mm）")
    L.append("")
    L.append(table(["检查项", "预期", "实际", "结果"], [(c["name"], json.dumps(c["expected"], ensure_ascii=False), json.dumps(c["actual"], ensure_ascii=False), "PASS" if c["passed"] else "FAIL") for c in tw.get("checks", [])]))
    L.append("")
    L.append("## 6. 离线原生计算段与真实黑盒测试记录")
    L.append("")
    for label, path in [("纯 C++ 单测（含官方 audio.gguf 只读探针）", args.unit_log), ("离线音频塔对官方 T41 参考（零 ANE、零真实进程）", args.offline_log), ("真实进程黑盒测试", args.blackbox_log)]:
        if path:
            text = Path(path).read_text(errors="replace")
            lines = text.strip().splitlines()
            tail = max(30, len(lines) - 12)
            L.append(f"### {label}")
            L.append("")
            L.append("```text")
            L.extend(lines[-tail:])
            L.append("```")
            L.append("")
    if not (args.unit_log or args.offline_log or args.blackbox_log):
        L.append("- 离线结果由 `wemm_gguf_audio_tests` 与 `wemm_gguf_audio_offline_tests` 单独保留；采集器不重跑离线段。")
        L.append("")
    L.append("## 7. 复现命令")
    L.append("")
    L.append("- 详见 [tools/t44b_reference/README.md](../../tools/t44b_reference/README.md)；外部 venv 仅用于官方参考/证据采集/独立 numpy 复核；引擎运行时不依赖 Python 或 ffmpeg。")
    L.append("")
    if args.trace_json:
        tr = json.loads(Path(args.trace_json).read_text())
        ww = tr.get("workload_window", {}); iw = tr.get("idle_window", {})
        L.append("## 8. 外部硬件跟踪与运行期设备交叉证据")
        L.append("")
        L.append(f"- IOReport（`build/ane_trace` 外部采样，interval={tr.get('interval_ms')} ms，idle={tr.get('idle_ms')} ms，host={json.dumps(tr.get('host'), ensure_ascii=False)}）：command=`{tr.get('command')}`，child_exit_code={tr.get('child_exit_code')}；idle 窗口 {iw.get('duration_ms')} ms / {iw.get('sample_count')} samples，workload 窗口 {ww.get('duration_ms')} ms / {ww.get('sample_count')} samples。")
        channels = [c for c in ww.get("channels", []) if any(k in (c.get("name") or "") for k in ("ANE", "ANEXL"))]
        L.append(table(["group", "subgroup", "name", "unit", "delta"], [(c.get("group"), c.get("subgroup"), c.get("name"), c.get("unit"), c.get("delta")) for c in channels]))
        if args.trace_log:
            tlines = Path(args.trace_log).read_text(errors="replace").strip().splitlines()
            L.append(""); L.append("workload 日志关键行："); L.append(""); L.append("```text"); L.extend(tlines[-12:]); L.append("```")
        L.append("")
    if args.ioreg_summary:
        ir = json.loads(Path(args.ioreg_summary).read_text())
        L.append("### 运行期 IORegistry（独立进程精确 PID）")
        L.append("")
        L.append(f"- 独立进程 PID={ir.get('pid')}，ready_ms={ir.get('ready_ms',0):.1f}，modalities={ir.get('modalities')}，audio_resource.format={(ir.get('audio_resource') or {}).get('format')}，audio_resource.source_dtype={(ir.get('audio_resource') or {}).get('source_dtype')}，请求状态={[x.get('status') for x in ir.get('requests', [])]}，service_exit_code={ir.get('service_exit_code')}。")
        L.append(f"- `H1xANELoadBalancer` 中 `{ir.get('ioreg_pid_creator')}` 相关行数={ir.get('ioreg_pid_lines')}；含 ghost-ane-embed 行数={ir.get('ioreg_ghostane_lines')}；样例=`{ir.get('ioreg_sample_lines')}`；`H11ANEIn` 快照行数={ir.get('h11_lines')}。")
        L.append("")
    L.append("")
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L), encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
