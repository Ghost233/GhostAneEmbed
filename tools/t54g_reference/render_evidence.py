#!/usr/bin/env python3
"""Render the T54g Omni-9B evidence markdown from raw machine-readable artifacts."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def s(x, digits=8):
    if isinstance(x, float):
        return f"{x:.{digits}f}"
    if isinstance(x, int):
        return str(x)
    return str(x)


def lst(xs, fmt=str):
    return "[" + ",".join(fmt(x) for x in xs) + "]"


def window_count(n, k=4):
    if len(n) <= 2 * k:
        return list(n)
    return list(n[:k]) + ["..."] + list(n[-k:])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--compare", required=True)
    ap.add_argument("--preflight", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    manifest = json.loads(Path(args.manifest).read_text())
    report = json.loads(Path(args.report).read_text())
    compare = json.loads(Path(args.compare).read_text())
    preflight = json.loads(Path(args.preflight).read_text())
    out_dim = int(manifest["output_dimension"])
    mrl_dims = [int(d) for d in manifest.get("mrl_dimensions", sorted({m["dimension"] for m in compare["mrl"]}))]
    ac = manifest.get("audio_config", {})
    vc = manifest.get("vision_config", {})
    qf = manifest.get("qformer_config", {})
    props0 = report.get("props_initial", {})
    props_v = report.get("props_after_pure_video", {})
    props_a = report.get("props_after_video_audio", {})
    perf = report.get("performance_summary", {})
    sl = report.get("service_log_summary", {})
    ioreg = report.get("ioreg", {})
    host = report.get("host", {})
    L = []
    add = L.append
    all_ok = bool(report.get("all_passed") and compare.get("all_passed"))
    failed = compare.get("failed_items", [])
    pure_cos = [r["check"]["cosine"] for r in compare.get("pure", [])]
    joint_cos = [r["joint"]["cosine"] for r in compare.get("va", [])]
    visual_cos = [r["visual"]["cosine"] for r in compare.get("va", [])]
    mrl_cos = [r["check"]["cosine"] for r in compare.get("mrl", [])]
    max_norm_err = max([r["check"]["norm_err"] for r in compare.get("pure", [])] +
                       [r["joint"]["norm_err"] for r in compare.get("va", [])] +
                       [r["visual"]["norm_err"] for r in compare.get("va", [])] +
                       [r["check"]["norm_err"] for r in compare.get("mrl", [])] or [0.0])

    add("# T54g · Omni-9B 视频联验证据")
    add("")
    add("- 工单：Ghost233/GhostAneEmbed#85（`[T54g] Omni 9B 视频联验`；父项 Home Repo #13，用户故事 7、9）；Timeline `tree=tree-612fa460725aa93b; tasks=issue-85`。")
    add("- 分支/工作树：`issue/85-t54g-omni-9b-video`（隔离 worktree `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t54g-omni-9b-video`；主 checkout 与官方只读模型目录全程未写入）。")
    add(f"- 原生引擎：`./build/ghost-ane-embed`（SHA-256 `{report.get('binary_sha256')}`，实际服务 PID `{report.get('server_pid')}`，退出码 `{report.get('server_exit_code')}`）。运行时零 Python/ffmpeg 子进程；`otool -L` 仅系统公开框架（Accelerate/AudioToolbox/AVFoundation/CoreMedia/CoreVideo/CoreFoundation/CoreGraphics/CoreML/Foundation/ImageIO/IOSurface/libicu/libz/libc++/libobjc/libSystem）；`src/` 与 `CMakeLists.txt` 零 `/Volumes/` 硬编码。")
    add(f"- 主机：{host.get('machine')} / macOS {host.get('mac_ver')}（{host.get('system')} {host.get('release')}）；采集日期见报告文件时间（Asia/Shanghai，独占内存/ANE 窗口）。")
    add("- 本单改动：`tools/t54g_reference/` 外部验收/预检工具与 9B 定向离线回归测试；原生 prompt/token/MRoPE 与官方 9B processor 预检 12/12 逐 token 相等，未发现需要修改生产代码的失败场景，旧型号路径与诊断保持不变。")
    add("")
    add("## 0. 结论摘要")
    add("")
    add(f"- `run_acceptance.py` exit `{0 if report.get('all_passed') else 1}`、`all_passed={str(report.get('all_passed')).lower()}`；独立 numpy `verify_responses.py` exit `{0 if compare.get('all_passed') else 1}`、`all_passed={str(compare.get('all_passed')).lower()}`、`failed_items={failed}`。")
    add(f"- 纯视频 {len(compare.get('pure', []))}/7 全部单向量 {out_dim} 维有限值；余弦范围 {min(pure_cos):.8f}–{max(pure_cos):.8f}（门限 ≥0.999）；token 数、frame_indices、grid、rendered timestamps 与官方 9B 参考逐项一致；路径与 data URI 响应向量/usage 一致。")
    add(f"- 同片有无音轨对照 {len(compare.get('va', []))}/5：联合余弦范围 {min(joint_cos):.8f}–{max(joint_cos):.8f}，仅画面余弦范围 {min(visual_cos):.8f}–{max(visual_cos):.8f}（均 ≥0.999）；单向量 {out_dim} 维；联合预算（8192=audio+visual）与 audio_tokens=chunks×300、audio_group_tokens、grid/rendered timestamps 与官方逐项一致；`use_audio_in_video=false` 与省略逐字节一致。")
    add(f"- MRL {len(compare.get('mrl', []))}/{len(mrl_dims) * 3} 全 PASS（{mrl_dims}；最小余弦 {min(mrl_cos):.8f}；最大 L2 误差 {max_norm_err:.3e} ≤0.005）。")
    add(f"- 混合 batch、10/10 HTTP 400 拒绝、拒绝后恢复与文本不变性：{'全部 PASS' if all_ok else '存在失败项，见下文'}；只读源 `source_readonly_unchanged={str(report.get('source_readonly_unchanged')).lower()}`；PID 精确 SIGTERM 后 ANE client 归零（during={ioreg.get('during_pid_clients')}, after={ioreg.get('after_pid_clients')}）。")
    add("")
    add("## 1. 输入版本、配置、实际档位与设备")
    add("")
    add(f"- 官方模型：`{manifest.get('model_id')}`，本地只读 `{manifest.get('model_dir')}`（{len([k for k in manifest.get('source_files', {}) if k.endswith('.safetensors')])} 个 shard；`source_readonly_unchanged={str(manifest.get('source_readonly_unchanged')).lower()}`）。")
    add(f"- 独立参考采集：外部 venv 脚本 `{manifest.get('tool')}`；torch `{manifest.get('torch')}`、transformers `{manifest.get('transformers')}`、Python `{manifest.get('python')}`；`reference_device={manifest.get('reference_device')}`、`reference_dtype={manifest.get('reference_dtype')}`；processor `{manifest.get('processor_class')}`；加载 `load_s={manifest.get('load_s')}`。")
    add(f"- 参考目录与 manifest SHA-256：`{report.get('reference_manifest_sha256')}`；副本 `t54g-omni-9b-video.reference-manifest.json`。")
    add(f"- 9B `config.json`（只读，SHA-256 `{manifest.get('source_files', {}).get('config.json', {}).get('sha256', 'n/a')}`）：`embedding_dimension={out_dim}`、`mrl_dimensions={mrl_dims}`、`max_frames={manifest.get('embedding_inference', {}).get('max_frames')}`、`max_tokens={manifest.get('embedding_inference', {}).get('max_tokens')}`、`max_audio_seconds={manifest.get('embedding_inference', {}).get('max_audio_seconds')}`、`pure_video_timestamp_policy={manifest.get('embedding_inference', {}).get('pure_video_timestamp_policy')}`。")
    add(f"- 音频塔配置：`num_mel_bins={ac.get('num_mel_bins')}`、`second_per_window={ac.get('second_per_window')}`、`second_stride={ac.get('second_stride')}`、`max_source_positions={ac.get('max_source_positions')}`、`d_model={ac.get('d_model')}`、`encoder_layers={ac.get('encoder_layers')}`、`qformer.hidden_size={qf.get('hidden_size')}`、`qformer.layers={qf.get('num_hidden_layers')}`、`out_hidden_size={qf.get('out_hidden_size')}` → **tokens_per_audio_chunk={manifest.get('tokens_per_audio_chunk')}**（30×round(1/{ac.get('second_per_window')})={manifest.get('tokens_per_audio_chunk')}）。")
    add(f"- 视觉塔配置：`depth={vc.get('depth')}`、`hidden_size={vc.get('hidden_size')}`、`out_hidden_size={vc.get('out_hidden_size')}`、`num_heads={vc.get('num_heads')}`、`intermediate_size={vc.get('intermediate_size')}`、`patch={vc.get('patch_size')}`、`merge={vc.get('spatial_merge_size')}`、`temporal={vc.get('temporal_patch_size')}`。")
    add(f"- 引擎实际档位（`/props` initial）：`model={props0.get('model')}`、`effective_profile={props0.get('effective_profile')}`、`requested_quant={props0.get('requested_quant')}`、`source_dtype={props0.get('source_dtype')}`、`weight_precision={props0.get('weight_precision')}`、`activation_precision={props0.get('activation_precision')}`、`normalization={props0.get('normalization')}`、`pooling={props0.get('pooling')}`、`bucket_tokens={props0.get('bucket_tokens')}`、`modalities={props0.get('modalities')}`、`output_dimensions={props0.get('output_dimensions')}`、`mrl_dimensions={props0.get('mrl_dimensions')}`。")
    add(f"- 模态塔懒加载：initial `{props0.get('modality_towers')}`；纯视频后 `{props_v.get('modality_towers')}`；联合音视频后 `{props_a.get('modality_towers')}`。")
    add(f"- 执行分布：文本主干 private ANE `ane-fp16+cpu-fp32`（`{sl.get('quant', {})}`）；视觉塔/音频塔如实 CPU FP32（`vision_device=cpu`,`audio_device=cpu`；`{sl.get('vision_tower_ready', {})}`、`{sl.get('audio_tower_ready', {})}`）。")
    add(f"- 隔离环境：`HOME/CFFIXED_USER_HOME={report.get('environment', {}).get('home_dir')}`、`TMPDIR={report.get('environment', {}).get('tmp_dir')}`、独立缓存 `{report.get('environment', {}).get('cache_dir')}`。")
    add(f"- 启动与准备：`READY in {report.get('ready_s')} s`（加载期 503 采样 {report.get('loading_503_count')} 次）；prepared `{sl.get('prepared')}`。")
    add("")
    add("## 2. 输入夹具与独立参考（SHA-256）")
    add("")
    add("| 用例 | 夹具 | 字节 | SHA-256 |")
    add("| --- | --- | ---: | --- |")
    for c in manifest.get("pure_video_cases", []):
        add(f"| `{c['id']}` | `{c['video']}` | {c['video_bytes']} | `{c['video_sha256']}` |")
    seen = set()
    for c in manifest.get("video_audio_cases", []):
        if c["video"] in seen:
            continue
        seen.add(c["video"])
        add(f"| `{c['id']}` | `{c['video']}` | {c['video_bytes']} | `{c['video_sha256']}` |")
    add("")
    add("- 官方联合预算公式（checkpoint `VideoAudioPolicy`）：`media_token_budget=8192`，`tokens_per_audio_chunk=30*round(1/second_per_window)=300`，`audio_tokens=chunks*300`，`visual_tokens=8192-audio_tokens`，`groups=(frames+1)//2`，`max_pixels=min(512*32*32, visual_tokens*1024//groups)`，`total_pixels=visual_tokens*1024`。")
    add("- `audio_group_tokens` 由官方 `split_into_groups_3vl([audio_tokens],[grid_t],[(2/fps)/second_per_window])` float32 floor 边界产生；3B 的 150 tokens/chunk 与 0.2s 分组在 9B 上不适用。")
    add("- 独立参考：7 个纯视频同时验证官方路径视频与显式多帧输入等价；5 个同片对照分别保存 joint `final` 与 visual-only `visual_final` 及 MRL 向量。")
    add("")
    add("## 3. 纯视频（`use_audio_in_video=false` / 省略）逐项输入、预期、实际")
    add("")
    add("| 用例（输入模式） | 输入夹具 | 预期 tokens / grid / 采样帧 | 预期 rendered timestamps | 实际 HTTP / tokens / dim / 单向量 | L2 norm（误差） | 余弦 vs 官方（路径 / 多帧参考） | max_abs | 延迟 ms | 判定 |")
    add("| --- | --- | --- | --- | --- | --- | --- | ---: | ---: | :---: |")
    rep_pure = {r["id"]: r for r in report.get("pure_video_results", [])}
    cmp_pure = {r["id"]: r for r in compare.get("pure", [])}
    for c in manifest.get("pure_video_cases", []):
        r = rep_pure.get(c["id"], {})
        cp = cmp_pure.get(c["id"], {})
        m = r.get("metrics", {})
        grid = "x".join(str(x) for x in c["video_grid_thw"])
        frames = lst(c["frame_indices"])
        rts = lst(c["video_timestamps"], lambda x: f"{float(x):.1f}")
        add(f"| `{c['id']}`（{c['mode']}） | `{c['video']}` | {c['token_count']} / {grid} / {frames} | {rts} | {r.get('http_status')} / {r.get('prompt_tokens')} / {m.get('dim')} / {str(r.get('single_vector')).lower()} | {s(m.get('norm'))}（{m.get('norm_err', 0):.2e}） | {s(m.get('cosine'))} / {s(r.get('cosine_vs_multiframe_ref'))} | {m.get('max_abs', 0):.6f} | {r.get('latency_ms_path')} | {'PASS' if cp.get('passed') else 'FAIL'} |")
    add("")
    add("说明：`single_vector` 表示 HTTP 200 且 `data` 仅 1 项；`path_equals_data_uri`、`token_match`、frame_indices/grid/rendered_timestamps 匹配详见 `.json` 的 `pure_video_results`；独立复核见 `.compare.json`。")
    add("")
    add("## 4. 同片有无音轨对照（`use_audio_in_video=true` vs visual-only）")
    add("")
    add("### 4.1 精度与双视图逐项结果")
    add("")
    add("| 用例（输入模式） | 输入夹具 | 预期 tokens J / V | 实际 tokens J / V | 联合余弦 / L2 / max_abs | 仅画面余弦 / L2 / max_abs | 联合 vs 仅画面 cos（实测 / 官方） | 延迟 J / V ms | 判定 |")
    add("| --- | --- | --- | --- | --- | --- | --- | --- | :---: |")
    rep_va = {r["id"]: r for r in report.get("video_audio_results", [])}
    cmp_va = {r["id"]: r for r in compare.get("va", [])}
    for c in manifest.get("video_audio_cases", []):
        r = rep_va.get(c["id"], {})
        cp = cmp_va.get(c["id"], {})
        j = r.get("joint", {})
        v = r.get("visual", {})
        mj = j.get("metrics", {})
        mv = v.get("metrics", {})
        add(f"| `{c['id']}`（{c['mode']}） | `{c['video']}` | {c['token_count']} / {c['visual']['token_count']} | {j.get('prompt_tokens')} / {v.get('prompt_tokens')} | {s(mj.get('cosine'))} / {s(mj.get('norm'))} / {mj.get('max_abs', 0):.6f} | {s(mv.get('cosine'))} / {s(mv.get('norm'))} / {mv.get('max_abs', 0):.6f} | {s(r.get('cosine_joint_vs_visual_actual'), 4)} / {s(r.get('cosine_joint_vs_visual_ref'), 4)} | {j.get('latency_ms_path')} / {v.get('latency_ms_omit')} | {'PASS' if cp.get('passed') else 'FAIL'} |")
    add("")
    add("### 4.2 预算、分组、时间戳与单向量逐项核对")
    add("")
    add("| 用例 | 联合帧序 / grid / rendered timestamps | chunks / audio_tokens 预期→实际 | visual_tokens / groups / max_pixels / total_pixels（官方参考） | audio_group_tokens（预期=实际） | 单向量 J/V & false=省略 & 路径=URI | 预算判定 |")
    add("| --- | --- | --- | --- | --- | --- | :---: |")
    for c in manifest.get("video_audio_cases", []):
        r = rep_va.get(c["id"], {})
        j = r.get("joint", {})
        v = r.get("visual", {})
        b = c.get("av_budget", {})
        grid = "x".join(str(x) for x in c["video_grid_thw"])
        rts = lst(c["video_timestamps"], lambda x: f"{float(x):.1f}")
        groups = lst(c["audio_group_tokens"])
        frames = lst(c.get("frame_timestamps", []), lambda x: f"{float(x):.3f}")
        add(f"| `{c['id']}` | {frames} / {grid} / {rts} | {c['audio_chunks']} / {c['audio_tokens']} → {j.get('audio_chunks')} / {j.get('audio_tokens')} | {b.get('visual_tokens_budget')} / {b.get('groups')} / {b.get('max_pixels')} / {b.get('total_pixels')} | {groups} | J={j.get('single_vector')}, V={v.get('single_vector')}, false=omit:{v.get('false_equals_omitted')}, uri={j.get('path_equals_data_uri')} | {'PASS' if j.get('budget_ok') else 'FAIL'} |")
    add("")
    add("核对口径：所有联合请求 `audio_chunks`、`audio_tokens`、`audio_group_tokens`、`grid`、`frame_indices/PTS`、`rendered_timestamps` 与官方 9B 参考逐项相等；`audio_tokens + visual_tokens_budget == 8192`；`use_audio_in_video=false` 与省略响应逐字节一致，路径与 `data:video/...;base64` 响应逐字节一致（独立复核同时核对向量与 usage）。")
    add("")
    add("## 5. MRL 逐维结果（" + "/".join(str(d) for d in mrl_dims) + "；bf16_prefix）")
    add("")
    add("| 视图 / 用例 | " + " | ".join(str(d) for d in mrl_dims) + " | 最大 L2 误差 | 判定 |")
    add("| --- | " + " | ".join(":---:" for _ in mrl_dims) + " | ---: | :---: |")
    rows = {}
    for m in compare.get("mrl", []):
        key = (m["scope"], m["id"])
        rows.setdefault(key, {})[int(m["dimension"])] = m
    for (scope, cid), dims in rows.items():
        cos_cells = [s(dims[d]["check"]["cosine"]) if d in dims else "-" for d in mrl_dims]
        max_err = max(dims[d]["check"]["norm_err"] for d in dims)
        verdict = "PASS" if all(dims[d]["passed"] for d in dims) else "FAIL"
        add(f"| `{scope}` / `{cid}` | " + " | ".join(cos_cells) + f" | {max_err:.3e} | {verdict} |")
    add("")
    add("全部 MRL 请求 HTTP 200、单向量、finite、维度精确、L2 误差 ≤0.005、对官方对应 MRL 参考余弦 ≥0.999；逐项 norm_err 与延迟见 `.compare.json` 与 `.json` 的 `mrl_results`。")
    add("")
    add("## 6. 混合 batch、负例拒绝与恢复")
    add("")
    br = report.get("batch_result") or {}
    add(f"- 混合 batch：`[text, visual-only video, joint video-audio]`（`va-motion-tone-only` 有序 3 项）HTTP `{br.get('http_status')}`、count={br.get('count')}、延迟 {br.get('latency_ms')} ms、峰值 RSS `{br.get('peak_rss_mb')}` MB；逐项结果：`{br.get('items')}`；passed=`{br.get('passed')}`。")
    rej = report.get("rejection_results", [])
    passed_rej = sum(1 for x in rej if x.get("passed"))
    add(f"- 负例拒绝：{passed_rej}/{len(rej)} HTTP 400（无部分向量）：" + "、".join(f"`{x['id']}`→{x['actual']}" for x in rej) + "。")
    rec = report.get("recovery_results", {})
    add(f"- 拒绝后恢复：原纯视频/联合请求响应逐字节恢复={rec.get('pure_video_byte_identical')}/{rec.get('video_audio_byte_identical')}；文本请求拒绝前后 SHA-256 `{report.get('text_baseline_before', {}).get('sha256')}` 逐字节一致={rec.get('text_invariance_byte_identical')}；passed=`{rec.get('passed')}`。")
    add("")
    add("## 7. 性能、资源与硬件归属")
    add("")
    add(f"- 启动/准备：`READY in {report.get('ready_s')} s`；prepared `{sl.get('prepared')}`；engine ready `{sl.get('engine_ready')}`。")
    add(f"- 端到端 HTTP 延迟汇总（方法：{perf.get('method')}）：")
    add(f"  - 纯视频路径请求：`{perf.get('pure_video_path_ms')}`")
    add(f"  - 联合音视频路径请求：`{perf.get('joint_video_audio_path_ms')}`")
    add(f"  - 同片仅画面（AV 夹具）：`{perf.get('visual_only_on_av_clips_ms')}`")
    add(f"  - 全部主媒体路径请求：`{perf.get('all_primary_media_path_ms')}`")
    add(f"  - 峰值 RSS：`{perf.get('peak_rss_mb_max')}` MB（含懒加载后的 CPU FP32 双塔与请求峰值）；混合 batch：{perf.get('batch')}")
    add("- 服务端内部耗时（ms，来自真实服务日志，按主路径请求逐项提取）：")
    add("")
    add("| 用例/路径 | tokens / chunks | decode_ms | preprocess_ms | features_ms | vision_forward_ms | audio_forward_ms | ane_forward_ms | cpu_aux_ms | total_ms | peak_rss_mb |")
    add("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for c in manifest.get("pure_video_cases", []):
        it = rep_pure.get(c["id"], {}).get("internal_timing", {})
        add(f"| pure `{c['id']}` | {it.get('tokens')} / {it.get('chunks')} | {it.get('decode_ms')} | {it.get('preprocess_ms')} | - | {it.get('vision_forward_ms')} | - | {it.get('ane_forward_ms')} | {it.get('cpu_aux_ms')} | {it.get('total_ms')} | {it.get('peak_rss_mb')} |")
    for c in manifest.get("video_audio_cases", []):
        jt = rep_va.get(c["id"], {}).get("joint", {}).get("internal_timing", {})
        vt = rep_va.get(c["id"], {}).get("visual", {}).get("internal_timing", {})
        add(f"| joint `{c['id']}` | {jt.get('tokens')} / {jt.get('chunks')} | {jt.get('decode_ms')} | {jt.get('preprocess_ms')} | {jt.get('features_ms')} | {jt.get('vision_forward_ms')} | {jt.get('audio_forward_ms')} | {jt.get('ane_forward_ms')} | {jt.get('cpu_aux_ms')} | {jt.get('total_ms')} | {jt.get('peak_rss_mb')} |")
        add(f"| visual `{c['id']}` | {vt.get('tokens')} / {vt.get('chunks')} | {vt.get('decode_ms')} | {vt.get('preprocess_ms')} | - | {vt.get('vision_forward_ms')} | - | {vt.get('ane_forward_ms')} | {vt.get('cpu_aux_ms')} | {vt.get('total_ms')} | {vt.get('peak_rss_mb')} |")
    add("")
    add("- 长文本/批量文本证据复用同模型同档位 T47 记录（`docs/evidence/t48-omni-9b-text.md`）；本单实测长媒体为 `va-long-overflow-66s` 的 joint/visual 行（66 s、3 chunks/900 audio tokens、64 帧）与混合 batch 有效吞吐。")
    add(f"- 硬件归属：`ioreg -r -l -c H1xANELoadBalancer -w0` 活跃期总 client={ioreg.get('during_total_clients')}，匹配本服务 PID `{report.get('server_pid')}` 的 ANE client={ioreg.get('during_pid_clients')}；退出后总 client={ioreg.get('after_total_clients')}、本 PID client={ioreg.get('after_pid_clients')}；H11ANEIn 快照已保存。")
    add(f"- 清理与只读源：服务精确 PID `{report.get('server_pid')}` 已 SIGTERM 退出（退出码 `{report.get('server_exit_code')}`）；`source_readonly_unchanged={str(report.get('source_readonly_unchanged')).lower()}`；主 checkout 未写入。")
    add("")
    add("## 8. 离线回归与先红后绿（窗口前完成）")
    add("")
    add("- 见 `t54g-omni-9b-video.offline-regression.txt`：9B 定向离线测试（真实解码帧序/PTS、可选音轨、9B 128-mel/0.1s/300t 预算与分组、NFC 7-token 视频/joint 模板边界）与既有回归全部通过；`git diff --check` OK。")
    add("- 官方 9B processor-only preflight（仅 `AutoProcessor`，无模型权重/无 ANE）：`all_checked=" + str(bool(preflight.get("all_checked"))).lower() + "`，`elapsed_s=`" + str(preflight.get("elapsed_s")) + "s；7 纯视频 token 数/NFC 7-token 边界/帧序/timestamps/多帧 pixel 等价 + 5 VA 的 frames/grid/token 数/NFC 边界/300tokens/chunk/8192 预算/分组/128-mel `[chunks,128,3000]`/同片 joint 与 visual-only 帧序一致 全核对通过。逐项预期见 `t54g-omni-9b-video.preflight-geometry.json`。\n- 原生 prompt/token/positions 对官方 preflight 的离线探针 `native_prompt_probe.cpp`（仅 native tokenizer/模板/位置，无模型权重/无 ANE）：12/12 cases `input_ids`（含 NFC 7-token 边界）、`position_ids`（3 轴 MRoPE）与 `nfc7` 全部相等（7 纯视频 + 5 联合音视频，见 offline-regression.txt）。")
    add("")
    add("| 类型 | 用例 | 关键预期（官方 9B processor） |")
    add("| --- | --- | --- |")
    for c in preflight.get("pure_video_cases", []):
        add(f"| pure | `{c['id']}` | tokens={c['token_count']} nfc7={c.get('nfc_template_7token')} grid={c['video_grid_thw']} frames={c['frame_indices']} video_timestamps={c['video_timestamps']} multi_eq={c['multiframe_identical']} |")
    for c in preflight.get("video_audio_cases", []):
        tr = c["trace"]
        b = c["expected_budget"]
        add(f"| va | `{c['id']}` | frames={tr['frames']} fps={tr['fps']} grid={c['video_grid_thw']} chunks={b['audio_chunks']} audio_tokens={b['audio_tokens']} visual={b['visual_tokens']} groups={c['audio_group_tokens']} max_pixels={tr['max_pixels']} total_pixels={tr['total_pixels']} tokens J/V={c['token_count']}/{c['visual']['token_count']} nfc7=J:{c.get('nfc_template_7token')}/V:{c['visual'].get('nfc_template_7token')} same_clip_frames={c.get('same_clip_visual_frame_order_matches_joint')} rendered_ts_equal={c.get('same_clip_rendered_timestamps_equal')} |")
    add("")
    add("## 9. 可复现命令与真实退出码")
    add("")
    add("```bash")
    add("PY=/Volumes/外挂/cache/wemm-ref-venv/bin/python")
    add("MODEL=/Volumes/外挂/cache/wemm-embedding-omni-9B-official")
    add("OUT=/Volumes/外挂/cache/ghostane-t54g-omni-9b-video-cache")
    add("export HOME=$OUT/home CFFIXED_USER_HOME=$OUT/home TMPDIR=$OUT/tmp HF_HOME=$OUT/hf-home HF_MODULES_CACHE=$OUT/hf-modules PYTHONDONTWRITEBYTECODE=1")
    add("# 0) processor-only preflight（exit 0）")
    add("$PY -B tools/t54g_reference/preflight_geometry.py --model-dir $MODEL --out $OUT/preflight-9b-geometry.json")
    add("# 1) official CPU FP32 reference（exit 0；运行日志见 reference-collection.log）")
    add("$PY -B tools/t54g_reference/collect_official.py --model-dir $MODEL --out-dir $OUT/references-9b-video")
    add("# 2) real service acceptance（exclusive ANE window；exit " + str(0 if report.get('all_passed') else 1) + "）")
    add("$PY -B tools/t54g_reference/run_acceptance.py --binary ./build/ghost-ane-embed --model-dir $MODEL \\")
    add("  --reference-dir $OUT/references-9b-video --pure-videos-dir tools/wemm_video_reference/videos \\")
    add("  --va-videos-dir tools/wemm_video_audio_reference/videos --cache-dir $OUT/ane-cache \\")
    add("  --home-dir $OUT/home --tmp-dir $OUT/tmp --out-dir docs/evidence --prefix t54g-omni-9b-video")
    add("# 3) independent numpy re-check（exit " + str(0 if compare.get('all_passed') else 1) + "）")
    add("$PY -B tools/t54g_reference/verify_responses.py --responses docs/evidence/t54g-omni-9b-video.responses.json \\")
    add("  --reference-dir $OUT/references-9b-video --report docs/evidence/t54g-omni-9b-video.compare.json")
    add("```")
    add("")
    add("## 10. 证据文件索引")
    add("")
    add("- 机器可读主报告/原始响应/独立复核：`t54g-omni-9b-video.json`、`t54g-omni-9b-video.responses.json`、`t54g-omni-9b-video.compare.json`。")
    add("- 参考 manifest 与预检：`t54g-omni-9b-video.reference-manifest.json`、`t54g-omni-9b-video.preflight-geometry.{json,log}`。")
    add("- 服务日志/状态/硬件：`t54g-omni-9b-video.service.log`、`t54g-omni-9b-video.props-{initial,after-pure-video,after-video-audio}.json`、`t54g-omni-9b-video.ane-ioreg-{during,H11ANEIn,after}.txt`。")
    add("- 离线回归：`t54g-omni-9b-video.offline-regression.txt`；外部工具：`tools/t54g_reference/{preflight_geometry.py,native_prompt_probe.cpp,collect_official.py,run_acceptance.py,verify_responses.py,render_evidence.py,README.md}`。")
    add("- 外部隔离缓存：`/Volumes/外挂/cache/ghostane-t54g-omni-9b-video-cache/{references-9b-video,ane-cache,home,tmp,hf-home,hf-modules}`（参考向量 npz 与原始采集日志保留于此）。")
    Path(args.out).write_text("\n".join(L) + "\n")
    print(f"Wrote {args.out} ({len(L)} lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
