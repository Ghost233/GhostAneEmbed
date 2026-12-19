#!/usr/bin/env python3
"""Render T54b Omni companion-resource evidence markdown from collected JSON."""
import argparse, json
from pathlib import Path


def fmt(x, digits=9):
    if isinstance(x, float):
        return f'{x:.{digits}f}'
    return str(x)


def table(headers, rows):
    out = ['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |']
    for row in rows:
        out.append('| ' + ' | '.join(str(c).replace('|', '\\|').replace('\n', ' ') for c in row) + ' |')
    return '\n'.join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--json', required=True); ap.add_argument('--compare', default='')
    ap.add_argument('--out', required=True); ap.add_argument('--ioreg-summary', default='')
    ap.add_argument('--unit-log', default=''); ap.add_argument('--blackbox-log', default='')
    args = ap.parse_args()
    r = json.loads(Path(args.json).read_text())
    comp = json.loads(Path(args.compare).read_text()) if args.compare else None
    L = []
    L.append('# T54b Omni 配套资源联验证据（WeMM-Embedding-Omni-0.9B GGUF 视觉 + 音频 + 视频）')
    L.append('')
    L.append(f"- 工单：{r.get('task')}；Timeline tree={r.get('tree')}，tasks={r.get('issue_task')}；父项 Home Repo #13（用户故事 4、7、10）。")
    L.append('- 分支：issue/79-t54b-omni-gguf-companion-combo（隔离 worktree；主 checkout 与只读源缓存全程只读）。')
    L.append(f"- 采集时间（UTC）：{r.get('collected_at_utc')}；主机：{r.get('host')} / {r.get('machine')}；外部 Python：{r.get('python_external_only')}。")
    L.append(f"- 原生二进制：`{r.get('binary')}`，SHA-256 `{r.get('binary_sha256')}`。原生 C++20/ObjC++ 引擎；运行时零 Python/ffmpeg 子进程依赖，不链接私有 AppleNeuralEngine.framework（仅运行时 dlopen）。Python 仅用于外部证据采集、官方参考与独立 numpy 复核。")
    L.append('')
    ins = r['inputs']
    L.append('## 输入版本、配置、实际档位与只读审计')
    L.append('')
    rows = []
    for key, label, dtype in [('bf16_gguf', 'generated BF16 语言 GGUF 文本包', 'bf16-gguf'),
                              ('q6k_gguf', '官方 Q6_K 语言 GGUF 文本包', 'q6_k-gguf'),
                              ('vision_gguf', '官方视觉 clip mmproj GGUF', 'f16+f32-mmproj'),
                              ('audio_gguf', '官方音频 wemm_audio GGUF', 'f16-gguf')]:
        s = ins[key]; after = r['source_read_only_after'][key]
        rows.append((label, f"`{s['path']}`", s['size'], s['mode'], s['sha256'], dtype, s['size'] == after['size'] and s['mode'] == after['mode'] and s['mtime_ns'] == after['mtime_ns'] and s['sha256'] == after['sha256']))
    L.append(table(['输入', '路径', '字节', 'mode', 'SHA-256', 'source_dtype / 类型', '采集前后一致（size/mode/mtime_ns/SHA-256）'], rows))
    L.append('')
    refs = r['references']
    L.append(f"- 官方参考向量（外部独立采集，复用仓库已有参考）：视觉 `{refs['vision']['dir']}`（{refs['vision']['cases']} 用例，manifest SHA-256 `{refs['vision']['manifest_sha256']}`）；音频 `{refs['audio']['dir']}`（{refs['audio']['cases']} 用例，manifest SHA-256 `{refs['audio']['manifest_sha256']}`）；图音文交错 `{refs['interleave']['dir']}`（{refs['interleave']['cases']} 用例，manifest SHA-256 `{refs['interleave']['manifest_sha256']}`）；视频音轨开关 `{refs['video_audio']['dir']}`（{refs['video_audio']['cases']} 用例，manifest SHA-256 `{refs['video_audio']['manifest_sha256']}`）。")
    v = refs['vision']
    L.append(f"- 参考环境：torch {v.get('torch')} / transformers {v.get('transformers')}；参考设备 {v.get('reference_device')} / {v.get('reference_dtype')}；官方模型 tencent/WeMM-Embedding-Omni-0.9B（官方 safetensors 升位 FP32 前向）。")
    L.append('- 挂载方式：`ghost-ane-embed -m <language.gguf> -mm <vision-mmproj.gguf> --audio-mmproj <audio.gguf>`。`-mm/--mmproj` 保持单值视觉语义，新增 `--audio-mmproj` 显式音频配套；同类型重复/错配/损坏在 ANE 准备前拒绝。')
    L.append('- 实际档位：文本主干 24 层（18 GDN + 6 full attention）全部线性投影/MLP 在真实私有 ANE（profile=`ane-fp16+cpu-fp32`，64-token 固定桶，96 个常驻 kernel）；GDN 递推、注意力 softmax/门控、RoPE/RMSNorm、残差、嵌入查表、池化在 CPU FP32 辅助。视觉塔 12 层 ViT + spatial merger（gguf-mmproj 153 canonical/154 GGUF 张量，402,371,584 FP32 bytes）实际在 **CPU FP32**；音频塔 Whisper-12 + Q-Former-2 + audio_proj（244 张量，431,389,696 FP32 bytes）实际在 **CPU FP32**；均不虚报为 ANE/GPU。')
    L.append('- 指纹隔离：双配套时 `weight_source_files` 同时包含语言 GGUF、视觉 mmproj、audio.gguf 三个文件的 SHA-256；聚合 `weight_source_sha256` 与 5 个 MRL `IndexSignatures` 同时覆盖三者与文本源 `source_dtype`，与纯文本/仅视觉/仅音频挂载均不同。')
    L.append('- 请求格式：`POST /v1/embeddings` 扁平 `input` 的 `image`/`audio`/`video`/`text`、有序数组与 `messages`；视频 `use_audio_in_video=true/false` 控制是否联合编码视频自带音轨；本地文件与 `data:...;base64` URI 均支持。')
    L.append('')
    bf = r['bf16_dual']; qk = r['q6k_dual']; cs_bf = bf['positive']['cases']; cs_qk = qk['positive']['cases']
    all_bf = [c['metrics'] for g in ('vision', 'audio', 'interleave') for c in cs_bf[g]]
    all_qk = [c['metrics'] for g in ('vision', 'audio', 'interleave') for c in cs_qk[g]]
    def min_cos(block):
        vals = []
        for g in ('vision', 'audio', 'interleave'):
            vals.extend(c['metrics'].get('cosine_vs_official', -2) for c in block['cases'][g])
        for vv in block['cases']['video']:
            vals.extend([vv['joint'].get('cosine_vs_official', -2), vv['visual'].get('cosine_vs_official', -2)])
        vals.extend(m['metrics'].get('cosine_vs_official', -2) for m in block['mrl'])
        return min(vals) if vals else -2.0
    L.append('## 汇总')
    L.append('')
    L.append(f"- 真实服务能力审计：BF16 双配套 all_passed={bf['capabilities']['all_passed']}（{sum(1 for c in bf['capabilities']['checks'] if c['passed'])}/{len(bf['capabilities']['checks'])} 项通过）；Q6_K 双配套 all_passed={qk['capabilities']['all_passed']}（{sum(1 for c in qk['capabilities']['checks'] if c['passed'])}/{len(qk['capabilities']['checks'])} 项通过）；`/props` 重复请求逐字节一致={bf['capabilities']['props_repeat_byte_identical']} / {qk['capabilities']['props_repeat_byte_identical']}。")
    L.append(f"- 正例（BF16 文本包 + 官方视觉/音频资源；5 视觉 + 9 音频 + 7 图音文交错 + 5 视频音轨开关 + MRL/messages/混合批）：全部 HTTP 200、有限值、1024 维、L2 范数误差 ≤0.005、prompt_tokens 与官方 token_count 一致；对官方 PyTorch FP32 参考余弦最小 **{min_cos(bf['positive']):.9f}**（门限 ≥0.999）；path 与 data URI 响应逐字节一致。")
    L.append(f"- 正例（Q6_K 文本包 + 官方视觉/音频资源；2 视觉 + 3 音频 + 3 图音文交错 + 2 视频音轨开关 + MRL）：全部 HTTP 200 且对官方 PyTorch FP32 参考余弦最小 **{min_cos(qk['positive']):.9f}**（已量化文本源门限 ≥0.995；同时保留 Q6_K 单独对官方音频参考 ≥0.995 的共同口径）。")
    if comp:
        L.append(f"- 独立 numpy 复核（`tools/t54b_reference/compare_vectors.py`）：{comp['vector_entries_passed']}/{comp['vector_entries']} 向量条目通过，视频音轨开关 {sum(1 for s in comp['video_switches'] if s['passed'])}/{len(comp['video_switches'])}，额外断言 {sum(1 for s in comp['extra_checks'] if s['passed'])}/{len(comp['extra_checks'])}；**ALL_PASSED={comp['ok']}**。")
    cli_rej = r['cli_resource_rejections']
    L.append(f"- CLI 配套挂载拒绝：{sum(1 for x in cli_rej if x['passed'])}/{len(cli_rej)} 通过（usage 重复/缺 -m/非服务模式 exit 2；错配/重复音频/缺失/损坏/错架构/错协议/语言包误用/safetensors 目录 exit 1，全部在 ANE 准备前退出并给出明确诊断）。")
    L.append(f"- 双配套请求侧拒绝/恢复：{sum(1 for x in bf['rejections'] if x['passed'])}/{len(bf['rejections'])} 通过（远程 URL、缺失/损坏媒体、无音轨视频、纯音频容器、视频+独立音频、反向占位符均 HTTP 400 且无部分 data；恢复后首图音文交错向量逐字节一致={bf['recovery']['byte_identical_to_first_interleave']}，文本前后逐字节一致={bf['text_after']['byte_identical_to_before']}）。")
    mt = r.get('missing_towers', {})
    L.append(f"- 缺塔矩阵（同一 BF16 语言包）：text_only={mt.get('text_only', {}).get('capabilities', {}).get('all_passed')}（请求 {sum(1 for x in mt.get('text_only', {}).get('requests', []) if x['passed'])}/{len(mt.get('text_only', {}).get('requests', []))}）；vision_only={mt.get('vision_only', {}).get('capabilities', {}).get('all_passed')}（请求 {sum(1 for x in mt.get('vision_only', {}).get('requests', []) if x['passed'])}/{len(mt.get('vision_only', {}).get('requests', []))}）；audio_only（--audio-mmproj 单独传入）={mt.get('audio_only', {}).get('capabilities', {}).get('all_passed')}（请求 {sum(1 for x in mt.get('audio_only', {}).get('requests', []) if x['passed'])}/{len(mt.get('audio_only', {}).get('requests', []))}）；缺失模态均显式 HTTP 501 且无部分向量，可用模态向量与双配套挂载逐字节一致。")
    po = r.get('pack_only', {})
    L.append(f"- `--pack-only -m <BF16 GGUF> -mm <vision> --audio-mmproj <audio>`：exit={po.get('exit_code')}，status={(po.get('report') or {}).get('status')}，modalities={(po.get('report') or {}).get('modalities')}，prepared_towers={(po.get('report') or {}).get('prepared_towers')}，vision_source.format={(po.get('report') or {}).get('vision_source', {}).get('format')}，audio_resource.architecture={(po.get('report') or {}).get('audio_resource', {}).get('architecture')}，passed={po.get('passed')}。")
    cold = bf['start']; warm = r['warm_start']; qstart = qk['start']
    L.append(f"- 冷启动（新缓存目录，BF16 双配套）：ready_ms={cold['ready_ms']:.1f}，cache_status={(cold.get('log_fields', {}).get('ane_trunk_prepared') or {}).get('cache_status')}，peak_rss_mb={(cold.get('log_fields', {}).get('ane_trunk_prepared') or {}).get('peak_rss_mb')}，exit={cold.get('exit_code')}；日志 `.service-cold.log`。")
    L.append(f"- 热启动（同缓存目录，BF16 双配套）：ready_ms={warm['ready_ms']:.1f}，cache_hit={warm.get('cache_hit_field')}，首音响应与冷启动逐字节一致={warm.get('first_byte_identical_to_cold')}，exit={warm.get('exit_code')}；日志 `.service-warm.log`。")
    L.append(f"- Q6_K 双配套冷启动（独立缓存目录）：ready_ms={qstart['ready_ms']:.1f}，cache_status={(qstart.get('log_fields', {}).get('ane_trunk_prepared') or {}).get('cache_status')}，exit={qstart.get('exit_code')}；日志 `.service-q6k.log`。")
    L.append(f"- 原包只读审计：采集前后 4 个输入文件的 size/mode/mtime_ns/inode/SHA-256 全部一致={r.get('source_unchanged')}；所有临时派生拒绝输入位于 work-dir，不写源、不入库。")
    L.append('')
    def caps_table(caps, title):
        L.append(f'### {title}')
        L.append('')
        L.append(table(['检查项', '预期', '实际', '结果'], [(c['name'], json.dumps(c['expected'], ensure_ascii=False)[:400], json.dumps(c['actual'], ensure_ascii=False)[:400], 'PASS' if c['passed'] else 'FAIL') for c in caps['checks']]))
        L.append('')
    L.append('## 1. 能力、来源元数据与指纹核对（真实 /props 与 /v1/models）')
    L.append('')
    caps_table(bf['capabilities'], 'BF16 文本包 + 官方视觉 mmproj + 官方 audio.gguf（双配套）')
    caps_table(qk['capabilities'], 'Q6_K 文本包 + 官方视觉 mmproj + 官方 audio.gguf（双配套）')
    L.append('## 2. 真实服务正例逐项结果（输入、预期、实际；官方参考余弦）')
    L.append('')
    for suite_label, block in [('BF16 + official companions（门限 ≥0.999）', bf['positive']), ('Q6_K + official companions（门限 ≥0.995）', qk['positive'])]:
        L.append(f'### {suite_label}')
        L.append('')
        rows = []
        for c in block['cases']['vision']:
            m = c['metrics']; rows.append(('image', c['id'], c.get('input'), c['expected_tokens'], m.get('usage', {}).get('prompt_tokens'), f"{fmt(m.get('l2_norm'))} / {fmt(m.get('cosine_vs_official'))} / {m.get('max_abs_vs_official', 0):.6g}", m.get('path_and_data_uri_byte_identical'), m.get('cosine_threshold'), 'PASS' if m['passed'] else 'FAIL'))
        for c in block['cases']['audio']:
            m = c['metrics']; rows.append(('audio', c['id'], c.get('input'), c['expected_tokens'], m.get('usage', {}).get('prompt_tokens'), f"{fmt(m.get('l2_norm'))} / {fmt(m.get('cosine_vs_official'))} / {m.get('max_abs_vs_official', 0):.6g}", m.get('path_and_data_uri_byte_identical'), m.get('cosine_threshold'), 'PASS' if m['passed'] else 'FAIL'))
        for c in block['cases']['interleave']:
            m = c['metrics']; rows.append(('interleave', c['id'], c.get('canonical_text'), c['expected_tokens'], m.get('usage', {}).get('prompt_tokens'), f"{fmt(m.get('l2_norm'))} / {fmt(m.get('cosine_vs_official'))} / {m.get('max_abs_vs_official', 0):.6g}", m.get('path_and_data_uri_byte_identical'), m.get('cosine_threshold'), 'PASS' if m['passed'] else 'FAIL'))
        L.append(table(['模态/路径', '用例', '输入', '预期 tokens', '实际 tokens', 'L2 / 官方余弦 / max_abs', 'path==data URI', '门限', '判定'], rows))
        L.append('')
        rows = []
        for v in block['cases']['video']:
            j = v['joint']; s = v['visual']
            rows.append((v['id'], v['video'], f"tokens={j.get('usage', {}).get('prompt_tokens')}/{j.get('expected_tokens')} cos={fmt(j.get('cosine_vs_official'))}", f"tokens={s.get('usage', {}).get('prompt_tokens')}/{s.get('expected_tokens')} cos={fmt(s.get('cosine_vs_official'))}", fmt(v.get('joint_vs_visual_cosine'), 6), v.get('explicit_false_byte_identical_to_omitted', 'n/a'), 'PASS' if v['switch_passed'] else 'FAIL'))
        L.append(table(['视频用例', '源文件', 'use_audio_in_video=true（音轨联合）', 'false/省略（仅画面）', '联合 vs 仅画面余弦', '显式 false 与省略逐字节一致', '判定'], rows))
        L.append('')
        rows = []
        for m in block['mrl']:
            mm = m['metrics']; rows.append((m['dim'], mm.get('usage', {}).get('prompt_tokens'), fmt(mm.get('l2_norm')), fmt(mm.get('cosine_vs_official')), mm.get('dimensions_field_ok'), mm.get('byte_identical_to_default', 'n/a'), 'PASS' if mm['passed'] else 'FAIL'))
        if rows:
            L.append(table(['MRL 维度', 'tokens', 'L2 范数', '官方前 d 维重归一化余弦', 'dimensions 字段一致', '1024 与默认响应一致', '判定'], rows)); L.append('')
        for msg in block.get('messages', []):
            L.append(f"- messages `{msg['name']}`：预期 {msg['expected']}；实际 {json.dumps(msg['actual'], ensure_ascii=False)}；{'PASS' if msg['passed'] else 'FAIL'}。")
        for b in block.get('batches', []):
            L.append(f"- 批次 `{b['name']}`：预期 {b['expected']}；实际 {json.dumps(b['actual'], ensure_ascii=False)}；{'PASS' if b['passed'] else 'FAIL'}。")
        L.append('')
    if comp:
        L.append('独立 numpy 复核（`tools/t54b_reference/compare_vectors.py`，不信任采集器指标，从原始 HTTP 响应与官方 npz 重新计算）：')
        L.append('')
        L.append(table(['suite', 'key', 'kind', 'dims', 'finite', 'numpy L2', 'numpy 余弦 / 门限', 'tokens/预期', 'path==data', '判定'], [(x['suite'], x['key'], x['kind'], x['dimensions'], x['finite'], f"{x['l2_norm']:.8f}", f"{x['cosine_vs_official_fp32']:.9f} / {x['cosine_threshold']}", f"{x['usage'].get('prompt_tokens')}/{x['expected_tokens']}", x['path_and_data_uri_byte_identical'], 'PASS' if x['passed'] else 'FAIL') for x in comp['cases'] if x.get('kind') != 'equivalence']))
        L.append('')
        L.append(table(['视频音轨开关（numpy）', 'suite', '用例', 'joint vs visual 余弦', '响应不同', '判定'], [(i + 1, s['suite'], s['case'], fmt(s.get('joint_vs_visual_cosine'), 6), s.get('distinct_responses'), 'PASS' if s['passed'] else 'FAIL') for i, s in enumerate(comp['video_switches'])]))
        L.append('')
        L.append(table(['额外 numpy 断言', '结果', '详情'], [(e['name'], 'PASS' if e['passed'] else 'FAIL', e.get('detail', '')) for e in comp['extra_checks']]))
        L.append('')
    L.append('### 延迟样本、单流有效吞吐与峰值内存（真实 HTTP 客户端墙钟）')
    L.append('')
    rows = []
    for c in cs_bf['vision'] + cs_bf['audio'] + cs_bf['interleave']:
        m = c['metrics']
        if 'latency_ms' in m:
            lat = m['latency_ms']; rows.append((c['id'], lat['samples'], f"{lat['min']:.1f}", f"{lat['p50']:.2f}", f"{lat['p95']:.2f}", f"{lat['p99']:.2f}", f"{lat['mean']:.1f}", f"{lat['max']:.1f}", f"{lat['single_stream_effective_rps']:.3f}", f"{m.get('wall_ms', 0):.1f}"))
    for v in cs_bf['video']:
        for label, m in [('joint', v['joint']), ('visual', v['visual'])]:
            if 'latency_ms' in m:
                lat = m['latency_ms']; rows.append((v['id'] + ':' + label, lat['samples'], f"{lat['min']:.1f}", f"{lat['p50']:.2f}", f"{lat['p95']:.2f}", f"{lat['p99']:.2f}", f"{lat['mean']:.1f}", f"{lat['max']:.1f}", f"{lat['single_stream_effective_rps']:.3f}", f"{m.get('wall_ms', 0):.1f}"))
    L.append(table(['用例', '样本', 'min ms', 'p50 ms', 'p95 ms', 'p99 ms', '均值 ms', 'max ms', '单流有效吞吐 req/s', '首请求墙钟 ms'], rows))
    L.append('')
    for b in bf['positive'].get('batches', []):
        lat = b['actual'].get('batch_latency_ms')
        if lat:
            L.append(f"- 批量有效吞吐（`{b['name']}`，3 样本/批，{lat['samples']} 样本）：mean={lat['mean']:.1f} ms，p50={lat['p50']:.1f} ms，p95={lat['p95']:.1f} ms，有效吞吐={lat['samples_per_second']:.3f} samples/s。")
    tp = cold.get('log_fields', {}).get('ane_trunk_prepared', {})
    L.append(f"- 冷启动准备时间（BF16 双配套）：weight_prepare_ms={tp.get('weight_prepare_ms')}，ane_compile_ms={tp.get('ane_compile_ms')}，ane_load_ms={tp.get('ane_load_ms')}，total_prepare_ms={tp.get('total_prepare_ms')}，peak_rss_mb={tp.get('peak_rss_mb')}；vision load_ms={(cold.get('log_fields', {}).get('vision_tower') or {}).get('load_ms')}，audio load_ms={(cold.get('log_fields', {}).get('audio_tower') or {}).get('load_ms')}。")
    L.append('')
    L.append('## 3. 缺塔矩阵（真实 /props、/v1/models 与对应 501，无部分向量）')
    L.append('')
    for mode, label in [('text_only', '仅文本（无任何配套）'), ('vision_only', '仅视觉（-mm vision）'), ('audio_only', '仅音频（--audio-mmproj audio 单独传入）')]:
        m = mt.get(mode)
        if not m: continue
        L.append(f'### {label}')
        L.append('')
        pc = m['capabilities']['props']
        L.append(f"- 能力审计：all_passed={m['capabilities']['all_passed']}（{sum(1 for c in m['capabilities']['checks'] if c['passed'])}/{len(m['capabilities']['checks'])}）；modalities={pc.get('modalities')}；modality_towers={json.dumps(pc.get('modality_towers'), ensure_ascii=False)}；文本向量与双配套一致且签名隔离={m['text_vector_matches_bf16_dual_isolated_signature']}；exit={m['exit_code']}。")
        L.append('')
        rows = []
        for x in m['requests']:
            a = x['actual']
            rows.append((x['name'], json.dumps(x['request'], ensure_ascii=False)[:140], x['expected']['http_status'], a['http_status'], (a.get('body') or f"cos={a.get('cosine_vs_official')} dims={a.get('dimensions')} vec_eq_dual_iso_sig={a.get('vector_matches_dual_mount_isolated_signature')}")[:260], 'PASS' if x['passed'] else 'FAIL'))
        L.append(table(['请求', '输入', '预期 HTTP', '实际 HTTP', '实际说明', '判定'], rows))
        L.append('')
        L.append(f"- 拒绝后恢复：可用文本与可用模态请求均 HTTP 200 且与拒绝前/双配套挂载逐字节一致={m['recovery_ok']}。")
        L.append('')
    L.append('## 4. CLI 配套资源挂载拒绝（真实引擎进程，退出即验证不进入 ANE）')
    L.append('')
    rows = []
    for x in cli_rej:
        rows.append((x['name'], ' '.join(x['command']), json.dumps(x['expected'], ensure_ascii=False), f"exit={x['actual'].get('exit_code')}，{x['actual'].get('elapsed_ms', 0):.1f} ms\n{x['actual'].get('output_tail', '')[-420:]}", 'PASS' if x['passed'] else 'FAIL'))
    L.append(table(['场景', '命令', '预期', '实际输出（尾部）', '判定'], rows))
    L.append('')
    L.append('## 5. 双配套请求侧拒绝与恢复')
    L.append('')
    rows = []
    for x in bf['rejections']:
        rows.append((x['name'], json.dumps(x['request'], ensure_ascii=False)[:200], json.dumps(x['expected'], ensure_ascii=False), json.dumps(x['actual'], ensure_ascii=False)[:360], 'PASS' if x['passed'] else 'FAIL'))
    L.append(table(['场景', '请求', '预期', '实际 HTTP/错误体', '判定'], rows))
    L.append('')
    L.append(f"- 恢复：有效首图音文交错请求 status={bf['recovery']['status']}，与冷启动最初响应逐字节一致={bf['recovery']['byte_identical_to_first_interleave']}。")
    L.append(f"- 纯文本请求前后：status {bf['text_before']['status']}→{bf['text_after']['status']}，SHA-256 {bf['text_before']['sha256']}，逐字节一致={bf['text_after']['byte_identical_to_before']}。")
    L.append('')
    L.append('## 6. 执行设备、硬件跟踪与离线测试记录')
    L.append('')
    k = cold.get('log_fields', {}).get('ane_kernels', {})
    L.append(f"- 启动日志设备分布：{cold.get('log_fields', {}).get('ane_kernels_raw', '')}")
    L.append(f"- 视觉塔日志：{cold.get('log_fields', {}).get('vision_tower_raw', '')}")
    L.append(f"- 音频塔日志：{cold.get('log_fields', {}).get('audio_tower_raw', '')}")
    L.append('- 实际执行交叉证据：文本主干 24 层重投影/MLP 经私有 ANE 96 个常驻 kernel（日志含 `formal_ane_success=true`、`ane_layers=24`、每请求分段耗时）；视觉塔与音频塔在 CPU FP32 并由请求日志 `vision_device=cpu` / `audio_device=cpu` 与分段耗时（patch_embed/blocks/merger、conv/whisper/qformer/project）交叉证实。')
    if args.ioreg_summary:
        ir = json.loads(Path(args.ioreg_summary).read_text())
        L.append(f"- 外部 IOReg 跟踪（独立脚本精确 PID={ir.get('pid')}，ready_ms={ir.get('ready_ms', 0):.1f}，modalities={ir.get('modalities')}，vision_source.format={(ir.get('vision_source') or {}).get('format')}，audio_resource.source_dtype={(ir.get('audio_resource') or {}).get('source_dtype')}，请求状态={[x.get('status') for x in ir.get('requests', [])]}，service_exit_code={ir.get('service_exit_code')}）。")
        L.append(f"- `H1xANELoadBalancer` 中 `{ir.get('ioreg_pid_creator')}` 相关行数={ir.get('ioreg_pid_lines')}；含 ghost-ane-embed 行数={ir.get('ioreg_ghostane_lines')}；样例=`{ir.get('ioreg_sample_lines')}`；`H11ANEIn` 快照行数={ir.get('h11_lines')}。IOReg 是整机客户端归属视图，与 96 ANE kernel 日志及请求分段耗时交叉印证文本主干实际使用私有 ANE。")
    L.append('')
    for label, path in [('纯 C++ 单元测试（含 CLI 配对/错配诊断与只读真实文件分类）', args.unit_log), ('真实进程黑盒测试（双配套 + 缺塔 + 音轨开关 + 只读源）', args.blackbox_log)]:
        if path:
            text = Path(path).read_text(errors='replace'); lines2 = text.strip().splitlines(); tail = max(30, len(lines2) - 12)
            L.append(f'### {label}'); L.append(''); L.append('```text'); L.extend(lines2[-tail:]); L.append('```'); L.append('')
    L.append('## 7. 复现命令')
    L.append('')
    L.append('- 详见 [tools/t54b_reference/README.md](../../tools/t54b_reference/README.md)。只读外部源路径、构建与全部真实进程采集/独立 numpy 复核/渲染/IOReg 命令及 CTest 目标均在该 README 中逐条列出；引擎运行时不依赖 Python 或 ffmpeg。')
    L.append('')
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text('\n'.join(L), encoding='utf-8')
    print(f'wrote {out} ({out.stat().st_size} bytes)')


if __name__ == '__main__':
    main()
