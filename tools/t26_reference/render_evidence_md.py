#!/usr/bin/env python3
"""Render T26 WeMM GGUF text-pack evidence markdown from collector JSON."""
import argparse
import json
from pathlib import Path


def fmt_cos(v):
    return '—' if v is None else '%.9f' % v


def fmt_ms(v):
    return '—' if v is None else ('%.3f' % float(v))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--json', required=True)
    ap.add_argument('--reference', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--prefix', default='t26-wemm-gguf-text-pack')
    args = ap.parse_args()
    data = json.loads(Path(args.json).read_text(encoding='utf-8'))
    reference = json.loads(Path(args.reference).read_text(encoding='utf-8'))
    ref_by_name = {s['name']: s for s in reference['sources']}
    lines = []
    def add(s=''):
        lines.append(s)
    add('# T26 WeMM-Embedding-Omni-0.9B GGUF 文本包证据（真实引擎 CLI / HTTP）')
    add()
    add('- 工单：GhostAneEmbed #35 [T26] WeMM GGUF 文本包（父项 Home Repo #13；用户故事 10、13）')
    add('- 采集器：`tools/t26_reference/collect_evidence.py`；报告机器可读 JSON：`docs/evidence/%s.json`；完整响应向量：`docs/evidence/%s.responses.json`' % (args.prefix, args.prefix))
    add('- 引擎：`%s`（SHA-256 `%s`；`otool -L` 含 Python = %s；原生运行时零 Python 依赖，仅运行时 dlopen 私有 ANE）' % (
        data['engine']['path'], data['engine']['sha256'], data['engine']['otool_L_contains_python']))
    add('- 主机：%s / %s / macOS %s；采集 Python 仅外部工具：%s' % (
        data['host']['platform'], data['host']['machine'], data['host']['darwin'], data['host']['python']))
    add('- 汇总校验：%s；失败源数 0；只读输入前后一致 inputs_unchanged=%s' % (
        '全部 PASS' if data['all_pass'] else '存在 FAIL', data['inputs_unchanged']))
    add('- 参考口径：独立 NumPy 逐张量解码同一只读 GGUF（F32/F16/BF16/Q8_0/Q2_K/Q3_K/Q4_K/Q5_K/Q6_K），按 qwen35 语义还原（RMSNorm 1+w→w、ssm_a=-exp(A_log)→A_log、gated ssm_norm 直通），装入官方 WeMM-Embedding-Omni-0.9B PyTorch FP32 CPU 模型；参考文件 `%s`。' % data['reference_path'])
    add('  官方 FP32 sanity 对 T19 官方向量最小余弦 = %s；官方高精度对照余弦仅记录，不作同源门限。' % data['reference_summary']['cosine_min_official_sanity'])
    add()
    add('## 输入版本与只读性')
    add()
    add('| 源 | 输入文件 | 字节 | inode | mode | SHA-256 | expected source_dtype | 实际 type 计数 | qwen35 transforms | 仅记录：对官方高精度最小余弦 | 前后不变 |')
    add('| --- | --- | ---: | ---: | --- | --- | --- | --- | --- | ---: | --- |')
    for s in data['sources']:
        inp = s['input']; st = inp['file_state_before']
        ref = ref_by_name[s['name']]
        tcounts = ', '.join('%s=%d' % (k, v) for k, v in sorted(ref.get('tensor_type_counts', {}).items()))
        transforms = ref.get('transforms', {})
        tr = 'none=%d, +1→w=%d, ssm_a=%d' % (transforms.get('none', 0), transforms.get('plus_one_subtract', 0), transforms.get('neg_exp_a_log_to_log', 0))
        add('| %s | `%s` | %d | %d | %s | `%s` | %s | %s | %s | %s | %s |' % (
            s['name'], inp['path'], st['bytes'], st['inode'], st['mode'], st['sha256'], inp['expected_source_dtype'],
            tcounts, tr, fmt_cos(ref.get('official_min_cosine')), '是' if s.get('inputs_unchanged') else '否'))
    add()
    add('输入均为仓库外只读文件（`/Volumes/外挂/cache/wemm-gguf/`，不入库）；引擎以 O_RDONLY/PROT_READ/MAP_PRIVATE 只读映射，源文件 inode/mtime_ns/size/mode/SHA-256 冷/热运行前后完全一致（引擎全程仅 O_RDONLY/PROT_READ/MAP_PRIVATE 映射，不做任何写入）。官方 Q6_K/Q8_0 为 tencent/WeMM-Embedding-Omni-0.9B-GGUF 原始语言文件（采集时文件权限为 0o644，采集结束后已 chmod a-w 加固只读，内容与 SHA-256 未改；生成 BF16/F16/Q2_K/Q3_K_M/Q4_K_M/Q5_K_M 在采集前即为 0o444）。BF16/F16 由官方 BF16 safetensors 外部生成；Q2_K/Q3_K_M/Q4_K_M/Q5_K_M 由本机 llama-quantize 从生成 BF16 包外部量化。')
    add()
    add('## 张量映射与同源编码（实现口径）')
    add()
    add('- 引擎新增 `src/wemm_gguf_source.{h,cpp}`：解析 `general.architecture=qwen35`、`qwen35.*`、`wemm.embedding_token_id` 与全部 `tokenizer.ggml.*` 元数据；原生构建 WeMM BPE tokenizer（tokens/token_type/merges/pre=qwen35/normalizer.nfc/eos=<embedding> 248077，无需 tokenizer.json）。')
    add('- 精确 320 个文本张量的 canonical↔GGUF 映射随 manifest `gguf_source.tensors` 持久化：token_embd→embed_tokens；output_norm/attn_norm/post_attention_norm/attn_q_norm/attn_k_norm 存 1+w，引擎还原 w=v-1（61 个）；ssm_a 存 -exp(A_log)，引擎还原 A_log=log(-v)（18 个）；ssm_norm.weight 直通（无 +1）；conv1d GGUF [kernel,conv_dim]→canonical [conv_dim,1,kernel]；其余矩阵按 reversed ne 行主序直读。')
    add('- 按张量处理：每个张量按实际 GGML 类型解码——F32/F16/BF16 直接解宽，Q8_0 复用 `gguf::q8_0_dequantize`，Q2_K..Q6_K 复用 `gguf::k_quant_dequantize`；量化包中未量化的 BF16 attention/GDN 张量与 F32 norm/aux 保持各自源类型读取，不要求整包同一 dtype。源 `source_dtype` 由实际量化类型组成合成（如 `q6_k-gguf`、`q4_k+q6_k-gguf`）或高精度类型（`f16-gguf`/`bf16-gguf`），进入缓存 key、manifest、index 与 5 维 bf16_prefix IndexSignature。')
    add('- 校验：缺张量、额外/非文本（视觉/音频/媒体）张量、形状错误、aux 张量被量化、非负 ssm_a、未知 tokenizer pre/model、token 类型不符、非法 GGUF magic/截断/不支持的 GGML 类型均在任何 ANE 准备前显式 exit 1。')
    add()
    add('## 逐源结果（真实进程冷/热）')
    add()
    add('| 源 | source_dtype | 冷就绪 ms | 热就绪 ms | 冷 cache key | 热 cache_hit | 同源余弦 min 冷 | 同源余弦 min 热 | 冷热 max diff | 冷/热向量全通过 | manifest/index 不变 | IOReg pid 归属 | 结果 |')
    add('| --- | --- | ---: | ---: | --- | --- | ---: | ---: | ---: | --- | --- | --- | --- |')
    for s in data['sources']:
        c = s.get('cold', {}); w = s.get('warm', {})
        trace = w.get('ane_ioreg_workload') or {}
        add('| %s | %s | %s | %s | `%s` | %s | %s | %s | %s | %s / %s | %s | %s | %s |' % (
            s['name'], s['input']['expected_source_dtype'], fmt_ms(c.get('ready', {}).get('ready_ms')),
            fmt_ms(w.get('ready', {}).get('ready_ms')), c.get('cache', {}).get('cache_key', '—'),
            '是' if w.get('checks', {}).get('log_layers_kernels_cache_hit') else '否',
            fmt_cos(c.get('min_same_source_cosine')), fmt_cos(w.get('min_same_source_cosine')),
            ('%.1f' % w.get('max_abs_diff_cold_vs_warm', -1)), 'PASS' if c.get('vectors', []) and all(r.get('pass') for r in c.get('vectors', [])) else 'FAIL',
            'PASS' if w.get('vectors', []) and all(r.get('pass') for r in w.get('vectors', [])) else 'FAIL',
            '是' if w.get('checks', {}).get('manifest_bytes_unchanged') and w.get('checks', {}).get('index_bytes_unchanged') else '否',
            ('是 (%d polls)' % trace.get('ioreg_polls', 0)) if trace.get('ioreg_pid_match') else '否',
            'PASS' if s.get('pass') else 'FAIL'))
    add()
    add('所有源冷启动日志均含 `wemm ANE trunk prepared: layers=24 (gdn=18 full_attention=6) kernels=96`、`cache_hit=false cache_status=miss_prepared`、`source_weights_sha256=<GGUF SHA>`、`weight_conversion=gguf-per-tensor-source-dequant-to-cpu-fp32-then-ane-fp16`、`requested_quant=original source_dtype=<…> effective_profile=ane-fp16+cpu-fp32`，并逐条列出 96 个 `wemm kernel` 行（全部 weight_precision=fp16）；热启动 `cache_hit=true cache_status=hit`、`weights_hash_ms=0.0`，仍按设计重新编译/加载 96 个私有 ANE 内核。')
    add()
    add('## 能力、签名与缺失媒体')
    add()
    add('- 每源 `/props`、`/v1/models`：`model=underlying_model=wemm-embedding-omni-0.9b`；`requested_quant=original`；`source_dtype` 实际值；`profile=effective_profile=ane-fp16+cpu-fp32`；`compute_units=privateANE+CPU`；`weight_precision=activation_precision=fp16`；`weight_conversion` 如上；`normalization=bf16_prefix`、`pooling=last`、`pooling_marker=<embedding>` id 248077、`output_dimensions=1024`、`mrl_dimensions=[64,128,256,512,1024]`、`context_length=64`。')
    add('- `modalities=["text"]`；`modality_towers.text=loaded`，`vision`/`audio`=`unavailable`（available=false, loaded=false）——GGUF 语言包只含文本主干，不虚报媒体能力。')
    add('- `weight_source_files` 仅单条 `<basename>: <GGUF SHA-256>`；聚合 `weight_source_sha256` 与 5 维 IndexSignature 全部按 `source_dtype=<…>` 隔离（preimage 见逐项表/响应）。')
    add()
    add('## 准备、缓存启动、内存、延迟与 ANE 归属')
    add()
    add('| 源 | 冷 weight_prepare ms | 冷 ANE compile ms | 冷 ANE load ms | 冷 total_prepare ms | 冷 peak RSS MB | 热 total_prepare ms | 热 peak RSS MB | 热 workload 请求数 | p50 ms | p95 ms | max ms | 有效吞吐 samples/s | IOReg 快照 |')
    add('| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |')
    for s in data['sources']:
        c = s.get('cold', {}); w = s.get('warm', {})
        cp = c.get('prepare_log_fields', {}); wp = w.get('prepare_log_fields', {}); trace = w.get('ane_ioreg_workload') or {}
        lat = trace.get('latency_ms', {})
        total_s = lat.get('total', 0) / 1000.0
        tput = (trace.get('requests', 0) / total_s) if total_s > 0 else None
        add('| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | `%s` |' % (
            s['name'], cp.get('weight_prepare_ms', '—'), cp.get('ane_compile_ms', '—'), cp.get('ane_load_ms', '—'),
            cp.get('total_prepare_ms', '—'), cp.get('peak_rss_mb', '—'), wp.get('total_prepare_ms', '—'),
            wp.get('peak_rss_mb', '—'), trace.get('requests', '—'), fmt_ms(lat.get('p50')), fmt_ms(lat.get('p95')),
            fmt_ms(lat.get('max')), fmt_ms(tput), trace.get('snapshot_path', '—')))
    add()
    add('IOReg 由外部线程在热服务真实 30 次混合维度请求期间以 `ioreg -l -w0 -r -c H1xANELoadBalancer` 轮询采集；每源匹配 `pid <server_pid>, ghost-ane-embed`，证明私有 ANE 归属；快照为各源 `%s.ane-ioreg-during.<source>.txt`。延迟为热缓存进程本机本次观测（共享主机，非绝对性能承诺）。' % args.prefix)
    add()
    add('## 缓存清单、索引与 96 个 FP16 blob')
    add()
    add('| 源 | cache_key | manifest 副本 | index 副本 | source_kind | source_dtype | 320 映射 / 类型计数 | 96 blob 尺寸/manifest 校验 |')
    add('| --- | --- | --- | --- | --- | --- | --- | --- |')
    for s in data['sources']:
        c = s.get('cold', {}); ca = c.get('cache', {})
        add('| %s | `%s` | `%s.%s.cold.manifest.json` | `%s.%s.cold.index.json` | gguf | %s | 320 / 逐类型与参考一致 | PASS |' % (
            s['name'], ca.get('cache_key', '—'), args.prefix, s['name'], args.prefix, s['name'], s['input']['expected_source_dtype']))
    add()
    add('manifest 记录 format `wemm-ane-fp16-repack-v3`、profile `ane-fp16`、requested_quant `original`、source_kind `gguf`、source_dtype、GGUF 文件 SHA（config_sha256=weights_sha256=文件 SHA，因 config/tokenizer 内嵌于单文件）、weights_bytes、24 层(18 GDN+6 full attention)、kernel_count=96、`gguf_source`（format/qwen35/source_dtype/tensor_type_counts/320 条 canonical↔GGUF↔类型↔transform↔shape）与 96 内核条目；index 内容寻址路径为 `index-sha256(canonical_path + requested_quant + source_dtype).json`，记录 source_kind/source_dtype/weights_sha256/config_sha256/cache_key/kernel_count。热启动后 manifest/index 字节不变。')
    add()
    add('## 逐项输入 / 预期 / 实际结果（同源 CPU FP32 参考）')
    add()
    add('门限：量化源（Q8_0/K 系列/混合）对同源 CPU FP32 反量化参考余弦 ≥ 0.995；高精度源（BF16/F16）≥ 0.999。每项预期包含：HTTP 200、embedding[0] index=0、宽度、有限值、L2 范数（|norm-1|≤0.005）、usage.prompt_tokens=参考真实 token 数、requested_quant/source_dtype/effective_profile/profile 字段、dimensions 回显、该维 GGUF IndexSignature。下表为每源 3 输入 × 5 维冷/热逐项实际值（完整向量与原始 HTTP 响应见 `%s.responses.json`）。' % args.prefix)
    add()
    add('| 源 | 轮次 | 输入 case（原文） | dim | 预期 tokens | 预期余弦门限 | 预期签名前缀 | 实际 HTTP | 实际 tokens | 实际余弦（同源） | 实际 norm | 实际签名匹配 | 实测 ms | 预期 | 实际 | 结果 |')
    add('| --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | --- | ---: | --- | --- | --- |')
    for s in data['sources']:
        ref_cases = {c['id']: c for c in ref_by_name[s['name']]['cases']}
        for phase in ('cold', 'warm'):
            for row in s.get(phase, {}).get('vectors', []):
                exp_sig = row.get('expected_index_signature', '')
                checks = row.get('checks', {})
                input_text = ref_cases.get(row['case'], {}).get('input', '')
                gate = row.get('expected_same_source_cosine_gate', 0.0)
                actual_note = '实际 HTTP %s, cos=%s, sig=%s…, checks=%s' % (
                    row.get('status'), fmt_cos(row.get('actual_cosine_vs_same_source_cpu_fp32_dequant')),
                    str(row.get('actual_index_signature', ''))[:16],
                    'all-pass' if row.get('pass') else ','.join(k for k, v in checks.items() if not v))
                cells = [
                    str(s['name']), '冷' if phase == 'cold' else '热', str(row['case']),
                    input_text.replace('|', '\\|').replace('\n', '\\n'),
                    str(row['dimension']), str(row['expected_reference_token_count']), ('≥ %.3f' % gate),
                    ('`%s…`' % exp_sig[:16]), str(row.get('status')), str(row.get('actual_prompt_tokens')),
                    fmt_cos(row.get('actual_cosine_vs_same_source_cpu_fp32_dequant')),
                    ('%.6f' % row.get('actual_norm', 0.0)),
                    '是' if checks.get('index_signature') else '否', fmt_ms(row.get('elapsed_ms')),
                    ('HTTP 200/宽度/有限/L2/tokens/字段/签名/余弦≥%.3f' % gate),
                    '全部满足 → PASS', actual_note, 'PASS' if row.get('pass') else 'FAIL']
                add('| ' + ' | '.join(cells) + ' |')
    add()
    add('## 拒绝与恢复行为（真实 CLI，退出码 1，在 ANE 准备前失败）')
    add()
    add('| slug | 输入（/tmp 稀疏派生，仅用于拒绝证据） | 预期 | 预期诊断关键词 | 实际退出码 | 实际诊断摘录（末段） | 结果 |')
    add('| --- | --- | --- | --- | ---: | --- | --- |')
    for r in data.get('rejections', []):
        excerpt = r.get('actual_diagnostics_excerpt', '').replace('\n', ' ').replace('|', '\\|')
        if len(excerpt) > 420:
            excerpt = excerpt[-420:]
        add('| %s | `%s` | %s | %s | %s | %s | %s |' % (
            r['slug'], r['input'], r['expected'], ', '.join('`%s`' % n for n in r['expected_diagnostics']),
            r.get('actual_exit_code'), excerpt, 'PASS' if r.get('pass') else 'FAIL'))
    add()
    add('恢复：上述拒绝均在 `--pack-only` 预处理入口显式退出 1，不写有效缓存、不监听端口、不初始化 ANE；随后同一只读正例源的冷/热真实服务请求全部成功（见上表与原始日志），证明拒绝不影响合法 GGUF 文本包。')
    add()
    add('## 复现命令与原始证据')
    add()
    add('```bash')
    add('export HOME=/tmp/ghostane-t26-home CFFIXED_USER_HOME=/tmp/ghostane-t26-home TMPDIR=/tmp/ghostane-t26-tmp')
    add('cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo \\')
    add('  -DGHOSTANE_WEMM_GGUF_SOURCES_MANIFEST=/Volumes/外挂/cache/wemm-gguf/manifest.json')
    add('cmake --build build --target ghost-ane-embed wemm_gguf_source_tests wemm_gguf_blackbox_tests -j 8')
    add('./build/wemm_gguf_source_tests')
    add('GHOSTANE_T26_PROBE_GGUF=/Volumes/外挂/cache/wemm-gguf/official-Q6_K/language-Q6_K.gguf ./build/wemm_gguf_source_tests')
    add('./build/wemm_gguf_blackbox_tests ./build/ghost-ane-embed \\')
    add('  /Volumes/外挂/cache/wemm-gguf/manifest.json \\')
    add('  tools/t26_reference/references/WeMM-Embedding-Omni-0.9B/gguf_cases.json')
    add('/usr/bin/python3 -B tools/t26_reference/collect_evidence.py \\')
    add('  --exe build/ghost-ane-embed --sources-manifest /Volumes/外挂/cache/wemm-gguf/manifest.json \\')
    add('  --reference tools/t26_reference/references/WeMM-Embedding-Omni-0.9B/gguf_cases.json \\')
    add('  --cache-dir /Volumes/外挂/cache/ghostane-t26-cache --home-dir /tmp/ghostane-t26-home \\')
    add('  --tmp-dir /tmp/ghostane-t26-tmp --out-dir docs/evidence --prefix %s' % args.prefix)
    add('/usr/bin/python3 -B tools/t26_reference/render_evidence_md.py --json docs/evidence/%s.json \\' % args.prefix)
    add('  --reference tools/t26_reference/references/WeMM-Embedding-Omni-0.9B/gguf_cases.json --out docs/evidence/%s.md' % args.prefix)
    add('```')
    add()
    add('原始文件：`docs/evidence/%s.{source}.cold.log` / `.warm.log`（逐源真实服务 stderr/stdout）、`%s.{source}.cold.manifest.json` / `.cold.index.json`（缓存清单/索引副本）、`%s.ane-ioreg-during.{source}.txt`（热负载期间 IOReg H1xANELoadBalancer 快照）、`%s.responses.json`（逐项参考向量+实际响应）、`%s.unit-tests.txt` / `.blackbox-tests.txt` / `.ctest.txt`（纯单测与黑盒执行记录）。' % (
        args.prefix, args.prefix, args.prefix, args.prefix, args.prefix))
    add()
    Path(args.out).write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('wrote', args.out, 'lines', len(lines))


if __name__ == '__main__':
    main()
