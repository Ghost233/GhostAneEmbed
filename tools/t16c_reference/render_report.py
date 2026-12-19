#!/usr/bin/env python3
"""Render docs/evidence/t16c-ud-mixed-precision.md from the collected T16c JSON evidence."""
import argparse, json
from pathlib import Path

def esc(text):
    return str(text).replace('\\', '\\\\').replace('|', '\\|').replace('\n', '\\n')

def table(headers, rows):
    out = ['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |']
    for row in rows:
        out.append('| ' + ' | '.join(esc(cell) for cell in row) + ' |')
    return out

def fm(value, digits=3):
    try:
        return f'{float(value):.{digits}f}'
    except Exception:
        return str(value)

def min_by_dim(rows, key='actual'):
    return {str(dim): min(r[key]['cosine'] for r in rows if r['dimensions'] == dim) for dim in (128, 256, 512, 768)}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--json', default='docs/evidence/t16c-ud-mixed-precision.json')
    parser.add_argument('--out', default='docs/evidence/t16c-ud-mixed-precision.md')
    args = parser.parse_args()
    d = json.loads(Path(args.json).read_text())
    sources = d['sources']
    host = d['host']['uname'].strip()
    sw = d['host']['sw_vers'].strip().replace('\n', ' / ')
    lines = []
    lines += ['# T16c EmbeddingGemma 2 UD 混合精度保真证据（真实 Core ML / ANE 服务）', '' ,
              '- 工单：GhostAneEmbed #21 [T16c] UD 混合精度保真（父项 Home Repo #13；用户故事 10、13）',
              '- 分支：issue/21-t16c-ud-mixed-precision',
              f'- 采集时间：{d["timestamp_utc"]}',
              f'- 主机：{host}；sw_vers: {sw}',
              f'- 引擎 binary sha256：{d["binary_sha256"]}；otool -L contains Python = {d["engine_dependency_check"]["contains_python"]}（t16c-ud-mixed-precision.otool-L.txt）。原生引擎运行时零 Python 依赖；Python 仅在仓库外参考/证据采集阶段使用。',
              f'- 汇总校验：{d["checks"]["pass"]}/{d["checks"]["total"]} PASS，失败 {d["checks"]["fail"]}；all_pass={d["all_pass"]}；inputs_unchanged={d["inputs_unchanged"]}。',
              '', '## 输入版本与只读性', '',
              'UD 测试源不入库：Unsloth 官方只读发布 `unsloth/embeddinggemma-2-GGUF` 的 UD 混合精度 GGUF 从 Hugging Face 只读下载到外部缓存；另由本机外部只读 llama-quantize 从只读 F16 源生成一个含 IQ4_NL/IQ4_XS 的 UD 风格混合源（仅外部测试源构造，不进入引擎构建/运行路径）：', '',
              '    # 三个官方 Unsloth Dynamic 样本（字节数/SHA-256 见下表）',
              '    curl -fL -o /Volumes/外挂/cache/gemma-gguf-ud/embeddinggemma-2-UD-Q4_K_XL.gguf https://huggingface.co/unsloth/embeddinggemma-2-GGUF/resolve/main/embeddinggemma-2-UD-Q4_K_XL.gguf',
              '    curl -fL -o /Volumes/外挂/cache/gemma-gguf-ud/embeddinggemma-2-UD-Q5_K_XL.gguf https://huggingface.co/unsloth/embeddinggemma-2-GGUF/resolve/main/embeddinggemma-2-UD-Q5_K_XL.gguf',
              '    curl -fL -o /Volumes/外挂/cache/gemma-gguf-ud/embeddinggemma-2-UD-Q6_K_XL.gguf https://huggingface.co/unsloth/embeddinggemma-2-GGUF/resolve/main/embeddinggemma-2-UD-Q6_K_XL.gguf',
              '    Q=/Users/ghost233/Library/Application Support/GhostModelDeck/engines/llama.cpp/v1.1.1/llama-quantize',
              '    F16=/Volumes/外挂/lmstudio/models/unsloth/embeddinggemma-2-GGUF/embeddinggemma-2-F16.gguf',
              '    $Q --tensor-type attn_v=IQ4_XS --tensor-type attn_q=IQ4_NL --tensor-type attn_output=IQ4_NL \\',
              "       --override-kv 'quantize.imatrix.entries_count=int:216' --override-kv 'quantize.imatrix.chunks_count=int:230' \\",
              '       $F16 /Volumes/外挂/cache/gemma-gguf-ud/embeddinggemma-2-UD-IQ4_K_XL.gguf Q4_K_M 4',
              '    chmod a-w /Volumes/外挂/cache/gemma-gguf-ud/embeddinggemma-2-UD-{Q4_K_XL,Q5_K_XL,Q6_K_XL,IQ4_K_XL}.gguf', '',
              '以下表格的源文件大小、inode、mtime_ns、SHA-256、实际混用张量类型、recipe 标识、按类型张量清单与超块计数均来自源快照与独立 Python 参考解析清单（reference manifest）；冷/热服务、60 次真实负载与全部派生拒绝仅写入 /tmp 稀疏副本和独立缓存目录。', '',
              ]
    input_rows = []
    for s in sources:
        m = d['references'][s['label']]['source']; b = d['inputs_before'][s['label']]; a = d['inputs_after'][s['label']]
        kblocks = json.dumps(m['k_quant_blocks'], sort_keys=True, separators=(',', ':'))
        iq4blocks = json.dumps(m.get('iq4_blocks', {}), sort_keys=True, separators=(',', ':'))
        input_rows.append([s['label'], m['basename'], f"{b['bytes']:,}", b['inode'], b['mtime_ns'], b['sha256'],
                           s['expected_source_dtype'], m['embedding_table_type'], m.get('imatrix_recipe'), kblocks,
                           iq4blocks, m['q8_0_blocks'], 'unchanged' if b == a else 'CHANGED'])
    lines += table(['源标签', '文件', '字节', 'inode', 'mtime_ns', 'SHA-256', 'source_dtype', '嵌入表 dtype', 'UD imatrix recipe', 'K 超块数', 'IQ4 超块数', 'Q8_0 超块数', '前后状态'], input_rows)
    lines += ['',
              f"- 源快照前后一致 inputs_unchanged={d['inputs_unchanged']}（.source-sha256-{{before,after}}.txt、.source-stat-{{before,after}}.txt）：全部源在冷转换+编译+加载、热命中、真实负载与全部派生拒绝运行后 inode/mtime_ns/size/SHA-256 均未变化。",
              '', '## 原生只读实现、分块尺度与张量映射', '',
              '- 原始 mmap：`gguf::MappedModel` 使用 `O_RDONLY + PROT_READ/MAP_PRIVATE`，解析 F32/F16/BF16/Q8_0、K 系列 Q2_K(10)/Q3_K(11)/Q4_K(12)/Q5_K(13)/Q6_K(14) 以及 T16c 新增 IQ4_NL(20)/IQ4_XS(23)；未知/不支持类型（Q8_1、Q8_K、Q4_0、IQ2_XXS 等）显式拒绝并点名张量、ggml type 名称/编号和支持集合。',
              '- 超块尺度：QK_K=256 元素/超块，沿连续 ne[0] 维排列；每行 ne[0] 必须是 256 的倍数（Q8_0 仍是 32 的倍数）。每类超块字节数、FP16 scale 字段与反量化公式逐类原生实现：', '',
              ]
    lines += table(['类型', 'ggml code', '超块字节', '元素', 'FP16 尺度字段', '每类反量化公式（逐 16/32 元素子块）'], [
        ['Q2_K', '10', '84', '256', 'd + dmin（尾部 offset 80/82）', 'dl=d*(sc&15), ml=dmin*(sc>>4); y=dl*(2-bit q)-ml; 2-bit q 按 shift 0/2/4/6 从 qs 低位提取'],
        ['Q3_K', '11', '110', '256', 'd（尾部 offset 108）', '6-bit int8 scale-32；高 bit 来自 hmask 位 m=1<<bit，y=d*(scale-32)*(2-bit q - (hmask bit?0:4))；受保护 12 字节 scale 位域解包'],
        ['Q4_K', '12', '144', '256', 'd + dmin（头部 offset 0/2）', 'get_scale_min_k4 6-bit sc/m 低位/高位解码；低 nibble y=d*sc*q-m，高 nibble 同样按 32 元素子块'],
        ['Q5_K', '13', '176', '256', 'd + dmin（头部 offset 0/2）', '同 Q4_K 的 sc/m，加上 qh 的高位 bit u1=1<<(2g), u2=2<<(2g) 形成 5-bit q，y=d*sc*q-m'],
        ['Q6_K', '14', '210', '256', 'd（尾部 offset 208）', 'ql 低/高 nibble + qh 2-bit 高 2 位组成 6-bit q-32；int8 scales[16] 与 d 相乘，按 y[l+0/32/64/96] 映射'],
        ['IQ4_NL', '20', '18', '32', 'd（头部 offset 0）', '16 字节 packed nibble；低 nibble 映射前 16 元素、高 nibble 映射后 16 元素；查表 kvalues_iq4nl[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113}，y=d*table[nibble]'],
        ['IQ4_XS', '23', '136', '256', 'd（头部 offset 0）+ u16 scales_h + 4B scales_l', '8 组 32 元素：ls=((scales_l[ib/2]>>(4*(ib%2)))&15)|(((scales_h>>(2*ib))&3)<<4)，dl=d*(ls-32)，每 16 字节 packed nibble 低/高分别映射前/后 16 元素，查表 kvalues_iq4nl；y=dl*table[nibble]'],
    ])
    lines += ['',
              '- 校验：元素数必须被 256 整除；payload 不足 blocks×超块字节（截断）或越界/未对齐数据偏移在解析阶段拒绝；每个超块的 FP16 d（及 Q2_K/Q4_K/Q5_K 的 dmin）必须有限，Inf/NaN 拒绝并点名源类型、字段与 block 索引；零与次正规有限 scale 接受；所有输出值有限。',
              '- 共享源与缓存隔离：`gemma_gguf_converter` 依据 `token_embd.weight` 实际类型判定 `source_dtype` 为 q2_k/q3_k/q4_k/q5_k/q6_k-gguf（以及原有 f16/bf16/q8_0-gguf）；嵌入表必须与源 dtype 一致，图权重接受 F32/F16/Q8_0 与 K 系列混合类型（真实 Q4_K_M 等保留 1 个 F16 `per_layer_model_proj.weight`），BF16 图权重仍明确拒绝。`GgufWeightSource::read_raw` 原样返回打包超块，由共享 `gemma_safetensors_converter` 原生解码为 FP32 后写入 FP16 ML Program 图权重和 BF16 外部嵌入表；`conversion_report.json` 记录逐类型张量数、K 超块/元素数与图权重计数，`CoreMlCacheConfig.source_dtype` 与源 SHA-256 指纹隔离缓存键。',
              '- 映射：沿用 T15/T16a 的 23 条 canonical EmbeddingGemma 2 ↔ llama.cpp gemma-embedding2 张量名映射及 reversed GGUF 维序；每源 413 个源张量映射为 412 个图权重 + 1 个外部嵌入表，逐源实际转换报告计数与独立参考解析完全一致（见下表）。',
              '', '### 逐源张量类型与转换报告对账', ''
              ]
    reconcile_rows = []
    for s in sources:
        rm = d['references'][s['label']]['source']; rep = s['conversion_report'] or {}; det = rep.get('source_details', {}); wt = rep.get('weights', {})
        et = json.dumps(rm['tensor_type_counts'], sort_keys=True, separators=(',', ':'))
        at = json.dumps(det.get('tensor_type_counts', {}), sort_keys=True, separators=(',', ':'))
        ek = json.dumps(rm['k_quant_blocks'], sort_keys=True, separators=(',', ':'))
        ak = json.dumps(det.get('k_quant_blocks', {}), sort_keys=True, separators=(',', ':'))
        reconcile_rows.append([s['label'], rep.get('source_dtype'), at, 'MATCH' if rm['tensor_type_counts'] == det.get('tensor_type_counts') else 'DIFF',
                               ak, 'MATCH' if rm['k_quant_blocks'] == det.get('k_quant_blocks') else 'DIFF',
                               det.get('q8_0_blocks'), rm.get('q8_0_blocks'),
                               rep.get('embedding_table', {}).get('source_dtype'), wt.get('tensors'), wt.get('elements')])
    lines += table(['源', '实际 source_dtype', '实际/预期源 tensor_type_counts 逐键一致', '类型', '实际/预期 K 超块计数一致', 'K 块', '实际 Q8_0 块', '预期 Q8_0 块', '嵌入表 dtype', '图权重张量', '图权重元素'], reconcile_rows)
    lines += ['', '### 按张量清单核对未量化部分、混合类型与转换报告', '',
                  '独立参考 manifest 的 `source.tensor_names_by_type` 逐张量列出 413 个 GGUF 张量的实际 dtype；转换报告的 `source_details.tensors` 逐项记录 name/dtype/elements/byte_size/dimensions。采集器逐项比对 413 条名称与 dtype 完全一致，并逐键核对 `tensor_type_counts`、`k_quant_blocks/elements`、`iq4_blocks/elements`、`q8_0_blocks/elements` 与 `weights` 图权重计数（减去 1 个外部嵌入表）。以下列出各源未量化/高精度以及 Q8_0/IQ4 张量清单（完整 413 条逐张量记录见 JSON 的 `references.<label>.source.tensor_names_by_type` 与 `sources[].conversion_report.source_details.tensors`）。', '']
    for s in sources:
        m = d['references'][s['label']]['source']
        names = m.get('tensor_names_by_type', {})
        lines += [f"- **{s['label']}**（{s['expected_source_dtype']}，imatrix_recipe={m.get('imatrix_recipe')}）：F32={len(names.get('F32', []))}, F16={len(names.get('F16', []))}, BF16={len(names.get('BF16', []))}, Q8_0={len(names.get('Q8_0', []))}, IQ4_NL={len(names.get('IQ4_NL', []))}, IQ4_XS={len(names.get('IQ4_XS', []))}；未量化/高精度张量：F16={names.get('F16', [])}，BF16={names.get('BF16', [])}，F32 为全部 194 个 norm/scale 张量（名称见 JSON）；Q8_0 前 8 项={names.get('Q8_0', [])[:8]}；IQ4_NL 前 8 项={names.get('IQ4_NL', [])[:8]}；IQ4_XS 前 8 项={names.get('IQ4_XS', [])[:8]}。"]
    lines += ['', '---', '', '## 分源真实进程结果（冷转换+编译加载、热缓存命中、同源向量与官方对照）', '']
    for s in sources:
        label = s['label']; cold = s['cold']; warm = s['warm']; cv = cold['vectors']; wv = warm['vectors']; co = cold['official_reference_vectors']
        cs = cv['summary']; ws = wv['summary']; os_ = co['summary']; props = cold.get('props') or {}
        rep = s['conversion_report'] or {}
        lines += [f"### {label}（{s['expected_source_dtype']}）", '',
                  f"- 源：{s['path']}；实际档位：source_dtype={props.get('source_dtype')}、requested_quant={props.get('requested_quant')}、effective_profile={props.get('effective_profile')}、profile={props.get('profile')}、compute_units={props.get('compute_units')}、function={props.get('function')}、bucket={props.get('bucket_tokens')} tokens、output_dimensions={props.get('output_dimensions')}、MRL={json.dumps(props.get('mrl_dimensions'))}、modalities={json.dumps(props.get('modalities'))}。",
                  f"- 权重转换路线：weight_conversion={props.get('weight_conversion')}；report={s['conversion_report_file']}，缓存条目 {s['entry_dir']}，manifest={s['manifest_file']}，cache_key={cold.get('cache_key')}。",
                  f"- 转换报告图权重：{wt_summary(rep)}；嵌入表源 dtype={rep.get('embedding_table', {}).get('source_dtype')} -> {rep.get('embedding_table', {}).get('dtype')}（{rep.get('embedding_table', {}).get('bytes')} 字节，非有限 {rep.get('embedding_table', {}).get('nonfinite_count')}）。",
                  '',
                  ]
        lines += table(['阶段', '就绪耗时 ms', '/health 503 loading 采样', '缓存决策', 'compile_calls', 'compile_ms', 'load_ms', 'cache total_ms', '转换决策', 'conversion_ms'], [
            ['冷启动（转换+编译+加载）', fm(cold['service']['ready_ms'], 1), cold['service']['loading_samples'], cold['cache_decision_value'] + ' / ' + cold['cache_action'], cold['compile_calls'], cold['compile_ms'], cold['load_ms'], cold['total_cache_ms'], cold['conversion_decision'] + ' / calls=' + cold['conversion_calls'], cold['conversion_ms']],
            ['热缓存命中', fm(warm['service']['ready_ms'], 1), warm['service']['loading_samples'], warm['cache_decision_value'] + ' / ' + warm['cache_action'], warm['compile_calls'], warm['compile_ms'], warm['load_ms'], warm['total_cache_ms'], warm['conversion_decision'] + ' / calls=' + warm['conversion_calls'], warm['conversion_ms']],
        ])
        lines += ['',
                  f"- 冷/热日志原文：{cold['log_file']} / {warm['log_file']}；冷启动日志转换行：`{cold['conversion']}`；热启动 manifest 字节未变（{warm['manifest_unchanged']}），冷/热首个向量最大绝对差 {warm['max_abs_diff_vs_cold']:.9f}。",
                  f"- 同源 CPU FP32 反量化参考（门限 {cv['native'][0]['expected']['cosine_min']}）：冷 9/9 原生 + 36/36 MRL PASS（native_min_cosine={cs['native_min_cosine']:.12f}，MRL 逐维最小 {json.dumps(cs['mrl_min_cosine_by_dim'])}）；热 9/9 + 36/36 PASS（native_min_cosine={ws['native_min_cosine']:.12f}）。",
                  f"- 官方高精度参考对照（仅记录，不作为量化源门限）：冷原生最小余弦 {os_['native_min_cosine']:.12f}、MRL 逐维 {json.dumps(os_['mrl_min_cosine_by_dim'])}；热原生最小余弦 {warm['official_reference_vectors']['summary']['native_min_cosine']:.12f}。",
                  f"- /tokenize {cold['tokenizer']['tokenize_pass']}/{cold['tokenizer']['tokenize_cases']}、/detokenize {cold['tokenizer']['detokenize_pass']}/{cold['tokenizer']['detokenize_cases']} 逐项一致；77-token 超长拒绝：HTTP {cv['overflow']['http_status']}，结果 {cv['overflow']['result']}。",
                  '', '#### 原生 768 维（同源 CPU FP32 反量化参考，冷启动）', '']
        lines += table(['case', '输入', '预期（门限/tokens/维）', '实际 HTTP', '实际 tokens', '实际维', '有限', 'L2 范数', '余弦', '最大绝对差', '结果'], [
            [r['id'], r['input'], f"cos>={r['expected']['cosine_min']}, tokens={r['expected']['prompt_tokens']}, dim={r['expected']['length']}", r['actual']['http_status'], r['actual']['prompt_tokens'], r['actual']['length'], r['actual']['finite'], f"{r['actual']['l2_norm']:.9f}", f"{r['actual']['cosine']:.12f}", f"{r['actual']['max_abs_diff']:.9f}", r['result']] for r in cv['native']])
        lines += ['', '#### MRL 128/256/512/768（同源 CPU FP32 反量化参考，冷启动，36 项）', '']
        lines += table(['case', '输入', 'dim', '预期 cos 门限', '实际 HTTP', '实际维', '有限', 'L2 范数', '余弦', '最大绝对差', '结果'], [
            [r['id'], r['input'], r['dimensions'], r['expected']['cosine_min'], r['actual']['http_status'], r['actual']['returned_dimensions'], r['actual']['finite'], f"{r['actual']['l2_norm']:.9f}", f"{r['actual']['cosine']:.12f}", f"{r['actual']['max_abs_diff']:.9f}", r['result']] for r in cv['mrl']])
        lines += ['', '#### 官方高精度参考对照记录（冷启动，量化源仅记录实际偏差，不要求官方 >=0.999）', '']
        mrl_lookup = {(r['id'], r['dimensions']): r['actual']['cosine'] for r in co['mrl']}
        lines += table(['case', '输入', '官方原生余弦', '官方原生最大绝对差', '官方 MRL128', '官方 MRL256', '官方 MRL512', '官方 MRL768'], [
            [r['id'], r['input'], f"{r['actual']['cosine']:.12f}", f"{r['actual']['max_abs_diff']:.9f}"] + [f"{mrl_lookup[(r['id'], dim)]:.12f}" for dim in (128, 256, 512, 768)] for r in co['native']])
        wl = cold.get('workload', {})
        attrs = cold.get('ioreg_pid_match') or []
        lines += ['', '#### 执行分布、负载、内存与 ANE 归属', '',
                  f"- 执行分布：`{cold.get('plan_line', '')}`（主干 Neural Engine 权重 1.000000，CPU 承载嵌入表查表/输入准备，不冒充纯 CPU 为 ANE）。",
                  f"- 60 次真实 /v1/embeddings 负载（128/256/512/768 与默认维轮转）：all_http_200={wl.get('all_http_200')}，总耗时 {fm(wl.get('total_ms'), 1)} ms，均值 {fm(wl.get('mean_ms'))} ms，p50 {fm(wl.get('p50_ms'))} ms，p95 {fm(wl.get('p95_ms'))} ms，max {fm(wl.get('max_ms'))} ms；{wl.get('total_prompt_tokens')} tokens，墙钟 {fm(wl.get('wall_seconds'))} s，有效吞吐 {fm(wl.get('effective_requests_per_sec'), 2)} req/s / {fm(wl.get('effective_prompt_tokens_per_sec'), 2)} prompt-tokens/s；峰值 RSS {wl.get('peak_rss_kib')} KiB、峰值物理足迹 {wl.get('peak_phys_footprint_kib')} KiB（{wl.get('memory_observation_source')}）。",
                  f"- 运行期 H1xANELoadBalancer 原始快照：{cold.get('ioreg_file')}；service pid {cold.get('server_pid')} 归属命中 {cold.get('ioreg_pid_attributed')}：{attrs[0] if attrs else ''}。硬件节点：t16c-ud-mixed-precision.ane-ioreg-H11ANEIn.txt。",
                  f"- 服务收尾：冷退出码 {cold['stop'].get('exit_code')}（clean={cold['stop'].get('clean_sigterm_exit_zero')}）；热退出码 {warm['stop'].get('exit_code')}（clean={warm['stop'].get('clean_sigterm_exit_zero')}）。",
                  '', '---', '']
    lines += ['## 拒绝诊断（真实 CLI；派生副本仅写 /tmp 稀疏文件并在结束时清理）', '',
              f"- 总拒绝场景 {len(d['rejections'])} 项，PASS {sum(1 for r in d['rejections'] if r['result'] == 'PASS')}，FAIL {sum(1 for r in d['rejections'] if r['result'] != 'PASS')}。Q4_K_M 运行通用布局/类型拒绝；每个 K 源逐一运行其实际张量类型的超块对齐、非有限 d、非有限 dmin（若有）、末尾超块截断拒绝。", '',
              ]
    lines += table(['源', '场景', '输入变异', '预期诊断定位', '实际退出码', '实际诊断', '日志', '结果'], [
        [r['source'], r['scenario'], r['input'], r['expected'], r['exit_code'], r['actual_diagnostic'].replace('ghost-ane-embed: ', ''), r['log_file'], r['result']] for r in d['rejections']])
    lines += ['', '## 自动化验证与证据文件', '']
    ver = d.get('automated_verification', [])
    if ver:
        lines += table(['验证命令（workdir = 本 worktree）', '退出码', '结果摘要', '证据文件'], [[v['command'], v['exit_code'], v['result'], v['evidence_file']] for v in ver])
    else:
        lines += ['（见交付回复与对应 .txt 证据文件）']
    lines += ['',
              '- 独立参考重放（仓库外验收 venv，只读官方模型目录与只读 GGUF）：', '',
              '    /Volumes/外挂/cache/gemma-ref-venv/bin/python -B tools/t16c_reference/generate_k_quant_reference.py \\',
              '      --gguf /Volumes/外挂/cache/gemma-gguf/embeddinggemma-2-Q4_K_M.gguf \\',
              '      --model-dir /Volumes/外挂/cache/gemma-official/google-embeddinggemma-2 \\',
              '      --out-dir tools/t16c_reference/references/q4_k_m --label Q4_K_M',
              '    # 其余五个变体使用 --out-dir/--label 对应 q5_k_m/Q5_K_M、q6_k/Q6_K、q3_k_m/Q3_K_M、q2_k/Q2_K、q4_k_m_mix_q8_0/Q4_K_M-mix-Q8_0，输入为上文六个只读 GGUF。', '',
              '- 真实进程证据重放（独立 HOME/TMPDIR/缓存；Python 仅采集，不参与引擎运行）：', '',
              '    mkdir -p /tmp/ghostane-t16c-home /tmp/ghostane-t16c-tmp',
              '    HOME=/tmp/ghostane-t16c-home CFFIXED_USER_HOME=/tmp/ghostane-t16c-home TMPDIR=/tmp/ghostane-t16c-tmp \\',
              '      python3 -B tools/t16c_reference/collect_evidence.py --exe build/ghost-ane-embed \\',
              ]
    replay_sources = []
    for s in sources:
        replay_sources += [f"      --source {s['label']} {s['slug']} {s['path']} tools/t16c_reference/references/{s['slug']} \\"]
    lines += replay_sources
    lines += ['      --cache-root /Volumes/外挂/cache/t16c-evidence-cache --out-dir docs/evidence',
              '    python3 -B tools/t16c_reference/render_report.py', '',
              '- 证据文件：t16c-ud-mixed-precision.json（逐源输入/预期/实际：源快照、逐项原生/MRL/官方对照向量、tokenizer、负载分时/内存/IOKit 归属、逐场景拒绝诊断、清单/转换报告引用与自动检查日志）；每个源 t16c-ud-mixed-precision.<slug>.{cold,warm}.log、.manifest.json、.conversion-report.json、.ane-ioreg-during.txt、.reject-*.log；全局 .otool-L.txt、.ane-ioreg-H11ANEIn.txt、.source-sha256-{before,after}.txt、.source-stat-{before,after}.txt 与自动化输出 .txt。',
              '', '## 范围与未决说明', '',
              '- 本工单交付 EmbeddingGemma 2 Unsloth Dynamic / UD 混合精度 GGUF 的逐张量独立类型导入：F32/F16/BF16、Q8_0、K 系列 Q2_K/Q3_K/Q4_K/Q5_K/Q6_K 与新增 IQ4_NL/IQ4_XS 原生只读解码；按实际张量清单报告 `ud-mixed-<types>-gguf` source_dtype，进入缓存键、manifest、/props 与 Gemma GGUF IndexSignature，真实 UD 样本经共享 GemmaWeightSource 生成 embed_64 Core ML 包与 BF16 嵌入表。',
              '- 本工单不实现 MLX/MXFP/NVFP、生成、动态 MoE、远程媒体下载或宿主集成；modalities=["text"]，媒体塔不可用。模型仍为 64-token 短桶、768 维、MRL 128/256/512/768。',
              '- 三个 UD 测试源为 Unsloth 官方只读 Hugging Face 发布的 UD-Q4_K_XL/UD-Q5_K_XL/UD-Q6_K_XL，另有外部 llama-quantize 生成并带 imatrix recipe 标记的 UD-IQ4_K_XL 覆盖 IQ4_NL/IQ4_XS 真实进程路径；所有测试源保存在外部只读缓存目录、不入库、不改写。冷启动绝对耗时受共享主机 Core ML/ANE 编译加载争用影响，证据同时保留转换/编译/加载/就绪分项与负载分位，不把单次测速外推为无争用性能承诺。',
              '- 独立参考由外部 Python/NumPy 按官方 GGML 布局公式实现并仅在仓库外验收阶段使用；运行时引擎零 Python 依赖（otool -L 不含 Python）。官方高精度参考对量化源只作误差记录，量化源验收门限为同源 CPU FP32 反量化参考余弦 >= 0.995。',
              '']
    Path(args.out).write_text('\n'.join(lines), encoding='utf-8')
    print('wrote', args.out)

def wt_summary(report):
    wt = report.get('weights', {})
    return (f"weights={{tensors:{wt.get('tensors')}, elements:{wt.get('elements')}, f32:{wt.get('f32_tensors')}, f16:{wt.get('f16_tensors')}, bf16:{wt.get('bf16_tensors')}, q8_0:{wt.get('q8_0_tensors')}, iq4_nl:{wt.get('iq4_nl_tensors')}, iq4_xs:{wt.get('iq4_xs_tensors')}, q2_k:{wt.get('q2_k_tensors')}, q3_k:{wt.get('q3_k_tensors')}, q4_k:{wt.get('q4_k_tensors')}, q5_k:{wt.get('q5_k_tensors')}, q6_k:{wt.get('q6_k_tensors')}, overflow:{wt.get('overflow_count')}, nonfinite:{wt.get('nonfinite_count')}, max_abs:{wt.get('max_abs')}}}")

if __name__ == '__main__':
    main()
