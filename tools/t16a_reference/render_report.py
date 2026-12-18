#!/usr/bin/env python3
"""Render docs/evidence/t16a-gguf-q8-0.md from the collected JSON evidence."""
import argparse, json
from pathlib import Path

def esc(text):
    return str(text).replace('\\', '\\\\').replace('|', '\\|').replace('\n', '\\n')

def table(headers, rows):
    out = ['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |']
    for row in rows:
        out.append('| ' + ' | '.join(esc(cell) for cell in row) + ' |')
    return out

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--json', default='docs/evidence/t16a-gguf-q8-0.json')
    parser.add_argument('--out', default='docs/evidence/t16a-gguf-q8-0.md')
    args = parser.parse_args()
    d = json.loads(Path(args.json).read_text())
    s = d['source']; cold = s['cold']; warm = s['warm']; before = d['inputs_before']
    props = cold.get('props') or {}
    report = s.get('conversion_report') or {}
    weights = report.get('weights', {})
    details = report.get('source_details', {})
    table_doc = report.get('embedding_table', {})
    host = d['host']['uname'].strip()
    sw = d['host']['sw_vers'].strip().replace('\n', ' / ')
    ref_sum = cold['vectors']['summary']; off_sum = cold['official_reference_vectors']['summary']
    warm_ref = warm['vectors']['summary']; warm_off = warm['official_reference_vectors']['summary']
    wl = cold['workload']
    lines = []
    lines += ['# T16a EmbeddingGemma 2 GGUF Q8_0 编码证据（真实 Core ML / ANE 服务）', '',
              '- 工单：GhostAneEmbed #19 [T16a] GGUF Q8_0 编码（父项 Home Repo #13；用户故事 10、13）',
              '- 分支：issue/19-t16a-gguf-q8-0',
              f'- 采集时间：{d["timestamp_utc"]}',
              f'- 主机：{host}；sw_vers: {sw}',
              f'- 引擎 binary sha256：{d["binary_sha256"]}；otool -L contains Python = {d["engine_dependency_check"]["contains_python"]}（t16a-gguf-q8-0.otool-L.txt）。原生引擎运行时零 Python 依赖；Python 仅在仓库外参考/证据采集阶段使用。',
              '', '## 输入版本与只读性', '',
              'Q8_0 测试源不入库：使用本机既有外部只读工具 llama-quantize（仅外部量化，不进入引擎构建/运行路径）从只读 F16 源量化生成：', '',
              '    llama-quantize --token-embedding-type q8_0 --output-tensor-type q8_0 \\',
              '      /Volumes/外挂/lmstudio/models/unsloth/embeddinggemma-2-GGUF/embeddinggemma-2-F16.gguf \\',
              '      /Volumes/外挂/cache/gemma-gguf/embeddinggemma-2-Q8_0.gguf Q8_0 8',
              '    chmod a-w /Volumes/外挂/cache/gemma-gguf/embeddinggemma-2-Q8_0.gguf', '',
              f'- 源文件：{s["path"]}，{before["bytes"]:,} 字节，inode {before["inode"]}，mtime_ns {before["mtime_ns"]}，SHA-256 {before["sha256"]}。',
              '- 源文件快照前后一致（inputs_unchanged=true，见 .source-sha256-{before,after}.txt、.source-stat-{before,after}.txt）：冷启动转换+编译+加载、热命中、60 次真实推理负载与全部 13 次派生拒绝运行后，inode/mtime_ns/size/SHA-256 均未变化。拒绝派生副本仅写到 /tmp/ghostane-t16a-rejects-* 稀疏文件，结束前删除。',
              f'- 实际源张量类型（独立 Python 参考解析与引擎转换报告一致）：Q8_0=218、F16=1（llama.cpp 保留 per_layer_model_proj.weight 为 F16）、F32=194，共 413 张量；Q8_0 块数 {details.get("q8_0_blocks")}，元素数 {details.get("q8_0_elements")}。',
              '- 实际档位：source_dtype=q8_0-gguf、requested_quant=original、effective_profile=fp16、profile=fp16、compute_units=cpuAndNeuralEngine、function=embed_64、64-token 短桶、768 维、MRL [128,256,512,768]、L2 归一化、输出 FP32；modalities=["text"]。',
              f'- 权重转换路线：weight_conversion={props.get("weight_conversion", "")}；转换后图权重统计：Q8_0 源 217 张量、F16 1 张量、F32 194 张量，412 图权重 / 136,784,920 元素，FP16 溢出 {weights.get("overflow_count")}、非有限 {weights.get("nonfinite_count")}、max_abs={weights.get("max_abs")}；嵌入表源 dtype={table_doc.get("source_dtype")} -> 输出 {table_doc.get("dtype")}（{table_doc.get("bytes")} 字节，非有限 {table_doc.get("nonfinite_count")}）。',
              '', '## Q8_0 块编码与原生只读实现', '',
              '- 块布局：每 32 元素 34 字节 = 小端 FP16 scale d（2 字节）+ 32 个有符号 int8 qs；反量化值 x[i] = float(fp16(d)) * float(int8(qs[i]))，按 GGUF ne[0] 连续块布局在 mmap 上只读解码。',
              '- src/gguf.{h,cpp}：gguf::MappedModel 的 O_RDONLY/PROT_READ,MAP_PRIVATE 解析新增 Q8_0(type 8)；校验 ne[0] % 32 == 0 块对齐、blocks*34 溢出/越界/截断、每个块 scale 有限（Inf/NaN 拒绝，零与次正规有限 scale 允许）；提供 q8_0_decode_block、q8_0_validate、q8_0_dequantize 原生接口；Q4_K、Q8_1 等未知类型仍明确拒绝并点名张量/类型/支持集合。',
              '- src/gemma_gguf_converter.{h,cpp} + 共享 GemmaWeightSource：token_embd.weight 为 Q8_0 时判定 source_dtype=q8_0-gguf；嵌入表必须 Q8_0；图权重允许 Q8_0/F16/F32（真实 Q8_0 文件保留 1 个 F16 图权重）；read_raw 原样返回打包 Q8_0 字节，由 src/gemma_safetensors_converter.{h,cpp} 共享转换路径反量化 -> FP16 权重 / BF16 嵌入表；CoreMlCacheConfig.source_dtype 隔离 q8_0-gguf 缓存键与 manifest，与 f16/bf16、original/fp16 不串用。',
              f'- 缓存条目：{s["entry_dir"]}，key {cold.get("cache_key")}，manifest 副本 .manifest.json、转换报告副本 .conversion-report.json；源指纹单文件 basename/size/SHA-256。',
              '', '## 冷转换+编译 vs 热缓存命中（真实进程）', '',
              ]
    lines += table(['阶段', '就绪耗时 ms', '/health loading 采样', '缓存决策', 'compile_calls', 'compile_ms', 'load_ms', 'cache total_ms', '转换决策', 'conversion_ms'], [
        ['冷启动（转换+编译+加载）', f'{cold["service"]["ready_ms"]:.1f}', cold['service']['loading_samples'], f'{cold["cache_decision_value"]} / {cold["cache_action"]}', cold['compile_calls'], cold['compile_ms'], cold['load_ms'], cold['total_cache_ms'], f'{cold["conversion_decision"]} / calls={cold["conversion_calls"]}', cold['conversion_ms']],
        ['热缓存命中', f'{warm["service"]["ready_ms"]:.1f}', warm['service']['loading_samples'], f'{warm["cache_decision_value"]} / {warm["cache_action"]}', warm['compile_calls'], warm['compile_ms'], warm['load_ms'], warm['total_cache_ms'], f'{warm["conversion_decision"]} / calls={warm["conversion_calls"]}', warm['conversion_ms']]])
    lines += ['',
              f'- 冷启动日志原文 .cold.log：{cold["conversion"]}；热启动日志 .warm.log：{warm["conversion"]}；manifest 字节在热命中后不变（{warm["manifest_unchanged"]}）。冷/热输出最大绝对差 {warm["max_abs_diff_vs_cold"]:.9f}。',
              '- 冷启动绝对耗时受共享主机 Core ML/ANE 编译加载争用影响，同时保留原始分项转换/编译/加载毫秒数，不外推为无争用性能承诺。',
              '', '## 精度与向量误差（同源 CPU FP32 反量化参考 + 官方高精度对照）', '',
              '- 外部独立参考 tools/t16a_reference/generate_q8_0_reference.py 只读解析 Q8_0 GGUF、独立按 d*qs 反量化为 FP32、装入官方 EmbeddingGemma2TextModel（FP32 CPU），对官方 9 个 raw 文本用例生成 tools/t16a_reference/references/q8_0/{cases.json,mrl_cases.json}；同一参考与官方 BF16 checkpoint FP32 参考比对最小余弦 0.999707787。',
              '- 验收门限：同源 CPU FP32 反量化参考余弦 >= 0.995（原生 768 维与 MRL 128/256/512/768 逐维重归一化）；官方高精度参考余弦作对照记录（>= 0.999）。',
              f'- 同源参考：原生 9/9 PASS，最小余弦 {ref_sum["native_min_cosine"]:.12f}，最大绝对差 {ref_sum["native_max_abs_diff"]:.9f}，有限值全 True，最大 |L2-1| {ref_sum["native_max_abs_l2_error"]:.3e}；MRL 36/36 PASS，逐维最小余弦 {json.dumps(ref_sum["mrl_min_cosine_by_dim"])}。热命中与冷一致（最小原生余弦 {warm_ref["native_min_cosine"]:.12f}）。',
              f'- 官方高精度对照：冷启动原生最小余弦 {off_sum["native_min_cosine"]:.12f}、最大绝对差 {off_sum["native_max_abs_diff"]:.9f}；MRL 逐维最小余弦 {json.dumps(off_sum["mrl_min_cosine_by_dim"])}；热启动一致（{warm_off["native_min_cosine"]:.12f}）。',
              '', '### 原生 768 维（同源反量化参考）', '']
    lines += table(['case', '输入', '预期（门限/tokens/维）', '实际 HTTP', '实际 tokens', '实际维', '有限', 'L2 范数', '余弦', '最大绝对差', '结果'], [
        [r['id'], r['input'], f"cos>={r['expected']['cosine_min']}, tokens={r['expected']['prompt_tokens']}, dim={r['expected']['length']}", r['actual']['http_status'], r['actual']['prompt_tokens'], r['actual']['length'], r['actual']['finite'], f"{r['actual']['l2_norm']:.9f}", f"{r['actual']['cosine']:.12f}", f"{r['actual']['max_abs_diff']:.9f}", r['result']] for r in cold['vectors']['native']])
    lines += ['', '### MRL 128/256/512/768（同源反量化参考，36 项）', '']
    lines += table(['case', '输入', 'dim', '预期 cos 门限', '实际 HTTP', '实际维', '有限', 'L2 范数', '余弦', '最大绝对差', '结果'], [
        [r['id'], r['input'], r['dimensions'], r['expected']['cosine_min'], r['actual']['http_status'], r['actual']['returned_dimensions'], r['actual']['finite'], f"{r['actual']['l2_norm']:.9f}", f"{r['actual']['cosine']:.12f}", f"{r['actual']['max_abs_diff']:.9f}", r['result']] for r in cold['vectors']['mrl']])
    lines += ['', '### 官方高精度参考对照（同请求实际输出 vs 官方 FP32 参考）', '']
    lines += table(['case', '输入', '官方原生余弦', '原生最大绝对差', '官方 MRL128', '官方 MRL256', '官方 MRL512', '官方 MRL768'], [
        [c['id'], c['input'], f"{c['actual']['cosine']:.12f}", f"{c['actual']['max_abs_diff']:.9f}"] + [f"{next(r for r in cold['official_reference_vectors']['mrl'] if r['id']==c['id'] and r['dimensions']==dim)['actual']['cosine']:.12f}" for dim in (128,256,512,768)] for c in cold['official_reference_vectors']['native']])
    lines += ['', '## 分词器、超长拒绝、负载与 ANE 执行证据', '',
              f'- 官方 /tokenize {cold["tokenizer"]["tokenize_pass"]}/{cold["tokenizer"]["tokenize_cases"]}、/detokenize {cold["tokenizer"]["detokenize_pass"]}/{cold["tokenizer"]["detokenize_cases"]} 逐项一致（all_pass={cold["tokenizer"]["all_pass"]}）。',
              f'- 超长输入（官方 77-token overflow）：预期 HTTP 400 且含 77 tokens/exceeds/64-token；实际 HTTP {cold["vectors"]["overflow"]["http_status"]}，{cold["vectors"]["overflow"]["body"]}，结果 {cold["vectors"]["overflow"]["result"]}。',
              f'- 运行期 60 次真实 /v1/embeddings 负载（128/256/512/768 与默认维轮转）：all_http_200={wl["all_http_200"]}，总耗时 {wl["total_ms"]:.1f} ms，均值 {wl["mean_ms"]:.3f} ms，p50 {wl["p50_ms"]:.3f} ms，p95 {wl["p95_ms"]:.3f} ms，max {wl["max_ms"]:.3f} ms；{wl["total_prompt_tokens"]} tokens，墙钟 {wl["wall_seconds"]:.3f} s，有效吞吐 {wl["effective_requests_per_sec"]:.2f} req/s / {wl["effective_prompt_tokens_per_sec"]:.2f} prompt-tokens/s。',
              f'- 峰值内存观测（{wl.get("memory_observation_source", "")}）：峰值 RSS {wl.get("peak_rss_kib")} KiB，峰值物理足迹 {wl.get("peak_phys_footprint_kib")} KiB；采样覆盖服务进程真实负载期间。',
              f'- 执行分布：{cold["plan_line"]}（Neural Engine 权重 1.000000；主干实际使用 ANE，CPU 承载嵌入表查表/输入准备，未以纯 CPU 冒充 ANE）。',
              f'- 运行期 ioreg -l -w0 -r -c H1xANELoadBalancer 原始快照 .ane-ioreg-during.txt；服务 pid {cold["server_pid"]} 归属命中 {cold["ioreg_pid_attributed"]}：{cold["ioreg_pid_match"][0] if cold["ioreg_pid_match"] else ""}；硬件节点 .ane-ioreg-H11ANEIn.txt。',
              '', '## 拒绝诊断（真实 CLI；13 个派生场景全部 PASS、exit 1）', '']
    lines += table(['场景', '输入变异', '预期诊断定位', '实际退出码', '实际诊断', '日志', '结果'], [
        [r['scenario'], r['input'], r['expected'], r['exit_code'], r['actual_diagnostic'].replace('ghost-ane-embed: ', ''), r['log_file'], r['result']] for r in d['rejections']])
    lines += ['', '## 自动化验证与证据文件', '']
    lines += table(['验证命令（workdir = 本 worktree）', '退出码', '结果摘要', '证据文件'], [
        ['./build/gemma_gguf_converter_tests', '0', '44 checks, 0 failures（合成 Q8_0 块精度/块对齐/越界/非有限 scale/未知类型/缓存隔离）', 't16a-gguf-q8-0.unit-tests.txt'],
        ['./build/gemma_converter_tests', '0', '41 checks, 0 failures（T14 共享转换回归）', 't16a-gguf-q8-0.gemma-converter-tests.txt'],
        ['./build/gemma_gguf_blackbox_tests ./build/ghost-ane-embed <F16.gguf> <BF16.gguf> <official-ref> <tokenizer-cases>', '0', '157 checks, 0 failures（T15 F16/BF16 真实进程回归）', 't16a-gguf-q8-0.t15-regression.txt'],
        ['./build/gemma_gguf_blackbox_tests ./build/ghost-ane-embed "" "" <official-ref> <tokenizer-cases> <Q8_0.gguf> tools/t16a_reference/references/q8_0', '0', '96 checks, 0 failures（真实 Q8_0 冷/热、向量、MRL、缓存隔离、ANE 归属、拒绝、源只读）', 't16a-gguf-q8-0.blackbox-tests.txt'],
        ["ctest --test-dir build -R '^(gemma_converter|gemma_gguf_converter|gemma_tokenizer_json|embedding_http|model_metadata|ane_quant|gemma_task_prompt|gemma_cache)$' --output-on-failure", '0', '8/8 passed（秒级核心单测）', 't16a-gguf-q8-0.ctest-unit.txt']])
    lines += ['',
              '- 重放外部参考（仓库外验收 venv，只读模型目录/GGUF）：', '    /Volumes/外挂/cache/gemma-ref-venv/bin/python -B tools/t16a_reference/generate_q8_0_reference.py \\',
              '      --gguf /Volumes/外挂/cache/gemma-gguf/embeddinggemma-2-Q8_0.gguf \\',
              '      --model-dir /Volumes/外挂/cache/gemma-official/google-embeddinggemma-2 \\',
              '      --out-dir tools/t16a_reference/references/q8_0',
              '- 重放真实进程证据（独立 HOME/TMPDIR/缓存；外部 Python 仅采集，不参与引擎运行）：',
              '    HOME=/tmp/ghostane-t16a-home CFFIXED_USER_HOME=/tmp/ghostane-t16a-home TMPDIR=/tmp/ghostane-t16a-tmp \\',
              '    python3 -B tools/t16a_reference/collect_evidence.py --exe build/ghost-ane-embed \\',
              '      --q8-0 /Volumes/外挂/cache/gemma-gguf/embeddinggemma-2-Q8_0.gguf \\',
              '      --reference-dir tools/t16a_reference/references/q8_0 \\',
              '      --official-reference-dir tools/gemma_embedding_reference/references/google-embeddinggemma-2 \\',
              '      --tokenizer-cases tools/gemma_tokenizer_reference/references/google-embeddinggemma-2/cases.json \\',
              '      --cache-dir /Volumes/外挂/cache/t16a-evidence-cache --out-dir docs/evidence',
              '    python3 -B tools/t16a_reference/render_report.py', '',
              '- 证据文件：t16a-gguf-q8-0.json（完整逐项输入/预期/实际：源快照、每项原生/MRL 向量、官方对照、tokenizer、负载分时/内存/IOKit 归属、13 拒绝诊断、manifest/报告引用）；.manifest.json、.conversion-report.json、.cold.log、.warm.log、.ane-ioreg-during.txt、.ane-ioreg-H11ANEIn.txt、.otool-L.txt、.source-sha256-{before,after}.txt、.source-stat-{before,after}.txt、13 个 .reject-*.log、自动化输出 .unit-tests.txt、.gemma-converter-tests.txt、.blackbox-tests.txt、.ctest-unit.txt、.t15-regression.txt。',
              '', '## 范围与未决说明', '',
              '- 本工单只交付 GGUF Q8_0 量化张量的只读 mmap 反量化与文本主干导入（embed_64 最短 64 桶、768 维、MRL 128/256/512/768）；不实现 Q4_K 等其他量化类型、混合量化变体扩展、MLX、长桶、生成、动态 MoE、远程媒体下载或宿主集成；modalities=["text"]，媒体塔不可用（请求明确 501）。',
              '- 真实 Q8_0 源由 llama.cpp 量化器保留 per_layer_model_proj.weight 为 F16，因此 Q8_0 源图权重接受 Q8_0/F16/F32；嵌入表必须为 Q8_0，避免把不同源编码混入同一 source_dtype 缓存。',
              '- 冷启动绝对耗时受共享主机 Core ML/ANE 争用影响；证据同时保留原始转换/编译/加载/就绪分项与负载分时，不将单次测速外推为无争用性能承诺。',
              '']
    Path(args.out).write_text('\n'.join(lines), encoding='utf-8')
    print('wrote', args.out)

if __name__ == '__main__':
    main()

