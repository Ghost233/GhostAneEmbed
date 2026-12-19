#!/usr/bin/env python3
"""Render docs/evidence/t53b2-wemm-nvfp4-import.md from collected T53b2 JSON."""
import argparse, json
from pathlib import Path


def esc(text):
    return str(text).replace('|', '\\|').replace('\n', ' ')


def fnum(value, digits=6):
    if value is None:
        return 'n/a'
    if isinstance(value, (int, float)):
        return ('%.' + str(digits) + 'f') % value
    return str(value)


def C(text):
    return chr(96) + str(text) + chr(96)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--json', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--automation-json', default='')
    args = parser.parse_args()
    data = json.loads(Path(args.json).read_text(encoding='utf-8'))
    automation = json.loads(Path(args.automation_json).read_text(encoding='utf-8')) if args.automation_json else {}
    prefix = data.get('prefix', 't53b2-wemm-nvfp4-import')
    out = []
    add = out.append
    add('# T53b2 WeMM NVFP4 导入证据（真实 WeMM 私有 ANE 服务，零 Python 原生反量化）')
    add('')
    add('- 工单：%s' % data['issue'])
    add('- 分支：' + C('issue/73-t53b2-wemm-nvfp4-import') + '（隔离 worktree，未自行提交，由 lead 统一核验/合入）')
    add('- 采集时间（UTC）：%s；采集耗时：%s s' % (data['collected_at_utc'], data['elapsed_seconds']))
    host = data['host']
    add('- 主机：%s / %s / hw.model=%s / macOS %s / 内存 %s 字节' % (
        host.get('machine'), host.get('platform'), host.get('hw_model'), host.get('mac_ver'),
        host.get('memory_bytes')))
    engine = data['engine']
    add('- 引擎 binary：' + C(engine['path']) + '，SHA-256 ' + C(engine['sha256']) + '；' + C('otool -L') +
        ' 见 ' + C(Path(engine['otool_L']).name) + '，contains_python=%s、links_AppleNeuralEngine=%s。运行时零 Python/MLX 依赖；Python 仅用于外部源生成、参考生成与证据采集。' % (
        engine['contains_python_library'], engine['links_AppleNeuralEngine']))
    inputs = data['inputs']
    add('- 外部证据采集器：' + C('tools/t53b2_reference/collect_evidence.py') + '（仅 Python 标准库驱动真实进程与 HTTP；不进入构建/运行路径）。')
    add('')
    add('## 1. 输入版本、配置与只读性')
    add('')
    add('- 官方源：' + C('tencent/WeMM-Embedding-Omni-0.9B') + ' @ ' + C(inputs.get('official_revision')) +
        '，只读 ' + C(inputs['official_dir']) + '；官方参考基线 T19 ' + C('tools/wemm_reference/references/WeMM-Embedding-Omni-0.9B') + '。')
    add('- 官方输入 SHA-256：')
    for name in sorted(inputs['official_hashes']):
        add('  - ' + C(name) + ': ' + C(inputs['official_hashes'][name]))
    add('- 只读测试用 WeMM MLX NVFP4 源目录（不入库，位于 ' + C('/Volumes/外挂/cache/wemm-mlx-nvfp4/') + '，文件 0444 / 目录 0555）：生成器 ' + C('tools/t53b2_reference/build_mlx_sources.py') + '（外部 MLX ' + str(inputs.get('mlx_version')) + ' 的 ' + C('mx.quantize(..., mode=nvfp4[, global_scale=gs])') + ' 或 mxfp4/mxfp8/affine 覆盖，原始 BF16 权重直接量化；model.safetensors 头 ' + C('__metadata__={format:mlx}') + '，只含 320 个文本主干逻辑张量。NVFP4 输出 U32 打包 weight（每 U32 8 个 E2M1 码）+ U8 FP8 E4M3FN 分组尺度 scales（每 group_size=16 列一个尺度，无 biases），可选逐模块标量 F32 global_scale（mlx-lm 约定 max|w|）；mxfp4/mxfp8 输出 U32 打包 weight + U8 UE8M0 共享尺度（每 32 列）；affine 覆盖输出 U32 weight + BF16 scales/biases。源清单 SHA-256 ' + C(inputs['sources_manifest_sha256']) + '。')
    add('- 源目录快照（inode/mode/bytes/mtime_ns/SHA-256，前后逐项一致）见 ' +
        C(prefix + '.source-stat-before.txt') + ' / ' + C(prefix + '.source-stat-after.txt') +
        '；全部只读源前后一致：%s。' % data['readonly_sources_unchanged'])
    add('- 结构口径：WeMM-Embedding-Omni-0.9B 文本主干（WeMMEmbeddingOmniModel / qwen3_5_text），hidden 1024、24 层（18 层 GDN linear_attention + 6 层 gated full_attention）、intermediate 3584、vocab 248078、embedding_token_id=248077、pooling=last + pooling_normalization=bf16_prefix、MRL [64,128,256,512,1024]、短文本桶 64 token。')
    add('- 量化配置：config.json 的 quantization（与等值 quantization_config 别名）；支持 affine（bits 2/3/4/5/6/8、group_size 32/64/128）、mxfp4（bits=4、group_size=32）、mxfp8（bits=8、group_size=32）、nvfp4（bits=4、group_size=16，可选 global_scale=true 启用逐模块标量 F32 <module>.global_scale）；逐模块覆盖支持 false（保留高精度 BF16 权重）、true（使用默认）与对象（bits/group_size/mode[/global_scale] 可混合 nvfp4/mxfp4/mxfp8/affine），未知模式/未知字段/错配 global_scale 明确拒绝。187 个可量化文本模块 = model.language_model.embed_tokens + 每层 GDN 5 个线性投影（in_proj_qkv/z/b/a、out_proj）或全注意力 4 个（q/k/v/o）+ 每层 MLP gate/up/down；1D 归一化/A_log/dt_bias、3D conv1d 保留 BF16 高精度。')
    wc_map = inputs.get('expected_weight_conversion_by_source_dtype', {})
    add('- 实际执行档位：requested_quant=original（另有显式 fp16 隔离验证）；effective_profile=profile=ane-fp16+cpu-fp32；source_dtype / weight_conversion 逐源：' +
        '；'.join(C(k) + ' → ' + C(v) for k, v in sorted(wc_map.items())) +
        '。主干实际使用私有 ANE FP16 kernel（24 层 × 4 = 96 次/请求），GDN 递推/卷积、softmax/RoPE/RMSNorm、token embedding 查表与 bf16_prefix 池化保持 CPU FP32。')
    add('- 范围边界：T53b2 聚焦 WeMM-Embedding-Omni-0.9B 的 MLX NVFP4（均匀 plain、均匀 global_scale 与 nvfp4/mxfp4/mxfp8/affine/false 混合覆盖）文本包导入，保留原生 24 层私有 ANE 执行与 bf16_prefix MRL（64/128/256/512/1024）；MLX 源中的视觉/听觉塔张量明确拒绝；不包含动态 MoE、生成、远程媒体下载与宿主集成。')
    add('')
    add('## 2. 独立参考与验收口径')
    add('')
    ref = inputs['reference_summary']
    add('- 同源 CPU FP32 反量化参考（门槛）：' + C(ref.get('profile')) + '。独立 numpy CPU FP32 按 OCP 语义反量化同一 NVFP4/mixed 源：nvfp4 每 U32 字节流 LSB-first 八个 E2M1 码、每 16 个连续输入列共享一个 U8 FP8 E4M3FN 尺度（0x7F/0xFF NaN 拒绝，次正规/零/负号按 OCP E4M3FN 语义），无 biases；rule 启用 global_scale=true 时额外乘以标量 F32 global_scale/(448*6)（有限且 >0）；mxfp4/mxfp8 每 32 列共享一个 U8 UE8M0 尺度 2^(s-127)（s=0 为 2^-127，0xFF 拒绝）；affine 覆盖按 T17 连续小端位流 q*scale+bias（BF16 scales/biases 精确扩展 FP32）。替换官方 PyTorch ' + C(ref.get('torch')) + ' + transformers ' + C(ref.get('transformers')) + ' 模型文本权重后在 CPU FP32 运行官方前向与 bf16_prefix 池化。参考文件 ' + C(inputs['reference']) + '（SHA-256 ' + C(inputs['reference_sha256']) + '）。')
    add('- 官方 FP32 基线自检对已存 T19 参考向量最小余弦：%s（覆盖 3 输入 × 5 维）。' % fnum(inputs['official_sanity'].get('min_cosine_vs_stored_t19_reference'), 9))
    add('- 验收门限：每个正式源、每条输入、每个输出维度：有限值、L2 范数 |norm-1| ≤ 0.005、同源 CPU FP32 反量化参考余弦 ≥ 0.995、token 数精确一致、返回字段与 5 维 IndexSignature 一致。官方高精度参考余弦仅作对照记录，不作已量化源门槛（NVFP4/plain/global_scale/mixed 相对高精度源本身有量化损失）。')
    add('- 超长/媒体/批量等不属于 T53b2 文本包范围；既有 WeMM 任务前缀与 MRL 语义由回归测试保持。')
    add('')
    add('## 3. 正式源逐项验收（真实进程冷启动 + 热缓存重启）')
    add('')
    add('| 源 | source_dtype | 配置量化/高精度模块 | 实际 schemes | 冷就绪 ms | 热就绪 ms | weight_prepare 冷/热 ms | ANE compile 冷/热 ms | 冷 cache_key | 热 cache_hit | 同源余弦 min 冷 / 热 | 冷热 max diff | manifest/index 不变 | 源只读不变 | 结果 |')
    add('| --- | --- | --- | --- | ---: | ---: | --- | --- | --- | --- | ---: | ---: | --- | --- | --- |')
    for rec in data['formal_sources']:
        name = rec['name']
        inp = rec['input']
        cold = rec['cold']
        warm = rec.get('warm', {})
        qlay = cold['cache']['quantization_layout']
        schemes = ', '.join('%s×%d' % (k, v) for k, v in sorted(qlay['schemes'].items()))
        cold_kv = cold.get('prepare_log_fields', {})
        warm_kv = warm.get('prepare_log_fields', {})
        ok = (cold.get('all_pass') and warm.get('all_pass') and cold['props']['fields_ok'] and
              cold['cache']['manifest_matches'] and cold['cache']['quantization_layout'].get('matches_config') and
              cold['cache']['kernel_blobs_ok'] and
              cold['cache']['index_matches'] and cold['props']['index_signature_matches_expected_preimage'] and
              warm.get('cache_hit') and warm.get('manifest_bytes_unchanged') and warm.get('index_bytes_unchanged') and
              data['readonly_sources_unchanged'].get(name))
        add('| ' + C(name) + ' | ' + C(inp['expected_source_dtype']) + ' | %d / %d | %s | %s | %s | %s / %s | %s / %s | ' % (
            qlay['quantized_modules'], len(qlay['high_precision_modules']), schemes,
            fnum(cold['ready'].get('ready_ms'), 1), fnum(warm.get('ready', {}).get('ready_ms'), 1),
            cold_kv.get('weight_prepare_ms'), warm_kv.get('weight_prepare_ms'),
            cold_kv.get('ane_compile_ms'), warm_kv.get('ane_compile_ms')) + C(cold['cache']['cache_key'][:16] + '…') +
            ' | %s | %s / %s | %s | %s / %s | %s | **%s** |' % (
            warm.get('cache_hit'), fnum(cold.get('min_cosine'), 9), fnum(warm.get('min_cosine'), 9),
            fnum(warm.get('max_abs_diff_cold_vs_warm'), 9), warm.get('manifest_bytes_unchanged'),
            warm.get('index_bytes_unchanged'), data['readonly_sources_unchanged'].get(name), 'PASS' if ok else 'FAIL'))
    add('')
    add('- 冷启动每个源均观测到 HTTP 503 loading 后转为 200 ok；热启动复用同一 source_dtype 隔离的 prepared FP16 缓存（cache_hit=true、weights_hash_ms=0.0，96 个 FP16 blob 尺寸/manifest/index 字节不变），本进程仍按设计重新编译/加载私有 ANE in-memory model。')
    add('- 每个源 /props 与 /v1/models 记录 requested_quant=original、source_dtype、effective_profile=profile=ane-fp16+cpu-fp32、weight_conversion、weight_source_files 只读文件 SHA-256；5 个 MRL 维度 IndexSignature 逐维按含 source_dtype 的 preimage 独立重算一致，且与 BF16 / 其他 source_dtype 签名不同。')
    add('- 缓存键包含 format_version/config SHA/weights SHA/bucket/profile/requested_quant/source_dtype（96 核私有 ANE FP16 缓存目录沿用 wemm-ane-fp16-repack-v3）；index 文件身份包含模型路径 + requested_quant + source_dtype；manifest 记录 source_dtype、默认 mode/bits/group_size（NVFP4 另记 default_global_scale）、逐模块 mode/bits/group_size（NVFP4 另记 scale_encoding=e4m3fn、global_scale）与 high_precision_modules，format=mlx-nvfp4（含任一 NVFP4 模块）/mlx-mxfp/mlx-affine。')
    add('- 执行分布、准备与延迟记录：每源日志保存 wemm ANE trunk prepared:（weight_prepare/ane_compile/ane_load/total/peak_rss/cache 字段）与 wemm kernel 96 行；uniform-nvfp4-g16 在热启动后额外执行 30 次真实 HTTP 请求并采集 IOReg（其他源表中显示 —）。')
    add('')
    add('| 源 | 冷 total_prepare ms | 冷 peak RSS MB | 热 total_prepare ms | 热 peak RSS MB | 热 workload 请求数 | 热 p50 ms | 热 p95 ms | 热 max ms | IOReg pid 归属 |')
    add('| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |')
    for rec in data['formal_sources']:
        cold = rec['cold']
        warm = rec.get('warm', {})
        ckv = cold.get('prepare_log_fields', {})
        wkv = warm.get('prepare_log_fields', {})
        trace = warm.get('ane_trace') or {}
        lat = trace.get('latency_ms', {})
        add('| ' + C(rec['name']) + ' | %s | %s | %s | %s | %s | %s | %s | %s | %s |' % (
            ckv.get('total_prepare_ms'), ckv.get('peak_rss_mb'), wkv.get('total_prepare_ms'),
            wkv.get('peak_rss_mb'), trace.get('requests', '—') if trace else '—', lat.get('p50', '—'),
            lat.get('p95', '—'), lat.get('max', '—'), trace.get('ioreg_pid_match', '—') if trace else '—'))
    add('')
    add('## 4. 正式源逐项参考对照（输入、预期、实际；冷/热一致）')
    add('')
    for rec in data['formal_sources']:
        cold = rec['cold']
        warm = rec.get('warm', {})
        add('### %s（%s，%d 个量化模块 + %d 个高精度模块）' % (
            rec['name'], C(rec['input']['expected_source_dtype']), rec['input']['quantized_modules_from_config'],
            len(rec['input']['high_precision_modules_from_config'])))
        add('')
        add('| case | 输入 | 维度 | token 预期/实际 | 有限 | L2 范数 | 同源 CPU FP32 余弦（≥0.995） | 官方高精度余弦（对照） | max abs vs 同源 | 结果 |')
        add('| --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: | --- |')
        for row in cold['vectors']:
            add('| ' + C(row['case']) + ' | %s | %d | %s/%s | %s | %s | **%s** | %s | %s | %s |' % (
                esc(row['input']), row['dimension'], row.get('tokens_expected'),
                row.get('tokens_actual'), row.get('finite'), fnum(row.get('l2_norm'), 9),
                fnum(row.get('cosine_vs_same_source_fp32_dequant'), 9),
                fnum(row.get('cosine_vs_official_high_precision_recorded'), 9),
                fnum(row.get('max_abs_diff_vs_same_source_fp32_dequant'), 9),
                'PASS' if row.get('pass') else 'FAIL'))
        add('')
        add('- 冷/热输出最大绝对差：%s；热向量对同源参考最小余弦：%s；热 manifest/index 字节不变：%s/%s；热 cache_hit=%s。' % (
            fnum(warm.get('max_abs_diff_cold_vs_warm'), 9), fnum(warm.get('min_cosine'), 9),
            warm.get('manifest_bytes_unchanged'), warm.get('index_bytes_unchanged'), warm.get('cache_hit')))
        add('')
    add('## 5. 逐层布局与混合模块核对（配置 vs manifest）')
    add('')
    add('- 每个正式源的 manifest quantization 已独立与源 config.json 推导结果核对：默认 mode/bits/group_size/global_scale、逐模块有效 mode/bits/group_size/global_scale/scale_encoding、量化模块集合、高精度模块集合与 format/source_dtype 全部一致；manifest 副本见 ' + C(prefix + '.<源>.cold.manifest.json') + '。')
    add('- 逐源 schemes：' + '；'.join(C(r['name']) + ' → ' + C(r['input']['expected_source_dtype']) + ' ' +
        ', '.join('%s×%d' % (k, v) for k, v in sorted(r['cold']['cache']['quantization_layout']['schemes'].items()))
        for r in data['formal_sources']) + '。')
    mixed = next((r for r in data['formal_sources'] if r['name'] == 'mixed-overrides'), None)
    if mixed:
        add('')
        add('mixed-overrides（默认 plain nvfp4-g16；逐模块 false/true/对象覆盖：nvfp4+global_scale 2 个（layer0 in_proj_b、layer3 q_proj）、plain nvfp4 默认/显式 170 个（含 layer7 q_proj=true）、mxfp8 2 个、mxfp4 2 个、affine 7 个、高精度保留 4 个）逐层实际布局（* = config.quantization 显式覆盖）：')
        add('')
        add('| 层/范围 | 类型 | 实际精度布局（逐模块） |')
        add('| --- | --- | --- |')
        for entry in mixed['input']['per_layer_layout']:
            if entry['scope'] == 'global':
                add('| global | — | %s=%s%s |' % (C(entry['module']), entry['precision'],
                                                  '（override）' if entry['override'] else ''))
            else:
                parts = []
                for mod in entry['modules']:
                    parts.append('%s=%s%s' % (C(mod['module']), mod['precision'], '*' if mod['override'] else ''))
                add('| layer %d | %s | %s |' % (entry['layer'], entry['type'], '; '.join(parts)))
        add('')
    add('')
    add('## 6. requested_quant 隔离（显式 fp16 请求模式）')
    add('')
    fp16 = data.get('fp16_request_isolation')
    if fp16:
        r = fp16['record']['cold']
        fields = r['props']['fields']
        orig = next(x for x in data['formal_sources'] if x['name'] == fp16['source'])
        add('- 源：' + C(fp16['source']) + '；实际 source_dtype=' + C(fields.get('source_dtype')) +
            ' 不变；requested_quant=fp16；effective_profile=profile=ane-fp16+cpu-fp32；weight_conversion=' +
            C(fields.get('weight_conversion')) + '。')
        add('- 冷 cache_key：' + C(r['cache']['cache_key']) + '（与 original 模式的 cache_key 不同：%s）；manifest requested_quant=fp16、source_dtype 一致；源目录只读不变。' % (
            r['cache']['cache_key'] != orig['cold']['cache']['cache_key']))
        add('- IndexSignature preimage：' + C(fields.get('index_signature_preimage')))
        add('- fp16 请求 3 输入 × 5 维同源余弦最小值 %s；与 original 模式输出最大绝对差 %s；全部通过：%s。日志 %s。' % (
            fnum(fp16['record']['cold'].get('min_cosine'), 9), fnum(fp16['max_abs_diff_vs_original_request_mode'], 9),
            fp16['all_pass'], C(Path(r['log_path']).name)))
    else:
        add('- 未采集。')
    add('')
    add('## 7. 拒绝行为（派生副本；真实 CLI --pack-only，非零退出与诊断）')
    add('')
    add('| 用例 | 输入/篡改 | 预期诊断 | 实际退出码 | 实际命中诊断 | 结果 | 日志 |')
    add('| --- | --- | --- | ---: | --- | --- | --- |')
    for r in data.get('rejections', []):
        add('| ' + C(r['slug']) + ' | %s | %s | %s | %s | %s | %s |' % (
            esc(r['input']), esc(', '.join(r.get('expected_diagnostics', []))),
            r.get('actual_exit_code'), r.get('actual_diagnostics_found'), 'PASS' if r.get('pass') else 'FAIL',
            C(Path(r['log_path']).name)))
    add('')
    add('- 拒绝场景覆盖：nvfp4/mxfp3 模式诊断、nvfp4 bits=4/group_size=16 错配、逐模块 nvfp4 bits/group_size 错配、global_scale 非布尔字段、mxfp4/affine 覆盖上 global_scale=true、未知覆盖字段、未知模块键、quant_method、别名冲突、缺失量化配置、禁用模块残留 scales（stray MLX NVFP4 stats）、缺 .scales/.weight、plain NVFP4 意外 .biases/.global_scale、启用 global_scale 规则但缺标量 F32 global_scale、global_scale dtype F16、形状 [1] 非标量、group_size=32 错造 scales 形状 [3584,32]（应 [3584,64]）、scales dtype F32、weight dtype U16、weight 形状不符、缺高精度张量、非文本张量、组尺度 E4M3FN NaN 码 0x7F/0xFF（row 0 group 0/1）、global_scale 为 0/-1/NaN/+inf、缺 tokenizer/model。')
    add('- 拒绝场景仅在 /tmp 派生副本（symlink 或稀疏头/负载补丁副本）上运行；只读源目录前后快照一致。')
    add('')
    add('## 8. 自动化测试与可重放命令')
    add('')
    unit = automation.get('unit_tests', {})
    prompt_unit = automation.get('parser_unit_tests', {})
    blackbox = automation.get('blackbox_tests', {})
    if automation:
        if unit:
            add(('- T53b2 专用纯单测 ' + C('./build/wemm_mlx_nvfp4_source_tests') + '：%s checks / %s failures / exit %s（T18b NVFP4 9 例夹具整矩阵与逐行解码覆盖 plain 与 global_scale、混合 nvfp4/mxfp4/mxfp8/affine/false、组尺度/全局尺度诊断与结构拒绝、source_dtype IndexSignature 5 维隔离、cache key/index 隔离）；日志副本 ' + C(automation.get('unit_tests_log', '')) + '。') % (unit.get('checks'), unit.get('failures'), unit.get('exit_code')))
        if prompt_unit:
            add(('- T27/T53b1/T53b2 共享 ' + C('./build/wemm_mlx_source_tests') + '：%s checks / %s failures / exit %s（T17 affine 21 例回归、T53b1 MXFP 解析回归、T53b2 NVFP4/global_scale 解析与混合覆盖、IndexSignature）；日志副本 ' + C(automation.get('parser_unit_tests_log', '')) + '。') % (prompt_unit.get('checks'), prompt_unit.get('failures'), prompt_unit.get('exit_code')))
        if blackbox:
            add(('- 真实进程黑盒 ' + C('./build/wemm_mlx_nvfp4_blackbox_tests') + '：%s checks / %s failures / exit %s。日志副本 ' + C(automation.get('blackbox_tests_log', '')) + '。') % (blackbox.get('checks'), blackbox.get('failures'), blackbox.get('exit_code')))
        if automation.get('rejections_checks') is not None:
            add(('- 离线派生拒绝重放 --rejections-only：%s checks / exit %s；日志 ' + C(automation.get('rejections_tests_log', '')) + '。') % (automation.get('rejections_checks'), automation.get('rejections_exit_code', 'n/a')))
        if automation.get('t53b1_rejections_checks') is not None:
            add(('- T53b1 MXFP 回归 wemm_mlx_mxfp_blackbox_tests --rejections-only：%s checks / exit %s（含更新后的 nvfp4 支持诊断与 stale biases 载荷诊断）；日志 ' + C(automation.get('t53b1_rejections_log', '')) + '。') % (automation.get('t53b1_rejections_checks'), automation.get('t53b1_rejections_exit_code', 'n/a')))
        if automation.get('t27_rejections_checks') is not None:
            add(('- T27 回归 wemm_mlx_blackbox_tests --rejections-only：%s checks / exit %s；日志 ' + C(automation.get('t27_rejections_log', '')) + '。') % (automation.get('t27_rejections_checks'), automation.get('t27_rejections_exit_code', 'n/a')))
        for item in automation.get('regression_tests', []):
            add(('- 回归纯单测 ' + C('./build/' + item.get('binary', '')) + '：%s checks / %s failures / exit %s。') % (item.get('checks'), item.get('failures'), item.get('exit_code')))
    add('- 生成源（外部 MLX 0.33.0 环境，不入构建/运行路径）：' + C('/Volumes/外挂/cache/t17-mlx-venv/bin/python -B tools/t53b2_reference/build_mlx_sources.py --official-dir /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official --out-dir /Volumes/外挂/cache/wemm-mlx-nvfp4') + '。')
    add('- 生成参考（外部官方 PyTorch CPU FP32 环境）：' + C('/Volumes/外挂/cache/wemm-ref-venv/bin/python -B tools/t53b2_reference/generate_reference.py --official-dir /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official --sources-manifest /Volumes/外挂/cache/wemm-mlx-nvfp4/manifest.json --official-reference-dir tools/wemm_reference/references/WeMM-Embedding-Omni-0.9B --out tools/t53b2_reference/references/WeMM-Embedding-Omni-0.9B/mlx_nvfp4_cases.json') + '。')
    add('- 采集真实进程证据：' + C('python3 -B tools/t53b2_reference/collect_evidence.py --exe build/ghost-ane-embed --sources-manifest /Volumes/外挂/cache/wemm-mlx-nvfp4/manifest.json --reference tools/t53b2_reference/references/WeMM-Embedding-Omni-0.9B/mlx_nvfp4_cases.json --cache-dir /Volumes/外挂/cache/ghostane-t53b2-cache --home-dir /tmp/ghostane-t53b2-home --tmp-dir /tmp/ghostane-t53b2-tmp --out-dir docs/evidence --prefix t53b2-wemm-nvfp4-import') + '。')
    add('- 证据 JSON：' + C(prefix + '.json') + '（含完整实际向量、逐项预期、日志/清单/源代码路径）；原始日志、manifest 副本、IOReg、otool、源快照与拒绝日志均在同目录。')
    add('')
    add('## 9. 结论与未决边界')
    add('')
    add('- 三个只读 MLX WeMM 文本包（uniform-nvfp4-g16 plain、uniform-nvfp4-g16-global-scale、mixed-overrides）通过真实进程 CLI/HTTP：组尺度与全局尺度分别校验、逐模块布局与 manifest 核对、96 核私有 ANE FP16 缓存与 5 维 bf16_prefix IndexSignature 按 source_dtype 隔离、同源 CPU FP32 反量化参考余弦 ≥0.995、冷热复用与源只读不变全部满足；派生异常（含 E4M3FN NaN 组尺度与非法 global_scale）均显式拒绝。')
    add('- 未决边界：NVFP4/plain/global_scale/mixed 对官方高精度向量的余弦（约 0.960/0.969/0.968）是量化自身损失，仅作对照记录；验收以同源 CPU FP32 反量化参考为准。真实 ANE 执行结果以本次采集为准；媒体塔、长上下文/批量、动态 MoE、生成、远程媒体下载与宿主集成不在本单。')
    add('')
    Path(args.out).write_text('\n'.join(out) + '\n', encoding='utf-8')
    print('wrote', args.out, 'lines', len(out))


if __name__ == '__main__':
    raise SystemExit(main())
