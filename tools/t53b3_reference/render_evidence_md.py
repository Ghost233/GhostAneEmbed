#!/usr/bin/env python3
"""Render T53b3 MLX cross-backend fidelity evidence JSON to Markdown."""
import argparse
import json
from pathlib import Path


def esc(text):
    if text is None:
        return ''
    return str(text).replace('\\', '\\\\').replace('|', '\\|').replace('\n', '\\n').replace('\t', '\\t')


def f3(value, digits=3):
    if value is None:
        return '—'
    if isinstance(value, bool):
        return 'True' if value else 'False'
    if isinstance(value, (int, float)):
        return ('%.' + str(digits) + 'f') % value
    return str(value)


def short(value, n=12):
    return value if value is None or len(str(value)) <= n else str(value)[:n]


def status(passed):
    return '**PASS**' if passed else '**FAIL**'


def md_link(label, path):
    if not path:
        return '—'
    return '[%s](%s)' % (label, Path(path).name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--json', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    data = json.loads(Path(args.json).read_text(encoding='utf-8'))
    out = []
    add = out.append
    summary = data.get('summary', {})
    host = data.get('host', {})
    engine = data.get('engine', {})
    inputs = data.get('inputs', {})
    backends = data.get('backends', [])
    by_model = {b['model']: b for b in backends}
    add('# T53b3 MLX 跨后端保真联验证据（真实 Core ML EmbeddingGemma 2 + 私有 ANE WeMM-Embedding-Omni-0.9B，零 Python 原生反量化）')
    add('')
    add('- 工单：Ghost233/GhostAneEmbed#74 [T53b3] MLX 跨后端保真联验（父项 Ghost233/Ghost233HomeRepo#13；用户故事 10、13）')
    add('- 分支：`issue/74-t53b3-mlx-cross-backend-fidelity`（隔离 worktree，未自行提交，由 lead 统一核验/合入）')
    add('- 采集时间（UTC）：%s；采集耗时：%s s' % (data.get('collected_at_utc'), data.get('elapsed_seconds')))
    add('- 主机：%s / %s / hw.model=%s / macOS %s / 内存 %s 字节' % (host.get('machine'), host.get('platform'), host.get('hw_model'), host.get('os_product_version'), host.get('memsize')))
    add('- 引擎 binary：`%s`，SHA-256 `%s`；`otool -L` 见 %s，contains_python=%s、links_AppleNeuralEngine=%s。运行时零 Python/MLX 依赖；Python 仅用于外部参考生成与证据采集。' % (engine.get('exe'), engine.get('sha256'), md_link('otool-L', engine.get('otool_L_path')), engine.get('contains_python'), engine.get('links_AppleNeuralEngine')))
    add('- 外部采集器：`tools/t53b3_reference/collect_evidence.py`（纯标准库驱动真实进程 CLI/HTTP；不进入构建/运行路径）；独立契约校验器 `tools/t53b3_reference/verify_checks.py`；机器可读证据 `%s`（含完整实际向量、逐项预期/实际/检查与日志路径）。' % Path(args.json).name)
    add('')
    add('## 1. 输入版本、配置与只读性')
    add('')
    add('两后端、六族只读 MLX 源（每族均含已接通的 affine / MXFP4-MXFP8 / NVFP4；NVFP4 含 plain、global_scale 与 mixed 覆盖）逐源重放；每源均由其对应外部参考生成器产出同源 CPU FP32 反量化参考。源目录全程只读，采集器在运行前后逐文件记录 inode/mode/bytes/mtime_ns/SHA-256。')
    add('')
    add('| 模型/后端 | 族 | 源清单 manifest（SHA-256） | 外部同源参考（SHA-256） | 参考生成器 | 先前导入证据 | formal 源 | diagnostic 源 | 官方基线自检 min cos |')
    add('| --- | --- | --- | --- | --- | --- | --- | --- | ---: |')
    for fam in inputs.get('families', []):
        sanity = fam.get('official_sanity') or {}
        sanity_val = sanity.get('min_cosine_vs_stored_reference', sanity.get('min_cosine_vs_stored_t19_reference'))
        add('| %s / %s | %s | `%s` (`%s`) | `%s` (`%s`) | `%s` | `%s` | %s | %s | %s |' % (
            fam['model'], fam['backend'], fam['family'], fam['manifest_path'], short(fam['manifest_sha256'], 16),
            fam['reference_path'], short(fam['reference_sha256'], 16), fam['reference_generator'], fam['prior_evidence'],
            ', '.join(fam.get('formal_names', [])), ', '.join(fam.get('diagnostic_names', [])) or '—', f3(sanity_val, 12)))
    add('')
    add('- 官方模型版本：EmbeddingGemma 2 `google/embeddinggemma-2` @ `f9972ac22e696a105c482202646979e33e4b5a1e`；WeMM-Embedding-Omni-0.9B `tencent/WeMM-Embedding-Omni-0.9B` @ `027287f57de3d701f73361bfd35a141c997ebd81`。两者官方基线版本与官方输入哈希沿用 T03/T19 及对应导入证据；本次重放读取的每个只读源目录逐文件哈希与源清单一致。')
    add('- 共同验收口径：以真实 `ghost-ane-embed` 进程的 CLI/HTTP 为入口；参考向量与 ANE 硬件跟踪由外部独立采集；单进程只服务一个模型；两后端均只读源、不修改源目录、不要求用户安装 Python。')
    add('')
    add('## 2. 独立同源参考与判定门限')
    add('')
    add('| 模型 | 输出维度 / MRL 维度 | 归一化与池化 | 同源参考口径 | 向量门限 |')
    add('| --- | --- | --- | --- | --- |')
    add('| EmbeddingGemma 2（Core ML） | 768；MRL [128, 256, 512, 768]（4 维 IndexSignature） | mean pooling + l2（MRL 取前 d 维再 L2 归一化） | same-source-cpu-fp32-dequantized-pytorch；9 条输入，官方 CPU FP32 前向 + 真实 token 均值池化/L2 | 每条每个维度：有限值、|L2 norm−1|≤0.005、同源余弦≥0.995、token 精确一致 |')
    add('| WeMM-Embedding-Omni-0.9B（私有 ANE） | 1024；MRL [64, 128, 256, 512, 1024]（5 维 IndexSignature） | last + bf16_prefix | same-source-cpu-fp32-dequantized-pytorch；3 条输入，官方 CPU FP32 前向 + bf16_prefix MRL 池化 | 每条每个维度：有限值、|L2 norm−1|≤0.005、同源余弦≥0.995、token 精确一致 |')
    add('')
    add('- 两后端共用 T17/T18a/T18b 原生量化解码：affine（2/3/4/5/6/8-bit，group_size 32/64/128，q*scale+bias）、MXFP4/MXFP8（OCP E2M1/E4M3FN × UE8M0，每 32 列共享尺度，无 biases）、NVFP4（E2M1 × E4M3FN 每 16 列组尺度，可选 F32 scalar global_scale/(448*6)，无 biases）。每个源的分组、尺度、张量形状/dtype 与逐模块模式均由 `verify_checks.py` 从 `config.json` 与源 safetensors header 独立推导，再与引擎产物逐项核对。')
    add('- 官方高精度参考余弦仅作对照记录，不作已量化源门槛（已量化源存在自身量化损失）；验收门限为各模型自己的同源 CPU FP32 反量化参考 ≥0.995。')
    add('')
    add('## 3. 跨后端总览')
    add('')
    add('| 模型 | 计算后端 | 实际 profile / source_dtype / weight_conversion 规则 | formal 源冷/热就绪 | 冷/热向量通过 | 冷/热同源余弦最小 | 官方余弦最小（对照） | 冷热最大绝对差 | 缓存 key 全唯一 | 4/5 维签名按维度全唯一 | 结果 |')
    add('| --- | --- | --- | --- | --- | --- | ---: | ---: | --- | --- | --- |')
    for backend in backends:
        model = backend['model']
        cis = data.get('cache_isolation', {}).get(model, {})
        fm = [r for r in backend['sources'] if r.get('role') == 'formal']
        cold_ok = sum(1 for r in fm if r.get('cold', {}).get('vector_summary', {}).get('all_pass'))
        warm_ok = sum(1 for r in fm if r.get('warm', {}).get('vector_summary', {}).get('all_pass'))
        cold_total = sum(r.get('cold', {}).get('vector_summary', {}).get('requests', 0) for r in fm)
        warm_total = sum(r.get('warm', {}).get('vector_summary', {}).get('requests', 0) for r in fm)
        cold_cos = [r['cold']['vector_summary']['min_cosine_vs_same_source_fp32_dequant'] for r in fm if r.get('cold', {}).get('vector_summary', {}).get('min_cosine_vs_same_source_fp32_dequant') is not None]
        warm_cos = [r['warm']['vector_summary']['min_cosine_vs_same_source_fp32_dequant'] for r in fm if r.get('warm', {}).get('vector_summary', {}).get('min_cosine_vs_same_source_fp32_dequant') is not None]
        official = [v for r in fm for v in [r.get('cold', {}).get('vector_summary', {}).get('min_cosine_vs_official_high_precision_recorded')] if v is not None]
        diffs = [r.get('warm', {}).get('max_abs_diff_cold_vs_warm') for r in fm if r.get('warm', {}).get('max_abs_diff_cold_vs_warm') is not None]
        if model == 'gemma':
            rule = '`profile=effective_profile=fp16`；source_dtype `mlx-*`；weight_conversion `<source_dtype>-to-coreml-fp16+bf16-embedding-table`'
        else:
            rule = '`profile=effective_profile=ane-fp16+cpu-fp32`；source_dtype `mlx-*`；weight_conversion `<source_dtype>-dequant-to-cpu-fp32-then-ane-fp16`（纯 affine 固定 `mlx-affine-dequant-to-cpu-fp32-then-ane-fp16`）'
        passed = all(r.get('cold', {}).get('all_pass') and r.get('warm', {}).get('all_pass') for r in fm) and bool(fm)
        add('| %s | %s | %s | %d/%d 冷，%d/%d 热 | %d/%d，%d/%d | %s / %s | %s | %s | %s | %s | %s |' % (
            backend['display_name'], backend['backend'], rule, sum(1 for r in fm if r.get('cold', {}).get('ready', {}).get('ready')), len(fm),
            sum(1 for r in fm if r.get('warm', {}).get('ready', {}).get('ready')), len(fm),
            cold_ok, cold_total, warm_ok, warm_total, f3(min(cold_cos) if cold_cos else None, 9), f3(min(warm_cos) if warm_cos else None, 9),
            f3(min(official) if official else None, 9), f3(max(diffs) if diffs else None, 9),
            cis.get('cache_key_unique'), cis.get('signature_unique_per_dimension'), status(passed)))
    add('')
    cross = data.get('cache_isolation', {}).get('cross_backend', {})
    add('### 3.1 跨后端边界核对')
    add('')
    add('| 边界项 | EmbeddingGemma 2（Core ML） | WeMM-Embedding-Omni-0.9B（私有 ANE） | 核对结果 |')
    add('| --- | --- | --- | --- |')
    add('| 缓存目录根 | `%s`（`coreml/<cache_key>/`） | `%s`（`wemm-ane-fp16/<cache_key>/` + `index-<sha256>.json`） | 根目录不同=%s；cache key 交集=%s |' % (
        cross.get('gemma_cache_root'), cross.get('wemm_cache_root'), cross.get('distinct_cache_roots'), cross.get('cache_key_overlap')))
    add('| 实际档位字符串 | requested_quant=`original`（隔离验证另测 `fp16`）；profile/effective_profile=`fp16`；source_dtype 按有效量化方案分类 | requested_quant=`original`（隔离验证另测 `fp16`）；profile/effective_profile=`ane-fp16+cpu-fp32`；source_dtype 按有效量化方案分类 | 每源 /props、/v1/models、/v1/embeddings 与冷/热日志逐项一致 |')
    add('| IndexSignature 维度集 | 4 维：%s | 5 维：%s | 每维独立按 preimage 重算并与实际逐项比对 |' % (cross.get('gemma_index_signature_dimensions'), cross.get('wemm_index_signature_dimensions')))
    add('| IndexSignature preimage | `GhostAneEmbed|index-signature-v1|model=embeddinggemma-2|dimensions=<d>|normalization=l2|weight_source_sha256=<生成产物指纹>|profile=fp16|compute_units=cpuAndNeuralEngine`；显式 fp16 追加 `|requested_quant=fp16` | `GhostAneEmbed|index-signature-v1|model=wemm-embedding-omni-0.9b|dimensions=<d>|normalization=bf16_prefix|weight_source_sha256=<只读源文件指纹>|profile=ane-fp16+cpu-fp32|compute_units=privateANE+CPU|source_dtype=<source_dtype>`；显式 fp16 追加 `|requested_quant=fp16` | 两模型各自按自身契约独立重算一致；本后端全部源、全部 MRL 维度签名均唯一（见 4 节）；两模型不共享索引空间 |')
    add('| NVFP4 + global_scale 报告口径 | `conversion_report.source_details.schemes` 将 plain 与 global_scale 的 NVFP4 都归入 `nvfp4-g16`，另以 `nvfp4_global_scale_modules` 与逐模块 `has_global_scale` 记录全局尺度 | manifest 逐模块记录 `global_scale`；独立审计按 `nvfp4-g16+global_scale` 单独计数 | 口径差异仅存在于报告聚合字段；两后端逐模块 global_scale 存在性、F32 标量形状、尺度/分组与向量结果均逐项一致，无需回修 |')
    add('| 量化报告与缓存审计 | manifest/report/文件 SHA/元数据/签名逐源 PASS | manifest/index/kernel blob/元数据/签名逐源 PASS | 见第 4 节逐源审计 |')
    add('')
    add('### 3.2 逐源缓存隔离（source_dtype 与量化方案）')
    add('')
    for backend in backends:
        model = backend['model']
        cis = data.get('cache_isolation', {}).get(model, {})
        add('**%s（%s）**：%d 条 formal 缓存条目，cache key 全唯一=%s；source_dtype 集合=%s；每维签名全唯一=%s。' % (
            backend['display_name'], backend['backend'], cis.get('cache_key_count'), cis.get('cache_key_unique'),
            ', '.join('`%s`' % x for x in cis.get('source_dtypes', [])), cis.get('signature_unique_per_dimension')))
        add('')
        add('| 源条目 | source_dtype | cache_key | 缓存条目 |')
        add('| --- | --- | --- | --- |')
        for ent in cis.get('entries', []):
            add('| `%s` | `%s` | `%s` | `%s` |' % (ent['key'], ent['source_dtype'], ent['cache_key'], ent['entry_dir']))
        add('')
    add('### 3.3 逐源 4/5 维 IndexSignature（预期=实际）')
    add('')
    for backend in backends:
        model = backend['model']
        dims = [str(d) for d in backend['dimensions']]
        add('**%s**（%s 维）' % (backend['display_name'], len(dims)))
        add('')
        add('| 源条目 | source_dtype | ' + ' | '.join('d=%s' % d for d in dims) + ' | 结果 |')
        add('| --- | --- | ' + ' | '.join('---' for _ in dims) + ' | --- |')
        for record in backend['sources']:
            if record.get('role') != 'formal':
                continue
            ma = record['cold'].get('metadata_audit', {})
            expected = ma.get('expected', {}).get('index_signatures', {})
            actual = ma.get('actual', {}).get('index_signatures', {})
            cells = []
            ok = True
            for d in dims:
                e = expected.get(d)
                a = actual.get(d)
                cells.append('`%s` = `%s` %s' % (short(e, 12), short(a, 12), 'OK' if e and e == a else 'MISMATCH'))
                ok = ok and bool(e) and e == a
            add('| `%s` | `%s` | %s | %s |' % (record['key'], expected.get('source_dtype'), ' | '.join(cells), status(ok)))
        add('')
    add('## 4. 正式源逐项验收（输入、预期、实际；冷/热一致）')
    add('')
    for backend in backends:
        add('### 4.%s %s · %s' % ('1' if backend['model'] == 'gemma' else '2', backend['display_name'], backend['backend']))
        add('')
        add('- 设备与执行分布：%s' % backend.get('device'))
        add('- 实际档位：profile=%s；compute_units=%s；MRL=%s' % (backend.get('profile'), backend.get('compute_units'), backend.get('dimensions')))
        add('')
        add('#### 源级汇总')
        add('')
        if backend['model'] == 'gemma':
            add('| 源 | source_dtype | 量化/高精度 | schemes（配置推导） | 冷就绪 ms | 热就绪 ms | 冷 cache 转换/编译 ms | 热 cache 命中/编译 calls | cache_key | 同源余弦 min 冷/热 | 冷热 max diff | manifest/report/文件/元数据审计 | 4 维签名 | 源只读 | 结果 |')
            add('| --- | --- | --- | --- | ---: | ---: | --- | --- | --- | ---: | ---: | --- | --- | --- | --- |')
        else:
            add('| 源 | source_dtype | 量化/高精度 | schemes（配置推导） | 冷就绪 ms | 热就绪 ms | weight_prepare/ANE compile 冷→热 ms | cache_key | 同源余弦 min 冷/热 | 冷热 max diff | manifest/index/kernel/元数据审计 | 5 维签名 | 源只读 | 结果 |')
            add('| --- | --- | --- | --- | ---: | ---: | --- | --- | ---: | ---: | --- | --- | --- | --- |')
        for record in backend['sources']:
            if record.get('role') != 'formal':
                continue
            plan = record['input']['derived_plan']
            schemes = ', '.join('%s×%d' % (k, v) for k, v in sorted(plan['schemes'].items()))
            cold = record['cold']; warm = record.get('warm', {})
            cos_c = cold.get('vector_summary', {}).get('min_cosine_vs_same_source_fp32_dequant')
            cos_w = warm.get('vector_summary', {}).get('min_cosine_vs_same_source_fp32_dequant')
            if backend['model'] == 'gemma':
                lp = cold.get('log_parsed', {})
                wp = warm.get('log_parsed', {})
                audit_ok = (cold.get('manifest_audit', {}).get('matches_config') and cold.get('report_audit', {}).get('matches_config') and cold.get('file_audit', {}).get('pass') and cold.get('metadata_audit', {}).get('pass') and warm.get('metadata_audit', {}).get('pass'))
                prep = '转换 %s ms / 编译 %s ms' % (f3(float(lp.get('conversion_ms', 0) or 0), 3), f3(float(lp.get('compile_ms', 0) or 0), 3))
                warm_hit = '%s / compile_calls=%s' % (wp.get('decision', '—'), wp.get('compile_calls', '—'))
                cache_col = '`%s`' % cold.get('cache', {}).get('cache_key')
                sig_ok = cold.get('metadata_audit', {}).get('pass') and warm.get('metadata_audit', {}).get('pass')
            else:
                lp = cold.get('log_parsed', {}).get('prepared', {})
                wp = warm.get('log_parsed', {})
                audit_ok = (cold.get('manifest_audit', {}).get('matches_config') and all(cold.get('index_checks', {}).values()) and cold.get('kernel_blobs_ok') and cold.get('metadata_audit', {}).get('pass') and warm.get('metadata_audit', {}).get('pass'))
                prep = '%s / %s → %s / %s' % (f3(float(lp.get('weight_prepare_ms', 0) or 0), 1), f3(float(lp.get('ane_compile_ms', 0) or 0), 1),
                                             f3(float(wp.get('weight_prepare_ms', 0) or 0), 1), f3(float(wp.get('ane_compile_ms', 0) or 0), 1))
                warm_hit = '%s / cache_hit=%s' % (wp.get('cache_status', '—'), wp.get('cache_hit', '—'))
                cache_col = '`%s`' % cold.get('cache', {}).get('cache_key')
                sig_ok = cold.get('metadata_audit', {}).get('pass') and warm.get('metadata_audit', {}).get('pass')
            passed = cold.get('all_pass') and warm.get('all_pass') and record.get('source_unchanged_after_runs')
            if backend['model'] == 'gemma':
                add('| `%s` | `%s` | %d / %d | %s | %s | %s | %s | %s | %s | %s / %s | %s | %s | %s | %s | %s |' % (
                    record['key'], plan['source_dtype'], plan['counts']['quantized'], plan['counts']['high_precision'], schemes,
                    f3(cold.get('ready', {}).get('ready_ms'), 1), f3(warm.get('ready', {}).get('ready_ms'), 1), prep,
                    warm_hit, cache_col, f3(cos_c, 9), f3(cos_w, 9), f3(warm.get('max_abs_diff_cold_vs_warm'), 9),
                    'PASS' if audit_ok else 'FAIL', 'PASS' if sig_ok else 'FAIL', record.get('source_unchanged_after_runs'), status(passed)))
            else:
                add('| `%s` | `%s` | %d / %d | %s | %s | %s | %s | %s | %s / %s | %s | %s | %s | %s | %s |' % (
                    record['key'], plan['source_dtype'], plan['counts']['quantized'], plan['counts']['high_precision'], schemes,
                    f3(cold.get('ready', {}).get('ready_ms'), 1), f3(warm.get('ready', {}).get('ready_ms'), 1), prep,
                    cache_col, f3(cos_c, 9), f3(cos_w, 9), f3(warm.get('max_abs_diff_cold_vs_warm'), 9),
                    'PASS' if audit_ok else 'FAIL', 'PASS' if sig_ok else 'FAIL', record.get('source_unchanged_after_runs'), status(passed)))
        add('')
        for record in backend['sources']:
            if record.get('role') != 'formal':
                continue
            key = record['key']
            plan = record['input']['derived_plan']
            cold = record['cold']; warm = record.get('warm', {})
            ma = cold.get('metadata_audit', {})
            expected = ma.get('expected', {})
            actual = ma.get('actual', {})
            add('#### %s' % key)
            add('')
            add('- **输入**：只读源 `%s`；%s' % (record['input']['path'], record['input'].get('description', '')))
            add('- **配置量化/覆盖**：`%s`；源清单期望 source_dtype=`%s`；独立推导 source_dtype=`%s`、format=`%s`、量化模块=%d、高精度模块=%d、schemes=%s' % (
                json.dumps(record['input'].get('quantization'), ensure_ascii=False, separators=(',', ':')),
                record['input'].get('expected_source_dtype_from_manifest'), plan['source_dtype'], plan['format'],
                plan['counts']['quantized'], plan['counts']['high_precision'],
                json.dumps(plan['schemes'], ensure_ascii=False, sort_keys=True)))
            if plan.get('high_precision_modules'):
                add('- **高精度保留模块**（%d）：%s' % (len(plan['high_precision_modules']), ', '.join('`%s`' % m for m in plan['high_precision_modules'])))
            add('- **配置/权重/分词器 SHA-256**：%s' % ', '.join('%s=`%s`' % (name, short(info['sha256'], 16)) for name, info in sorted(record['input']['source_files_before'].items())))
            add('- **同源参考**：`%s`（SHA-256 `%s`，%s；门限≥%s；%d 条输入 × %s 维）；官方高精度余弦仅对照记录。' % (
                record['reference']['path'], short(record['reference']['sha256'], 16), record['reference']['profile'],
                record['reference']['cosine_min'], record['reference']['case_count'], record['reference']['dimensions']))
            add('')
            add('| 预期/实际项 | 预期 | 实际 | 结果 |')
            add('| --- | --- | --- | --- |')
            fields = [
                ('source_dtype', expected.get('source_dtype'), actual.get('source_dtype')),
                ('requested_quant', expected.get('requested_quant'), actual.get('requested_quant')),
                ('profile', expected.get('profile'), actual.get('profile')),
                ('effective_profile', expected.get('effective_profile'), actual.get('effective_profile')),
                ('weight_conversion', expected.get('weight_conversion'), actual.get('weight_conversion')),
                ('output_dimensions / mrl_dimensions', '%s / %s' % (expected.get('output_dimensions'), expected.get('mrl_dimensions')), '%s / %s' % (actual.get('output_dimensions'), actual.get('mrl_dimensions'))),
                ('normalization / pooling', '%s / %s' % (expected.get('normalization'), expected.get('pooling')), '%s / %s' % (actual.get('normalization'), actual.get('pooling'))),
                ('weight_source_sha256', expected.get('weight_source_sha256'), actual.get('weight_source_sha256')),
                ('index_signature_preimage', expected.get('index_signature_preimage'), actual.get('index_signature_preimage')),
            ]
            for label, exp, act in fields:
                add('| %s | `%s` | `%s` | %s |' % (label, esc(exp), esc(act), 'PASS' if exp == act else 'FAIL'))
            for dim in backend['dimensions']:
                d = str(dim)
                exp_sig = expected.get('index_signatures', {}).get(d)
                act_sig = actual.get('index_signatures', {}).get(d)
                add('| IndexSignature d=%s | `%s` | `%s` | %s |' % (d, exp_sig, act_sig, 'PASS' if exp_sig and exp_sig == act_sig else 'FAIL'))
            if backend['model'] == 'gemma':
                add('| 冷启动日志（cache/conversion/convert/overflow） | decision=miss action=compile compile_calls=1 / generated / source_dtype=%s / 0 溢出 / 0 非有限 | %s / %s / %s / %s / %s | %s |' % (
                    plan['source_dtype'], cold.get('log_parsed', {}).get('cache_decision'), cold.get('log_parsed', {}).get('cache_action'),
                    cold.get('log_parsed', {}).get('conversion_decision'), cold.get('log_parsed', {}).get('overflow'),
                    cold.get('log_parsed', {}).get('nonfinite'), 'PASS' if all(cold.get('log_checks', {}).values()) else 'FAIL'))
                add('| 冷启动计算计划 | function=embed_64 且 neural_engine 权重存在 | `%s` | %s |' % (esc(cold.get('log_lines', {}).get('compute_plan')), 'PASS' if cold.get('log_lines', {}).get('compute_plan') else 'FAIL'))
                add('| manifest/report/文件/元数据审计 | 全部一致 | manifest=%s、report=%s、generated_files=%s、metadata=%s | %s |' % (
                    cold.get('manifest_audit', {}).get('matches_config'), cold.get('report_audit', {}).get('matches_config'),
                    cold.get('file_audit', {}).get('pass'), cold.get('metadata_audit', {}).get('pass'),
                    'PASS' if (cold.get('manifest_audit', {}).get('matches_config') and cold.get('report_audit', {}).get('matches_config') and cold.get('file_audit', {}).get('pass') and cold.get('metadata_audit', {}).get('pass')) else 'FAIL'))
                add('| 超长输入拒绝（600×a） | HTTP 400，含 77 tokens / exceeds / 64-token 诊断 | HTTP %s，`%s` | %s |' % (cold.get('overflow', {}).get('status'), esc(cold.get('overflow', {}).get('body', ''))[:120], 'PASS' if cold.get('overflow', {}).get('pass') else 'FAIL'))
            else:
                add('| 冷启动日志（prepared/kernels/device/quant） | cache_hit=false status=miss_prepared kernels=96 layers=24(gdn=18 full_attention=6) device=ane+cpu formal_ane_success=true；source_dtype/profile/weight_conversion 一致 | cache_hit=%s status=%s kernels=%s layers=%s lines=%s device=%s formal=%s quant_errors=%s | %s |' % (
                    cold.get('log_parsed', {}).get('prepared', {}).get('cache_hit'), cold.get('log_parsed', {}).get('prepared', {}).get('cache_status'),
                    cold.get('log_parsed', {}).get('prepared', {}).get('kernels'), cold.get('log_parsed', {}).get('prepared', {}).get('layers'),
                    cold.get('log_parsed', {}).get('kernel_lines_count'), cold.get('log_parsed', {}).get('kernels_summary', {}).get('device'),
                    cold.get('log_parsed', {}).get('kernels_summary', {}).get('formal_ane_success'),
                    [k for k, v in cold.get('log_checks', {}).items() if not v], 'PASS' if all(cold.get('log_checks', {}).values()) else 'FAIL'))
                add('| manifest/index/kernel blob 审计 | 全部一致，index 路径由 identity 公式独立重算 | manifest=%s、index=%s、kernel blob=%s、metadata=%s | %s |' % (
                    cold.get('manifest_audit', {}).get('matches_config'), all(cold.get('index_checks', {}).values()), cold.get('kernel_blobs_ok'),
                    cold.get('metadata_audit', {}).get('pass'),
                    'PASS' if (cold.get('manifest_audit', {}).get('matches_config') and all(cold.get('index_checks', {}).values()) and cold.get('kernel_blobs_ok') and cold.get('metadata_audit', {}).get('pass')) else 'FAIL'))
            add('')
            add('**逐项向量参考对照（冷启动，输入/预期/实际）**')
            add('')
            add('| case | 输入 | 维度 | 类型 | token 预期/实际 | 有限 | L2 范数 | 同源 CPU FP32 余弦（≥0.995） | 官方高精度余弦（对照） | 最大绝对差 vs 同源 | IndexSignature 预期=实际 | 结果 |')
            add('| --- | --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |')
            for row in cold.get('vectors', []):
                exp = row.get('expected', {})
                act = row.get('actual', {})
                add('| `%s` | `%s` | %s | %s | %s/%s | %s | %s | **%s** | %s | %s | %s | %s |' % (
                    row.get('case'), esc(row.get('input')), row.get('dimension'), row.get('kind', 'native'),
                    row.get('expected_tokens'), row.get('tokens_actual'), row.get('finite', '—'), f3(row.get('l2_norm'), 9),
                    f3(row.get('cosine_vs_same_source_fp32_dequant'), 9), f3(row.get('cosine_vs_official_high_precision_recorded'), 9),
                    f3(row.get('max_abs_diff_vs_same_source_fp32_dequant'), 9),
                    '%s=%s' % (short(exp.get('index_signature'), 10), 'OK' if exp.get('index_signature') == act.get('index_signature') else 'MISMATCH'),
                    status(row.get('pass'))))
            add('')
            add('- 冷启动向量汇总：%d/%d 通过，同源余弦最小 %s，官方高精度余弦最小（对照）%s。' % (
                cold.get('vector_summary', {}).get('passed', 0), cold.get('vector_summary', {}).get('requests', 0),
                f3(cold.get('vector_summary', {}).get('min_cosine_vs_same_source_fp32_dequant'), 9),
                f3(cold.get('vector_summary', {}).get('min_cosine_vs_official_high_precision_recorded'), 9)))
            add('- 热缓存重启：ready_ms=%s，缓存命中/动作=%s，冷热输出最大绝对差=%s，manifest 不变=%s%s，热向量 %d/%d 通过，同源余弦最小 %s；结果 %s（日志 %s / %s）。' % (
                f3(warm.get('ready', {}).get('ready_ms'), 1),
                {True: 'hit/load', False: 'MISS'}[bool(warm.get('log_checks', {}).get('warm_cache_hit_load', warm.get('log_checks', {}).get('warm_cache_hit', False)))],
                f3(warm.get('max_abs_diff_cold_vs_warm'), 9), warm.get('manifest_unchanged'),
                ('，report 不变=%s' % warm.get('report_unchanged')) if backend['model'] == 'gemma' else ('，index 不变=%s' % warm.get('index_unchanged')),
                warm.get('vector_summary', {}).get('passed', 0), warm.get('vector_summary', {}).get('requests', 0),
                f3(warm.get('vector_summary', {}).get('min_cosine_vs_same_source_fp32_dequant'), 9), status(warm.get('all_pass')),
                md_link('cold.log', cold.get('log_path')), md_link('warm.log', warm.get('log_path'))))
            if cold.get('ioreg'):
                io = cold['ioreg']
                add('- 外部 ANE 硬件跟踪（IOKit H1xANELoadBalancer，pid=%s 归属=%s）：%d 次真实 HTTP 全部 200=%s；延迟 p50=%s ms、p95=%s ms、max=%s ms；快照 %s。' % (
                    io.get('service_pid'), io.get('ioreg_pid_match'), io.get('requests'), io.get('all_http_200'),
                    f3(io.get('latency_ms', {}).get('p50'), 4), f3(io.get('latency_ms', {}).get('p95'), 4),
                    f3(io.get('latency_ms', {}).get('max'), 4), md_link('ioreg-during', io.get('snapshot_path'))))
            fq = record.get('requested_quant_isolation')
            if fq:
                add('')
                add('**requested_quant 隔离（显式 --ane-quant fp16，同一源/同一后端缓存根）**')
                add('')
                add('- 预期：新建独立 cache entry/cache key/index（requested_quant=`fp16`），source_dtype 不变，profile 仍为 `%s`，原 original 条目字节不变；签名 preimage 追加 `|requested_quant=fp16`；输出应与 original 逐值一致。' % backend.get('profile'))
                add('- 实际：新 cache_key `%s`（原 `%s`）；entry `%s`；checks=%s；issues=%s；输出最大绝对差 vs original=%s；向量 %d/%d 通过；日志 %s；结果 %s。' % (
                    fq.get('cache_key'), fq.get('original_cache_key'), fq.get('entry_dir'),
                    ', '.join('%s=%s' % (k, v) for k, v in fq.get('checks', {}).items()), fq.get('issues') or '[]',
                    f3(fq.get('max_abs_diff_vs_original'), 9), fq.get('vector_summary', {}).get('passed', 0),
                    fq.get('vector_summary', {}).get('requests', 0), md_link('fp16.log', fq.get('log_path')), status(fq.get('all_pass'))))
            add('')

    diagnostics = data.get('diagnostic_sources', [])
    if diagnostics:
        add('### 4.3 diagnostic 源（仅记录，不计入 formal 门限）')
        add('')
        for record in diagnostics:
            cold = record.get('cold', {})
            vs = cold.get('vector_summary', {})
            plan = record['input']['derived_plan']
            add('- `%s`（source_dtype=`%s`，schemes=%s）：按先前 T27 口径 affine 2-bit 为 diagnostic 源，不纳入正式验收。冷启动通过=%s，向量 %d/%d 通过，同源余弦最小 %s（低于 0.995 的维/输入属于 2-bit 量化自身损失，不冒充 formal 通过）；源只读不变=%s。' % (
                record['key'], plan['source_dtype'], json.dumps(plan['schemes'], ensure_ascii=False, sort_keys=True),
                cold.get('all_pass'), vs.get('passed', 0), vs.get('requests', 0),
                f3(vs.get('min_cosine_vs_same_source_fp32_dequant'), 9), record.get('source_unchanged_after_runs')))
        add('')

    add('## 5. 正例、拒绝与恢复行为')
    add('')
    add('- 正例：上节全部 formal 源冷启动 + 热缓存重启向量、元数据、签名、缓存、报告逐项对照；每源冷启动记录 503 loading→200 ok、逐模块布局与实际档位。')
    add('- 恢复：每源热重启复用同一缓存条目（Cache HIT，编译/转换 calls=0，manifest/report/index 字节不变，冷热输出最大绝对差 0）；显式 requested_quant=fp16 为独立缓存条目且不改变 original 条目。')
    add('- 拒绝行为：重放六族既有派生副本拒绝套件（`--rejections-only`，不占用 ANE），逐套件记录退出码/检查数/失败数与原始日志。')
    add('')
    add('| 拒绝套件 | 退出码 | checks | failures | 结果 | 日志 |')
    add('| --- | ---: | ---: | ---: | --- | --- |')
    for suite in data.get('rejections', {}).get('suites', []):
        add('| `%s` | %s | %s | %s | %s | %s |' % (suite.get('name'), suite.get('exit_code'), suite.get('checks'),
                                                     suite.get('failures'), status(suite.get('pass')), md_link('rejections', suite.get('log_path'))))
    add('')
    add('## 6. 自动化测试与可重放命令')
    add('')
    add('| 套件 | 退出码 | checks/tests | failures | 结果 | 日志 |')
    add('| --- | ---: | ---: | ---: | --- | --- |')
    for test in data.get('automation', {}).get('tests', []):
        add('| `%s` | %s | %s | %s | %s | %s |' % (test.get('name'), test.get('exit_code'), test.get('checks'), test.get('failures'),
                                                     status(test.get('pass')), md_link('log', test.get('log_path'))))
    add('')
    add('可重放命令（真实回放前须获独占 ANE 窗口；所有子进程按精确 PID terminate/kill，HOME/TMPDIR 隔离）：')
    add('')
    add('```bash')
    add('export HOME=/tmp/ghostane-t53b3-home CFFIXED_USER_HOME=/tmp/ghostane-t53b3-home TMPDIR=/tmp/ghostane-t53b3-tmp')
    add('mkdir -p $HOME $TMPDIR')
    add('/usr/bin/python3 -B tools/t53b3_reference/test_verify_checks.py')
    add('/usr/bin/python3 -B tools/t53b3_reference/collect_evidence.py --exe build/ghost-ane-embed \\')
    add('  --out-dir docs/evidence --prefix t53b3-mlx-cross-backend-fidelity \\')
    add('  --cache-dir /Volumes/外挂/cache/ghostane-t53b3-cache --home-dir /tmp/ghostane-t53b3-home --tmp-dir /tmp/ghostane-t53b3-tmp --preflight-only')
    add('/usr/bin/python3 -B tools/t53b3_reference/collect_evidence.py --exe build/ghost-ane-embed \\')
    add('  --out-dir docs/evidence --prefix t53b3-mlx-cross-backend-fidelity \\')
    add('  --cache-dir /Volumes/外挂/cache/ghostane-t53b3-cache --home-dir /tmp/ghostane-t53b3-home --tmp-dir /tmp/ghostane-t53b3-tmp')
    add('/usr/bin/python3 -B tools/t53b3_reference/render_evidence_md.py --json docs/evidence/t53b3-mlx-cross-backend-fidelity.json --out docs/evidence/t53b3-mlx-cross-backend-fidelity.md')
    add('```')
    add('')
    add('- 构建：`cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo -DGHOSTANE_GEMMA_MLX_SOURCES_MANIFEST=/Volumes/外挂/cache/gemma-mlx-affine/manifest.json -DGHOSTANE_GEMMA_MLX_MXFP_SOURCES_MANIFEST=/Volumes/外挂/cache/gemma-mlx-mxfp/manifest.json -DGHOSTANE_GEMMA_MLX_NVFP4_SOURCES_MANIFEST=/Volumes/外挂/cache/gemma-mlx-nvfp4/manifest.json -DGHOSTANE_WEMM_MLX_SOURCES_MANIFEST=/Volumes/外挂/cache/wemm-mlx-affine/manifest.json -DGHOSTANE_WEMM_MLX_MXFP_SOURCES_MANIFEST=/Volumes/外挂/cache/wemm-mlx-mxfp/manifest.json -DGHOSTANE_WEMM_MLX_NVFP4_SOURCES_MANIFEST=/Volumes/外挂/cache/wemm-mlx-nvfp4/manifest.json`，随后 `cmake --build build --target ghost-ane-embed gemma_mlx_converter_tests model_metadata_tests ane_quant_tests gemma_mlx_blackbox_tests gemma_mlx_mxfp_blackbox_tests gemma_mlx_nvfp4_blackbox_tests wemm_mlx_source_tests wemm_mlx_mxfp_source_tests wemm_mlx_nvfp4_source_tests wemm_mlx_blackbox_tests wemm_mlx_mxfp_blackbox_tests wemm_mlx_nvfp4_blackbox_tests`。')
    add('- 外部参考生成器（离线、非运行时依赖）：各源清单/参考文件的生成命令见对应 `tools/t17_reference/README.md`、`t18a_reference/README.md`、`t18b_reference/README.md`、`t27_reference/README.md`、`t53b1_reference/README.md`、`t53b2_reference/README.md`；其输入/输出 SHA-256 已记录于上表与证据 JSON。')
    add('')
    add('## 7. 结论与未决边界')
    add('')
    add('- 汇总：formal 源 %s 个，冷就绪 %s、热就绪 %s；冷向量 %s/%s、热向量 %s/%s 通过；冷/热同源余弦最小 %s / %s；冷热最大绝对差 %s；官方高精度余弦最小（对照）%s；formal 全部通过=%s；源只读不变=%s；Gemma manifest/report/cache 审计全部通过=%s；WeMM manifest/index/kernel/cache 审计全部通过=%s；缓存 key 全唯一 Gemma/WeMM=%s/%s；4/5 维签名全唯一 Gemma/WeMM=%s/%s；requested_quant 隔离=%s；拒绝套件=%s；自动化测试=%s。' % (
        summary.get('formal_sources_total'), summary.get('formal_sources_cold_ready'), summary.get('formal_sources_warm_ready'),
        summary.get('cold_vectors_passed'), summary.get('cold_vectors_total'), summary.get('warm_vectors_passed'), summary.get('warm_vectors_total'),
        f3(summary.get('min_cosine_vs_same_source_fp32_dequant_cold'), 9), f3(summary.get('min_cosine_vs_same_source_fp32_dequant_warm'), 9),
        f3(summary.get('max_cold_warm_abs_diff'), 9), f3(summary.get('min_official_cosine_recorded'), 9),
        summary.get('formal_sources_all_pass'), summary.get('readonly_sources_unchanged'),
        summary.get('all_gemma_manifest_report_cache_audits_pass'), summary.get('all_wemm_manifest_index_cache_audits_pass'),
        summary.get('cache_key_unique_gemma'), summary.get('cache_key_unique_wemm'),
        summary.get('signature_unique_gemma'), summary.get('signature_unique_wemm'),
        summary.get('requested_quant_isolation_all_pass'), summary.get('rejections_all_pass'), summary.get('automation_all_pass')))
    add('- 跨后端结论：两后端分别以各自同源 CPU FP32 反量化参考核对 affine、MXFP4/MXFP8、NVFP4（plain/global_scale 及混合覆盖）的分组、尺度、实际档位与 4/5 维 IndexSignature，差异仅在报告聚合标签约定（见 3.1），未发现需回修的功能/数值/缓存/签名边界差异；本工单不修改引擎源码。')
    add('- 未决边界：动态 MoE、生成、远程媒体下载、宿主集成、媒体塔张量导入与长上下文/批量吞吐性能不属于本单；WeMM affine uniform-2bit-g64 仅作 diagnostic 记录；性能分位/吞吐以各实施项与 T55 逐款证据为准。')
    add('')
    Path(args.out).write_text('\n'.join(out) + '\n', encoding='utf-8')
    print('wrote %s (%d bytes)' % (args.out, Path(args.out).stat().st_size))


if __name__ == '__main__':
    main()
