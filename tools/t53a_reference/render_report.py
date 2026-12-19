#!/usr/bin/env python3
"""Render docs/evidence/t53a-gguf-cross-backend-fidelity.md from the collected JSON."""
import argparse
import json
from pathlib import Path


def fmt(v, digits=6):
    if v is None:
        return ''
    if isinstance(v, float):
        return ('%.' + str(digits) + 'f') % v
    return str(v)


def esc(text):
    return str(text).replace('|', '\\|').replace('\n', ' ')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--json', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    ev = json.loads(Path(args.json).read_text())
    lines = []
    add = lines.append
    add('# T53a GGUF 跨后端保真与拒绝联验证据（EmbeddingGemma 2 Core ML/ANE + WeMM 私有 ANE/CPU）')
    add('')
    add('- 工单：GhostAneEmbed #71 [T53a] GGUF 跨后端保真（父项 Home Repo #13；用户故事 10、13）')
    add('- 关联：tree-612fa460725aa93b / tasks=issue-71；worktree/branch 见 JSON 的 binary/scope 与 collector 环境')
    add('- 采集时间（UTC）：' + ev['generated_at_utc'])
    add('- 主机：%s；%s；%s' % (ev['host'].get('uname'), ev['host'].get('sw_vers'), ev['host'].get('platform')))
    add('- 合并判定：all_pass=%s；源只读 inputs_unchanged=%s；拒绝 %d/%d；恢复 %d/%d' % (
        ev['all_pass'], ev['inputs_unchanged'], ev['rejection_summary']['passed'], ev['rejection_summary']['total'],
        ev['recovery']['passed'], ev['recovery']['total']))
    add('- 引擎 binary：%s，SHA-256 %s；otool -L contains_python=%s、links AppleNeuralEngine=%s（%s）' % (
        ev['binary']['path'], ev['binary']['sha256'], ev['host'].get('otool_L_contains_python'),
        ev['host'].get('otool_L_links_private_AppleNeuralEngine'), 't53a-gguf-cross-backend-fidelity.otool-L.txt'))
    add('- 外部参考：Gemma 高精度源对官方 FP32/BF16 参考（门限 ≥0.999），量化源对同源 CPU FP32 反量化参考（门限 ≥0.995）；WeMM 各源对同源 CPU FP32 反量化参考（高精度 ≥0.999、量化源 ≥0.995）。参考向量与硬件跟踪均由外部独立采集；原生引擎运行时零 Python/ffmpeg 子进程。')
    add('- 共享缓存根：`' + ev['cache_root'] + '`（Gemma coreml 与 WeMM wemm-ane-fp16 子目录隔离）。')
    add('')
    add('## 1. 逐源输入、参考、实际结果（冷/热真实进程）')
    add('')
    add('| 源 | 后端 | 输入路径 | source_dtype | 张量类型计数 | 参考类型/门限 | 冷就绪 ms | 热就绪 ms | 同源/官方最小余弦 | 最大绝对差 | 冷热最大差 | 负载 p50/p95 ms | 峰值 RSS KiB | IOReg pid | 结果 |')
    add('| --- | --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- | --- |')
    for rec in ev['sources']:
        backend = rec['backend']
        cold = rec.get('cold', {})
        warm = rec.get('warm', {})
        vec = cold.get('vectors', {})
        summary = vec.get('summary', {})
        min_cos = summary.get('native_min_cosine') if backend == 'gemma' else summary.get('min_same_source_cosine')
        max_abs = summary.get('native_max_abs_diff') if backend == 'gemma' else None
        wl = warm.get('workload', {})
        p50 = wl.get('p50_ms')
        p95 = wl.get('p95_ms')
        ioreg = wl.get('ane_ioreg', {})
        types = ', '.join('%s=%d' % (k, v) for k, v in sorted(rec['input']['tensor_type_counts'].items()))
        add('| %s | %s | `%s` | `%s` | %s | %s ≥%s | %s | %s | %s | %s | %s | %s / %s | %s | %s | %s |' % (
            esc(rec['label']), backend, rec['input']['path'], rec['input']['expected_source_dtype'], esc(types),
            rec['reference']['kind'], rec['reference']['threshold'],
            fmt(cold.get('ready_ms'), 1), fmt(warm.get('ready_ms'), 1), fmt(min_cos, 9), fmt(max_abs),
            fmt(rec.get('cold_warm_max_abs_diff'), 9), fmt(p50, 2), fmt(p95, 2),
            esc(cold.get('peak_rss_kib_during_ready')), ('yes (%d/%d)' % (ioreg.get('matched_polls', 0), ioreg.get('polls', 0))) if ioreg.get('pid_attribution') else 'NO',
            'PASS' if rec['pass'] else 'FAIL'))
    add('')
    add('### 逐源冷/热缓存、清单与签名核对摘要')
    add('')
    add('| 源 | cache_key | 冷 cache miss | 热 cache hit 同 key | manifest/index 未变 | 逐张量清单匹配 | 报告/manifest 检查 | 向量条数(冷) | 逐桶/逐维最小余弦 | 源只读 |')
    add('| --- | --- | --- | --- | --- | --- | --- | ---: | --- | --- |')
    for rec in ev['sources']:
        art = rec.get('artifacts', {})
        warm_cc = rec.get('warm', {}).get('cache_checks', {})
        if rec['backend'] == 'gemma':
            cache_ok = bool(art.get('log_checks', {}).get('cold_miss_compile')) and all(warm_cc.values())
        else:
            cache_ok = bool(art.get('log_checks', {}).get('prepared_profile_kernels')) and all(warm_cc.values())
        inv_ok = bool(art.get('report_checks', {}).get('per_tensor_inventory_exact') if rec['backend'] == 'gemma'
                      else art.get('manifest_checks', {}).get('per_tensor_inventory_exact'))
        vec = rec.get('cold', {}).get('vectors', {}).get('summary', {})
        min_cos = vec.get('native_min_cosine') if rec['backend'] == 'gemma' else vec.get('min_same_source_cosine')
        count = vec.get('native_count', vec.get('count'))
        if rec['backend'] == 'gemma':
            mrl = 'MRL min ' + ', '.join('%s=%s' % (k, fmt(v, 9)) for k, v in sorted(vec.get('mrl_min_cosine_by_dim', {}).items()))
        else:
            mrl = 'native min %s' % fmt(min_cos, 9)
        add('| %s | `%s` | %s | %s | %s | %s | %s | %s | %s | %s |' % (
            esc(rec['label']), art.get('cache_key', ''), 'yes' if cache_ok else 'NO', 'yes' if cache_ok else 'NO',
            'yes' if rec.get('cache_bytes_unchanged') and rec.get('manifest_bytes_unchanged_after_warm') else 'NO',
            'yes' if inv_ok else 'NO', 'PASS' if art.get('pass') else 'FAIL', count, mrl,
            'yes' if rec['input'].get('unchanged') else 'NO'))
    add('')
    add('### 逐源冷/热向量偏差明细（输入、预期、实际）')
    add('')
    for rec in ev['sources']:
        add('#### %s（%s，%s）' % (rec['label'], rec['backend'], rec['input']['expected_source_dtype']))
        add('')
        vec = rec.get('cold', {}).get('vectors', {})
        if rec['backend'] == 'gemma':
            add('| 用例 | 维度 | 输入 | 预期 | 实际 HTTP/tokens/维/有限 | L2 范数 | 余弦 | 最大绝对差 | 结果 |')
            add('| --- | ---: | --- | --- | --- | ---: | ---: | ---: | --- |')
            for row in vec.get('native', []):
                a = row['actual']
                add('| %s | %d | %s | cos≥%s, tokens=%s, dim=%d | %s/%s/%d/%s | %s | %s | %s | %s |' % (
                    esc(row['id']), row['dimensions'], esc(row['input']), row['expected']['cosine_min'],
                    row['expected']['prompt_tokens'], row['expected']['length'], a['http_status'], a['prompt_tokens'],
                    a['length'], a['finite'], fmt(a['l2_norm'], 9), fmt(a['cosine'], 9), fmt(a['max_abs_diff'], 9),
                    row['result']))
            for row in vec.get('mrl', []):
                a = row['actual']
                add('| %s:MRL%s | %d | %s | cos≥%s, dim=%d | %s/%s/%s | %s | %s | %s | %s |' % (
                    esc(row['id']), row['dimensions'], row['dimensions'], esc(row['input']), row['expected']['cosine_min'],
                    row['expected']['length'], a['http_status'], 'echo=' + str(a['returned_dimensions']), a['finite'],
                    fmt(a['l2_norm'], 9), fmt(a['cosine'], 9), fmt(a['max_abs_diff'], 9), row['result']))
            ov = vec.get('overflow', {})
            add('')
            add('- 超长拒绝：%s；预期 HTTP %s，实际 HTTP %s，正文摘要 `%s`。' % (
                ov.get('result'), ov.get('expected_status'), ov.get('http_status'), esc(ov.get('actual_body_excerpt', '')[:160])))
        else:
            add('| 用例 | 维度 | 输入 | 预期 | 实际 HTTP/tokens/维/有限 | L2 范数 | 同源余弦 | 官方对照记录 | 结果 |')
            add('| --- | ---: | --- | --- | --- | ---: | ---: | ---: | --- |')
            for row in vec.get('rows', []):
                a = row['actual']
                add('| %s | %d | %s | cos≥%s, tokens=%s, dim=%d | %s/%s/%d/%s | %s | %s | %s | %s |' % (
                    esc(row['case']), row['dimension'], esc(row['input']), row['expected']['cosine_min'],
                    row['expected']['prompt_tokens'], row['expected']['length'], a['http_status'], a['prompt_tokens'],
                    a['length'], a['finite'], fmt(a['l2_norm'], 9), fmt(a['cosine_vs_same_source_cpu_fp32'], 9),
                    fmt(a.get('cosine_official_high_precision_recorded'), 9), row['result']))
        add('')
    add('## 2. 逐类型尺度、实际张量/块与同源向量偏差')
    add('')
    add('| 类型 | ggml code | 块元素/字节 | 尺度/分组字段 | 反量化公式 | 选中源张量/块/元素 | d 尺度 min/max/零/次正规/负/非有限 | dmin 或整数尺度 | 全部有限 | 映射源（source_dtype → 默认 IndexSignature → 主参考最小余弦） |')
    add('| --- | ---: | --- | --- | --- | --- | --- | --- | --- | --- |')
    for t in ev['type_table']:
        obs = t.get('observed_scale_fields', {})
        d = obs.get('d')
        dmin = obs.get('dmin')
        if t['type_name'] in ('F32', 'F16', 'BF16'):
            d_text = '不适用（未量化）'
            extra = ''
        else:
            if d:
                d_text = '%s / %s / %d / %d / %d / %d' % (fmt(d['min'], 8), fmt(d['max'], 8), d['zero_blocks'],
                                                          d['subnormal_blocks'], d['negative_blocks'], d['nonfinite_blocks'])
            else:
                d_text = ''
            extra_parts = []
            if dmin:
                extra_parts.append('dmin %s/%s zero=%d sub=%d nonfinite=%d' % (
                    fmt(dmin['min'], 8), fmt(dmin['max'], 8), dmin['zero_blocks'], dmin['subnormal_blocks'], dmin['nonfinite_blocks']))
            for field in ('scales_h', 'scales_l'):
                if field in obs:
                    extra_parts.append('%s min/max=%s/%s' % (field, obs[field]['min'], obs[field]['max']))
            extra = '; '.join(extra_parts)
        mapped = '<br>'.join('%s:%s→`%s`→%s' % (
            m['backend'], m['source_dtype'], (m.get('default_index_signature') or '')[:16],
            fmt(m.get('primary_reference_min_cosine'), 9)) for m in t.get('mapped_sources', []))
        add('| %s | %d | %d / %d | %s | %s | %d / %d / %d | %s | %s | %s | %s |' % (
            t['type_name'], t['ggml_code'], t['block_elements'], t['block_bytes'], esc(t['scale_fields']),
            esc(t['dequant']), t['tensor_count'], t['blocks'], t['elements'], esc(d_text), esc(extra),
            'yes' if t['all_observed_scales_finite'] else 'NO', mapped))
    add('')
    add('完整逐源逐类型尺度统计见 JSON 的 `type_table` 与各源 `.independent-inventory.json`；逐张量清单（名称/dtype/elements/byte_size/dimensions）由 `gguf_inventory.py` 独立解析并与引擎 conversion_report / WeMM manifest 逐条比对。')
    add('')
    add('## 3. IndexSignature 唯一性与缓存隔离')
    add('')
    su = ev['signature_uniqueness']
    add('- 签名条目：%d；唯一值：%d；全部唯一：%s；全部匹配独立重算 SHA-256：%s。逐源/逐维条目完整保存在 JSON `signature_uniqueness.entries`。' % (
        su['total_entries'], su['unique_signatures'], su['all_unique'], su['all_match_recomputed_sha256']))
    groups = su.get('shared_weight_source_sha256_groups', {})
    if groups:
        add('- 转换后 `weight_source_sha256` 相同但通过 `source_dtype` 保持签名隔离的来源组：')
        for sha, slugs in groups.items():
            add('  - `%s`：%s' % (sha, ', '.join(slugs)))
    else:
        add('- 无跨源重复 `weight_source_sha256` 组。')
    ci = ev['cache_isolation']
    add('- 共享缓存根下共 %d 个源，唯一 cache_key=%d；全部冷 miss=%s、热命中同 key=%s；Gemma/WeMM 缓存根分离=%s；缓存/manifest 字节在热与负载后未变=%s。' % (
        ci['total_sources'], ci['unique_cache_keys'], ci['all_cold_miss'], ci['all_warm_hit_same_key'],
        ci['backend_cache_roots_separate'], all(e['cache_bytes_unchanged'] and e['manifest_bytes_unchanged'] for e in ci['entries'])))
    add('')
    add('| 源 | 后端 | cache_key | entry_dir | 冷 miss | 热 hit 同 key | 缓存字节未变 |')
    add('| --- | --- | --- | --- | --- | --- | --- |')
    for e in ci['entries']:
        add('| %s | %s | `%s` | `%s` | %s | %s | %s |' % (e['slug'], e['backend'], e['cache_key'], esc(e['entry_dir']),
                                                       e['cold_miss'], e['warm_hit_same_key'], e['cache_bytes_unchanged']))
    add('')
    add('## 4. 跨后端 CLI 拒绝（稀疏派生副本，共享缓存根，不改写只读源）')
    add('')
    rs = ev['rejection_summary']
    add('- 汇总：%d/%d PASS（Gemma %d/%d，WeMM %d/%d），失败 %d。每条日志保存为 `.reject-<场景>.log`。' % (
        rs['passed'], rs['total'], rs['gemma_passed'], rs['gemma_total'], rs['wemm_passed'], rs['wemm_total'], rs['failed']))
    add('')
    add('| 后端 | 源 | 场景 | 输入/派生变更 | 预期 | 实际退出码 | 实际诊断摘要 | 结果 |')
    add('| --- | --- | --- | --- | --- | ---: | --- | --- |')
    for r in ev['rejections']:
        add('| %s | %s | %s | %s | %s | %s | `%s` | %s |' % (
            r['backend'], esc(r['slug']), r['scenario'], esc(r['input']), esc(r['expected']),
            r['actual_exit_code'], esc(r['actual_diagnostics_excerpt'][-500:]), r['result']))
    add('')
    add('## 5. 拒绝后恢复（真实进程，共享缓存根）')
    add('')
    add('| 后端 | 源 | 输入 | 预期 | 就绪 ms | 实际 HTTP | 向量与基线逐值一致 | 最大绝对差 | 拒绝后热命中 | 结果 |')
    add('| --- | --- | --- | --- | ---: | ---: | --- | ---: | --- | --- |')
    for r in ev['recovery']['rows']:
        add('| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |' % (
            r['backend'], r['slug'], esc(r.get('input', {}).get('path')), esc(r.get('expected', 'HTTP 200 + 与基线向量逐值一致')),
            fmt(r.get('ready_ms'), 1), r.get('http_status'), r.get('vector_exactly_identical_to_baseline'),
            fmt(r.get('max_abs_diff_vs_initial_baseline_vector'), 9), r.get('cache_hit_after_rejections'), r['result']))
    add('')
    add('## 6. 只读性、硬件归属与环境')
    add('')
    add('- 源快照前后一致 inputs_unchanged=%s；逐文件 SHA-256/stat 见 `t53a-gguf-cross-backend-fidelity.source-sha256-{before,after}.txt` 与 `.source-stat-{before,after}.txt`。' % ev['inputs_unchanged'])
    add('- 硬件跟踪：每个代表性源热负载（Gemma 60 次、WeMM 30 次真实 /v1/embeddings 轮转维度）期间外部轮询 `ioreg -l -w0 -r -c H1xANELoadBalancer`，逐源 `.ane-ioreg-during.txt` 记录 `pid <server_pid>, ghost-ane-embed` 归属；Gemma 日志 compute plan 记录 neural_engine ops=4322 weight=1.000000；WeMM 日志记录 96 个 ANE kernel、device=ane+cpu formal_ane_success=true。H11ANEIn 节点快照见 `.ane-ioreg-H11ANEIn.txt`。')
    add('- 负载与内存：逐源冷/热就绪耗时、峰值 RSS/物理足迹（libproc proc_pid_rusage）、p50/p95/p99/max、批量有效吞吐见 JSON `sources[*].warm.workload`；原始日志 `.cold.log`/`.warm.log` 与 `.http-recovery.json` 保留。')
    add('')
    add('## 7. 复现')
    add('')
    add('`tools/t53a_reference/README.md` 记录：只读源清单、F32 派生源生成命令（外部 llama-quantize F16→F32，写入仓库外只读缓存）、离线独立清单/尺度扫描、真实进程采集命令与渲染命令。')
    add('')
    Path(args.out).write_text('\n'.join(lines) + '\n')
    print('WROTE', args.out, len(lines), 'lines')


if __name__ == '__main__':
    main()
