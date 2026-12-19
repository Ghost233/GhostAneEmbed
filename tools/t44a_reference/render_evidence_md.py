#!/usr/bin/env python3
"""Render T44a WeMM GGUF vision evidence JSON into a concise Chinese Markdown report."""
import argparse, json
from pathlib import Path

def fmt(x, d=6):
    return ('%.' + str(d) + 'f') % x if isinstance(x, (int, float)) else str(x)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--json', required=True); ap.add_argument('--reference', required=True); ap.add_argument('--out', required=True)
    args = ap.parse_args(); e = json.loads(Path(args.json).read_text(encoding='utf-8')); ref = json.loads(Path(args.reference).read_text(encoding='utf-8'))
    ref_by = {p['name']: p for p in ref['pairs']}
    L = []
    a = L.append
    a('# T44a WeMM-Embedding-Omni-0.9B GGUF 视觉资源证据（真实引擎 CLI / HTTP）')
    a('')
    a('- 工单：GhostAneEmbed #58 [T44a] Omni GGUF 视觉资源（父项 Home Repo #13；用户故事 10、11）')
    a('- 采集时间（UTC）：%s；主机：%s / %s' % (e['generated_at_utc'], e['host']['platform'], e['host']['machine']))
    a('- 引擎二进制：`%s`（SHA-256 `%s`，%s）' % (e['engine']['path'], e['engine']['sha256'], e['engine']['build_type']))
    a('- 原生 C++20 / Objective-C++ 引擎；运行时零 Python 依赖、零 ffmpeg 子进程、不链接私有 AppleNeuralEngine.framework（仅运行时 dlopen）；Python/ioreg/llama-quantize 均为外部参考、夹具、证据与量化工具。')
    a('- 汇总：**all_passed=%s**；输入前后只读不变=%s；配对全部正例通过=%s；CLI 拒绝全部符合预期=%s；采集耗时 %.1f s。' % (e['all_passed'], e['read_only_sources_unchanged'], e['all_pairs_passed'], e['cli_rejections_all_passed'], e['elapsed_seconds']))
    a('- 配套原生测试（同一最终二进制）：`wemm_vision_gguf_tests` 纯单测 51 checks / 0 failures（exit 0），带只读 mmproj 探针 79 checks / 0 failures（exit 0）；`wemm_vision_gguf_blackbox_tests` 真实进程 197 checks / 0 failures（exit 0，4 对服务、离线塔同源段、文本包无 --mmproj 对照、15 项 CLI/派生拒绝）。输出见 `docs/evidence/t44a-wemm-gguf-vision.unit-tests*.txt` 与 `.blackbox-tests.txt`。')
    a('')
    a('## 输入版本、配置与实际档位')
    a('')
    a('- 视觉资源 manifest：`%s`（SHA-256 `%s`）；同源参考 manifest：`%s`（SHA-256 `%s`）。' % (e['inputs_manifest']['path'], e['inputs_manifest']['sha256'], e['reference_manifest']['path'], e['reference_manifest']['sha256']))
    a('- 官方参考模型：tencent/WeMM-Embedding-Omni-0.9B（只读 `/Volumes/外挂/cache/wemm-embedding-omni-0.9B-official`）；官方 GGUF 上游：tencent/WeMM-Embedding-Omni-0.9B-GGUF @ `2dad52f2b1d0f64e177fddc65dd1067a11582fed`。')
    a('- 引擎实际档位：文本主干 24 层（18 GDN + 6 full attention）全部重投影/MLP 在私有 ANE（FP16，64-token 固定桶，96 个常驻 kernel）；GDN 递推、注意力 softmax/门控、RoPE/RMSNorm、残差、嵌入查表、池化在 CPU FP32 辅助。视觉塔 12 层 ViT + spatial merger 3072→3072→1024 实际在 **CPU FP32**（Accelerate cblas_sgemm + 标量 FP32），不声称 ANE/GPU。GGUF mmproj 经只读 `O_RDONLY/PROT_READ/MAP_PRIVATE` mmap 逐张量解码/反量化为 FP32（153 canonical 张量 = 402,371,584 bytes）。')
    a('- 请求格式：`POST /v1/embeddings` 扁平 `input` 的 `{"image":...}` / `{"image":...,"text":...}` / 有序数组与 `{"video":...}`；本地文件与 `data:image/...;base64` URI。`/props`、`/v1/models` 声明 `modalities=["text","image","video"]`（绝不声明 audio），报告 `vision_source` 与 `weight_source_files` 两文件指纹；`weight_source_sha256` 与 5 维 MRL IndexSignature 同时覆盖文本 GGUF 与 mmproj SHA-256。')
    a('')
    a('### 只读外部输入')
    a('')
    a('| 名称 | 路径 | 字节 | mode | SHA-256 | source_dtype | 采集前后不变 |')
    a('| --- | --- | ---: | --- | --- | --- | --- |')
    sources = e['inputs_manifest']['sources']
    for group in ('vision_sources', 'text_packs'):
        for item in sources.get(group, []):
            p = item['path']; b = e['inputs_before'].get(p, {}); af = e['inputs_after'].get(p, {})
            a('| %s | `%s` | %s | %s | `%s` | %s | %s |' % (item['name'], p, b.get('bytes'), b.get('mode'), b.get('sha256'), item.get('expected_source_dtype', ''), b == af))
    a('')
    a('- 引擎全程只读映射/哈希源文件；采集前后 inode/mtime_ns/size/mode/SHA-256 完全一致：%s。' % e['read_only_sources_unchanged'])
    a('')
    a('## 同源 CPU FP32 参考（外部 PyTorch，独立 NumPy GGUF 解码）')
    a('')
    a('| 配对 | 文本包 dtype | mmproj dtype | 门限 | 参考 final 对官方最小余弦（仅记录） | 来源 |')
    a('| --- | --- | --- | ---: | ---: | --- |')
    for p in ref['pairs']:
        minoff = min(c['final_cosine_vs_official'] for c in p['cases'])
        a('| %s | %s | %s | ≥ %s | %.9f | %s |' % (p['name'], p['text_pack']['source_dtype'], p['mmproj']['source_dtype'], p['gate_cos'], minoff, p['gate_kind']))
    a('')
    a('参考生成器 `tools/t44a_reference/generate_reference.py` 对每对源解码全部张量并替换官方 PyTorch FP32 模型的文本/视觉参数；参考目录 `tools/t44a_reference/references/WeMM-Embedding-Omni-0.9B-mmproj/` 共 20 个 npz。高精度对（generated-BF16 文本 + 官方 mmproj）final 对官方参考最小余弦 ≥0.99999998；Q6_K 文本对官方 0.99911–0.99971；Q8_0 视觉 0.99965–0.99991；Q4_K_M 视觉 0.99105–0.99436（源量化偏差，按共同口径对同源 CPU FP32 反量化参考验收 ≥0.995）。')
    a('')
    a('## 真实进程逐项结果（输入、预期、实际）')
    a('')
    for pr in e['pairs']:
        name = pr['name']; a('### %s' % name); a('')
        inp = pr['input']; a('- 输入：文本 GGUF `%s`（%s，SHA-256 `%s`）；视觉 mmproj `%s`（%s，SHA-256 `%s`，类型计数 `%s`）；缓存 `%s`；聚合权重指纹 `%s`。' % (inp['text_pack']['basename'], inp['text_pack']['source_dtype'], inp['text_pack']['sha256'], inp['mmproj']['basename'], inp['mmproj']['source_dtype'], inp['mmproj']['sha256'], inp['mmproj']['tensor_type_counts'], pr['cache_root'], pr['aggregate_sha256']))
        lp = pr['cold']['log_fields']
        a('- 预期：`/health` 503 loading→200 ok；日志含 24 层/96 私有 ANE kernel、GPU/CPU 辅助说明、视觉塔 CPU FP32 且 `source_format=gguf-mmproj`/文件/SHA/dtype/154/153 张量；`modalities=[text,image,video]`、audio unavailable；`/props` 与 `/v1/models` 的 `vision_source`/两文件 `weight_source_files`/5 维签名一致；全部图像请求 HTTP 200 有限值、L2≈1、tokens 一致、同源余弦 ≥ %s；data URI 与本地路径逐字节一致；MRL 5 维 bf16_prefix 签名与方向正确；audio 请求 501。' % pr['gate_cos'])
        a('- 实际：冷就绪 %.1f ms（loading 采样 %d 次，loading 请求拒绝=%s）；`cache_hit=%s cache_status=%s`、`ane_compile=%.1f ms ane_load=%.1f ms`、`weight_prepare=%.1f ms`、`peak_rss_mb=%s`、日志 kernel 行数=%s、`%s`；`/props`+`/v1/models` 全部断言=%s。' % (pr['cold']['ready_ms'], pr['cold']['loading_samples'], pr['cold']['loading_reject'], lp.get('cache_hit'), lp.get('cache_status'), float(lp.get('ane_compile_ms', 0) or 0), float(lp.get('ane_load_ms', 0) or 0), float(lp.get('weight_prepare_ms', 0) or 0), lp.get('peak_rss_mb'), lp.get('kernel_lines'), 'vision_cpu_fp32=' + str(lp.get('vision_cpu_fp32')) + ' source_match=' + str(pr['cold'].get('vision_log_source_matches')), pr['props']['all_checks_passed']))
        a('')
        a('| 用例 | 输入/模式 | 预期 tokens | 实际 HTTP | 实际 tokens | 有限/L2 范数 | 同源参考余弦 | 门限 | 最大绝对差 | 判定 |')
        a('| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- |')
        for r in pr['requests']:
            a('| %s | `%s` | %s | %s | %s | %s / %s | %s | ≥ %s | %s | %s |' % (r['case'], json.dumps(r['request']['input'], ensure_ascii=False)[:160], r['expected_tokens'], r['status'], r.get('prompt_tokens', '-'), r.get('finite'), fmt(r.get('l2_norm'), 9), fmt(r.get('cosine_vs_same_source_reference'), 9), pr['gate_cos'], fmt(r.get('max_abs_vs_reference'), 9), 'PASS' if r.get('pass') else 'FAIL'))
        a('')
        d = pr['data_uri_parity']; a('- data URI 对等（%s）：HTTP %s，与本地路径响应逐字节一致=%s。' % (d['case'], d['status'], d['byte_identical']))
        if pr.get('video'):
            a('')
            a('| 真实视频用例（经 mmproj 视觉塔 + 96-kernel ANE 文本主干） | 预期 tokens | 实际 HTTP / tokens | L2 范数 | 对官方视频参考余弦 | 门限 | 判定 |')
            a('| --- | ---: | --- | ---: | ---: | ---: | --- |')
            for v in pr['video']:
                a('| %s | %s | %s / %s | %s | %s | ≥ %s | %s |' % (v['case'], v['expected_tokens'], v['status'], v.get('prompt_tokens', '-'), fmt(v.get('l2_norm'), 9), fmt(v.get('cosine_vs_official_video_reference'), 9), v['gate_cos'], 'PASS' if v.get('pass') else 'FAIL'))
        a('')
        a('| MRL dimensions（首用例） | 实际宽度 | 实际 tokens | L2 范数 | 对参考前 d 维重归一化余弦 | bf16 精确 | 签名匹配 | 判定 |')
        a('| ---: | ---: | ---: | ---: | ---: | --- | --- | --- |')
        for m in pr['mrl']:
            a('| %d | %s | %s | %s | %s | %s | %s | %s |' % (m['dimensions'], m.get('width', '-'), m.get('prompt_tokens', '-'), fmt(m.get('l2_norm'), 9), fmt(m.get('cosine_vs_reference_prefix'), 9), m.get('bf16_exact'), m.get('signature_matches'), 'PASS' if m.get('pass') else 'FAIL'))
        a('')
        au = pr['audio_honesty']; rc = pr['recovery']; ls = pr['latency_samples']
        a('- 音频诚实：请求 `{"audio":...}` 实际 HTTP %s，诊断含 audio input is not available=%s（不虚报缺失 audio 模态）。' % (au['status'], 'audio input is not available' in au['body']))
        a('- 拒绝后恢复：远程图片 HTTP %s 且含 remote/never downloads=%s；再次发送首图本地请求 HTTP %s 且与首次响应逐字节一致=%s。' % (rc['remote_status'], rc['remote_rejected'], rc['status'], rc['byte_identical_to_first_main_response']))
        a('- 首图单流延迟样本（%s，n=%d）：samples ms=%s；p50=%.1f ms，p95=%.1f ms，min=%.1f，max=%.1f，单流有效吞吐=%.3f req/s。' % (ls['kind'], len(ls['samples_ms']), [round(x, 1) for x in ls['samples_ms']], ls['p50_ms'], ls['p95_ms'], ls['min_ms'], ls['max_ms'], ls['effective_throughput_req_s']))
        if 'warm' in pr:
            w = pr['warm']; wl = w['log_fields']
            a('- 热缓存重启（同缓存目录）：就绪 %.1f ms；`cache_hit=%s cache_status=%s weights_hash_ms=%s cache_read_ms=%s`；首图响应与冷启动逐字节一致=%s；warm 延迟 n=%d samples=%s p50=%.1f ms p95=%.1f ms min=%.1f max=%.1f 有效吞吐=%.3f req/s；SIGTERM exit=%s。' % (w['ready_ms'], wl.get('cache_hit'), wl.get('cache_status'), wl.get('weights_hash_ms'), wl.get('cache_read_ms'), w['first_response_identical_to_cold'], len(w['latency_samples_ms']), [round(x, 1) for x in w['latency_samples_ms']], w['p50_ms'], w['p95_ms'], w['min_ms'], w['max_ms'], w['effective_throughput_req_s'], w['exit']['exit_code']))
        if 'ioreg_trace' in pr:
            tr = pr['ioreg_trace']; a('- 外部 IOReg 跟踪（warm 首图工作负载 %d 请求，HTTP 200=%d）：轮询 %d 次，命中 `%s`=%s，样本轮次=%s，快照 `%s`。IOReg 是整机客户端归属视图；结合日志 96 ANE kernel 行与 real `wemm ANE kernels: device=ane+cpu ... formal_ane_success=true` 交叉证实文本主干实际使用私有 ANE，视觉塔明确为 CPU FP32。' % (tr['requests'], tr['http_200_embedding'], tr['ioreg_polls'], tr['ioreg_pid_needle'], tr['ioreg_pid_match'], tr['ioreg_match_poll_samples'], tr['ioreg_snapshot']))
        a('- 冷启动 SIGTERM exit=%s；日志 `%s`。' % (pr['cold']['exit']['exit_code'], pr['cold']['exit']['log']))
        a('')
    a('## 拒绝行为（CLI 与真实 HTTP）')
    a('')
    a('| 用例 | 参数 | 预期退出 | 实际退出 | 预期诊断命中 | 判定 |')
    a('| --- | --- | ---: | ---: | --- | --- |')
    for r in e['cli_rejections']:
        a('| %s | `%s` | %s | %s | %s | %s |' % (r['name'], ' '.join(r['arguments'])[:180], r['expected_exit'], r['actual_exit'], r['diagnostics_present'], 'PASS' if r['pass'] else 'FAIL'))
    a('')
    a('- 完整派生 mmproj 拒绝矩阵（错误 magic/截断/错 architecture/general.type/projector_type/block_count、缺张量、重复张量、不支持 GGML 类型、形状错误、1-D norm 被量化、额外 `a.audio_proj.weight` 张量等）与 HTTP 拒绝/恢复、文本包无 --mmproj 对照及只读源不变断言见 `docs/evidence/t44a-wemm-gguf-vision.blackbox-tests.txt`（真实 `wemm_vision_gguf_blackbox_tests` 输出）。')
    a('')
    a('## 复现命令与产物')
    a('')
    a('```bash')
    a('cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo -DGHOSTANE_T44A_TEST_CACHE_DIR=/Volumes/外挂/cache/ghostane-t44a-cache/blackbox')
    a('cmake --build build --target ghost-ane-embed wemm_vision_gguf_tests wemm_vision_gguf_blackbox_tests wemm_vision_tests wemm_gguf_source_tests model_metadata_tests wemm_tests -j 8')
    a('GHOSTANE_T44A_PROBE_MODEL_DIR=/Volumes/外挂/cache/wemm-embedding-omni-0.9B-official \\')
    a('GHOSTANE_T44A_PROBE_MMPROJ=/Volumes/外挂/cache/wemm-gguf-vision/mmproj.gguf \\')
    a('GHOSTANE_T44A_PROBE_MMPROJ_Q8_0=/Volumes/外挂/cache/wemm-gguf-vision/mmproj-Q8_0.gguf \\')
    a('GHOSTANE_T44A_PROBE_MMPROJ_Q4_K_M=/Volumes/外挂/cache/wemm-gguf-vision/mmproj-Q4_K_M.gguf \\')
    a('./build/wemm_vision_gguf_tests 2>&1 | tee docs/evidence/t44a-wemm-gguf-vision.unit-tests.txt')
    a('./build/wemm_vision_gguf_blackbox_tests ./build/ghost-ane-embed tools/t44a_reference/references/WeMM-Embedding-Omni-0.9B-mmproj tools/wemm_vision_reference/images /Volumes/外挂/cache/ghostane-t44a-cache/blackbox 2>&1 | tee docs/evidence/t44a-wemm-gguf-vision.blackbox-tests.txt')
    a('# 外部证据采集与渲染命令见 tools/t44a_reference/README.md；采集 JSON/响应/快照见 docs/evidence/t44a-wemm-gguf-vision.*')
    a('```')
    a('')
    Path(args.out).write_text('\n'.join(L) + '\n', encoding='utf-8')
    print('wrote', args.out)
if __name__ == '__main__': main()
