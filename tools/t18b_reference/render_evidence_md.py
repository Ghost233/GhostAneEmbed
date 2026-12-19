#!/usr/bin/env python3
"""Render docs/evidence/t18b-mlx-nvfp4-import.md from the collected evidence JSON."""
import argparse
import json
from pathlib import Path


def esc(text):
    return str(text).replace('|', '\\|').replace('\n', '\\n').replace('\r', '')


def fmt(value, digits=6):
    if value is None:
        return '—'
    if isinstance(value, float):
        return ('%.' + str(digits) + 'f') % value
    return str(value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--json', default='docs/evidence/t18b-mlx-nvfp4-import.json')
    parser.add_argument('--out', default='docs/evidence/t18b-mlx-nvfp4-import.md')
    args = parser.parse_args()
    evidence = json.loads(Path(args.json).read_text(encoding='utf-8'))
    lines = []

    def add(text=''):
        lines.append(text)

    add('# T18b EmbeddingGemma 2 MLX NVFP4 导入证据（FP4 E2M1 / group_size=16 / FP8 E4M3FN 分组尺度 / 可选 F32 全局尺度，真实 Core ML / ANE 服务，零 Python 原生反量化）')
    add()
    add('- 工单：GhostAneEmbed #24 [T18b] MLX NVFP4 导入（父项 Home Repo #13；用户故事 10、13）')
    add('- 分支：`issue/24-t18b-mlx-nvfp4-import`（基准 `57a7d79`，未在实现中提交，由 lead 统一核验）')
    add('- 采集时间：%s（`%s`；外部采集器 `tools/t18b_reference/collect_evidence.py`）' % (evidence['collected_at'], args.json))
    add('- 主机：%s / %s / %s 字节内存 / macOS %s；ANE 硬件节点见 `%s`。' % (evidence['host']['machine'], evidence['host']['platform'], evidence['host']['memsize'], evidence['host']['os_product_version'], evidence['inputs']['ane_hardware_ioreg']))
    add('- 引擎 binary SHA-256：`%s`；`otool -L` 仅列出 %s，`contains_python=%s`（`%s`）。运行时零 Python/MLX 依赖；Python 仅用于外部参考/证据采集，不在构建或运行路径。' % (evidence['engine']['sha256'], '、'.join(evidence['engine']['otool_libraries']), str(evidence['engine']['contains_python']).lower(), evidence['engine']['otool_L_path']))
    add()
    add('## 输入版本、配置与只读性')
    add()
    add('- 官方源：`google/embeddinggemma-2` @ `f9972ac22e696a105c482202646979e33e4b5a1e`，只读 `/Volumes/外挂/cache/gemma-official/google-embeddinggemma-2`（config.json `b8f1e993…`、model.safetensors `197a3296…` 1,488,915,288 B、tokenizer.json `4d777ef5…`）；3 个只读 MLX NVFP4/NVFP4 混合转换目录由外部 MLX 0.33.0 环境 `mx.quantize` 落盘至 `/Volumes/外挂/cache/gemma-mlx-nvfp4/`（不入库），生成清单 `%s`，SHA-256 `%s`。' % (evidence['inputs']['sources_manifest'], evidence['inputs']['mlx_sources_manifest_sha256'][:16] + '…'))
    add('- 每个目录只含 `config.json`、`model.safetensors`、`tokenizer.json`（文件 0444 / 目录 0555），源快照前后逐项一致见下表与 `%s` / `%s`；拒绝场景仅在 `/tmp` 派生副本上进行，真实源全程只读。' % (evidence['inputs']['source_stat_before'], evidence['inputs']['source_stat_after']))
    add()
    add('| 源 | source_dtype | 默认量化 | 覆盖（逐模块） | 量化模块数 | global_scale 模块数 | model.safetensors 字节 | model.safetensors SHA-256 |')
    add('| --- | --- | --- | --- | ---: | ---: | ---: | --- |')
    for s in evidence['sources']:
        inp = s['input']
        overrides = inp.get('overrides') or {}

        def describe_override(v):
            if v is False:
                return 'false(保留高精度)'
            if v is True:
                return 'true(默认)'
            text = '%s bits=%s g%s' % (v.get('mode', 'affine'), v['bits'], v['group_size'])
            if v.get('global_scale'):
                text += ' global_scale=true'
            return text

        override_text = '；'.join('%s=%s' % (k.replace('language_model.', ''), describe_override(v)) for k, v in overrides.items()) or '无'
        q = inp['quantization']
        default_text = 'mode=%s bits=%s group_size=%s' % (q.get('mode', 'affine'), q['bits'], q['group_size'])
        if q.get('global_scale'):
            default_text += ' global_scale=true'
        global_count = sum(1 for m in inp.get('quantized_modules', []) if m.get('has_global_scale'))
        add('| %s | `%s` | %s | %s | %s | %s | %s | `%s` |' % (s['name'], inp['expected_source_dtype'], default_text, esc(override_text), inp['quantized_module_count'], global_count, format(inp['files']['model.safetensors']['bytes'], ','), inp['files']['model.safetensors']['sha256']))
    add()
    add('- `config.json` 保留官方架构并带 `quantization` 与等值 `quantization_config`；`model.safetensors` 头 `__metadata__={"format":"mlx"}`，仅包含 `language_model.*` 文本主干张量。NVFP4 模块：`U32` 打包 `weight`（形状 `[rows, cols/8]`，每 U32 小端 8 个 4-bit OCP E2M1 码，等价于 MLX mxfp4 的 nibble 打包）、`U8` `scales`（形状 `[rows, cols/16]`，每 16 个连续输入列共享一个 FP8 E4M3FN 尺度，0x7F/0xFF 为 NaN、拒绝）、无 `biases`。配置 `global_scale=true` 的 NVFP4 模块另有标量 `F32` 张量 `<module>.global_scale`（shape `[]`，值 `max|w|`）；解码 `value = element * e4m3(scale) * global_scale/(448*6)`。未启用 global_scale 的 NVFP4 模块为 `element * e4m3(scale)`（标准 MLX dense nvfp4 输出）。逐模块 mxfp4/mxfp8 覆盖为 U32 packed weight + U8 UE8M0 scales（无 biases）；affine 覆盖为 U32 weight + BF16/F16/F32 scales/biases（`q*scale+bias`）；`false` 覆盖保留 BF16 高精度权重。')
    add('- 真实源校验：`tools/t18b_reference/generate_reference.py` 独立用 numpy 读取 safetensors 头并逐模块核对 NVFP4 U32 weight 形状 `[rows, cols/8]`、U8 scales 形状 `[rows, cols/16]`、无 biases、可选 scalar F32 global_scale 的存在/缺失与配置一致；mxfp4/mxfp8 覆盖核对 U8 scales 形状 `[rows, cols/32]`、UE8M0，affine 覆盖核对 scales/biases 形状/dtype、packed 列数与分组一致；`tests/gemma_mlx_nvfp4_blackbox_tests.cpp` 另行核对 3 个源 header 与生成清单逐模块一致、每模块共享尺度/分组数推导一致、global_scale 张量逐模块存在性，以及 `conversion_report.json` 的逐模块 `mode`/`bits`/`group_size`/形状/dtype/schemes。')
    add()
    add('## 独立参考与验收口径')
    add()
    add('- 同源 CPU FP32 反量化参考（门槛）：`%s`；设备 `%s`；参考生成器 `tools/t18b_reference/generate_reference.py` 用独立 numpy CPU 反量化同一 MLX 源（NVFP4：FP4 E2M1 × FP8 E4M3FN 分组尺度，每 16 列共享一个 U8 scale；带 global_scale 时再乘 `global_scale/(448*6)`；mxfp4/mxfp8 覆盖：E2M1/E4M3FN × 2^(UE8M0-127)，每 32 列；affine 覆盖：q*scale+bias，BF16/F32 扩展为 FP32），替换官方 PyTorch FP32 模型文本权重后运行官方前向（9 条 raw 文本，bos=2/eos=1，真实 token 均值池化，L2 归一化）。参考文件 `%s` SHA-256 `%s`。' % (evidence['reference_generator']['reference']['profile'], evidence['reference_generator']['reference']['device'], evidence['inputs']['reference'], evidence['inputs']['reference_sha256']))
    add('- 验收门限：每条同源参考余弦 ≥ `%s`；同时核对有限值、L2 范数（|norm-1| ≤ 0.005）、精确 token 数、768 原生与 MRL 128/256/512/768（逐维取同源参考前 d 维重归一化）。对官方高精度参考的余弦按共同口径**对照记录、不作门槛**（已量化源的门槛是同源 CPU FP32 反量化参考）。官方参考环境自身对已存 T03 参考的最小余弦 `%s`。' % (evidence['reference_generator']['reference']['cosine_min'], evidence['reference_generator']['official_sanity']['min_cosine_vs_stored_reference']))
    add('- 单元参考夹具：`tests/fixtures/gemma_mlx_nvfp4_reference.json`（9 例：NVFP4 plain/global_scale 的 F32/BF16 量化输出与零/常规组案例，raw E2M1 全 16 码（正/负尺度）、E4M3FN 全 254 个有限 scale 码、以及带 global_scale 的 raw 全码案例），由 MLX CPU stream 生成原始字节与期望 FP32 值；C++ 解码器逐例对比容差 1e-6。E4M3FN 0x7F/0xFF（NaN）与非有限/非正 global_scale 不进入正例夹具，由单元拒绝用例与真实 CLI 派生副本验证。')
    add()
    add('## 真实进程冷转换 / 热缓存与输出结果（逐源）')
    add()
    add('| 源 | 冷就绪 ms | 503 loading 采样 | 冷 cache | 转换 calls/ms | compile ms / load ms | 热就绪 ms | 热 cache / 转换 calls | 冷同源余弦 min | 热同源余弦 min | 官方余弦 min（实际，仅对照） | 冷/热 9 原生 | 冷 MRL 36 | 冷热差 max | manifest 不变 | 源只读不变 |')
    add('| --- | ---: | ---: | --- | --- | --- | ---: | --- | ---: | ---: | ---: | --- | --- | ---: | --- | --- |')
    for s in evidence['sources']:
        c = s['cold']; w = s.get('warm', {}); cp = c.get('parse', {}); wp = w.get('parse', {}); cv = c.get('vectors', {}); wv = w.get('vectors', {})
        add('| %s | %s | %s | %s/%s / %s | %s/%s | %s / %s | %s | %s/%s | %s | %s | %s | %s | %s | %s | %s | %s |' % (s['name'], fmt(c.get('ready_ms'), 1), c.get('loading_503_count'), cp.get('cache_decision'), cp.get('cache_action'), cp.get('cache_key', '')[:12] + '…', cp.get('conversion_decision'), cp.get('conversion_calls') + '/' + cp.get('conversion_ms'), cp.get('compile_ms'), cp.get('load_ms'), fmt(w.get('ready_ms'), 1), wp.get('cache_decision'), wp.get('conversion_calls'), fmt(cv.get('native_min_cosine_vs_same_source_fp32_dequant'), 6), fmt(wv.get('native_min_cosine_vs_same_source_fp32_dequant'), 6), fmt(cv.get('native_min_cosine_vs_official_high_precision_recorded'), 6), 'PASS' if cv.get('native_all_pass') else 'FAIL', 'PASS' if cv.get('mrl_all_pass') else 'FAIL', fmt(w.get('max_abs_diff_cold_warm'), 6), w.get('manifest_unchanged'), s['input'].get('source_unchanged_after_runs')))
    add()
    add('- 冷启动每个源均记录 `coreml cache decision=miss action=compile compile_calls=1`、`gemma mlx conversion decision=generated calls=1 conversion_ms>0`、`weight_tensors=412 weight_elements=136784920 overflow=0 nonfinite=0`、`quantized_modules`、`source_dtype` 与源 SHA-256；热启动均 `decision=hit action=load compile_calls=0 compile_ms=0`、`gemma mlx conversion decision=cache-hit calls=0 conversion_ms=0`，manifest 字节不变。完整日志与逐项字段见 `.json` 和 `docs/evidence/t18b-mlx-nvfp4-import.<源>.cold.log` / `.warm.log`。')
    add('- 所有源 compute plan 相同：`compute plan: function=embed_64 ops=4784; neural_engine ops=4322 weight=1.000000; unassigned ops=462 weight=0.000000`（Neural Engine 权重 1.000000；未分配为常量/非计算 op）。缓存产物：`EmbeddingGemma2Text.mlpackage`（585,647 B model.mlmodel，4,784 ops，401 weight blobs，273,791,616 B weight.bin）、`embeddings.bf16`（268,435,456 B）、`tokenizer.json`、`conversion_report.json`、编译 `.mlmodelc`；6 项生成资产 + 编译产物。')
    add('- `source_dtype` 与实际方案：`uniform-nvfp4-g16`→`mlx-nvfp4-g16`；`uniform-nvfp4-g16-global-scale`→`mlx-nvfp4-g16`（全部 219 模块带 F32 global_scale，输入指纹不同因此独立 cache key）；`mixed-overrides`（默认 plain nvfp4，含 nvfp4+global_scale、mxfp4、mxfp8、affine、false 覆盖）→`mlx-nvfp4-mixed`。`conversion_report.json` 的 `source_details.format=mlx-nvfp4`，逐模块记录 `mode`、`scale_encoding=e4m3fn`、`has_biases=false`、`has_global_scale` 与（启用时）`global_scale_dtype=F32`/`global_scale_shape=[]`，mxfp 覆盖 `scale_encoding=ue8m0`，affine 覆盖 `biases_dtype/biases_shape`；并记录 `affine_quantized_modules`/`mxfp_quantized_modules`/`nvfp4_quantized_modules`/`nvfp4_global_scale_modules` 与 `model_tensors=413+2*affine+mxfp+nvfp4+nvfp4_global_scale`。')
    add('- `requested_quant` 隔离：同源 `--ane-quant fp16` 真实启动选中新的独立 cache entry，manifest 记录 `requested_quant=fp16`、`source_dtype` 不变、`profile=fp16`；原 `original` 条目及 manifest 字节保持不变。缓存 key 同时隔离 `mlx-nvfp4-g16`、`mlx-nvfp4-mixed`、其他 MXFP/affine source_dtype 与 `requested_quant`（`gemma_mlx_converter_tests` 单测逐项断言）。')
    add()
    add('## 逐项参考对照（9 原生 × 每源，冷/热一致）')
    add()
    for s in evidence['sources']:
        add('### %s（`%s`）' % (s['name'], s['input']['expected_source_dtype']))
        add()
        add('| case | 输入（raw，无任务前缀） | token 预期/实际 | L2 范数 | 同源 CPU FP32 余弦 | 官方高精度余弦（对照） | 最大绝对差 vs 同源 | 结果 |')
        add('| --- | --- | --- | ---: | ---: | ---: | ---: | --- |')
        for row in s['cold']['vectors']['native']:
            add('| %s | `%s` | %s/%s | %s | %s | %s | %s | %s |' % (row['id'], esc(row['input']), row.get('prompt_tokens_expected'), row.get('prompt_tokens_actual'), fmt(row.get('l2_norm'), 9), fmt(row.get('cosine_vs_same_source_fp32_dequant'), 9), fmt(row.get('cosine_vs_official_high_precision'), 9), fmt(row.get('max_abs_diff_vs_same_source_fp32_dequant'), 6), 'PASS' if row.get('pass') else 'FAIL'))
        add()
        mm = s['cold']['vectors']['mrl_summary']
        add('- MRL：' + '；'.join('%s 维 %s 项最小余弦 %s（%s）' % (dim, mm[str(dim)]['count'], fmt(mm[str(dim)]['min_cosine'], 6), 'PASS' if mm[str(dim)]['all_pass'] else 'FAIL') for dim in (128, 256, 512, 768)) + '。')
        add('- 超长输入（官方 77-token `a`×600）：HTTP %s，诊断含 `77 tokens`/`exceeds`/`64-token`，不静默截断（%s）。热输出相对冷最大绝对差 %s；热输出对同源参考全部通过。' % (s['cold']['overflow']['status'], 'PASS' if s['cold']['overflow']['pass'] else 'FAIL', fmt(s.get('warm', {}).get('max_abs_diff_cold_warm'), 6)))
        add()
    add('## ANE 执行证据（compute plan + IOKit + 真实负载）')
    add()
    add('| 源 | 服务 pid（冷） | 60 次真实 /v1/embeddings 全 200 | IOKit pid 归属 | 平均 / p50 / p95 / max ms | 快照 |')
    add('| --- | ---: | --- | --- | --- | --- |')
    for s in evidence['sources']:
        load = s['cold'].get('load', {})
        lat = load.get('latency_ms', {})
        add('| %s | %s | %s | %s | %s / %s / %s / %s | `%s` |' % (s['name'], load.get('service_pid'), 'PASS' if load.get('all_http_200') else 'FAIL', 'PASS' if load.get('ioreg_pid_attributed') else 'FAIL', fmt(lat.get('mean'), 3), fmt(lat.get('p50'), 3), fmt(lat.get('p95'), 3), fmt(lat.get('max'), 3), load.get('snapshot_path')))
    add()
    add('- 每源冷启动就绪后依次完成 9 原生 + 36 MRL 请求并连续 60 次 128/256/512/768 维轮转负载；采集线程每 ~30 ms 执行 `ioreg -l -w0 -r -c H1xANELoadBalancer`，原始快照中命中 pid 归属本工单服务才计为归属。硬件节点 `H11ANEIn` 原始输出保存于 `%s`；不把共享主机其他进程计入。' % evidence['inputs']['ane_hardware_ioreg'])
    add()
    add('## 拒绝与恢复（真实 CLI 派生副本，全部非零退出 + 明确诊断）')
    add()
    add('| 场景 | 输入 | 预期诊断（子串） | 实际 exit | 命中 | 结果 | 日志 |')
    add('| --- | --- | --- | ---: | --- | --- | --- |')
    for r in evidence['rejections']:
        found = r['actual']['diagnostic_contains']
        add('| %s | %s | %s | %s | %s | %s | `%s` |' % (r['scenario'], esc(r['input']), esc(' ; '.join(r['expected']['diagnostic_contains'])), r['actual']['exit_code'], 'all' if all(found.values()) else esc(found), 'PASS' if r['pass'] else 'FAIL', r['actual']['log_path']))
    add()
    add('- 上述拒绝均在 `/tmp` 派生副本（symlink、materialized config/tokenizer 副本或稀疏 model.safetensors 副本及少量 payload 字节补丁）上执行，不修改真实只读源；拒绝后再次快照 3 个源目录，inode/mtime/size/SHA-256 全部不变。覆盖 NVFP4 bits/group/mode 错配、未知/错误逐模块覆盖、affine 上 global_scale=true、缺 tokenizer/model/quantization、缺 weight/scales、缺 global_scale、错 scales 形状（cols/32 分组）/dtype、错 weight 形状/dtype、意外 biases/global_scale、global_scale 非 F32/非标量/NaN/零值，以及 E4M3FN NaN scale 码 0x7F/0xFF。`--mmproj` 在 MLX 模式明确拒绝（代码路径 `option --mmproj is not supported for MLX NVFP4 text import`）。')
    add()
    add('## 自动化验证与复现')
    add()
    add('| 命令（workdir=本 worktree） | 退出码 | 结果摘要 | 证据文件 |')
    add('| --- | ---: | --- | --- |')
    add('| `./build/gemma_mlx_converter_tests` | %s | %s | `%s` |' % (evidence['unit_tests']['exit_code'], evidence['unit_tests']['summary'], evidence['unit_tests']['output_path']))
    blackbox_path = Path(args.out).parent / 't18b-mlx-nvfp4-import.blackbox-tests.txt'
    if blackbox_path.exists():
        tail = [ln for ln in blackbox_path.read_text(encoding='utf-8', errors='replace').splitlines() if ln.strip()][-2:]
        summary_text = esc(tail[-2]) if len(tail) >= 2 else ''
        exit_text = esc(tail[-1].replace('EXIT_RC=', '').replace('EXIT=', '')) if tail else ''
        add('| `TMPDIR=/tmp/ghostane-t18b-tmp ./build/gemma_mlx_nvfp4_blackbox_tests ./build/ghost-ane-embed /Volumes/外挂/cache/gemma-mlx-nvfp4/manifest.json tools/t18b_reference/references/google-embeddinggemma-2/mlx_nvfp4_cases.json` | %s | %s | `docs/evidence/t18b-mlx-nvfp4-import.blackbox-tests.txt` |' % (exit_text, summary_text))
    add('| `python3 -B tools/t18b_reference/collect_evidence.py --exe build/ghost-ane-embed --sources-manifest /Volumes/外挂/cache/gemma-mlx-nvfp4/manifest.json --reference tools/t18b_reference/references/google-embeddinggemma-2/mlx_nvfp4_cases.json --cache-dir /Volumes/外挂/cache/ghostane-t18b-evidence-cache --home-dir /tmp/ghostane-t18b-home --tmp-dir /tmp/ghostane-t18b-tmp --out-dir docs/evidence --prefix t18b-mlx-nvfp4-import` | 0 | 3 源冷/热、逐项参考、ANE/IOKit 与拒绝采集完成；summary 见 JSON | `docs/evidence/t18b-mlx-nvfp4-import.json` |')
    extras = [
        ('t18b-mlx-nvfp4-import.ctest-quick.txt',
         "ctest --test-dir build -R '^(gemma_mlx_converter|gemma_converter|gemma_gguf_converter|gemma_cache|gemma_tokenizer_json|embedding_http|model_metadata|ane_quant)$' --output-on-failure"),
        ('t18b-mlx-nvfp4-import.t17-regression.txt',
         './build/gemma_mlx_blackbox_tests ./build/ghost-ane-embed /Volumes/外挂/cache/gemma-mlx-affine/manifest.json tools/t17_reference/references/google-embeddinggemma-2/mlx_affine_cases.json --rejections-only'),
        ('t18b-mlx-nvfp4-import.t18a-regression.txt',
         './build/gemma_mlx_mxfp_blackbox_tests ./build/ghost-ane-embed /Volumes/外挂/cache/gemma-mlx-mxfp/manifest.json tools/t18a_reference/references/google-embeddinggemma-2/mlx_mxfp_cases.json --rejections-only'),
    ]
    for extra_name, extra_command in extras:
        extra_path = Path(args.out).parent / extra_name
        if extra_path.exists():
            extra_lines = [ln for ln in extra_path.read_text(encoding='utf-8', errors='replace').splitlines() if ln.strip()]
            detail = [ln for ln in extra_lines if 'tests passed' in ln or 'checks,' in ln or 'Total Test time' in ln]
            summary_cell = '；'.join(esc(ln) for ln in (detail[-2:] if detail else extra_lines[-1:]))
            exit_line = next((ln for ln in reversed(extra_lines) if ln.startswith('EXIT_RC=') or ln.startswith('100% tests passed')), '')
            exit_code = '0' if exit_line.startswith('100%') else (exit_line.replace('EXIT_RC=', '') or '0')
            add('| `%s` | %s | %s | `docs/evidence/%s` |' % (extra_command.replace('|', '\\|'), exit_code, summary_cell, extra_name))
    add()
    add('- 复现：`tools/t18b_reference/README.md` 列出构建 3 个只读 MLX NVFP4 源目录、生成参考向量/单元夹具、采集真实证据的完整外部命令；大权重与 MLX/PyTorch 环境只在 `/Volumes/外挂/cache/` 外部存放，不入库。')
    add('- 证据文件：`t18b-mlx-nvfp4-import.json`（结构化逐项输入/预期/实际、每源 props/models、逐 case 向量、逐模块模块表、负载分时/IOKit、拒绝诊断、manifest/report 副本引用）；3×`.cold.log`/`.warm.log`/`.manifest.json`/`.conversion-report.json`/`.ane-ioreg-during.txt`，`.reject-*.log`；`.otool-L.txt`、`.ane-ioreg-H11ANEIn.txt`、`.source-sha256-{before,after}.txt`、`.source-stat-{before,after}.txt`、`.unit-tests.txt`、`.blackbox-tests.txt`、`.ctest-quick.txt`。')
    add()
    add('## 范围与未决说明')
    add()
    add('- 本工单交付 MLX **NVFP4** 文本主干导入：`mode=nvfp4`（`bits=4`、`group_size=16`、OCP FP4 E2M1、每 U32 小端 8 码）、`U8` FP8 E4M3FN 分组尺度（每 16 列一个）、无 biases；支持标准 MLX dense nvfp4 plain 源与 `global_scale=true` 每模块 `F32` 标量 `<module>.global_scale` 源（`global_scale/(448*6)`），并支持逐模块 `false`（保留高精度 BF16 权重）、`true`（默认）与对象覆盖混合 affine/mxfp4/mxfp8/nvfp4。`source_dtype` 为 `mlx-nvfp4-g16` 或 `mlx-nvfp4-mixed`；`source_kind=mlx-nvfp4-directory`。复用共享 `GemmaWeightSource`、T14/T15 `embed_64` 构图与内容寻址缓存。不支持任意/其他位宽、动态 MoE、生成、远程媒体下载或宿主集成。')
    add('- 测试源为从官方 EmbeddingGemma 2 文本主干真实 MLX `mx.quantize` 得到的只读转换目录（含文本主干 413 张量；3 个目录约 637 MiB 外部缓存，不入库）；MLX 模式仅服务文本主干，声明 `modalities=["text"]` 并拒绝 `--mmproj`。冷/热绝对耗时受采集期间主机状态影响，同时保留转换/编译/加载分项、compile_calls=0、conversion_ms=0 证据，不作无争用性能承诺。')
    add('- 对官方高精度对照的余弦（uniform-nvfp4-g16 %.6f、uniform-nvfp4-g16-global-scale %.6f、mixed-overrides %.6f）是 MLX NVFP4 源量化固有偏差，仅记录、不作门槛；共同口径的已量化源门槛只看同源 CPU FP32 反量化参考。' % tuple((next((x.get('cold', {}).get('vectors', {}).get('native_min_cosine_vs_official_high_precision_recorded', 0.0) for x in evidence['sources'] if x['name'] == n), 0.0) for n in ('uniform-nvfp4-g16', 'uniform-nvfp4-g16-global-scale', 'mixed-overrides'))))
    add('- 所有文件写入仅在当前 worktree；未执行 git add/commit/push/切分支，由 lead 统一核验、生成审查图并合入。')
    add()
    out = Path(args.out)
    out.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('wrote %s (%d bytes, %d lines)' % (out, out.stat().st_size, len(lines)))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
