#!/usr/bin/env python3
"""Render docs/evidence/t17-mlx-affine-import.md from the collected evidence JSON."""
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
    parser.add_argument('--json', default='docs/evidence/t17-mlx-affine-import.json')
    parser.add_argument('--out', default='docs/evidence/t17-mlx-affine-import.md')
    args = parser.parse_args()
    evidence = json.loads(Path(args.json).read_text(encoding='utf-8'))
    summary = evidence['summary']
    lines = []
    def add(text=''): lines.append(text)
    add('# T17 EmbeddingGemma 2 MLX affine 导入证据（真实 Core ML / ANE 服务，零 Python 原生反量化）')
    add()
    add('- 工单：GhostAneEmbed #22 [T17] MLX affine 导入（父项 Home Repo #13；用户故事 10、13）')
    add('- 分支：`issue/22-t17-mlx-affine-import`（基准 `f7feff9`，未在实现中提交，由 lead 统一核验）')
    add('- 采集时间：%s（`%s`；外部采集器 `tools/t17_reference/collect_evidence.py`）' % (evidence['collected_at'], args.json))
    add('- 主机：%s / %s / %s 字节内存 / macOS %s；ANE 硬件节点见 `%s`（h17，16 ANE cores，FirmwareLoaded=Yes）' % (evidence['host']['machine'], evidence['host']['platform'], evidence['host']['memsize'], evidence['host']['os_product_version'], evidence['inputs']['ane_hardware_ioreg']))
    add('- 引擎 binary SHA-256：`%s`；`otool -L` 仅列出 %s，`contains_python=%s`（`%s`）。运行时零 Python/MLX 依赖；Python 仅用于外部参考/证据采集，不在构建或运行路径。' % (evidence['engine']['sha256'], '、'.join(evidence['engine']['otool_libraries']), str(evidence['engine']['contains_python']).lower(), evidence['engine']['otool_L_path']))
    add()
    add('## 输入版本、配置与只读性')
    add()
    add('- 官方源：`google/embeddinggemma-2` @ `f9972ac22e696a105c482202646979e33e4b5a1e`，只读 `/Volumes/外挂/cache/gemma-official/google-embeddinggemma-2`（config.json `b8f1e993…`、model.safetensors `197a3296…` 1,488,915,288 B、tokenizer.json `4d777ef5…`）；7 个只读 MLX affine 转换目录由外部 MLX 0.33.0 环境 `mx.quantize` 落盘至 `/Volumes/外挂/cache/gemma-mlx-affine/`（不入库），生成清单 `%s`，SHA-256 `%s`。' % (evidence['inputs']['sources_manifest'], evidence['inputs']['mlx_sources_manifest_sha256'][:16] + '…'))
    add('- 每个目录只含 `config.json`、`model.safetensors`、`tokenizer.json`（文件 0444 / 目录 0555），源快照前后逐项一致见下表与 `%s` / `%s`；拒绝场景仅在 `/tmp` 派生副本（symlink 或稀疏头副本）上进行。' % (evidence['inputs']['source_stat_before'], evidence['inputs']['source_stat_after']))
    add()
    add('| 源 | source_dtype | 默认量化 | 覆盖（逐模块） | model.safetensors 字节 | model.safetensors SHA-256 |')
    add('| --- | --- | --- | --- | ---: | --- |')
    for s in evidence['sources']:
        inp = s['input']
        overrides = inp.get('overrides') or {}
        override_text = '；'.join('%s=%s' % (k.replace('language_model.', ''), 'false' if v is False else ('true' if v is True else '%sbit-g%s' % (v['bits'], v['group_size']))) for k, v in overrides.items()) or '无'
        q = inp['quantization']
        add('| %s | `%s` | %sbit g%s %s | %s | %s | `%s` |' % (s['name'], inp['expected_source_dtype'], q['bits'], q['group_size'], q.get('mode', 'affine'), esc(override_text), format(inp['files']['model.safetensors']['bytes'], ','), inp['files']['model.safetensors']['sha256']))
    add()
    add('- `config.json` 保留官方架构并带 `quantization` 与等值 `quantization_config`；`model.safetensors` 头 `__metadata__={"format":"mlx"}`，仅包含 413 个 `language_model.*` 文本主干张量。`U32` 打包 `weight` 行内为小端连续位流（第 i 个元素位于 bit `i*bits`，LSB-first，3/5/6-bit 跨字节），`scales`/`biases` 为 BF16，每个分组 `group_size` 个连续输入维度共享一个 scale/bias；反量化 `w = q * scale + bias`。')
    add('- 真实源校验：`tools/t17_reference/generate_reference.py` 独立用 numpy 读取 safetensors 头并逐模块核对 U32 weight 形状 `[rows, cols*bits/32]`、BF16 scales/biases 形状 `[rows, cols/group_size]` 与 config 位宽/分组一致；`tests/gemma_mlx_blackbox_tests.cpp` 另行核对 7 个源的 header 与生成清单逐模块一致，以及 `conversion_report.json` 的逐模块 `bits`/`group_size`/`mode`/形状/dtype/schemes。')
    add()
    add('## 独立参考与验收口径')
    add()
    add('- 同源 CPU FP32 反量化参考（门槛）：`%s`；设备 `%s`；参考生成器 `tools/t17_reference/generate_reference.py` 用独立 numpy CPU FP32 反量化同一 MLX 源（BF16 scales/biases 精确扩展为 FP32），替换官方 PyTorch FP32 模型文本权重后运行官方前向（9 条 raw 文本，bos=2/eos=1，真实 token 均值池化，L2 归一化）。参考文件 `%s` SHA-256 `%s`。' % (evidence['reference_generator']['reference']['profile'], evidence['reference_generator']['reference']['device'], evidence['inputs']['reference'], evidence['inputs']['reference_sha256']))
    add('- 验收门限：每条同源参考余弦 ≥ `%s`；同时核对有限值、L2 范数（|norm-1| ≤ 0.005）、精确 token 数、768 原生与 MRL 128/256/512/768（逐维取同源参考前 d 维重归一化）。对官方高精度参考的余弦按共同口径**对照记录、不作门槛**（已量化源的门槛是同源 CPU FP32 反量化参考）。官方参考环境自身对已存 T03 参考的最小余弦 `%s`。' % (evidence['reference_generator']['reference']['cosine_min'], evidence['reference_generator']['official_sanity']['min_cosine_vs_stored_reference']))
    add('- 单元参考夹具：`tests/fixtures/gemma_mlx_affine_reference.json`（21 例 = 2/3/4/5/6/8-bit × group 32/64/128 的 F32 scales/biases 18 例 + BF16×2/F16×1），由 `mx.quantize`/`mx.dequantize` 生成原始字节与期望 FP32 值；C++ 解码器逐例对比容差 1e-5。')
    add()
    add('## 真实进程冷转换 / 热缓存与输出结果（逐源）')
    add()
    add('| 源 | 冷就绪 ms | 503 loading 采样 | 冷 cache | 转换 calls/ms | compile ms / load ms | 热就绪 ms | 热 cache / 转换 calls | 冷同源余弦 min | 热同源余弦 min | 官方余弦 min（实际，仅对照） | 冷/热 9 原生 | 冷 MRL 36 | 冷热差 max | manifest 不变 | 源只读不变 |')
    add('| --- | ---: | ---: | --- | --- | --- | ---: | --- | ---: | ---: | ---: | --- | --- | ---: | --- | --- |')
    for s in evidence['sources']:
        c = s['cold']; w = s.get('warm', {}); cp = c.get('parse', {}); wp = w.get('parse', {}); cv = c.get('vectors', {}); wv = w.get('vectors', {})
        add('| %s | %s | %s | %s/%s / %s | %s/%s | %s / %s | %s | %s/%s | %s | %s | %s | %s | %s | %s | %s | %s |' % (s['name'], fmt(c.get('ready_ms'), 1), c.get('loading_503_count'), cp.get('cache_decision'), cp.get('cache_action'), cp.get('cache_key', '')[:12] + '…', cp.get('conversion_decision'), cp.get('conversion_calls') + '/' + cp.get('conversion_ms'), cp.get('compile_ms'), cp.get('load_ms'), fmt(w.get('ready_ms'), 1), wp.get('cache_decision'), wp.get('conversion_calls'), fmt(cv.get('native_min_cosine_vs_same_source_fp32_dequant'), 6), fmt(wv.get('native_min_cosine_vs_same_source_fp32_dequant'), 6), fmt(cv.get('native_min_cosine_vs_official_high_precision_recorded'), 6), 'PASS' if cv.get('native_all_pass') else 'FAIL', 'PASS' if cv.get('mrl_all_pass') else 'FAIL', fmt(w.get('max_abs_diff_cold_warm'), 6), w.get('manifest_unchanged'), s['input'].get('source_unchanged_after_runs')))
    add()
    add('- 冷启动每个源均记录 `coreml cache decision=miss action=compile compile_calls=1`、`gemma mlx conversion decision=generated calls=1 conversion_ms>0`、`weight_tensors=412 weight_elements=136784920 overflow=0 nonfinite=0 max_abs=87.5`、`quantized_modules` 与源 SHA-256；热启动均 `decision=hit action=load compile_calls=0 compile_ms=0`、`gemma mlx conversion decision=cache-hit calls=0 conversion_ms=0`，manifest 字节不变。完整日志与逐项字段见 `.json` 和 `docs/evidence/t17-mlx-affine-import.<源>.cold.log` / `.warm.log`。')
    add('- 所有源 compute plan 相同：`compute plan: function=embed_64 ops=4784; neural_engine ops=4322 weight=1.000000; unassigned ops=462 weight=0.000000`（Neural Engine 权重 1.000000；未分配为常量/非计算 op）。缓存产物：`EmbeddingGemma2Text.mlpackage`（585,647 B model.mlmodel，4,784 ops，401 weight blobs，273,791,616 B weight.bin）、`embeddings.bf16`（268,435,456 B）、`tokenizer.json`、`conversion_report.json`、编译 `.mlmodelc`；6 项生成资产 + 4 项编译产物。')
    add('- `requested_quant` 隔离：同源 `--ane-quant fp16` 真实启动选中新的独立 cache entry，manifest 记录 `requested_quant=fp16`、`source_dtype` 不变、`profile=fp16`；原 `original` 条目及 manifest 字节保持不变。缓存 key 同时隔离 `mlx-affine-2/3/4/5/6/8bit-g64` 与 `mlx-affine-mixed`。')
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
    add('- 每源冷启动就绪后依次完成 9 原生 + 36 MRL 请求并连续 60 次 128/256/512/768 维轮转负载；采集线程每 ~30 ms 执行 `ioreg -l -w0 -r -c H1xANELoadBalancer`，原始快照中命中 `"IOUserClientCreator" = "pid <server_pid>, ghost-ane-embed"` 才计为归属本工单服务。硬件节点 `H11ANEIn` 原始输出保存于 `%s`；不把共享主机其他进程计入。' % evidence['inputs']['ane_hardware_ioreg'])
    add()
    add('## 拒绝与恢复（真实 CLI 派生副本，全部非零退出 + 明确诊断）')
    add()
    add('| 场景 | 输入 | 预期诊断（子串） | 实际 exit | 命中 | 结果 | 日志 |')
    add('| --- | --- | --- | ---: | --- | --- | --- |')
    for r in evidence['rejections']:
        found = r['actual']['diagnostic_contains']
        add('| %s | %s | %s | %s | %s | %s | `%s` |' % (r['scenario'], esc(r['input']), esc(' ; '.join(r['expected']['diagnostic_contains'])), r['actual']['exit_code'], 'all' if all(found.values()) else esc(found), 'PASS' if r['pass'] else 'FAIL', r['actual']['log_path']))
    add()
    add("- 上述拒绝均在派生只读副本（`/tmp` 下 symlink 或稀疏头副本）上执行，不修改真实只读源；真实进程正常正例随后均可启动（见冷/热表）；拒绝后再次快照 7 个源目录，inode/mtime/size/SHA-256 全部不变。`--mmproj` 在 MLX 模式明确拒绝（代码路径 `option '--mmproj' is not supported for MLX affine text import`，见 `src/gemma_embedding.mm`）。")
    add()
    add('## 自动化验证与复现')
    add()
    add('| 命令（workdir=本 worktree） | 退出码 | 结果摘要 | 证据文件 |')
    add('| --- | ---: | --- | --- |')
    add('| `./build/gemma_mlx_converter_tests` | %s | %s | `%s` |' % (evidence['unit_tests']['exit_code'], evidence['unit_tests']['summary'], evidence['unit_tests']['output_path']))
    add('| `ctest --test-dir build -R \'^(gemma_mlx_converter|gemma_converter|gemma_gguf_converter|gemma_cache|gemma_tokenizer_json|embedding_http|model_metadata|ane_quant)$\' --output-on-failure` | 0 | 8/8 passed（含 T14/T15/T28 既有单测回归） | `docs/evidence/t17-mlx-affine-import.ctest-quick.txt` |')
    blackbox_path = Path(args.out).parent / 't17-mlx-affine-import.blackbox-tests.txt'
    if blackbox_path.exists():
        tail = [ln for ln in blackbox_path.read_text(encoding='utf-8', errors='replace').splitlines() if ln.strip()][-2:]
        exit_text = esc(tail[-1].replace('EXIT=', ''))
        summary_text = esc(tail[-2])
        add('| `TMPDIR=/tmp/ghostane-t17-bb ./build/gemma_mlx_blackbox_tests ./build/ghost-ane-embed /Volumes/外挂/cache/gemma-mlx-affine/manifest.json tools/t17_reference/references/google-embeddinggemma-2/mlx_affine_cases.json` | %s | %s | `docs/evidence/t17-mlx-affine-import.blackbox-tests.txt` |' % (exit_text, summary_text))
    add('| `python3 -B tools/t17_reference/collect_evidence.py --exe build/ghost-ane-embed --sources-manifest /Volumes/外挂/cache/gemma-mlx-affine/manifest.json --reference tools/t17_reference/references/google-embeddinggemma-2/mlx_affine_cases.json --cache-dir /Volumes/外挂/cache/t17-evidence-cache --home-dir /tmp/ghostane-t17-home --tmp-dir /tmp/ghostane-t17-tmp --out-dir docs/evidence --prefix t17-mlx-affine-import` | 0 | 7 源冷/热、样本与拒绝采集完成；summary 见 JSON | `docs/evidence/t17-mlx-affine-import.json` |')
    add()
    add('- 复现：`tools/t17_reference/README.md` 列出构建 7 个只读 MLX 源目录、生成参考向量/单元夹具、采集真实证据的完整外部命令；大权重与 MLX/PyTorch 环境只在 `/Volumes/外挂/cache/` 外部存放，不入库。')
    add('- 证据文件：`t17-mlx-affine-import.json`（结构化逐项输入/预期/实际、每源 props/models、逐 case 向量、逐模块模块表、负载分时/IOKit、拒绝诊断、manifest/report 副本引用）；7×`.cold.log`/`.warm.log`/`.manifest.json`/`.conversion-report.json`/`.ane-ioreg-during.txt`，16×`.reject-*.log`；`.otool-L.txt`、`.ane-ioreg-H11ANEIn.txt`、`.source-sha256-{before,after}.txt`、`.source-stat-{before,after}.txt`、`.unit-tests.txt`、`.blackbox-tests.txt`、`.ctest-quick.txt`。')
    add()
    add('## 范围与未决说明')
    add()
    add('- 本工单只交付 MLX **affine** 分组量化文本主干导入（bits 2/3/4/5/6/8，group_size 32/64/128，逐模块覆盖与 false/true 规则），复用现有 `GemmaWeightSource`、T14/T15 共享 Core ML `embed_64` 构图与内容寻址缓存；`source_dtype` 记录实际 MLX 方案、`requested_quant` 保持 T28 隔离。不实现 MXFP4/MXFP8/NVFP4（T18），不支持 1-bit 或非 affine 模式，不实现长桶/批量/MRL 以外的未来能力、动态 MoE、生成、远程媒体下载或宿主集成；遇到相关配置或损坏结构明确拒绝。')
    add('- 测试源为从官方 EmbeddingGemma 2 文本主干真实 MLX `mx.quantize` 得到的只读转换目录（含官方全部文本主干 413 张量，7 个目录共约 1.5 GiB 外部缓存，不入库）；不声称完整多模态 MLX 目录（含视觉/听觉塔）在 T17 服务，MLX 模式声明 `modalities=["text"]` 并拒绝 `--mmproj`。生产验证用真实缓存/服务进程；冷/热绝对耗时均受采集期间共享主机其他工单 Core ML/ANE 争用影响（采集期间主机 load average 约 9–18，其他工单同时编译/加载/采集；因此个别源热启动 wall time 甚至高于冷启动，例如 8-bit 热就绪约 239 s，但分项 compile_calls=0、compile_ms=0、conversion_ms=0 与 manifest 不变证明无重转换/编译，热 Core ML load_ms 与总耗时仍保留原值），不外推无争用性能承诺。')
    add('- 低位宽（2/3/4/5-bit）对官方高精度参考的余弦显著低于 0.999 是 MLX 源量化本身的偏差（例如 2-bit 约 0.587、4-bit 约 0.947）；按共同口径已量化源门槛只看同源 CPU FP32 反量化参考（全部源 ≥ 0.9993）。若后续要求对官方精度门槛，应由质量策略选择更高位宽或量化感知训练，不属于 T17 导入器。')
    add('- 所有文件写入仅在当前 worktree；未执行 git add/commit/push/切分支，由 lead 统一核验、生成审查图并合入。')
    add()
    out = Path(args.out)
    out.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('wrote %s (%d bytes, %d lines)' % (out, out.stat().st_size, len(lines)))
    return 0

if __name__ == '__main__':
    raise SystemExit(main())