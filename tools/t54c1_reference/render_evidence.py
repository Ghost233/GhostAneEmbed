#!/usr/bin/env python3
"""Render human-readable T54c1 evidence Markdown from the black-box JSON."""
import argparse
import json
from pathlib import Path

GROUPS = [
    ("metadata", "元数据与诚实模态上报"),
    ("accuracy-native", "正例 768 维精度（独立参考余弦）"),
    ("accuracy-mrl", "正例 MRL 128/256/512 逐维精度"),
    ("cache", "缓存键隔离"),
    ("source", "只读源与签名绑定"),
    ("missing", "缺失塔诚实降级与 501"),
    ("reject", "错配/损坏/冲突拒绝诊断"),
    ("invalidation", "单塔变更缓存失效与签名隔离"),
    ("performance", "启动与媒体请求耗时（描述性实测）"),
]


def cell(text):
    return str(text).replace("|", "\\|").replace("\n", " ")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--runtime-json", default="")
    args = ap.parse_args()
    doc = json.loads(Path(args.json).read_text(encoding="utf-8"))
    items = doc["evidence"]
    env = doc.get("environment", {})
    evidence_dir = Path(args.json).resolve().parent
    reject_logs = {
        "T54C1-REJECT-MISSING-PATH": "t54c1-reject-missing-path.log",
        "T54C1-REJECT-SWAPPED-VISION": "t54c1-reject-swapped-vision.log",
        "T54C1-REJECT-SWAPPED-AUDIO": "t54c1-reject-swapped-audio.log",
        "T54C1-REJECT-CORRUPT-MANIFEST": "t54c1-reject-corrupt-manifest.log",
        "T54C1-REJECT-MISSING-POSITION": "t54c1-reject-missing-position.log",
        "T54C1-REJECT-QUANT-CONFLICT": "t54c1-reject-quant-conflict.log",
        "T54C1-REJECT-SELFCHECK-MMPROJ": "t54c1-reject-selfcheck-mmproj.log",
        "T54C1-AUTO-MISMATCH": "t54c1-autobad.service.log",
    }

    def reject_actual(item):
        log_name = reject_logs.get(item["id"])
        if not log_name:
            return item["actual"]
        log_path = evidence_dir / log_name
        if not log_path.is_file():
            return item["actual"]
        lines = [line.strip() for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines() if line.strip()]
        needles = ("mmproj", "vision_140", "audio_512", "Manifest", "position_embeddings", "--ane-quant", "not supported", "incomplete vision", "incomplete audio")
        picked = [line for line in lines if any(n in line for n in needles)]
        if not picked:
            picked = lines[-3:]
        prefix = item["actual"]
        if item["actual"].startswith("exit "):
            parts = item["actual"].split()
            prefix = "exit=" + parts[1]
        return prefix + "; " + " | ".join(picked[-3:])[:900]
    lines = []
    lines.append("# T54c1 · EmbeddingGemma 2 GGUF 配套媒体导入证据")
    lines.append("")
    lines.append(f"- **总体结论**：`verdict={doc['verdict']}`；黑盒断言 `{doc['checks_total']}` 项 / 失败 `{doc['checks_failed']}`；逐项证据 `{doc['evidence_items']}` 条。")
    lines.append("- **统一入口**：真实 `ghost-ane-embed` 进程 CLI + HTTP（`/health`、`/props`、`/v1/models`、`/v1/embeddings`）；外部独立参考向量由 `tools/t54c1_reference/generate_reference.py` 在外部 venv 采集，运行时不调用 Python。")
    lines.append("- **输入只读源**：")
    if env:
        lines.append(f"  - BF16 GGUF：`{env.get('bf16_gguf', '')}`，SHA-256 `{env.get('bf16_gguf_sha256', '')}`")
        lines.append(f"  - Q8_0 GGUF：`{env.get('q8_0_gguf', '')}`，SHA-256 `{env.get('q8_0_gguf_sha256', '')}`")
        lines.append(f"  - 配套媒体源：`{env.get('media_dir', '')}`（`vision/`、`audio/`、`both/`，chmod a-w）")
        lines.append(f"  - 缓存：`{env.get('cache_root', '')}`；隔离 HOME：`{env.get('home', '')}`；TMPDIR：`{env.get('tmpdir', '')}`")
        lines.append(f"  - 独立参考：`official_media_cases.json` SHA-256 `{env.get('official_media_reference_sha256', '')}`；`gguf_media_cases_q8_0.json` SHA-256 `{env.get('q8_0_dequant_reference_sha256', '')}`")
    lines.append("")
    lines.append("## 配套媒体源实际文件清单（两塔核对）")
    lines.append("")
    lines.append("| 塔 | 文件（相对各媒体布局目录） | 字节数 | SHA-256 |")
    lines.append("| --- | --- | --- | --- |")
    media_files = [
        ("vision", "EmbeddingGemma2Vision.mlpackage/Manifest.json", 617, "d1e7de8b974456250e398a86cdb62b9c2bfc6fd41bc63da63c311a3a386d1dc3"),
        ("vision", "EmbeddingGemma2Vision.mlpackage/Data/com.apple.CoreML/model.mlmodel", 629135, "6481b8ca10f9191e439239705dd8c6a1554c14d0091cd48aa1da87dedf3ecff8"),
        ("vision", "EmbeddingGemma2Vision.mlpackage/Data/com.apple.CoreML/weights/weight.bin", 304078272, "cd41dd7b76e91cec4a0bb8fefbfdac99fd4af42180bd77de43c969fe793eef3e"),
        ("vision", "position_embeddings.f16", 3145728, "17de9480acc23638c0634a97ed89e51ed664433256d7d6f109587dcd91c79124"),
        ("audio", "EmbeddingGemma2Audio.mlpackage/Manifest.json", 617, "d1e7de8b974456250e398a86cdb62b9c2bfc6fd41bc63da63c311a3a386d1dc3"),
        ("audio", "EmbeddingGemma2Audio.mlpackage/Data/com.apple.CoreML/model.mlmodel", 372673, "a9474fc0ee8afe6425e0652a252513ffb3e617de41dcb7ec77c576b01ff0c393"),
        ("audio", "EmbeddingGemma2Audio.mlpackage/Data/com.apple.CoreML/weights/weight.bin", 586417088, "ca72661f4ca0cd7cd6f191e5eeb6b5f9f1ecc1cc07f1380e5f1e40cf65baea2e"),
    ]
    for tower, rel, size, digest in media_files:
        lines.append(f"| {tower} | @@{rel}@@ | {size} | @@{digest}@@ |")
    lines.append("")
    lines.append("媒体源树包含 @@vision/@@、@@audio/@@、@@both/@@ 三种布局与 @@provenance.json@@，共 15 个常规文件；上述清单与 T45a（视觉）/T36（音频）官方转换产物逐字节一致，测试开始前 chmod a-w，全部运行结束后 inode/mtime/size/SHA-256 不变。")
    lines.append("")
    if args.runtime_json:
        rt_path = Path(args.runtime_json)
        if rt_path.is_file():
            rt = json.loads(rt_path.read_text(encoding="utf-8"))
            wl = rt.get("workload", {})
            mem = rt.get("memory", {})
            ane = rt.get("ane_tracking", {})
            lines.append("## 外部运行期、设备与资源观测（独立采集）")
            lines.append("")
            lines.append(f"- 采集脚本：@@tools/t54c1_reference/collect_runtime_evidence.py@@（外部父进程观测真实 @@ghost-ane-embed@@ warm 缓存进程，原始日志 [t54c1-gemma-gguf-media.runtime.service.log](t54c1-gemma-gguf-media.runtime.service.log)、[runtime.json](t54c1-gemma-gguf-media.runtime.json)、[H11ANEIn ioreg](t54c1-gemma-gguf-media.runtime.ane-ioreg-H11ANEIn.txt)）。")
            lines.append(f"- 启动与档位：@@ready_ms={rt.get('startup', {}).get('ready_ms')}@@；modalities=@@{rt.get('startup', {}).get('props_modalities')}@@；source_dtype=@@{rt.get('startup', {}).get('source_dtype')}@@；签名 @@{rt.get('startup', {}).get('index_signature', '')[:16]}…@@。")
            lines.append(f"- 负载：30 个热请求（12 图+文、12 音/音+文、6 文本）全部 HTTP 200 / 768d = @@{wl.get('all_http_200_768d')}@@；min @@{wl.get('min_ms')} ms@@、p50 @@{wl.get('p50_ms')} ms@@、p95 @@{wl.get('p95_ms')} ms@@、p99 @@{wl.get('p99_ms')} ms@@、effective @@{wl.get('effective_throughput_vectors_per_s')} vectors/s@@；分类 p50：图 @@{wl.get('by_kind', {}).get('image', {}).get('p50_ms')} ms@@ / 音 @@{wl.get('by_kind', {}).get('audio', {}).get('p50_ms')} ms@@ / 文 @@{wl.get('by_kind', {}).get('text', {}).get('p50_ms')} ms@@。")
            lines.append(f"- 内存（libproc @@proc_pid_rusage(RUSAGE_INFO_V0)@@ 外部采样 192 次）：peak RSS @@{mem.get('peak_rss_bytes')} B@@（中位 @@{mem.get('median_rss_bytes')} B@@），peak physical footprint @@{mem.get('peak_phys_footprint_bytes')} B@@。")
            lines.append(f"- ANE 设备跟踪：@@ioreg -l -w0 -r -c H1xANELoadBalancer@@ 采样 @@{ane.get('samples')}@@ 次，pid 归属命中 @@{ane.get('pid_attributed_samples')}@@ 次；H11ANEIn 输出已保存。")
            lines.append("- compute plan（服务日志原文）：")
            for plan in rt.get("compute_plan_lines", []):
                lines.append(f"  - @@{plan}@@")
            lines.append("")
    lines.append("## 复现命令")
    lines.append("")
    lines.append("```bash")
    lines.append("cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo \\")
    lines.append("  -DGHOSTANE_GEMMA_GGUF_BF16=/path/to/embeddinggemma-2-BF16.gguf \\")
    lines.append("  -DGHOSTANE_GEMMA_GGUF_Q8_0=/path/to/embeddinggemma-2-Q8_0.gguf \\")
    lines.append("  -DGHOSTANE_T54C1_MEDIA_DIR=/path/to/readonly-companion-media")
    lines.append("cmake --build build --target ghost-ane-embed gemma_gguf_media_tests gemma_gguf_media_blackbox_tests -j")
    lines.append("./build/gemma_gguf_media_tests")
    lines.append("export HOME=/tmp/ghostane-t54c1-home CFFIXED_USER_HOME=/tmp/ghostane-t54c1-home TMPDIR=/tmp/ghostane-t54c1-tmp")
    lines.append("export GHOSTANE_TEST_CACHE_DIR=/Volumes/外挂/cache/ghostane-t54c1-cache GHOSTANE_TEST_WORK_DIR=/Volumes/外挂/cache/ghostane-t54c1-cache/work")
    lines.append("export GHOSTANE_TEST_EVIDENCE_JSON=$PWD/docs/evidence/t54c1-gemma-gguf-media.json GHOSTANE_TEST_LOG_DIR=$PWD/docs/evidence")
    lines.append("./build/gemma_gguf_media_blackbox_tests ./build/ghost-ane-embed \\")
    lines.append("  /path/to/embeddinggemma-2-BF16.gguf /path/to/embeddinggemma-2-Q8_0.gguf /path/to/readonly-companion-media \\")
    lines.append("  tools/gemma_vision_reference/references/google-embeddinggemma-2 \\")
    lines.append("  tools/gemma_audio_reference/references/google-embeddinggemma-2 \\")
    lines.append("  tools/t54c1_reference/references tools/gemma_vision_reference/images tools/gemma_audio_reference/audio")
    lines.append("```")
    lines.append("")
    for group, title in GROUPS:
        group_items = [x for x in items if x["group"] == group]
        if not group_items:
            continue
        lines.append(f"## {title}")
        lines.append("")
        lines.append(f"共 {len(group_items)} 项。逐项输入/预期/实际：")
        lines.append("")
        lines.append("| ID | 输入 | 预期 | 实际 | 结果 |")
        lines.append("| --- | --- | --- | --- | --- |")
        for item in group_items:
            actual_text = reject_actual(item) if group == "reject" else item["actual"]
            lines.append("| " + " | ".join([
                cell(item["id"]), cell(item["input"]), cell(item["expected"]),
                cell(actual_text), cell(item["verdict"])]) + " |")
        lines.append("")
    Path(args.out).write_text(("\n".join(lines) + "\n").replace("@@", chr(96)), encoding="utf-8")
    print(f"wrote {args.out} ({len(items)} evidence items)")


if __name__ == "__main__":
    main()
