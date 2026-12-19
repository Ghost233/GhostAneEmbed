# T31b 私有 ANE W4A16 外部验收工具

这些脚本只运行在外部验收用 Python/PyTorch 环境（例如 `/Volumes/外挂/cache/wemm-ref-venv/bin/python`），
不属于 `ghost-ane-embed` 运行时；原生引擎进程严格零 Python 依赖。采集器只通过公开 CLI 与回环 HTTP
驱动真实 `ghost-ane-embed` 进程。

## 同源 CPU FP32 反量化参考（W4A16 验收门限）

`dequant_reference.py` 独立读取真实引擎准备阶段写出的 `.w4a16` 权重 blob，校验 24 字节头/维度/
分组大小/大小，按小端打包 nibble（偶数输入低 nibble、奇数输入高 nibble，signed int4）解包，
乘以 fp16 per-output-channel scale 得到 CPU FP32 反量化权重；再把这些矩阵按融合投影拆分装入
官方 PyTorch WeMM checkpoint（FP32 CPU），经官方模型前向与 `bf16_prefix` MRL 池化生成 3×5 参考向量。
它不是引擎前向的复算：只共享同一份压缩权重（同源），前向完全由外部 PyTorch 执行。

输出目录（仓库保留的参考）位于
`tools/t31b_reference/references/WeMM-W4A16-cpu-fp32-dequant/`，包含 `manifest.json`、`vectors.npz`、
`vectors.json`；manifest 记录只读模型文件 SHA-256、`.w4a16` 缓存条目/manifest、每个反量化矩阵 SHA-256
以及每个用例的 input_ids/有限值/L2 范数信息。

## 证据采集

```bash
rm -rf /Volumes/外挂/cache/ghostane-t31b-cache /tmp/ghostane-t31b-home /tmp/ghostane-t31b-tmp
/Volumes/外挂/cache/wemm-ref-venv/bin/python tools/t31b_reference/collect_evidence.py \
  --exe ./build/ghost-ane-embed \
  --model-dir /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official \
  --reference-dir tools/t31b_reference/references/WeMM-W4A16-cpu-fp32-dequant \
  --official-reference-dir tools/wemm_reference/references/WeMM-Embedding-Omni-0.9B \
  --gemma-dir /Volumes/外挂/cache/gemma-coreml/junmo-k-embeddinggemma-2-ane \
  --cache-root /Volumes/外挂/cache/ghostane-t31b-cache \
  --evidence-dir docs/evidence --prefix t31b-wemm-w4a16 \
  --python /Volumes/外挂/cache/wemm-ref-venv/bin/python \
  --refresh-reference --include-pack-only --include-tamper --include-trace
```

流程：
1. 当 `--refresh-reference` 或参考不存在时，先运行真实引擎 `--pack-only --ane-quant w4a16`，在专用缓存根
   生成 96 个真实 `.w4a16` blob；随后外部 `dequant_reference.py` 读取这些 blob 独立反量化并跑官方
   PyTorch CPU FP32 前向，写出同源参考向量；之后删除缓存根，开始正式冷启动证据。
2. CLI 正例/拒绝：`--help`、`--ane-quant w4a16 --version`、保留未实现 `w8a8` 退出 1、未知/缺值/重复/
   self-check 退出 2、Gemma Core ML `--pack-only --ane-quant w4a16` 明确拒绝 exit 1 且不创建 Core ML 缓存。
3. 真实服务：w4a16 冷启动（对同源 CPU FP32 反量化参考 15 项 ≥0.995，同时记录官方参考余弦作辅助）→
   w4a16 热启动（同一缓存键、命中、延迟/吞吐/内存/超长拒绝恢复、运行期 `ioreg` 归属）→ fp16 冷/热 →
   w8a16 冷/热（同机体积/延迟/吞吐/内存对照；fp16 ≥0.999、w8a16 ≥0.995 官方参考）。
4. 可选：`--include-pack-only` 暖 `--pack-only` 复用；`--include-tamper` 跨档位误标后重建恢复；
   `--include-trace` 调用外部 `build/ane_trace`（IOReport，50 ms 采样）运行真实 W4A16 服务 workload。
所有服务子进程由精确 PID `SIGTERM` 停止并 `wait` 回收。

## 可选媒体模态 smoke

```bash
HOME=/tmp/ghostane-t31b-home CFFIXED_USER_HOME=/tmp/ghostane-t31b-home TMPDIR=/tmp/ghostane-t31b-tmp \
  /Volumes/外挂/cache/wemm-ref-venv/bin/python tools/t31b_reference/media_smoke.py
```

使用已预热的 w4a16 缓存启动真实服务，验证 `/props` modalities、image+text 与 audio+text HTTP 200、1024 维、
有限值、L2 范数与 `text_profile=ane-w4a16+cpu-fp32`（视觉/音频塔保持 CPU FP32），随后文本恢复并 SIGTERM 退出。

## 复现回归

```bash
cmake --build build -j8
ctest --test-dir build --output-on-failure
```

`ane_w4a16` 为无模型纯 C++ 单测（量化/反量化、打包 nibble 布局、iOS18 `constexpr_blockwise_shift_scale` MIL、
两 blob weight.bin 布局、`.w4a16` 缓存 blob 往返与损坏拒绝、压缩统计、缓存目录/键/index/manifest 隔离）；
`ane_quant_tests`/`ane_quant_auto_tests`/`pack_only_tests` 覆盖模式解析、后端支持矩阵、策略字段与现有回归。
