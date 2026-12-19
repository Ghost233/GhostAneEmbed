# T31a Core ML · W4A16 外部验收参考与采集器

本目录脚本只运行在外部验收 Python/PyTorch/numpy 环境（如
`/Volumes/外挂/cache/gemma-ref-venv/bin/python`），不属于 `ghost-ane-embed`
运行时；原生引擎进程严格零 Python / coremltools / protobuf 依赖。脚本按精确
子进程 PID 停止自己启动的服务，不按进程名宽泛清理。

## 文件

- `generate_w4_reference.py`：独立 numpy 实现 W4A16 对称 per-output-channel 量化（fp16
  per-output-channel scale=max_abs/7、round-to-nearest-even、signed int4 [-7,7]、低位 nibble
  在前），对官方只读 `model.safetensors` 的 218 个文本主干线性/投影张量（含 PLE）
  反量化到 CPU FP32，替换官方 PyTorch 模型权重并生成 9 条输入的**同源 CPU FP32
  反量化参考**（768 维与 MRL 128/256/512/768 逐维重归一化）。同时独立统计张量/
  元素/块/零块/截断/字节/最大误差/RMS，并记录对官方未量化 PyTorch 参考的诊断余弦。
  输出：`references/w4a16-cpu-fp32-dequantized/cases.json`。
- `collect_evidence.py`：通过真实 `ghost-ane-embed` 的 CLI、`--pack-only` 与回环 HTTP
  采集并生成机器可读 JSON 与逐项 Markdown 证据：
  - `--help` 文档、`--ane-quant w4a16` 真实进程接受、保留 `w8a8` 退出 1、未知值退出 2、
    非服务模式组合退出 2，以及 W4A16 与 WeMM、预构建 `.mlpackage`、已量化 GGUF、
    MLX 量化源、`--mmproj` 的错误组合退出 1 且诊断点名；
  - 冷 `--pack-only` 的 w4a16 与同源 fp16/w8a16/auto/original 五档缓存准备、JSON 报告、
    `conversion_report.json`、manifest、生成与编译产物体积、准备分项耗时与峰值内存；
  - 独立 numpy 重算与引擎 `conversion_report.json` 对账（张量/元素/块/字节/零块/截断/
    最大误差/RMS），以及 `weight.bin` 顺序 blob 头审计（INT4 条目 version 8 共 241 ops /
    68,354,048 B，FP16 scale 为 version 1）；
  - 真实热缓存服务 `/health` 503→200、`/props`、`/v1/models`、`/v1/embeddings` 字段分开
    报告并校验 `requested_quant`/`effective_profile`/`profile`/`weight_precision`/
    `activation_precision`/`weight_quantization`；
  - 9 条原生 768 维与 36 条 MRL（128/256/512/768）逐用例、逐维输出：有限值、L2 归一化、
    签名匹配与 cosine；W4A16 门限为**同源 CPU FP32 反量化参考 ≥0.995**；官方未量化
    PyTorch 参考余弦作为 4-bit 精度诊断如实记录（不冒充达到官方 0.995）；fp16 对官方
    ≥0.999、W8A16 对官方 ≥0.995 同机对照；
  - 77-token（由官方参考溢出输入生成）HTTP 400 拒绝与后续合法请求恢复；
  - 90 次单条回环延迟 p50/p95/p99、9 次 8 条批量的有效 vectors/s 与 tokens/s；
    `libproc` 采样峰值 RSS/phys_footprint；
  - `MLComputePlan`（`--pack-only` 报告）与运行期外部 `ioreg` IOKit 归属（精确服务 PID
    的 `IOUserClientCreator` 匹配及 `H11ANEIn` 快照）；
  - 官方只读源目录采集前后逐文件大小/mtime_ns/SHA-256 一致性。

## 复现

```bash
# 1) 离线（不触发 Core ML/ANE）生成同源 W4 CPU FP32 反量化参考与独立权重审计
HOME=/tmp/ghostane-t31a-home CFFIXED_USER_HOME=/tmp/ghostane-t31a-home TMPDIR=/tmp/ghostane-t31a-tmp \
  /Volumes/外挂/cache/gemma-ref-venv/bin/python -B tools/t31a_reference/generate_w4_reference.py \
  --model-dir /Volumes/外挂/cache/gemma-official/google-embeddinggemma-2 \
  --official-reference-dir tools/gemma_embedding_reference/references/google-embeddinggemma-2 \
  --out-dir tools/t31a_reference/references/w4a16-cpu-fp32-dequantized

# 2) 构建原生二进制（运行时零 Python；独立 build 目录）
cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build build --target ghost-ane-embed coreml_w4a16_tests ane_quant_tests -j8

# 3) 真实进程采集（必须先取得独占 ANE 窗口；缓存/HOME/TMPDIR 均独立）
HOME=/tmp/ghostane-t31a-home CFFIXED_USER_HOME=/tmp/ghostane-t31a-home TMPDIR=/tmp/ghostane-t31a-tmp \
  /Volumes/外挂/cache/gemma-ref-venv/bin/python -B tools/t31a_reference/collect_evidence.py \
  --exe ./build/ghost-ane-embed \
  --model-dir /Volumes/外挂/cache/gemma-official/google-embeddinggemma-2 \
  --official-reference-dir tools/gemma_embedding_reference/references/google-embeddinggemma-2 \
  --w4-reference-dir tools/t31a_reference/references/w4a16-cpu-fp32-dequantized \
  --cache-root /Volumes/外挂/cache/ghostane-t31a-cache/evidence --reset-cache \
  --out-dir docs/evidence --prefix t31a-coreml-w4a16 \
  --incompatible-package /Volumes/外挂/cache/gemma-coreml/junmo-k-embeddinggemma-2-ane \
  --wemm-dir /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official \
  --gguf-source /Volumes/外挂/cache/gemma-gguf/embeddinggemma-2-Q8_0.gguf \
  --mlx-source /Volumes/外挂/cache/gemma-mlx-affine/uniform-4bit-g64 \
  --audio-mmproj /Volumes/外挂/cache/t36-raw-cache/audio_generated/197a32965d4b1105faf060417baa899e193fb73cd401f42ec9295234d5553d79/EmbeddingGemma2Audio.mlpackage \
  --rounds 90 --batch-size 8 --batch-repeats 9
# 预期 exit 0；summary.all_passed=true；实际以采集输出为准。
```

`collect_evidence.py` 默认对 `--cache-root` 下的五个独立子目录执行冷 `--pack-only`，
然后热启动服务；`--reuse-prepared` 仅用于失败重跑时复用已准备缓存，不用于正式冷准备
证据。脚本只在结束时清理自己在 `$TMPDIR` 下创建的拒绝探针临时目录，并按自己启动的
精确 PID 终止服务。

## 产物（`--out-dir --prefix`）

- `<prefix>.md`：逐项输入/预期/实际、体积/精度/性能/签名隔离/ANE 归属/只读源报告；
- `<prefix>.json`：机器可读主证据（CLI、独立权重审计、五档 pack、服务响应摘要、逐用例
  与逐 MRL 结果、延迟样本、批量吞吐、内存、IOKit、签名/缓存键、汇总 checks）；
- `<prefix>.responses.json`：完整 `/props`、`/v1/models` 与 9 原生 + 36 MRL HTTP 响应；
- `<prefix>.{mode}.pack-only.json/.log`、`<prefix>.{mode}.service.log`：真实 `--pack-only`
  stdout 与诊断/服务日志；
- `<prefix>.help.txt`、`<prefix>.ane-ioreg-during.{mode}.txt`、
  `<prefix>.ane-ioreg-H11ANEIn.txt`、`<prefix>.source-before.json` / `.source-after.json`。

实测数值属于当前主机单次观测，不作为跨机性能承诺。范围限定为官方高精度
safetensors 文本主干 64-token 短桶、768 维与 MRL 128/256/512/768；更长长度桶、
媒体塔与 WeMM/预构建包/GGUF/MLX/已量化源/`--mmproj` 按设计拒绝，不以拒绝代替 W4A16
支持。
