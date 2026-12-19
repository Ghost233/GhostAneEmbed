# Gemma 多模态参考与 T34 可复现证据

本目录保存 T34「Gemma 图文联合」的外部官方参考、测试图、参考向量与证据采集脚本。
运行时 `ghost-ane-embed` 为原生 C++20 / Objective-C++ Core ML 程序，对 Python 零依赖；
Python 只用于外部官方参考采集与独立证据脚本。

## 官方参考口径

- 模型：`google/embeddinggemma-2` @ `f9972ac22e696a105c482202646979e33e4b5a1e`（Apache-2.0）
- 外部官方输入（脚本逐项校验 size/SHA-256，见 `references/google-embeddinggemma-2/vision_manifest.json`）：
  `model.safetensors`、`tokenizer.json`、`config.json`、`tokenizer_config.json`、`modules.json`、
  `1_Pooling/config.json`、`2_Normalize/config.json`、`preprocessor_config.json`、`processor_config.json`。
  `preprocessor_config.json` / `processor_config.json` 属于官方仓库但既有文本参考缓存未下载；
  可为只读官方仓库目录补上这两个文件（或建立只读符号链接），通过 `--model-dir` 传入；采集脚本不会写入该目录。
- 外部验收 venv（仅参考采集）：`torch==2.14.1`、`transformers==5.22.2`、`tokenizers==0.23.3`、`Pillow==13.0.0`；
  `Gemma4ImageProcessor` 需要 `torchvision==0.29.2`。本机示例：
  `PYTHONPATH=/Volumes/外挂/cache/ghostane-t34-pydeps /Volumes/外挂/cache/gemma-ref-venv/bin/python ...`。
  该 overlay 仅含 torchvision 符号链接，避免覆盖 gemma venv 自身 transformers。模型路径只通过参数传入，不写入仓库默认值。
- 参考计算：官方 `AutoProcessor`（`EmbeddingGemma2Processor`）展开 `<|image|>` 为
  `<|image>` + n 个 image placeholder（n = valid patches / 9，默认预算 280，随长宽比变化）+ `<image|>`；
  `AutoModel.from_pretrained(..., dtype=torch.float32)` 在 CPU FP32 计算（`eval()`，`torch.no_grad()`），
  `last_hidden_state[0][attention_mask].mean(dim=0)` 池化；对 d ∈ {128,256,512,768} 取前 d 维后重新 L2 归一化。
  `vision_cases.json` 同时记录最终 `token_ids`、`token_count`、`soft_tokens`、`patch_grid` 与四个 MRL 向量。
- 官方输入预处理：RGB、`get_aspect_ratio_preserving_size` 长宽比保持 bicubic 缩放（48 px 倍数，最多 2520 patches）、
  /255、16×16 patch（`[16 rows][16 cols][RGB]`）、位置表向量 `table[0][x]+table[1][y]`、valid mask 与 9 宫格池化矩阵；
  对应社区视觉包 `EmbeddingGemma2Vision.mlpackage` 的 `vision_280` 合约（`manifest.json` → `vision`）。
- 门限：兼容包为 FP16 ML Program，按共同口径相对官方 FP32/BF16 参考余弦 ≥ `0.999`；证据逐项记录余弦、最大绝对差与 L2 范数。
- **JPEG 解码差异**：官方参考用 Pillow/torchvision 解码，Apple ImageIO 的 JPEG IDCT/4:2:0 色度上采样细节与 libjpeg 不同。
  在锐利边缘低质量 JPEG 合成图上，跨解码器官方模型余弦可降到约 0.98（解码器差异，不是模型错误）。因此正例 JPEG 夹具
  `images/vision_landscape_320x180.jpg` 使用 4:4:4 高质量编码（quality=98）；实测 ImageIO 像素与 Pillow 像素相对
  官方模型余弦为 `0.999898`（仅图）/`0.999880`（图+文），达到门限；服务仍完全使用 ImageIO/CoreGraphics 解码。
  此限制在根 README 与证据报告中明示。

## 文件

- `images/`：三张只读测试图（PNG 96×96、JPEG 320×180 4:4:4 q98、WebP 160×120），哈希记录在 `vision_cases.json`。
- `generate_reference.py`：校验官方输入并用官方 AutoProcessor+AutoModel 采集 7 条用例（单图 ×3、图文 ×3、显式占位符 ×1）
  与 128/256/512/768 MRL 向量，输出 `references/google-embeddinggemma-2/vision_cases.json` 与 `vision_manifest.json`。
- `collect_evidence.py`：仅标准库驱动真实 `ghost-ane-embed` 进程，采集冷启动懒加载与首次图片请求、`/props` 与 `/v1/models` 模态声明、
  7 条官方参考用例本地路径/data URI/MRL 对照、拒绝与恢复、热缓存命中、缺视觉资源文本模式、服务日志、运行期 `ioreg` ANE 客户端与 `H11ANEIn` 快照，
  输出 `docs/evidence/t34-gemma-vision-text.{md,json}` 及 `.service-*.log`、`.ane-ioreg-*.txt`。
- `references/google-embeddinggemma-2/`：官方参考向量与清单（输入/图像哈希与参考耗时）。

## 重生成官方参考（外部验收环境）

```bash
PYTHONPATH=/path/to/torchvision-overlay /path/to/gemma-ref-venv/bin/python \
  tools/gemma_vision_reference/generate_reference.py \
    --model-dir /path/to/read-only-google-embeddinggemma-2-with-processor-configs \
    --out-dir tools/gemma_vision_reference/references/google-embeddinggemma-2
# 预期 exit 0；本次实际 exit 0（7 cases）
```

## 重新采集真实服务证据

先按仓库根 README 构建 `build/ghost-ane-embed`。`--model-dir` 指向含 `EmbeddingGemma2Text.mlpackage`、
`EmbeddingGemma2Vision.mlpackage`、`embeddings.bf16`、`tokenizer.json`、`position_embeddings.f16` 的只读兼容包目录
（本机 `/Volumes/外挂/cache/gemma-coreml/junmo-k-embeddinggemma-2-ane`；视觉包来自同一社区仓库
`junmo-k/embeddinggemma-2-ane @ 97558c0a567bd56e04f1a9945d69a16e1628587b`，原模型目录严格只读，下载缓存不入库）。
`--official-dir` 指向含官方 processor 配置的只读官方模型目录（本机 `/Volumes/外挂/cache/ghostane-t34-official`）。
`--work-dir`、`--home-dir` 使用仓库外可写路径；本次证据 HOME 位于 `/tmp/ghostane-t34-evidence-home`
（避免 Core ML 在外部卷 HOME 下初始化缓存失败），`--work-dir` 位于 `/Volumes/外挂/cache/ghostane-t34-evidence-work`（缓存不入库）。

```bash
HOME=/tmp/ghostane-t34-evidence-home CFFIXED_USER_HOME=/tmp/ghostane-t34-evidence-home \
TMPDIR=/tmp/ghostane-t34-evidence-home/tmp \
python3 -B tools/gemma_vision_reference/collect_evidence.py \
  --binary build/ghost-ane-embed \
  --model-dir /path/to/junmo-k-embeddinggemma-2-ane \
  --official-dir /path/to/read-only-official-model-with-processor-configs \
  --reference-dir tools/gemma_vision_reference/references/google-embeddinggemma-2 \
  --images-dir tools/gemma_vision_reference/images \
  --work-dir /path/to/outside/cache-evidence-work \
  --home-dir /tmp/ghostane-t34-evidence-home \
  --out-dir docs/evidence --prefix t34-gemma-vision-text \
  --baseline b8ce31d02767fdabe572c9086c555959213b1cc385b85de67cf16881c5bd2e33
# 预期 exit 0 且 summary.all_passed=true；本次实际 exit 0（62/62 项通过，最小余弦 0.999854）
```

## CTest 自动复核（无 Python 运行时依赖）

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DGHOSTANE_GEMMA_COREML_DIR=/path/to/junmo-k-embeddinggemma-2-ane
cmake --build build -j
ctest --test-dir build --output-on-failure
```

- `gemma_vision_tests`：无需模型目录的纯单元测试（解码、URI/路径校验、预处理、请求规范、CLI、资源解析）。
- `gemma_vision_blackbox_tests <exe> <model-dir> <reference-dir> <images-dir>`：真实服务黑盒验收；模型目录含完整视觉资源时运行，否则 SKIP 77。
  可选 `GHOSTANE_TEST_CACHE_DIR` 复用编译缓存、`GHOSTANE_TEST_HOME` 指定可写 HOME。测试含临时文本专用模型目录（缺失视觉资源）场景，
  若缓存已含文本条目会硬链接复用 artifact 加速，否则自动冷编译；测试不写只读模型目录。

## 范围边界

T34 覆盖扁平单图与单图+文本输入、本地路径与 data URI、ImageIO/CoreGraphics PNG/JPEG/WebP 解码、视觉塔懒加载与内容寻址缓存、
远程 URL 400 拒绝、缺视觉资源文本模式与精确模态声明、MRL 128/256/512/768。T33 有序 messages 批次、T35 交错多图、T36 音频、
T37 视频、T39a/T39b 预加载/空闲卸载、T07 更长文本桶不在本单范围。

## T45a 官方 safetensors 视觉包自动转换证据采集

`collect_auto_convert_evidence.py`（仅标准库，外部采集器；运行时零 Python）直接用官方只读
EmbeddingGemma 2 safetensors 目录作为 `-m`，在外部独立缓存上驱动真实 `ghost-ane-embed` 进程：
冷启动首次图片请求触发一次原生转换（`vision_140` + `vision_280` 多函数 FP16 ML Program + `position_embeddings.f16`）
并按函数各编译一次；热启动同缓存验证转换 `cache-hit calls=0` 与编译 `cache_decision=hit compile_calls=0`；
CoW 克隆源翻转视觉权重后验证新源指纹失效重转；移除 `vision_config` 的纯文本 CoW 克隆验证 `vision` 诚实 `unavailable`
且图片/视频返回 501、文本仍 200；并对照 `tools/gemma_vision_reference/references/.../vision_cases.json` 与
`tools/gemma_video_reference/references/.../video_cases.json` 的官方 FP32 参考向量，逐项记录余弦、L2、tokens、
输入版本、实际档位、设备、耗时与源只读快照。

```bash
HOME=/tmp/ghostane-t45a-home CFFIXED_USER_HOME=/tmp/ghostane-t45a-home TMPDIR=/tmp/ghostane-t45a-tmp \
python3 -B tools/gemma_vision_reference/collect_auto_convert_evidence.py \
  --binary build/ghost-ane-embed \
  --official-dir /Volumes/外挂/cache/gemma-official/google-embeddinggemma-2 \
  --work-dir /Volumes/外挂/cache/t45a-evidence-work \
  --home-dir /tmp/ghostane-t45a-home \
  --tmp-dir /tmp/ghostane-t45a-tmp \
  --out-dir docs/evidence --prefix t45a-gemma-vision-auto-convert
# 预期 exit 0 且 summary.all_passed=true；冷缓存目录自动新建于 --work-dir/cache-t45a-<UTC>，不写共享缓存或只读源
```

纯单元测试：`build/gemma_vision_converter_tests`（`ctest -R '^gemma_vision_converter$'`）覆盖源检测/拒绝、
合成张量源的双函数 MIL 构建、逐函数 const blob 发射与共享 weight blob offset、确定性 digest 及
`vision_280`/`vision_140`/`requested_quant`/`model_name` 缓存键隔离与 raw 源指纹失效；不编译 Core ML、不启动服务。
