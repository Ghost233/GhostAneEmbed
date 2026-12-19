# Gemma 交错多图参考与 T35 可复现证据

本目录保存 T35「交错多图文档」的外部官方参考、测试图、参考向量与证据采集/渲染脚本。
运行时 `ghost-ane-embed` 为原生 C++20 / Objective-C++ Core ML 程序，对 Python 零依赖；
Python 仅用于外部官方参考采集与证据编排。

## 官方参考口径

- 模型：`google/embeddinggemma-2` @ `f9972ac22e696a105c482202646979e33e4b5a1e`（Apache-2.0）。
- 官方输入（脚本逐项校验 size/SHA-256）：`model.safetensors`、`tokenizer.json`、`config.json`、
  `tokenizer_config.json`、`modules.json`、`1_Pooling/config.json`、`2_Normalize/config.json`、
  `preprocessor_config.json`、`processor_config.json`。外部验收需使用含后两个 processor 配置的只读官方目录
  （本机示例为只读符号链接视图，不写源目录）。
- 外部验收 venv：`torch==2.14.1`、`transformers==5.22.2`、`tokenizers==0.23.3`、`Pillow==13.0.0`，
  `Gemma4ImageProcessor` 需要 `torchvision==0.29.2`（可用只读 overlay，如本机
  `PYTHONPATH=/Volumes/外挂/cache/ghostane-t34-pydeps /Volumes/外挂/cache/gemma-ref-venv/bin/python`）。
- 提示词与展开：每个用例的 `prompt` 含每张有序图恰一个 `<|image|>` 占位符（位于扁平 part 或 messages content
  的精确位置；显式占位符保持文本位置）。官方 `AutoProcessor` tokenize 后把每个占位符按顺序展开为
  `<|image>` + 该图原生 soft tokens（`valid_patches / 9`；每图默认预算 280，随长宽比变化，例如 PNG 96×96=256、
  JPEG 320×180=264、WebP 160×120=266、宽条 3840×48=149）+ `<image|>`；`attention_mask` 为全部真实行。
- 参考计算：官方 `AutoModel.from_pretrained(..., dtype=torch.float32)` 在 CPU FP32 计算（`eval()`、`torch.no_grad()`），
  取 `last_hidden_state[0][mask].mean(dim=0)` 池化；对 d∈{128,256,512,768} 保留前 d 维后重新 L2 归一化。
- 门限：`cosine vs 官方 ≥ 0.999`；记录每个用例的 `prompt`、有序 `image_files`/SHA-256、`raw_token_count`、
  `token_count`、每图 `soft_tokens`、`image_tokens`（boi_row / soft_start_row / eoi_row / placeholder_index）、
  `expected_bucket_function`/`expected_bucket_tokens` 与四个 MRL 向量。长用例只保存 token id 的 SHA-256，
  短用例同时保存完整 `token_ids`。
- 参考用例（18 条正例 + 1 条 overflow）：扁平交错两图/交换/仅图/显式占位符/三图、两条宽条短文档（`embed_512`）、
  单图回归（`embed_512`）、纯文本组（`embed_64`），以及多模态长度桶 512/768/1024/1280/1536/2048/3072/4096/6144/8192
  的精确上界；`overflow-8302` 仅验证显式 HTTP 400（不计算官方向量）。

## 文件

- `images/`：三张 T34 只读夹具副本（PNG 96×96、JPEG 320×180 4:4:4 q98、WebP 160×120）与两张本单宽条 PNG
  （`wide_gradient_3840x48.png`、`wide_blocks_3840x48.png`）。
- `generate_reference.py`：校验官方输入、探测每图原生 soft token 数、构造精确长度桶边界提示词、校验占位符展开，
  输出 `references/google-embeddinggemma-2/multi_image_cases.json` 与 `multi_image_manifest.json`。
- `collect_evidence.py`：仅标准库编排外部验收：设置隔离 HOME/TMPDIR/缓存，调用真实黑盒测试二进制驱动真实
  `ghost-ane-embed` 进程，保存证据 JSON、原始服务日志、ioreg 硬件快照与黑盒输出，再调用渲染脚本；
  `--render-only` 可由既有产物重新生成 Markdown。
- `render_evidence_md.py`：从黑盒证据 JSON 生成 `docs/evidence/t35-multi-image-interleaved.md`（逐项表格、
  性能/内存/Prometheus/设备观察、复现命令与产物 SHA-256）。

## 重生成官方参考（外部验收环境）

```bash
PYTHONPATH=/path/to/torchvision-overlay /path/to/gemma-ref-venv/bin/python -B \
  tools/gemma_multi_image_reference/generate_reference.py \
  --model-dir /path/to/read-only-official-embeddinggemma-2-with-processor-configs \
  --images-dir tools/gemma_multi_image_reference/images \
  --out-dir tools/gemma_multi_image_reference/references/google-embeddinggemma-2
# 预期 exit 0；本次实际 exit 0（18 cases + overflow，manifest 记录哈希与耗时）
```

## 重新采集真实服务证据

先构建 `ghost-ane-embed` 与 `multi_image_blackbox_tests`（`ctest` 目标 `multi_image_blackbox`），将只读预热缓存
用 `cp -cR` 克隆到独立 `/tmp` 目录，并设置隔离 HOME/TMPDIR。测试内每个子进程只按精确 PID 回收。

```bash
HOME=/tmp/ghostane-t35-home CFFIXED_USER_HOME=/tmp/ghostane-t35-home TMPDIR=/tmp/ghostane-t35-tmp \
GHOSTANE_TEST_CACHE_DIR=/tmp/ghostane-t35-cache \
GHOSTANE_T35_EVIDENCE_JSON=docs/evidence/t35-multi-image-interleaved.json \
GHOSTANE_T35_SERVICE_LOG=docs/evidence/t35-multi-image-interleaved.service.log \
GHOSTANE_T35_IOREG_BALANCER=docs/evidence/t35-multi-image-interleaved.ane-ioreg-H1xANELoadBalancer.txt \
GHOSTANE_T35_IOREG_ANE=docs/evidence/t35-multi-image-interleaved.ane-ioreg-H11ANEIn.txt \
build/multi_image_blackbox_tests build/ghost-ane-embed <read-only-gemma-coreml-dir> \
  tools/gemma_multi_image_reference/references/google-embeddinggemma-2 tools/gemma_multi_image_reference/images
# 预期 exit 0 且 JSON verdict=PASS；--out-dir / --prefix 默认写到 docs/evidence/t35-multi-image-interleaved.*
```

或使用 `collect_evidence.py` 完成同一流程并渲染 Markdown：

```bash
python3 -B tools/gemma_multi_image_reference/collect_evidence.py \
  --binary build/ghost-ane-embed --test-binary build/multi_image_blackbox_tests \
  --model-dir <read-only-gemma-coreml-dir> \
  --reference-dir tools/gemma_multi_image_reference/references/google-embeddinggemma-2 \
  --images-dir tools/gemma_multi_image_reference/images \
  --unit-tests docs/evidence/t35-multi-image-interleaved.unit-tests.txt
# 仅由既有 JSON/日志重绘 Markdown：追加 --render-only
```

CTest 自动复核：

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DGHOSTANE_GEMMA_COREML_DIR=/path/to/junmo-k-embeddinggemma-2-ane
cmake --build build -j
ctest --test-dir build -R 'embedding_http|gemma_vision$|gemma_video$|gemma_audio$|multi_image_blackbox' --output-on-failure
```

- `embedding_http_tests` / `gemma_vision_tests`：无需模型的 HTTP 契约、占位符/图片顺序、messages 图文段、
  多组与混批/拒绝/恢复纯单测。
- `multi_image_blackbox_tests`：真实服务进程黑盒（热缓存克隆、懒加载 vision_280/文本桶、官方参考逐项、data URI、
  messages 单组与三组批、扁平混批、拒绝与恢复、8302 行 overflow、缺视觉塔 501、性能/内存/Prometheus/ioreg）。

## 范围边界

T35 覆盖 EmbeddingGemma 2 的多图与图文交替输入：扁平有序 part 数组、messages content 图文段（`type:"image"` 或
`image_url` 的字符串/`{"url"}` 源）、messages 多组（每组一个向量）、扁平图文对象与纯文本串混批；本地路径与
data URI 均可用，远程 URL 一律 HTTP 400 且永不下载；同一请求混合 image/video/audio 或 messages 内
audio/video/file 仍显式 400；多图请求不静默截断（超上下文/8192 显式 400）；WeMM 多图仍显式拒绝；
T57 音图文交错及 T54a1 逐模型重放证据留给后续工单。
