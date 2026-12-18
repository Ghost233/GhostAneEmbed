# T34 Gemma 图文联合证据（真实 Core ML / ANE 服务）

- 工单：GhostAneEmbed #46 [T34] Gemma 图文联合（父项 Home Repo #13）
- 分支 / 派单基准：issue/46-t34-gemma-vision-text / b8ce31d02767fdabe572c9086c555959213b1cc385b85de67cf16881c5bd2e33
- 采集时间：2026-12-18T19:04:37.563765+00:00
- 主机：arm64 / macOS-27.2.1-arm64-arm-64bit / macOS 27.2.1
- 原生二进制 SHA-256：6dbe2bf05d581a1e0931c9c96dd35f191f125e46770a32dd059a89a299dd0d71
- 原生 C++20 / Objective-C++ Core ML 引擎；运行时零 Python 依赖（Python 仅用于外部官方参考采集与独立证据脚本）

## 输入版本与配置

- 官方参考模型：google/embeddinggemma-2 @ f9972ac22e696a105c482202646979e33e4b5a1e（official-pytorch-fp32-cpu，FP32 compute over the official BF16 checkpoint weights）
- 官方参考向量：/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t34-gemma-vision-text/tools/gemma_vision_reference/references/google-embeddinggemma-2/vision_cases.json（7 用例，SHA-256 0866890d9729fefda23ed4d6bba766018c23e6235303c92a8d2a9d51295d88c5，门限余弦 >= 0.999）
- 官方输入 model.safetensors：1488915288 bytes，SHA-256 197a32965d4b1105faf060417baa899e193fb73cd401f42ec9295234d5553d79
- 官方输入 tokenizer.json：32170510 bytes，SHA-256 4d777ef5bdc1aa36227abdfb77c3e49e7b9c892d16e1b6bda41c393504828be4
- 官方输入 config.json：4455 bytes，SHA-256 b8f1e9931b57fbc054acdb445c41765d55b0074c58d145fa82839941ad1b5bb3
- 官方输入 tokenizer_config.json：1599 bytes，SHA-256 17bd5d6e9364ca49a534e1502076593317c298d4a663623091ed45388f004874
- 官方输入 modules.json：413 bytes，SHA-256 3d02572a0455b832de67fb8e63a54981bc7e8b46e337c95e917bd8122a533bfd
- 官方输入 1_Pooling/config.json：90 bytes，SHA-256 8759bdf7c77efc7df7723f64856a593c8943b71ee38baf2a88771fbaf78438f9
- 官方输入 2_Normalize/config.json：97 bytes，SHA-256 cdb09dfca347a56aa2d691744e38d5ad3c7cbc2834e7181272b9a15328b82524
- 官方输入 preprocessor_config.json：511 bytes，SHA-256 ea2ae257e901064abdd98dceb19f2b0da06af600bed15e0f99f5c85c37ee9d78
- 官方输入 processor_config.json：1788 bytes，SHA-256 168f6a08522f3ce5dea596d94d003af2fd691742d4f41fe1f9d8cce76bfbf69c
- 视觉包 EmbeddingGemma2Vision.mlpackage/Manifest.json：617 bytes，SHA-256 23ae11e8b2c7316a83abe598e8cbf1158e1feabe25c68dd61f84b2bf4eac0032
- 视觉包 EmbeddingGemma2Vision.mlpackage/Data/com.apple.CoreML/model.mlmodel：1732147 bytes，SHA-256 553f12838b6b043726e48a18896382d959927b884ca05c4a9a730ede099ac729
- 视觉包 EmbeddingGemma2Vision.mlpackage/Data/com.apple.CoreML/weights/weight.bin：304079664 bytes，SHA-256 f83fbb1bc8a8d43378f9ca4b9acf91630668bfbf7d732e7b5b45afc147b19691
- 位置表 position_embeddings.f16：3145728 bytes，SHA-256 17de9480acc23638c0634a97ed89e51ed664433256d7d6f109587dcd91c79124
- 测试图 vision_gradient_96x96.png：1529 bytes，SHA-256 d07f81c8a6158a8d04fdd06855507f2528a960b7b06c0df070d2428b81c8b7c9
- 测试图 vision_landscape_320x180.jpg：13396 bytes，SHA-256 edf24c6b2c2855b5c18b8c564334bfd6099641b56c6a1ea287ef0d138cc89b3a
- 测试图 vision_shapes_160x120.webp：1850 bytes，SHA-256 e27555dd8933edde58a4efe951701de47b71c6eb5b3c1ae44e8c8ef715a1cd41
- 实际档位：文本 embed_64（启动加载）与 embed_512（首图请求懒加载，512-token bucket，FP16 ML Program，MLComputeUnitsCPUAndNeuralEngine）；视觉 vision_280（首图请求懒编译/加载，FP16 ML Program，MLComputeUnitsCPUAndNeuralEngine）
- 请求格式：POST /v1/embeddings 的 input:{image:<本地路径或 data:image/...;base64,...>, text?:<string>}，或有序扁平对象数组 input:[{text|image}, ...]；文本已有 <|image|> 占位符时保持位置，否则追加在文本之后
- 图像解码与预处理：ImageIO/CoreGraphics 解码本地 PNG/JPEG/WebP（零网络下载）；RGB 后按官方 Gemma4ImageProcessor 规则进行长宽比保持 bicubic 缩放（48px 倍数，最多 2520 patches）、16x16 patch 化、位置表向量、valid mask 与 9 宫格池化；vision_280 输出 soft tokens 插入 <bos>/<|image>/<image|>/<eos> 序列
- 测试 JPEG 说明：官方参考由 Pillow/torchvision 解码；Apple ImageIO 对 4:2:0 色度上采样与低质量 JPEG 的 IDCT 细节与 libjpeg 有差异，高压缩/锐利边缘图上会导致对官方参考余弦低于 0.999。因此 JPEG 正例夹具采用 4:4:4 高质量编码（quality=98），实测跨解码器官方模型余弦 0.999898，满足门限；ImageIO 仍承担全部 JPEG 解码。

## 汇总

- 逐项检查：62 项，通过 62，失败 0，all_passed=true
- 768 维图像/图文对官方参考最小余弦：0.999854388
- 全部用例 x MRL 128/256/512/768 最小余弦：0.999854388
- 最大 L2 范数误差：7.816e-09
- 冷启动首次图片请求延迟（含视觉懒编译/加载与 embed_512 懒加载）：76212.2 ms
- 热缓存启动首次图片请求延迟（vision cache hit，仍懒加载）：2773.6 ms

## 1. 启动与视觉塔懒加载

- 启动命令：/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t34-gemma-vision-text/build/ghost-ane-embed -m /Volumes/外挂/cache/gemma-coreml/junmo-k-embeddinggemma-2-ane --host 127.0.0.1 --port 62708 --cache-dir /Volumes/外挂/cache/ghostane-t34-evidence-work/cache-20261218T190437Z
- 加载期 /health 503 loading 采样数：5152；就绪耗时：74471.7 ms；加载期 embedding 探测：{'http_status': 503, 'body': '{"error":"model is loading"}'}
- /props 与 /v1/models modalities：["text", "image"]；/props 重复请求逐字节一致；完整 /props 文档见 JSON
- 启动后、首张图片请求前真实日志（仅文本塔加载，无 gemma vision tower ready）：
    ghost-ane-embed: compute plan: function=embed_64 ops=7551; neural_engine ops=4321 weight=1.000000; unassigned ops=3230 weight=0.000000
    ghost-ane-embed: gemma vision tower: state=lazy-unloaded available=yes function=vision_280 profile=fp16 compute_units=cpuAndNeuralEngine source=auto package=/Volumes/外挂/cache/gemma-coreml/junmo-k-embeddinggemma-2-ane/EmbeddingGemma2Vision.mlpackage position_embeddings=/Volumes/外挂/cache/gemma-coreml/junmo-k-embeddinggemma-2-ane/position_embeddings.f16 modalities=[text,image] (startup loaded the text tower only; vision compiles/loads lazily on the first image request)
    ghost-ane-embed: embedding engine ready: model=embeddinggemma-2 compute_units=cpuAndNeuralEngine profile=fp16 bucket=64 tokens (/health 200 ok)
- 冷启动首张图片请求输入：{"input": {"image": "/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t34-gemma-vision-text/tools/gemma_vision_reference/images/vision_gradient_96x96.png"}}
- 冷启动首张图片请求耗时：76212.2 ms；视觉塔就绪字段：cache_decision=miss cache_action=compile compile_calls=1 compile_ms=781.694 load_ms=24844.668 total_ms=54170.352
- 懒加载后关键日志：
    ghost-ane-embed: compute plan: function=embed_64 ops=7551; neural_engine ops=4321 weight=1.000000; unassigned ops=3230 weight=0.000000
    ghost-ane-embed: gemma vision tower lazy load requested: state=unloaded -> loading function=vision_280 package=/Volumes/外挂/cache/gemma-coreml/junmo-k-embeddinggemma-2-ane/EmbeddingGemma2Vision.mlpackage
    ghost-ane-embed: gemma vision tower ready: state=lazy-loaded function=vision_280 profile=fp16 compute_units=cpuAndNeuralEngine cache_decision=miss cache_action=compile key=4abc7a43f706a2eb4b4fc9cfddb7c681395b91eb04e79dc36d1717acba5f7c31 manifest=/Volumes/外挂/cache/ghostane-t34-evidence-work/cache-20261218T190437Z/coreml/4abc7a43f706a2eb4b4fc9cfddb7c681395b91eb04e79dc36d1717acba5f7c31/manifest.json artifact=/Volumes/外挂/cache/ghostane-t34-evidence-work/cache-20261218T190437Z/coreml/4abc7a43f706a2eb4b4fc9cfddb7c681395b91eb04e79dc36d1717acba5f7c31/EmbeddingGemma2Text.mlmodelc validate_ms=0.018 compile_ms=781.694 load_ms=24844.668 total_ms=54170.352 compile_calls=1 reason="cache manifest missing: no cache entry at '/Volumes/外挂/cache/ghostane-t34-evidence-work/cache-20261218T190437Z/coreml/4abc7a43f706a2eb4b4fc9cfddb7c681395b91eb04e79dc36d1717acba5f7c31'"
    ghost-ane-embed: compute plan: function=vision_280 ops=3801; neural_engine ops=2183 weight=1.000000; unassigned ops=1618 weight=0.000000
    ghost-ane-embed: gemma text bucket lazy-loaded: state=loaded function=embed_512 profile=fp16 compute_units=cpuAndNeuralEngine bucket_tokens=512 slots=16 artifact=/Volumes/外挂/cache/ghostane-t34-evidence-work/cache-20261218T190437Z/coreml/1278411b8bd90af66d2be12217621786734235d3ac80b6a0d571903f2b3c7dbe/EmbeddingGemma2Text.mlmodelc
- 完整冷启动日志见 [service-cold.log](t34-gemma-vision-text.service-cold.log)。

## 2. 单图 / 图文联合 / 同图两种来源 / MRL 逐项结果

每个用例同时通过本地图片路径与 data URI 提交同一张图；两条来源的响应逐字节一致。

| 用例 | 输入 | 期望 tokens/soft/patch 网格 | 实际 tokens | 768d 余弦 | 最大绝对差 | L2 范数 | 两种来源逐字节一致 | 判定 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| image-png-gradient-only | 图 vision_gradient_96x96.png；文本 <无文本，仅图> | 260 / 256 / 48x48 | 260 | 0.999980866 | 0.000943 | 1.00000001 | 是 | PASS |
| image-jpeg-landscape-only | 图 vision_landscape_320x180.jpg；文本 <无文本，仅图> | 268 / 264 / 66x36 | 268 | 0.999897763 | 0.001863 | 0.99999999 | 是 | PASS |
| image-webp-shapes-only | 图 vision_shapes_160x120.webp；文本 <无文本，仅图> | 270 / 266 / 57x42 | 270 | 0.999985373 | 0.000617 | 1.00000000 | 是 | PASS |
| image-text-png-circle | 图 vision_gradient_96x96.png；文本 a yellow circle and a blue rectangle | 268 / 256 / 48x48 | 268 | 0.999979781 | 0.000969 | 1.00000000 | 是 | PASS |
| image-text-jpeg-landscape | 图 vision_landscape_320x180.jpg；文本 snowy mountains under a bright sun in a blue sky | 280 / 264 / 66x36 | 280 | 0.999880408 | 0.001823 | 1.00000000 | 是 | PASS |
| image-text-webp-shapes | 图 vision_shapes_160x120.webp；文本 a red square, a green circle and a blue triangle | 282 / 266 / 57x42 | 282 | 0.999969926 | 0.000958 | 0.99999999 | 是 | PASS |
| image-text-jpeg-explicit-placeholder | 图 vision_landscape_320x180.jpg；文本 waterproof running shoes. <|image|> featuring a breathable mesh upper. | 280 / 264 / 66x36 | 280 | 0.999854388 | 0.001889 | 1.00000000 | 是 | PASS |

MRL 逐项余弦（官方规则：取投影池化向量前 d 维后重新 L2 归一化；每个请求 prompt_tokens 与上表一致，范数误差 <= 0.005）：

| 用例 | 128d | 256d | 512d | 768d |
| --- | --- | --- | --- | --- |
| image-png-gradient-only | 0.999990718 | 0.999985755 | 0.999982140 | 0.999980866 |
| image-jpeg-landscape-only | 0.999945201 | 0.999913276 | 0.999902306 | 0.999897763 |
| image-webp-shapes-only | 0.999993113 | 0.999988896 | 0.999985922 | 0.999985373 |
| image-text-png-circle | 0.999987240 | 0.999983380 | 0.999980736 | 0.999979781 |
| image-text-jpeg-landscape | 0.999925874 | 0.999902331 | 0.999885234 | 0.999880408 |
| image-text-webp-shapes | 0.999985553 | 0.999976777 | 0.999971347 | 0.999969926 |
| image-text-jpeg-explicit-placeholder | 0.999921117 | 0.999879124 | 0.999858897 | 0.999854388 |

## 3. 拒绝行为与恢复

| 用例 | 请求 | 预期 | 实际 | 判定 |
| --- | --- | --- | --- | --- |
| remote-http | {"input": {"image": "http://example.com/cat.png"}} | HTTP 400，错误含 ['remote', '400', 'never downloads'] | HTTP 400，{"error": "remote image URL is not supported (HTTP 400): GhostAneEmbed never downloads remote media; provide a local image file path or data:image/...;base64,... URI"} | PASS |
| remote-https | {"input": {"image": "https://example.com/cat.png"}} | HTTP 400，错误含 ['remote', '400', 'never downloads'] | HTTP 400，{"error": "remote image URL is not supported (HTTP 400): GhostAneEmbed never downloads remote media; provide a local image file path or data:image/...;base64,... URI"} | PASS |
| missing-local-file | {"input": {"image": "/definitely/missing/image.png"}} | HTTP 400，错误含 ['not found'] | HTTP 400，{"error": "image input rejected: image file not found or is not a regular file: '/definitely/missing/image.png'"} | PASS |
| corrupt-data-uri | {"input": {"image": "data:image/png;base64,bm90IGFuIGltYWdl"}} | HTTP 400，错误含 [] | HTTP 400，{"error": "image input rejected: image data URI: ImageIO could not decode the image (unsupported or corrupt media)"} | PASS |
| multiple-images | {"input": {"image": ["/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t34-gemma-vision-text/tools/gemma_vision_reference/images/vision_gradient_96x96.png", "/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t34-gemma-vision-text/tools/gemma_vision_reference/images/vision_gradient_96x96.png"]}} | HTTP 400，错误含 ['multiple images'] | HTTP 400，{"error": "multiple images are not supported in this build; 'image' must be a single local path or data:image/...;base64,... URI string"} | PASS |
| audio-unsupported | {"input": {"audio": "/tmp/a.wav"}} | HTTP 400，错误含 ['audio'] | HTTP 400，{"error": "'audio' input is not supported in this build; only text and one image are supported"} | PASS |
| video-unsupported | {"input": {"video": "/tmp/a.mp4"}} | HTTP 400，错误含 ['video'] | HTTP 400，{"error": "'video' input is not supported in this build; only text and one image are supported"} | PASS |
| unsupported-uri-scheme | {"input": {"image": "file:///tmp/a.png"}} | HTTP 400，错误含 ['scheme'] | HTTP 400，{"error": "unsupported image URI scheme: only local file paths and data:image/...;base64,... data URIs are supported (HTTP 400)"} | PASS |
- 拒绝后恢复：有效本地图片请求再次返回 HTTP 200 且响应与首张图片响应逐字节一致：True
- 文本请求在视觉塔加载前后响应逐字节一致：True
- 远程 http/https 图片 URL 在进入后端前由 HTTP 层以 400 拒绝；服务从不发起网络下载（image_decode.mm 仅本地路径与内存 data URI）。
- 范围边界：仅单图与单图+文本扁平输入；多图、有序 messages 批次（T33）、交错多图（T35）、音频（T36）、视频（T37）、预加载/空闲释放（T39a/T39b）未实现，均明确 400。

## 4. 热缓存重启（懒加载 + 缓存命中）

- 相同启动命令与缓存目录：/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t34-gemma-vision-text/build/ghost-ane-embed -m /Volumes/外挂/cache/gemma-coreml/junmo-k-embeddinggemma-2-ane --host 127.0.0.1 --port 63625 --cache-dir /Volumes/外挂/cache/ghostane-t34-evidence-work/cache-20261218T190437Z
- 启动后视觉塔仍为 lazy-unloaded，首次图片请求后才加载：True
- 首次图片请求字段：cache_decision=hit cache_action=load compile_calls=0 compile_ms=0.000 load_ms=115.822 total_ms=675.377
- 首次图片请求耗时：2773.6 ms；响应与冷启动首张图片响应逐字节一致：True
- 缓存键：视觉包 3 文件 + 位置表内容 SHA-256 指纹 + 模型/功能 vision_280/bucket 280/fp16/cpuAndNeuralEngine/OS；完整热日志见 [service-warm.log](t34-gemma-vision-text.service-warm.log)。

## 5. 缺视觉资源：文本仍可用与模态声明准确

- 文本专用模型目录（无 EmbeddingGemma2Vision.mlpackage 与 position_embeddings.f16）启动命令：/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t34-gemma-vision-text/build/ghost-ane-embed -m /Volumes/外挂/cache/ghostane-t34-evidence-work/text-only-model --host 127.0.0.1 --port 64511 --cache-dir /Volumes/外挂/cache/ghostane-t34-evidence-work/cache-textonly-20261218T190732Z
- /health 就绪：{"http_status": 200, "body": "{\"status\":\"ok\"}"}
- /props modalities：['text']；/v1/models modalities：['text']（重复请求逐字节一致）
- 图片请求返回明确诊断（HTTP 501，不崩溃）：{"error":"image input is not available: this model instance has no vision resources (EmbeddingGemma2Vision.mlpackage and position_embeddings.f16). Start with -m <model-dir> containing the vision pack or pass -mm/--mmproj <path>; text-only requests remain fully
- 同一实例远程 URL 仍返回 HTTP 400：{"error":"remote image URL is not supported (HTTP 400): GhostAneEmbed never downloads remote media; provide a local image file path or data:image/...;base64,... URI"}
- 纯文本请求成功且与启用视觉资源实例响应逐字节一致；图片拒绝后文本请求仍成功。
- 关键日志：
    ghost-ane-embed: gemma vision tower: state=unavailable available=no source=unavailable reason="no EmbeddingGemma2Vision.mlpackage or position_embeddings.f16 in model directory" modalities=[text] (text-only serving remains available; image requests are rejected with an explicit 501 diagnostic)
    ghost-ane-embed: embedding engine ready: model=embeddinggemma-2 compute_units=cpuAndNeuralEngine profile=fp16 bucket=64 tokens (/health 200 ok)
- 完整日志见 [service-text-only.log](t34-gemma-vision-text.service-text-only.log)。

## 6. 计算计划、设备与运行期 ANE 观测

- 启动文本塔 compute plan：compute plan: function=embed_64 ops=7551; neural_engine ops=4321 weight=1.000000; unassigned ops=3230 weight=0.000000
- 首图懒加载视觉塔 compute plan：ghost-ane-embed: compute plan: function=vision_280 ops=3801; neural_engine ops=2183 weight=1.000000; unassigned ops=1618 weight=0.000000
- 图片序列文本桶：embed_512（同一多函数文本包懒加载，日志见 service-cold.log 的 gemma text bucket lazy-loaded: state=loaded function=embed_512）
- 运行期 ioreg -l -w0 -r -c H1xANELoadBalancer 在真实图片推理后命中 pid 33658, ghost-ane-embed：True；匹配片段 3 条，完整快照见 [ane-ioreg-during.txt](t34-gemma-vision-text.ane-ioreg-during.txt)
- ANE 硬件节点 H11ANEIn：FirmwareLoaded=Yes，核心数=16，架构=h17，快照见 [ane-ioreg-H11ANEIn.txt](t34-gemma-vision-text.ane-ioreg-H11ANEIn.txt)
- compute plan 仅用于预检；实际设备使用以运行期 IORegistry/IOKit 观测为准。

## 7. 复现命令

外部官方参考重生成（仅外部验收 venv；运行时零 Python 依赖）:
PYTHONPATH=/path/to/torchvision-overlay /path/to/gemma-ref-venv/bin/python tools/gemma_vision_reference/generate_reference.py --model-dir /path/to/read-only-google-embeddinggemma-2-with-processor-configs --out-dir tools/gemma_vision_reference/references/google-embeddinggemma-2

证据采集（真实 ghost-ane-embed；HOME/TMPDIR 指向可写本地卷，缓存目录在仓库外）:
python3 -B tools/gemma_vision_reference/collect_evidence.py --binary /Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t34-gemma-vision-text/build/ghost-ane-embed --model-dir /Volumes/外挂/cache/gemma-coreml/junmo-k-embeddinggemma-2-ane --official-dir /Volumes/外挂/cache/ghostane-t34-official --reference-dir /Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t34-gemma-vision-text/tools/gemma_vision_reference/references/google-embeddinggemma-2 --images-dir /Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t34-gemma-vision-text/tools/gemma_vision_reference/images --work-dir /Volumes/外挂/cache/ghostane-t34-evidence-work --home-dir /private/tmp/ghostane-t34-evidence-home --out-dir /Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t34-gemma-vision-text/docs/evidence --prefix t34-gemma-vision-text --baseline b8ce31d02767fdabe572c9086c555959213b1cc385b85de67cf16881c5bd2e33

CTest / 黑盒复核（无 Python 依赖）:
cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo -DGHOSTANE_GEMMA_COREML_DIR=/path/to/junmo-k-embeddinggemma-2-ane
cmake --build build -j && ctest --test-dir build --output-on-failure

机器可读完整结果（逐项请求/预期/实际、768d 与 MRL 实际向量、服务命令与日志路径）：[t34-gemma-vision-text.json](t34-gemma-vision-text.json)。
