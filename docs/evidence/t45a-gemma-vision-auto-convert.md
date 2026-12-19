# T45a Gemma 视觉包自动转换证据

- 工单：GhostAneEmbed #60 [T45a] Gemma 视觉包自动转换（关联 Home Repo #13）
- 采集时间：2026-12-19T00:38:16.612607+00:00
- 主机：macOS-27.2.1-arm64-arm-64bit / arm64；Python 仅作外部证据采集器，引擎运行时零 Python 依赖
- 入口：真实 ghost-ane-embed 进程 CLI / HTTP；官方只读 EmbeddingGemma 2 safetensors 目录直接作为 -m
- 实际档位：FP16 ML Program（vision_280 图片 / vision_140 视频帧），MLComputeUnitsCPUAndNeuralEngine；原生 BF16→FP16 RNE，无 W8A16/W8A8/W4A16 或二次量化
- 缓存根：独立外部可写目录 /Volumes/外挂/cache/t45a-evidence-work/cache-t45a-20261219T003816Z；隔离 HOME=/private/tmp/ghostane-t45a-home，TMPDIR=/private/tmp/ghostane-t45a-tmp
- 原始日志：[cold](t45a-gemma-vision-auto-convert.service-cold.log)、[warm](t45a-gemma-vision-auto-convert.service-warm.log)、[mutated](t45a-gemma-vision-auto-convert.service-mutated.log)、[text-only](t45a-gemma-vision-auto-convert.service-textonly.log)
- 机器可读结果：[t45a-gemma-vision-auto-convert.json](t45a-gemma-vision-auto-convert.json)

## 1. 输入版本、源只读与转换产物

| 输入文件 | 字节 | SHA-256 |
| --- | --- | --- |
| config.json | 4455 | b8f1e9931b57fbc054acdb445c41765d55b0074c58d145fa82839941ad1b5bb3 |
| model.safetensors | 1488915288 | 197a32965d4b1105faf060417baa899e193fb73cd401f42ec9295234d5553d79 |
| tokenizer.json | 32170510 | 4d777ef5bdc1aa36227abdfb77c3e49e7b9c892d16e1b6bda41c393504828be4 |

- 官方源目录只读前后逐文件大小/mtime/SHA-256 完全一致：True（前后共 9 个常规文件）
- 实际转换器：src/gemma_vision_converter.{h,cpp} + src/mlprogram_writer.{h,cpp}；不调用 Python/coremltools/protobuf 库
- 转换张量统计：tensors=210，elements=152029184，max_abs=85.5，overflow=0，nonfinite=0
- 生成包文件（cold）：[{"path": "EmbeddingGemma2Vision.mlpackage/Manifest.json", "bytes": 617, "sha256": "d1e7de8b974456250e398a86cdb62b9c2bfc6fd41bc63da63c311a3a386d1dc3"}, {"path": "EmbeddingGemma2Vision.mlpackage/Data/com.apple.CoreML/model.mlmodel", "bytes": 629135, "sha256": "6481b8ca10f9191e439239705dd8c6a1554c14d0091cd48aa1da87dedf3ecff8"}, {"path": "EmbeddingGemma2Vision.mlpackage/Data/com.apple.CoreML/weights/weight.bin", "bytes": 304078272, "sha256": "cd41dd7b76e91cec4a0bb8fefbfdac99fd4af42180bd77de43c969fe793eef3e"}, {"path": "position_embeddings.f16", "bytes": 3145728, "sha256": "17de9480acc23638c0634a97ed89e51ed664433256d7d6f109587dcd91c79124"}]
- 视觉位置表：position_embeddings.f16，bytes=3145728，sha256=17de9480acc23638c0634a97ed89e51ed664433256d7d6f109587dcd91c79124

## 2. 冷启动首次图片请求（vision_280 转换/编译/加载）

- 启动：ready_ms=28116.500，健康接口先 503 loading 后 200；启动日志 /props modalities=['text', 'image', 'video', 'audio']
- 启动时视觉塔状态：{"available": true, "loaded": false, "state": "unloaded"}
- 请求：POST /v1/embeddings input={"input": {"image": "/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t45a-gemma-vision-auto-convert/tools/gemma_vision_reference/images/vision_gradient_96x96.png"}}；HTTP=200，延迟=63553.347 ms
- 预期：首次媒体请求触发原生转换一次（conversion_decision=generated, conversion_calls=1）并编译一次（cache_decision=miss, compile_calls=1, action=compile），输出余弦 ≥0.999
- 实际：ghost-ane-embed: gemma vision tower ready: state=lazy-loaded function=vision_280 profile=fp16 compute_units=cpuAndNeuralEngine cache_decision=miss cache_action=compile key=f0e38578f14a42c32cb90c3508925bc5d5ece5faac03d90426d1a1cf80549eda manifest=/Volumes/外挂/cache/t45a-evidence-work/cache-t45a-20261219T003816Z/coreml/f0e38578f14a42c32cb90c3508925bc5d5ece5faac03d90426d1a1cf80549eda/manifest.json artifact=/Volumes/外挂/cache/t45a-evidence-work/cache-t45a-20261219T003816Z/coreml/f0e38578f14a42c32cb90c3508925bc5d5ece5faac03d90426d1a1cf80549eda/EmbeddingGemma2Text.mlmodelc validate_ms=0.025 compile_ms=515.315 load_ms=18855.522 total_ms=40989.538 compile_calls=1 conversion_decision=generated conversion_calls=1 conversion_ms=1800.826 reason="cache manifest missing: no cache entry at '/Volumes/外挂/cache/t45a-evidence-work/cache-t45a-20261219T003816Z/coreml/f0e38578f14a42c32cb90c3508925bc5d5ece5faac03d90426d1a1cf80549eda'"
- 转换日志：ghost-ane-embed: gemma vision native conversion ready: decision=generated calls=1 raw_source_fingerprint=6a18f9073dc9aa5d1cb4ed57a55d292bb14c252617761bd688b79fd89b680a80 budgets=140,280 functions=2 layers=16 weight_tensors=210 weight_elements=152029184 overflow=0 nonfinite=0 max_abs=85.5 position_table_bytes=3145728 ops=5028 blobs=200 model_bytes=629135 weight_bytes=304078272 conversion_ms=1800.826 package=/Volumes/外挂/cache/t45a-evidence-work/cache-t45a-20261219T003816Z/vision_generated/6a18f9073dc9aa5d1cb4ed57a55d292bb14c252617761bd688b79fd89b680a80/EmbeddingGemma2Vision.mlpackage report=/Volumes/外挂/cache/t45a-evidence-work/cache-t45a-20261219T003816Z/vision_generated/6a18f9073dc9aa5d1cb4ed57a55d292bb14c252617761bd688b79fd89b680a80/conversion_report.json
- 首次图片结果：余弦=0.9999854985978988，max_abs_diff=0.0006979257211727138，L2 范数误差=5.816825909832346e-09，prompt_tokens=260（参考 260），pass=True

## 3. 冷启动首次视频请求（vision_140 编译/加载）

- 请求 input={"input": {"video": "/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t45a-gemma-vision-auto-convert/tools/gemma_video_reference/videos/video_motion_short_160x96.mov"}}；HTTP=200，延迟=29552.829 ms
- 实际：ghost-ane-embed: gemma vision tower ready: state=lazy-loaded function=vision_140 profile=fp16 compute_units=cpuAndNeuralEngine cache_decision=miss cache_action=compile key=465c191e880af5ae4392a3f68667c6461b9bda9d59249911fd690af68a83cfba manifest=/Volumes/外挂/cache/t45a-evidence-work/cache-t45a-20261219T003816Z/coreml/465c191e880af5ae4392a3f68667c6461b9bda9d59249911fd690af68a83cfba/manifest.json artifact=/Volumes/外挂/cache/t45a-evidence-work/cache-t45a-20261219T003816Z/coreml/465c191e880af5ae4392a3f68667c6461b9bda9d59249911fd690af68a83cfba/EmbeddingGemma2Text.mlmodelc validate_ms=0.014 compile_ms=465.164 load_ms=13678.722 total_ms=29113.048 compile_calls=1 conversion_decision=generated conversion_calls=1 conversion_ms=1800.826 reason="cache manifest missing: no cache entry at '/Volumes/外挂/cache/t45a-evidence-work/cache-t45a-20261219T003816Z/coreml/465c191e880af5ae4392a3f68667c6461b9bda9d59249911fd690af68a83cfba'"
- 首次视频结果：余弦=0.9992465664854462，max_abs_diff=0.004576655449748134，L2 范数误差=2.107943597451367e-09，prompt_tokens=276（参考 276），pass=True
- 冷进程中同一生成包的转换总次数：conversion_calls=1（两个函数共用同一多函数包）；vision_280 与 vision_140 各编译一次
- raw 范围说明：raw 官方源沿用 T14/T36 的共享 embed_512 多模态文本桶；官方视频参考中 token_count>512 的用例如下属于更长 raw 文本桶工单范围，本证据以 token_count≤512 的视频用例对照 vision_140 官方参考：[{"id": "video-bucket1024-8f", "token_count": 986, "reason": "token rows exceed the raw-mode shared embed_512 multimodal text bucket; longer raw text buckets are outside T45a vision conversion scope"}, {"id": "video-bucket1280-10f", "token_count": 1232, "reason": "token rows exceed the raw-mode shared embed_512 multimodal text bucket; longer raw text buckets are outside T45a vision conversion scope"}, {"id": "video-window1536-11f", "token_count": 1355, "reason": "token rows exceed the raw-mode shared embed_512 multimodal text bucket; longer raw text buckets are outside T45a vision conversion scope"}, {"id": "video-window2048-15f", "token_count": 1847, "reason": "token rows exceed the raw-mode shared embed_512 multimodal text bucket; longer raw text buckets are outside T45a vision conversion scope"}, {"id": "video-medium-text-explicit", "token_count": 521, "reason": "token rows exceed the raw-mode shared embed_512 multimodal text bucket; longer raw text buckets are outside T45a vision conversion scope"}, {"id": "video-long-uniform-overflow", "token_count": 3938, "reason": "token rows exceed the raw-mode shared embed_512 multimodal text bucket; longer raw text buckets are outside T45a vision conversion scope"}]

## 4. 官方参考逐项对照（真实进程）

| 用例 | 模态/维度 | 输入 | 预期 | 实际 | 判定 |
| --- | --- | --- | --- | --- | --- |
| image-png-gradient-only | image/768 | image=vision_gradient_96x96.png text=None | HTTP 200；768d；有限；L2；cos≥0.999；tokens=260 | HTTP 200；768d；norm_err=5.816825909832346e-09；cos=0.9999854985978988；tokens=260 | PASS |
| image-jpeg-landscape-only | image/768 | image=vision_landscape_320x180.jpg text=None | HTTP 200；768d；有限；L2；cos≥0.999；tokens=268 | HTTP 200；768d；norm_err=1.2003453786491036e-09；cos=0.9999043431890924；tokens=268 | PASS |
| image-webp-shapes-only | image/768 | image=vision_shapes_160x120.webp text=None | HTTP 200；768d；有限；L2；cos≥0.999；tokens=270 | HTTP 200；768d；norm_err=3.404245996208033e-09；cos=0.9999884524832219；tokens=270 | PASS |
| image-text-png-circle | image/768 | image=vision_gradient_96x96.png text='a yellow circle and a blue rectangle' | HTTP 200；768d；有限；L2；cos≥0.999；tokens=268 | HTTP 200；768d；norm_err=1.5468214487057708e-09；cos=0.9999890884393527；tokens=268 | PASS |
| image-text-jpeg-landscape | image/768 | image=vision_landscape_320x180.jpg text='snowy mountains under a bright sun in a blue sky' | HTTP 200；768d；有限；L2；cos≥0.999；tokens=280 | HTTP 200；768d；norm_err=2.6276252285128976e-09；cos=0.9999029937730581；tokens=280 | PASS |
| image-text-webp-shapes | image/768 | image=vision_shapes_160x120.webp text='a red square, a green circle and a blue triangle' | HTTP 200；768d；有限；L2；cos≥0.999；tokens=282 | HTTP 200；768d；norm_err=1.3855120384320685e-09；cos=0.9999834004640039；tokens=282 | PASS |
| image-text-jpeg-explicit-placeholder | image/768 | image=vision_landscape_320x180.jpg text='waterproof running shoes. <|image|> featuring a breathable mesh upper.' | HTTP 200；768d；有限；L2；cos≥0.999；tokens=280 | HTTP 200；768d；norm_err=3.207814458505709e-09；cos=0.9998600476419518；tokens=280 | PASS |
| image-png-gradient-only | image/128 | image=vision_gradient_96x96.png text=None | HTTP 200；128d；有限；L2；cos≥0.999；tokens=260 | HTTP 200；128d；norm_err=7.241559574211465e-09；cos=0.9999938673954966；tokens=260 | PASS |
| image-png-gradient-only | image/256 | image=vision_gradient_96x96.png text=None | HTTP 200；256d；有限；L2；cos≥0.999；tokens=260 | HTTP 200；256d；norm_err=4.336024872486632e-09；cos=0.9999883864565147；tokens=260 | PASS |
| image-png-gradient-only | image/512 | image=vision_gradient_96x96.png text=None | HTTP 200；512d；有限；L2；cos≥0.999；tokens=260 | HTTP 200；512d；norm_err=4.228796202099261e-09；cos=0.9999859542175282；tokens=260 | PASS |
| video-short-only | video/768 | video=video_motion_short_160x96.mov text=None | HTTP 200；768d；有限；L2；cos≥0.999；tokens=276 | HTTP 200；768d；norm_err=2.107943597451367e-09；cos=0.9992465664854462；tokens=276 | PASS |
| video-short-text-appended | video/768 | video=video_motion_short_160x96.mov text='a moving color test pattern' | HTTP 200；768d；有限；L2；cos≥0.999；tokens=282 | HTTP 200；768d；norm_err=7.184985384434128e-09；cos=0.999522422247163；tokens=282 | PASS |
| video-short-only | video/128 | video=video_motion_short_160x96.mov text=None | HTTP 200；128d；有限；L2；cos≥0.999；tokens=276 | HTTP 200；128d；norm_err=6.000753005608317e-09；cos=0.9995621489202099；tokens=276 | PASS |
| video-short-only | video/256 | video=video_motion_short_160x96.mov text=None | HTTP 200；256d；有限；L2；cos≥0.999；tokens=276 | HTTP 200；256d；norm_err=3.1543605505390815e-09；cos=0.9993831213660901；tokens=276 | PASS |
| video-short-only | video/512 | video=video_motion_short_160x96.mov text=None | HTTP 200；512d；有限；L2；cos≥0.999；tokens=276 | HTTP 200；512d；norm_err=6.630548110564405e-09；cos=0.9992893151806628；tokens=276 | PASS |

## 5. 热启动缓存命中（compile_calls=0）

- 同缓存重启：ready_ms=24864.980；启动时视觉塔状态：{"available": true, "loaded": false, "state": "unloaded"}
- 首次图片：ghost-ane-embed: gemma vision tower ready: state=lazy-loaded function=vision_280 profile=fp16 compute_units=cpuAndNeuralEngine cache_decision=hit cache_action=load key=f0e38578f14a42c32cb90c3508925bc5d5ece5faac03d90426d1a1cf80549eda manifest=/Volumes/外挂/cache/t45a-evidence-work/cache-t45a-20261219T003816Z/coreml/f0e38578f14a42c32cb90c3508925bc5d5ece5faac03d90426d1a1cf80549eda/manifest.json artifact=/Volumes/外挂/cache/t45a-evidence-work/cache-t45a-20261219T003816Z/coreml/f0e38578f14a42c32cb90c3508925bc5d5ece5faac03d90426d1a1cf80549eda/EmbeddingGemma2Text.mlmodelc validate_ms=142.933 compile_ms=0.000 load_ms=18075.091 total_ms=38575.161 compile_calls=0 conversion_decision=cache-hit conversion_calls=0 conversion_ms=0.000 reason="manifest and artifact checksums verified (4 compiled files, 0 generated assets)"
- 图片转换缓存日志：["ghost-ane-embed: gemma vision native conversion: decision=cache-hit calls=0 raw_source_fingerprint=6a18f9073dc9aa5d1cb4ed57a55d292bb14c252617761bd688b79fd89b680a80 package=/Volumes/外挂/cache/t45a-evidence-work/cache-t45a-20261219T003816Z/vision_generated/6a18f9073dc9aa5d1cb4ed57a55d292bb14c252617761bd688b79fd89b680a80/EmbeddingGemma2Vision.mlpackage report=/Volumes/外挂/cache/t45a-evidence-work/cache-t45a-20261219T003816Z/vision_generated/6a18f9073dc9aa5d1cb4ed57a55d292bb14c252617761bd688b79fd89b680a80/conversion_report.json"]
- 首次视频：ghost-ane-embed: gemma vision tower ready: state=lazy-loaded function=vision_140 profile=fp16 compute_units=cpuAndNeuralEngine cache_decision=hit cache_action=load key=465c191e880af5ae4392a3f68667c6461b9bda9d59249911fd690af68a83cfba manifest=/Volumes/外挂/cache/t45a-evidence-work/cache-t45a-20261219T003816Z/coreml/465c191e880af5ae4392a3f68667c6461b9bda9d59249911fd690af68a83cfba/manifest.json artifact=/Volumes/外挂/cache/t45a-evidence-work/cache-t45a-20261219T003816Z/coreml/465c191e880af5ae4392a3f68667c6461b9bda9d59249911fd690af68a83cfba/EmbeddingGemma2Text.mlmodelc validate_ms=154.974 compile_ms=0.000 load_ms=13655.958 total_ms=28940.931 compile_calls=0 conversion_decision=cache-hit conversion_calls=0 conversion_ms=0.000 reason="manifest and artifact checksums verified (4 compiled files, 0 generated assets)"
- 热进程无原生转换请求日志：True；两次 ready 的 compile_calls 均为 0
- 冷/热对官方参考余弦分别一致：图片 cold=0.9999854985978988 warm=0.9999854985978988；视频 cold=0.9992465664854462 warm=0.9992465664854462（热缓存重试阶段仅重存余弦统计，未重存逐值向量差异）

## 6. 修改视觉源后失效重转

- 源变更：在只读官方目录的 CoW 克隆副本中翻转 vision_tower.patch_embedder.input_proj.weight 首个 BF16 元素低位（偏移 1456278360）；model.safetensors SHA-256 197a32965d4b1105faf060417baa899e193fb73cd401f42ec9295234d5553d79 → 4a1aedfe081297f09bbba38070d5cbbfc81ce98c8a0c9df2bf9f714a7ee146c8
- 使用同一缓存根启动真实进程并发送首次图片请求；输入={"input": {"image": "/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t45a-gemma-vision-auto-convert/tools/gemma_vision_reference/images/vision_gradient_96x96.png"}}
- 新源指纹 raw_source_fingerprint=139e00942a135d0fb02747cd6b2b4db924e860b2c6925074289402e8076eb015（旧=6a18f9073dc9aa5d1cb4ed57a55d292bb14c252617761bd688b79fd89b680a80，不同=True）
- 实际：ghost-ane-embed: gemma vision tower ready: state=lazy-loaded function=vision_280 profile=fp16 compute_units=cpuAndNeuralEngine cache_decision=miss cache_action=compile key=abeea919557f5b937d2c7a929067a3007140b55ba34aab391a1ebb5cb2c6b59a manifest=/Volumes/外挂/cache/t45a-evidence-work/cache-t45a-20261219T003816Z/coreml/abeea919557f5b937d2c7a929067a3007140b55ba34aab391a1ebb5cb2c6b59a/manifest.json artifact=/Volumes/外挂/cache/t45a-evidence-work/cache-t45a-20261219T003816Z/coreml/abeea919557f5b937d2c7a929067a3007140b55ba34aab391a1ebb5cb2c6b59a/EmbeddingGemma2Text.mlmodelc validate_ms=0.012 compile_ms=527.957 load_ms=18384.095 total_ms=40773.448 compile_calls=1 conversion_decision=generated conversion_calls=1 conversion_ms=1749.578 reason="cache manifest missing: no cache entry at '/Volumes/外挂/cache/t45a-evidence-work/cache-t45a-20261219T003816Z/coreml/abeea919557f5b937d2c7a929067a3007140b55ba34aab391a1ebb5cb2c6b59a'"
- 转换日志：ghost-ane-embed: gemma vision native conversion ready: decision=generated calls=1 raw_source_fingerprint=139e00942a135d0fb02747cd6b2b4db924e860b2c6925074289402e8076eb015 budgets=140,280 functions=2 layers=16 weight_tensors=210 weight_elements=152029184 overflow=0 nonfinite=0 max_abs=85.5 position_table_bytes=3145728 ops=5028 blobs=200 model_bytes=629135 weight_bytes=304078272 conversion_ms=1749.578 package=/Volumes/外挂/cache/t45a-evidence-work/cache-t45a-20261219T003816Z/vision_generated/139e00942a135d0fb02747cd6b2b4db924e860b2c6925074289402e8076eb015/EmbeddingGemma2Vision.mlpackage report=/Volumes/外挂/cache/t45a-evidence-work/cache-t45a-20261219T003816Z/vision_generated/139e00942a135d0fb02747cd6b2b4db924e860b2c6925074289402e8076eb015/conversion_report.json
- 预期：conversion_decision=generated, conversion_calls=1；cache_decision=miss, compile_calls=1；新生成包 weight.bin SHA-256 与旧不同、旧缓存条目未被改动
- 实际：新 weight.bin SHA-256=0c151c7b1c765c988b3b17156f0a142d7253eaaa2044e5db58ad81afc0dfdc1a（旧=cd41dd7b76e91cec4a0bb8fefbfdac99fd4af42180bd77de43c969fe793eef3e，不同=True），model.mlmodel SHA-256=6481b8ca10f9191e439239705dd8c6a1554c14d0091cd48aa1da87dedf3ecff8；旧生成条目仍存在=True，旧报告未变=True；新生成包目录存在=True；新图片 pass=True

## 7. 缺视觉权重纯文本目录：诚实 unavailable 与 501

- 输入：仅含 config.json（移除 vision_config）、model.safetensors、tokenizer.json 的官方 CoW 克隆纯文本目录 /Volumes/外挂/cache/t45a-evidence-work/source-text-only-20261219T003816Z；独立缓存 /Volumes/外挂/cache/t45a-evidence-work/cache-t45a-textonly-20261219T003816Z；ready_ms=26639.992
- 预期：启动只声明 modalities=[text]；vision tower state=unavailable source=unavailable 且 detail 说明无可转换视觉权重；图片/视频请求 HTTP 501 明确诊断、不崩溃；文本请求继续 200
- 实际启动视觉日志：ghost-ane-embed: gemma vision tower: state=unavailable available=no source=unavailable reason="no EmbeddingGemma2Vision.mlpackage or position_embeddings.f16 in model directory and no convertible vision weights (invalid EmbeddingGemma 2 vision safetensors source: config.json has no vision_config: source is text-only and has no convertible vision weights)" modalities=[text] (text-only serving remains available; image requests are rejected with an explicit 501 diagnostic)
- /props：modalities=['text']；modality_towers={"text": {"available": true, "loaded": true, "state": "loaded"}, "vision": {"available": false, "loaded": false, "state": "unavailable"}, "audio": {"available": false, "loaded": false, "state": "unavailable"}}
- image_501：HTTP 501，body={"error": "image input is not available: this model instance has no vision resources (EmbeddingGemma2Vision.mlpackage and position_embeddings.f16). Start with -m <model-dir> containing the vision pack or pass -mm/--mmproj <path>; text-only requests remain fully available"}
- video_501：HTTP 501，body={"error": "video input is not available: this model instance has no vision resources (EmbeddingGemma2Vision.mlpackage with vision_140 and position_embeddings.f16). Start with -m <model-dir> containing the vision pack or pass -mm/--mmproj <path>; text-only requests remain fully available"}
- text_200：HTTP 200，body={"model": "embeddinggemma-2", "dimensions": 768, "normalization": "l2", "requested_quant": "original", "source_dtype": "bf16-safetensors", "effective_profile": "fp16", "profile": "fp16", "weight_conversion": "bf16-safetensors-to-coreml-fp16-no-lower-bit-requant", "index_signature": "37f775a4e983c437af2bc823b5d4d5c69398f76ae2670669aaf8f0da6075d5c9", "function": "embed_64", "bucket_tokens": 64, "tru
- image_after_text_501：HTTP 501，body={"error": "image input is not available: this model instance has no vision resources (EmbeddingGemma2Vision.mlpackage and position_embeddings.f16). Start with -m <model-dir> containing the vision pack or pass -mm/--mmproj <path>; text-only requests remain fully available"}

## 8. 纯单元测试与静态验证

- gemma_vision_converter_tests：30 checks / 0 failures；覆盖文本-only 与缺张量/尺寸拒绝、210 权重/213 blobs 合成 MIL 构建、双函数体逐函数 const 发射、确定性 digest、缓存键隔离（vision_280/140、requested_quant、model_name）及 raw 源指纹稳定/变更/恢复。
- 定向 CTest：gemma_vision、gemma_video、gemma_converter、gemma_cache、gemma_vision_converter 5/5 通过。
- 运行时零 Python：本采集脚本仅标准库驱动外部 CLI/HTTP，不参与引擎进程。

## 9. 判定

- 总体：PASS
- 汇总：{"cold_ok": true, "warm_ok": true, "mutated_ok": true, "textonly_ok": true, "source_read_only_ok": true, "all_passed": true, "cosine_min": 0.9992465664854462, "vision_280_cold_compile_calls": "1", "vision_140_cold_compile_calls": "1", "vision_280_warm_compile_calls": "0", "vision_140_warm_compile_calls": "0"}
