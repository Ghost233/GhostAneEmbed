# T36 Gemma 首份真实音频塔与编码证据

- 工单：GhostAneEmbed #48 [T36] Gemma 首份真实音频塔与编码（关联 Home Repo #13）
- 分支 / 派单基准：issue/48-t36-gemma-audio-tower / 1e2b11e
- 采集时间：2026-12-19（Asia/Shanghai）
- 主机：arm64 / macOS 27.2.1；ANE 硬件 H11ANEIn，16 核，架构 h17
- 实际产物：EmbeddingGemma2Audio.mlpackage（audio_512 function，FP16 ML Program），由原生 C++ converter 从官方只读 model.safetensors 直接写出；引擎运行时零 Python、零子进程转换。
- 范围说明：本次首份真实音频塔使用静态 audio_512 桶（512 soft tokens = 20.48 s，2048 mel frames，TQ=516、43 个 12-token block）。文本主干沿用既有 512-token multimodal bucket；>512 soft tokens 或总行数超过 512 的音频请求显式拒绝。8192 共享上下文边界尚未在本单实现，属于后续长上下文工单范围，不能把本记录当作 8192 证据。

## 1. 固定源版本、校验值与转换条件

- 官方参考模型：google/embeddinggemma-2 @ f9972ac22e696a105c482202646979e33e4b5a1e（Apache-2.0）
- 源目录：只读 /Volumes/外挂/cache/gemma-official/google-embeddinggemma-2，转换器只读打开，不写入源目录。
- model.safetensors：1,488,915,288 bytes，SHA-256 197a32965d4b1105faf060417baa899e193fb73cd401f42ec9295234d5553d79
- config.json：4,455 bytes，SHA-256 b8f1e9931b57fbc054acdb445c41765d55b0074c58d145fa82839941ad1b5bb3
- tokenizer.json：32,170,510 bytes，SHA-256 4d777ef5bdc1aa36227abdfb77c3e49e7b9c892d16e1b6bda41c393504828be4
- 转换器：src/gemma_audio_converter.cpp（复用 src/mlprogram_writer.cpp 与 SafetensorsFile），无 Python/coremltools/protobuf 库。输入仅官方 BF16 权重张量，写出 FP16 weight blob。
- 实际档位：FP16 ML Program，MLComputeUnitsCPUAndNeuralEngine；目标函数 audio_512，输入 input_features[1,1,2048,128]、conv_mask0[1,1024,1,1]、attention_bias[1,1,43,12,24]，输出 audio_tokens[1,512,512]（FP32）。
- 权重量化条件：248 个 BF16 音频塔/投影张量，293,026,592 元素；BF16→FP32→FP16 IEEE round-to-nearest-even，溢出 0、非有限值 0、最大绝对值 106；无 W8A16/W8A8/W4A16、无二次量化。
- 图结构：16kHz 128-bin log-mel → 两层 Conv2d 3×3 stride2（128/32 通道 + LayerNorm/ReLU + mask）→ input_proj 1024 → 12 层 Gemma4Audio（FFN1 + 局部 chunk attention + LightConv causal depthwise k5 + FFN2 + RMSNorm/clipping linears，逐层独立 relative_k_proj/per_dim_scale）→ output_proj 1536 → embed_audio RMSNorm + projection 512。
- 转换输出（详见 [conversion-report.json](t36-gemma-audio-tower.conversion-report.json)）：3069 MIL ops、277 weight blobs；model.mlmodel 372,673 bytes SHA-256 a9474fc0ee8afe6425e0652a252513ffb3e617de41dcb7ec77c576b01ff0c393；weight.bin 586,417,088 bytes SHA-256 ca72661f4ca0cd7cd6f191e5eeb6b5f9f1ecc1cc07f1380e5f1e40cf65baea2e。
- 重放原生转换：build/gemma_audio_tests convert /Volumes/外挂/cache/gemma-official/google-embeddinggemma-2 /tmp/t36-native512 512（真实退出码 0，约 3 s）。

## 2. 原生离线解码与预处理（运行时零 Python）

- src/audio_decode.mm 使用 AudioToolbox AudioFileOpenWithCallbacks/ExtAudioFileOpenURL + ExtAudioFileRead，客户端格式固定 16 kHz mono float32；支持本地路径（WAV/FLAC/M4A 等 AudioToolbox 支持格式）与内存 base64 data:audio/...;base64,...。仅接受本地路径与音频 data URI，http/https/file 等远程或非本地 scheme 在 HTTP 400 拒绝，绝不发起网络下载。
- 官方预处理参数：16 kHz mono；frame_length=320、hop=160、fft_length=512、mel bins=128、min 0 Hz、max 8000 Hz、HTK mel、norm=None、periodic Hann、semicausal 左补 160 样本、原始波形右补到 128 样本倍数、RFFT 幅度、log(mel + 1e-3)；无 preemphasis、dither=0、input_scale=1.0、无 per_bin_mean/stddev。
- 帧有效 mask 与官方一致：当帧分析窗末端样本为 padding（如 8000-sample chirp 右补至 8064）时，该帧 mel 行清零，audio_soft_tokens 只计有效帧。
- 额外容器/重采样冒烟（真实退出码 0）：/tmp/t36-44k.wav（44.1 kHz 0.5 s tone）经 AudioToolbox 重采样为 16 kHz 生成 50 mel frames；afconvert 生成的 AAC M4A /tmp/t36-test.m4a 同样解码并生成 50 frames。
- 输入有效音频：tone440_0.8s.wav 12800 samples；chirp_0.5s.wav 8000 samples；tone1k_1.6s.wav 25600 samples；speech.wav 42732 samples（macOS say Samantha 合成真实语音，保存为 16 kHz PCM_16 WAV）。fixture SHA-256 见 audio_manifest.json。
- 原生 mel 对官方参考逐值比较（gemma_audio_blackbox_tests，6 个 case）：max_abs 0.000220–0.000564，cosine ≥ 0.999999999，valid_tokens 20/13/40/67/67/67 全匹配。原始证据输出见 [blackbox-tests.txt](t36-gemma-audio-tower.blackbox-tests.txt)。

## 3. 官方 PyTorch FP32 参考与真实服务逐项对照

- 参考采集：tools/gemma_audio_reference/generate_reference.py，外部 gemma-ref-venv + T34 torchvision overlay；加载官方模型为 FP32 on CPU（BF16 checkpoint 权重），经官方 AutoProcessor + AutoModel 生成音频 soft tokens 与最终 L2 768d 向量。运行时服务不调用该 venv。
- 参考文件：tools/gemma_audio_reference/references/google-embeddinggemma-2/audio_cases.json，151,435 bytes，SHA-256 8725b6a03fce3d24bb31c555f19a77a4df94e9a1ac5c829b83880d7b2d2ff89e；6 个用例，官方评测门限 cosine ≥ 0.999。
- 真实服务入口：POST /v1/embeddings；package 模式启动最终二进制于 127.0.0.1:62739，缓存为外部可写 /Volumes/外挂/cache/t36-test-cache，音频塔启动时 lazy-unloaded，首请求才编译/加载（缓存命中 159 ms load，705 ms total；冷编译见 §6）。
- 请求格式：扁平单对象 input.audio=本地路径 或带 text；未显式写 <|audio|> 时服务按官方规则将单个 <|audio|> 追加在文本之后；显式占位符保留原位置。展开为 <|audio> + valid soft tokens + <audio|>，并保留 BOS/EOS。
- 全部 6 条通过（每项含输入、预期、实际；机器可读见 [t36-gemma-audio-tower.json](t36-gemma-audio-tower.json)，终端原始输出见 [http-tests.txt](t36-gemma-audio-tower.http-tests.txt)）：

| 用例 | 输入 | 预期 | 实际 | 判定 |
| --- | --- | --- | --- | --- |
| audio-tone440-only | tone440_0.8s.wav，无 text | 200，768d，L2，tokens 24，cos ≥ 0.999 | 200，768d，norm 1.000000004，cos 0.999952802，prompt_tokens 24 | PASS |
| audio-chirp-only | chirp_0.5s.wav，无 text | 200，768d，L2，tokens 17，cos ≥ 0.999 | 200，768d，norm 1.000000003，cos 0.999969671，prompt_tokens 17 | PASS |
| audio-tone1k-text | tone1k_1.6s.wav + a steady pure tone of one kilohertz | 200，768d，L2，tokens 54，cos ≥ 0.999 | 200，768d，norm 1.000000002，cos 0.999905487，prompt_tokens 54 | PASS |
| audio-speech-only | speech.wav，无 text | 200，768d，L2，tokens 71，cos ≥ 0.999 | 200，768d，norm 0.999999997，cos 0.999984812，prompt_tokens 71 | PASS |
| audio-speech-text | speech.wav + a spoken sentence about a quick brown fox | 200，768d，L2，tokens 80，cos ≥ 0.999 | 200，768d，norm 0.999999996，cos 0.999987544，prompt_tokens 80 | PASS |
| audio-speech-explicit-placeholder | speech.wav + The spoken sentence: <|audio|> is a clear voice sample. | 200，768d，L2，tokens 82，cos ≥ 0.999 | 200，768d，norm 1.000000004，cos 0.999987744，prompt_tokens 82 | PASS |

- 最小余弦 0.999905487 > 0.999；全 6 条输出有限、768 维、L2 范数误差 < 1e-8，prompt_tokens 与官方逐项一致。
- 同音频本地路径与 data URI：两条请求均 HTTP 200，响应体逐字节一致（path-vs-data-uri: byte_identical=True；见 JSON path_data_uri）。
- 记录限制：以上是 warm-loaded 推理；服务冷启动首个音频请求需首次 Core ML 编译，见 §6。延迟样本仅 6 条及接口测试请求，未宣称统计分位或吞吐优化。

## 4. 拒绝行为、恢复与缺塔诚实声明

来自同一真实服务的拒绝/恢复矩阵（详见 [http-tests.txt](t36-gemma-audio-tower.http-tests.txt) 与 JSON rejections/recovery）：

| 用例 | 请求 | 预期 | 实际 | 判定 |
| --- | --- | --- | --- | --- |
| remote-http | input.audio=http://example.com/a.wav | HTTP 400，说明 remote/never downloads | 400 remote audio URL is not supported (HTTP 400): GhostAneEmbed never downloads remote media | PASS |
| remote-https | https URL | HTTP 400 | 400 同上 | PASS |
| missing-local-file | /definitely/missing/audio.wav | HTTP 400 | 400 audio file not found or is not a regular file | PASS |
| corrupt-data-uri | data:audio/wav;base64,bm90IGFuIGF1ZGlv | HTTP 400，不崩溃 | 400 cannot open audio data URI: AudioFileOpenWithCallbacks failed (AudioToolbox OSStatus 1954115647) | PASS |
| audio-and-image | 同时传 audio 与 image | HTTP 400 | 400 simultaneous audio and image inputs are not supported | PASS |
| multiple-audio | audio 为数组 | HTTP 400 | 400 multiple audio inputs are not supported | PASS |
| video-unsupported | video 字段 | HTTP 400 | 400 'video' input is not supported | PASS |
| recovery-after-rejections | 拒绝后再次发有效本地音频 | HTTP 200 且响应与首次逐字节一致 | 200，byte_identical=True | PASS |

缺音频塔实例（文本包模型目录无 EmbeddingGemma2Audio.mlpackage 且无可转换原始源）：见 [missing-tower.txt](t36-gemma-audio-tower.missing-tower.txt) 与 [missing-tower-service.log](t36-gemma-audio-tower.missing-tower-service.log)。
- /health 200；/props modalities=["text"]；/v1/models modalities=["text"]，不虚报 audio。
- 音频请求返回 HTTP 501 明确诊断（无 audio resources，列出 model-dir/-mm/raw 三种补齐方式）；同实例远程音频 URL 仍 HTTP 400；拒绝后纯文本请求 HTTP 200、768d、L2 norm 0.999999995。文本服务持续可用。

## 5. 显式 -mm 音频包与原始 safetensors 自动转换/发现

- 显式 -mm /Volumes/外挂/cache/t36-test-model（模型目录为纯文本包）启动日志 source=explicit package=.../EmbeddingGemma2Audio.mlpackage，/props modalities=["text","audio"]；warm 后音频请求 HTTP 200、768d、L2，响应向量与自动发现实例余弦 1.0。原始日志见 [explicit-mm-service.log](t36-gemma-audio-tower.explicit-mm-service.log)。
- raw 模式：以官方只读 /Volumes/外挂/cache/gemma-official/google-embeddinggemma-2 直接作为 -m，缓存空目录启动。启动原生日志：gemma audio tower ... source=raw-safetensors ... native conversion from read-only official model.safetensors on first audio request。首条音频请求触发：原生文本 embed_64 转换（1,567.800 ms）+ 音频塔原生转换（3,208.664 ms，决策 generated，转换权重溢出/非有限计数均为 0）+ CoreML 编译并缓存，最终 HTTP 200。
- raw 请求实际结果：768d、norm 1.000000003896、对官方参考 cosine 0.999980210、max_abs 0.000807；响应 JSON 见 [raw-response.json](t36-gemma-audio-tower.raw-response.json)，完整服务日志 [raw-service.log](t36-gemma-audio-tower.raw-service.log)，摘要 [raw-mode-evidence.txt](t36-gemma-audio-tower.raw-mode-evidence.txt)，转换报告 [raw-conversion-report.json](t36-gemma-audio-tower.raw-conversion-report.json)。
- raw 模式音频+文本需要 512-token 文本桶；本单将现有原生 T14 converter 参数化为任意桶/槽数/函数名，在首次 multimodal 请求时独立生成并编译 EmbeddingGemma2Text512.mlpackage（function embed_512，16 slots；不假定外部预编译包）。缓存位置为 <cache-dir>/raw_text512/<source_model_sha256>；音频塔缓存为 <cache-dir>/audio_generated/<source_model_sha256>，编译缓存为 <cache-dir>/coreml_audio/<cache_key>。

## 6. 计算计划、设备与运行期 ANE 实证

- 音频塔 compute plan（真实加载日志）：compute plan: function=audio_512 ops=3069; cpu ops=26 weight=0.027487; neural_engine ops=2414 weight=0.972448; unassigned ops=629 weight=0.000000。主干绝大多数算子权重 97.24% 分配给 ANE；CPU/未分配为辅助/编译折算项，不以 compute plan 代替运行期观测。
- 运行期：在真实服务接收多条 speech 音频请求期间抓取 ioreg -l -w0 -r -c H1xANELoadBalancer，命中 ghost-ane-embed PID 5940 3 条 IORegistry 记录，完整快照见 [ane-ioreg-during.txt](t36-gemma-audio-tower.ane-ioreg-during.txt)；H11ANEIn 硬件节点 FirmwareLoaded=Yes、16 cores、h17，见 [ane-ioreg-H11ANEIn.txt](t36-gemma-audio-tower.ane-ioreg-H11ANEIn.txt)。
- 准备/缓存时间（真实日志）：冷编译 miss compile_ms=864.198 load_ms=13205.704 total_ms=33497.776 compile_calls=1（raw service 日志）；热缓存 hit compile_ms=0.000 load_ms=159.411 total_ms=705.266 compile_calls=0（package service 日志）。首条 warm 请求端到端之前 coremltools 原型预测约 10-20ms/次；真实 HTTP loaded 后各音频参考请求耗时记录于证据 JSON latency_ms（约 80-200ms 级，未做分位/批量吞吐优化宣称）。
- 完整真实服务启动/懒加载日志：[service.log](t36-gemma-audio-tower.service.log)；热重启日志 [service-restart.log](t36-gemma-audio-tower.service-restart.log)；冷编译日志 [raw-service.log](t36-gemma-audio-tower.raw-service.log)。

## 7. 代码边界与验证命令

新增：src/audio_decode.{h,mm}、src/gemma_audio.{h,mm}、src/gemma_audio_converter.{h,cpp}、tests/gemma_audio_tests.cpp、tests/gemma_audio_blackbox_tests.cpp、tools/gemma_audio_reference/。最小改动：src/embedding_http.{h,cpp}（扁平 audio 解析/校验）、src/gemma_embedding.{h,mm}（资源声明、音频分支、raw 文本桶懒生成）、src/gemma_safetensors_converter.{h,cpp}（参数化 text bucket 供 raw 模式复用）、src/main.cpp（诊断日志）、CMakeLists.txt、tests/gemma_vision_tests.cpp（旧的单音频必拒绝断言更新为多音频拒绝，保留 T34 语义）。未改动 WeMM/GGUF 源文件或主 checkout。

验证命令（全部真实退出码 0；原始输出见 [ctest.txt](t36-gemma-audio-tower.ctest.txt)、[blackbox-tests.txt](t36-gemma-audio-tower.blackbox-tests.txt)、[converter-repro.txt](t36-gemma-audio-tower.converter-repro.txt)：
- ctest --test-dir build -R '^(gemma_audio|gemma_audio_blackbox|embedding_http|gemma_converter|gemma_cache|gemma_vision|model_metadata)$' --output-on-failure
- build/gemma_audio_tests convert /path/to/official-embeddinggemma-2 /tmp/out 512
- HOME=/tmp/home CFFIXED_USER_HOME=/tmp/home TMPDIR=/tmp build/ghost-ane-embed -m /path/to/model-dir --host 127.0.0.1 --port 62739 --cache-dir /path/to/writable/cache
- python3 tools/gemma_audio_reference/collect_evidence.py --base-url http://127.0.0.1:62739 --out-json docs/evidence/t36-gemma-audio-tower.json

参考重生成（仅外部验收 Python venv + torchvision overlay）：PYTHONPATH=<torchvision-overlay> <gemma-ref-venv>/bin/python tools/gemma_audio_reference/generate_reference.py --model-dir <readonly-official> --processor-dir <readonly-processor-configs> --out-dir tools/gemma_audio_reference/references/google-embeddinggemma-2。

补充说明：本机测试用模型目录与缓存 fixture 位于仓库外 /Volumes/外挂/cache/t36-* 与 /tmp/t36-*，不入库；正式包模式复用本机只读参考包中的文本主干（embeddings.bf16/tokenizer/Text.mlpackage）作已确认的 Gemma 文本编码器，而音频塔 EmbeddingGemma2Audio.mlpackage 完全由本单原生 converter 从官方只读权重生成，未使用模拟塔、假向量或外部现成音频塔。raw 模式证据证明从官方 safetensors 全链路自动转换（文本/音频）不依赖该预构建包。最终复验：原生 converter 重生成 512 包，model_mlmodel_sha256 与 weight_bin_sha256 与本证据 §1 及转换报告完全一致。
