# T40 WeMM-Embedding-Omni-0.9B 视觉与图文联合服务证据

- 工单：GhostAneEmbed #53 [T40] Omni 0.9B 视觉（父项 Home Repo #13；对应用户故事 4、9）
- 分支 / 派单基准：issue/53-t40-wemm-vision / 1e2b11ea9c07352e4fd7e5ef369613ecd14ba34370fcf5427edbd04bff190be8
- 采集时间（UTC）：2026-12-18T20:27:31.410525+00:00；主机：macOS-27.2.1-arm64-arm-64bit / arm64（Apple M5 Pro 18 核）
- 最终原生二进制 SHA-256：83a050ebe7cbee0f360a9201ac46d294f748a4f89826d998a88eb77a8a2a05a9（与采集后 build/ghost-ane-embed 实测一致）
- 原生 C++20 / Objective-C++ 引擎；运行时零 Python 依赖；Python 仅用于外部官方参考采集、证据采集和独立向量复核。

## 输入版本、配置与实际档位

- 官方参考模型：tencent/WeMM-Embedding-Omni-0.9B（本地只读副本 /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official，全程未写入）
- 官方参考实现：WeMMEmbeddingOmniProcessor（transformers 5.11.0，torch 2.14.1），PyTorch float32 / cpu；外部验收 venv 采集。
- 参考采集器：tools/wemm_vision_reference/generate_reference.py；图像夹具：tools/wemm_vision_reference/make_images.py；参考目录 tools/wemm_vision_reference/references/WeMM-Embedding-Omni-0.9B-vision/。
- 参考 manifest SHA-256：dd91e76a80fc8c7e9a6e8f97b5cc478de339f884973a962cc6e968966b195a1e；参考用例 5 个。
- 官方源文件（只读，SHA-256 与字节数）：
  - config.json: 6280 bytes, sha256=10311c0ed6d37e1f48528f5b16bcf23166bd9b26bbb0c1797747948bdf696939
  - model.safetensors: 1921263018 bytes, sha256=31da1f3998c44fb90a5bcd4ae3be6c99ccfbaa96f36fb33f928cc52b91d93e34
  - tokenizer.json: 19990378 bytes, sha256=40e444c744512f423da4c8443c47c21e22ff76056ba4e9796a81c04c13a9daf0
  - tokenizer_config.json: 1129 bytes, sha256=1fc5c245a8105b366e6bb103d448e462fda0e1177405f02678aa0c7b3f1dbeb3
  - preprocessor_config.json: 390 bytes, sha256=27225450ac9c6529872ee1924fcb0962ff5634834f817040f444118116f4e516
  - processor_config.json: 151 bytes, sha256=d02a1468d5431efc819c7a081e1ba912eecb0edcf4d2de8897c0e79aae59b135
  - processing_wemm_embedding.py: 137348 bytes, sha256=974566a2ea2857004062d5070d0d7f8be96d01e54dd9f9f9e343a61e49368591
  - modeling_qwen3_5.py: 102901 bytes, sha256=16f68fbccbd5f81fdddf6a2f3f2d4ac5697d2a53fb3d734e1f0c999793ea8e4f
  - embedding_output.py: 7360 bytes, sha256=a5378a7385ac9229ed9253fd53a8a5d70ed21720c9ab5e7fcf212461842e4b5c
- 引擎实际档位：文本主干 24 层（18 层 GDN linear_attention + 6 层 full_attention）全部线性投影与 MLP 运行在真实私有 ANE（FP16 weight profile `ane-fp16`，64-token 固定空间桶，96 个常驻 kernel）；GDN 递推/因果卷积历史、注意力 softmax/门控、RoPE、RMSNorm、残差、池化在 CPU FP32 辅助。响应 `effective_profile=ane-fp16+cpu-fp32`、`requested_quant=original`、`source_dtype=bf16-safetensors`、`normalization=bf16_prefix`。
- 图像视觉塔与投影实际执行设备：**CPU FP32**（Accelerate cblas_sgemm + 标量 FP32 数学）。12 个 ViT block、Conv3d 3D patch embedding（k=[2,16,16]）、48x48 可学习位置表双线性插值、2-D 旋转、LayerNorm、tanh-GELU、spatial merger（逐 patch LayerNorm(768)→2x2 拼接 3072→fc1 3072→erf-GELU→fc2 1024）全部在 CPU 执行；从不虚报视觉塔为 ANE/GPU。权重 153 个张量从只读 BF16 safetensors 无损升位为 FP32，共 402,371,584 bytes。
- 图像解码：复用 src/image_decode.mm（ImageIO/CoreGraphics，PNG/JPEG/WebP，本地路径与 data:image/...;base64；零网络下载）。模板与分词：原生 WeMM 模板与 tokenizer，无 Python。
- 请求格式：POST /v1/embeddings，扁平单图 `{"input":{"image": ...}}` 或图文联合 `{"input":{"image":..., "text":"..."}}` / 有序扁平对象数组 `input:[{image},{text},...]`；文本含一个 `<|image|>` 占位符时保持其位置，否则追加在文本之后；占位符映射为原生 `<|vision_start|><|image_pad|>*N<|vision_end|>`（N=(grid_h/2)*(grid_w/2)），用户回合末位追加 `<embedding>` 248077。
- /props 与 /v1/models 声明 `modalities=["text","image"]`（仅当只读 safetensors 含视觉权重时）；重复 GET 逐字节一致。

## 汇总

- 逐项正例：5 个用例 × 本地路径/data URI = 10 条 HTTP 200；全部有限值、1024 维、范数≈1、相对官方 PyTorch FP32 余弦 ≥ 0.999、本地路径与 data URI 响应逐字节一致。
- 最小最终余弦：0.999402858（image-wide-text-appended）；最大绝对差：0.00390625005
- 协议拒绝：8 项全部 HTTP 400 且诊断命中预期；拒绝后有效首图请求 HTTP 200 且响应与最初首图响应逐字节一致；纯文本请求在图片请求前后逐字节一致。
- 冷缓存启动到 /health 200：13984.5 ms（加载期 503 采样 481 次；加载期向量请求返回 503 loading）。
- 热缓存启动到 /health 200：94846.5 ms；prepared cache_hit=true；首图响应与冷启动逐字节一致。该次热启动期间共享主机上有其他 worktree 的 ANE 作业并发占用（见下方编译耗时），故热就绪墙钟只作原始观测，不作优化收益宣称。
- 延迟样本（每例 11 次真实 HTTP，客户端墙钟）：中/小图 p50 435.1–1087.5 ms，大图 p50 3285.0 ms。

## 1. 单图 / 图文联合 / 不同分辨率逐项结果

官方参考由外部 PyTorch FP32 对官方处理器产出的 input_ids/position_ids/pixel_values 前向得到；引擎为真实 native 进程 `/v1/embeddings` 响应。余弦和范数由 tools/wemm_vision_reference/compare_vectors.py 用 numpy 独立复核。

| 用例 | 输入图 | 模式/原生模板文本位置 | 原始→缩放尺寸 | grid(t,h,w) | patches → image tokens | 总 tokens/usage | 官方余弦 | L2 范数 | max abs | 本地路径=data URI | 判定 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| image-square-only | square_gradient_96x96.png | image-only; canonical='<\|image\|>' | 96x96→256x256 | 1x16x16 | 256 → 64 | 70/70 | 0.999951209 | 1.00025049 | 0.001038 | 是 | PASS |
| image-wide-text-appended | wide_landscape_640x240.jpg | joint-text-then-image; canonical='a wide mountain lake at sunrise with warm orange sky <\|image\|>' | 640x240→640x256 | 1x16x40 | 640 → 160 | 177/177 | 0.999402858 | 0.99977488 | 0.003906 | 是 | PASS |
| image-portrait-array-first | portrait_shapes_180x480.webp | joint-image-then-text; canonical='<\|image\|> a tall portrait of geometric shapes' | 180x480→192x480 | 1x30x12 | 360 → 90 | 102/102 | 0.999919865 | 1.00020756 | 0.001465 | 是 | PASS |
| image-asymmetric-explicit-middle | asymmetric_333x197.webp | joint-explicit-middle; canonical='left side <\|image\|> right side' | 333x197→352x224 | 1x14x22 | 308 → 77 | 88/88 | 0.999806690 | 1.00017238 | 0.002197 | 是 | PASS |
| image-large-text-appended | large_wide_1024x448.png | joint-text-then-image; canonical='a large synthetic scene with a blue circle and yellow stripes <\|image\|>' | 1024x448→1024x448 | 1x28x64 | 1792 → 448 | 466/466 | 0.999810580 | 1.00034460 | 0.002686 | 是 | PASS |

模板/位置/视觉段分段验证（wemm_vision_blackbox_tests，全部原生 C++，无 Python）：

| 用例 | 官方 input_ids 逐 token 相等 | 末尾 <embedding> | T/H/W 位置 ids 相等（[3,1,L]） | pixel_values 最大绝对差 / 不同元素数 | 图像投影逐 token 最小余弦 / 平铺余弦 |
| --- | --- | --- | --- | --- | --- |
| image-square-only | 是（70 tokens, trailing <embedding>=248077） | 248077 | 是 | 0.000000 / 0 | 1.000000 / 1.000000 |
| image-wide-text-appended | 是（177 tokens, trailing <embedding>=248077） | 248077 | 是 | 0.023529 / 41506 | 0.687971 / 0.995890 |
| image-portrait-array-first | 是（102 tokens, trailing <embedding>=248077） | 248077 | 是 | 0.000000 / 0 | 1.000000 / 1.000000 |
| image-asymmetric-explicit-middle | 是（88 tokens, trailing <embedding>=248077） | 248077 | 是 | 0.000000 / 0 | 1.000000 / 1.000000 |
| image-large-text-appended | 是（466 tokens, trailing <embedding>=248077） | 248077 | 是 | 0.000000 / 0 | 1.000000 / 1.000000 |

说明：PNG/WebP 无损夹具在 Apple ImageIO 与 Pillow 解码逐像素一致，Pillow 定点 uint8 bicubic 预处理输出与官方 pixel_values **逐元素完全相等**，视觉塔+投影对官方 FP32 逐 token 余弦为 1.000000。JPEG 时 Apple ImageIO 与 libjpeg/Pillow 在 IDCT/色度取整上有 1–3 个 uint8 级差（广泛像素子集），WeMM 视觉塔对单 token 扰动较敏感，所以 JPEG 中间投影的逐 token 最小值会下降（该平滑高质量 4:4:4 夹具为 0.687971、平铺余弦 0.995890）；最终图文联合嵌入仍为 0.999403 ≥ 0.999。T40 验收以真实服务最终嵌入为准，JPEG 解码差异与中间投影敏感度在此如实披露，不用它冒充无损格式结果。

## 2. 拒绝行为与恢复

| 用例 | 请求 | 预期 | 实际 HTTP 与错误体 | 判定 |
| --- | --- | --- | --- | --- |
| remote-http | `{"input": {"image": "http://example.com/cat.png"}}` | 400 且含 remote, never downloads | 400, `{"error":"remote image URL is not supported (HTTP 400): GhostAneEmbed never downloads remote media; provide a local image file path or data:image/...;base64,... URI"}` | PASS |
| remote-https | `{"input": {"image": "https://example.com/cat.png"}}` | 400 且含 remote, never downloads | 400, `{"error":"remote image URL is not supported (HTTP 400): GhostAneEmbed never downloads remote media; provide a local image file path or data:image/...;base64,... URI"}` | PASS |
| missing-local-file | `{"input": {"image": "/definitely/missing/t40-image.png"}}` | 400 且含 not found | 400, `{"error":"image input rejected: image file not found or is not a regular file: '/definitely/missing/t40-image.png'"}` | PASS |
| corrupt-local-file | `{"input": {"image": "/Volumes/外挂/cache/ghostane-t40-evidence-work/corrupt_image.png"}}` | 400 且含 image input rejected, could not decode | 400, `{"error":"image input rejected: image file '/Volumes/外挂/cache/ghostane-t40-evidence-work/corrupt_image.png': ImageIO could not decode the image (unsupported or corrupt media)"}` | PASS |
| corrupt-data-uri | `{"input": {"image": "data:image/png;base64,bm90IGFuIGltYWdl"}}` | 400 且含 image input rejected, could not decode | 400, `{"error":"image input rejected: image data URI: ImageIO could not decode the image (unsupported or corrupt media)"}` | PASS |
| unsupported-uri-scheme | `{"input": {"image": "file:///tmp/t40.png"}}` | 400 且含 scheme | 400, `{"error":"unsupported image URI scheme: only local file paths and data:image/...;base64,... data URIs are supported (HTTP 400)"}` | PASS |
| multiple-images | `{"input": {"image": ["tools/wemm_vision_reference/images/square_gradient_96x96.png", "tools/wemm_vision_reference/images/square_gradient_96x96.png"]}}` | 400 且含 multiple images | 400, `{"error":"multiple images are not supported in this build; 'image' must be a single local path or data:image/...;base64,... URI string"}` | PASS |
| audio-unsupported | `{"input": {"audio": "/tmp/a.wav"}}` | 400 且含 audio | 400, `{"error":"'audio' input is not supported in this build; only text and one image are supported"}` | PASS |

- 所有拒绝后恢复：有效首图（square_gradient_96x96.png，本地路径）再次返回 HTTP 200，响应与冷启动最初首图响应逐字节一致：True。
- 纯文本请求前后：status 200，响应 SHA-256 `cf890d51c0dc571db26a6978928b3c52434c774ab647f331bcd950de684d1308`，始终逐字节一致：True。
- 远程 http/https URL 在进入后端前由共用 HTTP 层以 400 拒绝；image_decode 只读本地文件或内存 data URI，不发起网络下载。

## 3. 启动、准备时间、缓存、峰值内存与延迟

| 指标 | 冷启动（新缓存目录，miss_prepared） | 热启动（同缓存目录，hit） |
| --- | --- | --- |
| 进程启动→/health 200 | 13984.5 ms | 94846.5 ms（共享主机并发 ANE 竞争，见下） |
| 加载期 503 loading 采样次数 | 481 | 3265 |
| total_prepare_ms（含分词器） | 13947.9 | 94811.0 |
| tokenizer_load_ms | 210.2 | 201.1 |
| weight_prepare_ms（源读取/融合/编码/staging 余量） | 1794.3 | 2710.5 |
| weights_hash_ms（完整 1.9 GB SHA-256） | 966.5 | 0.0 |
| cache_read_ms / cache_write_ms | 0.0 / 377.8 | 232.0 / 0.0 |
| ane_compile_ms（96 kernel 累计） | 9929.3 | 90841.9 |
| ane_load_ms（96 kernel 累计） | 588.9 | 740.7 |
| 文本主干准备完成时进程峰值 RSS | 1896.5 MB | 685.8 MB |
| cache_hit / cache_status | false / miss_prepared | true / hit |
| 视觉塔 CPU FP32 权重加载 load_ms；峰值 RSS | 51.4 ms；1896.5 MB | 见 service-warm.log（同一 153 张量/402MB） |
| 首个图片请求客户端墙钟 | 见上表 | 526.5 ms，响应逐字节一致=True |

- 准备缓存键：`99ab552ea6a0f3ba45c39ff398c2f542e534c666be3913364b647da2a6461c03`（源模型 SHA-256 `31da1f3998c44fb90a5bcd4ae3be6c99ccfbaa96f36fb33f928cc52b91d93e34`）；96 个 FP16 prepared blob 写入外部缓存目录 `/Volumes/外挂/cache/ghostane-t40-evidence-work/cache-20261218T202731Z`（不属于仓库/源模型目录）。热启动 `weights_hash_ms=0.0`、`cache_read_ms=232.0` 且 `cache_hit=true`，证明复用 prepared 权重；私有 ANE in-memory model 编译/加载仍在每个进程内执行，不持久化。
- 观测环境说明：冷启动 `ane_compile_ms=9929.3`，热启动同机其它 worktree 的 ANE 作业并发竞争，使 96 kernel 编译累计达 `90841.9` ms、热就绪 94846.5 ms；这是共享主机竞争下的原始墙钟，不用于宣称热启动加速比。prepared 缓存命中、首图响应一致性均单独验证为 true。
- 视觉塔准备：启动时读取 config.json 校验 Qwen3.5 视觉几何与 4 个特殊 token id，从只读 safetensors 读取 153 个 BF16 张量并升位 FP32；不写源目录。视觉塔在引擎加载时一次性加载（非懒加载），首图无需额外编译/加载。

### 3.1 逐用例延迟与单流有效吞吐

每例在真实服务就绪后发送 1 次主请求 + 11 次计时请求（客户端墙钟，含 loopback HTTP/JSON）；服务端分解取该例最后一次日志。构建无批量多图入口（HTTP 层明确拒绝一次请求多图），此处报告单流有效吞吐=1/客户端均值，不伪造批处理吞吐。

| 用例 | 总 tokens | ANE chunk 数 | ANE kernel evaluate 次数 | 客户端 p50 ms | p95 ms | p99 ms | 均值 ms | 单流有效吞吐 req/s | 日志 total_ms | 日志 vision_ms | 日志 ane_forward_ms | 进程峰值 RSS MB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| image-square-only | 70 | 2 | 192 | 443.2 | 473.7 | 483.1 | 447.2 | 2.24 | 383.678 | 149.099 | 229.674 | 1896.5 |
| image-wide-text-appended | 177 | 3 | 288 | 1087.5 | 1196.8 | 1198.7 | 1080.0 | 0.93 | 1033.517 | 430.544 | 599.120 | 1968.0 |
| image-portrait-array-first | 102 | 2 | 192 | 518.6 | 583.5 | 593.0 | 529.9 | 1.89 | 637.299 | 267.738 | 366.148 | 1981.3 |
| image-asymmetric-explicit-middle | 88 | 2 | 192 | 435.1 | 453.8 | 460.3 | 434.7 | 2.30 | 454.137 | 163.576 | 288.666 | 1981.3 |
| image-large-text-appended | 466 | 8 | 768 | 3285.0 | 3403.6 | 3449.1 | 3287.7 | 0.30 | 3366.493 | 1819.297 | 1540.352 | 2039.8 |

### 3.2 执行设备与耗时分解（最后一次请求日志）

| 用例 | 视觉预处理 ms | patch_embed ms | pos_embed ms | 12 blocks ms | merger/projector ms | vision total ms | 文本主干 ane_forward_ms | ANE eval ms | ANE pack ms | ANE unpack ms | CPU aux ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| image-square-only | 0.482 | 0.821 | 0.170 | 143.691 | 4.386 | 149.550 | 229.674 | 39.984 | 25.394 | 40.725 | 121.929 |
| image-wide-text-appended | 1.312 | 4.199 | 0.265 | 418.384 | 7.627 | 431.788 | 599.120 | 82.106 | 59.513 | 96.680 | 359.116 |
| image-portrait-array-first | 0.820 | 2.843 | 0.378 | 257.760 | 6.703 | 268.504 | 366.148 | 53.703 | 35.445 | 61.211 | 214.423 |
| image-asymmetric-explicit-middle | 0.675 | 0.727 | 0.174 | 158.951 | 3.690 | 164.217 | 288.666 | 45.413 | 32.080 | 50.240 | 159.984 |
| image-large-text-appended | 1.719 | 2.634 | 0.584 | 1792.313 | 17.047 | 1814.298 | 1540.352 | 206.345 | 164.027 | 265.468 | 896.621 |

- 视觉塔如实记录 `device=cpu profile=cpu-fp32 compute=accelerate-cblas-sgemm+scalar-fp32 blocks=12`；文本主干记录 `text_trunk_device=privateANE+CPU text_profile=ane-fp16+cpu-fp32`。L=70/177/102/88/466 分别以 64-token 有状态分块 2/3/2/2/8 块执行，每次仍调用同一组 96 个私有 ANE kernel，评估次数 192/288/192/192/768，跨块携带 18 层 GDN conv/recurrence 状态与 6 层全注意力 KV，3-D MRoPE 位置作用于 chunk 内。

## 4. 外部硬件跟踪与运行期设备交叉证据

- IOReport 独立采样（build/ane_trace dlopen /usr/lib/libIOReport.dylib，无需 root/Python 运行时）：真实服务以 warm prepared 缓存启动，就绪后空闲 1000ms，再发送 8 次真实多模态请求（4×方图单图 + 4×宽图+文本），最后 1 次文本请求并 SIGTERM；workload 子进程退出码 0，8/8 多模态 HTTP 200 + 文本 200，多模态墙钟 [466.9, 971.0, 431.8, 1007.6, 345.8, 869.3, 339.8, 868.6] ms，ready_ms=19826.6。
- trace 文件 `docs/evidence/t40-wemm-vision.trace-workload.json`：整机 idle 窗口 349.9 ms，workload 窗口 26820.8 ms / 265 samples。窗口内 PMP0 计数：
  - PMP0 / AF BW / ANE L0 RD: delta=103878（events）
  - PMP0 / AF BW / ANE L1 RD: delta=103877（events）
  - PMP0 / DCS BW / ANE L0 RD: delta=103877（events）
  - PMP0 / DCS BW / ANE L1 RD: delta=103877（events）
  - PMP0 / DCS Floor / ANE-DCS-BW: delta=642449755（events）
  - PMP0 / SOC Floor / ANE-LNK0-AF-BW: delta=642449757（events）
  - PMP0 / SOC-NI Util BW / SOC-NI8 ANE UP: delta=4255（events）
  - PMP0 / SOC-NI Util BW / SOC-NI9 ANEXL U: delta=4113（events）
- 运行期 IORegistry：真实图片请求 HTTP 200 后采集。`H1xANELoadBalancer` 客户端创建者包含 `pid 91632, ghost-ane-embed`（完整快照 ane-ioreg-during.txt）；`H11ANEIn` 节点 FirmwareLoaded = Yes，ANEVersion=256、ANEMinorVersion=17（完整快照 ane-ioreg-H11ANEIn.txt）。
- IOReport 是整机计数视图，无法归因到具体进程；它与真实服务日志的文本主干 ANE kernel 评估次数/实际多模态请求成功、以及 IORegistry 对本进程的客户端记录交叉，证实在多模态请求期间文本主干确实经过 ANE 硬件。视觉塔按日志明确为 CPU FP32，不把整机 ANE 计数归给视觉塔。

## 5. 验收命令与实际退出码

以下均为本次真实执行的命令（外部 venv 仅用于参考/采集/复核；引擎运行时零 Python）：

```bash
# 1) 生成确定性夹具与官方 PyTorch FP32 参考（外部 venv）
HF_HOME=/Volumes/外挂/cache/hf-home /Volumes/外挂/cache/wemm-ref-venv/bin/python tools/wemm_vision_reference/make_images.py            # exit 0
HF_HOME=/Volumes/外挂/cache/hf-home /Volumes/外挂/cache/wemm-ref-venv/bin/python tools/wemm_vision_reference/generate_reference.py \
  --model-dir /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official \
  --out-dir tools/wemm_vision_reference/references/WeMM-Embedding-Omni-0.9B-vision                                # exit 0
# 2) 单元测试（无模型、无 ANE）
./build/wemm_vision_tests                                                                                         # exit 0, 32 checks 0 failures
# 3) 真实服务黑盒 + 分段官方对照
./build/wemm_vision_blackbox_tests ./build/ghost-ane-embed /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official \
  tools/wemm_vision_reference/references/WeMM-Embedding-Omni-0.9B-vision tools/wemm_vision_reference/images \
  /Volumes/外挂/cache/ghostane-t23-cache                                                                         # exit 0, 80 checks 0 failures
# 4) 真实服务外部证据采集与独立 numpy 复核
/Volumes/外挂/cache/wemm-ref-venv/bin/python -B tools/wemm_vision_reference/collect_evidence.py --binary ./build/ghost-ane-embed \
  --model-dir /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official \
  --reference-dir tools/wemm_vision_reference/references/WeMM-Embedding-Omni-0.9B-vision \
  --images-dir tools/wemm_vision_reference/images --work-dir /Volumes/外挂/cache/ghostane-t40-evidence-work \
  --out-dir docs/evidence --prefix t40-wemm-vision --samples 11                                               # exit 0
/Volumes/外挂/cache/wemm-ref-venv/bin/python -B tools/wemm_vision_reference/compare_vectors.py \
  --responses docs/evidence/t40-wemm-vision.responses.json \
  --reference-dir tools/wemm_vision_reference/references/WeMM-Embedding-Omni-0.9B-vision \
  --report docs/evidence/t40-wemm-vision.compare.json                                                        # exit 0, ALL_PASSED=True
# 5) IOReport 多模态硬件跟踪
HOME=/tmp/ghostane-t40-home TMPDIR=/tmp/ghostane-t40-home ./build/ane_trace --interval 50 --idle-ms 300 \
  --output docs/evidence/t40-wemm-vision.trace-workload.json -- /Volumes/外挂/cache/wemm-ref-venv/bin/python -B \
  tools/wemm_vision_reference/service_trace_workload.py --exe ./build/ghost-ane-embed \
  --model-dir /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official --cache-dir /Volumes/外挂/cache/ghostane-t23-cache \
  --images-dir tools/wemm_vision_reference/images --log docs/evidence/t40-wemm-vision.trace-workload.log \
  --requests 8 --ready-idle-ms 1000                                                                              # exit 0
# 6) CTest 定向（模型路径通过 -DWEMM_MODEL_DIR / 环境变量传入，无源码硬编码）
ctest --test-dir build -R '^(wemm_unit|wemm_vision|wemm_vision_blackbox|embedding_http|model_metadata|ane_quant|wemm_tokenizer)$'
  # exit 0, 7/7 passed: wemm_unit 0.36s, wemm_vision 0.01s, wemm_vision_blackbox 37.52s, wemm_tokenizer 0.58s,
  # embedding_http 0.33s, model_metadata 0.37s, ane_quant 0.32s
```

产物清单：
- 机器可读报告：docs/evidence/t40-wemm-vision.json（逐项输入/预期/实际、全日志分解、拒绝/恢复）
- 原始 HTTP 请求与完整响应：docs/evidence/t40-wemm-vision.responses.json
- 独立向量复核：docs/evidence/t40-wemm-vision.compare.json
- 冷/热真实服务完整 stderr：docs/evidence/t40-wemm-vision.service-cold.log / .service-warm.log
- 黑盒/单元输出：docs/evidence/t40-wemm-vision.blackbox-tests.txt / .unit-tests.txt
- IOReport 与 IORegistry：docs/evidence/t40-wemm-vision.trace-workload.json / .trace-workload.log / .ane-ioreg-during.txt / .ane-ioreg-H11ANEIn.txt

## 6. 范围边界与已知限制

- 本工单只交付 WeMM 0.9B 单图与单图+文本的视觉塔、投影、原生图文模板与文本主干图文通路；未实现 T41 视频、T42/T43 音频、T24 超长文本或 T25b MRL（WeMM mrl_dimensions 维持 T23 状态不变），HTTP 层对多图/音频/视频仍显式 400。
- 纯文本仍走既有 T23 64-token 短桶路径，>64 tokens 仍显式拒绝且不静默截断；多模态序列经有状态分块同一组 96 个 ANE kernel，支持超过 64 tokens（本证据覆盖最多 466 tokens / 8 chunks）。模型 max_tokens 32768 与官方最大 8,388,608 px 目标尺寸的缩放/分块逻辑已实现（注意力按 256 query 分块限制 score 工作集），但本机仅实测上表中等/大尺寸，未把最大 8MP 目标宣称为已测延迟。
- CPU FP32 视觉塔/投影在最大分辨率上计算量较大，层次分解见 3.2；本次不做 ANE 视觉塔优化或吞吐宣称。
- 共享主机上多个 worktree 并发使用 ANE 时，私有后端可能短暂返回 createProgramInstanceForModel ... no ANE resources (transient; retry)；引擎按既有行为清晰失败不回退 CPU，测试重试/证据采集只在竞争消失后记录成功运行（本次正式冷/热与 trace 均退出码 0）。热启动编译耗时受此影响。
- JPEG 解码差异见第 1 节如实披露；PNG/WebP 无损夹具像素级 exact，JPEG 夹具为高质量 4:4:4 平滑内容，最终嵌入仍 ≥0.999；不声称所有任意 JPEG 都能达到该阈值。

## 7. 既有测试回归与共享主机重试记录

- 定向 CTest 7/7 通过（见 t40-wemm-vision.ctest.txt）。
- 既有 T23 文本服务回归 `ctest --test-dir build -R '^wemm_serving$'`：第二次执行 exit 0，`wemm_serving ................ Passed 57.37 sec`，152 checks 0 failures（见 t40-wemm-vision.wemm-serving-regression.txt）。首次执行 exit 8，4 个失败全部位于 `[live service: --embedding]` 冷启动：stderr 明确为 `stage=load ... Program load failed — no ANE resources (transient; retry)`，由共享主机另一 worktree 同时占用 ANE 导致；同次 `--embeddings` 及全部 T19/T20/拒绝/只读源检查均通过，随后等待竞争消失重跑全部通过。非确定性环境竞争已如实保留，不修改既有 T23 测试或回退 CPU。
- 未运行依赖 Gemma Core ML 包/GGUF 的本机测试（本机环境未提供或与 T40 范围无关）；未修改任何 Gemma 相关文件。
