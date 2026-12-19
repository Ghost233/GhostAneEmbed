# T44a WeMM-Embedding-Omni-0.9B GGUF 视觉资源证据（真实引擎 CLI / HTTP）

- 工单：GhostAneEmbed #58 [T44a] Omni GGUF 视觉资源（父项 Home Repo #13；用户故事 10、11）
- 采集时间（UTC）：2026-12-19T05:06:45.982207+00:00；主机：macOS-27.2.1-arm64-arm-64bit / arm64
- 引擎二进制：`/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t44a-wemm-gguf-vision/build/ghost-ane-embed`（SHA-256 `447292e1b86a7531f223021003a2bc75bb11f162c2ae999a8ac6f6312db2dc9c`，RelWithDebInfo）
- 原生 C++20 / Objective-C++ 引擎；运行时零 Python 依赖、零 ffmpeg 子进程、不链接私有 AppleNeuralEngine.framework（仅运行时 dlopen）；Python/ioreg/llama-quantize 均为外部参考、夹具、证据与量化工具。
- 汇总：**all_passed=True**；输入前后只读不变=True；配对全部正例通过=True；CLI 拒绝全部符合预期=True；采集耗时 186.0 s。
- 配套原生测试（同一最终二进制）：`wemm_vision_gguf_tests` 纯单测 51 checks / 0 failures（exit 0），带只读 mmproj 探针 79 checks / 0 failures（exit 0）；`wemm_vision_gguf_blackbox_tests` 真实进程 197 checks / 0 failures（exit 0，4 对服务、离线塔同源段、文本包无 --mmproj 对照、15 项 CLI/派生拒绝）。输出见 `docs/evidence/t44a-wemm-gguf-vision.unit-tests*.txt` 与 `.blackbox-tests.txt`。

## 输入版本、配置与实际档位

- 视觉资源 manifest：`/Volumes/外挂/cache/wemm-gguf-vision/manifest.json`（SHA-256 `d8afec5ea732d17f46274ba757e241b1f6e86c7c214db72799e07aff447bd047`）；同源参考 manifest：`/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t44a-wemm-gguf-vision/tools/t44a_reference/references/WeMM-Embedding-Omni-0.9B-mmproj/manifest.json`（SHA-256 `4029c3c0f9048bb7e91a55326e8ff68a2925d0fd2de43d2855c4eb86eb3d94c7`）。
- 官方参考模型：tencent/WeMM-Embedding-Omni-0.9B（只读 `/Volumes/外挂/cache/wemm-embedding-omni-0.9B-official`）；官方 GGUF 上游：tencent/WeMM-Embedding-Omni-0.9B-GGUF @ `2dad52f2b1d0f64e177fddc65dd1067a11582fed`。
- 引擎实际档位：文本主干 24 层（18 GDN + 6 full attention）全部重投影/MLP 在私有 ANE（FP16，64-token 固定桶，96 个常驻 kernel）；GDN 递推、注意力 softmax/门控、RoPE/RMSNorm、残差、嵌入查表、池化在 CPU FP32 辅助。视觉塔 12 层 ViT + spatial merger 3072→3072→1024 实际在 **CPU FP32**（Accelerate cblas_sgemm + 标量 FP32），不声称 ANE/GPU。GGUF mmproj 经只读 `O_RDONLY/PROT_READ/MAP_PRIVATE` mmap 逐张量解码/反量化为 FP32（153 canonical 张量 = 402,371,584 bytes）。
- 请求格式：`POST /v1/embeddings` 扁平 `input` 的 `{"image":...}` / `{"image":...,"text":...}` / 有序数组与 `{"video":...}`；本地文件与 `data:image/...;base64` URI。`/props`、`/v1/models` 声明 `modalities=["text","image","video"]`（绝不声明 audio），报告 `vision_source` 与 `weight_source_files` 两文件指纹；`weight_source_sha256` 与 5 维 MRL IndexSignature 同时覆盖文本 GGUF 与 mmproj SHA-256。

### 只读外部输入

| 名称 | 路径 | 字节 | mode | SHA-256 | source_dtype | 采集前后不变 |
| --- | --- | ---: | --- | --- | --- | --- |
| official-mmproj | `/Volumes/外挂/cache/wemm-gguf-vision/mmproj.gguf` | 204986688 | 0o444 | `849e9e10dc96d2a71e71efcc0a54fc63d6926e9a11dde028e6dff126b5eda925` | f16+f32-mmproj | True |
| mmproj-Q8_0 | `/Volumes/外挂/cache/wemm-gguf-vision/mmproj-Q8_0.gguf` | 113563968 | 0o444 | `3cf8910755acc55a90a2e8b5967744632fcd4f0f9fb2421444fb8380a4505e68` | q8_0+f16+f32-mmproj | True |
| mmproj-Q4_K_M | `/Volumes/外挂/cache/wemm-gguf-vision/mmproj-Q4_K_M.gguf` | 74841408 | 0o444 | `969f02e6ea81126982de1b031e2dc4ba68c321835099e3ddb1d773c5103e9eb1` | q4_k+q6_k+f16+f32-mmproj | True |
| generated-bf16 | `/Volumes/外挂/cache/wemm-gguf/generated/language-BF16.gguf` | 1516243296 | 0o444 | `1fc50074392296b07a6c90b06dd943be032eabae260f29c61b0b745b7d6b46e6` | bf16-gguf | True |
| official-q6-k | `/Volumes/外挂/cache/wemm-gguf/official-Q6_K/language-Q6_K.gguf` | 1204521312 | 0o444 | `08171cda2db1d6f0d1a52d22ca527ad6f7b17b7ce5becec771fe4de3dafa1b9b` | q6_k-gguf | True |

- 引擎全程只读映射/哈希源文件；采集前后 inode/mtime_ns/size/mode/SHA-256 完全一致：True。

## 同源 CPU FP32 参考（外部 PyTorch，独立 NumPy GGUF 解码）

| 配对 | 文本包 dtype | mmproj dtype | 门限 | 参考 final 对官方最小余弦（仅记录） | 来源 |
| --- | --- | --- | ---: | ---: | --- |
| bf16-text__official-mmproj | bf16-gguf | f16+f32-mmproj | ≥ 0.999 | 0.999999981 | high-precision text+vision (same-source CPU FP32 dequant reference; official baseline comparison reported) |
| q6k-text__official-mmproj | q6_k-gguf | f16+f32-mmproj | ≥ 0.995 | 0.999114705 | quantized Q6_K text + high-precision vision vs same-source CPU FP32 dequant reference |
| bf16-text__mmproj-Q8_0 | bf16-gguf | q8_0+f16+f32-mmproj | ≥ 0.995 | 0.999646809 | high-precision text + quantized Q8_0 vision vs same-source CPU FP32 dequant reference |
| bf16-text__mmproj-Q4_K_M | bf16-gguf | q4_k+q6_k+f16+f32-mmproj | ≥ 0.995 | 0.991054090 | high-precision text + quantized mixed Q4_K_M vision vs same-source CPU FP32 dequant reference |

参考生成器 `tools/t44a_reference/generate_reference.py` 对每对源解码全部张量并替换官方 PyTorch FP32 模型的文本/视觉参数；参考目录 `tools/t44a_reference/references/WeMM-Embedding-Omni-0.9B-mmproj/` 共 20 个 npz。高精度对（generated-BF16 文本 + 官方 mmproj）final 对官方参考最小余弦 ≥0.99999998；Q6_K 文本对官方 0.99911–0.99971；Q8_0 视觉 0.99965–0.99991；Q4_K_M 视觉 0.99105–0.99436（源量化偏差，按共同口径对同源 CPU FP32 反量化参考验收 ≥0.995）。

## 真实进程逐项结果（输入、预期、实际）

### bf16-text__official-mmproj

- 输入：文本 GGUF `language-BF16.gguf`（bf16-gguf，SHA-256 `1fc50074392296b07a6c90b06dd943be032eabae260f29c61b0b745b7d6b46e6`）；视觉 mmproj `mmproj.gguf`（f16+f32-mmproj，SHA-256 `849e9e10dc96d2a71e71efcc0a54fc63d6926e9a11dde028e6dff126b5eda925`，类型计数 `{'F32': 102, 'F16': 52}`）；缓存 `/Volumes/外挂/cache/ghostane-t44a-cache/evidence/cache/bf16-text__official-mmproj`；聚合权重指纹 `5d38091edd8a67f6c7529c1339cd912200276e6bc0ab5b07255873143cf59751`。
- 预期：`/health` 503 loading→200 ok；日志含 24 层/96 私有 ANE kernel、GPU/CPU 辅助说明、视觉塔 CPU FP32 且 `source_format=gguf-mmproj`/文件/SHA/dtype/154/153 张量；`modalities=[text,image,video]`、audio unavailable；`/props` 与 `/v1/models` 的 `vision_source`/两文件 `weight_source_files`/5 维签名一致；全部图像请求 HTTP 200 有限值、L2≈1、tokens 一致、同源余弦 ≥ 0.999；data URI 与本地路径逐字节一致；MRL 5 维 bf16_prefix 签名与方向正确；audio 请求 501。
- 实际：冷就绪 23718.7 ms（loading 采样 427 次，loading 请求拒绝={'status': 503, 'body': '{"error":"model is loading"}'}）；`cache_hit=false cache_status=miss_prepared`、`ane_compile=10854.6 ms ane_load=1023.3 ms`、`weight_prepare=5397.0 ms`、`peak_rss_mb=1299.8`、日志 kernel 行数=96、`vision_cpu_fp32=True source_match=True`；`/props`+`/v1/models` 全部断言=True。

| 用例 | 输入/模式 | 预期 tokens | 实际 HTTP | 实际 tokens | 有限/L2 范数 | 同源参考余弦 | 门限 | 最大绝对差 | 判定 |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- |
| image-square-only | `{"image": "/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t44a-wemm-gguf-vision/tools/wemm_vision_reference/images/square_gradient_96x96.png"}` | 70 | 200 | 70 | True / 1.000225071 | 0.999953324 | ≥ 0.999 | 0.001098633 | PASS |
| image-wide-text-appended | `{"image": "/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t44a-wemm-gguf-vision/tools/wemm_vision_reference/images/wide_landscape_640x240.jpg", "text": "a` | 177 | 200 | 177 | True / 0.999842831 | 0.999445457 | ≥ 0.999 | 0.003540039 | PASS |
| image-portrait-array-first | `[{"image": "/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t44a-wemm-gguf-vision/tools/wemm_vision_reference/images/portrait_shapes_180x480.webp"}, {"text` | 102 | 200 | 102 | True / 1.000225998 | 0.999915968 | ≥ 0.999 | 0.001464844 | PASS |
| image-asymmetric-explicit-middle | `{"text": "left side <|image|> right side", "image": "/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t44a-wemm-gguf-vision/tools/wemm_vision_reference/imag` | 88 | 200 | 88 | True / 1.000081832 | 0.999803756 | ≥ 0.999 | 0.002685547 | PASS |
| image-large-text-appended | `{"image": "/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t44a-wemm-gguf-vision/tools/wemm_vision_reference/images/large_wide_1024x448.png", "text": "a la` | 466 | 200 | 466 | True / 1.000381801 | 0.999837457 | ≥ 0.999 | 0.002441406 | PASS |

- data URI 对等（image-square-only）：HTTP 200，与本地路径响应逐字节一致=True。

| 真实视频用例（经 mmproj 视觉塔 + 96-kernel ANE 文本主干） | 预期 tokens | 实际 HTTP / tokens | L2 范数 | 对官方视频参考余弦 | 门限 | 判定 |
| --- | ---: | --- | ---: | ---: | ---: | --- |
| video-mp4-only | 66 | 200 / 66 | 0.999928280 | 0.999886912 | ≥ 0.999 | PASS |
| video-mp4-text-appended | 72 | 200 / 72 | 1.001825742 | 0.999802569 | ≥ 0.999 | PASS |

| MRL dimensions（首用例） | 实际宽度 | 实际 tokens | L2 范数 | 对参考前 d 维重归一化余弦 | bf16 精确 | 签名匹配 | 判定 |
| ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| 64 | 64 | 70 | 0.999834825 | 0.999981426 | True | True | PASS |
| 128 | 128 | 70 | 0.999854346 | 0.999976756 | True | True | PASS |
| 256 | 256 | 70 | 0.999797862 | 0.999968671 | True | True | PASS |
| 512 | 512 | 70 | 0.999800927 | 0.999959146 | True | True | PASS |
| 1024 | 1024 | 70 | 1.000225071 | 0.999953324 | True | True | PASS |

- 音频诚实：请求 `{"audio":...}` 实际 HTTP 501，诊断含 audio input is not available=True（不虚报缺失 audio 模态）。
- 拒绝后恢复：远程图片 HTTP 400 且含 remote/never downloads=True；再次发送首图本地请求 HTTP 200 且与首次响应逐字节一致=True。
- 首图单流延迟样本（single-stream cold/warm first image case，n=5）：samples ms=[554.5, 598.3, 632.6, 533.3, 582.1]；p50=582.1 ms，p95=625.7 ms，min=533.3，max=632.6，单流有效吞吐=1.724 req/s。
- 热缓存重启（同缓存目录）：就绪 26026.0 ms；`cache_hit=true cache_status=hit weights_hash_ms=0.0 cache_read_ms=540.6`；首图响应与冷启动逐字节一致=True；warm 延迟 n=7 samples=[567.3, 597.8, 774.2, 569.7, 794.7, 699.6, 641.6] p50=641.6 ms p95=788.6 ms min=567.3 max=794.7 有效吞吐=1.507 req/s；SIGTERM exit=0。
- 外部 IOReg 跟踪（warm 首图工作负载 5 请求，HTTP 200=5）：轮询 12 次，命中 `pid 88554, ghost-ane-embed`=True，样本轮次=[1, 2, 3, 4, 5]，快照 `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t44a-wemm-gguf-vision/docs/evidence/t44a-wemm-gguf-vision.ane-ioreg-during.txt`。IOReg 是整机客户端归属视图；结合日志 96 ANE kernel 行与 real `wemm ANE kernels: device=ane+cpu ... formal_ane_success=true` 交叉证实文本主干实际使用私有 ANE，视觉塔明确为 CPU FP32。
- 冷启动 SIGTERM exit=0；日志 `/Volumes/外挂/cache/ghostane-t44a-cache/evidence/logs/bf16-text__official-mmproj.cold.log`。

### q6k-text__official-mmproj

- 输入：文本 GGUF `language-Q6_K.gguf`（q6_k-gguf，SHA-256 `08171cda2db1d6f0d1a52d22ca527ad6f7b17b7ce5becec771fe4de3dafa1b9b`）；视觉 mmproj `mmproj.gguf`（f16+f32-mmproj，SHA-256 `849e9e10dc96d2a71e71efcc0a54fc63d6926e9a11dde028e6dff126b5eda925`，类型计数 `{'F32': 102, 'F16': 52}`）；缓存 `/Volumes/外挂/cache/ghostane-t44a-cache/evidence/cache/q6k-text__official-mmproj`；聚合权重指纹 `25de4d05a7feeed07c4bec4acb304f8c268c78920e22b4abe845f52c9907f5a8`。
- 预期：`/health` 503 loading→200 ok；日志含 24 层/96 私有 ANE kernel、GPU/CPU 辅助说明、视觉塔 CPU FP32 且 `source_format=gguf-mmproj`/文件/SHA/dtype/154/153 张量；`modalities=[text,image,video]`、audio unavailable；`/props` 与 `/v1/models` 的 `vision_source`/两文件 `weight_source_files`/5 维签名一致；全部图像请求 HTTP 200 有限值、L2≈1、tokens 一致、同源余弦 ≥ 0.995；data URI 与本地路径逐字节一致；MRL 5 维 bf16_prefix 签名与方向正确；audio 请求 501。
- 实际：冷就绪 24683.9 ms（loading 采样 442 次，loading 请求拒绝={'status': 503, 'body': '{"error":"model is loading"}'}）；`cache_hit=false cache_status=miss_prepared`、`ane_compile=12262.3 ms ane_load=957.0 ms`、`weight_prepare=5995.1 ms`、`peak_rss_mb=1018.5`、日志 kernel 行数=96、`vision_cpu_fp32=True source_match=True`；`/props`+`/v1/models` 全部断言=True。

| 用例 | 输入/模式 | 预期 tokens | 实际 HTTP | 实际 tokens | 有限/L2 范数 | 同源参考余弦 | 门限 | 最大绝对差 | 判定 |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- |
| image-square-only | `{"image": "/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t44a-wemm-gguf-vision/tools/wemm_vision_reference/images/square_gradient_96x96.png"}` | 70 | 200 | 70 | True / 1.000074615 | 0.999952323 | ≥ 0.995 | 0.001464844 | PASS |
| image-wide-text-appended | `{"image": "/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t44a-wemm-gguf-vision/tools/wemm_vision_reference/images/wide_landscape_640x240.jpg", "text": "a` | 177 | 200 | 177 | True / 0.999719170 | 0.999481194 | ≥ 0.995 | 0.003906250 | PASS |
| image-portrait-array-first | `[{"image": "/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t44a-wemm-gguf-vision/tools/wemm_vision_reference/images/portrait_shapes_180x480.webp"}, {"text` | 102 | 200 | 102 | True / 1.000084857 | 0.999884263 | ≥ 0.995 | 0.001586914 | PASS |
| image-asymmetric-explicit-middle | `{"text": "left side <|image|> right side", "image": "/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t44a-wemm-gguf-vision/tools/wemm_vision_reference/imag` | 88 | 200 | 88 | True / 0.999901757 | 0.999859664 | ≥ 0.995 | 0.001953125 | PASS |
| image-large-text-appended | `{"image": "/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t44a-wemm-gguf-vision/tools/wemm_vision_reference/images/large_wide_1024x448.png", "text": "a la` | 466 | 200 | 466 | True / 0.999832162 | 0.999765369 | ≥ 0.995 | 0.002319336 | PASS |

- data URI 对等（image-square-only）：HTTP 200，与本地路径响应逐字节一致=True。

| MRL dimensions（首用例） | 实际宽度 | 实际 tokens | L2 范数 | 对参考前 d 维重归一化余弦 | bf16 精确 | 签名匹配 | 判定 |
| ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| 64 | 64 | 70 | 0.999809375 | 0.999972891 | True | True | PASS |
| 128 | 128 | 70 | 1.000430203 | 0.999971600 | True | True | PASS |
| 256 | 256 | 70 | 0.999894456 | 0.999967996 | True | True | PASS |
| 512 | 512 | 70 | 1.000059627 | 0.999957748 | True | True | PASS |
| 1024 | 1024 | 70 | 1.000074615 | 0.999952323 | True | True | PASS |

- 音频诚实：请求 `{"audio":...}` 实际 HTTP 501，诊断含 audio input is not available=True（不虚报缺失 audio 模态）。
- 拒绝后恢复：远程图片 HTTP 400 且含 remote/never downloads=True；再次发送首图本地请求 HTTP 200 且与首次响应逐字节一致=True。
- 首图单流延迟样本（single-stream cold/warm first image case，n=5）：samples ms=[613.7, 611.9, 663.5, 571.1, 726.8]；p50=613.7 ms，p95=714.2 ms，min=571.1，max=726.8，单流有效吞吐=1.569 req/s。
- 冷启动 SIGTERM exit=0；日志 `/Volumes/外挂/cache/ghostane-t44a-cache/evidence/logs/q6k-text__official-mmproj.cold.log`。

### bf16-text__mmproj-Q8_0

- 输入：文本 GGUF `language-BF16.gguf`（bf16-gguf，SHA-256 `1fc50074392296b07a6c90b06dd943be032eabae260f29c61b0b745b7d6b46e6`）；视觉 mmproj `mmproj-Q8_0.gguf`（q8_0+f16+f32-mmproj，SHA-256 `3cf8910755acc55a90a2e8b5967744632fcd4f0f9fb2421444fb8380a4505e68`，类型计数 `{'F32': 102, 'F16': 2, 'Q8_0': 50}`）；缓存 `/Volumes/外挂/cache/ghostane-t44a-cache/evidence/cache/bf16-text__mmproj-Q8_0`；聚合权重指纹 `ca9c4b89f7af4c12a72c154af305f8cf1c10d22db86c247787b68558baf2ff8f`。
- 预期：`/health` 503 loading→200 ok；日志含 24 层/96 私有 ANE kernel、GPU/CPU 辅助说明、视觉塔 CPU FP32 且 `source_format=gguf-mmproj`/文件/SHA/dtype/154/153 张量；`modalities=[text,image,video]`、audio unavailable；`/props` 与 `/v1/models` 的 `vision_source`/两文件 `weight_source_files`/5 维签名一致；全部图像请求 HTTP 200 有限值、L2≈1、tokens 一致、同源余弦 ≥ 0.995；data URI 与本地路径逐字节一致；MRL 5 维 bf16_prefix 签名与方向正确；audio 请求 501。
- 实际：冷就绪 21606.5 ms（loading 采样 391 次，loading 请求拒绝={'status': 503, 'body': '{"error":"model is loading"}'}）；`cache_hit=false cache_status=miss_prepared`、`ane_compile=9737.1 ms ane_load=846.9 ms`、`weight_prepare=5774.2 ms`、`peak_rss_mb=972.9`、日志 kernel 行数=96、`vision_cpu_fp32=True source_match=True`；`/props`+`/v1/models` 全部断言=True。

| 用例 | 输入/模式 | 预期 tokens | 实际 HTTP | 实际 tokens | 有限/L2 范数 | 同源参考余弦 | 门限 | 最大绝对差 | 判定 |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- |
| image-square-only | `{"image": "/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t44a-wemm-gguf-vision/tools/wemm_vision_reference/images/square_gradient_96x96.png"}` | 70 | 200 | 70 | True / 1.000218849 | 0.999951182 | ≥ 0.995 | 0.001220703 | PASS |
| image-wide-text-appended | `{"image": "/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t44a-wemm-gguf-vision/tools/wemm_vision_reference/images/wide_landscape_640x240.jpg", "text": "a` | 177 | 200 | 177 | True / 0.999800933 | 0.999375584 | ≥ 0.995 | 0.004150391 | PASS |
| image-portrait-array-first | `[{"image": "/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t44a-wemm-gguf-vision/tools/wemm_vision_reference/images/portrait_shapes_180x480.webp"}, {"text` | 102 | 200 | 102 | True / 1.000137838 | 0.999923238 | ≥ 0.995 | 0.001464844 | PASS |
| image-asymmetric-explicit-middle | `{"text": "left side <|image|> right side", "image": "/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t44a-wemm-gguf-vision/tools/wemm_vision_reference/imag` | 88 | 200 | 88 | True / 1.000117136 | 0.999774052 | ≥ 0.995 | 0.002441406 | PASS |
| image-large-text-appended | `{"image": "/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t44a-wemm-gguf-vision/tools/wemm_vision_reference/images/large_wide_1024x448.png", "text": "a la` | 466 | 200 | 466 | True / 1.000294006 | 0.999816319 | ≥ 0.995 | 0.002197266 | PASS |

- data URI 对等（image-square-only）：HTTP 200，与本地路径响应逐字节一致=True。

| MRL dimensions（首用例） | 实际宽度 | 实际 tokens | L2 范数 | 对参考前 d 维重归一化余弦 | bf16 精确 | 签名匹配 | 判定 |
| ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| 64 | 64 | 70 | 0.999537067 | 0.999986344 | True | True | PASS |
| 128 | 128 | 70 | 0.999880041 | 0.999980647 | True | True | PASS |
| 256 | 256 | 70 | 1.000042588 | 0.999971155 | True | True | PASS |
| 512 | 512 | 70 | 0.999677821 | 0.999958171 | True | True | PASS |
| 1024 | 1024 | 70 | 1.000218849 | 0.999951182 | True | True | PASS |

- 音频诚实：请求 `{"audio":...}` 实际 HTTP 501，诊断含 audio input is not available=True（不虚报缺失 audio 模态）。
- 拒绝后恢复：远程图片 HTTP 400 且含 remote/never downloads=True；再次发送首图本地请求 HTTP 200 且与首次响应逐字节一致=True。
- 首图单流延迟样本（single-stream cold/warm first image case，n=5）：samples ms=[468.3, 555.7, 450.6, 447.6, 440.6]；p50=450.6 ms，p95=538.3 ms，min=440.6，max=555.7，单流有效吞吐=2.116 req/s。
- 冷启动 SIGTERM exit=0；日志 `/Volumes/外挂/cache/ghostane-t44a-cache/evidence/logs/bf16-text__mmproj-Q8_0.cold.log`。

### bf16-text__mmproj-Q4_K_M

- 输入：文本 GGUF `language-BF16.gguf`（bf16-gguf，SHA-256 `1fc50074392296b07a6c90b06dd943be032eabae260f29c61b0b745b7d6b46e6`）；视觉 mmproj `mmproj-Q4_K_M.gguf`（q4_k+q6_k+f16+f32-mmproj，SHA-256 `969f02e6ea81126982de1b031e2dc4ba68c321835099e3ddb1d773c5103e9eb1`，类型计数 `{'F32': 102, 'F16': 2, 'Q4_K': 32, 'Q6_K': 18}`）；缓存 `/Volumes/外挂/cache/ghostane-t44a-cache/evidence/cache/bf16-text__mmproj-Q4_K_M`；聚合权重指纹 `f832d7733d53648f7c4593087471058077ece06befa1e60814721da5ed2cd95d`。
- 预期：`/health` 503 loading→200 ok；日志含 24 层/96 私有 ANE kernel、GPU/CPU 辅助说明、视觉塔 CPU FP32 且 `source_format=gguf-mmproj`/文件/SHA/dtype/154/153 张量；`modalities=[text,image,video]`、audio unavailable；`/props` 与 `/v1/models` 的 `vision_source`/两文件 `weight_source_files`/5 维签名一致；全部图像请求 HTTP 200 有限值、L2≈1、tokens 一致、同源余弦 ≥ 0.995；data URI 与本地路径逐字节一致；MRL 5 维 bf16_prefix 签名与方向正确；audio 请求 501。
- 实际：冷就绪 14716.0 ms（loading 采样 265 次，loading 请求拒绝={'status': 503, 'body': '{"error":"model is loading"}'}）；`cache_hit=false cache_status=miss_prepared`、`ane_compile=6687.7 ms ane_load=684.2 ms`、`weight_prepare=3761.8 ms`、`peak_rss_mb=1330.5`、日志 kernel 行数=96、`vision_cpu_fp32=True source_match=True`；`/props`+`/v1/models` 全部断言=True。

| 用例 | 输入/模式 | 预期 tokens | 实际 HTTP | 实际 tokens | 有限/L2 范数 | 同源参考余弦 | 门限 | 最大绝对差 | 判定 |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- |
| image-square-only | `{"image": "/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t44a-wemm-gguf-vision/tools/wemm_vision_reference/images/square_gradient_96x96.png"}` | 70 | 200 | 70 | True / 0.999946414 | 0.999949730 | ≥ 0.995 | 0.001220703 | PASS |
| image-wide-text-appended | `{"image": "/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t44a-wemm-gguf-vision/tools/wemm_vision_reference/images/wide_landscape_640x240.jpg", "text": "a` | 177 | 200 | 177 | True / 1.000243269 | 0.999438260 | ≥ 0.995 | 0.003723145 | PASS |
| image-portrait-array-first | `[{"image": "/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t44a-wemm-gguf-vision/tools/wemm_vision_reference/images/portrait_shapes_180x480.webp"}, {"text` | 102 | 200 | 102 | True / 1.000194854 | 0.999890893 | ≥ 0.995 | 0.001525879 | PASS |
| image-asymmetric-explicit-middle | `{"text": "left side <|image|> right side", "image": "/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t44a-wemm-gguf-vision/tools/wemm_vision_reference/imag` | 88 | 200 | 88 | True / 0.999944715 | 0.999793310 | ≥ 0.995 | 0.002441406 | PASS |
| image-large-text-appended | `{"image": "/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t44a-wemm-gguf-vision/tools/wemm_vision_reference/images/large_wide_1024x448.png", "text": "a la` | 466 | 200 | 466 | True / 0.999440867 | 0.999827275 | ≥ 0.995 | 0.002197266 | PASS |

- data URI 对等（image-square-only）：HTTP 200，与本地路径响应逐字节一致=True。

| MRL dimensions（首用例） | 实际宽度 | 实际 tokens | L2 范数 | 对参考前 d 维重归一化余弦 | bf16 精确 | 签名匹配 | 判定 |
| ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| 64 | 64 | 70 | 0.999594859 | 0.999976766 | True | True | PASS |
| 128 | 128 | 70 | 1.000167160 | 0.999975536 | True | True | PASS |
| 256 | 256 | 70 | 1.000238001 | 0.999969142 | True | True | PASS |
| 512 | 512 | 70 | 0.999957626 | 0.999957570 | True | True | PASS |
| 1024 | 1024 | 70 | 0.999946414 | 0.999949730 | True | True | PASS |

- 音频诚实：请求 `{"audio":...}` 实际 HTTP 501，诊断含 audio input is not available=True（不虚报缺失 audio 模态）。
- 拒绝后恢复：远程图片 HTTP 400 且含 remote/never downloads=True；再次发送首图本地请求 HTTP 200 且与首次响应逐字节一致=True。
- 首图单流延迟样本（single-stream cold/warm first image case，n=5）：samples ms=[458.8, 440.0, 431.5, 510.2, 522.4]；p50=458.8 ms，p95=519.9 ms，min=431.5，max=522.4，单流有效吞吐=2.116 req/s。
- 冷启动 SIGTERM exit=0；日志 `/Volumes/外挂/cache/ghostane-t44a-cache/evidence/logs/bf16-text__mmproj-Q4_K_M.cold.log`。

## 拒绝行为（CLI 与真实 HTTP）

| 用例 | 参数 | 预期退出 | 实际退出 | 预期诊断命中 | 判定 |
| --- | --- | ---: | ---: | --- | --- |
| mmproj-as-model-no-text-pack | `--pack-only -m /Volumes/外挂/cache/wemm-gguf-vision/mmproj.gguf --cache-dir /Volumes/外挂/cache/ghostane-t44a-cache/evidence/rejects/cache` | 1 | 1 | True | PASS |
| mmproj-without-model | `--mmproj /Volumes/外挂/cache/wemm-gguf-vision/mmproj.gguf` | 2 | 2 | True | PASS |
| duplicate-mmproj-option | `--pack-only -m /Volumes/外挂/cache/wemm-gguf/generated/language-BF16.gguf --mmproj /Volumes/外挂/cache/wemm-gguf-vision/mmproj.gguf --mmproj /Volumes/外挂/cache/wemm-gguf-vision/mmproj.g` | 2 | 2 | True | PASS |
| missing-mmproj-file | `--pack-only -m /Volumes/外挂/cache/wemm-gguf/generated/language-BF16.gguf --mmproj /Volumes/外挂/cache/ghostane-t44a-cache/evidence/rejects/missing-mmproj.gguf --cache-dir /Volumes/外挂/` | 1 | 1 | True | PASS |
| text-pack-as-mmproj | `--pack-only -m /Volumes/外挂/cache/wemm-gguf/generated/language-BF16.gguf --mmproj /Volumes/外挂/cache/wemm-gguf/generated/language-BF16.gguf --cache-dir /Volumes/外挂/cache/ghostane-t44` | 1 | 1 | True | PASS |
| non-gguf-as-mmproj | `--pack-only -m /Volumes/外挂/cache/wemm-gguf/generated/language-BF16.gguf --mmproj /Volumes/外挂/cache/ghostane-t44a-cache/evidence/rejects/not-gguf.gguf --cache-dir /Volumes/外挂/cache/` | 1 | 1 | True | PASS |
| safetensors-dir-with-mmproj | `-m /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official --mmproj /Volumes/外挂/cache/wemm-gguf-vision/mmproj.gguf` | 1 | 1 | True | PASS |

- 完整派生 mmproj 拒绝矩阵（错误 magic/截断/错 architecture/general.type/projector_type/block_count、缺张量、重复张量、不支持 GGML 类型、形状错误、1-D norm 被量化、额外 `a.audio_proj.weight` 张量等）与 HTTP 拒绝/恢复、文本包无 --mmproj 对照及只读源不变断言见 `docs/evidence/t44a-wemm-gguf-vision.blackbox-tests.txt`（真实 `wemm_vision_gguf_blackbox_tests` 输出）。

## 复现命令与产物

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo -DGHOSTANE_T44A_TEST_CACHE_DIR=/Volumes/外挂/cache/ghostane-t44a-cache/blackbox
cmake --build build --target ghost-ane-embed wemm_vision_gguf_tests wemm_vision_gguf_blackbox_tests wemm_vision_tests wemm_gguf_source_tests model_metadata_tests wemm_tests -j 8
GHOSTANE_T44A_PROBE_MODEL_DIR=/Volumes/外挂/cache/wemm-embedding-omni-0.9B-official \
GHOSTANE_T44A_PROBE_MMPROJ=/Volumes/外挂/cache/wemm-gguf-vision/mmproj.gguf \
GHOSTANE_T44A_PROBE_MMPROJ_Q8_0=/Volumes/外挂/cache/wemm-gguf-vision/mmproj-Q8_0.gguf \
GHOSTANE_T44A_PROBE_MMPROJ_Q4_K_M=/Volumes/外挂/cache/wemm-gguf-vision/mmproj-Q4_K_M.gguf \
./build/wemm_vision_gguf_tests 2>&1 | tee docs/evidence/t44a-wemm-gguf-vision.unit-tests.txt
./build/wemm_vision_gguf_blackbox_tests ./build/ghost-ane-embed tools/t44a_reference/references/WeMM-Embedding-Omni-0.9B-mmproj tools/wemm_vision_reference/images /Volumes/外挂/cache/ghostane-t44a-cache/blackbox 2>&1 | tee docs/evidence/t44a-wemm-gguf-vision.blackbox-tests.txt
# 外部证据采集与渲染命令见 tools/t44a_reference/README.md；采集 JSON/响应/快照见 docs/evidence/t44a-wemm-gguf-vision.*
```

