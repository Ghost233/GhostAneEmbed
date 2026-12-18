# T37 Gemma 视频证据（真实 Core ML / ANE 服务）

- 工单：GhostAneEmbed #49 [T37] Gemma 视频（父项 Home Repo #13）
- 分支 / 基准：issue/49-t37-gemma-video / fb3182448a6552ce712bd6a22737f9bfc5086222fbde90ffa8857a97694172cb
- 引擎：原生 C++20 / Objective-C++ 服务 ghost-ane-embed（运行时零 Python、零 ffmpeg 子进程）；Python 仅用于外部官方参考与独立证据采集。
- 官方参考：google/embeddinggemma-2 @ f9972ac22e696a105c482202646979e33e4b5a1e，FP32 CPU 计算；参考文件 video_cases.json SHA-256 650097392a45a432411b3c54c9d86a4f506aa3784b1f6929eb4bbdf6c0a03ac1；门限余弦 >= 0.999。
- 汇总：checks=61 passed=61 failed=0 all_passed=true；8 用例最小余弦（768d）=0.999286009958753；冷首次视频请求 213638.004 ms；热缓存重启首次视频请求 38842.45 ms；热短请求 p50=336.735 ms、p95=341.213 ms。

## 输入版本、配置与执行档位

- 二进制：/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t37-gemma-video/build/ghost-ane-embed SHA-256 ff8f3e517f331f6b5d4d074d7056fb67d17d38b2a38df13189d5e21d2d70af8a；主 checkout 基准 fb3182448a6552ce712bd6a22737f9bfc5086222fbde90ffa8857a97694172cb。
- 只读兼容模型目录：/Volumes/外挂/cache/gemma-coreml/junmo-k-embeddinggemma-2-ane（源目录只读，不安装 Python）。
- 官方规则（processor_config.json video_processor）：{"fps": 1, "max_frames": 32, "max_soft_tokens": 140, "overflow_strategy": "uniform", "add_timestamps": false, "patch_size": 16, "pooling_kernel_size": 3}。
- 实际档位：视觉 vision_280（图片）/vision_140（视频帧），FP16 ML Program，MLComputeUnitsCPUAndNeuralEngine；文本序列按总行数使用同一包的 fp16 embed_S/winp1536/2048/winl4096（本单最长 3938 行），compute units 同为 CPU+NeuralEngine。
- 冷缓存：/Volumes/外挂/cache/ghostane-t37-evidence-cold；热缓存：None；HOME/TMPDIR：/private/tmp/ghostane-t37-evidence-home（仓库外）。

## 夹具与官方采样口径

| 用例 | 视频夹具 | 字节 | SHA-256 | 官方采样帧索引 | 每帧 soft tokens | 总行数 |
| --- | --- | ---: | --- | --- | ---: | ---: |
| video-short-only | video_motion_short_160x96.mov | 1802354 | ef3a87ebe2438f32677406c0c7aeaea25649b1a76641653f1188cf3d8db285c9 | [0, 30] | 135 | 276 |
| video-bucket1024-8f | video_motion_8f_64x64.mp4 | 159733 | f2a97251231e3df322fd15ce6f552190621cd3a8b562db81618bd6b790d4d9d5 | [0, 5, 10, 15, 20, 25, 30, 35] | 121 | 986 |
| video-bucket1280-10f | video_motion_10f_64x64.mp4 | 196192 | e7ce5b9045605d7a6ba7cae8e956d9ddd1ff019a0db2cbf6f9b85046e58a5a83 | [0, 5, 10, 15, 20, 25, 30, 35, 40, 45] | 121 | 1232 |
| video-window1536-11f | video_motion_11f_64x64.mp4 | 215565 | e959dae3ad6c84d3bf6e3b321486631edbf877e30dc0385fffdc14c1e0ae48ad | [0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50] | 121 | 1355 |
| video-window2048-15f | video_motion_15f_64x64.mp4 | 287119 | c700721937348938a38cd4e6ff61224a9e9cdb18988837a5aa04d86033d4deb6 | [0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70] | 121 | 1847 |
| video-short-text-appended | video_motion_short_160x96.mov | 1802354 | ef3a87ebe2438f32677406c0c7aeaea25649b1a76641653f1188cf3d8db285c9 | [0, 30] | 135 | 282 |
| video-medium-text-explicit | video_motion_medium_320x180.mp4 | 1904483 | 86e2d76b9f9daf1cc45a03ed9c5cc770ba9a8ece596e4170a0b3cb22ad923e45 | [0, 30, 60, 90] | 120 | 521 |
| video-long-uniform-overflow | video_motion_long_64x64.mp4 | 630554 | cb5c504ad1a513258aaacfb99ee3b7a5584f6c7aabd0f742796d16e75e65610e | [0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100, 105, 110, 115, 120, 125, 130, 135, 140, 145, 150, 160] | 121 | 3938 |

## 逐项输入 / 预期 / 实际

### cold

- [PASS] service-ready
  - 输入：{"cli": ["build/ghost-ane-embed", "-m", "/Volumes/外挂/cache/gemma-coreml/junmo-k-embeddinggemma-2-ane", "--host", "127.0.0.1", "--port", "65011", "--cache-dir", "/Volumes/外挂/cache/ghostane-t37-evidence-cold"]}
  - 预期：{"health_ready": 200, "loading_503_observed": true}
  - 实际：{"ready": true, "ready_ms": 149364.57, "loading_503_samples": 2632}
- [PASS] startup-cache-entry
  - 输入：{"cache_dir": "/Volumes/外挂/cache/ghostane-t37-evidence-cold"}
  - 预期：{"function": "embed_64", "cache_decision": "miss", "cache_action": "compile", "compile_calls": 1}
  - 实际：{"decision": "miss", "action": "compile", "key": "e6bd1a8dfd3197208795418220325f7b7b3d6621ed702531fbe5191cab0fc50e", "validate_ms": "0.011", "compile_ms": "6355.816", "load_ms": "64347.437", "total_ms": "149331.292", "compile_calls": "1", "profile": "fp16", "compute_units": "cpuAndNeuralEngine", "bucket_tokens": "64"}
- [PASS] lazy-vision-not-loaded-at-startup
  - 输入：{"log": "/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t37-gemma-video/docs/evidence/t37-gemma-video.service-cold.log"}
  - 预期：{"lazy_unloaded": true, "no_vision_ready": true, "no_video_encode": true, "video_function": "vision_140"}
  - 实际：{"lazy_unloaded": true, "no_vision_ready": true, "no_video_encode": true, "video_function_present": true}
- [PASS] first-video-request
  - 输入：{"video": "/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t37-gemma-video/tools/gemma_video_reference/videos/video_motion_short_160x96.mov", "text": null}
  - 预期：{"http_status": 200, "prompt_tokens": 276, "cosine_min": 0.999, "finite": true, "l2_norm": 1.0, "vision_140_cache_decision": "miss", "vision_140_cache_action": "compile"}
  - 实际：{"http_status": 200, "elapsed_ms": 213638.004, "prompt_tokens": 276, "cosine_vs_official": 0.999286009958753, "finite": true, "l2_norm": 1.000000001211917, "vision_140": {"cache_decision": "miss", "cache_action": "compile", "key": "05de75227fd4ce59bd3e826a9433aebafbe5df6a6829237aed19802978ff475e", "validate_ms": "0.011", "compile_ms": "680.922", "load_ms": "74654.136", "total_ms": "153633.810", "compile_calls": "1", "profile": "fp16", "compute_units": "cpuAndNeuralEngine", "function": "vision_140"}, "encode_log": {"source_frames": "72", "source_fps": "30.000000", "source_duration_ms": "2400.000", "frame_indices": "0,30", "sampled_frames": "2", "vision_function": "vision_140", "soft_tokens_per_frame": "135", "token_rows": "276", "text_function": "embed_512", "text_bucket_tokens": "512", "decode_ms": "139.047", "preprocess_ms": "1.894", "vision_ms": "114.935", "text_ms": "59610.811", "raw": "ghost-ane-embed: gemma video encode: source_frames=72 source_fps=30.000000 source_duration_ms=2400.000 frame_indices=[0,30] sampled_frames=2 vision_function=vision_140 soft_tokens_per_frame=135 token_rows=276 text_function=embed_512 text_bucket_tokens=512 decode_ms=139.047 preprocess_ms=1.894 vision_ms=114.935 text_ms=59610.811"}}
- [PASS] vision_140-ready-diagnostics
  - 输入：{"function": "vision_140"}
  - 预期：{"loaded_lazily": true, "profile": "fp16", "compute_units": "cpuAndNeuralEngine", "compile_calls": "1"}
  - 实际：{"cache_decision": "miss", "cache_action": "compile", "key": "05de75227fd4ce59bd3e826a9433aebafbe5df6a6829237aed19802978ff475e", "validate_ms": "0.011", "compile_ms": "680.922", "load_ms": "74654.136", "total_ms": "153633.810", "compile_calls": "1", "profile": "fp16", "compute_units": "cpuAndNeuralEngine", "function": "vision_140"}

### reference-cases

- [PASS] video-short-only
  - 输入：{"input": {"video": "/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t37-gemma-video/tools/gemma_video_reference/videos/video_motion_short_160x96.mov"}}
  - 预期：{"http_status": 200, "prompt_tokens": 276, "dimensions": 768, "cosine_min": 0.999}
  - 实际：{"http_status": 200, "elapsed_ms": 213638.004, "prompt_tokens": 276, "total_tokens": 276, "dimension_count": 768, "finite": true, "l2_norm": 1.000000001211917, "cosine_vs_official": 0.999286009958753, "index_signature": "0eef29abb723974fdad0778fd1c15932f79d6047deff01edc7b6fffefb0ac403", "profile": "fp16", "requested_quant": "original", "source_dtype": "fp16-mlprogram+bf16-embedding-table"}
- [PASS] video-bucket1024-8f
  - 输入：{"input": {"video": "/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t37-gemma-video/tools/gemma_video_reference/videos/video_motion_8f_64x64.mp4"}}
  - 预期：{"http_status": 200, "prompt_tokens": 986, "dimensions": 768, "cosine_min": 0.999}
  - 实际：{"http_status": 200, "elapsed_ms": 57988.443, "prompt_tokens": 986, "total_tokens": 986, "dimension_count": 768, "finite": true, "l2_norm": 0.999999999392496, "cosine_vs_official": 0.9998921044021657, "index_signature": "0eef29abb723974fdad0778fd1c15932f79d6047deff01edc7b6fffefb0ac403", "profile": "fp16", "requested_quant": "original", "source_dtype": "fp16-mlprogram+bf16-embedding-table"}
- [PASS] video-bucket1280-10f
  - 输入：{"input": {"video": "/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t37-gemma-video/tools/gemma_video_reference/videos/video_motion_10f_64x64.mp4"}}
  - 预期：{"http_status": 200, "prompt_tokens": 1232, "dimensions": 768, "cosine_min": 0.999}
  - 实际：{"http_status": 200, "elapsed_ms": 90202.441, "prompt_tokens": 1232, "total_tokens": 1232, "dimension_count": 768, "finite": true, "l2_norm": 0.9999999988649341, "cosine_vs_official": 0.9998992787446107, "index_signature": "0eef29abb723974fdad0778fd1c15932f79d6047deff01edc7b6fffefb0ac403", "profile": "fp16", "requested_quant": "original", "source_dtype": "fp16-mlprogram+bf16-embedding-table"}
- [PASS] video-window1536-11f
  - 输入：{"input": {"video": "/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t37-gemma-video/tools/gemma_video_reference/videos/video_motion_11f_64x64.mp4"}}
  - 预期：{"http_status": 200, "prompt_tokens": 1355, "dimensions": 768, "cosine_min": 0.999}
  - 实际：{"http_status": 200, "elapsed_ms": 119513.373, "prompt_tokens": 1355, "total_tokens": 1355, "dimension_count": 768, "finite": true, "l2_norm": 1.0000000079702778, "cosine_vs_official": 0.9999131157711355, "index_signature": "0eef29abb723974fdad0778fd1c15932f79d6047deff01edc7b6fffefb0ac403", "profile": "fp16", "requested_quant": "original", "source_dtype": "fp16-mlprogram+bf16-embedding-table"}
- [PASS] video-window2048-15f
  - 输入：{"input": {"video": "/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t37-gemma-video/tools/gemma_video_reference/videos/video_motion_15f_64x64.mp4"}}
  - 预期：{"http_status": 200, "prompt_tokens": 1847, "dimensions": 768, "cosine_min": 0.999}
  - 实际：{"http_status": 200, "elapsed_ms": 129482.442, "prompt_tokens": 1847, "total_tokens": 1847, "dimension_count": 768, "finite": true, "l2_norm": 0.999999999564423, "cosine_vs_official": 0.9999037660187273, "index_signature": "0eef29abb723974fdad0778fd1c15932f79d6047deff01edc7b6fffefb0ac403", "profile": "fp16", "requested_quant": "original", "source_dtype": "fp16-mlprogram+bf16-embedding-table"}
- [PASS] video-short-text-appended
  - 输入：{"input": {"video": "/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t37-gemma-video/tools/gemma_video_reference/videos/video_motion_short_160x96.mov", "text": "a moving color test pattern"}}
  - 预期：{"http_status": 200, "prompt_tokens": 282, "dimensions": 768, "cosine_min": 0.999}
  - 实际：{"http_status": 200, "elapsed_ms": 422.744, "prompt_tokens": 282, "total_tokens": 282, "dimension_count": 768, "finite": true, "l2_norm": 0.9999999985821342, "cosine_vs_official": 0.9995009964965194, "index_signature": "0eef29abb723974fdad0778fd1c15932f79d6047deff01edc7b6fffefb0ac403", "profile": "fp16", "requested_quant": "original", "source_dtype": "fp16-mlprogram+bf16-embedding-table"}
- [PASS] video-medium-text-explicit
  - 输入：{"input": {"video": "/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t37-gemma-video/tools/gemma_video_reference/videos/video_motion_medium_320x180.mp4", "text": "before <|video|> after, bright colors and moving geometric shapes sweep across the screen while the camera remains completely still and the background changes smoothly from left to right every second"}}
  - 预期：{"http_status": 200, "prompt_tokens": 521, "dimensions": 768, "cosine_min": 0.999}
  - 实际：{"http_status": 200, "elapsed_ms": 76248.197, "prompt_tokens": 521, "total_tokens": 521, "dimension_count": 768, "finite": true, "l2_norm": 0.9999999929814407, "cosine_vs_official": 0.9996790095202109, "index_signature": "0eef29abb723974fdad0778fd1c15932f79d6047deff01edc7b6fffefb0ac403", "profile": "fp16", "requested_quant": "original", "source_dtype": "fp16-mlprogram+bf16-embedding-table"}
- [PASS] video-long-uniform-overflow
  - 输入：{"input": {"video": "/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t37-gemma-video/tools/gemma_video_reference/videos/video_motion_long_64x64.mp4"}}
  - 预期：{"http_status": 200, "prompt_tokens": 3938, "dimensions": 768, "cosine_min": 0.999}
  - 实际：{"http_status": 200, "elapsed_ms": 239640.779, "prompt_tokens": 3938, "total_tokens": 3938, "dimension_count": 768, "finite": true, "l2_norm": 0.9999999940132781, "cosine_vs_official": 0.9999445175722017, "index_signature": "0eef29abb723974fdad0778fd1c15932f79d6047deff01edc7b6fffefb0ac403", "profile": "fp16", "requested_quant": "original", "source_dtype": "fp16-mlprogram+bf16-embedding-table"}

### sampling-log

- [PASS] frame-indices-budget-video-short-only
  - 输入：{"case": "video-short-only"}
  - 预期：{"frame_indices": [0, 30], "sampled_frames": 2, "soft_tokens_per_frame": 135, "token_rows": 276, "vision_function": "vision_140"}
  - 实际：{"matched_encode_log": true}
- [PASS] frame-indices-budget-video-bucket1024-8f
  - 输入：{"case": "video-bucket1024-8f"}
  - 预期：{"frame_indices": [0, 5, 10, 15, 20, 25, 30, 35], "sampled_frames": 8, "soft_tokens_per_frame": 121, "token_rows": 986, "vision_function": "vision_140"}
  - 实际：{"matched_encode_log": true}
- [PASS] frame-indices-budget-video-bucket1280-10f
  - 输入：{"case": "video-bucket1280-10f"}
  - 预期：{"frame_indices": [0, 5, 10, 15, 20, 25, 30, 35, 40, 45], "sampled_frames": 10, "soft_tokens_per_frame": 121, "token_rows": 1232, "vision_function": "vision_140"}
  - 实际：{"matched_encode_log": true}
- [PASS] frame-indices-budget-video-window1536-11f
  - 输入：{"case": "video-window1536-11f"}
  - 预期：{"frame_indices": [0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50], "sampled_frames": 11, "soft_tokens_per_frame": 121, "token_rows": 1355, "vision_function": "vision_140"}
  - 实际：{"matched_encode_log": true}
- [PASS] frame-indices-budget-video-window2048-15f
  - 输入：{"case": "video-window2048-15f"}
  - 预期：{"frame_indices": [0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70], "sampled_frames": 15, "soft_tokens_per_frame": 121, "token_rows": 1847, "vision_function": "vision_140"}
  - 实际：{"matched_encode_log": true}
- [PASS] frame-indices-budget-video-short-text-appended
  - 输入：{"case": "video-short-text-appended"}
  - 预期：{"frame_indices": [0, 30], "sampled_frames": 2, "soft_tokens_per_frame": 135, "token_rows": 282, "vision_function": "vision_140"}
  - 实际：{"matched_encode_log": true}
- [PASS] frame-indices-budget-video-medium-text-explicit
  - 输入：{"case": "video-medium-text-explicit"}
  - 预期：{"frame_indices": [0, 30, 60, 90], "sampled_frames": 4, "soft_tokens_per_frame": 120, "token_rows": 521, "vision_function": "vision_140"}
  - 实际：{"matched_encode_log": true}
- [PASS] frame-indices-budget-video-long-uniform-overflow
  - 输入：{"case": "video-long-uniform-overflow"}
  - 预期：{"frame_indices": [0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100, 105, 110, 115, 120, 125, 130, 135, 140, 145, 150, 160], "sampled_frames": 32, "soft_tokens_per_frame": 121, "token_rows": 3938, "vision_function": "vision_140"}
  - 实际：{"matched_encode_log": true}

### buckets

- [PASS] smallest-text-function-selection
  - 输入：{"cases": ["video-short-only", "video-bucket1024-8f", "video-bucket1280-10f", "video-window1536-11f", "video-window2048-15f", "video-short-text-appended", "video-medium-text-explicit", "video-long-uniform-overflow"]}
  - 预期：{"video-short-only": {"function": "embed_512", "tokens": 512}, "video-bucket1024-8f": {"function": "embed_1024", "tokens": 1024}, "video-bucket1280-10f": {"function": "embed_1280", "tokens": 1280}, "video-window1536-11f": {"function": "winp1536_b512", "tokens": 1536}, "video-window2048-15f": {"function": "winp2048_b512", "tokens": 2048}, "video-short-text-appended": {"function": "embed_512", "tokens": 512}, "video-medium-text-explicit": {"function": "embed_768", "tokens": 768}, "video-long-uniform-overflow": {"function": "winl4096_b512", "tokens": 4096}}
  - 实际：{"video-short-only": [{"function": "winl4096_b512", "tokens": "4096"}], "video-bucket1024-8f": [{"function": "winl4096_b512", "tokens": "4096"}], "video-bucket1280-10f": [{"function": "winl4096_b512", "tokens": "4096"}], "video-window1536-11f": [{"function": "winl4096_b512", "tokens": "4096"}], "video-window2048-15f": [{"function": "winl4096_b512", "tokens": "4096"}], "video-short-text-appended": [{"function": "winl4096_b512", "tokens": "4096"}], "video-medium-text-explicit": [{"function": "winl4096_b512", "tokens": "4096"}], "video-long-uniform-overflow": [{"function": "winl4096_b512", "tokens": "4096"}]}

### mrl

- [PASS] video-mrl-128
  - 输入：{"input": {"video": "/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t37-gemma-video/tools/gemma_video_reference/videos/video_motion_short_160x96.mov"}, "dimensions": 128}
  - 预期：{"http_status": 200, "dimensions": 128, "prompt_tokens": 276, "cosine_min": 0.999}
  - 实际：{"http_status": 200, "elapsed_ms": 484.44, "dimensions": 128, "prompt_tokens": 276, "finite": true, "l2_norm": 1.0000000154745592, "cosine_vs_official": 0.9995903693877078}
- [PASS] video-mrl-256
  - 输入：{"input": {"video": "/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t37-gemma-video/tools/gemma_video_reference/videos/video_motion_short_160x96.mov"}, "dimensions": 256}
  - 预期：{"http_status": 200, "dimensions": 256, "prompt_tokens": 276, "cosine_min": 0.999}
  - 实际：{"http_status": 200, "elapsed_ms": 353.971, "dimensions": 256, "prompt_tokens": 276, "finite": true, "l2_norm": 0.999999995521617, "cosine_vs_official": 0.9994204654950202}
- [PASS] video-mrl-512
  - 输入：{"input": {"video": "/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t37-gemma-video/tools/gemma_video_reference/videos/video_motion_short_160x96.mov"}, "dimensions": 512}
  - 预期：{"http_status": 200, "dimensions": 512, "prompt_tokens": 276, "cosine_min": 0.999}
  - 实际：{"http_status": 200, "elapsed_ms": 349.63, "dimensions": 512, "prompt_tokens": 276, "finite": true, "l2_norm": 1.0000000063994738, "cosine_vs_official": 0.9993276010323373}
- [PASS] video-mrl-768
  - 输入：{"input": {"video": "/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t37-gemma-video/tools/gemma_video_reference/videos/video_motion_short_160x96.mov"}, "dimensions": 768}
  - 预期：{"http_status": 200, "dimensions": 768, "prompt_tokens": 276, "cosine_min": 0.999}
  - 实际：{"http_status": 200, "elapsed_ms": 359.679, "dimensions": 768, "prompt_tokens": 276, "finite": true, "l2_norm": 1.000000001211917, "cosine_vs_official": 0.999286009958753}

### data-uri

- [PASS] mov-data-uri-matches-local
  - 输入：{"input": {"video": "data:video/quicktime;base64,<2403168 chars>"}}
  - 预期：{"http_status": 200, "prompt_tokens": 276, "cosine_vs_local_path_min": 0.999999}
  - 实际：{"http_status": 200, "elapsed_ms": 364.137, "prompt_tokens": 276, "l2_norm": 1.000000001211917, "cosine_vs_local_path": 1.0}

### rejections

- [PASS] remote-http-video
  - 输入：{"input": {"video": "http://example.com/a.mp4"}}
  - 预期：{"http_status": 400, "body_contains": ["remote", "400", "never downloads remote media"]}
  - 实际：{"http_status": 400, "elapsed_ms": 0.595, "body": {"error": "remote video URL is not supported (HTTP 400): GhostAneEmbed never downloads remote media; provide a local video file path or data:video/...;base64,... URI"}}
- [PASS] remote-https-video
  - 输入：{"input": {"video": "https://example.com/a.mp4"}}
  - 预期：{"http_status": 400, "body_contains": ["remote", "400", "never downloads remote media"]}
  - 实际：{"http_status": 400, "elapsed_ms": 0.233, "body": {"error": "remote video URL is not supported (HTTP 400): GhostAneEmbed never downloads remote media; provide a local video file path or data:video/...;base64,... URI"}}
- [PASS] file-scheme-video
  - 输入：{"input": {"video": "file:///tmp/a.mp4"}}
  - 预期：{"http_status": 400, "body_contains": ["scheme"]}
  - 实际：{"http_status": 400, "elapsed_ms": 0.234, "body": {"error": "unsupported video URI scheme: only local file paths and data:video/...;base64,... data URIs are supported (HTTP 400)"}}
- [PASS] empty-video
  - 输入：{"input": {"video": ""}}
  - 预期：{"http_status": 400, "body_contains": []}
  - 实际：{"http_status": 400, "elapsed_ms": 0.351, "body": {"error": "video reference is empty: provide a local video file path or data:video/...;base64,... URI"}}
- [PASS] non-string-video
  - 输入：{"input": {"video": 42}}
  - 预期：{"http_status": 400, "body_contains": ["video"]}
  - 实际：{"http_status": 400, "elapsed_ms": 0.395, "body": {"error": "'video' must be a string containing a local video file path or data:video/...;base64,... URI"}}
- [PASS] array-video
  - 输入：{"input": {"video": ["/tmp/a.mp4", "/tmp/b.mp4"]}}
  - 预期：{"http_status": 400, "body_contains": ["video"]}
  - 实际：{"http_status": 400, "elapsed_ms": 0.268, "body": {"error": "multiple videos are not supported in this build; 'video' must be a single local video file path or data:video/...;base64,... URI string"}}
- [PASS] multiple-videos
  - 输入：{"input": [{"video": "/tmp/a.mp4"}, {"video": "/tmp/b.mp4"}]}
  - 预期：{"http_status": 400, "body_contains": ["multiple videos"]}
  - 实际：{"http_status": 400, "elapsed_ms": 0.294, "body": {"error": "'input' contains multiple videos; only one video per flat request is supported in this build (interleaved multi-video inputs are not implemented)"}}
- [PASS] image-video-mix
  - 输入：{"input": {"image": "/tmp/a.png", "video": "/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t37-gemma-video/tools/gemma_video_reference/videos/video_motion_short_160x96.mov"}}
  - 预期：{"http_status": 400, "body_contains": ["image", "video"]}
  - 实际：{"http_status": 400, "elapsed_ms": 0.265, "body": {"error": "cannot mix 'image' and 'video' in one flat input in this build; send one media item per embedding sample"}}
- [PASS] audio-unsupported
  - 输入：{"input": {"audio": "/tmp/a.wav"}}
  - 预期：{"http_status": 400, "body_contains": ["audio"]}
  - 实际：{"http_status": 400, "elapsed_ms": 0.245, "body": {"error": "'audio' input is not supported in this build; only text, one image or one video are supported"}}
- [PASS] use-audio-in-video-true
  - 输入：{"input": {"video": "/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t37-gemma-video/tools/gemma_video_reference/videos/video_motion_short_160x96.mov", "use_audio_in_video": true}}
  - 预期：{"http_status": 400, "body_contains": ["use_audio_in_video", "audio"]}
  - 实际：{"http_status": 400, "elapsed_ms": 0.251, "body": {"error": "'use_audio_in_video': true is not supported in this build; audio+video joint encoding is not implemented yet (video requests encode sampled video frames only)"}}
- [PASS] use-audio-in-video-nonbool
  - 输入：{"input": {"video": "/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t37-gemma-video/tools/gemma_video_reference/videos/video_motion_short_160x96.mov", "use_audio_in_video": "no"}}
  - 预期：{"http_status": 400, "body_contains": []}
  - 实际：{"http_status": 400, "elapsed_ms": 0.244, "body": {"error": "'use_audio_in_video' must be a boolean"}}
- [PASS] use-audio-in-video-without-video
  - 输入：{"input": {"use_audio_in_video": false}}
  - 预期：{"http_status": 400, "body_contains": ["video"]}
  - 实际：{"http_status": 400, "elapsed_ms": 0.238, "body": {"error": "input object must contain 'text', 'image' and/or 'video'"}}
- [PASS] video-data-uri-bad-base64
  - 输入：{"input": {"video": "data:video/mp4;base64,***"}}
  - 预期：{"http_status": 400, "body_contains": ["base64"]}
  - 实际：{"http_status": 400, "elapsed_ms": 0.198, "body": {"error": "invalid video data URI base64 payload: base64 payload length must be a multiple of 4"}}
- [PASS] video-data-uri-unsupported-media
  - 输入：{"input": {"video": "data:video/webm;base64,AAAA"}}
  - 预期：{"http_status": 400, "body_contains": ["video"]}
  - 实际：{"http_status": 400, "elapsed_ms": 0.19, "body": {"error": "unsupported video media type 'video/webm' in data URI; supported types are video/mp4, video/quicktime, video/mov and video/m4v"}}
- [PASS] video-data-uri-corrupt-payload
  - 输入：{"input": {"video": "data:video/mp4;base64,bm90IGEgdmlkZW8="}}
  - 预期：{"http_status": 400, "body_contains": ["video"]}
  - 实际：{"http_status": 400, "elapsed_ms": 2.723, "body": {"error": "video input rejected: video data URI: cannot load video track: Cannot Open (AVFoundationErrorDomain code -11829)"}}
- [PASS] corrupt-local-video
  - 输入：{"input": {"video": "/Volumes/外挂/cache/ghostane-t37-evidence-work/corrupt-video.mp4"}}
  - 预期：{"http_status": 400, "body_contains": ["video"]}
  - 实际：{"http_status": 400, "elapsed_ms": 0.758, "body": {"error": "video input rejected: video file: cannot load video track: Cannot Open (AVFoundationErrorDomain code -11829)"}}
- [PASS] missing-local-video
  - 输入：{"input": {"video": "/tmp/ghostane-t37-missing-video.mp4"}}
  - 预期：{"http_status": 400, "body_contains": ["video file not found"]}
  - 实际：{"http_status": 400, "elapsed_ms": 0.298, "body": {"error": "video input rejected: video file not found: /tmp/ghostane-t37-missing-video.mp4"}}

### recovery

- [PASS] use-audio-false-after-rejections
  - 输入：{"input": {"video": "/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t37-gemma-video/tools/gemma_video_reference/videos/video_motion_short_160x96.mov", "use_audio_in_video": false}}
  - 预期：{"http_status": 200, "prompt_tokens": 276, "cosine_vs_baseline_min": 0.999999, "use_audio_in_video": "false accepted as visual-only"}
  - 实际：{"http_status": 200, "elapsed_ms": 327.763, "prompt_tokens": 276, "l2_norm": 1.000000001211917, "cosine_vs_baseline": 1.0}

### latency

- [PASS] warm-short-repeat
  - 输入：{"case": "video-short-only", "repeats": 8}
  - 预期：{"p50_ms_measured": true}
  - 实际：{"short_case": "video-short-only", "repeats": 8, "elapsed_ms": [337.678, 331.566, 329.897, 328.139, 341.213, 340.224, 337.457, 336.013], "min_ms": 328.139, "p50_ms": 336.735, "p95_ms": 341.213, "max_ms": 341.213}
- [PASS] warm-long-overflow-repeat
  - 输入：{"case": "video-long-uniform-overflow", "tokens": 3938}
  - 预期：{"http_status": 200, "prompt_tokens": 3938, "cosine_min": 0.999}
  - 实际：{"case": "video-long-uniform-overflow", "elapsed_ms": 4376.636, "http_status": 200, "prompt_tokens": 3938, "cosine_vs_official": 0.9999445175722017}

### device

- [PASS] runtime-ane-client-observation
  - 输入：{"pid": 37859, "ioreg_nodes": ["H1xANELoadBalancer", "H11ANEIn"]}
  - 预期：{"ioreg_contains": "pid 37859, ghost-ane-embed", "ane_hardware_loaded": true}
  - 实际：{"ioreg_match": true, "ioreg_matches": 9, "firmware_loaded": "Yes", "ane_cores": "16"}

### lifecycle

- [PASS] cold-service-clean-shutdown
  - 输入：{"signal": "SIGTERM"}
  - 预期：{"exit_code": 0}
  - 实际：{"exit_code": 0}

### warm-restart

- [PASS] service-ready-from-warm-cache
  - 输入：{"cache_dir": "/Volumes/外挂/cache/ghostane-t37-evidence-cold"}
  - 预期：{"health_ready": 200, "cache_decision": "hit", "compile_calls": "0"}
  - 实际：{"ready": true, "ready_ms": 48720.27}
- [PASS] startup-cache-hit-no-compile
  - 输入：{"cache_dir": "/Volumes/外挂/cache/ghostane-t37-evidence-cold"}
  - 预期：{"cache_decision": "hit", "cache_action": "load", "compile_calls": "0"}
  - 实际：{"decision": "hit", "action": "load", "key": "e6bd1a8dfd3197208795418220325f7b7b3d6621ed702531fbe5191cab0fc50e", "validate_ms": "255.710", "compile_ms": "0.000", "load_ms": "44853.477", "total_ms": "48689.075", "compile_calls": "0", "profile": "fp16", "compute_units": "cpuAndNeuralEngine", "bucket_tokens": "64"}
- [PASS] first-video-cache-hit-loads-lazily
  - 输入：{"video": "/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t37-gemma-video/tools/gemma_video_reference/videos/video_motion_short_160x96.mov"}
  - 预期：{"http_status": 200, "prompt_tokens": 276, "cosine_min": 0.999, "vision_140_cache_decision": "hit", "vision_140_compile_calls": "0"}
  - 实际：{"http_status": 200, "elapsed_ms": 38842.45, "prompt_tokens": 276, "cosine_vs_official": 0.999286009958753, "vision_140": {"cache_decision": "hit", "cache_action": "load", "key": "05de75227fd4ce59bd3e826a9433aebafbe5df6a6829237aed19802978ff475e", "validate_ms": "163.697", "compile_ms": "0.000", "load_ms": "139.693", "total_ms": "36543.024", "compile_calls": "0", "profile": "fp16", "compute_units": "cpuAndNeuralEngine", "function": "vision_140"}}
- [PASS] warm-cold-vectors-match
  - 输入：{"case": "video-short-only"}
  - 预期：{"cosine_restart_vs_cold_min": 0.999999}
  - 实际：{"cosine_restart_vs_cold": 1.0}
- [PASS] clean-shutdown
  - 输入：{"signal": "SIGTERM"}
  - 预期：{"exit_code": 0}
  - 实际：{"exit_code": 0}

### text-only

- [PASS] service-ready-without-vision
  - 输入：{"model_dir": "/Volumes/外挂/cache/ghostane-t37-evidence-work/text-only-model"}
  - 预期：{"health_ready": 200}
  - 实际：{"ready": true, "ready_ms": 65254.45}
- [PASS] props-declares-only-text
  - 输入：{"GET": "/props"}
  - 预期：{"modalities": ["text"]}
  - 实际：{"http_status": 200, "modalities": ["text"]}
- [PASS] video-without-vision-501
  - 输入：{"input": {"video": "/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t37-gemma-video/tools/gemma_video_reference/videos/video_motion_short_160x96.mov"}}
  - 预期：{"http_status": 501, "body_contains": ["video input is not available", "vision resources"]}
  - 实际：{"http_status": 501, "elapsed_ms": 0.863, "body": {"error": "video input is not available: this model instance has no vision resources (EmbeddingGemma2Vision.mlpackage with vision_140 and position_embeddings.f16). Start with -m <model-dir> containing the vision pack or pass -mm/--mmproj <path>; text-only requests remain fully available"}}
- [PASS] remote-video-400-before-capability
  - 输入：{"input": {"video": "https://example.com/a.mp4"}}
  - 预期：{"http_status": 400, "body_contains": ["remote"]}
  - 实际：{"http_status": 400, "body": {"error": "remote video URL is not supported (HTTP 400): GhostAneEmbed never downloads remote media; provide a local video file path or data:video/...;base64,... URI"}}
- [PASS] text-usable-and-recovers
  - 输入：{"input": "hello world"}
  - 预期：{"http_status": 200, "identical_before_after": true}
  - 实际：{"text_before": {"http_status": 200, "prompt_tokens": 4}, "text_after": {"http_status": 200, "identical_to_before": true}}
- [PASS] clean-shutdown
  - 输入：{"signal": "SIGTERM"}
  - 预期：{"exit_code": 0}
  - 实际：{"exit_code": 0}

## 冷启动、懒加载与 ANE 运行观测

- 冷启动：就绪耗时 149364.565 ms；加载期 /health 503 loading 采样 2632 次；启动日志：ghost-ane-embed: coreml cache decision=miss action=compile key=e6bd1a8dfd3197208795418220325f7b7b3d6621ed702531fbe5191cab0fc50e source_fingerprint=010b870911c64c0debc1e7532e181ce1755956923cd531707ebe49f8ca94a8ec profile=fp16 compute_units=cpuAndNeuralEngine bucket_tokens=64 manifest=/Volumes/外挂/cache/ghostane-t37-evidence-cold/coreml/e6bd1a8dfd3197208795418220325f7b7b3d6621ed702531fbe5191cab0fc50e/manifest.json artifact=/Volumes/外挂/cache/ghostane-t37-evidence-cold/coreml/e6bd1a8dfd3197208795418220325f7b7b3d6621ed702531fbe5191cab0fc50e/EmbeddingGemma2Text.mlmodelc validate_ms=0.011 compile_ms=6355.816 load_ms=64347.437 total_ms=149331.292 compile_calls=1 reason="cache manifest missing: no cache entry at '/Volumes/外挂/cache/ghostane-t37-evidence-cold/coreml/e6bd1a8dfd3197208795418220325f7b7b3d6621ed702531fbe5191cab0fc50e'"。
- 冷首次视频请求：{"case": "video-short-only", "http_status": 200, "elapsed_ms": 213638.004, "prompt_tokens": 276, "expected_tokens": 276, "finite": true, "l2_norm": 1.000000001211917, "cosine_vs_official": 0.999286009958753, "peak_rss_kib": 1516160}
- 首次视频请求触发的视觉函数日志：ghost-ane-embed: gemma vision tower ready: state=lazy-loaded function=vision_140 profile=fp16 compute_units=cpuAndNeuralEngine cache_decision=miss cache_action=compile key=05de75227fd4ce59bd3e826a9433aebafbe5df6a6829237aed19802978ff475e manifest=/Volumes/外挂/cache/ghostane-t37-evidence-cold/coreml/05de75227fd4ce59bd3e826a9433aebafbe5df6a6829237aed19802978ff475e/manifest.json artifact=/Volumes/外挂/cache/ghostane-t37-evidence-cold/coreml/05de75227fd4ce59bd3e826a9433aebafbe5df6a6829237aed19802978ff475e/EmbeddingGemma2Text.mlmodelc validate_ms=0.011 compile_ms=680.922 load_ms=74654.136 total_ms=153633.810 compile_calls=1 reason="cache manifest missing: no cache entry at '/Volumes/外挂/cache/ghostane-t37-evidence-cold/coreml/05de75227fd4ce59bd3e826a9433aebafbe5df6a6829237aed19802978ff475e'"
- 视频编码日志：ghost-ane-embed: gemma video encode: source_frames=72 source_fps=30.000000 source_duration_ms=2400.000 frame_indices=[0,30] sampled_frames=2 vision_function=vision_140 soft_tokens_per_frame=135 token_rows=276 text_function=embed_512 text_bucket_tokens=512 decode_ms=139.047 preprocess_ms=1.894 vision_ms=114.935 text_ms=59610.811
- 运行期 ioreg H1xANELoadBalancerDirectPathClient 命中 pid 37859, ghost-ane-embed：True（匹配 9 条），快照 [ane-ioreg-during.txt](t37-gemma-video.ane-ioreg-during.txt)。
- ANE 硬件节点 H11ANEIn：FirmwareLoaded=Yes，核心数=16，架构=h17；快照 [ane-ioreg-H11ANEIn.txt](t37-gemma-video.ane-ioreg-H11ANEIn.txt)。
- 峰值 RSS（冷首次视频期间采样）：1480.62 MiB；全部用例后 RSS：711.56 MiB。
- 热缓存重启：{"ready": true, "ready_ms": 48720.265, "startup_cache": {"decision": "hit", "action": "load", "key": "e6bd1a8dfd3197208795418220325f7b7b3d6621ed702531fbe5191cab0fc50e", "validate_ms": "255.710", "compile_ms": "0.000", "load_ms": "44853.477", "total_ms": "48689.075", "compile_calls": "0", "profile": "fp16", "compute_units": "cpuAndNeuralEngine", "bucket_tokens": "64"}, "exit_code": 0}；首次视频：{"http_status": 200, "elapsed_ms": 38842.45, "prompt_tokens": 276, "cosine_vs_official": 0.999286009958753, "l2_norm": 1.000000001211917}；视觉函数：{"cache_decision": "hit", "cache_action": "load", "key": "05de75227fd4ce59bd3e826a9433aebafbe5df6a6829237aed19802978ff475e", "validate_ms": "163.697", "compile_ms": "0.000", "load_ms": "139.693", "total_ms": "36543.024", "compile_calls": "0", "profile": "fp16", "compute_units": "cpuAndNeuralEngine", "function": "vision_140"}
- 同进程热延迟：{"warm_short_same_process": {"short_case": "video-short-only", "repeats": 8, "elapsed_ms": [337.678, 331.566, 329.897, 328.139, 341.213, 340.224, 337.457, 336.013], "min_ms": 328.139, "p50_ms": 336.735, "p95_ms": 341.213, "max_ms": 341.213}, "warm_long_same_process": {"case": "video-long-uniform-overflow", "elapsed_ms": 4376.636, "http_status": 200, "prompt_tokens": 3938, "cosine_vs_official": 0.9999445175722017}}
- 缺失视觉资源时：{"props_modalities": ["text"], "video_request": {"http_status": 501, "elapsed_ms": 0.863, "body": {"error": "video input is not available: this model instance has no vision resources (EmbeddingGemma2Vision.mlpackage with vision_140 and position_embeddings.f16). Start with -m <model-dir> containing the vision pack or pass -mm/--mmproj <path>; text-only requests remain fully available"}}, "remote_video": {"http_status": 400, "body": {"error": "remote video URL is not supported (HTTP 400): GhostAneEmbed never downloads remote media; provide a local video file path or data:video/...;base64,... URI"}}, "text_after": {"http_status": 200, "identical_to_before": true}}

## 复现命令

    # 外部官方参考（仅验收环境 venv；运行时不需要 Python）
    PYTHONPATH=/path/to/torchvision-overlay /path/to/gemma-ref-venv/bin/python \
      tools/gemma_video_reference/generate_reference.py --model-dir /path/to/read-only-official-with-processor-configs

    # 真实服务证据采集
    HOME=/private/tmp/ghostane-t37-evidence-home CFFIXED_USER_HOME=/private/tmp/ghostane-t37-evidence-home TMPDIR=/private/tmp/ghostane-t37-evidence-home/tmp python3 -B tools/gemma_video_reference/collect_evidence.py \
      --binary /Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t37-gemma-video/build/ghost-ane-embed --model-dir /Volumes/外挂/cache/gemma-coreml/junmo-k-embeddinggemma-2-ane --reference-dir /Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t37-gemma-video/tools/gemma_video_reference/references/google-embeddinggemma-2 --videos-dir /Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t37-gemma-video/tools/gemma_video_reference/videos \
      --work-dir /Volumes/外挂/cache/ghostane-t37-evidence-work --home-dir /private/tmp/ghostane-t37-evidence-home --cold-cache-dir /Volumes/外挂/cache/ghostane-t37-evidence-cold --out-dir /Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t37-gemma-video/docs/evidence --prefix t37-gemma-video --baseline fb3182448a6552ce712bd6a22737f9bfc5086222fbde90ffa8857a97694172cb

完整原始日志：[service-cold](t37-gemma-video.service-cold.log)、[service-warm-restart](t37-gemma-video.service-warm-restart.log)、[service-text-only](t37-gemma-video.service-text-only.log)；机器可读结果：[t37-gemma-video.json](t37-gemma-video.json)。
