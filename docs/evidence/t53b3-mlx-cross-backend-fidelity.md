# T53b3 MLX 跨后端保真联验证据（真实 Core ML EmbeddingGemma 2 + 私有 ANE WeMM-Embedding-Omni-0.9B，零 Python 原生反量化）

- 工单：Ghost233/GhostAneEmbed#74 [T53b3] MLX 跨后端保真联验（父项 Ghost233/Ghost233HomeRepo#13；用户故事 10、13）
- 分支：`issue/74-t53b3-mlx-cross-backend-fidelity`（隔离 worktree，未自行提交，由 lead 统一核验/合入）
- 采集时间（UTC）：2026-12-19T15:46:39Z；采集耗时：346.243 s
- 主机：arm64 / macOS-27.2.1-arm64-arm-64bit / hw.model=Mac17,8 / macOS 27.2.1 / 内存 68719476736 字节
- 引擎 binary：`/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t53b3-mlx-cross-backend-fidelity/build/ghost-ane-embed`，SHA-256 `a9b8b2cfa4b677e3c9bc5e488f8ea413e8fdec6369233da48d9f22f91c4cec24`；`otool -L` 见 [otool-L](t53b3-mlx-cross-backend-fidelity.otool-L.txt)，contains_python=False、links_AppleNeuralEngine=False。运行时零 Python/MLX 依赖；Python 仅用于外部参考生成与证据采集。
- 外部采集器：`tools/t53b3_reference/collect_evidence.py`（纯标准库驱动真实进程 CLI/HTTP；不进入构建/运行路径）；独立契约校验器 `tools/t53b3_reference/verify_checks.py`；机器可读证据 `t53b3-mlx-cross-backend-fidelity.json`（含完整实际向量、逐项预期/实际/检查与日志路径）。

## 1. 输入版本、配置与只读性

两后端、六族只读 MLX 源（每族均含已接通的 affine / MXFP4-MXFP8 / NVFP4；NVFP4 含 plain、global_scale 与 mixed 覆盖）逐源重放；每源均由其对应外部参考生成器产出同源 CPU FP32 反量化参考。源目录全程只读，采集器在运行前后逐文件记录 inode/mode/bytes/mtime_ns/SHA-256。

| 模型/后端 | 族 | 源清单 manifest（SHA-256） | 外部同源参考（SHA-256） | 参考生成器 | 先前导入证据 | formal 源 | diagnostic 源 | 官方基线自检 min cos |
| --- | --- | --- | --- | --- | --- | --- | --- | ---: |
| gemma / coreml | affine | `/Volumes/外挂/cache/gemma-mlx-affine/manifest.json` (`793ca84390036497`) | `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t53b3-mlx-cross-backend-fidelity/tools/t17_reference/references/google-embeddinggemma-2/mlx_affine_cases.json` (`d06dfd60bc5be6a1`) | `tools/t17_reference/generate_reference.py` | `t17-mlx-affine-import` | uniform-2bit-g64, uniform-3bit-g64, uniform-4bit-g64, uniform-5bit-g64, uniform-6bit-g64, uniform-8bit-g64, mixed-overrides | — | 1.000000000000 |
| gemma / coreml | mxfp | `/Volumes/外挂/cache/gemma-mlx-mxfp/manifest.json` (`47561c1ef4161856`) | `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t53b3-mlx-cross-backend-fidelity/tools/t18a_reference/references/google-embeddinggemma-2/mlx_mxfp_cases.json` (`61f89ed7e9e1b8c8`) | `tools/t18a_reference/generate_reference.py` | `t18a-mlx-mxfp-import` | uniform-mxfp4-g32, uniform-mxfp8-g32, mixed-overrides | — | 1.000000000000 |
| gemma / coreml | nvfp4 | `/Volumes/外挂/cache/gemma-mlx-nvfp4/manifest.json` (`61d9466268bec99f`) | `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t53b3-mlx-cross-backend-fidelity/tools/t18b_reference/references/google-embeddinggemma-2/mlx_nvfp4_cases.json` (`166ef09e71ea8ac5`) | `tools/t18b_reference/generate_reference.py` | `t18b-mlx-nvfp4-import` | uniform-nvfp4-g16, uniform-nvfp4-g16-global-scale, mixed-overrides | — | 1.000000000000 |
| wemm / private-ane | affine | `/Volumes/外挂/cache/wemm-mlx-affine/manifest.json` (`ece1897aea7ce7c9`) | `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t53b3-mlx-cross-backend-fidelity/tools/t27_reference/references/WeMM-Embedding-Omni-0.9B/mlx_affine_cases.json` (`6b66c34f51b8f72a`) | `tools/t27_reference/generate_reference.py` | `t27-wemm-mlx-text-pack` | uniform-3bit-g64, uniform-4bit-g64, uniform-5bit-g64, uniform-6bit-g64, uniform-8bit-g64, mixed-overrides | uniform-2bit-g64 | 1.000000000000 |
| wemm / private-ane | mxfp | `/Volumes/外挂/cache/wemm-mlx-mxfp/manifest.json` (`95f59a5987baf98c`) | `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t53b3-mlx-cross-backend-fidelity/tools/t53b1_reference/references/WeMM-Embedding-Omni-0.9B/mlx_mxfp_cases.json` (`ce26b99c894f43fa`) | `tools/t53b1_reference/generate_reference.py` | `t53b1-wemm-mxfp-import` | uniform-mxfp4-g32, uniform-mxfp8-g32, mixed-overrides | — | 1.000000000000 |
| wemm / private-ane | nvfp4 | `/Volumes/外挂/cache/wemm-mlx-nvfp4/manifest.json` (`c7204d61d7cf28fa`) | `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t53b3-mlx-cross-backend-fidelity/tools/t53b2_reference/references/WeMM-Embedding-Omni-0.9B/mlx_nvfp4_cases.json` (`3570a033602f37ba`) | `tools/t53b2_reference/generate_reference.py` | `t53b2-wemm-nvfp4-import` | uniform-nvfp4-g16, uniform-nvfp4-g16-global-scale, mixed-overrides | — | 1.000000000000 |

- 官方模型版本：EmbeddingGemma 2 `google/embeddinggemma-2` @ `f9972ac22e696a105c482202646979e33e4b5a1e`；WeMM-Embedding-Omni-0.9B `tencent/WeMM-Embedding-Omni-0.9B` @ `027287f57de3d701f73361bfd35a141c997ebd81`。两者官方基线版本与官方输入哈希沿用 T03/T19 及对应导入证据；本次重放读取的每个只读源目录逐文件哈希与源清单一致。
- 共同验收口径：以真实 `ghost-ane-embed` 进程的 CLI/HTTP 为入口；参考向量与 ANE 硬件跟踪由外部独立采集；单进程只服务一个模型；两后端均只读源、不修改源目录、不要求用户安装 Python。

## 2. 独立同源参考与判定门限

| 模型 | 输出维度 / MRL 维度 | 归一化与池化 | 同源参考口径 | 向量门限 |
| --- | --- | --- | --- | --- |
| EmbeddingGemma 2（Core ML） | 768；MRL [128, 256, 512, 768]（4 维 IndexSignature） | mean pooling + l2（MRL 取前 d 维再 L2 归一化） | same-source-cpu-fp32-dequantized-pytorch；9 条输入，官方 CPU FP32 前向 + 真实 token 均值池化/L2 | 每条每个维度：有限值、|L2 norm−1|≤0.005、同源余弦≥0.995、token 精确一致 |
| WeMM-Embedding-Omni-0.9B（私有 ANE） | 1024；MRL [64, 128, 256, 512, 1024]（5 维 IndexSignature） | last + bf16_prefix | same-source-cpu-fp32-dequantized-pytorch；3 条输入，官方 CPU FP32 前向 + bf16_prefix MRL 池化 | 每条每个维度：有限值、|L2 norm−1|≤0.005、同源余弦≥0.995、token 精确一致 |

- 两后端共用 T17/T18a/T18b 原生量化解码：affine（2/3/4/5/6/8-bit，group_size 32/64/128，q*scale+bias）、MXFP4/MXFP8（OCP E2M1/E4M3FN × UE8M0，每 32 列共享尺度，无 biases）、NVFP4（E2M1 × E4M3FN 每 16 列组尺度，可选 F32 scalar global_scale/(448*6)，无 biases）。每个源的分组、尺度、张量形状/dtype 与逐模块模式均由 `verify_checks.py` 从 `config.json` 与源 safetensors header 独立推导，再与引擎产物逐项核对。
- 官方高精度参考余弦仅作对照记录，不作已量化源门槛（已量化源存在自身量化损失）；验收门限为各模型自己的同源 CPU FP32 反量化参考 ≥0.995。

## 3. 跨后端总览

| 模型 | 计算后端 | 实际 profile / source_dtype / weight_conversion 规则 | formal 源冷/热就绪 | 冷/热向量通过 | 冷/热同源余弦最小 | 官方余弦最小（对照） | 冷热最大绝对差 | 缓存 key 全唯一 | 4/5 维签名按维度全唯一 | 结果 |
| --- | --- | --- | --- | --- | --- | ---: | ---: | --- | --- | --- |
| EmbeddingGemma 2 | Core ML ML Program | `profile=effective_profile=fp16`；source_dtype `mlx-*`；weight_conversion `<source_dtype>-to-coreml-fp16+bf16-embedding-table` | 13/13 冷，13/13 热 | 13/585，13/585 | 0.999392344 / 0.999392344 | 0.589283432 | 0.000000000 | True | True | **PASS** |
| WeMM-Embedding-Omni-0.9B | private ANE MIL/IOSurface trunk (24 layers) + CPU FP32 aux | `profile=effective_profile=ane-fp16+cpu-fp32`；source_dtype `mlx-*`；weight_conversion `<source_dtype>-dequant-to-cpu-fp32-then-ane-fp16`（纯 affine 固定 `mlx-affine-dequant-to-cpu-fp32-then-ane-fp16`） | 12/12 冷，12/12 热 | 12/180，12/180 | 0.999798213 / 0.999798213 | 0.855781669 | 0.000000000 | True | True | **PASS** |

### 3.1 跨后端边界核对

| 边界项 | EmbeddingGemma 2（Core ML） | WeMM-Embedding-Omni-0.9B（私有 ANE） | 核对结果 |
| --- | --- | --- | --- |
| 缓存目录根 | `/Volumes/外挂/cache/ghostane-t53b3-cache/gemma`（`coreml/<cache_key>/`） | `/Volumes/外挂/cache/ghostane-t53b3-cache/wemm`（`wemm-ane-fp16/<cache_key>/` + `index-<sha256>.json`） | 根目录不同=True；cache key 交集=[] |
| 实际档位字符串 | requested_quant=`original`（隔离验证另测 `fp16`）；profile/effective_profile=`fp16`；source_dtype 按有效量化方案分类 | requested_quant=`original`（隔离验证另测 `fp16`）；profile/effective_profile=`ane-fp16+cpu-fp32`；source_dtype 按有效量化方案分类 | 每源 /props、/v1/models、/v1/embeddings 与冷/热日志逐项一致 |
| IndexSignature 维度集 | 4 维：['128', '256', '512', '768'] | 5 维：['64', '128', '256', '512', '1024'] | 每维独立按 preimage 重算并与实际逐项比对 |
| IndexSignature preimage | `GhostAneEmbed|index-signature-v1|model=embeddinggemma-2|dimensions=<d>|normalization=l2|weight_source_sha256=<生成产物指纹>|profile=fp16|compute_units=cpuAndNeuralEngine`；显式 fp16 追加 `|requested_quant=fp16` | `GhostAneEmbed|index-signature-v1|model=wemm-embedding-omni-0.9b|dimensions=<d>|normalization=bf16_prefix|weight_source_sha256=<只读源文件指纹>|profile=ane-fp16+cpu-fp32|compute_units=privateANE+CPU|source_dtype=<source_dtype>`；显式 fp16 追加 `|requested_quant=fp16` | 两模型各自按自身契约独立重算一致；本后端全部源、全部 MRL 维度签名均唯一（见 4 节）；两模型不共享索引空间 |
| NVFP4 + global_scale 报告口径 | `conversion_report.source_details.schemes` 将 plain 与 global_scale 的 NVFP4 都归入 `nvfp4-g16`，另以 `nvfp4_global_scale_modules` 与逐模块 `has_global_scale` 记录全局尺度 | manifest 逐模块记录 `global_scale`；独立审计按 `nvfp4-g16+global_scale` 单独计数 | 口径差异仅存在于报告聚合字段；两后端逐模块 global_scale 存在性、F32 标量形状、尺度/分组与向量结果均逐项一致，无需回修 |
| 量化报告与缓存审计 | manifest/report/文件 SHA/元数据/签名逐源 PASS | manifest/index/kernel blob/元数据/签名逐源 PASS | 见第 4 节逐源审计 |

### 3.2 逐源缓存隔离（source_dtype 与量化方案）

**EmbeddingGemma 2（Core ML ML Program）**：13 条 formal 缓存条目，cache key 全唯一=True；source_dtype 集合=`mlx-affine-2bit-g64`, `mlx-affine-3bit-g64`, `mlx-affine-4bit-g64`, `mlx-affine-5bit-g64`, `mlx-affine-6bit-g64`, `mlx-affine-8bit-g64`, `mlx-affine-mixed`, `mlx-mxfp-mixed`, `mlx-mxfp4-g32`, `mlx-mxfp8-g32`, `mlx-nvfp4-g16`, `mlx-nvfp4-mixed`；每维签名全唯一=True。

| 源条目 | source_dtype | cache_key | 缓存条目 |
| --- | --- | --- | --- |
| `gemma-affine-mixed-overrides` | `mlx-affine-mixed` | `e005b122e5ebfb3e778b2cb8fd412142e2ae458b4b009a79756e11c41845ead9` | `/Volumes/外挂/cache/ghostane-t53b3-cache/gemma/coreml/e005b122e5ebfb3e778b2cb8fd412142e2ae458b4b009a79756e11c41845ead9` |
| `gemma-affine-uniform-2bit-g64` | `mlx-affine-2bit-g64` | `fbaeaa74e0cb2a8805fb21617a0d79ca1c3e9253fcb981e8c4940e0bfed2760e` | `/Volumes/外挂/cache/ghostane-t53b3-cache/gemma/coreml/fbaeaa74e0cb2a8805fb21617a0d79ca1c3e9253fcb981e8c4940e0bfed2760e` |
| `gemma-affine-uniform-3bit-g64` | `mlx-affine-3bit-g64` | `6cfa19f40beebac315d5aabff29bfc17549d04770ca8e56a52aaa1d3416fa318` | `/Volumes/外挂/cache/ghostane-t53b3-cache/gemma/coreml/6cfa19f40beebac315d5aabff29bfc17549d04770ca8e56a52aaa1d3416fa318` |
| `gemma-affine-uniform-4bit-g64` | `mlx-affine-4bit-g64` | `c21c303fc67ba9bd3ace1756491d354098ceeda441b09b0654293f30407a9b64` | `/Volumes/外挂/cache/ghostane-t53b3-cache/gemma/coreml/c21c303fc67ba9bd3ace1756491d354098ceeda441b09b0654293f30407a9b64` |
| `gemma-affine-uniform-5bit-g64` | `mlx-affine-5bit-g64` | `b6d8a1ae5377a35bcaad2eebe73e3e42805b782cf8e616fd3653a50730614cac` | `/Volumes/外挂/cache/ghostane-t53b3-cache/gemma/coreml/b6d8a1ae5377a35bcaad2eebe73e3e42805b782cf8e616fd3653a50730614cac` |
| `gemma-affine-uniform-6bit-g64` | `mlx-affine-6bit-g64` | `83d15b01b404470a71792a5dfa8639417703756d730518e204f85f1c96d91cb5` | `/Volumes/外挂/cache/ghostane-t53b3-cache/gemma/coreml/83d15b01b404470a71792a5dfa8639417703756d730518e204f85f1c96d91cb5` |
| `gemma-affine-uniform-8bit-g64` | `mlx-affine-8bit-g64` | `13e1e5a8be8d145b246505acadf9b9a2b9202a373c1c27f7f2f5f22368008693` | `/Volumes/外挂/cache/ghostane-t53b3-cache/gemma/coreml/13e1e5a8be8d145b246505acadf9b9a2b9202a373c1c27f7f2f5f22368008693` |
| `gemma-mxfp-mixed-overrides` | `mlx-mxfp-mixed` | `f9ec1f02b6e5b56b8cdcf2cb9f3108b570c8d9aa3d6a52ba83d925aca804deee` | `/Volumes/外挂/cache/ghostane-t53b3-cache/gemma/coreml/f9ec1f02b6e5b56b8cdcf2cb9f3108b570c8d9aa3d6a52ba83d925aca804deee` |
| `gemma-mxfp-uniform-mxfp4-g32` | `mlx-mxfp4-g32` | `caf39e5d14841694d859574f47fe5edca076ad80b97d6a4c22d24e13647d0414` | `/Volumes/外挂/cache/ghostane-t53b3-cache/gemma/coreml/caf39e5d14841694d859574f47fe5edca076ad80b97d6a4c22d24e13647d0414` |
| `gemma-mxfp-uniform-mxfp8-g32` | `mlx-mxfp8-g32` | `bbff55e6489192f56f5f093ea3a21fcd8d79e17292dbe732acdc6eaa144dbc52` | `/Volumes/外挂/cache/ghostane-t53b3-cache/gemma/coreml/bbff55e6489192f56f5f093ea3a21fcd8d79e17292dbe732acdc6eaa144dbc52` |
| `gemma-nvfp4-mixed-overrides` | `mlx-nvfp4-mixed` | `0bc5e160cc881b4eb0526e91ae5a0697d3637baa8054e680e5bb517666893011` | `/Volumes/外挂/cache/ghostane-t53b3-cache/gemma/coreml/0bc5e160cc881b4eb0526e91ae5a0697d3637baa8054e680e5bb517666893011` |
| `gemma-nvfp4-uniform-nvfp4-g16` | `mlx-nvfp4-g16` | `dfec63d381fd291057e490716349033e5104e07f186f959591f6b149baac080d` | `/Volumes/外挂/cache/ghostane-t53b3-cache/gemma/coreml/dfec63d381fd291057e490716349033e5104e07f186f959591f6b149baac080d` |
| `gemma-nvfp4-uniform-nvfp4-g16-global-scale` | `mlx-nvfp4-g16` | `8caf6c33acd780ab95f1fcb28721b1dfbc7ed69f087b17739c74329ca413f616` | `/Volumes/外挂/cache/ghostane-t53b3-cache/gemma/coreml/8caf6c33acd780ab95f1fcb28721b1dfbc7ed69f087b17739c74329ca413f616` |

**WeMM-Embedding-Omni-0.9B（private ANE MIL/IOSurface trunk (24 layers) + CPU FP32 aux）**：12 条 formal 缓存条目，cache key 全唯一=True；source_dtype 集合=`mlx-affine-3bit-g64`, `mlx-affine-4bit-g64`, `mlx-affine-5bit-g64`, `mlx-affine-6bit-g64`, `mlx-affine-8bit-g64`, `mlx-affine-mixed`, `mlx-mxfp-mixed`, `mlx-mxfp4-g32`, `mlx-mxfp8-g32`, `mlx-nvfp4-g16`, `mlx-nvfp4-mixed`；每维签名全唯一=True。

| 源条目 | source_dtype | cache_key | 缓存条目 |
| --- | --- | --- | --- |
| `wemm-affine-mixed-overrides` | `mlx-affine-mixed` | `ac3d1644082eae6e435815609cd4c5618f497b40421696fe675f362a14046bf6` | `/Volumes/外挂/cache/ghostane-t53b3-cache/wemm/wemm-ane-fp16/ac3d1644082eae6e435815609cd4c5618f497b40421696fe675f362a14046bf6` |
| `wemm-affine-uniform-3bit-g64` | `mlx-affine-3bit-g64` | `f8e9b2b3517cc8b61c68735a82337562f4bb2fb9237c6977fa97119777edd5c2` | `/Volumes/外挂/cache/ghostane-t53b3-cache/wemm/wemm-ane-fp16/f8e9b2b3517cc8b61c68735a82337562f4bb2fb9237c6977fa97119777edd5c2` |
| `wemm-affine-uniform-4bit-g64` | `mlx-affine-4bit-g64` | `425c866464232614dfcc363ef8134694293736c31bfb6994937be5f826111558` | `/Volumes/外挂/cache/ghostane-t53b3-cache/wemm/wemm-ane-fp16/425c866464232614dfcc363ef8134694293736c31bfb6994937be5f826111558` |
| `wemm-affine-uniform-5bit-g64` | `mlx-affine-5bit-g64` | `b53eaf4a2c065884591e04828f6dbb9aeadca9a44928ae47145f87289af1b458` | `/Volumes/外挂/cache/ghostane-t53b3-cache/wemm/wemm-ane-fp16/b53eaf4a2c065884591e04828f6dbb9aeadca9a44928ae47145f87289af1b458` |
| `wemm-affine-uniform-6bit-g64` | `mlx-affine-6bit-g64` | `f248358ed3d14728a0f42cc85ccf2dc32f9e2efe2a72a89c68f165891cf472dd` | `/Volumes/外挂/cache/ghostane-t53b3-cache/wemm/wemm-ane-fp16/f248358ed3d14728a0f42cc85ccf2dc32f9e2efe2a72a89c68f165891cf472dd` |
| `wemm-affine-uniform-8bit-g64` | `mlx-affine-8bit-g64` | `8a7ba5a12a1d4b60b020f1738b4b12fc3b6f24a140233d40e0c3adab6e42103f` | `/Volumes/外挂/cache/ghostane-t53b3-cache/wemm/wemm-ane-fp16/8a7ba5a12a1d4b60b020f1738b4b12fc3b6f24a140233d40e0c3adab6e42103f` |
| `wemm-mxfp-mixed-overrides` | `mlx-mxfp-mixed` | `4af0e3b0fc456abb6ae9e17e047195ee8f15043b5aaed41552f8fdfc4b14d5ec` | `/Volumes/外挂/cache/ghostane-t53b3-cache/wemm/wemm-ane-fp16/4af0e3b0fc456abb6ae9e17e047195ee8f15043b5aaed41552f8fdfc4b14d5ec` |
| `wemm-mxfp-uniform-mxfp4-g32` | `mlx-mxfp4-g32` | `4538cbb9db50ef3c749c744dea4dd28b9a8d084954743bbe9fc71404df1306f2` | `/Volumes/外挂/cache/ghostane-t53b3-cache/wemm/wemm-ane-fp16/4538cbb9db50ef3c749c744dea4dd28b9a8d084954743bbe9fc71404df1306f2` |
| `wemm-mxfp-uniform-mxfp8-g32` | `mlx-mxfp8-g32` | `28fbeb9fb1bd2e724ce5d93224fc134459f316ff2c6687fada04dc54e2be5014` | `/Volumes/外挂/cache/ghostane-t53b3-cache/wemm/wemm-ane-fp16/28fbeb9fb1bd2e724ce5d93224fc134459f316ff2c6687fada04dc54e2be5014` |
| `wemm-nvfp4-mixed-overrides` | `mlx-nvfp4-mixed` | `56c8007ec3d1acbb2962b50ac4cea56732a6334f0db21167dd4d97dee8827b0d` | `/Volumes/外挂/cache/ghostane-t53b3-cache/wemm/wemm-ane-fp16/56c8007ec3d1acbb2962b50ac4cea56732a6334f0db21167dd4d97dee8827b0d` |
| `wemm-nvfp4-uniform-nvfp4-g16` | `mlx-nvfp4-g16` | `f67184242e7edeb40492a5e4679c78d0e6a772cdc968a9bff9a3e995a5178aae` | `/Volumes/外挂/cache/ghostane-t53b3-cache/wemm/wemm-ane-fp16/f67184242e7edeb40492a5e4679c78d0e6a772cdc968a9bff9a3e995a5178aae` |
| `wemm-nvfp4-uniform-nvfp4-g16-global-scale` | `mlx-nvfp4-g16` | `f44131dcae93faf7fbab2dc8f00ff12d5007f4ba1dd33f22ff3bec80750b506d` | `/Volumes/外挂/cache/ghostane-t53b3-cache/wemm/wemm-ane-fp16/f44131dcae93faf7fbab2dc8f00ff12d5007f4ba1dd33f22ff3bec80750b506d` |

### 3.3 逐源 4/5 维 IndexSignature（预期=实际）

**EmbeddingGemma 2**（4 维）

| 源条目 | source_dtype | d=128 | d=256 | d=512 | d=768 | 结果 |
| --- | --- | --- | --- | --- | --- | --- |
| `gemma-affine-mixed-overrides` | `None` | `1734d17c5ae2` = `1734d17c5ae2` OK | `30d5b1690493` = `30d5b1690493` OK | `156df28d7157` = `156df28d7157` OK | `4f6dfc41111d` = `4f6dfc41111d` OK | **PASS** |
| `gemma-affine-uniform-2bit-g64` | `None` | `d4fd0e9ded19` = `d4fd0e9ded19` OK | `e24df039547b` = `e24df039547b` OK | `a59403b478f1` = `a59403b478f1` OK | `a8c6c648df36` = `a8c6c648df36` OK | **PASS** |
| `gemma-affine-uniform-3bit-g64` | `None` | `ca91fc2f7eeb` = `ca91fc2f7eeb` OK | `be6ea73c7957` = `be6ea73c7957` OK | `951d198c30de` = `951d198c30de` OK | `11d31f919ea1` = `11d31f919ea1` OK | **PASS** |
| `gemma-affine-uniform-4bit-g64` | `None` | `0c5402d9e649` = `0c5402d9e649` OK | `41fa4b2e0b6e` = `41fa4b2e0b6e` OK | `3828f0936b25` = `3828f0936b25` OK | `e4fc443d67db` = `e4fc443d67db` OK | **PASS** |
| `gemma-affine-uniform-5bit-g64` | `None` | `360d567a068c` = `360d567a068c` OK | `2a826a768e37` = `2a826a768e37` OK | `5596f4b0f985` = `5596f4b0f985` OK | `ad6483b9f9be` = `ad6483b9f9be` OK | **PASS** |
| `gemma-affine-uniform-6bit-g64` | `None` | `74f2b6663073` = `74f2b6663073` OK | `af1b361ae8be` = `af1b361ae8be` OK | `3c35fcf0541e` = `3c35fcf0541e` OK | `0c7b8659de2e` = `0c7b8659de2e` OK | **PASS** |
| `gemma-affine-uniform-8bit-g64` | `None` | `7438f3cfd0b7` = `7438f3cfd0b7` OK | `26ed7a7c5939` = `26ed7a7c5939` OK | `9ed84b7d19b9` = `9ed84b7d19b9` OK | `b8923eab8536` = `b8923eab8536` OK | **PASS** |
| `gemma-mxfp-mixed-overrides` | `None` | `6bb77c86e950` = `6bb77c86e950` OK | `9ea5c3aca090` = `9ea5c3aca090` OK | `fb08556f29b7` = `fb08556f29b7` OK | `d3913c3e7a63` = `d3913c3e7a63` OK | **PASS** |
| `gemma-mxfp-uniform-mxfp4-g32` | `None` | `053e1c9381ba` = `053e1c9381ba` OK | `f633853b2865` = `f633853b2865` OK | `cbdea76457fd` = `cbdea76457fd` OK | `22584f076cee` = `22584f076cee` OK | **PASS** |
| `gemma-mxfp-uniform-mxfp8-g32` | `None` | `dc55a0f95bd3` = `dc55a0f95bd3` OK | `f0e20d8c7f43` = `f0e20d8c7f43` OK | `190e0e2d2d30` = `190e0e2d2d30` OK | `813b03912dee` = `813b03912dee` OK | **PASS** |
| `gemma-nvfp4-mixed-overrides` | `None` | `4c3949354dc6` = `4c3949354dc6` OK | `448183d93f74` = `448183d93f74` OK | `ebf72370776e` = `ebf72370776e` OK | `39b14c8a12dc` = `39b14c8a12dc` OK | **PASS** |
| `gemma-nvfp4-uniform-nvfp4-g16` | `None` | `3280385700bd` = `3280385700bd` OK | `1bb67cc8e3bd` = `1bb67cc8e3bd` OK | `50372247faed` = `50372247faed` OK | `263fb3821159` = `263fb3821159` OK | **PASS** |
| `gemma-nvfp4-uniform-nvfp4-g16-global-scale` | `None` | `7e30bd81d202` = `7e30bd81d202` OK | `02cbdb1b3d5b` = `02cbdb1b3d5b` OK | `69722168fb52` = `69722168fb52` OK | `b06b8fb86504` = `b06b8fb86504` OK | **PASS** |

**WeMM-Embedding-Omni-0.9B**（5 维）

| 源条目 | source_dtype | d=64 | d=128 | d=256 | d=512 | d=1024 | 结果 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `wemm-affine-mixed-overrides` | `None` | `58fa9e5dc86e` = `58fa9e5dc86e` OK | `b1919cab72ef` = `b1919cab72ef` OK | `3bc01fa00bd4` = `3bc01fa00bd4` OK | `db88bfc20796` = `db88bfc20796` OK | `e86a2794f0ac` = `e86a2794f0ac` OK | **PASS** |
| `wemm-affine-uniform-3bit-g64` | `None` | `acd3d5ff4e86` = `acd3d5ff4e86` OK | `89098cdd686d` = `89098cdd686d` OK | `a44ed3ff73d1` = `a44ed3ff73d1` OK | `3ac75d3a278d` = `3ac75d3a278d` OK | `cae92d95bac8` = `cae92d95bac8` OK | **PASS** |
| `wemm-affine-uniform-4bit-g64` | `None` | `fe52ffdc1220` = `fe52ffdc1220` OK | `ffd6ce5ddb9a` = `ffd6ce5ddb9a` OK | `a9f50f88dd57` = `a9f50f88dd57` OK | `0cdd2ea96250` = `0cdd2ea96250` OK | `65963aa3a0db` = `65963aa3a0db` OK | **PASS** |
| `wemm-affine-uniform-5bit-g64` | `None` | `21212d09ebba` = `21212d09ebba` OK | `0fc11a315d86` = `0fc11a315d86` OK | `60e9632886a2` = `60e9632886a2` OK | `6cc950c288c8` = `6cc950c288c8` OK | `f3d3b1ad2c7a` = `f3d3b1ad2c7a` OK | **PASS** |
| `wemm-affine-uniform-6bit-g64` | `None` | `f7cbf09b305e` = `f7cbf09b305e` OK | `4113fddb66e3` = `4113fddb66e3` OK | `2d309250c61a` = `2d309250c61a` OK | `3a9c28498076` = `3a9c28498076` OK | `76227f718138` = `76227f718138` OK | **PASS** |
| `wemm-affine-uniform-8bit-g64` | `None` | `69d53286c8aa` = `69d53286c8aa` OK | `756a1b78be20` = `756a1b78be20` OK | `52409b53be0c` = `52409b53be0c` OK | `939329fc6af3` = `939329fc6af3` OK | `38f150b39784` = `38f150b39784` OK | **PASS** |
| `wemm-mxfp-mixed-overrides` | `None` | `6f5568ec03ba` = `6f5568ec03ba` OK | `dd1c17ca1dbb` = `dd1c17ca1dbb` OK | `8062e6f6bdb3` = `8062e6f6bdb3` OK | `1ec9767f3ce0` = `1ec9767f3ce0` OK | `5b7d7b2f43a6` = `5b7d7b2f43a6` OK | **PASS** |
| `wemm-mxfp-uniform-mxfp4-g32` | `None` | `e726087fddbb` = `e726087fddbb` OK | `ecc6a900a3ba` = `ecc6a900a3ba` OK | `d42115427c21` = `d42115427c21` OK | `dc1f5dcb3c43` = `dc1f5dcb3c43` OK | `39c59f66666c` = `39c59f66666c` OK | **PASS** |
| `wemm-mxfp-uniform-mxfp8-g32` | `None` | `40ad241f19fd` = `40ad241f19fd` OK | `bd0b8cf837b9` = `bd0b8cf837b9` OK | `6c5785672660` = `6c5785672660` OK | `904ebc3231c2` = `904ebc3231c2` OK | `13f24c1166cd` = `13f24c1166cd` OK | **PASS** |
| `wemm-nvfp4-mixed-overrides` | `None` | `8d19c0234558` = `8d19c0234558` OK | `5ddf4952c15e` = `5ddf4952c15e` OK | `061d41290352` = `061d41290352` OK | `b66856fd62ec` = `b66856fd62ec` OK | `0b03064fb24c` = `0b03064fb24c` OK | **PASS** |
| `wemm-nvfp4-uniform-nvfp4-g16` | `None` | `559e0d5c3b7e` = `559e0d5c3b7e` OK | `83c9d6389040` = `83c9d6389040` OK | `d243b8554d66` = `d243b8554d66` OK | `e4058c9bf1af` = `e4058c9bf1af` OK | `fbca0b2765c6` = `fbca0b2765c6` OK | **PASS** |
| `wemm-nvfp4-uniform-nvfp4-g16-global-scale` | `None` | `e84fcb7068cf` = `e84fcb7068cf` OK | `c9155295f483` = `c9155295f483` OK | `6c774c0a358a` = `6c774c0a358a` OK | `94d28249c5aa` = `94d28249c5aa` OK | `a1033618f536` = `a1033618f536` OK | **PASS** |

## 4. 正式源逐项验收（输入、预期、实际；冷/热一致）

### 4.1 EmbeddingGemma 2 · Core ML ML Program

- 设备与执行分布：ANE via CoreML (compute_units=cpuAndNeuralEngine); external IOReg H1xANELoadBalancer attribution
- 实际档位：profile=fp16；compute_units=cpuAndNeuralEngine；MRL=[128, 256, 512, 768]

#### 源级汇总

| 源 | source_dtype | 量化/高精度 | schemes（配置推导） | 冷就绪 ms | 热就绪 ms | 冷 cache 转换/编译 ms | 热 cache 命中/编译 calls | cache_key | 同源余弦 min 冷/热 | 冷热 max diff | manifest/report/文件/元数据审计 | 4 维签名 | 源只读 | 结果 |
| --- | --- | --- | --- | ---: | ---: | --- | --- | --- | ---: | ---: | --- | --- | --- | --- |
| `gemma-affine-mixed-overrides` | `mlx-affine-mixed` | 216 / 3 | 2bit-g128×1, 2bit-g32×1, 3bit-g32×1, 4bit-g128×1, 4bit-g64×206, 5bit-g32×1, 6bit-g128×1, 6bit-g32×2, 8bit-g128×2 | 26035.9 | 1517.7 | 转换 1996.794 ms / 编译 477.469 ms | hit / compile_calls=0 | `e005b122e5ebfb3e778b2cb8fd412142e2ae458b4b009a79756e11c41845ead9` | 0.999985547 / 0.999985547 | 0.000000000 | PASS | PASS | True | **PASS** |
| `gemma-affine-uniform-2bit-g64` | `mlx-affine-2bit-g64` | 219 / 0 | 2bit-g64×219 | 25173.2 | 1263.7 | 转换 2471.780 ms / 编译 468.865 ms | hit / compile_calls=0 | `fbaeaa74e0cb2a8805fb21617a0d79ca1c3e9253fcb981e8c4940e0bfed2760e` | 0.999392344 / 0.999392344 | 0.000000000 | PASS | PASS | True | **PASS** |
| `gemma-affine-uniform-3bit-g64` | `mlx-affine-3bit-g64` | 219 / 0 | 3bit-g64×219 | 27211.3 | 1376.9 | 转换 2197.266 ms / 编译 433.693 ms | hit / compile_calls=0 | `6cfa19f40beebac315d5aabff29bfc17549d04770ca8e56a52aaa1d3416fa318` | 0.999980304 / 0.999980304 | 0.000000000 | PASS | PASS | True | **PASS** |
| `gemma-affine-uniform-4bit-g64` | `mlx-affine-4bit-g64` | 219 / 0 | 4bit-g64×219 | 26192.1 | 1378.1 | 转换 2491.217 ms / 编译 554.342 ms | hit / compile_calls=0 | `c21c303fc67ba9bd3ace1756491d354098ceeda441b09b0654293f30407a9b64` | 0.999987807 / 0.999987807 | 0.000000000 | PASS | PASS | True | **PASS** |
| `gemma-affine-uniform-5bit-g64` | `mlx-affine-5bit-g64` | 219 / 0 | 5bit-g64×219 | 26918.1 | 1372.2 | 转换 2169.797 ms / 编译 454.248 ms | hit / compile_calls=0 | `b6d8a1ae5377a35bcaad2eebe73e3e42805b782cf8e616fd3653a50730614cac` | 0.999979179 / 0.999979179 | 0.000000000 | PASS | PASS | True | **PASS** |
| `gemma-affine-uniform-6bit-g64` | `mlx-affine-6bit-g64` | 219 / 0 | 6bit-g64×219 | 26831.5 | 1417.6 | 转换 2264.792 ms / 编译 516.219 ms | hit / compile_calls=0 | `83d15b01b404470a71792a5dfa8639417703756d730518e204f85f1c96d91cb5` | 0.999980403 / 0.999980403 | 0.000000000 | PASS | PASS | True | **PASS** |
| `gemma-affine-uniform-8bit-g64` | `mlx-affine-8bit-g64` | 219 / 0 | 8bit-g64×219 | 26591.7 | 1419.3 | 转换 2247.879 ms / 编译 473.277 ms | hit / compile_calls=0 | `13e1e5a8be8d145b246505acadf9b9a2b9202a373c1c27f7f2f5f22368008693` | 0.999980514 / 0.999980514 | 0.000000000 | PASS | PASS | True | **PASS** |
| `gemma-mxfp-mixed-overrides` | `mlx-mxfp-mixed` | 216 / 3 | 4bit-g128×1, 4bit-g32×1, 4bit-g64×1, 6bit-g64×1, 8bit-g128×1, mxfp4-g32×207, mxfp8-g32×4 | 25526.3 | 1397.3 | 转换 2035.295 ms / 编译 503.201 ms | hit / compile_calls=0 | `f9ec1f02b6e5b56b8cdcf2cb9f3108b570c8d9aa3d6a52ba83d925aca804deee` | 0.999984466 / 0.999984466 | 0.000000000 | PASS | PASS | True | **PASS** |
| `gemma-mxfp-uniform-mxfp4-g32` | `mlx-mxfp4-g32` | 219 / 0 | mxfp4-g32×219 | 26767.0 | 1456.6 | 转换 2331.620 ms / 编译 526.511 ms | hit / compile_calls=0 | `caf39e5d14841694d859574f47fe5edca076ad80b97d6a4c22d24e13647d0414` | 0.999990961 / 0.999990961 | 0.000000000 | PASS | PASS | True | **PASS** |
| `gemma-mxfp-uniform-mxfp8-g32` | `mlx-mxfp8-g32` | 219 / 0 | mxfp8-g32×219 | 26979.0 | 1428.7 | 转换 2213.750 ms / 编译 471.436 ms | hit / compile_calls=0 | `bbff55e6489192f56f5f093ea3a21fcd8d79e17292dbe732acdc6eaa144dbc52` | 0.999984851 / 0.999984851 | 0.000000000 | PASS | PASS | True | **PASS** |
| `gemma-nvfp4-mixed-overrides` | `mlx-nvfp4-mixed` | 216 / 3 | 4bit-g128×1, 4bit-g32×1, 4bit-g64×1, 6bit-g64×1, 8bit-g128×1, mxfp4-g32×2, mxfp8-g32×3, nvfp4-g16×205, nvfp4-g16+global_scale×1 | 25083.3 | 1374.7 | 转换 1932.474 ms / 编译 447.752 ms | hit / compile_calls=0 | `0bc5e160cc881b4eb0526e91ae5a0697d3637baa8054e680e5bb517666893011` | 0.999991058 / 0.999991058 | 0.000000000 | PASS | PASS | True | **PASS** |
| `gemma-nvfp4-uniform-nvfp4-g16` | `mlx-nvfp4-g16` | 219 / 0 | nvfp4-g16×219 | 24852.2 | 1313.8 | 转换 2055.553 ms / 编译 433.355 ms | hit / compile_calls=0 | `dfec63d381fd291057e490716349033e5104e07f186f959591f6b149baac080d` | 0.999990924 / 0.999990924 | 0.000000000 | PASS | PASS | True | **PASS** |
| `gemma-nvfp4-uniform-nvfp4-g16-global-scale` | `mlx-nvfp4-g16` | 219 / 0 | nvfp4-g16+global_scale×219 | 24910.2 | 1323.9 | 转换 2002.477 ms / 编译 441.438 ms | hit / compile_calls=0 | `8caf6c33acd780ab95f1fcb28721b1dfbc7ed69f087b17739c74329ca413f616` | 0.999977382 / 0.999977382 | 0.000000000 | PASS | PASS | True | **PASS** |

#### gemma-affine-mixed-overrides

- **输入**：只读源 `/Volumes/外挂/cache/gemma-mlx-affine/mixed-overrides`；per-module overrides: default 4-bit g64; embed_tokens/layer0 v_proj/layer23 o_proj kept BF16; g32/g64/g128 and 2/3/4/5/6/8-bit overrides
- **配置量化/覆盖**：`{"group_size":64,"bits":4,"mode":"affine"}`；源清单期望 source_dtype=`mlx-affine-mixed`；独立推导 source_dtype=`mlx-affine-mixed`、format=`mlx-affine`、量化模块=216、高精度模块=3、schemes={"2bit-g128": 1, "2bit-g32": 1, "3bit-g32": 1, "4bit-g128": 1, "4bit-g64": 206, "5bit-g32": 1, "6bit-g128": 1, "6bit-g32": 2, "8bit-g128": 2}
- **高精度保留模块**（3）：`language_model.embed_tokens`, `language_model.layers.0.self_attn.v_proj`, `language_model.layers.23.self_attn.o_proj`
- **配置/权重/分词器 SHA-256**：config.json=`58153667dc110fcd`, model.safetensors=`6d0dca252d9a6905`, tokenizer.json=`4d777ef5bdc1aa36`
- **同源参考**：`/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t53b3-mlx-cross-backend-fidelity/tools/t17_reference/references/google-embeddinggemma-2/mlx_affine_cases.json`（SHA-256 `d06dfd60bc5be6a1`，same-source-cpu-fp32-dequantized-pytorch；门限≥0.995；9 条输入 × [128, 256, 512, 768] 维）；官方高精度余弦仅对照记录。

| 预期/实际项 | 预期 | 实际 | 结果 |
| --- | --- | --- | --- |
| source_dtype | `mlx-affine-mixed` | `mlx-affine-mixed` | PASS |
| requested_quant | `original` | `original` | PASS |
| profile | `fp16` | `fp16` | PASS |
| effective_profile | `fp16` | `fp16` | PASS |
| weight_conversion | `mlx-affine-mixed-to-coreml-fp16+bf16-embedding-table` | `mlx-affine-mixed-to-coreml-fp16+bf16-embedding-table` | PASS |
| output_dimensions / mrl_dimensions | `768 / [128, 256, 512, 768]` | `768 / [128, 256, 512, 768]` | PASS |
| normalization / pooling | `l2 / mean` | `l2 / mean` | PASS |
| weight_source_sha256 | `328bb8dc01b76078b6d55cf749a354a6a5b4a69beff72d1ec42ca74a194e407a` | `328bb8dc01b76078b6d55cf749a354a6a5b4a69beff72d1ec42ca74a194e407a` | PASS |
| index_signature_preimage | `GhostAneEmbed\|index-signature-v1\|model=embeddinggemma-2\|dimensions=768\|normalization=l2\|weight_source_sha256=328bb8dc01b76078b6d55cf749a354a6a5b4a69beff72d1ec42ca74a194e407a\|profile=fp16\|compute_units=cpuAndNeuralEngine` | `GhostAneEmbed\|index-signature-v1\|model=embeddinggemma-2\|dimensions=768\|normalization=l2\|weight_source_sha256=328bb8dc01b76078b6d55cf749a354a6a5b4a69beff72d1ec42ca74a194e407a\|profile=fp16\|compute_units=cpuAndNeuralEngine` | PASS |
| IndexSignature d=128 | `1734d17c5ae2c42fcc4e2e382cca235feee155f962f2cc04e845e55acd5df908` | `1734d17c5ae2c42fcc4e2e382cca235feee155f962f2cc04e845e55acd5df908` | PASS |
| IndexSignature d=256 | `30d5b16904935d656578fc8a03e871ced3b086aed01150f2197f9f595aa38482` | `30d5b16904935d656578fc8a03e871ced3b086aed01150f2197f9f595aa38482` | PASS |
| IndexSignature d=512 | `156df28d71570c3a4c9c0e5f283478e8b908eb03bae1ec09d1462c615912aaca` | `156df28d71570c3a4c9c0e5f283478e8b908eb03bae1ec09d1462c615912aaca` | PASS |
| IndexSignature d=768 | `4f6dfc41111d66ff8a269d6dd212b435037c33c6add319fc3d5032ec8f276afe` | `4f6dfc41111d66ff8a269d6dd212b435037c33c6add319fc3d5032ec8f276afe` | PASS |
| 冷启动日志（cache/conversion/convert/overflow） | decision=miss action=compile compile_calls=1 / generated / source_dtype=mlx-affine-mixed / 0 溢出 / 0 非有限 | miss / compile / generated / 0 / 0 | PASS |
| 冷启动计算计划 | function=embed_64 且 neural_engine 权重存在 | `ghost-ane-embed: compute plan: function=embed_64 ops=4784; neural_engine ops=4322 weight=1.000000; unassigned ops=462 weight=0.000000` | PASS |
| manifest/report/文件/元数据审计 | 全部一致 | manifest=True、report=True、generated_files=True、metadata=True | PASS |
| 超长输入拒绝（600×a） | HTTP 400，含 77 tokens / exceeds / 64-token 诊断 | HTTP 400，`{"error":"input is too long: 77 tokens exceeds the configured 64-token context limit; start the service with --allow-tru` | PASS |

**逐项向量参考对照（冷启动，输入/预期/实际）**

| case | 输入 | 维度 | 类型 | token 预期/实际 | 有限 | L2 范数 | 同源 CPU FP32 余弦（≥0.995） | 官方高精度余弦（对照） | 最大绝对差 vs 同源 | IndexSignature 预期=实际 | 结果 |
| --- | --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| `text-en-short` | `hello world` | 768 | native | 4/4 | True | 0.999999999 | **0.999995232** | 0.988796762 | 0.000469447 | 4f6dfc4111=OK | **PASS** |
| `text-en-sentence` | `The quick brown fox jumps over the lazy dog.` | 768 | native | 12/12 | True | 1.000000006 | **0.999985547** | 0.957623989 | 0.000666500 | 4f6dfc4111=OK | **PASS** |
| `text-zh-basic` | `北京今天的天气怎么样？` | 768 | native | 8/8 | True | 1.000000003 | **0.999997089** | 0.991553696 | 0.000275504 | 4f6dfc4111=OK | **PASS** |
| `text-code` | `def add(a, b):\n    return a + b\n` | 768 | native | 16/16 | True | 1.000000003 | **0.999987683** | 0.966962750 | 0.000630375 | 4f6dfc4111=OK | **PASS** |
| `text-multilingual` | `GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。` | 768 | native | 22/22 | True | 1.000000002 | **0.999994000** | 0.988024040 | 0.000468016 | 4f6dfc4111=OK | **PASS** |
| `text-raw-literal` | `task: search result \| query: What is the capital of France?` | 768 | native | 16/16 | True | 1.000000001 | **0.999997054** | 0.994237915 | 0.000277208 | 4f6dfc4111=OK | **PASS** |
| `text-punctuation-whitespace` | `  Leading and trailing spaces, commas, semicolons; tabs\tok!  ` | 768 | native | 18/18 | True | 0.999999994 | **0.999994500** | 0.987753509 | 0.000455395 | 4f6dfc4111=OK | **PASS** |
| `text-near-bucket` | `A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable.` | 768 | native | 53/53 | True | 0.999999999 | **0.999995984** | 0.987908932 | 0.000392228 | 4f6dfc4111=OK | **PASS** |
| `text-at-bucket-64` | `EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds` | 768 | native | 64/64 | True | 1.000000002 | **0.999996356** | 0.985685258 | 0.000411764 | 4f6dfc4111=OK | **PASS** |
| `text-en-short` | `hello world` | 128 | mrl | 4/4 | True | 0.999999993 | **0.999997858** | — | 0.000562527 | 1734d17c5a=OK | **PASS** |
| `text-en-short` | `hello world` | 256 | mrl | 4/4 | True | 0.999999988 | **0.999996600** | — | 0.000646977 | 30d5b16904=OK | **PASS** |
| `text-en-short` | `hello world` | 512 | mrl | 4/4 | True | 1.000000001 | **0.999995760** | — | 0.000528451 | 156df28d71=OK | **PASS** |
| `text-en-short` | `hello world` | 768 | mrl | 4/4 | True | 0.999999999 | **0.999995232** | — | 0.000469449 | 4f6dfc4111=OK | **PASS** |
| `text-en-sentence` | `The quick brown fox jumps over the lazy dog.` | 128 | mrl | 12/12 | True | 1.000000016 | **0.999991540** | — | 0.000972581 | 1734d17c5a=OK | **PASS** |
| `text-en-sentence` | `The quick brown fox jumps over the lazy dog.` | 256 | mrl | 12/12 | True | 1.000000013 | **0.999987110** | — | 0.000943470 | 30d5b16904=OK | **PASS** |
| `text-en-sentence` | `The quick brown fox jumps over the lazy dog.` | 512 | mrl | 12/12 | True | 1.000000008 | **0.999986125** | — | 0.000755828 | 156df28d71=OK | **PASS** |
| `text-en-sentence` | `The quick brown fox jumps over the lazy dog.` | 768 | mrl | 12/12 | True | 1.000000006 | **0.999985547** | — | 0.000666499 | 4f6dfc4111=OK | **PASS** |
| `text-zh-basic` | `北京今天的天气怎么样？` | 128 | mrl | 8/8 | True | 1.000000011 | **0.999998314** | — | 0.000453521 | 1734d17c5a=OK | **PASS** |
| `text-zh-basic` | `北京今天的天气怎么样？` | 256 | mrl | 8/8 | True | 1.000000004 | **0.999997782** | — | 0.000382846 | 30d5b16904=OK | **PASS** |
| `text-zh-basic` | `北京今天的天气怎么样？` | 512 | mrl | 8/8 | True | 1.000000001 | **0.999997312** | — | 0.000313492 | 156df28d71=OK | **PASS** |
| `text-zh-basic` | `北京今天的天气怎么样？` | 768 | mrl | 8/8 | True | 1.000000003 | **0.999997089** | — | 0.000275499 | 4f6dfc4111=OK | **PASS** |
| `text-code` | `def add(a, b):\n    return a + b\n` | 128 | mrl | 16/16 | True | 0.999999987 | **0.999991744** | — | 0.001067957 | 1734d17c5a=OK | **PASS** |
| `text-code` | `def add(a, b):\n    return a + b\n` | 256 | mrl | 16/16 | True | 1.000000003 | **0.999988429** | — | 0.000911186 | 30d5b16904=OK | **PASS** |
| `text-code` | `def add(a, b):\n    return a + b\n` | 512 | mrl | 16/16 | True | 0.999999999 | **0.999988439** | — | 0.000715623 | 156df28d71=OK | **PASS** |
| `text-code` | `def add(a, b):\n    return a + b\n` | 768 | mrl | 16/16 | True | 1.000000003 | **0.999987683** | — | 0.000630379 | 4f6dfc4111=OK | **PASS** |
| `text-multilingual` | `GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。` | 128 | mrl | 22/22 | True | 1.000000006 | **0.999996183** | — | 0.000693715 | 1734d17c5a=OK | **PASS** |
| `text-multilingual` | `GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。` | 256 | mrl | 22/22 | True | 1.000000000 | **0.999995210** | — | 0.000624238 | 30d5b16904=OK | **PASS** |
| `text-multilingual` | `GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。` | 512 | mrl | 22/22 | True | 0.999999994 | **0.999994429** | — | 0.000536234 | 156df28d71=OK | **PASS** |
| `text-multilingual` | `GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。` | 768 | mrl | 22/22 | True | 1.000000002 | **0.999994000** | — | 0.000468023 | 4f6dfc4111=OK | **PASS** |
| `text-raw-literal` | `task: search result \| query: What is the capital of France?` | 128 | mrl | 16/16 | True | 0.999999989 | **0.999997926** | — | 0.000471627 | 1734d17c5a=OK | **PASS** |
| `text-raw-literal` | `task: search result \| query: What is the capital of France?` | 256 | mrl | 16/16 | True | 1.000000012 | **0.999997216** | — | 0.000404261 | 30d5b16904=OK | **PASS** |
| `text-raw-literal` | `task: search result \| query: What is the capital of France?` | 512 | mrl | 16/16 | True | 0.999999999 | **0.999997065** | — | 0.000322519 | 156df28d71=OK | **PASS** |
| `text-raw-literal` | `task: search result \| query: What is the capital of France?` | 768 | mrl | 16/16 | True | 1.000000001 | **0.999997054** | — | 0.000277210 | 4f6dfc4111=OK | **PASS** |
| `text-punctuation-whitespace` | `  Leading and trailing spaces, commas, semicolons; tabs\tok!  ` | 128 | mrl | 18/18 | True | 0.999999994 | **0.999997416** | — | 0.000614694 | 1734d17c5a=OK | **PASS** |
| `text-punctuation-whitespace` | `  Leading and trailing spaces, commas, semicolons; tabs\tok!  ` | 256 | mrl | 18/18 | True | 0.999999997 | **0.999995720** | — | 0.000532902 | 30d5b16904=OK | **PASS** |
| `text-punctuation-whitespace` | `  Leading and trailing spaces, commas, semicolons; tabs\tok!  ` | 512 | mrl | 18/18 | True | 0.999999997 | **0.999994818** | — | 0.000515874 | 156df28d71=OK | **PASS** |
| `text-punctuation-whitespace` | `  Leading and trailing spaces, commas, semicolons; tabs\tok!  ` | 768 | mrl | 18/18 | True | 0.999999994 | **0.999994500** | — | 0.000455395 | 4f6dfc4111=OK | **PASS** |
| `text-near-bucket` | `A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable.` | 128 | mrl | 53/53 | True | 1.000000021 | **0.999997242** | — | 0.000558295 | 1734d17c5a=OK | **PASS** |
| `text-near-bucket` | `A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable.` | 256 | mrl | 53/53 | True | 0.999999995 | **0.999996166** | — | 0.000521635 | 30d5b16904=OK | **PASS** |
| `text-near-bucket` | `A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable.` | 512 | mrl | 53/53 | True | 0.999999998 | **0.999996150** | — | 0.000446272 | 156df28d71=OK | **PASS** |
| `text-near-bucket` | `A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable.` | 768 | mrl | 53/53 | True | 0.999999999 | **0.999995984** | — | 0.000392199 | 4f6dfc4111=OK | **PASS** |
| `text-at-bucket-64` | `EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds` | 128 | mrl | 64/64 | True | 0.999999989 | **0.999997776** | — | 0.000715335 | 1734d17c5a=OK | **PASS** |
| `text-at-bucket-64` | `EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds` | 256 | mrl | 64/64 | True | 1.000000012 | **0.999997062** | — | 0.000591990 | 30d5b16904=OK | **PASS** |
| `text-at-bucket-64` | `EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds` | 512 | mrl | 64/64 | True | 1.000000000 | **0.999996544** | — | 0.000463592 | 156df28d71=OK | **PASS** |
| `text-at-bucket-64` | `EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds` | 768 | mrl | 64/64 | True | 1.000000002 | **0.999996356** | — | 0.000411759 | 4f6dfc4111=OK | **PASS** |

- 冷启动向量汇总：45/45 通过，同源余弦最小 0.999985547，官方高精度余弦最小（对照）0.957623989。
- 热缓存重启：ready_ms=1517.7，缓存命中/动作=hit/load，冷热输出最大绝对差=0.000000000，manifest 不变=True，report 不变=True，热向量 45/45 通过，同源余弦最小 0.999985547；结果 **PASS**（日志 [cold.log](t53b3-mlx-cross-backend-fidelity.gemma-affine-mixed-overrides.cold.log) / [warm.log](t53b3-mlx-cross-backend-fidelity.gemma-affine-mixed-overrides.warm.log)）。
- 外部 ANE 硬件跟踪（IOKit H1xANELoadBalancer，pid=80912 归属=True）：30 次真实 HTTP 全部 200=True；延迟 p50=4.1476 ms、p95=5.6415 ms、max=7.1065 ms；快照 [ioreg-during](t53b3-mlx-cross-backend-fidelity.gemma-affine-mixed-overrides.ane-ioreg-during.txt)。

#### gemma-affine-uniform-2bit-g64

- **输入**：只读源 `/Volumes/外挂/cache/gemma-mlx-affine/uniform-2bit-g64`；uniform MLX affine 2-bit group_size=64 on all 219 text-trunk quantizable modules
- **配置量化/覆盖**：`{"group_size":64,"bits":2,"mode":"affine"}`；源清单期望 source_dtype=`mlx-affine-2bit-g64`；独立推导 source_dtype=`mlx-affine-2bit-g64`、format=`mlx-affine`、量化模块=219、高精度模块=0、schemes={"2bit-g64": 219}
- **配置/权重/分词器 SHA-256**：config.json=`7de407ccf19e1820`, model.safetensors=`97d00db688940f17`, tokenizer.json=`4d777ef5bdc1aa36`
- **同源参考**：`/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t53b3-mlx-cross-backend-fidelity/tools/t17_reference/references/google-embeddinggemma-2/mlx_affine_cases.json`（SHA-256 `d06dfd60bc5be6a1`，same-source-cpu-fp32-dequantized-pytorch；门限≥0.995；9 条输入 × [128, 256, 512, 768] 维）；官方高精度余弦仅对照记录。

| 预期/实际项 | 预期 | 实际 | 结果 |
| --- | --- | --- | --- |
| source_dtype | `mlx-affine-2bit-g64` | `mlx-affine-2bit-g64` | PASS |
| requested_quant | `original` | `original` | PASS |
| profile | `fp16` | `fp16` | PASS |
| effective_profile | `fp16` | `fp16` | PASS |
| weight_conversion | `mlx-affine-2bit-g64-to-coreml-fp16+bf16-embedding-table` | `mlx-affine-2bit-g64-to-coreml-fp16+bf16-embedding-table` | PASS |
| output_dimensions / mrl_dimensions | `768 / [128, 256, 512, 768]` | `768 / [128, 256, 512, 768]` | PASS |
| normalization / pooling | `l2 / mean` | `l2 / mean` | PASS |
| weight_source_sha256 | `649ac049d9748f6738c09cbe3f8486385ff50b1e40fc93b89a2c20565dc6a178` | `649ac049d9748f6738c09cbe3f8486385ff50b1e40fc93b89a2c20565dc6a178` | PASS |
| index_signature_preimage | `GhostAneEmbed\|index-signature-v1\|model=embeddinggemma-2\|dimensions=768\|normalization=l2\|weight_source_sha256=649ac049d9748f6738c09cbe3f8486385ff50b1e40fc93b89a2c20565dc6a178\|profile=fp16\|compute_units=cpuAndNeuralEngine` | `GhostAneEmbed\|index-signature-v1\|model=embeddinggemma-2\|dimensions=768\|normalization=l2\|weight_source_sha256=649ac049d9748f6738c09cbe3f8486385ff50b1e40fc93b89a2c20565dc6a178\|profile=fp16\|compute_units=cpuAndNeuralEngine` | PASS |
| IndexSignature d=128 | `d4fd0e9ded1970c58c7ad4b6c9e396eb7927f8e9f70d8e62113765dd97ef054c` | `d4fd0e9ded1970c58c7ad4b6c9e396eb7927f8e9f70d8e62113765dd97ef054c` | PASS |
| IndexSignature d=256 | `e24df039547bb853d6527fe8685584a745c10a379e01bf377c2dc68b1d21cb16` | `e24df039547bb853d6527fe8685584a745c10a379e01bf377c2dc68b1d21cb16` | PASS |
| IndexSignature d=512 | `a59403b478f1e5dfb7c12f66022734b31388cdf8d62539e5c51a05867162489e` | `a59403b478f1e5dfb7c12f66022734b31388cdf8d62539e5c51a05867162489e` | PASS |
| IndexSignature d=768 | `a8c6c648df36d14a3a953cbced5327fd55a5c5c9414ef4ad4379b51b8ec3320a` | `a8c6c648df36d14a3a953cbced5327fd55a5c5c9414ef4ad4379b51b8ec3320a` | PASS |
| 冷启动日志（cache/conversion/convert/overflow） | decision=miss action=compile compile_calls=1 / generated / source_dtype=mlx-affine-2bit-g64 / 0 溢出 / 0 非有限 | miss / compile / generated / 0 / 0 | PASS |
| 冷启动计算计划 | function=embed_64 且 neural_engine 权重存在 | `ghost-ane-embed: compute plan: function=embed_64 ops=4784; neural_engine ops=4322 weight=1.000000; unassigned ops=462 weight=0.000000` | PASS |
| manifest/report/文件/元数据审计 | 全部一致 | manifest=True、report=True、generated_files=True、metadata=True | PASS |
| 超长输入拒绝（600×a） | HTTP 400，含 77 tokens / exceeds / 64-token 诊断 | HTTP 400，`{"error":"input is too long: 77 tokens exceeds the configured 64-token context limit; start the service with --allow-tru` | PASS |

**逐项向量参考对照（冷启动，输入/预期/实际）**

| case | 输入 | 维度 | 类型 | token 预期/实际 | 有限 | L2 范数 | 同源 CPU FP32 余弦（≥0.995） | 官方高精度余弦（对照） | 最大绝对差 vs 同源 | IndexSignature 预期=实际 | 结果 |
| --- | --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| `text-en-short` | `hello world` | 768 | native | 4/4 | True | 0.999999998 | **0.999937104** | 0.800611777 | 0.001475906 | a8c6c648df=OK | **PASS** |
| `text-en-sentence` | `The quick brown fox jumps over the lazy dog.` | 768 | native | 12/12 | True | 0.999999996 | **0.999785139** | 0.736730851 | 0.002432092 | a8c6c648df=OK | **PASS** |
| `text-zh-basic` | `北京今天的天气怎么样？` | 768 | native | 8/8 | True | 1.000000001 | **0.999717157** | 0.656531658 | 0.003344218 | a8c6c648df=OK | **PASS** |
| `text-code` | `def add(a, b):\n    return a + b\n` | 768 | native | 16/16 | True | 0.999999996 | **0.999392344** | 0.651698703 | 0.004131976 | a8c6c648df=OK | **PASS** |
| `text-multilingual` | `GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。` | 768 | native | 22/22 | True | 1.000000003 | **0.999922413** | 0.743447913 | 0.001502216 | a8c6c648df=OK | **PASS** |
| `text-raw-literal` | `task: search result \| query: What is the capital of France?` | 768 | native | 16/16 | True | 0.999999995 | **0.999530773** | 0.589283432 | 0.003324211 | a8c6c648df=OK | **PASS** |
| `text-punctuation-whitespace` | `  Leading and trailing spaces, commas, semicolons; tabs\tok!  ` | 768 | native | 18/18 | True | 0.999999990 | **0.999806016** | 0.699876581 | 0.002484594 | a8c6c648df=OK | **PASS** |
| `text-near-bucket` | `A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable.` | 768 | native | 53/53 | True | 1.000000005 | **0.999811078** | 0.653406511 | 0.002302647 | a8c6c648df=OK | **PASS** |
| `text-at-bucket-64` | `EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds` | 768 | native | 64/64 | True | 0.999999996 | **0.999792679** | 0.642824859 | 0.002974317 | a8c6c648df=OK | **PASS** |
| `text-en-short` | `hello world` | 128 | mrl | 4/4 | True | 1.000000020 | **0.999958095** | — | 0.002060715 | d4fd0e9ded=OK | **PASS** |
| `text-en-short` | `hello world` | 256 | mrl | 4/4 | True | 1.000000004 | **0.999936268** | — | 0.002134048 | e24df03954=OK | **PASS** |
| `text-en-short` | `hello world` | 512 | mrl | 4/4 | True | 1.000000004 | **0.999937340** | — | 0.001691936 | a59403b478=OK | **PASS** |
| `text-en-short` | `hello world` | 768 | mrl | 4/4 | True | 0.999999998 | **0.999937104** | — | 0.001475906 | a8c6c648df=OK | **PASS** |
| `text-en-sentence` | `The quick brown fox jumps over the lazy dog.` | 128 | mrl | 12/12 | True | 0.999999979 | **0.999870609** | — | 0.003830681 | d4fd0e9ded=OK | **PASS** |
| `text-en-sentence` | `The quick brown fox jumps over the lazy dog.` | 256 | mrl | 12/12 | True | 0.999999989 | **0.999799253** | — | 0.003557203 | e24df03954=OK | **PASS** |
| `text-en-sentence` | `The quick brown fox jumps over the lazy dog.` | 512 | mrl | 12/12 | True | 1.000000010 | **0.999792474** | — | 0.002737800 | a59403b478=OK | **PASS** |
| `text-en-sentence` | `The quick brown fox jumps over the lazy dog.` | 768 | mrl | 12/12 | True | 0.999999996 | **0.999785139** | — | 0.002432093 | a8c6c648df=OK | **PASS** |
| `text-zh-basic` | `北京今天的天气怎么样？` | 128 | mrl | 8/8 | True | 1.000000000 | **0.999842520** | — | 0.004896309 | d4fd0e9ded=OK | **PASS** |
| `text-zh-basic` | `北京今天的天气怎么样？` | 256 | mrl | 8/8 | True | 0.999999988 | **0.999756004** | — | 0.004234994 | e24df03954=OK | **PASS** |
| `text-zh-basic` | `北京今天的天气怎么样？` | 512 | mrl | 8/8 | True | 1.000000000 | **0.999746786** | — | 0.003340662 | a59403b478=OK | **PASS** |
| `text-zh-basic` | `北京今天的天气怎么样？` | 768 | mrl | 8/8 | True | 1.000000001 | **0.999717157** | — | 0.003344218 | a8c6c648df=OK | **PASS** |
| `text-code` | `def add(a, b):\n    return a + b\n` | 128 | mrl | 16/16 | True | 1.000000004 | **0.999719518** | — | 0.005727987 | d4fd0e9ded=OK | **PASS** |
| `text-code` | `def add(a, b):\n    return a + b\n` | 256 | mrl | 16/16 | True | 0.999999998 | **0.999546527** | — | 0.005960279 | e24df03954=OK | **PASS** |
| `text-code` | `def add(a, b):\n    return a + b\n` | 512 | mrl | 16/16 | True | 1.000000006 | **0.999435723** | — | 0.004704620 | a59403b478=OK | **PASS** |
| `text-code` | `def add(a, b):\n    return a + b\n` | 768 | mrl | 16/16 | True | 0.999999996 | **0.999392344** | — | 0.004131979 | a8c6c648df=OK | **PASS** |
| `text-multilingual` | `GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。` | 128 | mrl | 22/22 | True | 1.000000007 | **0.999952859** | — | 0.002563670 | d4fd0e9ded=OK | **PASS** |
| `text-multilingual` | `GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。` | 256 | mrl | 22/22 | True | 0.999999997 | **0.999934770** | — | 0.002205087 | e24df03954=OK | **PASS** |
| `text-multilingual` | `GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。` | 512 | mrl | 22/22 | True | 0.999999997 | **0.999929083** | — | 0.001714531 | a59403b478=OK | **PASS** |
| `text-multilingual` | `GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。` | 768 | mrl | 22/22 | True | 1.000000003 | **0.999922413** | — | 0.001502216 | a8c6c648df=OK | **PASS** |
| `text-raw-literal` | `task: search result \| query: What is the capital of France?` | 128 | mrl | 16/16 | True | 1.000000015 | **0.999684778** | — | 0.005839327 | d4fd0e9ded=OK | **PASS** |
| `text-raw-literal` | `task: search result \| query: What is the capital of France?` | 256 | mrl | 16/16 | True | 0.999999990 | **0.999554204** | — | 0.004993165 | e24df03954=OK | **PASS** |
| `text-raw-literal` | `task: search result \| query: What is the capital of France?` | 512 | mrl | 16/16 | True | 1.000000012 | **0.999541666** | — | 0.003815499 | a59403b478=OK | **PASS** |
| `text-raw-literal` | `task: search result \| query: What is the capital of France?` | 768 | mrl | 16/16 | True | 0.999999995 | **0.999530773** | — | 0.003324211 | a8c6c648df=OK | **PASS** |
| `text-punctuation-whitespace` | `  Leading and trailing spaces, commas, semicolons; tabs\tok!  ` | 128 | mrl | 18/18 | True | 0.999999985 | **0.999894093** | — | 0.003635195 | d4fd0e9ded=OK | **PASS** |
| `text-punctuation-whitespace` | `  Leading and trailing spaces, commas, semicolons; tabs\tok!  ` | 256 | mrl | 18/18 | True | 1.000000005 | **0.999843308** | — | 0.003183787 | e24df03954=OK | **PASS** |
| `text-punctuation-whitespace` | `  Leading and trailing spaces, commas, semicolons; tabs\tok!  ` | 512 | mrl | 18/18 | True | 1.000000002 | **0.999812635** | — | 0.002532735 | a59403b478=OK | **PASS** |
| `text-punctuation-whitespace` | `  Leading and trailing spaces, commas, semicolons; tabs\tok!  ` | 768 | mrl | 18/18 | True | 0.999999990 | **0.999806016** | — | 0.002484593 | a8c6c648df=OK | **PASS** |
| `text-near-bucket` | `A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable.` | 128 | mrl | 53/53 | True | 0.999999981 | **0.999901446** | — | 0.003236352 | d4fd0e9ded=OK | **PASS** |
| `text-near-bucket` | `A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable.` | 256 | mrl | 53/53 | True | 0.999999992 | **0.999849222** | — | 0.002999614 | e24df03954=OK | **PASS** |
| `text-near-bucket` | `A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable.` | 512 | mrl | 53/53 | True | 1.000000008 | **0.999824569** | — | 0.002576599 | a59403b478=OK | **PASS** |
| `text-near-bucket` | `A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable.` | 768 | mrl | 53/53 | True | 1.000000005 | **0.999811078** | — | 0.002302648 | a8c6c648df=OK | **PASS** |
| `text-at-bucket-64` | `EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds` | 128 | mrl | 64/64 | True | 1.000000003 | **0.999859696** | — | 0.004620837 | d4fd0e9ded=OK | **PASS** |
| `text-at-bucket-64` | `EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds` | 256 | mrl | 64/64 | True | 1.000000005 | **0.999804307** | — | 0.003826665 | e24df03954=OK | **PASS** |
| `text-at-bucket-64` | `EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds` | 512 | mrl | 64/64 | True | 0.999999994 | **0.999802194** | — | 0.002974299 | a59403b478=OK | **PASS** |
| `text-at-bucket-64` | `EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds` | 768 | mrl | 64/64 | True | 0.999999996 | **0.999792679** | — | 0.002974321 | a8c6c648df=OK | **PASS** |

- 冷启动向量汇总：45/45 通过，同源余弦最小 0.999392344，官方高精度余弦最小（对照）0.589283432。
- 热缓存重启：ready_ms=1263.7，缓存命中/动作=hit/load，冷热输出最大绝对差=0.000000000，manifest 不变=True，report 不变=True，热向量 45/45 通过，同源余弦最小 0.999392344；结果 **PASS**（日志 [cold.log](t53b3-mlx-cross-backend-fidelity.gemma-affine-uniform-2bit-g64.cold.log) / [warm.log](t53b3-mlx-cross-backend-fidelity.gemma-affine-uniform-2bit-g64.warm.log)）。

#### gemma-affine-uniform-3bit-g64

- **输入**：只读源 `/Volumes/外挂/cache/gemma-mlx-affine/uniform-3bit-g64`；uniform MLX affine 3-bit group_size=64 on all 219 text-trunk quantizable modules
- **配置量化/覆盖**：`{"group_size":64,"bits":3,"mode":"affine"}`；源清单期望 source_dtype=`mlx-affine-3bit-g64`；独立推导 source_dtype=`mlx-affine-3bit-g64`、format=`mlx-affine`、量化模块=219、高精度模块=0、schemes={"3bit-g64": 219}
- **配置/权重/分词器 SHA-256**：config.json=`78007c44dd7572e7`, model.safetensors=`bbaf40f7e9fa2bc1`, tokenizer.json=`4d777ef5bdc1aa36`
- **同源参考**：`/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t53b3-mlx-cross-backend-fidelity/tools/t17_reference/references/google-embeddinggemma-2/mlx_affine_cases.json`（SHA-256 `d06dfd60bc5be6a1`，same-source-cpu-fp32-dequantized-pytorch；门限≥0.995；9 条输入 × [128, 256, 512, 768] 维）；官方高精度余弦仅对照记录。

| 预期/实际项 | 预期 | 实际 | 结果 |
| --- | --- | --- | --- |
| source_dtype | `mlx-affine-3bit-g64` | `mlx-affine-3bit-g64` | PASS |
| requested_quant | `original` | `original` | PASS |
| profile | `fp16` | `fp16` | PASS |
| effective_profile | `fp16` | `fp16` | PASS |
| weight_conversion | `mlx-affine-3bit-g64-to-coreml-fp16+bf16-embedding-table` | `mlx-affine-3bit-g64-to-coreml-fp16+bf16-embedding-table` | PASS |
| output_dimensions / mrl_dimensions | `768 / [128, 256, 512, 768]` | `768 / [128, 256, 512, 768]` | PASS |
| normalization / pooling | `l2 / mean` | `l2 / mean` | PASS |
| weight_source_sha256 | `f8e7fb398b877ca769a37245c689c12c752cca913158913b721acc163d636d3a` | `f8e7fb398b877ca769a37245c689c12c752cca913158913b721acc163d636d3a` | PASS |
| index_signature_preimage | `GhostAneEmbed\|index-signature-v1\|model=embeddinggemma-2\|dimensions=768\|normalization=l2\|weight_source_sha256=f8e7fb398b877ca769a37245c689c12c752cca913158913b721acc163d636d3a\|profile=fp16\|compute_units=cpuAndNeuralEngine` | `GhostAneEmbed\|index-signature-v1\|model=embeddinggemma-2\|dimensions=768\|normalization=l2\|weight_source_sha256=f8e7fb398b877ca769a37245c689c12c752cca913158913b721acc163d636d3a\|profile=fp16\|compute_units=cpuAndNeuralEngine` | PASS |
| IndexSignature d=128 | `ca91fc2f7eeba6cdd61d384c6593640872ea9cc47c9f5b7be7721cf7e6a5d956` | `ca91fc2f7eeba6cdd61d384c6593640872ea9cc47c9f5b7be7721cf7e6a5d956` | PASS |
| IndexSignature d=256 | `be6ea73c79575a335616aa2f0ae024edecdc5f1b5ea7adf7540385a24771948f` | `be6ea73c79575a335616aa2f0ae024edecdc5f1b5ea7adf7540385a24771948f` | PASS |
| IndexSignature d=512 | `951d198c30de5df7487c281edbb16ff2a562c4d5cd2e787ac87bfa4dabda557b` | `951d198c30de5df7487c281edbb16ff2a562c4d5cd2e787ac87bfa4dabda557b` | PASS |
| IndexSignature d=768 | `11d31f919ea1e1897e8d081dd1c9a718c58cb5ba09d8a8679ea22f24f08c406e` | `11d31f919ea1e1897e8d081dd1c9a718c58cb5ba09d8a8679ea22f24f08c406e` | PASS |
| 冷启动日志（cache/conversion/convert/overflow） | decision=miss action=compile compile_calls=1 / generated / source_dtype=mlx-affine-3bit-g64 / 0 溢出 / 0 非有限 | miss / compile / generated / 0 / 0 | PASS |
| 冷启动计算计划 | function=embed_64 且 neural_engine 权重存在 | `ghost-ane-embed: compute plan: function=embed_64 ops=4784; neural_engine ops=4322 weight=1.000000; unassigned ops=462 weight=0.000000` | PASS |
| manifest/report/文件/元数据审计 | 全部一致 | manifest=True、report=True、generated_files=True、metadata=True | PASS |
| 超长输入拒绝（600×a） | HTTP 400，含 77 tokens / exceeds / 64-token 诊断 | HTTP 400，`{"error":"input is too long: 77 tokens exceeds the configured 64-token context limit; start the service with --allow-tru` | PASS |

**逐项向量参考对照（冷启动，输入/预期/实际）**

| case | 输入 | 维度 | 类型 | token 预期/实际 | 有限 | L2 范数 | 同源 CPU FP32 余弦（≥0.995） | 官方高精度余弦（对照） | 最大绝对差 vs 同源 | IndexSignature 预期=实际 | 结果 |
| --- | --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| `text-en-short` | `hello world` | 768 | native | 4/4 | True | 0.999999991 | **0.999995863** | 0.941518624 | 0.000387098 | 11d31f919e=OK | **PASS** |
| `text-en-sentence` | `The quick brown fox jumps over the lazy dog.` | 768 | native | 12/12 | True | 1.000000000 | **0.999992040** | 0.883595604 | 0.000489005 | 11d31f919e=OK | **PASS** |
| `text-zh-basic` | `北京今天的天气怎么样？` | 768 | native | 8/8 | True | 1.000000008 | **0.999981041** | 0.922333847 | 0.000975400 | 11d31f919e=OK | **PASS** |
| `text-code` | `def add(a, b):\n    return a + b\n` | 768 | native | 16/16 | True | 0.999999995 | **0.999980304** | 0.880430473 | 0.000802487 | 11d31f919e=OK | **PASS** |
| `text-multilingual` | `GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。` | 768 | native | 22/22 | True | 1.000000000 | **0.999993678** | 0.937085707 | 0.000497788 | 11d31f919e=OK | **PASS** |
| `text-raw-literal` | `task: search result \| query: What is the capital of France?` | 768 | native | 16/16 | True | 0.999999996 | **0.999996584** | 0.952930735 | 0.000424810 | 11d31f919e=OK | **PASS** |
| `text-punctuation-whitespace` | `  Leading and trailing spaces, commas, semicolons; tabs\tok!  ` | 768 | native | 18/18 | True | 1.000000003 | **0.999986694** | 0.927011092 | 0.000602221 | 11d31f919e=OK | **PASS** |
| `text-near-bucket` | `A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable.` | 768 | native | 53/53 | True | 1.000000000 | **0.999994530** | 0.925113709 | 0.000439932 | 11d31f919e=OK | **PASS** |
| `text-at-bucket-64` | `EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds` | 768 | native | 64/64 | True | 0.999999997 | **0.999996000** | 0.928002242 | 0.000390764 | 11d31f919e=OK | **PASS** |
| `text-en-short` | `hello world` | 128 | mrl | 4/4 | True | 0.999999997 | **0.999997804** | — | 0.000584313 | ca91fc2f7e=OK | **PASS** |
| `text-en-short` | `hello world` | 256 | mrl | 4/4 | True | 1.000000002 | **0.999996455** | — | 0.000544617 | be6ea73c79=OK | **PASS** |
| `text-en-short` | `hello world` | 512 | mrl | 4/4 | True | 0.999999999 | **0.999995947** | — | 0.000434000 | 951d198c30=OK | **PASS** |
| `text-en-short` | `hello world` | 768 | mrl | 4/4 | True | 0.999999991 | **0.999995863** | — | 0.000387098 | 11d31f919e=OK | **PASS** |
| `text-en-sentence` | `The quick brown fox jumps over the lazy dog.` | 128 | mrl | 12/12 | True | 1.000000018 | **0.999995596** | — | 0.000699282 | ca91fc2f7e=OK | **PASS** |
| `text-en-sentence` | `The quick brown fox jumps over the lazy dog.` | 256 | mrl | 12/12 | True | 1.000000002 | **0.999993007** | — | 0.000575098 | be6ea73c79=OK | **PASS** |
| `text-en-sentence` | `The quick brown fox jumps over the lazy dog.` | 512 | mrl | 12/12 | True | 0.999999992 | **0.999992078** | — | 0.000559644 | 951d198c30=OK | **PASS** |
| `text-en-sentence` | `The quick brown fox jumps over the lazy dog.` | 768 | mrl | 12/12 | True | 1.000000000 | **0.999992040** | — | 0.000489003 | 11d31f919e=OK | **PASS** |
| `text-zh-basic` | `北京今天的天气怎么样？` | 128 | mrl | 8/8 | True | 1.000000007 | **0.999986869** | — | 0.001750333 | ca91fc2f7e=OK | **PASS** |
| `text-zh-basic` | `北京今天的天气怎么样？` | 256 | mrl | 8/8 | True | 1.000000002 | **0.999982378** | — | 0.001413651 | be6ea73c79=OK | **PASS** |
| `text-zh-basic` | `北京今天的天气怎么样？` | 512 | mrl | 8/8 | True | 1.000000000 | **0.999981507** | — | 0.001108051 | 951d198c30=OK | **PASS** |
| `text-zh-basic` | `北京今天的天气怎么样？` | 768 | mrl | 8/8 | True | 1.000000008 | **0.999981041** | — | 0.000975396 | 11d31f919e=OK | **PASS** |
| `text-code` | `def add(a, b):\n    return a + b\n` | 128 | mrl | 16/16 | True | 1.000000013 | **0.999989740** | — | 0.000931458 | ca91fc2f7e=OK | **PASS** |
| `text-code` | `def add(a, b):\n    return a + b\n` | 256 | mrl | 16/16 | True | 0.999999999 | **0.999983992** | — | 0.001171069 | be6ea73c79=OK | **PASS** |
| `text-code` | `def add(a, b):\n    return a + b\n` | 512 | mrl | 16/16 | True | 0.999999999 | **0.999981793** | — | 0.000914669 | 951d198c30=OK | **PASS** |
| `text-code` | `def add(a, b):\n    return a + b\n` | 768 | mrl | 16/16 | True | 0.999999995 | **0.999980304** | — | 0.000802487 | 11d31f919e=OK | **PASS** |
| `text-multilingual` | `GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。` | 128 | mrl | 22/22 | True | 0.999999989 | **0.999994813** | — | 0.000839222 | ca91fc2f7e=OK | **PASS** |
| `text-multilingual` | `GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。` | 256 | mrl | 22/22 | True | 1.000000004 | **0.999994212** | — | 0.000681451 | be6ea73c79=OK | **PASS** |
| `text-multilingual` | `GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。` | 512 | mrl | 22/22 | True | 1.000000000 | **0.999993997** | — | 0.000559948 | 951d198c30=OK | **PASS** |
| `text-multilingual` | `GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。` | 768 | mrl | 22/22 | True | 1.000000000 | **0.999993678** | — | 0.000497769 | 11d31f919e=OK | **PASS** |
| `text-raw-literal` | `task: search result \| query: What is the capital of France?` | 128 | mrl | 16/16 | True | 1.000000007 | **0.999997453** | — | 0.000700243 | ca91fc2f7e=OK | **PASS** |
| `text-raw-literal` | `task: search result \| query: What is the capital of France?` | 256 | mrl | 16/16 | True | 0.999999999 | **0.999996736** | — | 0.000631364 | be6ea73c79=OK | **PASS** |
| `text-raw-literal` | `task: search result \| query: What is the capital of France?` | 512 | mrl | 16/16 | True | 1.000000003 | **0.999996676** | — | 0.000488337 | 951d198c30=OK | **PASS** |
| `text-raw-literal` | `task: search result \| query: What is the capital of France?` | 768 | mrl | 16/16 | True | 0.999999996 | **0.999996584** | — | 0.000424809 | 11d31f919e=OK | **PASS** |
| `text-punctuation-whitespace` | `  Leading and trailing spaces, commas, semicolons; tabs\tok!  ` | 128 | mrl | 18/18 | True | 1.000000001 | **0.999992842** | — | 0.000944327 | ca91fc2f7e=OK | **PASS** |
| `text-punctuation-whitespace` | `  Leading and trailing spaces, commas, semicolons; tabs\tok!  ` | 256 | mrl | 18/18 | True | 1.000000012 | **0.999989009** | — | 0.000814394 | be6ea73c79=OK | **PASS** |
| `text-punctuation-whitespace` | `  Leading and trailing spaces, commas, semicolons; tabs\tok!  ` | 512 | mrl | 18/18 | True | 1.000000006 | **0.999987354** | — | 0.000683622 | 951d198c30=OK | **PASS** |
| `text-punctuation-whitespace` | `  Leading and trailing spaces, commas, semicolons; tabs\tok!  ` | 768 | mrl | 18/18 | True | 1.000000003 | **0.999986694** | — | 0.000602225 | 11d31f919e=OK | **PASS** |
| `text-near-bucket` | `A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable.` | 128 | mrl | 53/53 | True | 0.999999988 | **0.999996715** | — | 0.000578890 | ca91fc2f7e=OK | **PASS** |
| `text-near-bucket` | `A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable.` | 256 | mrl | 53/53 | True | 0.999999993 | **0.999995209** | — | 0.000633988 | be6ea73c79=OK | **PASS** |
| `text-near-bucket` | `A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable.` | 512 | mrl | 53/53 | True | 0.999999999 | **0.999994640** | — | 0.000501652 | 951d198c30=OK | **PASS** |
| `text-near-bucket` | `A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable.` | 768 | mrl | 53/53 | True | 1.000000000 | **0.999994530** | — | 0.000439931 | 11d31f919e=OK | **PASS** |
| `text-at-bucket-64` | `EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds` | 128 | mrl | 64/64 | True | 1.000000002 | **0.999997104** | — | 0.000692961 | ca91fc2f7e=OK | **PASS** |
| `text-at-bucket-64` | `EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds` | 256 | mrl | 64/64 | True | 1.000000002 | **0.999996722** | — | 0.000568927 | be6ea73c79=OK | **PASS** |
| `text-at-bucket-64` | `EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds` | 512 | mrl | 64/64 | True | 1.000000005 | **0.999996427** | — | 0.000442674 | 951d198c30=OK | **PASS** |
| `text-at-bucket-64` | `EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds` | 768 | mrl | 64/64 | True | 0.999999997 | **0.999996000** | — | 0.000390764 | 11d31f919e=OK | **PASS** |

- 冷启动向量汇总：45/45 通过，同源余弦最小 0.999980304，官方高精度余弦最小（对照）0.880430473。
- 热缓存重启：ready_ms=1376.9，缓存命中/动作=hit/load，冷热输出最大绝对差=0.000000000，manifest 不变=True，report 不变=True，热向量 45/45 通过，同源余弦最小 0.999980304；结果 **PASS**（日志 [cold.log](t53b3-mlx-cross-backend-fidelity.gemma-affine-uniform-3bit-g64.cold.log) / [warm.log](t53b3-mlx-cross-backend-fidelity.gemma-affine-uniform-3bit-g64.warm.log)）。

#### gemma-affine-uniform-4bit-g64

- **输入**：只读源 `/Volumes/外挂/cache/gemma-mlx-affine/uniform-4bit-g64`；uniform MLX affine 4-bit group_size=64 on all 219 text-trunk quantizable modules
- **配置量化/覆盖**：`{"group_size":64,"bits":4,"mode":"affine"}`；源清单期望 source_dtype=`mlx-affine-4bit-g64`；独立推导 source_dtype=`mlx-affine-4bit-g64`、format=`mlx-affine`、量化模块=219、高精度模块=0、schemes={"4bit-g64": 219}
- **配置/权重/分词器 SHA-256**：config.json=`eec3b5c26786a22d`, model.safetensors=`582f404f8c59911b`, tokenizer.json=`4d777ef5bdc1aa36`
- **同源参考**：`/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t53b3-mlx-cross-backend-fidelity/tools/t17_reference/references/google-embeddinggemma-2/mlx_affine_cases.json`（SHA-256 `d06dfd60bc5be6a1`，same-source-cpu-fp32-dequantized-pytorch；门限≥0.995；9 条输入 × [128, 256, 512, 768] 维）；官方高精度余弦仅对照记录。

| 预期/实际项 | 预期 | 实际 | 结果 |
| --- | --- | --- | --- |
| source_dtype | `mlx-affine-4bit-g64` | `mlx-affine-4bit-g64` | PASS |
| requested_quant | `original` | `original` | PASS |
| profile | `fp16` | `fp16` | PASS |
| effective_profile | `fp16` | `fp16` | PASS |
| weight_conversion | `mlx-affine-4bit-g64-to-coreml-fp16+bf16-embedding-table` | `mlx-affine-4bit-g64-to-coreml-fp16+bf16-embedding-table` | PASS |
| output_dimensions / mrl_dimensions | `768 / [128, 256, 512, 768]` | `768 / [128, 256, 512, 768]` | PASS |
| normalization / pooling | `l2 / mean` | `l2 / mean` | PASS |
| weight_source_sha256 | `ffe2a2ac76674fc34ec4ab10dade8bc01b5d68a1a3ef10632529ec1d93f930f8` | `ffe2a2ac76674fc34ec4ab10dade8bc01b5d68a1a3ef10632529ec1d93f930f8` | PASS |
| index_signature_preimage | `GhostAneEmbed\|index-signature-v1\|model=embeddinggemma-2\|dimensions=768\|normalization=l2\|weight_source_sha256=ffe2a2ac76674fc34ec4ab10dade8bc01b5d68a1a3ef10632529ec1d93f930f8\|profile=fp16\|compute_units=cpuAndNeuralEngine` | `GhostAneEmbed\|index-signature-v1\|model=embeddinggemma-2\|dimensions=768\|normalization=l2\|weight_source_sha256=ffe2a2ac76674fc34ec4ab10dade8bc01b5d68a1a3ef10632529ec1d93f930f8\|profile=fp16\|compute_units=cpuAndNeuralEngine` | PASS |
| IndexSignature d=128 | `0c5402d9e6497f28ab5f3e0a99a3d4be76cddd3de9ec290f65993b590d757ee5` | `0c5402d9e6497f28ab5f3e0a99a3d4be76cddd3de9ec290f65993b590d757ee5` | PASS |
| IndexSignature d=256 | `41fa4b2e0b6eaef23fdc1692de20e505c9fdeed76252431a9361e5faea416166` | `41fa4b2e0b6eaef23fdc1692de20e505c9fdeed76252431a9361e5faea416166` | PASS |
| IndexSignature d=512 | `3828f0936b25aa2b9fd98106a328b2745d4b0a2ea3dbef5dab19c218dfac2aa4` | `3828f0936b25aa2b9fd98106a328b2745d4b0a2ea3dbef5dab19c218dfac2aa4` | PASS |
| IndexSignature d=768 | `e4fc443d67db686fefa2955bac5ed70607809ebf9973cd9bd6ae1debe5b84991` | `e4fc443d67db686fefa2955bac5ed70607809ebf9973cd9bd6ae1debe5b84991` | PASS |
| 冷启动日志（cache/conversion/convert/overflow） | decision=miss action=compile compile_calls=1 / generated / source_dtype=mlx-affine-4bit-g64 / 0 溢出 / 0 非有限 | miss / compile / generated / 0 / 0 | PASS |
| 冷启动计算计划 | function=embed_64 且 neural_engine 权重存在 | `ghost-ane-embed: compute plan: function=embed_64 ops=4784; neural_engine ops=4322 weight=1.000000; unassigned ops=462 weight=0.000000` | PASS |
| manifest/report/文件/元数据审计 | 全部一致 | manifest=True、report=True、generated_files=True、metadata=True | PASS |
| 超长输入拒绝（600×a） | HTTP 400，含 77 tokens / exceeds / 64-token 诊断 | HTTP 400，`{"error":"input is too long: 77 tokens exceeds the configured 64-token context limit; start the service with --allow-tru` | PASS |

**逐项向量参考对照（冷启动，输入/预期/实际）**

| case | 输入 | 维度 | 类型 | token 预期/实际 | 有限 | L2 范数 | 同源 CPU FP32 余弦（≥0.995） | 官方高精度余弦（对照） | 最大绝对差 vs 同源 | IndexSignature 预期=实际 | 结果 |
| --- | --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| `text-en-short` | `hello world` | 768 | native | 4/4 | True | 1.000000004 | **0.999994925** | 0.984263324 | 0.000352365 | e4fc443d67=OK | **PASS** |
| `text-en-sentence` | `The quick brown fox jumps over the lazy dog.` | 768 | native | 12/12 | True | 1.000000002 | **0.999994786** | 0.946774627 | 0.000413189 | e4fc443d67=OK | **PASS** |
| `text-zh-basic` | `北京今天的天气怎么样？` | 768 | native | 8/8 | True | 1.000000000 | **0.999996574** | 0.989344374 | 0.000350956 | e4fc443d67=OK | **PASS** |
| `text-code` | `def add(a, b):\n    return a + b\n` | 768 | native | 16/16 | True | 0.999999998 | **0.999987807** | 0.966006722 | 0.000719115 | e4fc443d67=OK | **PASS** |
| `text-multilingual` | `GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。` | 768 | native | 22/22 | True | 1.000000004 | **0.999994421** | 0.984235295 | 0.000434928 | e4fc443d67=OK | **PASS** |
| `text-raw-literal` | `task: search result \| query: What is the capital of France?` | 768 | native | 16/16 | True | 0.999999998 | **0.999997532** | 0.989463441 | 0.000263797 | e4fc443d67=OK | **PASS** |
| `text-punctuation-whitespace` | `  Leading and trailing spaces, commas, semicolons; tabs\tok!  ` | 768 | native | 18/18 | True | 1.000000002 | **0.999994585** | 0.983538096 | 0.000373363 | e4fc443d67=OK | **PASS** |
| `text-near-bucket` | `A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable.` | 768 | native | 53/53 | True | 1.000000006 | **0.999996375** | 0.979830820 | 0.000338153 | e4fc443d67=OK | **PASS** |
| `text-at-bucket-64` | `EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds` | 768 | native | 64/64 | True | 1.000000003 | **0.999992532** | 0.981465602 | 0.000421359 | e4fc443d67=OK | **PASS** |
| `text-en-short` | `hello world` | 128 | mrl | 4/4 | True | 0.999999985 | **0.999997279** | — | 0.000535979 | 0c5402d9e6=OK | **PASS** |
| `text-en-short` | `hello world` | 256 | mrl | 4/4 | True | 0.999999984 | **0.999995781** | — | 0.000466119 | 41fa4b2e0b=OK | **PASS** |
| `text-en-short` | `hello world` | 512 | mrl | 4/4 | True | 0.999999997 | **0.999995079** | — | 0.000396736 | 3828f0936b=OK | **PASS** |
| `text-en-short` | `hello world` | 768 | mrl | 4/4 | True | 1.000000004 | **0.999994925** | — | 0.000352364 | e4fc443d67=OK | **PASS** |
| `text-en-sentence` | `The quick brown fox jumps over the lazy dog.` | 128 | mrl | 12/12 | True | 1.000000001 | **0.999997229** | — | 0.000676610 | 0c5402d9e6=OK | **PASS** |
| `text-en-sentence` | `The quick brown fox jumps over the lazy dog.` | 256 | mrl | 12/12 | True | 0.999999991 | **0.999996055** | — | 0.000581351 | 41fa4b2e0b=OK | **PASS** |
| `text-en-sentence` | `The quick brown fox jumps over the lazy dog.` | 512 | mrl | 12/12 | True | 1.000000001 | **0.999995110** | — | 0.000469526 | 3828f0936b=OK | **PASS** |
| `text-en-sentence` | `The quick brown fox jumps over the lazy dog.` | 768 | mrl | 12/12 | True | 1.000000002 | **0.999994786** | — | 0.000413189 | e4fc443d67=OK | **PASS** |
| `text-zh-basic` | `北京今天的天气怎么样？` | 128 | mrl | 8/8 | True | 1.000000002 | **0.999997909** | — | 0.000563661 | 0c5402d9e6=OK | **PASS** |
| `text-zh-basic` | `北京今天的天气怎么样？` | 256 | mrl | 8/8 | True | 0.999999993 | **0.999997175** | — | 0.000488409 | 41fa4b2e0b=OK | **PASS** |
| `text-zh-basic` | `北京今天的天气怎么样？` | 512 | mrl | 8/8 | True | 0.999999997 | **0.999996670** | — | 0.000396817 | 3828f0936b=OK | **PASS** |
| `text-zh-basic` | `北京今天的天气怎么样？` | 768 | mrl | 8/8 | True | 1.000000000 | **0.999996574** | — | 0.000350957 | e4fc443d67=OK | **PASS** |
| `text-code` | `def add(a, b):\n    return a + b\n` | 128 | mrl | 16/16 | True | 0.999999992 | **0.999993375** | — | 0.000962307 | 0c5402d9e6=OK | **PASS** |
| `text-code` | `def add(a, b):\n    return a + b\n` | 256 | mrl | 16/16 | True | 0.999999987 | **0.999990039** | — | 0.001033502 | 41fa4b2e0b=OK | **PASS** |
| `text-code` | `def add(a, b):\n    return a + b\n` | 512 | mrl | 16/16 | True | 1.000000004 | **0.999988273** | — | 0.000818007 | 3828f0936b=OK | **PASS** |
| `text-code` | `def add(a, b):\n    return a + b\n` | 768 | mrl | 16/16 | True | 0.999999998 | **0.999987807** | — | 0.000719119 | e4fc443d67=OK | **PASS** |
| `text-multilingual` | `GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。` | 128 | mrl | 22/22 | True | 0.999999994 | **0.999996326** | — | 0.000603649 | 0c5402d9e6=OK | **PASS** |
| `text-multilingual` | `GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。` | 256 | mrl | 22/22 | True | 0.999999998 | **0.999995077** | — | 0.000621708 | 41fa4b2e0b=OK | **PASS** |
| `text-multilingual` | `GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。` | 512 | mrl | 22/22 | True | 1.000000001 | **0.999994682** | — | 0.000491527 | 3828f0936b=OK | **PASS** |
| `text-multilingual` | `GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。` | 768 | mrl | 22/22 | True | 1.000000004 | **0.999994421** | — | 0.000434926 | e4fc443d67=OK | **PASS** |
| `text-raw-literal` | `task: search result \| query: What is the capital of France?` | 128 | mrl | 16/16 | True | 0.999999987 | **0.999998511** | — | 0.000385415 | 0c5402d9e6=OK | **PASS** |
| `text-raw-literal` | `task: search result \| query: What is the capital of France?` | 256 | mrl | 16/16 | True | 0.999999992 | **0.999997780** | — | 0.000348643 | 41fa4b2e0b=OK | **PASS** |
| `text-raw-literal` | `task: search result \| query: What is the capital of France?` | 512 | mrl | 16/16 | True | 0.999999999 | **0.999997552** | — | 0.000306231 | 3828f0936b=OK | **PASS** |
| `text-raw-literal` | `task: search result \| query: What is the capital of France?` | 768 | mrl | 16/16 | True | 0.999999998 | **0.999997532** | — | 0.000263796 | e4fc443d67=OK | **PASS** |
| `text-punctuation-whitespace` | `  Leading and trailing spaces, commas, semicolons; tabs\tok!  ` | 128 | mrl | 18/18 | True | 1.000000012 | **0.999997065** | — | 0.000616367 | 0c5402d9e6=OK | **PASS** |
| `text-punctuation-whitespace` | `  Leading and trailing spaces, commas, semicolons; tabs\tok!  ` | 256 | mrl | 18/18 | True | 0.999999998 | **0.999995622** | — | 0.000528138 | 41fa4b2e0b=OK | **PASS** |
| `text-punctuation-whitespace` | `  Leading and trailing spaces, commas, semicolons; tabs\tok!  ` | 512 | mrl | 18/18 | True | 1.000000007 | **0.999994906** | — | 0.000422743 | 3828f0936b=OK | **PASS** |
| `text-punctuation-whitespace` | `  Leading and trailing spaces, commas, semicolons; tabs\tok!  ` | 768 | mrl | 18/18 | True | 1.000000002 | **0.999994585** | — | 0.000373364 | e4fc443d67=OK | **PASS** |
| `text-near-bucket` | `A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable.` | 128 | mrl | 53/53 | True | 1.000000001 | **0.999998446** | — | 0.000483152 | 0c5402d9e6=OK | **PASS** |
| `text-near-bucket` | `A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable.` | 256 | mrl | 53/53 | True | 0.999999998 | **0.999997244** | — | 0.000461139 | 41fa4b2e0b=OK | **PASS** |
| `text-near-bucket` | `A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable.` | 512 | mrl | 53/53 | True | 1.000000004 | **0.999996812** | — | 0.000369333 | 3828f0936b=OK | **PASS** |
| `text-near-bucket` | `A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable.` | 768 | mrl | 53/53 | True | 1.000000006 | **0.999996375** | — | 0.000338152 | e4fc443d67=OK | **PASS** |
| `text-at-bucket-64` | `EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds` | 128 | mrl | 64/64 | True | 0.999999976 | **0.999994559** | — | 0.000706571 | 0c5402d9e6=OK | **PASS** |
| `text-at-bucket-64` | `EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds` | 256 | mrl | 64/64 | True | 0.999999999 | **0.999993120** | — | 0.000595166 | 41fa4b2e0b=OK | **PASS** |
| `text-at-bucket-64` | `EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds` | 512 | mrl | 64/64 | True | 1.000000004 | **0.999992704** | — | 0.000476170 | 3828f0936b=OK | **PASS** |
| `text-at-bucket-64` | `EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds` | 768 | mrl | 64/64 | True | 1.000000003 | **0.999992532** | — | 0.000421359 | e4fc443d67=OK | **PASS** |

- 冷启动向量汇总：45/45 通过，同源余弦最小 0.999987807，官方高精度余弦最小（对照）0.946774627。
- 热缓存重启：ready_ms=1378.1，缓存命中/动作=hit/load，冷热输出最大绝对差=0.000000000，manifest 不变=True，report 不变=True，热向量 45/45 通过，同源余弦最小 0.999987807；结果 **PASS**（日志 [cold.log](t53b3-mlx-cross-backend-fidelity.gemma-affine-uniform-4bit-g64.cold.log) / [warm.log](t53b3-mlx-cross-backend-fidelity.gemma-affine-uniform-4bit-g64.warm.log)）。

#### gemma-affine-uniform-5bit-g64

- **输入**：只读源 `/Volumes/外挂/cache/gemma-mlx-affine/uniform-5bit-g64`；uniform MLX affine 5-bit group_size=64 on all 219 text-trunk quantizable modules
- **配置量化/覆盖**：`{"group_size":64,"bits":5,"mode":"affine"}`；源清单期望 source_dtype=`mlx-affine-5bit-g64`；独立推导 source_dtype=`mlx-affine-5bit-g64`、format=`mlx-affine`、量化模块=219、高精度模块=0、schemes={"5bit-g64": 219}
- **配置/权重/分词器 SHA-256**：config.json=`5748d8aa8b1632b8`, model.safetensors=`3ca4ee3478f41b28`, tokenizer.json=`4d777ef5bdc1aa36`
- **同源参考**：`/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t53b3-mlx-cross-backend-fidelity/tools/t17_reference/references/google-embeddinggemma-2/mlx_affine_cases.json`（SHA-256 `d06dfd60bc5be6a1`，same-source-cpu-fp32-dequantized-pytorch；门限≥0.995；9 条输入 × [128, 256, 512, 768] 维）；官方高精度余弦仅对照记录。

| 预期/实际项 | 预期 | 实际 | 结果 |
| --- | --- | --- | --- |
| source_dtype | `mlx-affine-5bit-g64` | `mlx-affine-5bit-g64` | PASS |
| requested_quant | `original` | `original` | PASS |
| profile | `fp16` | `fp16` | PASS |
| effective_profile | `fp16` | `fp16` | PASS |
| weight_conversion | `mlx-affine-5bit-g64-to-coreml-fp16+bf16-embedding-table` | `mlx-affine-5bit-g64-to-coreml-fp16+bf16-embedding-table` | PASS |
| output_dimensions / mrl_dimensions | `768 / [128, 256, 512, 768]` | `768 / [128, 256, 512, 768]` | PASS |
| normalization / pooling | `l2 / mean` | `l2 / mean` | PASS |
| weight_source_sha256 | `e280df8efe0479b04c793667d06177f0c5241aa8fef9c42efc9ae09de7b98a5d` | `e280df8efe0479b04c793667d06177f0c5241aa8fef9c42efc9ae09de7b98a5d` | PASS |
| index_signature_preimage | `GhostAneEmbed\|index-signature-v1\|model=embeddinggemma-2\|dimensions=768\|normalization=l2\|weight_source_sha256=e280df8efe0479b04c793667d06177f0c5241aa8fef9c42efc9ae09de7b98a5d\|profile=fp16\|compute_units=cpuAndNeuralEngine` | `GhostAneEmbed\|index-signature-v1\|model=embeddinggemma-2\|dimensions=768\|normalization=l2\|weight_source_sha256=e280df8efe0479b04c793667d06177f0c5241aa8fef9c42efc9ae09de7b98a5d\|profile=fp16\|compute_units=cpuAndNeuralEngine` | PASS |
| IndexSignature d=128 | `360d567a068ceadaf831b59f35e4b49dd0830f6c4d10da9ffdb16b844f9587f2` | `360d567a068ceadaf831b59f35e4b49dd0830f6c4d10da9ffdb16b844f9587f2` | PASS |
| IndexSignature d=256 | `2a826a768e375224a16da44c2855cff6a8d48b24ac5fbbfef188081d68e00de0` | `2a826a768e375224a16da44c2855cff6a8d48b24ac5fbbfef188081d68e00de0` | PASS |
| IndexSignature d=512 | `5596f4b0f9858022945fcd7c9e05948e5b0f6e9184a8d1a97363f214c039d8ef` | `5596f4b0f9858022945fcd7c9e05948e5b0f6e9184a8d1a97363f214c039d8ef` | PASS |
| IndexSignature d=768 | `ad6483b9f9be042006b98609f6e1cb8068efcd36ace870bd61b942de1250a778` | `ad6483b9f9be042006b98609f6e1cb8068efcd36ace870bd61b942de1250a778` | PASS |
| 冷启动日志（cache/conversion/convert/overflow） | decision=miss action=compile compile_calls=1 / generated / source_dtype=mlx-affine-5bit-g64 / 0 溢出 / 0 非有限 | miss / compile / generated / 0 / 0 | PASS |
| 冷启动计算计划 | function=embed_64 且 neural_engine 权重存在 | `ghost-ane-embed: compute plan: function=embed_64 ops=4784; neural_engine ops=4322 weight=1.000000; unassigned ops=462 weight=0.000000` | PASS |
| manifest/report/文件/元数据审计 | 全部一致 | manifest=True、report=True、generated_files=True、metadata=True | PASS |
| 超长输入拒绝（600×a） | HTTP 400，含 77 tokens / exceeds / 64-token 诊断 | HTTP 400，`{"error":"input is too long: 77 tokens exceeds the configured 64-token context limit; start the service with --allow-tru` | PASS |

**逐项向量参考对照（冷启动，输入/预期/实际）**

| case | 输入 | 维度 | 类型 | token 预期/实际 | 有限 | L2 范数 | 同源 CPU FP32 余弦（≥0.995） | 官方高精度余弦（对照） | 最大绝对差 vs 同源 | IndexSignature 预期=实际 | 结果 |
| --- | --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| `text-en-short` | `hello world` | 768 | native | 4/4 | True | 1.000000002 | **0.999995873** | 0.997305114 | 0.000385703 | ad6483b9f9=OK | **PASS** |
| `text-en-sentence` | `The quick brown fox jumps over the lazy dog.` | 768 | native | 12/12 | True | 0.999999994 | **0.999979179** | 0.986572789 | 0.000986116 | ad6483b9f9=OK | **PASS** |
| `text-zh-basic` | `北京今天的天气怎么样？` | 768 | native | 8/8 | True | 1.000000003 | **0.999996333** | 0.996975413 | 0.000291228 | ad6483b9f9=OK | **PASS** |
| `text-code` | `def add(a, b):\n    return a + b\n` | 768 | native | 16/16 | True | 0.999999999 | **0.999990377** | 0.989938695 | 0.000580603 | ad6483b9f9=OK | **PASS** |
| `text-multilingual` | `GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。` | 768 | native | 22/22 | True | 0.999999994 | **0.999994653** | 0.995393948 | 0.000411943 | ad6483b9f9=OK | **PASS** |
| `text-raw-literal` | `task: search result \| query: What is the capital of France?` | 768 | native | 16/16 | True | 1.000000001 | **0.999996962** | 0.997009700 | 0.000362844 | ad6483b9f9=OK | **PASS** |
| `text-punctuation-whitespace` | `  Leading and trailing spaces, commas, semicolons; tabs\tok!  ` | 768 | native | 18/18 | True | 1.000000003 | **0.999993617** | 0.994570298 | 0.000531510 | ad6483b9f9=OK | **PASS** |
| `text-near-bucket` | `A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable.` | 768 | native | 53/53 | True | 0.999999995 | **0.999994848** | 0.994564276 | 0.000476926 | ad6483b9f9=OK | **PASS** |
| `text-at-bucket-64` | `EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds` | 768 | native | 64/64 | True | 0.999999998 | **0.999995337** | 0.993379947 | 0.000380509 | ad6483b9f9=OK | **PASS** |
| `text-en-short` | `hello world` | 128 | mrl | 4/4 | True | 1.000000002 | **0.999997963** | — | 0.000432460 | 360d567a06=OK | **PASS** |
| `text-en-short` | `hello world` | 256 | mrl | 4/4 | True | 0.999999996 | **0.999996907** | — | 0.000433348 | 2a826a768e=OK | **PASS** |
| `text-en-short` | `hello world` | 512 | mrl | 4/4 | True | 0.999999994 | **0.999996219** | — | 0.000435915 | 5596f4b0f9=OK | **PASS** |
| `text-en-short` | `hello world` | 768 | mrl | 4/4 | True | 1.000000002 | **0.999995873** | — | 0.000385703 | ad6483b9f9=OK | **PASS** |
| `text-en-sentence` | `The quick brown fox jumps over the lazy dog.` | 128 | mrl | 12/12 | True | 0.999999988 | **0.999989015** | — | 0.001174801 | 360d567a06=OK | **PASS** |
| `text-en-sentence` | `The quick brown fox jumps over the lazy dog.` | 256 | mrl | 12/12 | True | 1.000000017 | **0.999981645** | — | 0.001396606 | 2a826a768e=OK | **PASS** |
| `text-en-sentence` | `The quick brown fox jumps over the lazy dog.` | 512 | mrl | 12/12 | True | 1.000000009 | **0.999979651** | — | 0.001119104 | 5596f4b0f9=OK | **PASS** |
| `text-en-sentence` | `The quick brown fox jumps over the lazy dog.` | 768 | mrl | 12/12 | True | 0.999999994 | **0.999979179** | — | 0.000986115 | ad6483b9f9=OK | **PASS** |
| `text-zh-basic` | `北京今天的天气怎么样？` | 128 | mrl | 8/8 | True | 1.000000016 | **0.999997758** | — | 0.000467814 | 360d567a06=OK | **PASS** |
| `text-zh-basic` | `北京今天的天气怎么样？` | 256 | mrl | 8/8 | True | 1.000000007 | **0.999997150** | — | 0.000393419 | 2a826a768e=OK | **PASS** |
| `text-zh-basic` | `北京今天的天气怎么样？` | 512 | mrl | 8/8 | True | 1.000000002 | **0.999996614** | — | 0.000329777 | 5596f4b0f9=OK | **PASS** |
| `text-zh-basic` | `北京今天的天气怎么样？` | 768 | mrl | 8/8 | True | 1.000000003 | **0.999996333** | — | 0.000291226 | ad6483b9f9=OK | **PASS** |
| `text-code` | `def add(a, b):\n    return a + b\n` | 128 | mrl | 16/16 | True | 1.000000023 | **0.999993719** | — | 0.000854485 | 360d567a06=OK | **PASS** |
| `text-code` | `def add(a, b):\n    return a + b\n` | 256 | mrl | 16/16 | True | 0.999999987 | **0.999992759** | — | 0.000719962 | 2a826a768e=OK | **PASS** |
| `text-code` | `def add(a, b):\n    return a + b\n` | 512 | mrl | 16/16 | True | 0.999999999 | **0.999991048** | — | 0.000659983 | 5596f4b0f9=OK | **PASS** |
| `text-code` | `def add(a, b):\n    return a + b\n` | 768 | mrl | 16/16 | True | 0.999999999 | **0.999990377** | — | 0.000580604 | ad6483b9f9=OK | **PASS** |
| `text-multilingual` | `GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。` | 128 | mrl | 22/22 | True | 1.000000011 | **0.999996363** | — | 0.000701903 | 360d567a06=OK | **PASS** |
| `text-multilingual` | `GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。` | 256 | mrl | 22/22 | True | 0.999999991 | **0.999995385** | — | 0.000590467 | 2a826a768e=OK | **PASS** |
| `text-multilingual` | `GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。` | 512 | mrl | 22/22 | True | 0.999999990 | **0.999994850** | — | 0.000460372 | 5596f4b0f9=OK | **PASS** |
| `text-multilingual` | `GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。` | 768 | mrl | 22/22 | True | 0.999999994 | **0.999994653** | — | 0.000411953 | ad6483b9f9=OK | **PASS** |
| `text-raw-literal` | `task: search result \| query: What is the capital of France?` | 128 | mrl | 16/16 | True | 0.999999994 | **0.999997955** | — | 0.000448915 | 360d567a06=OK | **PASS** |
| `text-raw-literal` | `task: search result \| query: What is the capital of France?` | 256 | mrl | 16/16 | True | 0.999999997 | **0.999997367** | — | 0.000385246 | 2a826a768e=OK | **PASS** |
| `text-raw-literal` | `task: search result \| query: What is the capital of France?` | 512 | mrl | 16/16 | True | 0.999999991 | **0.999996946** | — | 0.000409904 | 5596f4b0f9=OK | **PASS** |
| `text-raw-literal` | `task: search result \| query: What is the capital of France?` | 768 | mrl | 16/16 | True | 1.000000001 | **0.999996962** | — | 0.000362844 | ad6483b9f9=OK | **PASS** |
| `text-punctuation-whitespace` | `  Leading and trailing spaces, commas, semicolons; tabs\tok!  ` | 128 | mrl | 18/18 | True | 1.000000007 | **0.999996262** | — | 0.000707691 | 360d567a06=OK | **PASS** |
| `text-punctuation-whitespace` | `  Leading and trailing spaces, commas, semicolons; tabs\tok!  ` | 256 | mrl | 18/18 | True | 0.999999992 | **0.999995095** | — | 0.000594182 | 2a826a768e=OK | **PASS** |
| `text-punctuation-whitespace` | `  Leading and trailing spaces, commas, semicolons; tabs\tok!  ` | 512 | mrl | 18/18 | True | 0.999999999 | **0.999993976** | — | 0.000597955 | 5596f4b0f9=OK | **PASS** |
| `text-punctuation-whitespace` | `  Leading and trailing spaces, commas, semicolons; tabs\tok!  ` | 768 | mrl | 18/18 | True | 1.000000003 | **0.999993617** | — | 0.000531504 | ad6483b9f9=OK | **PASS** |
| `text-near-bucket` | `A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable.` | 128 | mrl | 53/53 | True | 0.999999992 | **0.999996419** | — | 0.000736411 | 360d567a06=OK | **PASS** |
| `text-near-bucket` | `A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable.` | 256 | mrl | 53/53 | True | 0.999999988 | **0.999995621** | — | 0.000733466 | 2a826a768e=OK | **PASS** |
| `text-near-bucket` | `A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable.` | 512 | mrl | 53/53 | True | 1.000000004 | **0.999995050** | — | 0.000537379 | 5596f4b0f9=OK | **PASS** |
| `text-near-bucket` | `A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable.` | 768 | mrl | 53/53 | True | 0.999999995 | **0.999994848** | — | 0.000476932 | ad6483b9f9=OK | **PASS** |
| `text-at-bucket-64` | `EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds` | 128 | mrl | 64/64 | True | 1.000000007 | **0.999997682** | — | 0.000570452 | 360d567a06=OK | **PASS** |
| `text-at-bucket-64` | `EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds` | 256 | mrl | 64/64 | True | 0.999999996 | **0.999996247** | — | 0.000530676 | 2a826a768e=OK | **PASS** |
| `text-at-bucket-64` | `EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds` | 512 | mrl | 64/64 | True | 1.000000002 | **0.999995583** | — | 0.000429150 | 5596f4b0f9=OK | **PASS** |
| `text-at-bucket-64` | `EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds` | 768 | mrl | 64/64 | True | 0.999999998 | **0.999995337** | — | 0.000380509 | ad6483b9f9=OK | **PASS** |

- 冷启动向量汇总：45/45 通过，同源余弦最小 0.999979179，官方高精度余弦最小（对照）0.986572789。
- 热缓存重启：ready_ms=1372.2，缓存命中/动作=hit/load，冷热输出最大绝对差=0.000000000，manifest 不变=True，report 不变=True，热向量 45/45 通过，同源余弦最小 0.999979179；结果 **PASS**（日志 [cold.log](t53b3-mlx-cross-backend-fidelity.gemma-affine-uniform-5bit-g64.cold.log) / [warm.log](t53b3-mlx-cross-backend-fidelity.gemma-affine-uniform-5bit-g64.warm.log)）。

#### gemma-affine-uniform-6bit-g64

- **输入**：只读源 `/Volumes/外挂/cache/gemma-mlx-affine/uniform-6bit-g64`；uniform MLX affine 6-bit group_size=64 on all 219 text-trunk quantizable modules
- **配置量化/覆盖**：`{"group_size":64,"bits":6,"mode":"affine"}`；源清单期望 source_dtype=`mlx-affine-6bit-g64`；独立推导 source_dtype=`mlx-affine-6bit-g64`、format=`mlx-affine`、量化模块=219、高精度模块=0、schemes={"6bit-g64": 219}
- **配置/权重/分词器 SHA-256**：config.json=`00798666d196adf5`, model.safetensors=`f030a7a1a66d74a1`, tokenizer.json=`4d777ef5bdc1aa36`
- **同源参考**：`/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t53b3-mlx-cross-backend-fidelity/tools/t17_reference/references/google-embeddinggemma-2/mlx_affine_cases.json`（SHA-256 `d06dfd60bc5be6a1`，same-source-cpu-fp32-dequantized-pytorch；门限≥0.995；9 条输入 × [128, 256, 512, 768] 维）；官方高精度余弦仅对照记录。

| 预期/实际项 | 预期 | 实际 | 结果 |
| --- | --- | --- | --- |
| source_dtype | `mlx-affine-6bit-g64` | `mlx-affine-6bit-g64` | PASS |
| requested_quant | `original` | `original` | PASS |
| profile | `fp16` | `fp16` | PASS |
| effective_profile | `fp16` | `fp16` | PASS |
| weight_conversion | `mlx-affine-6bit-g64-to-coreml-fp16+bf16-embedding-table` | `mlx-affine-6bit-g64-to-coreml-fp16+bf16-embedding-table` | PASS |
| output_dimensions / mrl_dimensions | `768 / [128, 256, 512, 768]` | `768 / [128, 256, 512, 768]` | PASS |
| normalization / pooling | `l2 / mean` | `l2 / mean` | PASS |
| weight_source_sha256 | `764b1f2e1c87fddc8d44bb6c01ca3d240a6ffbd48675eac15cb144f7f4ad0409` | `764b1f2e1c87fddc8d44bb6c01ca3d240a6ffbd48675eac15cb144f7f4ad0409` | PASS |
| index_signature_preimage | `GhostAneEmbed\|index-signature-v1\|model=embeddinggemma-2\|dimensions=768\|normalization=l2\|weight_source_sha256=764b1f2e1c87fddc8d44bb6c01ca3d240a6ffbd48675eac15cb144f7f4ad0409\|profile=fp16\|compute_units=cpuAndNeuralEngine` | `GhostAneEmbed\|index-signature-v1\|model=embeddinggemma-2\|dimensions=768\|normalization=l2\|weight_source_sha256=764b1f2e1c87fddc8d44bb6c01ca3d240a6ffbd48675eac15cb144f7f4ad0409\|profile=fp16\|compute_units=cpuAndNeuralEngine` | PASS |
| IndexSignature d=128 | `74f2b6663073c7a4d25c91974f0ef01672c0ab8f9c05a05f1227cad9da2e6d06` | `74f2b6663073c7a4d25c91974f0ef01672c0ab8f9c05a05f1227cad9da2e6d06` | PASS |
| IndexSignature d=256 | `af1b361ae8bea1f7f8863183292b5dd4e65e45c74b18dd9ad8c5818d17daf816` | `af1b361ae8bea1f7f8863183292b5dd4e65e45c74b18dd9ad8c5818d17daf816` | PASS |
| IndexSignature d=512 | `3c35fcf0541e481c7ef7f5007aae6ad8b9742899d9952275b7e2bd24a45fae28` | `3c35fcf0541e481c7ef7f5007aae6ad8b9742899d9952275b7e2bd24a45fae28` | PASS |
| IndexSignature d=768 | `0c7b8659de2e52f2e461fe59f41d1c1d901cb9670ec7b22e224e032cc50f5480` | `0c7b8659de2e52f2e461fe59f41d1c1d901cb9670ec7b22e224e032cc50f5480` | PASS |
| 冷启动日志（cache/conversion/convert/overflow） | decision=miss action=compile compile_calls=1 / generated / source_dtype=mlx-affine-6bit-g64 / 0 溢出 / 0 非有限 | miss / compile / generated / 0 / 0 | PASS |
| 冷启动计算计划 | function=embed_64 且 neural_engine 权重存在 | `ghost-ane-embed: compute plan: function=embed_64 ops=4784; neural_engine ops=4322 weight=1.000000; unassigned ops=462 weight=0.000000` | PASS |
| manifest/report/文件/元数据审计 | 全部一致 | manifest=True、report=True、generated_files=True、metadata=True | PASS |
| 超长输入拒绝（600×a） | HTTP 400，含 77 tokens / exceeds / 64-token 诊断 | HTTP 400，`{"error":"input is too long: 77 tokens exceeds the configured 64-token context limit; start the service with --allow-tru` | PASS |

**逐项向量参考对照（冷启动，输入/预期/实际）**

| case | 输入 | 维度 | 类型 | token 预期/实际 | 有限 | L2 范数 | 同源 CPU FP32 余弦（≥0.995） | 官方高精度余弦（对照） | 最大绝对差 vs 同源 | IndexSignature 预期=实际 | 结果 |
| --- | --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| `text-en-short` | `hello world` | 768 | native | 4/4 | True | 0.999999997 | **0.999994514** | 0.999036796 | 0.000443336 | 0c7b8659de=OK | **PASS** |
| `text-en-sentence` | `The quick brown fox jumps over the lazy dog.` | 768 | native | 12/12 | True | 0.999999999 | **0.999980403** | 0.995310162 | 0.000709315 | 0c7b8659de=OK | **PASS** |
| `text-zh-basic` | `北京今天的天气怎么样？` | 768 | native | 8/8 | True | 1.000000000 | **0.999995762** | 0.999470799 | 0.000384569 | 0c7b8659de=OK | **PASS** |
| `text-code` | `def add(a, b):\n    return a + b\n` | 768 | native | 16/16 | True | 0.999999999 | **0.999990932** | 0.997795854 | 0.000538165 | 0c7b8659de=OK | **PASS** |
| `text-multilingual` | `GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。` | 768 | native | 22/22 | True | 1.000000001 | **0.999994869** | 0.999016390 | 0.000413060 | 0c7b8659de=OK | **PASS** |
| `text-raw-literal` | `task: search result \| query: What is the capital of France?` | 768 | native | 16/16 | True | 1.000000001 | **0.999997374** | 0.999405456 | 0.000270650 | 0c7b8659de=OK | **PASS** |
| `text-punctuation-whitespace` | `  Leading and trailing spaces, commas, semicolons; tabs\tok!  ` | 768 | native | 18/18 | True | 0.999999999 | **0.999994772** | 0.999053968 | 0.000382376 | 0c7b8659de=OK | **PASS** |
| `text-near-bucket` | `A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable.` | 768 | native | 53/53 | True | 1.000000000 | **0.999995408** | 0.998769697 | 0.000429839 | 0c7b8659de=OK | **PASS** |
| `text-at-bucket-64` | `EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds` | 768 | native | 64/64 | True | 1.000000006 | **0.999994364** | 0.998528306 | 0.000491847 | 0c7b8659de=OK | **PASS** |
| `text-en-short` | `hello world` | 128 | mrl | 4/4 | True | 0.999999991 | **0.999997041** | — | 0.000699255 | 74f2b66630=OK | **PASS** |
| `text-en-short` | `hello world` | 256 | mrl | 4/4 | True | 0.999999989 | **0.999995130** | — | 0.000601169 | af1b361ae8=OK | **PASS** |
| `text-en-short` | `hello world` | 512 | mrl | 4/4 | True | 1.000000001 | **0.999994829** | — | 0.000498461 | 3c35fcf054=OK | **PASS** |
| `text-en-short` | `hello world` | 768 | mrl | 4/4 | True | 0.999999997 | **0.999994514** | — | 0.000443339 | 0c7b8659de=OK | **PASS** |
| `text-en-sentence` | `The quick brown fox jumps over the lazy dog.` | 128 | mrl | 12/12 | True | 1.000000001 | **0.999988168** | — | 0.001159692 | 74f2b66630=OK | **PASS** |
| `text-en-sentence` | `The quick brown fox jumps over the lazy dog.` | 256 | mrl | 12/12 | True | 0.999999990 | **0.999983769** | — | 0.000992536 | af1b361ae8=OK | **PASS** |
| `text-en-sentence` | `The quick brown fox jumps over the lazy dog.` | 512 | mrl | 12/12 | True | 0.999999988 | **0.999981256** | — | 0.000801807 | 3c35fcf054=OK | **PASS** |
| `text-en-sentence` | `The quick brown fox jumps over the lazy dog.` | 768 | mrl | 12/12 | True | 0.999999999 | **0.999980403** | — | 0.000709316 | 0c7b8659de=OK | **PASS** |
| `text-zh-basic` | `北京今天的天气怎么样？` | 128 | mrl | 8/8 | True | 1.000000010 | **0.999997413** | — | 0.000606807 | 74f2b66630=OK | **PASS** |
| `text-zh-basic` | `北京今天的天气怎么样？` | 256 | mrl | 8/8 | True | 0.999999999 | **0.999996714** | — | 0.000528653 | af1b361ae8=OK | **PASS** |
| `text-zh-basic` | `北京今天的天气怎么样？` | 512 | mrl | 8/8 | True | 0.999999992 | **0.999995921** | — | 0.000433346 | 3c35fcf054=OK | **PASS** |
| `text-zh-basic` | `北京今天的天气怎么样？` | 768 | mrl | 8/8 | True | 1.000000000 | **0.999995762** | — | 0.000384577 | 0c7b8659de=OK | **PASS** |
| `text-code` | `def add(a, b):\n    return a + b\n` | 128 | mrl | 16/16 | True | 0.999999995 | **0.999994504** | — | 0.000730830 | 74f2b66630=OK | **PASS** |
| `text-code` | `def add(a, b):\n    return a + b\n` | 256 | mrl | 16/16 | True | 0.999999997 | **0.999991752** | — | 0.000774155 | af1b361ae8=OK | **PASS** |
| `text-code` | `def add(a, b):\n    return a + b\n` | 512 | mrl | 16/16 | True | 0.999999999 | **0.999991061** | — | 0.000611792 | 3c35fcf054=OK | **PASS** |
| `text-code` | `def add(a, b):\n    return a + b\n` | 768 | mrl | 16/16 | True | 0.999999999 | **0.999990932** | — | 0.000538166 | 0c7b8659de=OK | **PASS** |
| `text-multilingual` | `GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。` | 128 | mrl | 22/22 | True | 1.000000015 | **0.999996234** | — | 0.000732993 | 74f2b66630=OK | **PASS** |
| `text-multilingual` | `GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。` | 256 | mrl | 22/22 | True | 0.999999998 | **0.999995280** | — | 0.000592065 | af1b361ae8=OK | **PASS** |
| `text-multilingual` | `GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。` | 512 | mrl | 22/22 | True | 1.000000000 | **0.999995019** | — | 0.000469114 | 3c35fcf054=OK | **PASS** |
| `text-multilingual` | `GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。` | 768 | mrl | 22/22 | True | 1.000000001 | **0.999994869** | — | 0.000413059 | 0c7b8659de=OK | **PASS** |
| `text-raw-literal` | `task: search result \| query: What is the capital of France?` | 128 | mrl | 16/16 | True | 1.000000007 | **0.999998424** | — | 0.000435736 | 74f2b66630=OK | **PASS** |
| `text-raw-literal` | `task: search result \| query: What is the capital of France?` | 256 | mrl | 16/16 | True | 0.999999999 | **0.999997830** | — | 0.000383550 | af1b361ae8=OK | **PASS** |
| `text-raw-literal` | `task: search result \| query: What is the capital of France?` | 512 | mrl | 16/16 | True | 0.999999991 | **0.999997296** | — | 0.000314600 | 3c35fcf054=OK | **PASS** |
| `text-raw-literal` | `task: search result \| query: What is the capital of France?` | 768 | mrl | 16/16 | True | 1.000000001 | **0.999997374** | — | 0.000270653 | 0c7b8659de=OK | **PASS** |
| `text-punctuation-whitespace` | `  Leading and trailing spaces, commas, semicolons; tabs\tok!  ` | 128 | mrl | 18/18 | True | 0.999999993 | **0.999996850** | — | 0.000630643 | 74f2b66630=OK | **PASS** |
| `text-punctuation-whitespace` | `  Leading and trailing spaces, commas, semicolons; tabs\tok!  ` | 256 | mrl | 18/18 | True | 1.000000001 | **0.999995629** | — | 0.000545174 | af1b361ae8=OK | **PASS** |
| `text-punctuation-whitespace` | `  Leading and trailing spaces, commas, semicolons; tabs\tok!  ` | 512 | mrl | 18/18 | True | 1.000000008 | **0.999995042** | — | 0.000434306 | 3c35fcf054=OK | **PASS** |
| `text-punctuation-whitespace` | `  Leading and trailing spaces, commas, semicolons; tabs\tok!  ` | 768 | mrl | 18/18 | True | 0.999999999 | **0.999994772** | — | 0.000382377 | 0c7b8659de=OK | **PASS** |
| `text-near-bucket` | `A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable.` | 128 | mrl | 53/53 | True | 1.000000007 | **0.999997303** | — | 0.000633123 | 74f2b66630=OK | **PASS** |
| `text-near-bucket` | `A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable.` | 256 | mrl | 53/53 | True | 0.999999991 | **0.999995884** | — | 0.000521962 | af1b361ae8=OK | **PASS** |
| `text-near-bucket` | `A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable.` | 512 | mrl | 53/53 | True | 1.000000005 | **0.999995339** | — | 0.000469655 | 3c35fcf054=OK | **PASS** |
| `text-near-bucket` | `A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable.` | 768 | mrl | 53/53 | True | 1.000000000 | **0.999995408** | — | 0.000429818 | 0c7b8659de=OK | **PASS** |
| `text-at-bucket-64` | `EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds` | 128 | mrl | 64/64 | True | 0.999999997 | **0.999996512** | — | 0.000611900 | 74f2b66630=OK | **PASS** |
| `text-at-bucket-64` | `EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds` | 256 | mrl | 64/64 | True | 0.999999996 | **0.999994855** | — | 0.000692729 | af1b361ae8=OK | **PASS** |
| `text-at-bucket-64` | `EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds` | 512 | mrl | 64/64 | True | 1.000000001 | **0.999994755** | — | 0.000555165 | 3c35fcf054=OK | **PASS** |
| `text-at-bucket-64` | `EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds` | 768 | mrl | 64/64 | True | 1.000000006 | **0.999994364** | — | 0.000491848 | 0c7b8659de=OK | **PASS** |

- 冷启动向量汇总：45/45 通过，同源余弦最小 0.999980403，官方高精度余弦最小（对照）0.995310162。
- 热缓存重启：ready_ms=1417.6，缓存命中/动作=hit/load，冷热输出最大绝对差=0.000000000，manifest 不变=True，report 不变=True，热向量 45/45 通过，同源余弦最小 0.999980403；结果 **PASS**（日志 [cold.log](t53b3-mlx-cross-backend-fidelity.gemma-affine-uniform-6bit-g64.cold.log) / [warm.log](t53b3-mlx-cross-backend-fidelity.gemma-affine-uniform-6bit-g64.warm.log)）。

#### gemma-affine-uniform-8bit-g64

- **输入**：只读源 `/Volumes/外挂/cache/gemma-mlx-affine/uniform-8bit-g64`；uniform MLX affine 8-bit group_size=64 on all 219 text-trunk quantizable modules
- **配置量化/覆盖**：`{"group_size":64,"bits":8,"mode":"affine"}`；源清单期望 source_dtype=`mlx-affine-8bit-g64`；独立推导 source_dtype=`mlx-affine-8bit-g64`、format=`mlx-affine`、量化模块=219、高精度模块=0、schemes={"8bit-g64": 219}
- **配置/权重/分词器 SHA-256**：config.json=`e67c51b45caab3ab`, model.safetensors=`40f4edaf6b968d9c`, tokenizer.json=`4d777ef5bdc1aa36`
- **同源参考**：`/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t53b3-mlx-cross-backend-fidelity/tools/t17_reference/references/google-embeddinggemma-2/mlx_affine_cases.json`（SHA-256 `d06dfd60bc5be6a1`，same-source-cpu-fp32-dequantized-pytorch；门限≥0.995；9 条输入 × [128, 256, 512, 768] 维）；官方高精度余弦仅对照记录。

| 预期/实际项 | 预期 | 实际 | 结果 |
| --- | --- | --- | --- |
| source_dtype | `mlx-affine-8bit-g64` | `mlx-affine-8bit-g64` | PASS |
| requested_quant | `original` | `original` | PASS |
| profile | `fp16` | `fp16` | PASS |
| effective_profile | `fp16` | `fp16` | PASS |
| weight_conversion | `mlx-affine-8bit-g64-to-coreml-fp16+bf16-embedding-table` | `mlx-affine-8bit-g64-to-coreml-fp16+bf16-embedding-table` | PASS |
| output_dimensions / mrl_dimensions | `768 / [128, 256, 512, 768]` | `768 / [128, 256, 512, 768]` | PASS |
| normalization / pooling | `l2 / mean` | `l2 / mean` | PASS |
| weight_source_sha256 | `65556ffc3c26cb85b92c61aa5647a878ede3829b06bb25758c70db03a4446eba` | `65556ffc3c26cb85b92c61aa5647a878ede3829b06bb25758c70db03a4446eba` | PASS |
| index_signature_preimage | `GhostAneEmbed\|index-signature-v1\|model=embeddinggemma-2\|dimensions=768\|normalization=l2\|weight_source_sha256=65556ffc3c26cb85b92c61aa5647a878ede3829b06bb25758c70db03a4446eba\|profile=fp16\|compute_units=cpuAndNeuralEngine` | `GhostAneEmbed\|index-signature-v1\|model=embeddinggemma-2\|dimensions=768\|normalization=l2\|weight_source_sha256=65556ffc3c26cb85b92c61aa5647a878ede3829b06bb25758c70db03a4446eba\|profile=fp16\|compute_units=cpuAndNeuralEngine` | PASS |
| IndexSignature d=128 | `7438f3cfd0b7585a626be2a3c17aa469ace50eebe10e2edbadd2f814d516a146` | `7438f3cfd0b7585a626be2a3c17aa469ace50eebe10e2edbadd2f814d516a146` | PASS |
| IndexSignature d=256 | `26ed7a7c5939738f63b0e4ac648445f8caa0bad4f7d11371d6c4c42038b2fc40` | `26ed7a7c5939738f63b0e4ac648445f8caa0bad4f7d11371d6c4c42038b2fc40` | PASS |
| IndexSignature d=512 | `9ed84b7d19b9781bc889c688aa4fa20ca76eb29661707b41b26777982459373b` | `9ed84b7d19b9781bc889c688aa4fa20ca76eb29661707b41b26777982459373b` | PASS |
| IndexSignature d=768 | `b8923eab8536de1483df3e0fd52d1c274166649da2088cad12998a629929286e` | `b8923eab8536de1483df3e0fd52d1c274166649da2088cad12998a629929286e` | PASS |
| 冷启动日志（cache/conversion/convert/overflow） | decision=miss action=compile compile_calls=1 / generated / source_dtype=mlx-affine-8bit-g64 / 0 溢出 / 0 非有限 | miss / compile / generated / 0 / 0 | PASS |
| 冷启动计算计划 | function=embed_64 且 neural_engine 权重存在 | `ghost-ane-embed: compute plan: function=embed_64 ops=4784; neural_engine ops=4322 weight=1.000000; unassigned ops=462 weight=0.000000` | PASS |
| manifest/report/文件/元数据审计 | 全部一致 | manifest=True、report=True、generated_files=True、metadata=True | PASS |
| 超长输入拒绝（600×a） | HTTP 400，含 77 tokens / exceeds / 64-token 诊断 | HTTP 400，`{"error":"input is too long: 77 tokens exceeds the configured 64-token context limit; start the service with --allow-tru` | PASS |

**逐项向量参考对照（冷启动，输入/预期/实际）**

| case | 输入 | 维度 | 类型 | token 预期/实际 | 有限 | L2 范数 | 同源 CPU FP32 余弦（≥0.995） | 官方高精度余弦（对照） | 最大绝对差 vs 同源 | IndexSignature 预期=实际 | 结果 |
| --- | --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| `text-en-short` | `hello world` | 768 | native | 4/4 | True | 0.999999994 | **0.999995370** | 0.999948070 | 0.000405074 | b8923eab85=OK | **PASS** |
| `text-en-sentence` | `The quick brown fox jumps over the lazy dog.` | 768 | native | 12/12 | True | 0.999999997 | **0.999980514** | 0.999542230 | 0.000779917 | b8923eab85=OK | **PASS** |
| `text-zh-basic` | `北京今天的天气怎么样？` | 768 | native | 8/8 | True | 1.000000008 | **0.999996471** | 0.999927657 | 0.000322724 | b8923eab85=OK | **PASS** |
| `text-code` | `def add(a, b):\n    return a + b\n` | 768 | native | 16/16 | True | 1.000000001 | **0.999990413** | 0.999777992 | 0.000568282 | b8923eab85=OK | **PASS** |
| `text-multilingual` | `GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。` | 768 | native | 22/22 | True | 1.000000000 | **0.999993772** | 0.999904531 | 0.000484495 | b8923eab85=OK | **PASS** |
| `text-raw-literal` | `task: search result \| query: What is the capital of France?` | 768 | native | 16/16 | True | 1.000000000 | **0.999997124** | 0.999948326 | 0.000289869 | b8923eab85=OK | **PASS** |
| `text-punctuation-whitespace` | `  Leading and trailing spaces, commas, semicolons; tabs\tok!  ` | 768 | native | 18/18 | True | 1.000000001 | **0.999992436** | 0.999898393 | 0.000504316 | b8923eab85=OK | **PASS** |
| `text-near-bucket` | `A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable.` | 768 | native | 53/53 | True | 0.999999996 | **0.999994639** | 0.999882220 | 0.000483569 | b8923eab85=OK | **PASS** |
| `text-at-bucket-64` | `EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds` | 768 | native | 64/64 | True | 1.000000001 | **0.999994185** | 0.999738348 | 0.000391973 | b8923eab85=OK | **PASS** |
| `text-en-short` | `hello world` | 128 | mrl | 4/4 | True | 1.000000010 | **0.999997179** | — | 0.000616706 | 7438f3cfd0=OK | **PASS** |
| `text-en-short` | `hello world` | 256 | mrl | 4/4 | True | 0.999999991 | **0.999995982** | — | 0.000533380 | 26ed7a7c59=OK | **PASS** |
| `text-en-short` | `hello world` | 512 | mrl | 4/4 | True | 0.999999998 | **0.999995482** | — | 0.000443308 | 9ed84b7d19=OK | **PASS** |
| `text-en-short` | `hello world` | 768 | mrl | 4/4 | True | 0.999999994 | **0.999995370** | — | 0.000405070 | b8923eab85=OK | **PASS** |
| `text-en-sentence` | `The quick brown fox jumps over the lazy dog.` | 128 | mrl | 12/12 | True | 0.999999982 | **0.999987790** | — | 0.001216373 | 7438f3cfd0=OK | **PASS** |
| `text-en-sentence` | `The quick brown fox jumps over the lazy dog.` | 256 | mrl | 12/12 | True | 0.999999996 | **0.999983706** | — | 0.001083884 | 26ed7a7c59=OK | **PASS** |
| `text-en-sentence` | `The quick brown fox jumps over the lazy dog.` | 512 | mrl | 12/12 | True | 1.000000006 | **0.999982034** | — | 0.000880146 | 9ed84b7d19=OK | **PASS** |
| `text-en-sentence` | `The quick brown fox jumps over the lazy dog.` | 768 | mrl | 12/12 | True | 0.999999997 | **0.999980514** | — | 0.000779918 | b8923eab85=OK | **PASS** |
| `text-zh-basic` | `北京今天的天气怎么样？` | 128 | mrl | 8/8 | True | 1.000000003 | **0.999998307** | — | 0.000376929 | 7438f3cfd0=OK | **PASS** |
| `text-zh-basic` | `北京今天的天气怎么样？` | 256 | mrl | 8/8 | True | 1.000000004 | **0.999997134** | — | 0.000452320 | 26ed7a7c59=OK | **PASS** |
| `text-zh-basic` | `北京今天的天气怎么样？` | 512 | mrl | 8/8 | True | 0.999999998 | **0.999996618** | — | 0.000365152 | 9ed84b7d19=OK | **PASS** |
| `text-zh-basic` | `北京今天的天气怎么样？` | 768 | mrl | 8/8 | True | 1.000000008 | **0.999996471** | — | 0.000322723 | b8923eab85=OK | **PASS** |
| `text-code` | `def add(a, b):\n    return a + b\n` | 128 | mrl | 16/16 | True | 1.000000016 | **0.999994918** | — | 0.000871581 | 7438f3cfd0=OK | **PASS** |
| `text-code` | `def add(a, b):\n    return a + b\n` | 256 | mrl | 16/16 | True | 0.999999987 | **0.999992597** | — | 0.000721974 | 26ed7a7c59=OK | **PASS** |
| `text-code` | `def add(a, b):\n    return a + b\n` | 512 | mrl | 16/16 | True | 1.000000004 | **0.999990950** | — | 0.000645929 | 9ed84b7d19=OK | **PASS** |
| `text-code` | `def add(a, b):\n    return a + b\n` | 768 | mrl | 16/16 | True | 1.000000001 | **0.999990413** | — | 0.000568282 | b8923eab85=OK | **PASS** |
| `text-multilingual` | `GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。` | 128 | mrl | 22/22 | True | 0.999999995 | **0.999995423** | — | 0.000834893 | 7438f3cfd0=OK | **PASS** |
| `text-multilingual` | `GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。` | 256 | mrl | 22/22 | True | 0.999999998 | **0.999994194** | — | 0.000695060 | 26ed7a7c59=OK | **PASS** |
| `text-multilingual` | `GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。` | 512 | mrl | 22/22 | True | 0.999999998 | **0.999994087** | — | 0.000549627 | 9ed84b7d19=OK | **PASS** |
| `text-multilingual` | `GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。` | 768 | mrl | 22/22 | True | 1.000000000 | **0.999993772** | — | 0.000484494 | b8923eab85=OK | **PASS** |
| `text-raw-literal` | `task: search result \| query: What is the capital of France?` | 128 | mrl | 16/16 | True | 1.000000009 | **0.999998135** | — | 0.000512101 | 7438f3cfd0=OK | **PASS** |
| `text-raw-literal` | `task: search result \| query: What is the capital of France?` | 256 | mrl | 16/16 | True | 0.999999994 | **0.999997370** | — | 0.000422047 | 26ed7a7c59=OK | **PASS** |
| `text-raw-literal` | `task: search result \| query: What is the capital of France?` | 512 | mrl | 16/16 | True | 1.000000003 | **0.999997114** | — | 0.000336576 | 9ed84b7d19=OK | **PASS** |
| `text-raw-literal` | `task: search result \| query: What is the capital of France?` | 768 | mrl | 16/16 | True | 1.000000000 | **0.999997124** | — | 0.000289865 | b8923eab85=OK | **PASS** |
| `text-punctuation-whitespace` | `  Leading and trailing spaces, commas, semicolons; tabs\tok!  ` | 128 | mrl | 18/18 | True | 0.999999991 | **0.999995724** | — | 0.000735830 | 7438f3cfd0=OK | **PASS** |
| `text-punctuation-whitespace` | `  Leading and trailing spaces, commas, semicolons; tabs\tok!  ` | 256 | mrl | 18/18 | True | 1.000000003 | **0.999993872** | — | 0.000640884 | 26ed7a7c59=OK | **PASS** |
| `text-punctuation-whitespace` | `  Leading and trailing spaces, commas, semicolons; tabs\tok!  ` | 512 | mrl | 18/18 | True | 1.000000007 | **0.999992812** | — | 0.000573006 | 9ed84b7d19=OK | **PASS** |
| `text-punctuation-whitespace` | `  Leading and trailing spaces, commas, semicolons; tabs\tok!  ` | 768 | mrl | 18/18 | True | 1.000000001 | **0.999992436** | — | 0.000504316 | b8923eab85=OK | **PASS** |
| `text-near-bucket` | `A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable.` | 128 | mrl | 53/53 | True | 1.000000011 | **0.999996647** | — | 0.000544944 | 7438f3cfd0=OK | **PASS** |
| `text-near-bucket` | `A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable.` | 256 | mrl | 53/53 | True | 0.999999994 | **0.999995129** | — | 0.000626665 | 26ed7a7c59=OK | **PASS** |
| `text-near-bucket` | `A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable.` | 512 | mrl | 53/53 | True | 1.000000000 | **0.999994755** | — | 0.000550401 | 9ed84b7d19=OK | **PASS** |
| `text-near-bucket` | `A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable.` | 768 | mrl | 53/53 | True | 0.999999996 | **0.999994639** | — | 0.000483569 | b8923eab85=OK | **PASS** |
| `text-at-bucket-64` | `EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds` | 128 | mrl | 64/64 | True | 0.999999989 | **0.999996209** | — | 0.000646561 | 7438f3cfd0=OK | **PASS** |
| `text-at-bucket-64` | `EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds` | 256 | mrl | 64/64 | True | 1.000000013 | **0.999995222** | — | 0.000550155 | 26ed7a7c59=OK | **PASS** |
| `text-at-bucket-64` | `EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds` | 512 | mrl | 64/64 | True | 0.999999997 | **0.999994526** | — | 0.000441691 | 9ed84b7d19=OK | **PASS** |
| `text-at-bucket-64` | `EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds` | 768 | mrl | 64/64 | True | 1.000000001 | **0.999994185** | — | 0.000391972 | b8923eab85=OK | **PASS** |

- 冷启动向量汇总：45/45 通过，同源余弦最小 0.999980514，官方高精度余弦最小（对照）0.999542230。
- 热缓存重启：ready_ms=1419.3，缓存命中/动作=hit/load，冷热输出最大绝对差=0.000000000，manifest 不变=True，report 不变=True，热向量 45/45 通过，同源余弦最小 0.999980514；结果 **PASS**（日志 [cold.log](t53b3-mlx-cross-backend-fidelity.gemma-affine-uniform-8bit-g64.cold.log) / [warm.log](t53b3-mlx-cross-backend-fidelity.gemma-affine-uniform-8bit-g64.warm.log)）。

#### gemma-mxfp-mixed-overrides

- **输入**：只读源 `/Volumes/外挂/cache/gemma-mlx-mxfp/mixed-overrides`；default mxfp4-g32; embed_tokens/layer0 v_proj/layer23 o_proj kept BF16; mxfp8-g32 overrides; affine g32/g64/g128 4/6/8-bit overrides; explicit true and same-mode object overrides
- **配置量化/覆盖**：`{"group_size":32,"bits":4,"mode":"mxfp4"}`；源清单期望 source_dtype=`mlx-mxfp-mixed`；独立推导 source_dtype=`mlx-mxfp-mixed`、format=`mlx-mxfp`、量化模块=216、高精度模块=3、schemes={"4bit-g128": 1, "4bit-g32": 1, "4bit-g64": 1, "6bit-g64": 1, "8bit-g128": 1, "mxfp4-g32": 207, "mxfp8-g32": 4}
- **高精度保留模块**（3）：`language_model.embed_tokens`, `language_model.layers.0.self_attn.v_proj`, `language_model.layers.23.self_attn.o_proj`
- **配置/权重/分词器 SHA-256**：config.json=`72b850b1b6b671b6`, model.safetensors=`bbd44952f3aa45a4`, tokenizer.json=`4d777ef5bdc1aa36`
- **同源参考**：`/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t53b3-mlx-cross-backend-fidelity/tools/t18a_reference/references/google-embeddinggemma-2/mlx_mxfp_cases.json`（SHA-256 `61f89ed7e9e1b8c8`，same-source-cpu-fp32-dequantized-pytorch；门限≥0.995；9 条输入 × [128, 256, 512, 768] 维）；官方高精度余弦仅对照记录。

| 预期/实际项 | 预期 | 实际 | 结果 |
| --- | --- | --- | --- |
| source_dtype | `mlx-mxfp-mixed` | `mlx-mxfp-mixed` | PASS |
| requested_quant | `original` | `original` | PASS |
| profile | `fp16` | `fp16` | PASS |
| effective_profile | `fp16` | `fp16` | PASS |
| weight_conversion | `mlx-mxfp-mixed-to-coreml-fp16+bf16-embedding-table` | `mlx-mxfp-mixed-to-coreml-fp16+bf16-embedding-table` | PASS |
| output_dimensions / mrl_dimensions | `768 / [128, 256, 512, 768]` | `768 / [128, 256, 512, 768]` | PASS |
| normalization / pooling | `l2 / mean` | `l2 / mean` | PASS |
| weight_source_sha256 | `03ba11460da7f1727253b187ea645dcd6ccaad03e76fa7ab39ed8884ca5f9a32` | `03ba11460da7f1727253b187ea645dcd6ccaad03e76fa7ab39ed8884ca5f9a32` | PASS |
| index_signature_preimage | `GhostAneEmbed\|index-signature-v1\|model=embeddinggemma-2\|dimensions=768\|normalization=l2\|weight_source_sha256=03ba11460da7f1727253b187ea645dcd6ccaad03e76fa7ab39ed8884ca5f9a32\|profile=fp16\|compute_units=cpuAndNeuralEngine` | `GhostAneEmbed\|index-signature-v1\|model=embeddinggemma-2\|dimensions=768\|normalization=l2\|weight_source_sha256=03ba11460da7f1727253b187ea645dcd6ccaad03e76fa7ab39ed8884ca5f9a32\|profile=fp16\|compute_units=cpuAndNeuralEngine` | PASS |
| IndexSignature d=128 | `6bb77c86e9507d2685d42aa47dbe2b3bfd2138861607572685f2b8593900bf95` | `6bb77c86e9507d2685d42aa47dbe2b3bfd2138861607572685f2b8593900bf95` | PASS |
| IndexSignature d=256 | `9ea5c3aca090491dc53c4fb79bec5ce70bb9b685560f613c64fcb45646e4d29c` | `9ea5c3aca090491dc53c4fb79bec5ce70bb9b685560f613c64fcb45646e4d29c` | PASS |
| IndexSignature d=512 | `fb08556f29b7f48a723e9d38c22d08c8a8d789bf782bf3c898df41325bb2ace6` | `fb08556f29b7f48a723e9d38c22d08c8a8d789bf782bf3c898df41325bb2ace6` | PASS |
| IndexSignature d=768 | `d3913c3e7a631fd6b749e247c3cd882a2110db00072762ff4047dfeb7d05e541` | `d3913c3e7a631fd6b749e247c3cd882a2110db00072762ff4047dfeb7d05e541` | PASS |
| 冷启动日志（cache/conversion/convert/overflow） | decision=miss action=compile compile_calls=1 / generated / source_dtype=mlx-mxfp-mixed / 0 溢出 / 0 非有限 | miss / compile / generated / 0 / 0 | PASS |
| 冷启动计算计划 | function=embed_64 且 neural_engine 权重存在 | `ghost-ane-embed: compute plan: function=embed_64 ops=4784; neural_engine ops=4322 weight=1.000000; unassigned ops=462 weight=0.000000` | PASS |
| manifest/report/文件/元数据审计 | 全部一致 | manifest=True、report=True、generated_files=True、metadata=True | PASS |
| 超长输入拒绝（600×a） | HTTP 400，含 77 tokens / exceeds / 64-token 诊断 | HTTP 400，`{"error":"input is too long: 77 tokens exceeds the configured 64-token context limit; start the service with --allow-tru` | PASS |

**逐项向量参考对照（冷启动，输入/预期/实际）**

| case | 输入 | 维度 | 类型 | token 预期/实际 | 有限 | L2 范数 | 同源 CPU FP32 余弦（≥0.995） | 官方高精度余弦（对照） | 最大绝对差 vs 同源 | IndexSignature 预期=实际 | 结果 |
| --- | --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| `text-en-short` | `hello world` | 768 | native | 4/4 | True | 0.999999998 | **0.999995592** | 0.990478864 | 0.000336286 | d3913c3e7a=OK | **PASS** |
| `text-en-sentence` | `The quick brown fox jumps over the lazy dog.` | 768 | native | 12/12 | True | 0.999999998 | **0.999984466** | 0.966500885 | 0.000685520 | d3913c3e7a=OK | **PASS** |
| `text-zh-basic` | `北京今天的天气怎么样？` | 768 | native | 8/8 | True | 0.999999998 | **0.999996820** | 0.991354027 | 0.000327591 | d3913c3e7a=OK | **PASS** |
| `text-code` | `def add(a, b):\n    return a + b\n` | 768 | native | 16/16 | True | 1.000000004 | **0.999991814** | 0.969267468 | 0.000463845 | d3913c3e7a=OK | **PASS** |
| `text-multilingual` | `GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。` | 768 | native | 22/22 | True | 0.999999999 | **0.999994399** | 0.986595283 | 0.000409774 | d3913c3e7a=OK | **PASS** |
| `text-raw-literal` | `task: search result \| query: What is the capital of France?` | 768 | native | 16/16 | True | 0.999999995 | **0.999997728** | 0.990664782 | 0.000246326 | d3913c3e7a=OK | **PASS** |
| `text-punctuation-whitespace` | `  Leading and trailing spaces, commas, semicolons; tabs\tok!  ` | 768 | native | 18/18 | True | 1.000000004 | **0.999994602** | 0.982621337 | 0.000400186 | d3913c3e7a=OK | **PASS** |
| `text-near-bucket` | `A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable.` | 768 | native | 53/53 | True | 1.000000002 | **0.999997036** | 0.986346415 | 0.000276558 | d3913c3e7a=OK | **PASS** |
| `text-at-bucket-64` | `EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds` | 768 | native | 64/64 | True | 1.000000006 | **0.999996940** | 0.985264186 | 0.000347506 | d3913c3e7a=OK | **PASS** |
| `text-en-short` | `hello world` | 128 | mrl | 4/4 | True | 1.000000001 | **0.999998272** | — | 0.000386265 | 6bb77c86e9=OK | **PASS** |
| `text-en-short` | `hello world` | 256 | mrl | 4/4 | True | 1.000000010 | **0.999997208** | — | 0.000473176 | 9ea5c3aca0=OK | **PASS** |
| `text-en-short` | `hello world` | 512 | mrl | 4/4 | True | 1.000000002 | **0.999995953** | — | 0.000379655 | fb08556f29=OK | **PASS** |
| `text-en-short` | `hello world` | 768 | mrl | 4/4 | True | 0.999999998 | **0.999995592** | — | 0.000336286 | d3913c3e7a=OK | **PASS** |
| `text-en-sentence` | `The quick brown fox jumps over the lazy dog.` | 128 | mrl | 12/12 | True | 0.999999997 | **0.999989540** | — | 0.001122549 | 6bb77c86e9=OK | **PASS** |
| `text-en-sentence` | `The quick brown fox jumps over the lazy dog.` | 256 | mrl | 12/12 | True | 0.999999990 | **0.999984999** | — | 0.000986956 | 9ea5c3aca0=OK | **PASS** |
| `text-en-sentence` | `The quick brown fox jumps over the lazy dog.` | 512 | mrl | 12/12 | True | 0.999999996 | **0.999984505** | — | 0.000782205 | fb08556f29=OK | **PASS** |
| `text-en-sentence` | `The quick brown fox jumps over the lazy dog.` | 768 | mrl | 12/12 | True | 0.999999998 | **0.999984466** | — | 0.000685517 | d3913c3e7a=OK | **PASS** |
| `text-zh-basic` | `北京今天的天气怎么样？` | 128 | mrl | 8/8 | True | 0.999999999 | **0.999998407** | — | 0.000450374 | 6bb77c86e9=OK | **PASS** |
| `text-zh-basic` | `北京今天的天气怎么样？` | 256 | mrl | 8/8 | True | 0.999999995 | **0.999997419** | — | 0.000458690 | 9ea5c3aca0=OK | **PASS** |
| `text-zh-basic` | `北京今天的天气怎么样？` | 512 | mrl | 8/8 | True | 0.999999997 | **0.999997089** | — | 0.000370763 | fb08556f29=OK | **PASS** |
| `text-zh-basic` | `北京今天的天气怎么样？` | 768 | mrl | 8/8 | True | 0.999999998 | **0.999996820** | — | 0.000327597 | d3913c3e7a=OK | **PASS** |
| `text-code` | `def add(a, b):\n    return a + b\n` | 128 | mrl | 16/16 | True | 1.000000012 | **0.999995659** | — | 0.000580680 | 6bb77c86e9=OK | **PASS** |
| `text-code` | `def add(a, b):\n    return a + b\n` | 256 | mrl | 16/16 | True | 1.000000009 | **0.999993275** | — | 0.000579522 | 9ea5c3aca0=OK | **PASS** |
| `text-code` | `def add(a, b):\n    return a + b\n` | 512 | mrl | 16/16 | True | 1.000000003 | **0.999992166** | — | 0.000528165 | fb08556f29=OK | **PASS** |
| `text-code` | `def add(a, b):\n    return a + b\n` | 768 | mrl | 16/16 | True | 1.000000004 | **0.999991814** | — | 0.000463845 | d3913c3e7a=OK | **PASS** |
| `text-multilingual` | `GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。` | 128 | mrl | 22/22 | True | 0.999999991 | **0.999996300** | — | 0.000590282 | 6bb77c86e9=OK | **PASS** |
| `text-multilingual` | `GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。` | 256 | mrl | 22/22 | True | 1.000000008 | **0.999995408** | — | 0.000510297 | 9ea5c3aca0=OK | **PASS** |
| `text-multilingual` | `GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。` | 512 | mrl | 22/22 | True | 0.999999999 | **0.999994835** | — | 0.000466886 | fb08556f29=OK | **PASS** |
| `text-multilingual` | `GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。` | 768 | mrl | 22/22 | True | 0.999999999 | **0.999994399** | — | 0.000409772 | d3913c3e7a=OK | **PASS** |
| `text-raw-literal` | `task: search result \| query: What is the capital of France?` | 128 | mrl | 16/16 | True | 1.000000008 | **0.999998458** | — | 0.000410092 | 6bb77c86e9=OK | **PASS** |
| `text-raw-literal` | `task: search result \| query: What is the capital of France?` | 256 | mrl | 16/16 | True | 0.999999997 | **0.999997944** | — | 0.000360141 | 9ea5c3aca0=OK | **PASS** |
| `text-raw-literal` | `task: search result \| query: What is the capital of France?` | 512 | mrl | 16/16 | True | 0.999999999 | **0.999997769** | — | 0.000285721 | fb08556f29=OK | **PASS** |
| `text-raw-literal` | `task: search result \| query: What is the capital of France?` | 768 | mrl | 16/16 | True | 0.999999995 | **0.999997728** | — | 0.000246326 | d3913c3e7a=OK | **PASS** |
| `text-punctuation-whitespace` | `  Leading and trailing spaces, commas, semicolons; tabs\tok!  ` | 128 | mrl | 18/18 | True | 1.000000005 | **0.999997118** | — | 0.000610086 | 6bb77c86e9=OK | **PASS** |
| `text-punctuation-whitespace` | `  Leading and trailing spaces, commas, semicolons; tabs\tok!  ` | 256 | mrl | 18/18 | True | 0.999999996 | **0.999995571** | — | 0.000567053 | 9ea5c3aca0=OK | **PASS** |
| `text-punctuation-whitespace` | `  Leading and trailing spaces, commas, semicolons; tabs\tok!  ` | 512 | mrl | 18/18 | True | 0.999999992 | **0.999994848** | — | 0.000453261 | fb08556f29=OK | **PASS** |
| `text-punctuation-whitespace` | `  Leading and trailing spaces, commas, semicolons; tabs\tok!  ` | 768 | mrl | 18/18 | True | 1.000000004 | **0.999994602** | — | 0.000400186 | d3913c3e7a=OK | **PASS** |
| `text-near-bucket` | `A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable.` | 128 | mrl | 53/53 | True | 0.999999997 | **0.999998395** | — | 0.000466421 | 6bb77c86e9=OK | **PASS** |
| `text-near-bucket` | `A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable.` | 256 | mrl | 53/53 | True | 0.999999998 | **0.999997373** | — | 0.000396973 | 9ea5c3aca0=OK | **PASS** |
| `text-near-bucket` | `A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable.` | 512 | mrl | 53/53 | True | 0.999999996 | **0.999997128** | — | 0.000315244 | fb08556f29=OK | **PASS** |
| `text-near-bucket` | `A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable.` | 768 | mrl | 53/53 | True | 1.000000002 | **0.999997036** | — | 0.000276558 | d3913c3e7a=OK | **PASS** |
| `text-at-bucket-64` | `EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds` | 128 | mrl | 64/64 | True | 0.999999998 | **0.999997934** | — | 0.000596879 | 6bb77c86e9=OK | **PASS** |
| `text-at-bucket-64` | `EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds` | 256 | mrl | 64/64 | True | 1.000000014 | **0.999997274** | — | 0.000496440 | 9ea5c3aca0=OK | **PASS** |
| `text-at-bucket-64` | `EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds` | 512 | mrl | 64/64 | True | 1.000000003 | **0.999997097** | — | 0.000394659 | fb08556f29=OK | **PASS** |
| `text-at-bucket-64` | `EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds` | 768 | mrl | 64/64 | True | 1.000000006 | **0.999996940** | — | 0.000347505 | d3913c3e7a=OK | **PASS** |

- 冷启动向量汇总：45/45 通过，同源余弦最小 0.999984466，官方高精度余弦最小（对照）0.966500885。
- 热缓存重启：ready_ms=1397.3，缓存命中/动作=hit/load，冷热输出最大绝对差=0.000000000，manifest 不变=True，report 不变=True，热向量 45/45 通过，同源余弦最小 0.999984466；结果 **PASS**（日志 [cold.log](t53b3-mlx-cross-backend-fidelity.gemma-mxfp-mixed-overrides.cold.log) / [warm.log](t53b3-mlx-cross-backend-fidelity.gemma-mxfp-mixed-overrides.warm.log)）。
- 外部 ANE 硬件跟踪（IOKit H1xANELoadBalancer，pid=81028 归属=True）：30 次真实 HTTP 全部 200=True；延迟 p50=3.8520 ms、p95=4.5517 ms、max=5.9240 ms；快照 [ioreg-during](t53b3-mlx-cross-backend-fidelity.gemma-mxfp-mixed-overrides.ane-ioreg-during.txt)。

#### gemma-mxfp-uniform-mxfp4-g32

- **输入**：只读源 `/Volumes/外挂/cache/gemma-mlx-mxfp/uniform-mxfp4-g32`；uniform MLX mxfp4 (OCP E2M1, UE8M0 shared scale, group_size=32, no biases) on all 219 text-trunk quantizable modules
- **配置量化/覆盖**：`{"group_size":32,"bits":4,"mode":"mxfp4"}`；源清单期望 source_dtype=`mlx-mxfp4-g32`；独立推导 source_dtype=`mlx-mxfp4-g32`、format=`mlx-mxfp`、量化模块=219、高精度模块=0、schemes={"mxfp4-g32": 219}
- **配置/权重/分词器 SHA-256**：config.json=`9ec0a71592550c0e`, model.safetensors=`5f45d3b7ef551d7f`, tokenizer.json=`4d777ef5bdc1aa36`
- **同源参考**：`/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t53b3-mlx-cross-backend-fidelity/tools/t18a_reference/references/google-embeddinggemma-2/mlx_mxfp_cases.json`（SHA-256 `61f89ed7e9e1b8c8`，same-source-cpu-fp32-dequantized-pytorch；门限≥0.995；9 条输入 × [128, 256, 512, 768] 维）；官方高精度余弦仅对照记录。

| 预期/实际项 | 预期 | 实际 | 结果 |
| --- | --- | --- | --- |
| source_dtype | `mlx-mxfp4-g32` | `mlx-mxfp4-g32` | PASS |
| requested_quant | `original` | `original` | PASS |
| profile | `fp16` | `fp16` | PASS |
| effective_profile | `fp16` | `fp16` | PASS |
| weight_conversion | `mlx-mxfp4-g32-to-coreml-fp16+bf16-embedding-table` | `mlx-mxfp4-g32-to-coreml-fp16+bf16-embedding-table` | PASS |
| output_dimensions / mrl_dimensions | `768 / [128, 256, 512, 768]` | `768 / [128, 256, 512, 768]` | PASS |
| normalization / pooling | `l2 / mean` | `l2 / mean` | PASS |
| weight_source_sha256 | `6c3b6131f17f3fe09f04eb953e9f3d6f18982bf90958d1241ba20c874f92ec3d` | `6c3b6131f17f3fe09f04eb953e9f3d6f18982bf90958d1241ba20c874f92ec3d` | PASS |
| index_signature_preimage | `GhostAneEmbed\|index-signature-v1\|model=embeddinggemma-2\|dimensions=768\|normalization=l2\|weight_source_sha256=6c3b6131f17f3fe09f04eb953e9f3d6f18982bf90958d1241ba20c874f92ec3d\|profile=fp16\|compute_units=cpuAndNeuralEngine` | `GhostAneEmbed\|index-signature-v1\|model=embeddinggemma-2\|dimensions=768\|normalization=l2\|weight_source_sha256=6c3b6131f17f3fe09f04eb953e9f3d6f18982bf90958d1241ba20c874f92ec3d\|profile=fp16\|compute_units=cpuAndNeuralEngine` | PASS |
| IndexSignature d=128 | `053e1c9381bac3149d0a28248253c2d8595a12c783d503973b2f6e5c93bee964` | `053e1c9381bac3149d0a28248253c2d8595a12c783d503973b2f6e5c93bee964` | PASS |
| IndexSignature d=256 | `f633853b2865eab22ba1641a2ab098f91e528f96a6f944c010d2ccf40eee42a5` | `f633853b2865eab22ba1641a2ab098f91e528f96a6f944c010d2ccf40eee42a5` | PASS |
| IndexSignature d=512 | `cbdea76457fdc7d3f4ab209f1680a7d8da32106f993a9e3eee6b13960ed90139` | `cbdea76457fdc7d3f4ab209f1680a7d8da32106f993a9e3eee6b13960ed90139` | PASS |
| IndexSignature d=768 | `22584f076cee13b9abacf7e8cab1d30e9878b0c990d7e439f70fa71988a08778` | `22584f076cee13b9abacf7e8cab1d30e9878b0c990d7e439f70fa71988a08778` | PASS |
| 冷启动日志（cache/conversion/convert/overflow） | decision=miss action=compile compile_calls=1 / generated / source_dtype=mlx-mxfp4-g32 / 0 溢出 / 0 非有限 | miss / compile / generated / 0 / 0 | PASS |
| 冷启动计算计划 | function=embed_64 且 neural_engine 权重存在 | `ghost-ane-embed: compute plan: function=embed_64 ops=4784; neural_engine ops=4322 weight=1.000000; unassigned ops=462 weight=0.000000` | PASS |
| manifest/report/文件/元数据审计 | 全部一致 | manifest=True、report=True、generated_files=True、metadata=True | PASS |
| 超长输入拒绝（600×a） | HTTP 400，含 77 tokens / exceeds / 64-token 诊断 | HTTP 400，`{"error":"input is too long: 77 tokens exceeds the configured 64-token context limit; start the service with --allow-tru` | PASS |

**逐项向量参考对照（冷启动，输入/预期/实际）**

| case | 输入 | 维度 | 类型 | token 预期/实际 | 有限 | L2 范数 | 同源 CPU FP32 余弦（≥0.995） | 官方高精度余弦（对照） | 最大绝对差 vs 同源 | IndexSignature 预期=实际 | 结果 |
| --- | --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| `text-en-short` | `hello world` | 768 | native | 4/4 | True | 0.999999997 | **0.999995948** | 0.984965913 | 0.000377391 | 22584f076c=OK | **PASS** |
| `text-en-sentence` | `The quick brown fox jumps over the lazy dog.` | 768 | native | 12/12 | True | 1.000000003 | **0.999993824** | 0.944525078 | 0.000515916 | 22584f076c=OK | **PASS** |
| `text-zh-basic` | `北京今天的天气怎么样？` | 768 | native | 8/8 | True | 1.000000003 | **0.999996767** | 0.984929682 | 0.000307269 | 22584f076c=OK | **PASS** |
| `text-code` | `def add(a, b):\n    return a + b\n` | 768 | native | 16/16 | True | 1.000000005 | **0.999990961** | 0.958066581 | 0.000611323 | 22584f076c=OK | **PASS** |
| `text-multilingual` | `GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。` | 768 | native | 22/22 | True | 1.000000002 | **0.999995707** | 0.979696287 | 0.000342134 | 22584f076c=OK | **PASS** |
| `text-raw-literal` | `task: search result \| query: What is the capital of France?` | 768 | native | 16/16 | True | 1.000000005 | **0.999997790** | 0.984246178 | 0.000287920 | 22584f076c=OK | **PASS** |
| `text-punctuation-whitespace` | `  Leading and trailing spaces, commas, semicolons; tabs\tok!  ` | 768 | native | 18/18 | True | 0.999999997 | **0.999994209** | 0.969815769 | 0.000481170 | 22584f076c=OK | **PASS** |
| `text-near-bucket` | `A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable.` | 768 | native | 53/53 | True | 1.000000002 | **0.999996267** | 0.977909196 | 0.000380844 | 22584f076c=OK | **PASS** |
| `text-at-bucket-64` | `EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds` | 768 | native | 64/64 | True | 0.999999997 | **0.999995901** | 0.971964010 | 0.000483595 | 22584f076c=OK | **PASS** |
| `text-en-short` | `hello world` | 128 | mrl | 4/4 | True | 1.000000007 | **0.999998251** | — | 0.000610485 | 053e1c9381=OK | **PASS** |
| `text-en-short` | `hello world` | 256 | mrl | 4/4 | True | 1.000000011 | **0.999996915** | — | 0.000523352 | f633853b28=OK | **PASS** |
| `text-en-short` | `hello world` | 512 | mrl | 4/4 | True | 0.999999997 | **0.999996327** | — | 0.000426054 | cbdea76457=OK | **PASS** |
| `text-en-short` | `hello world` | 768 | mrl | 4/4 | True | 0.999999997 | **0.999995948** | — | 0.000377391 | 22584f076c=OK | **PASS** |
| `text-en-sentence` | `The quick brown fox jumps over the lazy dog.` | 128 | mrl | 12/12 | True | 0.999999999 | **0.999995741** | — | 0.000845877 | 053e1c9381=OK | **PASS** |
| `text-en-sentence` | `The quick brown fox jumps over the lazy dog.` | 256 | mrl | 12/12 | True | 0.999999985 | **0.999994802** | — | 0.000733949 | f633853b28=OK | **PASS** |
| `text-en-sentence` | `The quick brown fox jumps over the lazy dog.` | 512 | mrl | 12/12 | True | 1.000000000 | **0.999994220** | — | 0.000587266 | cbdea76457=OK | **PASS** |
| `text-en-sentence` | `The quick brown fox jumps over the lazy dog.` | 768 | mrl | 12/12 | True | 1.000000003 | **0.999993824** | — | 0.000515916 | 22584f076c=OK | **PASS** |
| `text-zh-basic` | `北京今天的天气怎么样？` | 128 | mrl | 8/8 | True | 1.000000007 | **0.999998230** | — | 0.000430541 | 053e1c9381=OK | **PASS** |
| `text-zh-basic` | `北京今天的天气怎么样？` | 256 | mrl | 8/8 | True | 0.999999992 | **0.999997556** | — | 0.000370848 | f633853b28=OK | **PASS** |
| `text-zh-basic` | `北京今天的天气怎么样？` | 512 | mrl | 8/8 | True | 1.000000000 | **0.999996914** | — | 0.000351783 | cbdea76457=OK | **PASS** |
| `text-zh-basic` | `北京今天的天气怎么样？` | 768 | mrl | 8/8 | True | 1.000000003 | **0.999996767** | — | 0.000307267 | 22584f076c=OK | **PASS** |
| `text-code` | `def add(a, b):\n    return a + b\n` | 128 | mrl | 16/16 | True | 0.999999990 | **0.999995493** | — | 0.000791097 | 053e1c9381=OK | **PASS** |
| `text-code` | `def add(a, b):\n    return a + b\n` | 256 | mrl | 16/16 | True | 0.999999998 | **0.999992652** | — | 0.000669754 | f633853b28=OK | **PASS** |
| `text-code` | `def add(a, b):\n    return a + b\n` | 512 | mrl | 16/16 | True | 0.999999997 | **0.999991419** | — | 0.000692885 | cbdea76457=OK | **PASS** |
| `text-code` | `def add(a, b):\n    return a + b\n` | 768 | mrl | 16/16 | True | 1.000000005 | **0.999990961** | — | 0.000611322 | 22584f076c=OK | **PASS** |
| `text-multilingual` | `GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。` | 128 | mrl | 22/22 | True | 0.999999996 | **0.999996917** | — | 0.000493968 | 053e1c9381=OK | **PASS** |
| `text-multilingual` | `GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。` | 256 | mrl | 22/22 | True | 1.000000009 | **0.999996213** | — | 0.000491615 | f633853b28=OK | **PASS** |
| `text-multilingual` | `GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。` | 512 | mrl | 22/22 | True | 0.999999997 | **0.999995938** | — | 0.000389476 | cbdea76457=OK | **PASS** |
| `text-multilingual` | `GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。` | 768 | mrl | 22/22 | True | 1.000000002 | **0.999995707** | — | 0.000342131 | 22584f076c=OK | **PASS** |
| `text-raw-literal` | `task: search result \| query: What is the capital of France?` | 128 | mrl | 16/16 | True | 0.999999996 | **0.999998772** | — | 0.000367636 | 053e1c9381=OK | **PASS** |
| `text-raw-literal` | `task: search result \| query: What is the capital of France?` | 256 | mrl | 16/16 | True | 1.000000005 | **0.999997994** | — | 0.000374783 | f633853b28=OK | **PASS** |
| `text-raw-literal` | `task: search result \| query: What is the capital of France?` | 512 | mrl | 16/16 | True | 1.000000004 | **0.999997874** | — | 0.000335963 | cbdea76457=OK | **PASS** |
| `text-raw-literal` | `task: search result \| query: What is the capital of France?` | 768 | mrl | 16/16 | True | 1.000000005 | **0.999997790** | — | 0.000287904 | 22584f076c=OK | **PASS** |
| `text-punctuation-whitespace` | `  Leading and trailing spaces, commas, semicolons; tabs\tok!  ` | 128 | mrl | 18/18 | True | 1.000000001 | **0.999996906** | — | 0.000694028 | 053e1c9381=OK | **PASS** |
| `text-punctuation-whitespace` | `  Leading and trailing spaces, commas, semicolons; tabs\tok!  ` | 256 | mrl | 18/18 | True | 1.000000001 | **0.999995358** | — | 0.000594508 | f633853b28=OK | **PASS** |
| `text-punctuation-whitespace` | `  Leading and trailing spaces, commas, semicolons; tabs\tok!  ` | 512 | mrl | 18/18 | True | 0.999999998 | **0.999994457** | — | 0.000544317 | cbdea76457=OK | **PASS** |
| `text-punctuation-whitespace` | `  Leading and trailing spaces, commas, semicolons; tabs\tok!  ` | 768 | mrl | 18/18 | True | 0.999999997 | **0.999994209** | — | 0.000481171 | 22584f076c=OK | **PASS** |
| `text-near-bucket` | `A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable.` | 128 | mrl | 53/53 | True | 0.999999982 | **0.999997258** | — | 0.000522144 | 053e1c9381=OK | **PASS** |
| `text-near-bucket` | `A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable.` | 256 | mrl | 53/53 | True | 0.999999999 | **0.999996328** | — | 0.000503006 | f633853b28=OK | **PASS** |
| `text-near-bucket` | `A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable.` | 512 | mrl | 53/53 | True | 1.000000000 | **0.999996327** | — | 0.000404803 | cbdea76457=OK | **PASS** |
| `text-near-bucket` | `A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable.` | 768 | mrl | 53/53 | True | 1.000000002 | **0.999996267** | — | 0.000380860 | 22584f076c=OK | **PASS** |
| `text-at-bucket-64` | `EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds` | 128 | mrl | 64/64 | True | 1.000000006 | **0.999997646** | — | 0.000828345 | 053e1c9381=OK | **PASS** |
| `text-at-bucket-64` | `EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds` | 256 | mrl | 64/64 | True | 0.999999990 | **0.999996387** | — | 0.000686007 | f633853b28=OK | **PASS** |
| `text-at-bucket-64` | `EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds` | 512 | mrl | 64/64 | True | 0.999999997 | **0.999996006** | — | 0.000544540 | cbdea76457=OK | **PASS** |
| `text-at-bucket-64` | `EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds` | 768 | mrl | 64/64 | True | 0.999999997 | **0.999995901** | — | 0.000483596 | 22584f076c=OK | **PASS** |

- 冷启动向量汇总：45/45 通过，同源余弦最小 0.999990961，官方高精度余弦最小（对照）0.944525078。
- 热缓存重启：ready_ms=1456.6，缓存命中/动作=hit/load，冷热输出最大绝对差=0.000000000，manifest 不变=True，report 不变=True，热向量 45/45 通过，同源余弦最小 0.999990961；结果 **PASS**（日志 [cold.log](t53b3-mlx-cross-backend-fidelity.gemma-mxfp-uniform-mxfp4-g32.cold.log) / [warm.log](t53b3-mlx-cross-backend-fidelity.gemma-mxfp-uniform-mxfp4-g32.warm.log)）。

#### gemma-mxfp-uniform-mxfp8-g32

- **输入**：只读源 `/Volumes/外挂/cache/gemma-mlx-mxfp/uniform-mxfp8-g32`；uniform MLX mxfp8 (OCP E4M3, UE8M0 shared scale, group_size=32, no biases) on all 219 text-trunk quantizable modules
- **配置量化/覆盖**：`{"group_size":32,"bits":8,"mode":"mxfp8"}`；源清单期望 source_dtype=`mlx-mxfp8-g32`；独立推导 source_dtype=`mlx-mxfp8-g32`、format=`mlx-mxfp`、量化模块=219、高精度模块=0、schemes={"mxfp8-g32": 219}
- **配置/权重/分词器 SHA-256**：config.json=`17b6daa4ee8d4b09`, model.safetensors=`8ccd5ea7a6eb5975`, tokenizer.json=`4d777ef5bdc1aa36`
- **同源参考**：`/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t53b3-mlx-cross-backend-fidelity/tools/t18a_reference/references/google-embeddinggemma-2/mlx_mxfp_cases.json`（SHA-256 `61f89ed7e9e1b8c8`，same-source-cpu-fp32-dequantized-pytorch；门限≥0.995；9 条输入 × [128, 256, 512, 768] 维）；官方高精度余弦仅对照记录。

| 预期/实际项 | 预期 | 实际 | 结果 |
| --- | --- | --- | --- |
| source_dtype | `mlx-mxfp8-g32` | `mlx-mxfp8-g32` | PASS |
| requested_quant | `original` | `original` | PASS |
| profile | `fp16` | `fp16` | PASS |
| effective_profile | `fp16` | `fp16` | PASS |
| weight_conversion | `mlx-mxfp8-g32-to-coreml-fp16+bf16-embedding-table` | `mlx-mxfp8-g32-to-coreml-fp16+bf16-embedding-table` | PASS |
| output_dimensions / mrl_dimensions | `768 / [128, 256, 512, 768]` | `768 / [128, 256, 512, 768]` | PASS |
| normalization / pooling | `l2 / mean` | `l2 / mean` | PASS |
| weight_source_sha256 | `13903c432e8cca6c335fcd319eba7d99224b07dab132cc8b6d08f278db42c7d8` | `13903c432e8cca6c335fcd319eba7d99224b07dab132cc8b6d08f278db42c7d8` | PASS |
| index_signature_preimage | `GhostAneEmbed\|index-signature-v1\|model=embeddinggemma-2\|dimensions=768\|normalization=l2\|weight_source_sha256=13903c432e8cca6c335fcd319eba7d99224b07dab132cc8b6d08f278db42c7d8\|profile=fp16\|compute_units=cpuAndNeuralEngine` | `GhostAneEmbed\|index-signature-v1\|model=embeddinggemma-2\|dimensions=768\|normalization=l2\|weight_source_sha256=13903c432e8cca6c335fcd319eba7d99224b07dab132cc8b6d08f278db42c7d8\|profile=fp16\|compute_units=cpuAndNeuralEngine` | PASS |
| IndexSignature d=128 | `dc55a0f95bd30fac7620f35a9bd6d12fa7021ce18f98d589b3bb38ac921723b3` | `dc55a0f95bd30fac7620f35a9bd6d12fa7021ce18f98d589b3bb38ac921723b3` | PASS |
| IndexSignature d=256 | `f0e20d8c7f432c4f2b5eda25b030f65c746f0336bf96fe8ce61f4524ad3edf66` | `f0e20d8c7f432c4f2b5eda25b030f65c746f0336bf96fe8ce61f4524ad3edf66` | PASS |
| IndexSignature d=512 | `190e0e2d2d30fe8e1adc0fc2cbe7a1d2f005110a632bb0c1cab076fb7e92ced2` | `190e0e2d2d30fe8e1adc0fc2cbe7a1d2f005110a632bb0c1cab076fb7e92ced2` | PASS |
| IndexSignature d=768 | `813b03912dee4043bcc067a43ab0e2c6de23f4131391ee6702e34bd17c9d29b4` | `813b03912dee4043bcc067a43ab0e2c6de23f4131391ee6702e34bd17c9d29b4` | PASS |
| 冷启动日志（cache/conversion/convert/overflow） | decision=miss action=compile compile_calls=1 / generated / source_dtype=mlx-mxfp8-g32 / 0 溢出 / 0 非有限 | miss / compile / generated / 0 / 0 | PASS |
| 冷启动计算计划 | function=embed_64 且 neural_engine 权重存在 | `ghost-ane-embed: compute plan: function=embed_64 ops=4784; neural_engine ops=4322 weight=1.000000; unassigned ops=462 weight=0.000000` | PASS |
| manifest/report/文件/元数据审计 | 全部一致 | manifest=True、report=True、generated_files=True、metadata=True | PASS |
| 超长输入拒绝（600×a） | HTTP 400，含 77 tokens / exceeds / 64-token 诊断 | HTTP 400，`{"error":"input is too long: 77 tokens exceeds the configured 64-token context limit; start the service with --allow-tru` | PASS |

**逐项向量参考对照（冷启动，输入/预期/实际）**

| case | 输入 | 维度 | 类型 | token 预期/实际 | 有限 | L2 范数 | 同源 CPU FP32 余弦（≥0.995） | 官方高精度余弦（对照） | 最大绝对差 vs 同源 | IndexSignature 预期=实际 | 结果 |
| --- | --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| `text-en-short` | `hello world` | 768 | native | 4/4 | True | 0.999999998 | **0.999995824** | 0.999378481 | 0.000395203 | 813b03912d=OK | **PASS** |
| `text-en-sentence` | `The quick brown fox jumps over the lazy dog.` | 768 | native | 12/12 | True | 0.999999993 | **0.999984851** | 0.995314605 | 0.000702482 | 813b03912d=OK | **PASS** |
| `text-zh-basic` | `北京今天的天气怎么样？` | 768 | native | 8/8 | True | 0.999999999 | **0.999996759** | 0.999384633 | 0.000275891 | 813b03912d=OK | **PASS** |
| `text-code` | `def add(a, b):\n    return a + b\n` | 768 | native | 16/16 | True | 1.000000001 | **0.999990384** | 0.994745301 | 0.000555210 | 813b03912d=OK | **PASS** |
| `text-multilingual` | `GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。` | 768 | native | 22/22 | True | 1.000000000 | **0.999994278** | 0.999166552 | 0.000609369 | 813b03912d=OK | **PASS** |
| `text-raw-literal` | `task: search result \| query: What is the capital of France?` | 768 | native | 16/16 | True | 0.999999995 | **0.999997675** | 0.999250936 | 0.000285564 | 813b03912d=OK | **PASS** |
| `text-punctuation-whitespace` | `  Leading and trailing spaces, commas, semicolons; tabs\tok!  ` | 768 | native | 18/18 | True | 1.000000006 | **0.999993190** | 0.999131073 | 0.000475198 | 813b03912d=OK | **PASS** |
| `text-near-bucket` | `A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable.` | 768 | native | 53/53 | True | 0.999999997 | **0.999996153** | 0.999134858 | 0.000374407 | 813b03912d=OK | **PASS** |
| `text-at-bucket-64` | `EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds` | 768 | native | 64/64 | True | 0.999999998 | **0.999993268** | 0.998618948 | 0.000444502 | 813b03912d=OK | **PASS** |
| `text-en-short` | `hello world` | 128 | mrl | 4/4 | True | 1.000000024 | **0.999997700** | — | 0.000525582 | dc55a0f95b=OK | **PASS** |
| `text-en-short` | `hello world` | 256 | mrl | 4/4 | True | 1.000000008 | **0.999996879** | — | 0.000546589 | f0e20d8c7f=OK | **PASS** |
| `text-en-short` | `hello world` | 512 | mrl | 4/4 | True | 1.000000003 | **0.999996083** | — | 0.000446213 | 190e0e2d2d=OK | **PASS** |
| `text-en-short` | `hello world` | 768 | mrl | 4/4 | True | 0.999999998 | **0.999995824** | — | 0.000395203 | 813b03912d=OK | **PASS** |
| `text-en-sentence` | `The quick brown fox jumps over the lazy dog.` | 128 | mrl | 12/12 | True | 0.999999987 | **0.999991927** | — | 0.001164371 | dc55a0f95b=OK | **PASS** |
| `text-en-sentence` | `The quick brown fox jumps over the lazy dog.` | 256 | mrl | 12/12 | True | 1.000000015 | **0.999987526** | — | 0.000974374 | f0e20d8c7f=OK | **PASS** |
| `text-en-sentence` | `The quick brown fox jumps over the lazy dog.` | 512 | mrl | 12/12 | True | 0.999999998 | **0.999986220** | — | 0.000791177 | 190e0e2d2d=OK | **PASS** |
| `text-en-sentence` | `The quick brown fox jumps over the lazy dog.` | 768 | mrl | 12/12 | True | 0.999999993 | **0.999984851** | — | 0.000702479 | 813b03912d=OK | **PASS** |
| `text-zh-basic` | `北京今天的天气怎么样？` | 128 | mrl | 8/8 | True | 1.000000002 | **0.999998062** | — | 0.000456800 | dc55a0f95b=OK | **PASS** |
| `text-zh-basic` | `北京今天的天气怎么样？` | 256 | mrl | 8/8 | True | 1.000000002 | **0.999997312** | — | 0.000386185 | f0e20d8c7f=OK | **PASS** |
| `text-zh-basic` | `北京今天的天气怎么样？` | 512 | mrl | 8/8 | True | 1.000000003 | **0.999996921** | — | 0.000312787 | 190e0e2d2d=OK | **PASS** |
| `text-zh-basic` | `北京今天的天气怎么样？` | 768 | mrl | 8/8 | True | 0.999999999 | **0.999996759** | — | 0.000275893 | 813b03912d=OK | **PASS** |
| `text-code` | `def add(a, b):\n    return a + b\n` | 128 | mrl | 16/16 | True | 0.999999987 | **0.999994968** | — | 0.000822961 | dc55a0f95b=OK | **PASS** |
| `text-code` | `def add(a, b):\n    return a + b\n` | 256 | mrl | 16/16 | True | 0.999999997 | **0.999991398** | — | 0.000796840 | f0e20d8c7f=OK | **PASS** |
| `text-code` | `def add(a, b):\n    return a + b\n` | 512 | mrl | 16/16 | True | 0.999999999 | **0.999990676** | — | 0.000631697 | 190e0e2d2d=OK | **PASS** |
| `text-code` | `def add(a, b):\n    return a + b\n` | 768 | mrl | 16/16 | True | 1.000000001 | **0.999990384** | — | 0.000555207 | 813b03912d=OK | **PASS** |
| `text-multilingual` | `GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。` | 128 | mrl | 22/22 | True | 1.000000003 | **0.999996476** | — | 0.000721027 | dc55a0f95b=OK | **PASS** |
| `text-multilingual` | `GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。` | 256 | mrl | 22/22 | True | 1.000000010 | **0.999995272** | — | 0.000844940 | f0e20d8c7f=OK | **PASS** |
| `text-multilingual` | `GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。` | 512 | mrl | 22/22 | True | 1.000000008 | **0.999994461** | — | 0.000668865 | 190e0e2d2d=OK | **PASS** |
| `text-multilingual` | `GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。` | 768 | mrl | 22/22 | True | 1.000000000 | **0.999994278** | — | 0.000609369 | 813b03912d=OK | **PASS** |
| `text-raw-literal` | `task: search result \| query: What is the capital of France?` | 128 | mrl | 16/16 | True | 1.000000018 | **0.999998470** | — | 0.000396690 | dc55a0f95b=OK | **PASS** |
| `text-raw-literal` | `task: search result \| query: What is the capital of France?` | 256 | mrl | 16/16 | True | 0.999999988 | **0.999997823** | — | 0.000422944 | f0e20d8c7f=OK | **PASS** |
| `text-raw-literal` | `task: search result \| query: What is the capital of France?` | 512 | mrl | 16/16 | True | 0.999999995 | **0.999997733** | — | 0.000332170 | 190e0e2d2d=OK | **PASS** |
| `text-raw-literal` | `task: search result \| query: What is the capital of France?` | 768 | mrl | 16/16 | True | 0.999999995 | **0.999997675** | — | 0.000285563 | 813b03912d=OK | **PASS** |
| `text-punctuation-whitespace` | `  Leading and trailing spaces, commas, semicolons; tabs\tok!  ` | 128 | mrl | 18/18 | True | 0.999999993 | **0.999996599** | — | 0.000592424 | dc55a0f95b=OK | **PASS** |
| `text-punctuation-whitespace` | `  Leading and trailing spaces, commas, semicolons; tabs\tok!  ` | 256 | mrl | 18/18 | True | 1.000000009 | **0.999994687** | — | 0.000580028 | f0e20d8c7f=OK | **PASS** |
| `text-punctuation-whitespace` | `  Leading and trailing spaces, commas, semicolons; tabs\tok!  ` | 512 | mrl | 18/18 | True | 0.999999999 | **0.999993610** | — | 0.000549771 | 190e0e2d2d=OK | **PASS** |
| `text-punctuation-whitespace` | `  Leading and trailing spaces, commas, semicolons; tabs\tok!  ` | 768 | mrl | 18/18 | True | 1.000000006 | **0.999993190** | — | 0.000475190 | 813b03912d=OK | **PASS** |
| `text-near-bucket` | `A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable.` | 128 | mrl | 53/53 | True | 1.000000008 | **0.999997605** | — | 0.000591025 | dc55a0f95b=OK | **PASS** |
| `text-near-bucket` | `A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable.` | 256 | mrl | 53/53 | True | 1.000000001 | **0.999996629** | — | 0.000550199 | f0e20d8c7f=OK | **PASS** |
| `text-near-bucket` | `A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable.` | 512 | mrl | 53/53 | True | 1.000000000 | **0.999996553** | — | 0.000431177 | 190e0e2d2d=OK | **PASS** |
| `text-near-bucket` | `A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable.` | 768 | mrl | 53/53 | True | 0.999999997 | **0.999996153** | — | 0.000374405 | 813b03912d=OK | **PASS** |
| `text-at-bucket-64` | `EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds` | 128 | mrl | 64/64 | True | 0.999999993 | **0.999996651** | — | 0.000702482 | dc55a0f95b=OK | **PASS** |
| `text-at-bucket-64` | `EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds` | 256 | mrl | 64/64 | True | 1.000000001 | **0.999994391** | — | 0.000641626 | f0e20d8c7f=OK | **PASS** |
| `text-at-bucket-64` | `EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds` | 512 | mrl | 64/64 | True | 1.000000005 | **0.999993311** | — | 0.000504509 | 190e0e2d2d=OK | **PASS** |
| `text-at-bucket-64` | `EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds` | 768 | mrl | 64/64 | True | 0.999999998 | **0.999993268** | — | 0.000444495 | 813b03912d=OK | **PASS** |

- 冷启动向量汇总：45/45 通过，同源余弦最小 0.999984851，官方高精度余弦最小（对照）0.994745301。
- 热缓存重启：ready_ms=1428.7，缓存命中/动作=hit/load，冷热输出最大绝对差=0.000000000，manifest 不变=True，report 不变=True，热向量 45/45 通过，同源余弦最小 0.999984851；结果 **PASS**（日志 [cold.log](t53b3-mlx-cross-backend-fidelity.gemma-mxfp-uniform-mxfp8-g32.cold.log) / [warm.log](t53b3-mlx-cross-backend-fidelity.gemma-mxfp-uniform-mxfp8-g32.warm.log)）。

#### gemma-nvfp4-mixed-overrides

- **输入**：只读源 `/Volumes/外挂/cache/gemma-mlx-nvfp4/mixed-overrides`；default plain nvfp4-g16; embed_tokens/layer0 v_proj/layer23 o_proj kept BF16; layer0 q_proj nvfp4 with global_scale=true; mxfp4/mxfp8 overrides; affine g32/g64/g128 4/6/8-bit overrides; explicit true override
- **配置量化/覆盖**：`{"group_size":16,"bits":4,"mode":"nvfp4"}`；源清单期望 source_dtype=`mlx-nvfp4-mixed`；独立推导 source_dtype=`mlx-nvfp4-mixed`、format=`mlx-nvfp4`、量化模块=216、高精度模块=3、schemes={"4bit-g128": 1, "4bit-g32": 1, "4bit-g64": 1, "6bit-g64": 1, "8bit-g128": 1, "mxfp4-g32": 2, "mxfp8-g32": 3, "nvfp4-g16": 205, "nvfp4-g16+global_scale": 1}
- **高精度保留模块**（3）：`language_model.embed_tokens`, `language_model.layers.0.self_attn.v_proj`, `language_model.layers.23.self_attn.o_proj`
- **配置/权重/分词器 SHA-256**：config.json=`a077febb222d5f4a`, model.safetensors=`2f7939fce7167ef9`, tokenizer.json=`4d777ef5bdc1aa36`
- **同源参考**：`/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t53b3-mlx-cross-backend-fidelity/tools/t18b_reference/references/google-embeddinggemma-2/mlx_nvfp4_cases.json`（SHA-256 `166ef09e71ea8ac5`，same-source-cpu-fp32-dequantized-pytorch；门限≥0.995；9 条输入 × [128, 256, 512, 768] 维）；官方高精度余弦仅对照记录。

| 预期/实际项 | 预期 | 实际 | 结果 |
| --- | --- | --- | --- |
| source_dtype | `mlx-nvfp4-mixed` | `mlx-nvfp4-mixed` | PASS |
| requested_quant | `original` | `original` | PASS |
| profile | `fp16` | `fp16` | PASS |
| effective_profile | `fp16` | `fp16` | PASS |
| weight_conversion | `mlx-nvfp4-mixed-to-coreml-fp16+bf16-embedding-table` | `mlx-nvfp4-mixed-to-coreml-fp16+bf16-embedding-table` | PASS |
| output_dimensions / mrl_dimensions | `768 / [128, 256, 512, 768]` | `768 / [128, 256, 512, 768]` | PASS |
| normalization / pooling | `l2 / mean` | `l2 / mean` | PASS |
| weight_source_sha256 | `5a0726bebb27d688238f8eb54d21027d667d8390676f9e16921c9cca51b975a7` | `5a0726bebb27d688238f8eb54d21027d667d8390676f9e16921c9cca51b975a7` | PASS |
| index_signature_preimage | `GhostAneEmbed\|index-signature-v1\|model=embeddinggemma-2\|dimensions=768\|normalization=l2\|weight_source_sha256=5a0726bebb27d688238f8eb54d21027d667d8390676f9e16921c9cca51b975a7\|profile=fp16\|compute_units=cpuAndNeuralEngine` | `GhostAneEmbed\|index-signature-v1\|model=embeddinggemma-2\|dimensions=768\|normalization=l2\|weight_source_sha256=5a0726bebb27d688238f8eb54d21027d667d8390676f9e16921c9cca51b975a7\|profile=fp16\|compute_units=cpuAndNeuralEngine` | PASS |
| IndexSignature d=128 | `4c3949354dc601e9cf6959b67188fc599204974ca361ddabc361796c32477574` | `4c3949354dc601e9cf6959b67188fc599204974ca361ddabc361796c32477574` | PASS |
| IndexSignature d=256 | `448183d93f7426c39e162a4e6dd93cf2d2bbb219480c737ade325b2626aa89a1` | `448183d93f7426c39e162a4e6dd93cf2d2bbb219480c737ade325b2626aa89a1` | PASS |
| IndexSignature d=512 | `ebf72370776e8034b535f988dfc31bb1a60aa48ddf07040bcc5b43ae0c04aa54` | `ebf72370776e8034b535f988dfc31bb1a60aa48ddf07040bcc5b43ae0c04aa54` | PASS |
| IndexSignature d=768 | `39b14c8a12dce4512e46379bce27bd55078d4544cb85d50f8679f7fc2cba21d7` | `39b14c8a12dce4512e46379bce27bd55078d4544cb85d50f8679f7fc2cba21d7` | PASS |
| 冷启动日志（cache/conversion/convert/overflow） | decision=miss action=compile compile_calls=1 / generated / source_dtype=mlx-nvfp4-mixed / 0 溢出 / 0 非有限 | miss / compile / generated / 0 / 0 | PASS |
| 冷启动计算计划 | function=embed_64 且 neural_engine 权重存在 | `ghost-ane-embed: compute plan: function=embed_64 ops=4784; neural_engine ops=4322 weight=1.000000; unassigned ops=462 weight=0.000000` | PASS |
| manifest/report/文件/元数据审计 | 全部一致 | manifest=True、report=True、generated_files=True、metadata=True | PASS |
| 超长输入拒绝（600×a） | HTTP 400，含 77 tokens / exceeds / 64-token 诊断 | HTTP 400，`{"error":"input is too long: 77 tokens exceeds the configured 64-token context limit; start the service with --allow-tru` | PASS |

**逐项向量参考对照（冷启动，输入/预期/实际）**

| case | 输入 | 维度 | 类型 | token 预期/实际 | 有限 | L2 范数 | 同源 CPU FP32 余弦（≥0.995） | 官方高精度余弦（对照） | 最大绝对差 vs 同源 | IndexSignature 预期=实际 | 结果 |
| --- | --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| `text-en-short` | `hello world` | 768 | native | 4/4 | True | 0.999999995 | **0.999996655** | 0.992746010 | 0.000303400 | 39b14c8a12=OK | **PASS** |
| `text-en-sentence` | `The quick brown fox jumps over the lazy dog.` | 768 | native | 12/12 | True | 0.999999997 | **0.999991058** | 0.958935648 | 0.000527337 | 39b14c8a12=OK | **PASS** |
| `text-zh-basic` | `北京今天的天气怎么样？` | 768 | native | 8/8 | True | 1.000000004 | **0.999997231** | 0.994246712 | 0.000289064 | 39b14c8a12=OK | **PASS** |
| `text-code` | `def add(a, b):\n    return a + b\n` | 768 | native | 16/16 | True | 0.999999997 | **0.999993735** | 0.975612216 | 0.000455365 | 39b14c8a12=OK | **PASS** |
| `text-multilingual` | `GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。` | 768 | native | 22/22 | True | 0.999999994 | **0.999995407** | 0.992124352 | 0.000386616 | 39b14c8a12=OK | **PASS** |
| `text-raw-literal` | `task: search result \| query: What is the capital of France?` | 768 | native | 16/16 | True | 1.000000005 | **0.999997463** | 0.993795027 | 0.000300318 | 39b14c8a12=OK | **PASS** |
| `text-punctuation-whitespace` | `  Leading and trailing spaces, commas, semicolons; tabs\tok!  ` | 768 | native | 18/18 | True | 0.999999999 | **0.999994537** | 0.987571171 | 0.000437466 | 39b14c8a12=OK | **PASS** |
| `text-near-bucket` | `A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable.` | 768 | native | 53/53 | True | 1.000000002 | **0.999996214** | 0.988713192 | 0.000441610 | 39b14c8a12=OK | **PASS** |
| `text-at-bucket-64` | `EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds` | 768 | native | 64/64 | True | 0.999999999 | **0.999996401** | 0.988765052 | 0.000278313 | 39b14c8a12=OK | **PASS** |
| `text-en-short` | `hello world` | 128 | mrl | 4/4 | True | 1.000000011 | **0.999998334** | — | 0.000485396 | 4c3949354d=OK | **PASS** |
| `text-en-short` | `hello world` | 256 | mrl | 4/4 | True | 0.999999989 | **0.999997458** | — | 0.000421202 | 448183d93f=OK | **PASS** |
| `text-en-short` | `hello world` | 512 | mrl | 4/4 | True | 0.999999995 | **0.999996873** | — | 0.000342649 | ebf7237077=OK | **PASS** |
| `text-en-short` | `hello world` | 768 | mrl | 4/4 | True | 0.999999995 | **0.999996655** | — | 0.000303400 | 39b14c8a12=OK | **PASS** |
| `text-en-sentence` | `The quick brown fox jumps over the lazy dog.` | 128 | mrl | 12/12 | True | 0.999999985 | **0.999994389** | — | 0.000781621 | 4c3949354d=OK | **PASS** |
| `text-en-sentence` | `The quick brown fox jumps over the lazy dog.` | 256 | mrl | 12/12 | True | 0.999999990 | **0.999991812** | — | 0.000746353 | 448183d93f=OK | **PASS** |
| `text-en-sentence` | `The quick brown fox jumps over the lazy dog.` | 512 | mrl | 12/12 | True | 0.999999993 | **0.999991288** | — | 0.000599389 | ebf7237077=OK | **PASS** |
| `text-en-sentence` | `The quick brown fox jumps over the lazy dog.` | 768 | mrl | 12/12 | True | 0.999999997 | **0.999991058** | — | 0.000527337 | 39b14c8a12=OK | **PASS** |
| `text-zh-basic` | `北京今天的天气怎么样？` | 128 | mrl | 8/8 | True | 0.999999999 | **0.999998545** | — | 0.000475867 | 4c3949354d=OK | **PASS** |
| `text-zh-basic` | `北京今天的天气怎么样？` | 256 | mrl | 8/8 | True | 0.999999986 | **0.999997852** | — | 0.000409580 | 448183d93f=OK | **PASS** |
| `text-zh-basic` | `北京今天的天气怎么样？` | 512 | mrl | 8/8 | True | 1.000000004 | **0.999997406** | — | 0.000326990 | ebf7237077=OK | **PASS** |
| `text-zh-basic` | `北京今天的天气怎么样？` | 768 | mrl | 8/8 | True | 1.000000004 | **0.999997231** | — | 0.000289057 | 39b14c8a12=OK | **PASS** |
| `text-code` | `def add(a, b):\n    return a + b\n` | 128 | mrl | 16/16 | True | 0.999999995 | **0.999996892** | — | 0.000666055 | 4c3949354d=OK | **PASS** |
| `text-code` | `def add(a, b):\n    return a + b\n` | 256 | mrl | 16/16 | True | 0.999999992 | **0.999994735** | — | 0.000573034 | 448183d93f=OK | **PASS** |
| `text-code` | `def add(a, b):\n    return a + b\n` | 512 | mrl | 16/16 | True | 1.000000002 | **0.999993958** | — | 0.000517004 | ebf7237077=OK | **PASS** |
| `text-code` | `def add(a, b):\n    return a + b\n` | 768 | mrl | 16/16 | True | 0.999999997 | **0.999993735** | — | 0.000455365 | 39b14c8a12=OK | **PASS** |
| `text-multilingual` | `GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。` | 128 | mrl | 22/22 | True | 0.999999999 | **0.999996526** | — | 0.000687035 | 4c3949354d=OK | **PASS** |
| `text-multilingual` | `GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。` | 256 | mrl | 22/22 | True | 0.999999992 | **0.999995741** | — | 0.000554105 | 448183d93f=OK | **PASS** |
| `text-multilingual` | `GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。` | 512 | mrl | 22/22 | True | 0.999999996 | **0.999995578** | — | 0.000437346 | ebf7237077=OK | **PASS** |
| `text-multilingual` | `GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。` | 768 | mrl | 22/22 | True | 0.999999994 | **0.999995407** | — | 0.000386616 | 39b14c8a12=OK | **PASS** |
| `text-raw-literal` | `task: search result \| query: What is the capital of France?` | 128 | mrl | 16/16 | True | 0.999999995 | **0.999998644** | — | 0.000417372 | 4c3949354d=OK | **PASS** |
| `text-raw-literal` | `task: search result \| query: What is the capital of France?` | 256 | mrl | 16/16 | True | 0.999999999 | **0.999997967** | — | 0.000373359 | 448183d93f=OK | **PASS** |
| `text-raw-literal` | `task: search result \| query: What is the capital of France?` | 512 | mrl | 16/16 | True | 1.000000003 | **0.999997562** | — | 0.000329280 | ebf7237077=OK | **PASS** |
| `text-raw-literal` | `task: search result \| query: What is the capital of France?` | 768 | mrl | 16/16 | True | 1.000000005 | **0.999997463** | — | 0.000300279 | 39b14c8a12=OK | **PASS** |
| `text-punctuation-whitespace` | `  Leading and trailing spaces, commas, semicolons; tabs\tok!  ` | 128 | mrl | 18/18 | True | 1.000000001 | **0.999996850** | — | 0.000613078 | 4c3949354d=OK | **PASS** |
| `text-punctuation-whitespace` | `  Leading and trailing spaces, commas, semicolons; tabs\tok!  ` | 256 | mrl | 18/18 | True | 0.999999999 | **0.999995390** | — | 0.000526189 | 448183d93f=OK | **PASS** |
| `text-punctuation-whitespace` | `  Leading and trailing spaces, commas, semicolons; tabs\tok!  ` | 512 | mrl | 18/18 | True | 1.000000001 | **0.999994779** | — | 0.000497411 | ebf7237077=OK | **PASS** |
| `text-punctuation-whitespace` | `  Leading and trailing spaces, commas, semicolons; tabs\tok!  ` | 768 | mrl | 18/18 | True | 0.999999999 | **0.999994537** | — | 0.000437463 | 39b14c8a12=OK | **PASS** |
| `text-near-bucket` | `A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable.` | 128 | mrl | 53/53 | True | 1.000000001 | **0.999997350** | — | 0.000639541 | 4c3949354d=OK | **PASS** |
| `text-near-bucket` | `A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable.` | 256 | mrl | 53/53 | True | 1.000000006 | **0.999996704** | — | 0.000612160 | 448183d93f=OK | **PASS** |
| `text-near-bucket` | `A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable.` | 512 | mrl | 53/53 | True | 1.000000011 | **0.999996318** | — | 0.000488013 | ebf7237077=OK | **PASS** |
| `text-near-bucket` | `A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable.` | 768 | mrl | 53/53 | True | 1.000000002 | **0.999996214** | — | 0.000441601 | 39b14c8a12=OK | **PASS** |
| `text-at-bucket-64` | `EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds` | 128 | mrl | 64/64 | True | 1.000000007 | **0.999997649** | — | 0.000466615 | 4c3949354d=OK | **PASS** |
| `text-at-bucket-64` | `EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds` | 256 | mrl | 64/64 | True | 0.999999995 | **0.999996833** | — | 0.000393463 | 448183d93f=OK | **PASS** |
| `text-at-bucket-64` | `EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds` | 512 | mrl | 64/64 | True | 0.999999995 | **0.999996409** | — | 0.000314746 | ebf7237077=OK | **PASS** |
| `text-at-bucket-64` | `EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds` | 768 | mrl | 64/64 | True | 0.999999999 | **0.999996401** | — | 0.000278311 | 39b14c8a12=OK | **PASS** |

- 冷启动向量汇总：45/45 通过，同源余弦最小 0.999991058，官方高精度余弦最小（对照）0.958935648。
- 热缓存重启：ready_ms=1374.7，缓存命中/动作=hit/load，冷热输出最大绝对差=0.000000000，manifest 不变=True，report 不变=True，热向量 45/45 通过，同源余弦最小 0.999991058；结果 **PASS**（日志 [cold.log](t53b3-mlx-cross-backend-fidelity.gemma-nvfp4-mixed-overrides.cold.log) / [warm.log](t53b3-mlx-cross-backend-fidelity.gemma-nvfp4-mixed-overrides.warm.log)）。
- 外部 ANE 硬件跟踪（IOKit H1xANELoadBalancer，pid=81313 归属=True）：30 次真实 HTTP 全部 200=True；延迟 p50=3.8454 ms、p95=5.5136 ms、max=6.1463 ms；快照 [ioreg-during](t53b3-mlx-cross-backend-fidelity.gemma-nvfp4-mixed-overrides.ane-ioreg-during.txt)。

**requested_quant 隔离（显式 --ane-quant fp16，同一源/同一后端缓存根）**

- 预期：新建独立 cache entry/cache key/index（requested_quant=`fp16`），source_dtype 不变，profile 仍为 `fp16`，原 original 条目字节不变；签名 preimage 追加 `|requested_quant=fp16`；输出应与 original 逐值一致。
- 实际：新 cache_key `ad8bb753f9c0a8b4d9a1969e9ef58dd0d9b469df483ccdd95061f2795fd78565`（原 `0bc5e160cc881b4eb0526e91ae5a0697d3637baa8054e680e5bb517666893011`）；entry `/Volumes/外挂/cache/ghostane-t53b3-cache/gemma/coreml/ad8bb753f9c0a8b4d9a1969e9ef58dd0d9b469df483ccdd95061f2795fd78565`；checks=new_cache_entry_created=True, distinct_key_and_dir=True, manifest_requested_quant_fp16=True, manifest_source_dtype_unchanged=True, original_manifest_bytes_unchanged=True, original_entry_not_replaced=True, log_cache_miss_compile=True, log_conversion_generated=True, log_requested_quant_fp16=True, manifest_audit_pass=True, report_audit_pass=True, metadata_audit_pass=True, vectors_pass=True, outputs_identical_to_original=True；issues=[]；输出最大绝对差 vs original=0.000000000；向量 45/45 通过；日志 [fp16.log](t53b3-mlx-cross-backend-fidelity.gemma-nvfp4-mixed-overrides.fp16.log)；结果 **PASS**。

#### gemma-nvfp4-uniform-nvfp4-g16

- **输入**：只读源 `/Volumes/外挂/cache/gemma-mlx-nvfp4/uniform-nvfp4-g16`；uniform plain MLX nvfp4 (FP4 E2M1, FP8 E4M3FN group scales, group_size=16, no global_scale, no biases) on all 219 text-trunk quantizable modules
- **配置量化/覆盖**：`{"group_size":16,"bits":4,"mode":"nvfp4"}`；源清单期望 source_dtype=`mlx-nvfp4-g16`；独立推导 source_dtype=`mlx-nvfp4-g16`、format=`mlx-nvfp4`、量化模块=219、高精度模块=0、schemes={"nvfp4-g16": 219}
- **配置/权重/分词器 SHA-256**：config.json=`eeb28ad677dba9cf`, model.safetensors=`055559150650fde6`, tokenizer.json=`4d777ef5bdc1aa36`
- **同源参考**：`/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t53b3-mlx-cross-backend-fidelity/tools/t18b_reference/references/google-embeddinggemma-2/mlx_nvfp4_cases.json`（SHA-256 `166ef09e71ea8ac5`，same-source-cpu-fp32-dequantized-pytorch；门限≥0.995；9 条输入 × [128, 256, 512, 768] 维）；官方高精度余弦仅对照记录。

| 预期/实际项 | 预期 | 实际 | 结果 |
| --- | --- | --- | --- |
| source_dtype | `mlx-nvfp4-g16` | `mlx-nvfp4-g16` | PASS |
| requested_quant | `original` | `original` | PASS |
| profile | `fp16` | `fp16` | PASS |
| effective_profile | `fp16` | `fp16` | PASS |
| weight_conversion | `mlx-nvfp4-g16-to-coreml-fp16+bf16-embedding-table` | `mlx-nvfp4-g16-to-coreml-fp16+bf16-embedding-table` | PASS |
| output_dimensions / mrl_dimensions | `768 / [128, 256, 512, 768]` | `768 / [128, 256, 512, 768]` | PASS |
| normalization / pooling | `l2 / mean` | `l2 / mean` | PASS |
| weight_source_sha256 | `1e5ce943cf4b5813e41a67f64dd16cc6f9fe0b65c738e768eaa635b5c46777f3` | `1e5ce943cf4b5813e41a67f64dd16cc6f9fe0b65c738e768eaa635b5c46777f3` | PASS |
| index_signature_preimage | `GhostAneEmbed\|index-signature-v1\|model=embeddinggemma-2\|dimensions=768\|normalization=l2\|weight_source_sha256=1e5ce943cf4b5813e41a67f64dd16cc6f9fe0b65c738e768eaa635b5c46777f3\|profile=fp16\|compute_units=cpuAndNeuralEngine` | `GhostAneEmbed\|index-signature-v1\|model=embeddinggemma-2\|dimensions=768\|normalization=l2\|weight_source_sha256=1e5ce943cf4b5813e41a67f64dd16cc6f9fe0b65c738e768eaa635b5c46777f3\|profile=fp16\|compute_units=cpuAndNeuralEngine` | PASS |
| IndexSignature d=128 | `3280385700bd7ebf79a21205f1a1b86981fc4a1957a3d9781b276f920199361a` | `3280385700bd7ebf79a21205f1a1b86981fc4a1957a3d9781b276f920199361a` | PASS |
| IndexSignature d=256 | `1bb67cc8e3bd3c432594a4001e29d43460c5264445a3caa9950b95583c7d7e2e` | `1bb67cc8e3bd3c432594a4001e29d43460c5264445a3caa9950b95583c7d7e2e` | PASS |
| IndexSignature d=512 | `50372247faedffc0a4ac517f48da20df99bbf62cf15b29ac99e3c39d485b8e8b` | `50372247faedffc0a4ac517f48da20df99bbf62cf15b29ac99e3c39d485b8e8b` | PASS |
| IndexSignature d=768 | `263fb382115936d37e1902e95b58b75992395890ffa56e27997b5d35ab2097fc` | `263fb382115936d37e1902e95b58b75992395890ffa56e27997b5d35ab2097fc` | PASS |
| 冷启动日志（cache/conversion/convert/overflow） | decision=miss action=compile compile_calls=1 / generated / source_dtype=mlx-nvfp4-g16 / 0 溢出 / 0 非有限 | miss / compile / generated / 0 / 0 | PASS |
| 冷启动计算计划 | function=embed_64 且 neural_engine 权重存在 | `ghost-ane-embed: compute plan: function=embed_64 ops=4784; neural_engine ops=4322 weight=1.000000; unassigned ops=462 weight=0.000000` | PASS |
| manifest/report/文件/元数据审计 | 全部一致 | manifest=True、report=True、generated_files=True、metadata=True | PASS |
| 超长输入拒绝（600×a） | HTTP 400，含 77 tokens / exceeds / 64-token 诊断 | HTTP 400，`{"error":"input is too long: 77 tokens exceeds the configured 64-token context limit; start the service with --allow-tru` | PASS |

**逐项向量参考对照（冷启动，输入/预期/实际）**

| case | 输入 | 维度 | 类型 | token 预期/实际 | 有限 | L2 范数 | 同源 CPU FP32 余弦（≥0.995） | 官方高精度余弦（对照） | 最大绝对差 vs 同源 | IndexSignature 预期=实际 | 结果 |
| --- | --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| `text-en-short` | `hello world` | 768 | native | 4/4 | True | 0.999999992 | **0.999995732** | 0.986294402 | 0.000357417 | 263fb38211=OK | **PASS** |
| `text-en-sentence` | `The quick brown fox jumps over the lazy dog.` | 768 | native | 12/12 | True | 1.000000005 | **0.999990924** | 0.957637681 | 0.000434298 | 263fb38211=OK | **PASS** |
| `text-zh-basic` | `北京今天的天气怎么样？` | 768 | native | 8/8 | True | 0.999999997 | **0.999997549** | 0.990632807 | 0.000257641 | 263fb38211=OK | **PASS** |
| `text-code` | `def add(a, b):\n    return a + b\n` | 768 | native | 16/16 | True | 0.999999997 | **0.999993066** | 0.973817062 | 0.000410233 | 263fb38211=OK | **PASS** |
| `text-multilingual` | `GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。` | 768 | native | 22/22 | True | 1.000000000 | **0.999995685** | 0.987554745 | 0.000335379 | 263fb38211=OK | **PASS** |
| `text-raw-literal` | `task: search result \| query: What is the capital of France?` | 768 | native | 16/16 | True | 1.000000007 | **0.999996770** | 0.990106037 | 0.000295859 | 263fb38211=OK | **PASS** |
| `text-punctuation-whitespace` | `  Leading and trailing spaces, commas, semicolons; tabs\tok!  ` | 768 | native | 18/18 | True | 0.999999998 | **0.999994084** | 0.982997712 | 0.000467919 | 263fb38211=OK | **PASS** |
| `text-near-bucket` | `A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable.` | 768 | native | 53/53 | True | 1.000000005 | **0.999994697** | 0.984144238 | 0.000492610 | 263fb38211=OK | **PASS** |
| `text-at-bucket-64` | `EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds` | 768 | native | 64/64 | True | 1.000000007 | **0.999997133** | 0.985417003 | 0.000288994 | 263fb38211=OK | **PASS** |
| `text-en-short` | `hello world` | 128 | mrl | 4/4 | True | 1.000000007 | **0.999997846** | — | 0.000569798 | 3280385700=OK | **PASS** |
| `text-en-short` | `hello world` | 256 | mrl | 4/4 | True | 0.999999994 | **0.999996814** | — | 0.000488871 | 1bb67cc8e3=OK | **PASS** |
| `text-en-short` | `hello world` | 512 | mrl | 4/4 | True | 0.999999995 | **0.999996143** | — | 0.000400600 | 50372247fa=OK | **PASS** |
| `text-en-short` | `hello world` | 768 | mrl | 4/4 | True | 0.999999992 | **0.999995732** | — | 0.000357416 | 263fb38211=OK | **PASS** |
| `text-en-sentence` | `The quick brown fox jumps over the lazy dog.` | 128 | mrl | 12/12 | True | 0.999999980 | **0.999995367** | — | 0.000713120 | 3280385700=OK | **PASS** |
| `text-en-sentence` | `The quick brown fox jumps over the lazy dog.` | 256 | mrl | 12/12 | True | 1.000000016 | **0.999992102** | — | 0.000618119 | 1bb67cc8e3=OK | **PASS** |
| `text-en-sentence` | `The quick brown fox jumps over the lazy dog.` | 512 | mrl | 12/12 | True | 1.000000003 | **0.999991378** | — | 0.000492477 | 50372247fa=OK | **PASS** |
| `text-en-sentence` | `The quick brown fox jumps over the lazy dog.` | 768 | mrl | 12/12 | True | 1.000000005 | **0.999990924** | — | 0.000434298 | 263fb38211=OK | **PASS** |
| `text-zh-basic` | `北京今天的天气怎么样？` | 128 | mrl | 8/8 | True | 0.999999990 | **0.999998641** | — | 0.000434905 | 3280385700=OK | **PASS** |
| `text-zh-basic` | `北京今天的天气怎么样？` | 256 | mrl | 8/8 | True | 0.999999999 | **0.999997996** | — | 0.000362772 | 1bb67cc8e3=OK | **PASS** |
| `text-zh-basic` | `北京今天的天气怎么样？` | 512 | mrl | 8/8 | True | 0.999999999 | **0.999997673** | — | 0.000291617 | 50372247fa=OK | **PASS** |
| `text-zh-basic` | `北京今天的天气怎么样？` | 768 | mrl | 8/8 | True | 0.999999997 | **0.999997549** | — | 0.000257644 | 263fb38211=OK | **PASS** |
| `text-code` | `def add(a, b):\n    return a + b\n` | 128 | mrl | 16/16 | True | 0.999999984 | **0.999995679** | — | 0.000650749 | 3280385700=OK | **PASS** |
| `text-code` | `def add(a, b):\n    return a + b\n` | 256 | mrl | 16/16 | True | 1.000000017 | **0.999994231** | — | 0.000570713 | 1bb67cc8e3=OK | **PASS** |
| `text-code` | `def add(a, b):\n    return a + b\n` | 512 | mrl | 16/16 | True | 0.999999996 | **0.999993511** | — | 0.000461863 | 50372247fa=OK | **PASS** |
| `text-code` | `def add(a, b):\n    return a + b\n` | 768 | mrl | 16/16 | True | 0.999999997 | **0.999993066** | — | 0.000410240 | 263fb38211=OK | **PASS** |
| `text-multilingual` | `GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。` | 128 | mrl | 22/22 | True | 0.999999988 | **0.999997372** | — | 0.000598745 | 3280385700=OK | **PASS** |
| `text-multilingual` | `GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。` | 256 | mrl | 22/22 | True | 0.999999997 | **0.999996295** | — | 0.000483411 | 1bb67cc8e3=OK | **PASS** |
| `text-multilingual` | `GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。` | 512 | mrl | 22/22 | True | 1.000000001 | **0.999995883** | — | 0.000380683 | 50372247fa=OK | **PASS** |
| `text-multilingual` | `GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。` | 768 | mrl | 22/22 | True | 1.000000000 | **0.999995685** | — | 0.000335379 | 263fb38211=OK | **PASS** |
| `text-raw-literal` | `task: search result \| query: What is the capital of France?` | 128 | mrl | 16/16 | True | 1.000000004 | **0.999997949** | — | 0.000441924 | 3280385700=OK | **PASS** |
| `text-raw-literal` | `task: search result \| query: What is the capital of France?` | 256 | mrl | 16/16 | True | 1.000000012 | **0.999997117** | — | 0.000436536 | 1bb67cc8e3=OK | **PASS** |
| `text-raw-literal` | `task: search result \| query: What is the capital of France?` | 512 | mrl | 16/16 | True | 1.000000010 | **0.999996804** | — | 0.000344314 | 50372247fa=OK | **PASS** |
| `text-raw-literal` | `task: search result \| query: What is the capital of France?` | 768 | mrl | 16/16 | True | 1.000000007 | **0.999996770** | — | 0.000295856 | 263fb38211=OK | **PASS** |
| `text-punctuation-whitespace` | `  Leading and trailing spaces, commas, semicolons; tabs\tok!  ` | 128 | mrl | 18/18 | True | 1.000000008 | **0.999996698** | — | 0.000631866 | 3280385700=OK | **PASS** |
| `text-punctuation-whitespace` | `  Leading and trailing spaces, commas, semicolons; tabs\tok!  ` | 256 | mrl | 18/18 | True | 0.999999992 | **0.999994995** | — | 0.000652836 | 1bb67cc8e3=OK | **PASS** |
| `text-punctuation-whitespace` | `  Leading and trailing spaces, commas, semicolons; tabs\tok!  ` | 512 | mrl | 18/18 | True | 0.999999998 | **0.999994250** | — | 0.000531106 | 50372247fa=OK | **PASS** |
| `text-punctuation-whitespace` | `  Leading and trailing spaces, commas, semicolons; tabs\tok!  ` | 768 | mrl | 18/18 | True | 0.999999998 | **0.999994084** | — | 0.000467917 | 263fb38211=OK | **PASS** |
| `text-near-bucket` | `A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable.` | 128 | mrl | 53/53 | True | 1.000000011 | **0.999996732** | — | 0.000815365 | 3280385700=OK | **PASS** |
| `text-near-bucket` | `A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable.` | 256 | mrl | 53/53 | True | 1.000000006 | **0.999995366** | — | 0.000709447 | 1bb67cc8e3=OK | **PASS** |
| `text-near-bucket` | `A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable.` | 512 | mrl | 53/53 | True | 1.000000002 | **0.999994904** | — | 0.000564229 | 50372247fa=OK | **PASS** |
| `text-near-bucket` | `A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable.` | 768 | mrl | 53/53 | True | 1.000000005 | **0.999994697** | — | 0.000492612 | 263fb38211=OK | **PASS** |
| `text-at-bucket-64` | `EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds` | 128 | mrl | 64/64 | True | 0.999999991 | **0.999998209** | — | 0.000423284 | 3280385700=OK | **PASS** |
| `text-at-bucket-64` | `EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds` | 256 | mrl | 64/64 | True | 1.000000010 | **0.999997600** | — | 0.000399205 | 1bb67cc8e3=OK | **PASS** |
| `text-at-bucket-64` | `EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds` | 512 | mrl | 64/64 | True | 1.000000006 | **0.999997317** | — | 0.000317206 | 50372247fa=OK | **PASS** |
| `text-at-bucket-64` | `EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds` | 768 | mrl | 64/64 | True | 1.000000007 | **0.999997133** | — | 0.000288991 | 263fb38211=OK | **PASS** |

- 冷启动向量汇总：45/45 通过，同源余弦最小 0.999990924，官方高精度余弦最小（对照）0.957637681。
- 热缓存重启：ready_ms=1313.8，缓存命中/动作=hit/load，冷热输出最大绝对差=0.000000000，manifest 不变=True，report 不变=True，热向量 45/45 通过，同源余弦最小 0.999990924；结果 **PASS**（日志 [cold.log](t53b3-mlx-cross-backend-fidelity.gemma-nvfp4-uniform-nvfp4-g16.cold.log) / [warm.log](t53b3-mlx-cross-backend-fidelity.gemma-nvfp4-uniform-nvfp4-g16.warm.log)）。

#### gemma-nvfp4-uniform-nvfp4-g16-global-scale

- **输入**：只读源 `/Volumes/外挂/cache/gemma-mlx-nvfp4/uniform-nvfp4-g16-global-scale`；uniform MLX nvfp4 with per-module F32 global_scale=max|w| scalar tensor and FP8 E4M3FN group scales on all 219 text-trunk quantizable modules
- **配置量化/覆盖**：`{"group_size":16,"bits":4,"mode":"nvfp4","global_scale":true}`；源清单期望 source_dtype=`mlx-nvfp4-g16`；独立推导 source_dtype=`mlx-nvfp4-g16`、format=`mlx-nvfp4`、量化模块=219、高精度模块=0、schemes={"nvfp4-g16+global_scale": 219}
- **配置/权重/分词器 SHA-256**：config.json=`ce5e4d765bea77d5`, model.safetensors=`f53263cc3c890217`, tokenizer.json=`4d777ef5bdc1aa36`
- **同源参考**：`/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t53b3-mlx-cross-backend-fidelity/tools/t18b_reference/references/google-embeddinggemma-2/mlx_nvfp4_cases.json`（SHA-256 `166ef09e71ea8ac5`，same-source-cpu-fp32-dequantized-pytorch；门限≥0.995；9 条输入 × [128, 256, 512, 768] 维）；官方高精度余弦仅对照记录。

| 预期/实际项 | 预期 | 实际 | 结果 |
| --- | --- | --- | --- |
| source_dtype | `mlx-nvfp4-g16` | `mlx-nvfp4-g16` | PASS |
| requested_quant | `original` | `original` | PASS |
| profile | `fp16` | `fp16` | PASS |
| effective_profile | `fp16` | `fp16` | PASS |
| weight_conversion | `mlx-nvfp4-g16-to-coreml-fp16+bf16-embedding-table` | `mlx-nvfp4-g16-to-coreml-fp16+bf16-embedding-table` | PASS |
| output_dimensions / mrl_dimensions | `768 / [128, 256, 512, 768]` | `768 / [128, 256, 512, 768]` | PASS |
| normalization / pooling | `l2 / mean` | `l2 / mean` | PASS |
| weight_source_sha256 | `aaab18569fbc7ca65d0723f81bf8796bd1cc27ae7aff44b01ed3558fe6650e0f` | `aaab18569fbc7ca65d0723f81bf8796bd1cc27ae7aff44b01ed3558fe6650e0f` | PASS |
| index_signature_preimage | `GhostAneEmbed\|index-signature-v1\|model=embeddinggemma-2\|dimensions=768\|normalization=l2\|weight_source_sha256=aaab18569fbc7ca65d0723f81bf8796bd1cc27ae7aff44b01ed3558fe6650e0f\|profile=fp16\|compute_units=cpuAndNeuralEngine` | `GhostAneEmbed\|index-signature-v1\|model=embeddinggemma-2\|dimensions=768\|normalization=l2\|weight_source_sha256=aaab18569fbc7ca65d0723f81bf8796bd1cc27ae7aff44b01ed3558fe6650e0f\|profile=fp16\|compute_units=cpuAndNeuralEngine` | PASS |
| IndexSignature d=128 | `7e30bd81d2026a6a34caefd58f592395cb61aa6fe00edafbb734eeea0b81ef67` | `7e30bd81d2026a6a34caefd58f592395cb61aa6fe00edafbb734eeea0b81ef67` | PASS |
| IndexSignature d=256 | `02cbdb1b3d5be9fa27a7003099f4d3a823b1894963ca7440210c6227c96d3e9f` | `02cbdb1b3d5be9fa27a7003099f4d3a823b1894963ca7440210c6227c96d3e9f` | PASS |
| IndexSignature d=512 | `69722168fb52b4a5dee94dcab55b51ebe8330d44cc87f22a7b035e9d4ae6404a` | `69722168fb52b4a5dee94dcab55b51ebe8330d44cc87f22a7b035e9d4ae6404a` | PASS |
| IndexSignature d=768 | `b06b8fb86504122359e8f6f5bb1af7df6ac03a9d1da32e7a5b5c2984bc02fe4e` | `b06b8fb86504122359e8f6f5bb1af7df6ac03a9d1da32e7a5b5c2984bc02fe4e` | PASS |
| 冷启动日志（cache/conversion/convert/overflow） | decision=miss action=compile compile_calls=1 / generated / source_dtype=mlx-nvfp4-g16 / 0 溢出 / 0 非有限 | miss / compile / generated / 0 / 0 | PASS |
| 冷启动计算计划 | function=embed_64 且 neural_engine 权重存在 | `ghost-ane-embed: compute plan: function=embed_64 ops=4784; neural_engine ops=4322 weight=1.000000; unassigned ops=462 weight=0.000000` | PASS |
| manifest/report/文件/元数据审计 | 全部一致 | manifest=True、report=True、generated_files=True、metadata=True | PASS |
| 超长输入拒绝（600×a） | HTTP 400，含 77 tokens / exceeds / 64-token 诊断 | HTTP 400，`{"error":"input is too long: 77 tokens exceeds the configured 64-token context limit; start the service with --allow-tru` | PASS |

**逐项向量参考对照（冷启动，输入/预期/实际）**

| case | 输入 | 维度 | 类型 | token 预期/实际 | 有限 | L2 范数 | 同源 CPU FP32 余弦（≥0.995） | 官方高精度余弦（对照） | 最大绝对差 vs 同源 | IndexSignature 预期=实际 | 结果 |
| --- | --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| `text-en-short` | `hello world` | 768 | native | 4/4 | True | 1.000000003 | **0.999994497** | 0.989588387 | 0.000406460 | b06b8fb865=OK | **PASS** |
| `text-en-sentence` | `The quick brown fox jumps over the lazy dog.` | 768 | native | 12/12 | True | 1.000000005 | **0.999977382** | 0.946067390 | 0.001003299 | b06b8fb865=OK | **PASS** |
| `text-zh-basic` | `北京今天的天气怎么样？` | 768 | native | 8/8 | True | 0.999999999 | **0.999995876** | 0.992502442 | 0.000366700 | b06b8fb865=OK | **PASS** |
| `text-code` | `def add(a, b):\n    return a + b\n` | 768 | native | 16/16 | True | 1.000000004 | **0.999990220** | 0.971724983 | 0.000512276 | b06b8fb865=OK | **PASS** |
| `text-multilingual` | `GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。` | 768 | native | 22/22 | True | 1.000000001 | **0.999994551** | 0.987731607 | 0.000503149 | b06b8fb865=OK | **PASS** |
| `text-raw-literal` | `task: search result \| query: What is the capital of France?` | 768 | native | 16/16 | True | 0.999999998 | **0.999997893** | 0.990517206 | 0.000275467 | b06b8fb865=OK | **PASS** |
| `text-punctuation-whitespace` | `  Leading and trailing spaces, commas, semicolons; tabs\tok!  ` | 768 | native | 18/18 | True | 1.000000000 | **0.999993709** | 0.986685113 | 0.000494916 | b06b8fb865=OK | **PASS** |
| `text-near-bucket` | `A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable.` | 768 | native | 53/53 | True | 0.999999992 | **0.999995230** | 0.987525180 | 0.000328124 | b06b8fb865=OK | **PASS** |
| `text-at-bucket-64` | `EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds` | 768 | native | 64/64 | True | 1.000000002 | **0.999994916** | 0.984202492 | 0.000472158 | b06b8fb865=OK | **PASS** |
| `text-en-short` | `hello world` | 128 | mrl | 4/4 | True | 0.999999997 | **0.999997122** | — | 0.000579651 | 7e30bd81d2=OK | **PASS** |
| `text-en-short` | `hello world` | 256 | mrl | 4/4 | True | 0.999999982 | **0.999996105** | — | 0.000504135 | 02cbdb1b3d=OK | **PASS** |
| `text-en-short` | `hello world` | 512 | mrl | 4/4 | True | 0.999999997 | **0.999995040** | — | 0.000457367 | 69722168fb=OK | **PASS** |
| `text-en-short` | `hello world` | 768 | mrl | 4/4 | True | 1.000000003 | **0.999994497** | — | 0.000406460 | b06b8fb865=OK | **PASS** |
| `text-en-sentence` | `The quick brown fox jumps over the lazy dog.` | 128 | mrl | 12/12 | True | 1.000000005 | **0.999986681** | — | 0.001655065 | 7e30bd81d2=OK | **PASS** |
| `text-en-sentence` | `The quick brown fox jumps over the lazy dog.` | 256 | mrl | 12/12 | True | 0.999999980 | **0.999980354** | — | 0.001421773 | 02cbdb1b3d=OK | **PASS** |
| `text-en-sentence` | `The quick brown fox jumps over the lazy dog.` | 512 | mrl | 12/12 | True | 1.000000002 | **0.999978244** | — | 0.001130033 | 69722168fb=OK | **PASS** |
| `text-en-sentence` | `The quick brown fox jumps over the lazy dog.` | 768 | mrl | 12/12 | True | 1.000000005 | **0.999977382** | — | 0.001003298 | b06b8fb865=OK | **PASS** |
| `text-zh-basic` | `北京今天的天气怎么样？` | 128 | mrl | 8/8 | True | 0.999999989 | **0.999997882** | — | 0.000450589 | 7e30bd81d2=OK | **PASS** |
| `text-zh-basic` | `北京今天的天气怎么样？` | 256 | mrl | 8/8 | True | 0.999999998 | **0.999996857** | — | 0.000517700 | 02cbdb1b3d=OK | **PASS** |
| `text-zh-basic` | `北京今天的天气怎么样？` | 512 | mrl | 8/8 | True | 0.999999997 | **0.999996226** | — | 0.000414908 | 69722168fb=OK | **PASS** |
| `text-zh-basic` | `北京今天的天气怎么样？` | 768 | mrl | 8/8 | True | 0.999999999 | **0.999995876** | — | 0.000366699 | b06b8fb865=OK | **PASS** |
| `text-code` | `def add(a, b):\n    return a + b\n` | 128 | mrl | 16/16 | True | 1.000000010 | **0.999993322** | — | 0.000874578 | 7e30bd81d2=OK | **PASS** |
| `text-code` | `def add(a, b):\n    return a + b\n` | 256 | mrl | 16/16 | True | 1.000000020 | **0.999991519** | — | 0.000717982 | 02cbdb1b3d=OK | **PASS** |
| `text-code` | `def add(a, b):\n    return a + b\n` | 512 | mrl | 16/16 | True | 1.000000000 | **0.999991039** | — | 0.000577722 | 69722168fb=OK | **PASS** |
| `text-code` | `def add(a, b):\n    return a + b\n` | 768 | mrl | 16/16 | True | 1.000000004 | **0.999990220** | — | 0.000512271 | b06b8fb865=OK | **PASS** |
| `text-multilingual` | `GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。` | 128 | mrl | 22/22 | True | 1.000000007 | **0.999996841** | — | 0.000485923 | 7e30bd81d2=OK | **PASS** |
| `text-multilingual` | `GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。` | 256 | mrl | 22/22 | True | 1.000000001 | **0.999995175** | — | 0.000718386 | 02cbdb1b3d=OK | **PASS** |
| `text-multilingual` | `GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。` | 512 | mrl | 22/22 | True | 0.999999999 | **0.999994765** | — | 0.000571476 | 69722168fb=OK | **PASS** |
| `text-multilingual` | `GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。` | 768 | mrl | 22/22 | True | 1.000000001 | **0.999994551** | — | 0.000503152 | b06b8fb865=OK | **PASS** |
| `text-raw-literal` | `task: search result \| query: What is the capital of France?` | 128 | mrl | 16/16 | True | 1.000000011 | **0.999998593** | — | 0.000382094 | 7e30bd81d2=OK | **PASS** |
| `text-raw-literal` | `task: search result \| query: What is the capital of France?` | 256 | mrl | 16/16 | True | 1.000000006 | **0.999997988** | — | 0.000342933 | 02cbdb1b3d=OK | **PASS** |
| `text-raw-literal` | `task: search result \| query: What is the capital of France?` | 512 | mrl | 16/16 | True | 1.000000004 | **0.999997899** | — | 0.000318641 | 69722168fb=OK | **PASS** |
| `text-raw-literal` | `task: search result \| query: What is the capital of France?` | 768 | mrl | 16/16 | True | 0.999999998 | **0.999997893** | — | 0.000275467 | b06b8fb865=OK | **PASS** |
| `text-punctuation-whitespace` | `  Leading and trailing spaces, commas, semicolons; tabs\tok!  ` | 128 | mrl | 18/18 | True | 0.999999984 | **0.999996177** | — | 0.000729232 | 7e30bd81d2=OK | **PASS** |
| `text-punctuation-whitespace` | `  Leading and trailing spaces, commas, semicolons; tabs\tok!  ` | 256 | mrl | 18/18 | True | 1.000000002 | **0.999994895** | — | 0.000624936 | 02cbdb1b3d=OK | **PASS** |
| `text-punctuation-whitespace` | `  Leading and trailing spaces, commas, semicolons; tabs\tok!  ` | 512 | mrl | 18/18 | True | 1.000000002 | **0.999993673** | — | 0.000561956 | 69722168fb=OK | **PASS** |
| `text-punctuation-whitespace` | `  Leading and trailing spaces, commas, semicolons; tabs\tok!  ` | 768 | mrl | 18/18 | True | 1.000000000 | **0.999993709** | — | 0.000494916 | b06b8fb865=OK | **PASS** |
| `text-near-bucket` | `A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable.` | 128 | mrl | 53/53 | True | 0.999999981 | **0.999997455** | — | 0.000508384 | 7e30bd81d2=OK | **PASS** |
| `text-near-bucket` | `A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable.` | 256 | mrl | 53/53 | True | 1.000000006 | **0.999996167** | — | 0.000469652 | 02cbdb1b3d=OK | **PASS** |
| `text-near-bucket` | `A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable.` | 512 | mrl | 53/53 | True | 1.000000000 | **0.999995603** | — | 0.000374143 | 69722168fb=OK | **PASS** |
| `text-near-bucket` | `A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable.` | 768 | mrl | 53/53 | True | 0.999999992 | **0.999995230** | — | 0.000328123 | b06b8fb865=OK | **PASS** |
| `text-at-bucket-64` | `EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds` | 128 | mrl | 64/64 | True | 1.000000014 | **0.999996975** | — | 0.000604966 | 7e30bd81d2=OK | **PASS** |
| `text-at-bucket-64` | `EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds` | 256 | mrl | 64/64 | True | 0.999999988 | **0.999995568** | — | 0.000600225 | 02cbdb1b3d=OK | **PASS** |
| `text-at-bucket-64` | `EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds` | 512 | mrl | 64/64 | True | 1.000000006 | **0.999995117** | — | 0.000531038 | 69722168fb=OK | **PASS** |
| `text-at-bucket-64` | `EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds` | 768 | mrl | 64/64 | True | 1.000000002 | **0.999994916** | — | 0.000472110 | b06b8fb865=OK | **PASS** |

- 冷启动向量汇总：45/45 通过，同源余弦最小 0.999977382，官方高精度余弦最小（对照）0.946067390。
- 热缓存重启：ready_ms=1323.9，缓存命中/动作=hit/load，冷热输出最大绝对差=0.000000000，manifest 不变=True，report 不变=True，热向量 45/45 通过，同源余弦最小 0.999977382；结果 **PASS**（日志 [cold.log](t53b3-mlx-cross-backend-fidelity.gemma-nvfp4-uniform-nvfp4-g16-global-scale.cold.log) / [warm.log](t53b3-mlx-cross-backend-fidelity.gemma-nvfp4-uniform-nvfp4-g16-global-scale.warm.log)）。

### 4.2 WeMM-Embedding-Omni-0.9B · private ANE MIL/IOSurface trunk (24 layers) + CPU FP32 aux

- 设备与执行分布：private _ANEClient ANE fp16 kernel x96/request + CPU FP32 GDN/softmax/RoPE/RMSNorm/pooling; external IOReg H1xANELoadBalancer attribution
- 实际档位：profile=ane-fp16+cpu-fp32；compute_units=privateANE+CPU；MRL=[64, 128, 256, 512, 1024]

#### 源级汇总

| 源 | source_dtype | 量化/高精度 | schemes（配置推导） | 冷就绪 ms | 热就绪 ms | weight_prepare/ANE compile 冷→热 ms | cache_key | 同源余弦 min 冷/热 | 冷热 max diff | manifest/index/kernel/元数据审计 | 5 维签名 | 源只读 | 结果 |
| --- | --- | --- | --- | ---: | ---: | --- | --- | ---: | ---: | --- | --- | --- | --- |
| `wemm-affine-mixed-overrides` | `mlx-affine-mixed` | 183 / 4 | 2bit-g128×2, 2bit-g32×1, 3bit-g32×1, 4bit-g128×1, 4bit-g64×170, 5bit-g32×2, 6bit-g128×2, 6bit-g32×1, 8bit-g128×3 | 6385.9 | 5550.6 | 1451.2 / 3424.0 → 1137.7 / 3670.3 | `ac3d1644082eae6e435815609cd4c5618f497b40421696fe675f362a14046bf6` | 0.999878069 / 0.999878069 | 0.000000000 | PASS | PASS | True | **PASS** |
| `wemm-affine-uniform-3bit-g64` | `mlx-affine-3bit-g64` | 187 / 0 | 3bit-g64×187 | 7123.1 | 5704.2 | 1626.3 / 3968.1 → 1205.0 / 3628.6 | `f8e9b2b3517cc8b61c68735a82337562f4bb2fb9237c6977fa97119777edd5c2` | 0.999798213 / 0.999798213 | 0.000000000 | PASS | PASS | True | **PASS** |
| `wemm-affine-uniform-4bit-g64` | `mlx-affine-4bit-g64` | 187 / 0 | 4bit-g64×187 | 6520.1 | 5525.7 | 1408.6 / 3834.2 → 1226.1 / 3577.6 | `425c866464232614dfcc363ef8134694293736c31bfb6994937be5f826111558` | 0.999870267 / 0.999870267 | 0.000000000 | PASS | PASS | True | **PASS** |
| `wemm-affine-uniform-5bit-g64` | `mlx-affine-5bit-g64` | 187 / 0 | 5bit-g64×187 | 6317.5 | 5631.9 | 1703.0 / 3214.8 → 1149.4 / 3524.8 | `b53eaf4a2c065884591e04828f6dbb9aeadca9a44928ae47145f87289af1b458` | 0.999883839 / 0.999883839 | 0.000000000 | PASS | PASS | True | **PASS** |
| `wemm-affine-uniform-6bit-g64` | `mlx-affine-6bit-g64` | 187 / 0 | 6bit-g64×187 | 6474.1 | 5281.2 | 1626.1 / 3231.4 → 1182.1 / 3278.2 | `f248358ed3d14728a0f42cc85ccf2dc32f9e2efe2a72a89c68f165891cf472dd` | 0.999854862 / 0.999854862 | 0.000000000 | PASS | PASS | True | **PASS** |
| `wemm-affine-uniform-8bit-g64` | `mlx-affine-8bit-g64` | 187 / 0 | 8bit-g64×187 | 6447.6 | 5626.3 | 1550.2 / 3176.0 → 1223.7 / 3601.9 | `8a7ba5a12a1d4b60b020f1738b4b12fc3b6f24a140233d40e0c3adab6e42103f` | 0.999856686 / 0.999856686 | 0.000000000 | PASS | PASS | True | **PASS** |
| `wemm-mxfp-mixed-overrides` | `mlx-mxfp-mixed` | 183 / 4 | 4bit-g128×1, 4bit-g32×2, 4bit-g64×1, 8bit-g128×3, mxfp4-g32×172, mxfp8-g32×4 | 6107.0 | 5287.6 | 1508.2 / 3093.6 → 1169.5 / 3323.5 | `4af0e3b0fc456abb6ae9e17e047195ee8f15043b5aaed41552f8fdfc4b14d5ec` | 0.999857313 / 0.999857313 | 0.000000000 | PASS | PASS | True | **PASS** |
| `wemm-mxfp-uniform-mxfp4-g32` | `mlx-mxfp4-g32` | 187 / 0 | mxfp4-g32×187 | 6821.0 | 5590.0 | 1597.1 / 3932.8 → 1131.1 / 3613.4 | `4538cbb9db50ef3c749c744dea4dd28b9a8d084954743bbe9fc71404df1306f2` | 0.999900404 / 0.999900404 | 0.000000000 | PASS | PASS | True | **PASS** |
| `wemm-mxfp-uniform-mxfp8-g32` | `mlx-mxfp8-g32` | 187 / 0 | mxfp8-g32×187 | 7776.1 | 6223.0 | 1720.7 / 3273.2 → 1142.1 / 3551.1 | `28fbeb9fb1bd2e724ce5d93224fc134459f316ff2c6687fada04dc54e2be5014` | 0.999879348 / 0.999879348 | 0.000000000 | PASS | PASS | True | **PASS** |
| `wemm-nvfp4-mixed-overrides` | `mlx-nvfp4-mixed` | 183 / 4 | 4bit-g128×1, 4bit-g32×2, 4bit-g64×1, 8bit-g128×3, mxfp4-g32×2, mxfp8-g32×2, nvfp4-g16×170, nvfp4-g16+global_scale×2 | 6277.5 | 5320.7 | 1412.6 / 3352.1 → 1125.7 / 3262.3 | `56c8007ec3d1acbb2962b50ac4cea56732a6334f0db21167dd4d97dee8827b0d` | 0.999885454 / 0.999885454 | 0.000000000 | PASS | PASS | True | **PASS** |
| `wemm-nvfp4-uniform-nvfp4-g16` | `mlx-nvfp4-g16` | 187 / 0 | nvfp4-g16×187 | 5755.8 | 5236.7 | 1536.8 / 2900.2 → 1147.1 / 3252.7 | `f67184242e7edeb40492a5e4679c78d0e6a772cdc968a9bff9a3e995a5178aae` | 0.999887756 / 0.999887756 | 0.000000000 | PASS | PASS | True | **PASS** |
| `wemm-nvfp4-uniform-nvfp4-g16-global-scale` | `mlx-nvfp4-g16` | 187 / 0 | nvfp4-g16+global_scale×187 | 6097.4 | 5229.2 | 1517.8 / 3133.6 → 1219.3 / 3113.0 | `f44131dcae93faf7fbab2dc8f00ff12d5007f4ba1dd33f22ff3bec80750b506d` | 0.999850704 / 0.999850704 | 0.000000000 | PASS | PASS | True | **PASS** |

#### wemm-affine-mixed-overrides

- **输入**：只读源 `/Volumes/外挂/cache/wemm-mlx-affine/mixed-overrides`；per-module overrides: default 4-bit g64; BF16 kept for embed_tokens, layer0 in_proj_a, layer3 v_proj and layer23 o_proj; g32/g64/g128 and 2/3/4/5/6/8-bit overrides
- **配置量化/覆盖**：`{"group_size":64,"bits":4,"mode":"affine"}`；源清单期望 source_dtype=`mlx-affine-mixed`；独立推导 source_dtype=`mlx-affine-mixed`、format=`mlx-affine`、量化模块=183、高精度模块=4、schemes={"2bit-g128": 2, "2bit-g32": 1, "3bit-g32": 1, "4bit-g128": 1, "4bit-g64": 170, "5bit-g32": 2, "6bit-g128": 2, "6bit-g32": 1, "8bit-g128": 3}
- **高精度保留模块**（4）：`model.language_model.embed_tokens`, `model.language_model.layers.0.linear_attn.in_proj_a`, `model.language_model.layers.3.self_attn.v_proj`, `model.language_model.layers.23.self_attn.o_proj`
- **配置/权重/分词器 SHA-256**：config.json=`d0b6dab60f0d9ec4`, config_sentence_transformers.json=`e6b3f196dca5c86a`, model.safetensors=`471311f41b5613eb`, tokenizer.json=`40e444c744512f42`
- **同源参考**：`/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t53b3-mlx-cross-backend-fidelity/tools/t27_reference/references/WeMM-Embedding-Omni-0.9B/mlx_affine_cases.json`（SHA-256 `6b66c34f51b8f72a`，same-source-cpu-fp32-dequantized-pytorch；门限≥0.995；3 条输入 × [64, 128, 256, 512, 1024] 维）；官方高精度余弦仅对照记录。

| 预期/实际项 | 预期 | 实际 | 结果 |
| --- | --- | --- | --- |
| source_dtype | `mlx-affine-mixed` | `mlx-affine-mixed` | PASS |
| requested_quant | `original` | `original` | PASS |
| profile | `ane-fp16+cpu-fp32` | `ane-fp16+cpu-fp32` | PASS |
| effective_profile | `ane-fp16+cpu-fp32` | `ane-fp16+cpu-fp32` | PASS |
| weight_conversion | `mlx-affine-dequant-to-cpu-fp32-then-ane-fp16` | `mlx-affine-dequant-to-cpu-fp32-then-ane-fp16` | PASS |
| output_dimensions / mrl_dimensions | `1024 / [64, 128, 256, 512, 1024]` | `1024 / [64, 128, 256, 512, 1024]` | PASS |
| normalization / pooling | `bf16_prefix / last` | `bf16_prefix / last` | PASS |
| weight_source_sha256 | `347c3fc7b3cbf71cf3f3a706fac52ce6f1f90c693f5a656331cc6514510b5906` | `347c3fc7b3cbf71cf3f3a706fac52ce6f1f90c693f5a656331cc6514510b5906` | PASS |
| index_signature_preimage | `GhostAneEmbed\|index-signature-v1\|model=wemm-embedding-omni-0.9b\|dimensions=1024\|normalization=bf16_prefix\|weight_source_sha256=347c3fc7b3cbf71cf3f3a706fac52ce6f1f90c693f5a656331cc6514510b5906\|profile=ane-fp16+cpu-fp32\|compute_units=privateANE+CPU\|source_dtype=mlx-affine-mixed` | `GhostAneEmbed\|index-signature-v1\|model=wemm-embedding-omni-0.9b\|dimensions=1024\|normalization=bf16_prefix\|weight_source_sha256=347c3fc7b3cbf71cf3f3a706fac52ce6f1f90c693f5a656331cc6514510b5906\|profile=ane-fp16+cpu-fp32\|compute_units=privateANE+CPU\|source_dtype=mlx-affine-mixed` | PASS |
| IndexSignature d=64 | `58fa9e5dc86eae682ec2e44f1b8d9d5a8755adbfcda7fe4b6e8b5517ef324d20` | `58fa9e5dc86eae682ec2e44f1b8d9d5a8755adbfcda7fe4b6e8b5517ef324d20` | PASS |
| IndexSignature d=128 | `b1919cab72eff27b6bdb3cf45075d19265c909b09b0da7c9ca34a7a6e3c98790` | `b1919cab72eff27b6bdb3cf45075d19265c909b09b0da7c9ca34a7a6e3c98790` | PASS |
| IndexSignature d=256 | `3bc01fa00bd4a3f2d39f4fc55042b3cc265c3b6afdf5b1a74c956671bee36ae3` | `3bc01fa00bd4a3f2d39f4fc55042b3cc265c3b6afdf5b1a74c956671bee36ae3` | PASS |
| IndexSignature d=512 | `db88bfc20796085fcf394d6a771e36c2dee29719af63d067be0ca710eafca7ce` | `db88bfc20796085fcf394d6a771e36c2dee29719af63d067be0ca710eafca7ce` | PASS |
| IndexSignature d=1024 | `e86a2794f0acb64082d93a2819d66a4dcb3dcc73e93166d30e5f09a862adf0ab` | `e86a2794f0acb64082d93a2819d66a4dcb3dcc73e93166d30e5f09a862adf0ab` | PASS |
| 冷启动日志（prepared/kernels/device/quant） | cache_hit=false status=miss_prepared kernels=96 layers=24(gdn=18 full_attention=6) device=ane+cpu formal_ane_success=true；source_dtype/profile/weight_conversion 一致 | cache_hit=false status=miss_prepared kernels=96 layers=24 lines=96 device=ane+cpu formal=true quant_errors=[] | PASS |
| manifest/index/kernel blob 审计 | 全部一致，index 路径由 identity 公式独立重算 | manifest=True、index=True、kernel blob=True、metadata=True | PASS |

**逐项向量参考对照（冷启动，输入/预期/实际）**

| case | 输入 | 维度 | 类型 | token 预期/实际 | 有限 | L2 范数 | 同源 CPU FP32 余弦（≥0.995） | 官方高精度余弦（对照） | 最大绝对差 vs 同源 | IndexSignature 预期=实际 | 结果 |
| --- | --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| `text-en-basic` | `hello world` | 64 | mrl | 7/7 | True | 1.000321355 | **0.999942125** | 0.989056296 | 0.003540039 | 58fa9e5dc8=OK | **PASS** |
| `text-en-basic` | `hello world` | 128 | mrl | 7/7 | True | 1.000375543 | **0.999911015** | 0.983947220 | 0.003051758 | b1919cab72=OK | **PASS** |
| `text-en-basic` | `hello world` | 256 | mrl | 7/7 | True | 0.999623114 | **0.999896250** | 0.979145250 | 0.002441407 | 3bc01fa00b=OK | **PASS** |
| `text-en-basic` | `hello world` | 512 | mrl | 7/7 | True | 0.999735227 | **0.999878103** | 0.973956853 | 0.002441406 | db88bfc207=OK | **PASS** |
| `text-en-basic` | `hello world` | 1024 | mrl | 7/7 | True | 0.999975197 | **0.999878069** | 0.972171417 | 0.001953125 | e86a2794f0=OK | **PASS** |
| `text-zh-basic` | `微信多模态嵌入模型` | 64 | mrl | 11/11 | True | 1.000446684 | **0.999928047** | 0.988365786 | 0.004882813 | 58fa9e5dc8=OK | **PASS** |
| `text-zh-basic` | `微信多模态嵌入模型` | 128 | mrl | 11/11 | True | 1.000329680 | **0.999919092** | 0.984453867 | 0.003417968 | b1919cab72=OK | **PASS** |
| `text-zh-basic` | `微信多模态嵌入模型` | 256 | mrl | 11/11 | True | 0.999967765 | **0.999892881** | 0.976283274 | 0.003906250 | 3bc01fa00b=OK | **PASS** |
| `text-zh-basic` | `微信多模态嵌入模型` | 512 | mrl | 11/11 | True | 1.000134118 | **0.999884567** | 0.973629643 | 0.002929687 | db88bfc207=OK | **PASS** |
| `text-zh-basic` | `微信多模态嵌入模型` | 1024 | mrl | 11/11 | True | 0.999968507 | **0.999883512** | 0.968974912 | 0.002197266 | e86a2794f0=OK | **PASS** |
| `text-mixed-short` | `GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。` | 64 | mrl | 24/24 | True | 0.999924055 | **0.999924285** | 0.985165413 | 0.003906249 | 58fa9e5dc8=OK | **PASS** |
| `text-mixed-short` | `GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。` | 128 | mrl | 24/24 | True | 0.999739284 | **0.999902456** | 0.981491054 | 0.003417969 | b1919cab72=OK | **PASS** |
| `text-mixed-short` | `GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。` | 256 | mrl | 24/24 | True | 0.999973958 | **0.999901173** | 0.975719277 | 0.003906250 | 3bc01fa00b=OK | **PASS** |
| `text-mixed-short` | `GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。` | 512 | mrl | 24/24 | True | 0.999856648 | **0.999887145** | 0.971229056 | 0.002929688 | db88bfc207=OK | **PASS** |
| `text-mixed-short` | `GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。` | 1024 | mrl | 24/24 | True | 0.999803881 | **0.999895869** | 0.968636109 | 0.001953125 | e86a2794f0=OK | **PASS** |

- 冷启动向量汇总：15/15 通过，同源余弦最小 0.999878069，官方高精度余弦最小（对照）0.968636109。
- 热缓存重启：ready_ms=5550.6，缓存命中/动作=hit/load，冷热输出最大绝对差=0.000000000，manifest 不变=True，index 不变=True，热向量 15/15 通过，同源余弦最小 0.999878069；结果 **PASS**（日志 [cold.log](t53b3-mlx-cross-backend-fidelity.wemm-affine-mixed-overrides.cold.log) / [warm.log](t53b3-mlx-cross-backend-fidelity.wemm-affine-mixed-overrides.warm.log)）。
- 外部 ANE 硬件跟踪（IOKit H1xANELoadBalancer，pid=81420 归属=True）：30 次真实 HTTP 全部 200=True；延迟 p50=45.2108 ms、p95=78.5721 ms、max=78.7419 ms；快照 [ioreg-during](t53b3-mlx-cross-backend-fidelity.wemm-affine-mixed-overrides.ane-ioreg-during.txt)。

#### wemm-affine-uniform-3bit-g64

- **输入**：只读源 `/Volumes/外挂/cache/wemm-mlx-affine/uniform-3bit-g64`；uniform MLX affine 3-bit group_size=64 on all 187 WeMM text-trunk quantizable modules
- **配置量化/覆盖**：`{"group_size":64,"bits":3,"mode":"affine"}`；源清单期望 source_dtype=`mlx-affine-3bit-g64`；独立推导 source_dtype=`mlx-affine-3bit-g64`、format=`mlx-affine`、量化模块=187、高精度模块=0、schemes={"3bit-g64": 187}
- **配置/权重/分词器 SHA-256**：config.json=`6a269bb0bc7ac9ee`, config_sentence_transformers.json=`e6b3f196dca5c86a`, model.safetensors=`d43df7d210dfc420`, tokenizer.json=`40e444c744512f42`
- **同源参考**：`/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t53b3-mlx-cross-backend-fidelity/tools/t27_reference/references/WeMM-Embedding-Omni-0.9B/mlx_affine_cases.json`（SHA-256 `6b66c34f51b8f72a`，same-source-cpu-fp32-dequantized-pytorch；门限≥0.995；3 条输入 × [64, 128, 256, 512, 1024] 维）；官方高精度余弦仅对照记录。

| 预期/实际项 | 预期 | 实际 | 结果 |
| --- | --- | --- | --- |
| source_dtype | `mlx-affine-3bit-g64` | `mlx-affine-3bit-g64` | PASS |
| requested_quant | `original` | `original` | PASS |
| profile | `ane-fp16+cpu-fp32` | `ane-fp16+cpu-fp32` | PASS |
| effective_profile | `ane-fp16+cpu-fp32` | `ane-fp16+cpu-fp32` | PASS |
| weight_conversion | `mlx-affine-dequant-to-cpu-fp32-then-ane-fp16` | `mlx-affine-dequant-to-cpu-fp32-then-ane-fp16` | PASS |
| output_dimensions / mrl_dimensions | `1024 / [64, 128, 256, 512, 1024]` | `1024 / [64, 128, 256, 512, 1024]` | PASS |
| normalization / pooling | `bf16_prefix / last` | `bf16_prefix / last` | PASS |
| weight_source_sha256 | `fc0f531f46945d237dfc35858c618c15943660420a8f3c746fa042b82c4a1aa1` | `fc0f531f46945d237dfc35858c618c15943660420a8f3c746fa042b82c4a1aa1` | PASS |
| index_signature_preimage | `GhostAneEmbed\|index-signature-v1\|model=wemm-embedding-omni-0.9b\|dimensions=1024\|normalization=bf16_prefix\|weight_source_sha256=fc0f531f46945d237dfc35858c618c15943660420a8f3c746fa042b82c4a1aa1\|profile=ane-fp16+cpu-fp32\|compute_units=privateANE+CPU\|source_dtype=mlx-affine-3bit-g64` | `GhostAneEmbed\|index-signature-v1\|model=wemm-embedding-omni-0.9b\|dimensions=1024\|normalization=bf16_prefix\|weight_source_sha256=fc0f531f46945d237dfc35858c618c15943660420a8f3c746fa042b82c4a1aa1\|profile=ane-fp16+cpu-fp32\|compute_units=privateANE+CPU\|source_dtype=mlx-affine-3bit-g64` | PASS |
| IndexSignature d=64 | `acd3d5ff4e86dfb0b4e18a8fb12107f32598a01e31e5eae7749b2073910ed15d` | `acd3d5ff4e86dfb0b4e18a8fb12107f32598a01e31e5eae7749b2073910ed15d` | PASS |
| IndexSignature d=128 | `89098cdd686d15ce43c9f4dd35dfbe16da77d3b1b2d473d8fe59b994364a4cee` | `89098cdd686d15ce43c9f4dd35dfbe16da77d3b1b2d473d8fe59b994364a4cee` | PASS |
| IndexSignature d=256 | `a44ed3ff73d1e61500a1eaed21a113ba468850cdfd9ecbf93ebe8a5959222ebd` | `a44ed3ff73d1e61500a1eaed21a113ba468850cdfd9ecbf93ebe8a5959222ebd` | PASS |
| IndexSignature d=512 | `3ac75d3a278d9d330e867264eb1bf3e086a5bcdb64aa40b1da9b8fe839329bb1` | `3ac75d3a278d9d330e867264eb1bf3e086a5bcdb64aa40b1da9b8fe839329bb1` | PASS |
| IndexSignature d=1024 | `cae92d95bac8f0319ee200feaf2a9f7335a1fbdd0035fdee9a3f332257e0800f` | `cae92d95bac8f0319ee200feaf2a9f7335a1fbdd0035fdee9a3f332257e0800f` | PASS |
| 冷启动日志（prepared/kernels/device/quant） | cache_hit=false status=miss_prepared kernels=96 layers=24(gdn=18 full_attention=6) device=ane+cpu formal_ane_success=true；source_dtype/profile/weight_conversion 一致 | cache_hit=false status=miss_prepared kernels=96 layers=24 lines=96 device=ane+cpu formal=true quant_errors=[] | PASS |
| manifest/index/kernel blob 审计 | 全部一致，index 路径由 identity 公式独立重算 | manifest=True、index=True、kernel blob=True、metadata=True | PASS |

**逐项向量参考对照（冷启动，输入/预期/实际）**

| case | 输入 | 维度 | 类型 | token 预期/实际 | 有限 | L2 范数 | 同源 CPU FP32 余弦（≥0.995） | 官方高精度余弦（对照） | 最大绝对差 vs 同源 | IndexSignature 预期=实际 | 结果 |
| --- | --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| `text-en-basic` | `hello world` | 64 | mrl | 7/7 | True | 1.000807934 | **0.999878426** | 0.935204831 | 0.005859375 | acd3d5ff4e=OK | **PASS** |
| `text-en-basic` | `hello world` | 128 | mrl | 7/7 | True | 0.999589625 | **0.999847257** | 0.921493941 | 0.004577637 | 89098cdd68=OK | **PASS** |
| `text-en-basic` | `hello world` | 256 | mrl | 7/7 | True | 1.000242812 | **0.999821640** | 0.895843369 | 0.003906250 | a44ed3ff73=OK | **PASS** |
| `text-en-basic` | `hello world` | 512 | mrl | 7/7 | True | 0.999771144 | **0.999809253** | 0.877520327 | 0.003234863 | 3ac75d3a27=OK | **PASS** |
| `text-en-basic` | `hello world` | 1024 | mrl | 7/7 | True | 1.000337554 | **0.999798213** | 0.869718697 | 0.002441406 | cae92d95ba=OK | **PASS** |
| `text-zh-basic` | `微信多模态嵌入模型` | 64 | mrl | 11/11 | True | 1.000180576 | **0.999964509** | 0.940603123 | 0.002441406 | acd3d5ff4e=OK | **PASS** |
| `text-zh-basic` | `微信多模态嵌入模型` | 128 | mrl | 11/11 | True | 0.999729546 | **0.999944375** | 0.917070739 | 0.002929688 | 89098cdd68=OK | **PASS** |
| `text-zh-basic` | `微信多模态嵌入模型` | 256 | mrl | 11/11 | True | 0.999602250 | **0.999913226** | 0.903906302 | 0.003906250 | a44ed3ff73=OK | **PASS** |
| `text-zh-basic` | `微信多模态嵌入模型` | 512 | mrl | 11/11 | True | 1.000388746 | **0.999907967** | 0.885718092 | 0.001953125 | 3ac75d3a27=OK | **PASS** |
| `text-zh-basic` | `微信多模态嵌入模型` | 1024 | mrl | 11/11 | True | 0.999735369 | **0.999899782** | 0.879070336 | 0.001953125 | cae92d95ba=OK | **PASS** |
| `text-mixed-short` | `GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。` | 64 | mrl | 24/24 | True | 1.000247066 | **0.999924931** | 0.930387967 | 0.004638672 | acd3d5ff4e=OK | **PASS** |
| `text-mixed-short` | `GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。` | 128 | mrl | 24/24 | True | 0.999797159 | **0.999911805** | 0.900769482 | 0.003906250 | 89098cdd68=OK | **PASS** |
| `text-mixed-short` | `GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。` | 256 | mrl | 24/24 | True | 0.999987978 | **0.999897840** | 0.882707043 | 0.002929688 | a44ed3ff73=OK | **PASS** |
| `text-mixed-short` | `GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。` | 512 | mrl | 24/24 | True | 0.999947867 | **0.999879951** | 0.855781669 | 0.002685547 | 3ac75d3a27=OK | **PASS** |
| `text-mixed-short` | `GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。` | 1024 | mrl | 24/24 | True | 0.999817781 | **0.999873827** | 0.857577741 | 0.002075195 | cae92d95ba=OK | **PASS** |

- 冷启动向量汇总：15/15 通过，同源余弦最小 0.999798213，官方高精度余弦最小（对照）0.855781669。
- 热缓存重启：ready_ms=5704.2，缓存命中/动作=hit/load，冷热输出最大绝对差=0.000000000，manifest 不变=True，index 不变=True，热向量 15/15 通过，同源余弦最小 0.999798213；结果 **PASS**（日志 [cold.log](t53b3-mlx-cross-backend-fidelity.wemm-affine-uniform-3bit-g64.cold.log) / [warm.log](t53b3-mlx-cross-backend-fidelity.wemm-affine-uniform-3bit-g64.warm.log)）。

#### wemm-affine-uniform-4bit-g64

- **输入**：只读源 `/Volumes/外挂/cache/wemm-mlx-affine/uniform-4bit-g64`；uniform MLX affine 4-bit group_size=64 on all 187 WeMM text-trunk quantizable modules
- **配置量化/覆盖**：`{"group_size":64,"bits":4,"mode":"affine"}`；源清单期望 source_dtype=`mlx-affine-4bit-g64`；独立推导 source_dtype=`mlx-affine-4bit-g64`、format=`mlx-affine`、量化模块=187、高精度模块=0、schemes={"4bit-g64": 187}
- **配置/权重/分词器 SHA-256**：config.json=`751c1772dddb4f06`, config_sentence_transformers.json=`e6b3f196dca5c86a`, model.safetensors=`4567d4d004ee6bd2`, tokenizer.json=`40e444c744512f42`
- **同源参考**：`/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t53b3-mlx-cross-backend-fidelity/tools/t27_reference/references/WeMM-Embedding-Omni-0.9B/mlx_affine_cases.json`（SHA-256 `6b66c34f51b8f72a`，same-source-cpu-fp32-dequantized-pytorch；门限≥0.995；3 条输入 × [64, 128, 256, 512, 1024] 维）；官方高精度余弦仅对照记录。

| 预期/实际项 | 预期 | 实际 | 结果 |
| --- | --- | --- | --- |
| source_dtype | `mlx-affine-4bit-g64` | `mlx-affine-4bit-g64` | PASS |
| requested_quant | `original` | `original` | PASS |
| profile | `ane-fp16+cpu-fp32` | `ane-fp16+cpu-fp32` | PASS |
| effective_profile | `ane-fp16+cpu-fp32` | `ane-fp16+cpu-fp32` | PASS |
| weight_conversion | `mlx-affine-dequant-to-cpu-fp32-then-ane-fp16` | `mlx-affine-dequant-to-cpu-fp32-then-ane-fp16` | PASS |
| output_dimensions / mrl_dimensions | `1024 / [64, 128, 256, 512, 1024]` | `1024 / [64, 128, 256, 512, 1024]` | PASS |
| normalization / pooling | `bf16_prefix / last` | `bf16_prefix / last` | PASS |
| weight_source_sha256 | `a4e181b74baeb3949309a8effdc4f05ddfd179d952f9141d1f46e9a67407e526` | `a4e181b74baeb3949309a8effdc4f05ddfd179d952f9141d1f46e9a67407e526` | PASS |
| index_signature_preimage | `GhostAneEmbed\|index-signature-v1\|model=wemm-embedding-omni-0.9b\|dimensions=1024\|normalization=bf16_prefix\|weight_source_sha256=a4e181b74baeb3949309a8effdc4f05ddfd179d952f9141d1f46e9a67407e526\|profile=ane-fp16+cpu-fp32\|compute_units=privateANE+CPU\|source_dtype=mlx-affine-4bit-g64` | `GhostAneEmbed\|index-signature-v1\|model=wemm-embedding-omni-0.9b\|dimensions=1024\|normalization=bf16_prefix\|weight_source_sha256=a4e181b74baeb3949309a8effdc4f05ddfd179d952f9141d1f46e9a67407e526\|profile=ane-fp16+cpu-fp32\|compute_units=privateANE+CPU\|source_dtype=mlx-affine-4bit-g64` | PASS |
| IndexSignature d=64 | `fe52ffdc1220430b2dc1af6fab575dd1e538bd8cbeee26dd80c9ac9d5a73b4d5` | `fe52ffdc1220430b2dc1af6fab575dd1e538bd8cbeee26dd80c9ac9d5a73b4d5` | PASS |
| IndexSignature d=128 | `ffd6ce5ddb9a77eb70bad86b2cff23a3c933dca6c98fb06a91cb629173328778` | `ffd6ce5ddb9a77eb70bad86b2cff23a3c933dca6c98fb06a91cb629173328778` | PASS |
| IndexSignature d=256 | `a9f50f88dd5764cfdab0df2dc1ffd2f0a5678d071d36d67b3812e5c783d90d7c` | `a9f50f88dd5764cfdab0df2dc1ffd2f0a5678d071d36d67b3812e5c783d90d7c` | PASS |
| IndexSignature d=512 | `0cdd2ea96250d40da33f76594a6032776f9848a58e5a87b578af04f0829055fb` | `0cdd2ea96250d40da33f76594a6032776f9848a58e5a87b578af04f0829055fb` | PASS |
| IndexSignature d=1024 | `65963aa3a0dbf480723c93d10b0fde52182500ca78585735b5776a2a6b857feb` | `65963aa3a0dbf480723c93d10b0fde52182500ca78585735b5776a2a6b857feb` | PASS |
| 冷启动日志（prepared/kernels/device/quant） | cache_hit=false status=miss_prepared kernels=96 layers=24(gdn=18 full_attention=6) device=ane+cpu formal_ane_success=true；source_dtype/profile/weight_conversion 一致 | cache_hit=false status=miss_prepared kernels=96 layers=24 lines=96 device=ane+cpu formal=true quant_errors=[] | PASS |
| manifest/index/kernel blob 审计 | 全部一致，index 路径由 identity 公式独立重算 | manifest=True、index=True、kernel blob=True、metadata=True | PASS |

**逐项向量参考对照（冷启动，输入/预期/实际）**

| case | 输入 | 维度 | 类型 | token 预期/实际 | 有限 | L2 范数 | 同源 CPU FP32 余弦（≥0.995） | 官方高精度余弦（对照） | 最大绝对差 vs 同源 | IndexSignature 预期=实际 | 结果 |
| --- | --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| `text-en-basic` | `hello world` | 64 | mrl | 7/7 | True | 1.000106777 | **0.999927618** | 0.988075819 | 0.003417969 | fe52ffdc12=OK | **PASS** |
| `text-en-basic` | `hello world` | 128 | mrl | 7/7 | True | 1.000249935 | **0.999920386** | 0.982135495 | 0.002929688 | ffd6ce5ddb=OK | **PASS** |
| `text-en-basic` | `hello world` | 256 | mrl | 7/7 | True | 0.999663243 | **0.999911712** | 0.977250713 | 0.002441406 | a9f50f88dd=OK | **PASS** |
| `text-en-basic` | `hello world` | 512 | mrl | 7/7 | True | 0.999986084 | **0.999900692** | 0.974081395 | 0.001953125 | 0cdd2ea962=OK | **PASS** |
| `text-en-basic` | `hello world` | 1024 | mrl | 7/7 | True | 1.000171099 | **0.999896548** | 0.972260790 | 0.001464844 | 65963aa3a0=OK | **PASS** |
| `text-zh-basic` | `微信多模态嵌入模型` | 64 | mrl | 11/11 | True | 1.000082023 | **0.999946285** | 0.988844487 | 0.003417969 | fe52ffdc12=OK | **PASS** |
| `text-zh-basic` | `微信多模态嵌入模型` | 128 | mrl | 11/11 | True | 1.000100346 | **0.999930396** | 0.984099359 | 0.002929688 | ffd6ce5ddb=OK | **PASS** |
| `text-zh-basic` | `微信多模态嵌入模型` | 256 | mrl | 11/11 | True | 0.999823068 | **0.999918396** | 0.978144920 | 0.002441407 | a9f50f88dd=OK | **PASS** |
| `text-zh-basic` | `微信多模态嵌入模型` | 512 | mrl | 11/11 | True | 1.000060367 | **0.999909618** | 0.972782360 | 0.001953125 | 0cdd2ea962=OK | **PASS** |
| `text-zh-basic` | `微信多模态嵌入模型` | 1024 | mrl | 11/11 | True | 1.000000502 | **0.999901425** | 0.969048444 | 0.001586914 | 65963aa3a0=OK | **PASS** |
| `text-mixed-short` | `GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。` | 64 | mrl | 24/24 | True | 1.000104135 | **0.999933901** | 0.981434605 | 0.003417969 | fe52ffdc12=OK | **PASS** |
| `text-mixed-short` | `GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。` | 128 | mrl | 24/24 | True | 1.000063300 | **0.999922464** | 0.974576699 | 0.003906250 | ffd6ce5ddb=OK | **PASS** |
| `text-mixed-short` | `GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。` | 256 | mrl | 24/24 | True | 0.999741395 | **0.999895260** | 0.968260269 | 0.002929687 | a9f50f88dd=OK | **PASS** |
| `text-mixed-short` | `GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。` | 512 | mrl | 24/24 | True | 0.999917004 | **0.999877795** | 0.963831459 | 0.002441406 | 0cdd2ea962=OK | **PASS** |
| `text-mixed-short` | `GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。` | 1024 | mrl | 24/24 | True | 0.999991096 | **0.999870267** | 0.960806238 | 0.001831055 | 65963aa3a0=OK | **PASS** |

- 冷启动向量汇总：15/15 通过，同源余弦最小 0.999870267，官方高精度余弦最小（对照）0.960806238。
- 热缓存重启：ready_ms=5525.7，缓存命中/动作=hit/load，冷热输出最大绝对差=0.000000000，manifest 不变=True，index 不变=True，热向量 15/15 通过，同源余弦最小 0.999870267；结果 **PASS**（日志 [cold.log](t53b3-mlx-cross-backend-fidelity.wemm-affine-uniform-4bit-g64.cold.log) / [warm.log](t53b3-mlx-cross-backend-fidelity.wemm-affine-uniform-4bit-g64.warm.log)）。

#### wemm-affine-uniform-5bit-g64

- **输入**：只读源 `/Volumes/外挂/cache/wemm-mlx-affine/uniform-5bit-g64`；uniform MLX affine 5-bit group_size=64 on all 187 WeMM text-trunk quantizable modules
- **配置量化/覆盖**：`{"group_size":64,"bits":5,"mode":"affine"}`；源清单期望 source_dtype=`mlx-affine-5bit-g64`；独立推导 source_dtype=`mlx-affine-5bit-g64`、format=`mlx-affine`、量化模块=187、高精度模块=0、schemes={"5bit-g64": 187}
- **配置/权重/分词器 SHA-256**：config.json=`298615349f73953d`, config_sentence_transformers.json=`e6b3f196dca5c86a`, model.safetensors=`1649bc4ec23aad6b`, tokenizer.json=`40e444c744512f42`
- **同源参考**：`/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t53b3-mlx-cross-backend-fidelity/tools/t27_reference/references/WeMM-Embedding-Omni-0.9B/mlx_affine_cases.json`（SHA-256 `6b66c34f51b8f72a`，same-source-cpu-fp32-dequantized-pytorch；门限≥0.995；3 条输入 × [64, 128, 256, 512, 1024] 维）；官方高精度余弦仅对照记录。

| 预期/实际项 | 预期 | 实际 | 结果 |
| --- | --- | --- | --- |
| source_dtype | `mlx-affine-5bit-g64` | `mlx-affine-5bit-g64` | PASS |
| requested_quant | `original` | `original` | PASS |
| profile | `ane-fp16+cpu-fp32` | `ane-fp16+cpu-fp32` | PASS |
| effective_profile | `ane-fp16+cpu-fp32` | `ane-fp16+cpu-fp32` | PASS |
| weight_conversion | `mlx-affine-dequant-to-cpu-fp32-then-ane-fp16` | `mlx-affine-dequant-to-cpu-fp32-then-ane-fp16` | PASS |
| output_dimensions / mrl_dimensions | `1024 / [64, 128, 256, 512, 1024]` | `1024 / [64, 128, 256, 512, 1024]` | PASS |
| normalization / pooling | `bf16_prefix / last` | `bf16_prefix / last` | PASS |
| weight_source_sha256 | `d37683a6238c4c92c29e0cb10dd099fa4d0310804aa3aa7cdf1e3e82daced23a` | `d37683a6238c4c92c29e0cb10dd099fa4d0310804aa3aa7cdf1e3e82daced23a` | PASS |
| index_signature_preimage | `GhostAneEmbed\|index-signature-v1\|model=wemm-embedding-omni-0.9b\|dimensions=1024\|normalization=bf16_prefix\|weight_source_sha256=d37683a6238c4c92c29e0cb10dd099fa4d0310804aa3aa7cdf1e3e82daced23a\|profile=ane-fp16+cpu-fp32\|compute_units=privateANE+CPU\|source_dtype=mlx-affine-5bit-g64` | `GhostAneEmbed\|index-signature-v1\|model=wemm-embedding-omni-0.9b\|dimensions=1024\|normalization=bf16_prefix\|weight_source_sha256=d37683a6238c4c92c29e0cb10dd099fa4d0310804aa3aa7cdf1e3e82daced23a\|profile=ane-fp16+cpu-fp32\|compute_units=privateANE+CPU\|source_dtype=mlx-affine-5bit-g64` | PASS |
| IndexSignature d=64 | `21212d09ebbab2268cc3d7b97dc6cfd8c181819cbcffdcc3d9970df48a476b86` | `21212d09ebbab2268cc3d7b97dc6cfd8c181819cbcffdcc3d9970df48a476b86` | PASS |
| IndexSignature d=128 | `0fc11a315d861ba130f5331db982bb096f2e484e93a40532c78f753152084a85` | `0fc11a315d861ba130f5331db982bb096f2e484e93a40532c78f753152084a85` | PASS |
| IndexSignature d=256 | `60e9632886a2ff5a9d512bf002a9cd84416900ca5d79f57cf27ad04b508f09a5` | `60e9632886a2ff5a9d512bf002a9cd84416900ca5d79f57cf27ad04b508f09a5` | PASS |
| IndexSignature d=512 | `6cc950c288c8495f832046a8acf8234765816edfdf71ca99917a237062d249e6` | `6cc950c288c8495f832046a8acf8234765816edfdf71ca99917a237062d249e6` | PASS |
| IndexSignature d=1024 | `f3d3b1ad2c7a41060788076746373d6b52b03e0c3832ada5670e7f2ddba03039` | `f3d3b1ad2c7a41060788076746373d6b52b03e0c3832ada5670e7f2ddba03039` | PASS |
| 冷启动日志（prepared/kernels/device/quant） | cache_hit=false status=miss_prepared kernels=96 layers=24(gdn=18 full_attention=6) device=ane+cpu formal_ane_success=true；source_dtype/profile/weight_conversion 一致 | cache_hit=false status=miss_prepared kernels=96 layers=24 lines=96 device=ane+cpu formal=true quant_errors=[] | PASS |
| manifest/index/kernel blob 审计 | 全部一致，index 路径由 identity 公式独立重算 | manifest=True、index=True、kernel blob=True、metadata=True | PASS |

**逐项向量参考对照（冷启动，输入/预期/实际）**

| case | 输入 | 维度 | 类型 | token 预期/实际 | 有限 | L2 范数 | 同源 CPU FP32 余弦（≥0.995） | 官方高精度余弦（对照） | 最大绝对差 vs 同源 | IndexSignature 预期=实际 | 结果 |
| --- | --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| `text-en-basic` | `hello world` | 64 | mrl | 7/7 | True | 0.999833861 | **0.999953427** | 0.996341540 | 0.003417969 | 21212d09eb=OK | **PASS** |
| `text-en-basic` | `hello world` | 128 | mrl | 7/7 | True | 0.999959700 | **0.999929685** | 0.994256666 | 0.003417969 | 0fc11a315d=OK | **PASS** |
| `text-en-basic` | `hello world` | 256 | mrl | 7/7 | True | 1.000112755 | **0.999915569** | 0.992952673 | 0.002441407 | 60e9632886=OK | **PASS** |
| `text-en-basic` | `hello world` | 512 | mrl | 7/7 | True | 0.999921547 | **0.999894590** | 0.991826602 | 0.002197266 | 6cc950c288=OK | **PASS** |
| `text-en-basic` | `hello world` | 1024 | mrl | 7/7 | True | 1.000237737 | **0.999886117** | 0.991666110 | 0.001953124 | f3d3b1ad2c=OK | **PASS** |
| `text-zh-basic` | `微信多模态嵌入模型` | 64 | mrl | 11/11 | True | 0.999659821 | **0.999965822** | 0.997599509 | 0.002685547 | 21212d09eb=OK | **PASS** |
| `text-zh-basic` | `微信多模态嵌入模型` | 128 | mrl | 11/11 | True | 1.000418802 | **0.999950163** | 0.996656467 | 0.002441406 | 0fc11a315d=OK | **PASS** |
| `text-zh-basic` | `微信多模态嵌入模型` | 256 | mrl | 11/11 | True | 0.999775612 | **0.999923998** | 0.994966697 | 0.002555847 | 60e9632886=OK | **PASS** |
| `text-zh-basic` | `微信多模态嵌入模型` | 512 | mrl | 11/11 | True | 1.000087743 | **0.999917077** | 0.993993165 | 0.002094269 | 6cc950c288=OK | **PASS** |
| `text-zh-basic` | `微信多模态嵌入模型` | 1024 | mrl | 11/11 | True | 1.000032057 | **0.999909317** | 0.993208837 | 0.001621246 | f3d3b1ad2c=OK | **PASS** |
| `text-mixed-short` | `GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。` | 64 | mrl | 24/24 | True | 0.999763797 | **0.999947450** | 0.994886529 | 0.003906250 | 21212d09eb=OK | **PASS** |
| `text-mixed-short` | `GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。` | 128 | mrl | 24/24 | True | 1.000048988 | **0.999923369** | 0.991840059 | 0.002685547 | 0fc11a315d=OK | **PASS** |
| `text-mixed-short` | `GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。` | 256 | mrl | 24/24 | True | 0.999902128 | **0.999900693** | 0.990019480 | 0.002929688 | 60e9632886=OK | **PASS** |
| `text-mixed-short` | `GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。` | 512 | mrl | 24/24 | True | 1.000080059 | **0.999891535** | 0.989250903 | 0.001953125 | 6cc950c288=OK | **PASS** |
| `text-mixed-short` | `GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。` | 1024 | mrl | 24/24 | True | 1.000176903 | **0.999883839** | 0.988473867 | 0.001525879 | f3d3b1ad2c=OK | **PASS** |

- 冷启动向量汇总：15/15 通过，同源余弦最小 0.999883839，官方高精度余弦最小（对照）0.988473867。
- 热缓存重启：ready_ms=5631.9，缓存命中/动作=hit/load，冷热输出最大绝对差=0.000000000，manifest 不变=True，index 不变=True，热向量 15/15 通过，同源余弦最小 0.999883839；结果 **PASS**（日志 [cold.log](t53b3-mlx-cross-backend-fidelity.wemm-affine-uniform-5bit-g64.cold.log) / [warm.log](t53b3-mlx-cross-backend-fidelity.wemm-affine-uniform-5bit-g64.warm.log)）。

#### wemm-affine-uniform-6bit-g64

- **输入**：只读源 `/Volumes/外挂/cache/wemm-mlx-affine/uniform-6bit-g64`；uniform MLX affine 6-bit group_size=64 on all 187 WeMM text-trunk quantizable modules
- **配置量化/覆盖**：`{"group_size":64,"bits":6,"mode":"affine"}`；源清单期望 source_dtype=`mlx-affine-6bit-g64`；独立推导 source_dtype=`mlx-affine-6bit-g64`、format=`mlx-affine`、量化模块=187、高精度模块=0、schemes={"6bit-g64": 187}
- **配置/权重/分词器 SHA-256**：config.json=`523afdef1d5976df`, config_sentence_transformers.json=`e6b3f196dca5c86a`, model.safetensors=`de30509f319ff543`, tokenizer.json=`40e444c744512f42`
- **同源参考**：`/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t53b3-mlx-cross-backend-fidelity/tools/t27_reference/references/WeMM-Embedding-Omni-0.9B/mlx_affine_cases.json`（SHA-256 `6b66c34f51b8f72a`，same-source-cpu-fp32-dequantized-pytorch；门限≥0.995；3 条输入 × [64, 128, 256, 512, 1024] 维）；官方高精度余弦仅对照记录。

| 预期/实际项 | 预期 | 实际 | 结果 |
| --- | --- | --- | --- |
| source_dtype | `mlx-affine-6bit-g64` | `mlx-affine-6bit-g64` | PASS |
| requested_quant | `original` | `original` | PASS |
| profile | `ane-fp16+cpu-fp32` | `ane-fp16+cpu-fp32` | PASS |
| effective_profile | `ane-fp16+cpu-fp32` | `ane-fp16+cpu-fp32` | PASS |
| weight_conversion | `mlx-affine-dequant-to-cpu-fp32-then-ane-fp16` | `mlx-affine-dequant-to-cpu-fp32-then-ane-fp16` | PASS |
| output_dimensions / mrl_dimensions | `1024 / [64, 128, 256, 512, 1024]` | `1024 / [64, 128, 256, 512, 1024]` | PASS |
| normalization / pooling | `bf16_prefix / last` | `bf16_prefix / last` | PASS |
| weight_source_sha256 | `658c0db9c4f5d9e82598ce0563b3eebf5a6955dba7264d96f3099657b3b5272a` | `658c0db9c4f5d9e82598ce0563b3eebf5a6955dba7264d96f3099657b3b5272a` | PASS |
| index_signature_preimage | `GhostAneEmbed\|index-signature-v1\|model=wemm-embedding-omni-0.9b\|dimensions=1024\|normalization=bf16_prefix\|weight_source_sha256=658c0db9c4f5d9e82598ce0563b3eebf5a6955dba7264d96f3099657b3b5272a\|profile=ane-fp16+cpu-fp32\|compute_units=privateANE+CPU\|source_dtype=mlx-affine-6bit-g64` | `GhostAneEmbed\|index-signature-v1\|model=wemm-embedding-omni-0.9b\|dimensions=1024\|normalization=bf16_prefix\|weight_source_sha256=658c0db9c4f5d9e82598ce0563b3eebf5a6955dba7264d96f3099657b3b5272a\|profile=ane-fp16+cpu-fp32\|compute_units=privateANE+CPU\|source_dtype=mlx-affine-6bit-g64` | PASS |
| IndexSignature d=64 | `f7cbf09b305e5e9360ac8354e82c0abd11342b2e4b7c8aad7e48cf74ec8a4b63` | `f7cbf09b305e5e9360ac8354e82c0abd11342b2e4b7c8aad7e48cf74ec8a4b63` | PASS |
| IndexSignature d=128 | `4113fddb66e3e9447a212deb6cc0606f9463882dcd7b025e694650843f551a06` | `4113fddb66e3e9447a212deb6cc0606f9463882dcd7b025e694650843f551a06` | PASS |
| IndexSignature d=256 | `2d309250c61a285fe4d912963478e79c46aea7cb52398f63d07f81d37c248897` | `2d309250c61a285fe4d912963478e79c46aea7cb52398f63d07f81d37c248897` | PASS |
| IndexSignature d=512 | `3a9c284980767825add5059d245c5131e834c6ac8a1a39a2fc36f88e5015f1ff` | `3a9c284980767825add5059d245c5131e834c6ac8a1a39a2fc36f88e5015f1ff` | PASS |
| IndexSignature d=1024 | `76227f71813826a7d9eb63a9bbf0773adc1d01cde7a04e0b378a3adba548782e` | `76227f71813826a7d9eb63a9bbf0773adc1d01cde7a04e0b378a3adba548782e` | PASS |
| 冷启动日志（prepared/kernels/device/quant） | cache_hit=false status=miss_prepared kernels=96 layers=24(gdn=18 full_attention=6) device=ane+cpu formal_ane_success=true；source_dtype/profile/weight_conversion 一致 | cache_hit=false status=miss_prepared kernels=96 layers=24 lines=96 device=ane+cpu formal=true quant_errors=[] | PASS |
| manifest/index/kernel blob 审计 | 全部一致，index 路径由 identity 公式独立重算 | manifest=True、index=True、kernel blob=True、metadata=True | PASS |

**逐项向量参考对照（冷启动，输入/预期/实际）**

| case | 输入 | 维度 | 类型 | token 预期/实际 | 有限 | L2 范数 | 同源 CPU FP32 余弦（≥0.995） | 官方高精度余弦（对照） | 最大绝对差 vs 同源 | IndexSignature 预期=实际 | 结果 |
| --- | --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| `text-en-basic` | `hello world` | 64 | mrl | 7/7 | True | 1.000393282 | **0.999952910** | 0.998945664 | 0.002990723 | f7cbf09b30=OK | **PASS** |
| `text-en-basic` | `hello world` | 128 | mrl | 7/7 | True | 1.000205234 | **0.999944118** | 0.998664988 | 0.002929688 | 4113fddb66=OK | **PASS** |
| `text-en-basic` | `hello world` | 256 | mrl | 7/7 | True | 1.000213306 | **0.999910412** | 0.998511406 | 0.002685547 | 2d309250c6=OK | **PASS** |
| `text-en-basic` | `hello world` | 512 | mrl | 7/7 | True | 0.999943355 | **0.999889560** | 0.998246471 | 0.002197266 | 3a9c284980=OK | **PASS** |
| `text-en-basic` | `hello world` | 1024 | mrl | 7/7 | True | 1.000008332 | **0.999877971** | 0.998114854 | 0.001708984 | 76227f7181=OK | **PASS** |
| `text-zh-basic` | `微信多模态嵌入模型` | 64 | mrl | 11/11 | True | 0.999677896 | **0.999960508** | 0.999272565 | 0.002441406 | f7cbf09b30=OK | **PASS** |
| `text-zh-basic` | `微信多模态嵌入模型` | 128 | mrl | 11/11 | True | 1.000046299 | **0.999942985** | 0.999057814 | 0.002929688 | 4113fddb66=OK | **PASS** |
| `text-zh-basic` | `微信多模态嵌入模型` | 256 | mrl | 11/11 | True | 0.999960215 | **0.999927088** | 0.998637125 | 0.002441406 | 2d309250c6=OK | **PASS** |
| `text-zh-basic` | `微信多模态嵌入模型` | 512 | mrl | 11/11 | True | 1.000021698 | **0.999915807** | 0.998375960 | 0.002441406 | 3a9c284980=OK | **PASS** |
| `text-zh-basic` | `微信多模态嵌入模型` | 1024 | mrl | 11/11 | True | 1.000104742 | **0.999910238** | 0.998262060 | 0.001464844 | 76227f7181=OK | **PASS** |
| `text-mixed-short` | `GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。` | 64 | mrl | 24/24 | True | 1.000038981 | **0.999927946** | 0.999100929 | 0.004356384 | f7cbf09b30=OK | **PASS** |
| `text-mixed-short` | `GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。` | 128 | mrl | 24/24 | True | 1.000486514 | **0.999898147** | 0.998602441 | 0.003639221 | 4113fddb66=OK | **PASS** |
| `text-mixed-short` | `GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。` | 256 | mrl | 24/24 | True | 0.999853727 | **0.999860581** | 0.998069275 | 0.002975464 | 2d309250c6=OK | **PASS** |
| `text-mixed-short` | `GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。` | 512 | mrl | 24/24 | True | 0.999797715 | **0.999854935** | 0.997902869 | 0.002460480 | 3a9c284980=OK | **PASS** |
| `text-mixed-short` | `GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。` | 1024 | mrl | 24/24 | True | 1.000109132 | **0.999854862** | 0.997783406 | 0.001880646 | 76227f7181=OK | **PASS** |

- 冷启动向量汇总：15/15 通过，同源余弦最小 0.999854862，官方高精度余弦最小（对照）0.997783406。
- 热缓存重启：ready_ms=5281.2，缓存命中/动作=hit/load，冷热输出最大绝对差=0.000000000，manifest 不变=True，index 不变=True，热向量 15/15 通过，同源余弦最小 0.999854862；结果 **PASS**（日志 [cold.log](t53b3-mlx-cross-backend-fidelity.wemm-affine-uniform-6bit-g64.cold.log) / [warm.log](t53b3-mlx-cross-backend-fidelity.wemm-affine-uniform-6bit-g64.warm.log)）。

#### wemm-affine-uniform-8bit-g64

- **输入**：只读源 `/Volumes/外挂/cache/wemm-mlx-affine/uniform-8bit-g64`；uniform MLX affine 8-bit group_size=64 on all 187 WeMM text-trunk quantizable modules
- **配置量化/覆盖**：`{"group_size":64,"bits":8,"mode":"affine"}`；源清单期望 source_dtype=`mlx-affine-8bit-g64`；独立推导 source_dtype=`mlx-affine-8bit-g64`、format=`mlx-affine`、量化模块=187、高精度模块=0、schemes={"8bit-g64": 187}
- **配置/权重/分词器 SHA-256**：config.json=`b18dd0f674025a9d`, config_sentence_transformers.json=`e6b3f196dca5c86a`, model.safetensors=`ff866d036b0f6c17`, tokenizer.json=`40e444c744512f42`
- **同源参考**：`/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t53b3-mlx-cross-backend-fidelity/tools/t27_reference/references/WeMM-Embedding-Omni-0.9B/mlx_affine_cases.json`（SHA-256 `6b66c34f51b8f72a`，same-source-cpu-fp32-dequantized-pytorch；门限≥0.995；3 条输入 × [64, 128, 256, 512, 1024] 维）；官方高精度余弦仅对照记录。

| 预期/实际项 | 预期 | 实际 | 结果 |
| --- | --- | --- | --- |
| source_dtype | `mlx-affine-8bit-g64` | `mlx-affine-8bit-g64` | PASS |
| requested_quant | `original` | `original` | PASS |
| profile | `ane-fp16+cpu-fp32` | `ane-fp16+cpu-fp32` | PASS |
| effective_profile | `ane-fp16+cpu-fp32` | `ane-fp16+cpu-fp32` | PASS |
| weight_conversion | `mlx-affine-dequant-to-cpu-fp32-then-ane-fp16` | `mlx-affine-dequant-to-cpu-fp32-then-ane-fp16` | PASS |
| output_dimensions / mrl_dimensions | `1024 / [64, 128, 256, 512, 1024]` | `1024 / [64, 128, 256, 512, 1024]` | PASS |
| normalization / pooling | `bf16_prefix / last` | `bf16_prefix / last` | PASS |
| weight_source_sha256 | `d27012cf580df095477541b4f799dd34b9a343bc52885194273980b626af64cb` | `d27012cf580df095477541b4f799dd34b9a343bc52885194273980b626af64cb` | PASS |
| index_signature_preimage | `GhostAneEmbed\|index-signature-v1\|model=wemm-embedding-omni-0.9b\|dimensions=1024\|normalization=bf16_prefix\|weight_source_sha256=d27012cf580df095477541b4f799dd34b9a343bc52885194273980b626af64cb\|profile=ane-fp16+cpu-fp32\|compute_units=privateANE+CPU\|source_dtype=mlx-affine-8bit-g64` | `GhostAneEmbed\|index-signature-v1\|model=wemm-embedding-omni-0.9b\|dimensions=1024\|normalization=bf16_prefix\|weight_source_sha256=d27012cf580df095477541b4f799dd34b9a343bc52885194273980b626af64cb\|profile=ane-fp16+cpu-fp32\|compute_units=privateANE+CPU\|source_dtype=mlx-affine-8bit-g64` | PASS |
| IndexSignature d=64 | `69d53286c8aa4f7f3f5130923766fe5a952f7a4009c35123499df9b5e494ad8d` | `69d53286c8aa4f7f3f5130923766fe5a952f7a4009c35123499df9b5e494ad8d` | PASS |
| IndexSignature d=128 | `756a1b78be208be1449f50785317dc64cc5c749b30d03ff8d3d2c14b2b4378a5` | `756a1b78be208be1449f50785317dc64cc5c749b30d03ff8d3d2c14b2b4378a5` | PASS |
| IndexSignature d=256 | `52409b53be0c40f5b9883ae0d4f8479133bb59e5ecfb86c19f0c87177bc785f7` | `52409b53be0c40f5b9883ae0d4f8479133bb59e5ecfb86c19f0c87177bc785f7` | PASS |
| IndexSignature d=512 | `939329fc6af39b146918ca0fda99df29b079b93b1a5e4afbe5b3da01f11f8319` | `939329fc6af39b146918ca0fda99df29b079b93b1a5e4afbe5b3da01f11f8319` | PASS |
| IndexSignature d=1024 | `38f150b39784a16aeff0896b401ffd5357c9f89d65a7258492a8f915397818f3` | `38f150b39784a16aeff0896b401ffd5357c9f89d65a7258492a8f915397818f3` | PASS |
| 冷启动日志（prepared/kernels/device/quant） | cache_hit=false status=miss_prepared kernels=96 layers=24(gdn=18 full_attention=6) device=ane+cpu formal_ane_success=true；source_dtype/profile/weight_conversion 一致 | cache_hit=false status=miss_prepared kernels=96 layers=24 lines=96 device=ane+cpu formal=true quant_errors=[] | PASS |
| manifest/index/kernel blob 审计 | 全部一致，index 路径由 identity 公式独立重算 | manifest=True、index=True、kernel blob=True、metadata=True | PASS |

**逐项向量参考对照（冷启动，输入/预期/实际）**

| case | 输入 | 维度 | 类型 | token 预期/实际 | 有限 | L2 范数 | 同源 CPU FP32 余弦（≥0.995） | 官方高精度余弦（对照） | 最大绝对差 vs 同源 | IndexSignature 预期=实际 | 结果 |
| --- | --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| `text-en-basic` | `hello world` | 64 | mrl | 7/7 | True | 1.000057203 | **0.999936426** | 0.999922377 | 0.002929688 | 69d53286c8=OK | **PASS** |
| `text-en-basic` | `hello world` | 128 | mrl | 7/7 | True | 1.000114779 | **0.999926259** | 0.999893359 | 0.002929688 | 756a1b78be=OK | **PASS** |
| `text-en-basic` | `hello world` | 256 | mrl | 7/7 | True | 1.000424994 | **0.999908498** | 0.999858711 | 0.002319336 | 52409b53be=OK | **PASS** |
| `text-en-basic` | `hello world` | 512 | mrl | 7/7 | True | 1.000275904 | **0.999896358** | 0.999826003 | 0.001953125 | 939329fc6a=OK | **PASS** |
| `text-en-basic` | `hello world` | 1024 | mrl | 7/7 | True | 1.000029500 | **0.999882119** | 0.999809310 | 0.001953125 | 38f150b397=OK | **PASS** |
| `text-zh-basic` | `微信多模态嵌入模型` | 64 | mrl | 11/11 | True | 1.000350658 | **0.999962453** | 0.999940159 | 0.003906250 | 69d53286c8=OK | **PASS** |
| `text-zh-basic` | `微信多模态嵌入模型` | 128 | mrl | 11/11 | True | 1.000190298 | **0.999954461** | 0.999911099 | 0.002441406 | 756a1b78be=OK | **PASS** |
| `text-zh-basic` | `微信多模态嵌入模型` | 256 | mrl | 11/11 | True | 1.000141563 | **0.999932952** | 0.999858992 | 0.002639771 | 52409b53be=OK | **PASS** |
| `text-zh-basic` | `微信多模态嵌入模型` | 512 | mrl | 11/11 | True | 1.000007408 | **0.999921577** | 0.999824851 | 0.002136230 | 939329fc6a=OK | **PASS** |
| `text-zh-basic` | `微信多模态嵌入模型` | 1024 | mrl | 11/11 | True | 1.000060126 | **0.999915636** | 0.999825643 | 0.001655579 | 38f150b397=OK | **PASS** |
| `text-mixed-short` | `GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。` | 64 | mrl | 24/24 | True | 0.999700186 | **0.999914087** | 0.999893211 | 0.004882812 | 69d53286c8=OK | **PASS** |
| `text-mixed-short` | `GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。` | 128 | mrl | 24/24 | True | 1.000547273 | **0.999899884** | 0.999865901 | 0.003662109 | 756a1b78be=OK | **PASS** |
| `text-mixed-short` | `GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。` | 256 | mrl | 24/24 | True | 0.999554372 | **0.999874665** | 0.999816352 | 0.003173828 | 52409b53be=OK | **PASS** |
| `text-mixed-short` | `GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。` | 512 | mrl | 24/24 | True | 0.999806789 | **0.999866628** | 0.999780712 | 0.002441406 | 939329fc6a=OK | **PASS** |
| `text-mixed-short` | `GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。` | 1024 | mrl | 24/24 | True | 1.000112195 | **0.999856686** | 0.999755025 | 0.001953125 | 38f150b397=OK | **PASS** |

- 冷启动向量汇总：15/15 通过，同源余弦最小 0.999856686，官方高精度余弦最小（对照）0.999755025。
- 热缓存重启：ready_ms=5626.3，缓存命中/动作=hit/load，冷热输出最大绝对差=0.000000000，manifest 不变=True，index 不变=True，热向量 15/15 通过，同源余弦最小 0.999856686；结果 **PASS**（日志 [cold.log](t53b3-mlx-cross-backend-fidelity.wemm-affine-uniform-8bit-g64.cold.log) / [warm.log](t53b3-mlx-cross-backend-fidelity.wemm-affine-uniform-8bit-g64.warm.log)）。

#### wemm-mxfp-mixed-overrides

- **输入**：只读源 `/Volumes/外挂/cache/wemm-mlx-mxfp/mixed-overrides`；per-module overrides: default mxfp4 g32; BF16 kept for embed_tokens, layer0 in_proj_a, layer3 v_proj and layer23 o_proj; mxfp8 g32 for layer0 in_proj_qkv/in_proj_b, layer1 gate_proj and layer3 q_proj; affine overrides g32/g64/g128 at 4/8-bit; explicit mxfp4/true overrides
- **配置量化/覆盖**：`{"group_size":32,"bits":4,"mode":"mxfp4"}`；源清单期望 source_dtype=`mlx-mxfp-mixed`；独立推导 source_dtype=`mlx-mxfp-mixed`、format=`mlx-mxfp`、量化模块=183、高精度模块=4、schemes={"4bit-g128": 1, "4bit-g32": 2, "4bit-g64": 1, "8bit-g128": 3, "mxfp4-g32": 172, "mxfp8-g32": 4}
- **高精度保留模块**（4）：`model.language_model.embed_tokens`, `model.language_model.layers.0.linear_attn.in_proj_a`, `model.language_model.layers.3.self_attn.v_proj`, `model.language_model.layers.23.self_attn.o_proj`
- **配置/权重/分词器 SHA-256**：config.json=`e148a169854c3258`, config_sentence_transformers.json=`e6b3f196dca5c86a`, model.safetensors=`4d12918036c9cbb1`, tokenizer.json=`40e444c744512f42`
- **同源参考**：`/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t53b3-mlx-cross-backend-fidelity/tools/t53b1_reference/references/WeMM-Embedding-Omni-0.9B/mlx_mxfp_cases.json`（SHA-256 `ce26b99c894f43fa`，same-source-cpu-fp32-dequantized-pytorch；门限≥0.995；3 条输入 × [64, 128, 256, 512, 1024] 维）；官方高精度余弦仅对照记录。

| 预期/实际项 | 预期 | 实际 | 结果 |
| --- | --- | --- | --- |
| source_dtype | `mlx-mxfp-mixed` | `mlx-mxfp-mixed` | PASS |
| requested_quant | `original` | `original` | PASS |
| profile | `ane-fp16+cpu-fp32` | `ane-fp16+cpu-fp32` | PASS |
| effective_profile | `ane-fp16+cpu-fp32` | `ane-fp16+cpu-fp32` | PASS |
| weight_conversion | `mlx-mxfp-mixed-dequant-to-cpu-fp32-then-ane-fp16` | `mlx-mxfp-mixed-dequant-to-cpu-fp32-then-ane-fp16` | PASS |
| output_dimensions / mrl_dimensions | `1024 / [64, 128, 256, 512, 1024]` | `1024 / [64, 128, 256, 512, 1024]` | PASS |
| normalization / pooling | `bf16_prefix / last` | `bf16_prefix / last` | PASS |
| weight_source_sha256 | `2ff0d6bd8fb380d455f3b2c2d01d9a9ee993eee74f47122b1ee24aa715b3a23a` | `2ff0d6bd8fb380d455f3b2c2d01d9a9ee993eee74f47122b1ee24aa715b3a23a` | PASS |
| index_signature_preimage | `GhostAneEmbed\|index-signature-v1\|model=wemm-embedding-omni-0.9b\|dimensions=1024\|normalization=bf16_prefix\|weight_source_sha256=2ff0d6bd8fb380d455f3b2c2d01d9a9ee993eee74f47122b1ee24aa715b3a23a\|profile=ane-fp16+cpu-fp32\|compute_units=privateANE+CPU\|source_dtype=mlx-mxfp-mixed` | `GhostAneEmbed\|index-signature-v1\|model=wemm-embedding-omni-0.9b\|dimensions=1024\|normalization=bf16_prefix\|weight_source_sha256=2ff0d6bd8fb380d455f3b2c2d01d9a9ee993eee74f47122b1ee24aa715b3a23a\|profile=ane-fp16+cpu-fp32\|compute_units=privateANE+CPU\|source_dtype=mlx-mxfp-mixed` | PASS |
| IndexSignature d=64 | `6f5568ec03ba561470815ec6ec57a326d7b23ec4e34e4c56b43d73b604bc3aa8` | `6f5568ec03ba561470815ec6ec57a326d7b23ec4e34e4c56b43d73b604bc3aa8` | PASS |
| IndexSignature d=128 | `dd1c17ca1dbbf7dcc3ef8b3bbefe523d8719c948d46826d71d1b8afcd252ca5b` | `dd1c17ca1dbbf7dcc3ef8b3bbefe523d8719c948d46826d71d1b8afcd252ca5b` | PASS |
| IndexSignature d=256 | `8062e6f6bdb3c20c24cddc0b17c4e6162946f21f9367414bf2df146cf715070b` | `8062e6f6bdb3c20c24cddc0b17c4e6162946f21f9367414bf2df146cf715070b` | PASS |
| IndexSignature d=512 | `1ec9767f3ce03f4473209c60858faff13a752b86ef965ad6ffd737c5a9fdc8bf` | `1ec9767f3ce03f4473209c60858faff13a752b86ef965ad6ffd737c5a9fdc8bf` | PASS |
| IndexSignature d=1024 | `5b7d7b2f43a657a886bf585dd15ff082818773633e8509093f890d6aef5ae360` | `5b7d7b2f43a657a886bf585dd15ff082818773633e8509093f890d6aef5ae360` | PASS |
| 冷启动日志（prepared/kernels/device/quant） | cache_hit=false status=miss_prepared kernels=96 layers=24(gdn=18 full_attention=6) device=ane+cpu formal_ane_success=true；source_dtype/profile/weight_conversion 一致 | cache_hit=false status=miss_prepared kernels=96 layers=24 lines=96 device=ane+cpu formal=true quant_errors=[] | PASS |
| manifest/index/kernel blob 审计 | 全部一致，index 路径由 identity 公式独立重算 | manifest=True、index=True、kernel blob=True、metadata=True | PASS |

**逐项向量参考对照（冷启动，输入/预期/实际）**

| case | 输入 | 维度 | 类型 | token 预期/实际 | 有限 | L2 范数 | 同源 CPU FP32 余弦（≥0.995） | 官方高精度余弦（对照） | 最大绝对差 vs 同源 | IndexSignature 预期=实际 | 结果 |
| --- | --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| `text-en-basic` | `hello world` | 64 | mrl | 7/7 | True | 1.000089208 | **0.999923829** | 0.984415917 | 0.003906250 | 6f5568ec03=OK | **PASS** |
| `text-en-basic` | `hello world` | 128 | mrl | 7/7 | True | 0.999393545 | **0.999905040** | 0.977226756 | 0.003906250 | dd1c17ca1d=OK | **PASS** |
| `text-en-basic` | `hello world` | 256 | mrl | 7/7 | True | 1.000092131 | **0.999887968** | 0.974614602 | 0.002441406 | 8062e6f6bd=OK | **PASS** |
| `text-en-basic` | `hello world` | 512 | mrl | 7/7 | True | 0.999980107 | **0.999868610** | 0.969682983 | 0.002929688 | 1ec9767f3c=OK | **PASS** |
| `text-en-basic` | `hello world` | 1024 | mrl | 7/7 | True | 0.999767733 | **0.999857313** | 0.967509119 | 0.002929688 | 5b7d7b2f43=OK | **PASS** |
| `text-zh-basic` | `微信多模态嵌入模型` | 64 | mrl | 11/11 | True | 1.000157609 | **0.999965122** | 0.987571006 | 0.002929688 | 6f5568ec03=OK | **PASS** |
| `text-zh-basic` | `微信多模态嵌入模型` | 128 | mrl | 11/11 | True | 0.999776565 | **0.999955522** | 0.984004799 | 0.003906250 | dd1c17ca1d=OK | **PASS** |
| `text-zh-basic` | `微信多模态嵌入模型` | 256 | mrl | 11/11 | True | 1.000239971 | **0.999936193** | 0.977563791 | 0.002441406 | 8062e6f6bd=OK | **PASS** |
| `text-zh-basic` | `微信多模态嵌入模型` | 512 | mrl | 11/11 | True | 0.999759037 | **0.999931558** | 0.975233696 | 0.001953125 | 1ec9767f3c=OK | **PASS** |
| `text-zh-basic` | `微信多模态嵌入模型` | 1024 | mrl | 11/11 | True | 0.999753980 | **0.999925573** | 0.971551877 | 0.001953125 | 5b7d7b2f43=OK | **PASS** |
| `text-mixed-short` | `GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。` | 64 | mrl | 24/24 | True | 0.999589013 | **0.999967400** | 0.981705684 | 0.002929687 | 6f5568ec03=OK | **PASS** |
| `text-mixed-short` | `GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。` | 128 | mrl | 24/24 | True | 1.000125796 | **0.999948425** | 0.974815125 | 0.002441406 | dd1c17ca1d=OK | **PASS** |
| `text-mixed-short` | `GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。` | 256 | mrl | 24/24 | True | 0.999756871 | **0.999926914** | 0.970182561 | 0.002441406 | 8062e6f6bd=OK | **PASS** |
| `text-mixed-short` | `GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。` | 512 | mrl | 24/24 | True | 1.000227095 | **0.999921112** | 0.965285302 | 0.001708984 | 1ec9767f3c=OK | **PASS** |
| `text-mixed-short` | `GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。` | 1024 | mrl | 24/24 | True | 1.000007706 | **0.999908852** | 0.963198490 | 0.001586914 | 5b7d7b2f43=OK | **PASS** |

- 冷启动向量汇总：15/15 通过，同源余弦最小 0.999857313，官方高精度余弦最小（对照）0.963198490。
- 热缓存重启：ready_ms=5287.6，缓存命中/动作=hit/load，冷热输出最大绝对差=0.000000000，manifest 不变=True，index 不变=True，热向量 15/15 通过，同源余弦最小 0.999857313；结果 **PASS**（日志 [cold.log](t53b3-mlx-cross-backend-fidelity.wemm-mxfp-mixed-overrides.cold.log) / [warm.log](t53b3-mlx-cross-backend-fidelity.wemm-mxfp-mixed-overrides.warm.log)）。
- 外部 ANE 硬件跟踪（IOKit H1xANELoadBalancer，pid=81468 归属=True）：30 次真实 HTTP 全部 200=True；延迟 p50=45.0114 ms、p95=77.9505 ms、max=77.9539 ms；快照 [ioreg-during](t53b3-mlx-cross-backend-fidelity.wemm-mxfp-mixed-overrides.ane-ioreg-during.txt)。

#### wemm-mxfp-uniform-mxfp4-g32

- **输入**：只读源 `/Volumes/外挂/cache/wemm-mlx-mxfp/uniform-mxfp4-g32`；uniform MLX MXFP4 (OCP E2M1 elements, group_size=32, UE8M0 shared scales, no biases) on all 187 WeMM text-trunk quantizable modules
- **配置量化/覆盖**：`{"group_size":32,"bits":4,"mode":"mxfp4"}`；源清单期望 source_dtype=`mlx-mxfp4-g32`；独立推导 source_dtype=`mlx-mxfp4-g32`、format=`mlx-mxfp`、量化模块=187、高精度模块=0、schemes={"mxfp4-g32": 187}
- **配置/权重/分词器 SHA-256**：config.json=`f7e9c46eceb50c55`, config_sentence_transformers.json=`e6b3f196dca5c86a`, model.safetensors=`7f0a6545530e3768`, tokenizer.json=`40e444c744512f42`
- **同源参考**：`/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t53b3-mlx-cross-backend-fidelity/tools/t53b1_reference/references/WeMM-Embedding-Omni-0.9B/mlx_mxfp_cases.json`（SHA-256 `ce26b99c894f43fa`，same-source-cpu-fp32-dequantized-pytorch；门限≥0.995；3 条输入 × [64, 128, 256, 512, 1024] 维）；官方高精度余弦仅对照记录。

| 预期/实际项 | 预期 | 实际 | 结果 |
| --- | --- | --- | --- |
| source_dtype | `mlx-mxfp4-g32` | `mlx-mxfp4-g32` | PASS |
| requested_quant | `original` | `original` | PASS |
| profile | `ane-fp16+cpu-fp32` | `ane-fp16+cpu-fp32` | PASS |
| effective_profile | `ane-fp16+cpu-fp32` | `ane-fp16+cpu-fp32` | PASS |
| weight_conversion | `mlx-mxfp4-g32-dequant-to-cpu-fp32-then-ane-fp16` | `mlx-mxfp4-g32-dequant-to-cpu-fp32-then-ane-fp16` | PASS |
| output_dimensions / mrl_dimensions | `1024 / [64, 128, 256, 512, 1024]` | `1024 / [64, 128, 256, 512, 1024]` | PASS |
| normalization / pooling | `bf16_prefix / last` | `bf16_prefix / last` | PASS |
| weight_source_sha256 | `e00ebb0b995583ebcb97c723e80c68e14b1988593c4f4c947c465cb3dc3da9e6` | `e00ebb0b995583ebcb97c723e80c68e14b1988593c4f4c947c465cb3dc3da9e6` | PASS |
| index_signature_preimage | `GhostAneEmbed\|index-signature-v1\|model=wemm-embedding-omni-0.9b\|dimensions=1024\|normalization=bf16_prefix\|weight_source_sha256=e00ebb0b995583ebcb97c723e80c68e14b1988593c4f4c947c465cb3dc3da9e6\|profile=ane-fp16+cpu-fp32\|compute_units=privateANE+CPU\|source_dtype=mlx-mxfp4-g32` | `GhostAneEmbed\|index-signature-v1\|model=wemm-embedding-omni-0.9b\|dimensions=1024\|normalization=bf16_prefix\|weight_source_sha256=e00ebb0b995583ebcb97c723e80c68e14b1988593c4f4c947c465cb3dc3da9e6\|profile=ane-fp16+cpu-fp32\|compute_units=privateANE+CPU\|source_dtype=mlx-mxfp4-g32` | PASS |
| IndexSignature d=64 | `e726087fddbbbd69e56ee1de3aa2fb05929ff9d0d84fb683f8c3f9b0e2a6f61b` | `e726087fddbbbd69e56ee1de3aa2fb05929ff9d0d84fb683f8c3f9b0e2a6f61b` | PASS |
| IndexSignature d=128 | `ecc6a900a3badcb24d0665a8bb1e9c80019c99344734de2231abdb6fa242092b` | `ecc6a900a3badcb24d0665a8bb1e9c80019c99344734de2231abdb6fa242092b` | PASS |
| IndexSignature d=256 | `d42115427c2161c32abab8dc3baec519691f4f58a81320535db3d0fe1a3368f4` | `d42115427c2161c32abab8dc3baec519691f4f58a81320535db3d0fe1a3368f4` | PASS |
| IndexSignature d=512 | `dc1f5dcb3c43192ea4b6394722009c98c18ef192f51c5312daa8c4ca22abe10e` | `dc1f5dcb3c43192ea4b6394722009c98c18ef192f51c5312daa8c4ca22abe10e` | PASS |
| IndexSignature d=1024 | `39c59f66666cf30e80a1f8f6c2730c8e03bdb2cf0c0a26efb6f4e55de6fe1d91` | `39c59f66666cf30e80a1f8f6c2730c8e03bdb2cf0c0a26efb6f4e55de6fe1d91` | PASS |
| 冷启动日志（prepared/kernels/device/quant） | cache_hit=false status=miss_prepared kernels=96 layers=24(gdn=18 full_attention=6) device=ane+cpu formal_ane_success=true；source_dtype/profile/weight_conversion 一致 | cache_hit=false status=miss_prepared kernels=96 layers=24 lines=96 device=ane+cpu formal=true quant_errors=[] | PASS |
| manifest/index/kernel blob 审计 | 全部一致，index 路径由 identity 公式独立重算 | manifest=True、index=True、kernel blob=True、metadata=True | PASS |

**逐项向量参考对照（冷启动，输入/预期/实际）**

| case | 输入 | 维度 | 类型 | token 预期/实际 | 有限 | L2 范数 | 同源 CPU FP32 余弦（≥0.995） | 官方高精度余弦（对照） | 最大绝对差 vs 同源 | IndexSignature 预期=实际 | 结果 |
| --- | --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| `text-en-basic` | `hello world` | 64 | mrl | 7/7 | True | 0.999297755 | **0.999969350** | 0.972910999 | 0.002929687 | e726087fdd=OK | **PASS** |
| `text-en-basic` | `hello world` | 128 | mrl | 7/7 | True | 0.999952295 | **0.999938925** | 0.963980686 | 0.002441407 | ecc6a900a3=OK | **PASS** |
| `text-en-basic` | `hello world` | 256 | mrl | 7/7 | True | 0.999976718 | **0.999924922** | 0.957594131 | 0.002014160 | d42115427c=OK | **PASS** |
| `text-en-basic` | `hello world` | 512 | mrl | 7/7 | True | 0.999846008 | **0.999916206** | 0.953028456 | 0.001953126 | dc1f5dcb3c=OK | **PASS** |
| `text-en-basic` | `hello world` | 1024 | mrl | 7/7 | True | 1.000044724 | **0.999916064** | 0.948078384 | 0.001464844 | 39c59f6666=OK | **PASS** |
| `text-zh-basic` | `微信多模态嵌入模型` | 64 | mrl | 11/11 | True | 1.000132452 | **0.999973201** | 0.985143777 | 0.001953125 | e726087fdd=OK | **PASS** |
| `text-zh-basic` | `微信多模态嵌入模型` | 128 | mrl | 11/11 | True | 0.999640508 | **0.999964845** | 0.982544652 | 0.001953125 | ecc6a900a3=OK | **PASS** |
| `text-zh-basic` | `微信多模态嵌入模型` | 256 | mrl | 11/11 | True | 0.999774140 | **0.999951858** | 0.974996814 | 0.001953125 | d42115427c=OK | **PASS** |
| `text-zh-basic` | `微信多模态嵌入模型` | 512 | mrl | 11/11 | True | 1.000087999 | **0.999941801** | 0.969731072 | 0.001953125 | dc1f5dcb3c=OK | **PASS** |
| `text-zh-basic` | `微信多模态嵌入模型` | 1024 | mrl | 11/11 | True | 0.999772952 | **0.999933229** | 0.965049318 | 0.001953126 | 39c59f6666=OK | **PASS** |
| `text-mixed-short` | `GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。` | 64 | mrl | 24/24 | True | 1.000307333 | **0.999939905** | 0.974019967 | 0.003074646 | e726087fdd=OK | **PASS** |
| `text-mixed-short` | `GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。` | 128 | mrl | 24/24 | True | 0.999961022 | **0.999917652** | 0.970077661 | 0.002929688 | ecc6a900a3=OK | **PASS** |
| `text-mixed-short` | `GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。` | 256 | mrl | 24/24 | True | 1.000350686 | **0.999912589** | 0.964040698 | 0.002441406 | d42115427c=OK | **PASS** |
| `text-mixed-short` | `GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。` | 512 | mrl | 24/24 | True | 1.000300236 | **0.999904325** | 0.958690738 | 0.002197266 | dc1f5dcb3c=OK | **PASS** |
| `text-mixed-short` | `GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。` | 1024 | mrl | 24/24 | True | 0.999907190 | **0.999900404** | 0.955884980 | 0.001953124 | 39c59f6666=OK | **PASS** |

- 冷启动向量汇总：15/15 通过，同源余弦最小 0.999900404，官方高精度余弦最小（对照）0.948078384。
- 热缓存重启：ready_ms=5590.0，缓存命中/动作=hit/load，冷热输出最大绝对差=0.000000000，manifest 不变=True，index 不变=True，热向量 15/15 通过，同源余弦最小 0.999900404；结果 **PASS**（日志 [cold.log](t53b3-mlx-cross-backend-fidelity.wemm-mxfp-uniform-mxfp4-g32.cold.log) / [warm.log](t53b3-mlx-cross-backend-fidelity.wemm-mxfp-uniform-mxfp4-g32.warm.log)）。

#### wemm-mxfp-uniform-mxfp8-g32

- **输入**：只读源 `/Volumes/外挂/cache/wemm-mlx-mxfp/uniform-mxfp8-g32`；uniform MLX MXFP8 (OCP E4M3FN elements, group_size=32, UE8M0 shared scales, no biases) on all 187 WeMM text-trunk quantizable modules
- **配置量化/覆盖**：`{"group_size":32,"bits":8,"mode":"mxfp8"}`；源清单期望 source_dtype=`mlx-mxfp8-g32`；独立推导 source_dtype=`mlx-mxfp8-g32`、format=`mlx-mxfp`、量化模块=187、高精度模块=0、schemes={"mxfp8-g32": 187}
- **配置/权重/分词器 SHA-256**：config.json=`cf19b9732266be89`, config_sentence_transformers.json=`e6b3f196dca5c86a`, model.safetensors=`2f1441f2dca8ebcf`, tokenizer.json=`40e444c744512f42`
- **同源参考**：`/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t53b3-mlx-cross-backend-fidelity/tools/t53b1_reference/references/WeMM-Embedding-Omni-0.9B/mlx_mxfp_cases.json`（SHA-256 `ce26b99c894f43fa`，same-source-cpu-fp32-dequantized-pytorch；门限≥0.995；3 条输入 × [64, 128, 256, 512, 1024] 维）；官方高精度余弦仅对照记录。

| 预期/实际项 | 预期 | 实际 | 结果 |
| --- | --- | --- | --- |
| source_dtype | `mlx-mxfp8-g32` | `mlx-mxfp8-g32` | PASS |
| requested_quant | `original` | `original` | PASS |
| profile | `ane-fp16+cpu-fp32` | `ane-fp16+cpu-fp32` | PASS |
| effective_profile | `ane-fp16+cpu-fp32` | `ane-fp16+cpu-fp32` | PASS |
| weight_conversion | `mlx-mxfp8-g32-dequant-to-cpu-fp32-then-ane-fp16` | `mlx-mxfp8-g32-dequant-to-cpu-fp32-then-ane-fp16` | PASS |
| output_dimensions / mrl_dimensions | `1024 / [64, 128, 256, 512, 1024]` | `1024 / [64, 128, 256, 512, 1024]` | PASS |
| normalization / pooling | `bf16_prefix / last` | `bf16_prefix / last` | PASS |
| weight_source_sha256 | `b6ba04aa1bb6886793f1b5b4d14bcb9eddb95759635a3947057189c1cbad1ecd` | `b6ba04aa1bb6886793f1b5b4d14bcb9eddb95759635a3947057189c1cbad1ecd` | PASS |
| index_signature_preimage | `GhostAneEmbed\|index-signature-v1\|model=wemm-embedding-omni-0.9b\|dimensions=1024\|normalization=bf16_prefix\|weight_source_sha256=b6ba04aa1bb6886793f1b5b4d14bcb9eddb95759635a3947057189c1cbad1ecd\|profile=ane-fp16+cpu-fp32\|compute_units=privateANE+CPU\|source_dtype=mlx-mxfp8-g32` | `GhostAneEmbed\|index-signature-v1\|model=wemm-embedding-omni-0.9b\|dimensions=1024\|normalization=bf16_prefix\|weight_source_sha256=b6ba04aa1bb6886793f1b5b4d14bcb9eddb95759635a3947057189c1cbad1ecd\|profile=ane-fp16+cpu-fp32\|compute_units=privateANE+CPU\|source_dtype=mlx-mxfp8-g32` | PASS |
| IndexSignature d=64 | `40ad241f19fdb7ffa1070267980e0e00e997b5ea84f57741138f343a56e234be` | `40ad241f19fdb7ffa1070267980e0e00e997b5ea84f57741138f343a56e234be` | PASS |
| IndexSignature d=128 | `bd0b8cf837b92fdf1398931c69cf34de8656848524a1909eeca633c601eeedac` | `bd0b8cf837b92fdf1398931c69cf34de8656848524a1909eeca633c601eeedac` | PASS |
| IndexSignature d=256 | `6c5785672660bfe5dea4f8b697b8d1bc9777818f42fad915e5150ab0031a632c` | `6c5785672660bfe5dea4f8b697b8d1bc9777818f42fad915e5150ab0031a632c` | PASS |
| IndexSignature d=512 | `904ebc3231c26942c3631f7e48e0d211e04239ea105fc549493831fd20d7eb55` | `904ebc3231c26942c3631f7e48e0d211e04239ea105fc549493831fd20d7eb55` | PASS |
| IndexSignature d=1024 | `13f24c1166cda9c03ca4e4e3396c6fe407719d48b1c0d64145c18831605585ef` | `13f24c1166cda9c03ca4e4e3396c6fe407719d48b1c0d64145c18831605585ef` | PASS |
| 冷启动日志（prepared/kernels/device/quant） | cache_hit=false status=miss_prepared kernels=96 layers=24(gdn=18 full_attention=6) device=ane+cpu formal_ane_success=true；source_dtype/profile/weight_conversion 一致 | cache_hit=false status=miss_prepared kernels=96 layers=24 lines=96 device=ane+cpu formal=true quant_errors=[] | PASS |
| manifest/index/kernel blob 审计 | 全部一致，index 路径由 identity 公式独立重算 | manifest=True、index=True、kernel blob=True、metadata=True | PASS |

**逐项向量参考对照（冷启动，输入/预期/实际）**

| case | 输入 | 维度 | 类型 | token 预期/实际 | 有限 | L2 范数 | 同源 CPU FP32 余弦（≥0.995） | 官方高精度余弦（对照） | 最大绝对差 vs 同源 | IndexSignature 预期=实际 | 结果 |
| --- | --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| `text-en-basic` | `hello world` | 64 | mrl | 7/7 | True | 1.000125986 | **0.999954932** | 0.999021670 | 0.002929688 | 40ad241f19=OK | **PASS** |
| `text-en-basic` | `hello world` | 128 | mrl | 7/7 | True | 1.000413583 | **0.999935505** | 0.998644026 | 0.002929688 | bd0b8cf837=OK | **PASS** |
| `text-en-basic` | `hello world` | 256 | mrl | 7/7 | True | 1.000214915 | **0.999903533** | 0.998256409 | 0.002929688 | 6c57856726=OK | **PASS** |
| `text-en-basic` | `hello world` | 512 | mrl | 7/7 | True | 1.000031444 | **0.999890662** | 0.997985365 | 0.001953125 | 904ebc3231=OK | **PASS** |
| `text-en-basic` | `hello world` | 1024 | mrl | 7/7 | True | 1.000330771 | **0.999879348** | 0.997888343 | 0.001708984 | 13f24c1166=OK | **PASS** |
| `text-zh-basic` | `微信多模态嵌入模型` | 64 | mrl | 11/11 | True | 0.999604746 | **0.999958049** | 0.999343479 | 0.002929687 | 40ad241f19=OK | **PASS** |
| `text-zh-basic` | `微信多模态嵌入模型` | 128 | mrl | 11/11 | True | 1.000094733 | **0.999941175** | 0.999076835 | 0.002441407 | bd0b8cf837=OK | **PASS** |
| `text-zh-basic` | `微信多模态嵌入模型` | 256 | mrl | 11/11 | True | 0.999405660 | **0.999915521** | 0.998648188 | 0.002136230 | 6c57856726=OK | **PASS** |
| `text-zh-basic` | `微信多模态嵌入模型` | 512 | mrl | 11/11 | True | 1.000241742 | **0.999914191** | 0.998421906 | 0.001953125 | 904ebc3231=OK | **PASS** |
| `text-zh-basic` | `微信多模态嵌入模型` | 1024 | mrl | 11/11 | True | 1.000141975 | **0.999902493** | 0.998278453 | 0.001953125 | 13f24c1166=OK | **PASS** |
| `text-mixed-short` | `GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。` | 64 | mrl | 24/24 | True | 1.000268066 | **0.999936629** | 0.998021797 | 0.004028320 | 40ad241f19=OK | **PASS** |
| `text-mixed-short` | `GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。` | 128 | mrl | 24/24 | True | 0.999400668 | **0.999921010** | 0.997686768 | 0.003295898 | bd0b8cf837=OK | **PASS** |
| `text-mixed-short` | `GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。` | 256 | mrl | 24/24 | True | 1.000281819 | **0.999913130** | 0.997513281 | 0.002807617 | 6c57856726=OK | **PASS** |
| `text-mixed-short` | `GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。` | 512 | mrl | 24/24 | True | 1.000110383 | **0.999905283** | 0.997169471 | 0.002197266 | 904ebc3231=OK | **PASS** |
| `text-mixed-short` | `GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。` | 1024 | mrl | 24/24 | True | 1.000036826 | **0.999901813** | 0.997081871 | 0.001770020 | 13f24c1166=OK | **PASS** |

- 冷启动向量汇总：15/15 通过，同源余弦最小 0.999879348，官方高精度余弦最小（对照）0.997081871。
- 热缓存重启：ready_ms=6223.0，缓存命中/动作=hit/load，冷热输出最大绝对差=0.000000000，manifest 不变=True，index 不变=True，热向量 15/15 通过，同源余弦最小 0.999879348；结果 **PASS**（日志 [cold.log](t53b3-mlx-cross-backend-fidelity.wemm-mxfp-uniform-mxfp8-g32.cold.log) / [warm.log](t53b3-mlx-cross-backend-fidelity.wemm-mxfp-uniform-mxfp8-g32.warm.log)）。

#### wemm-nvfp4-mixed-overrides

- **输入**：只读源 `/Volumes/外挂/cache/wemm-mlx-nvfp4/mixed-overrides`；default plain nvfp4-g16; BF16 kept for embed_tokens, layer0 in_proj_a, layer3 v_proj and layer23 o_proj; nvfp4 with global_scale=true for layer0 in_proj_b and layer3 q_proj; mxfp8 overrides for layer0 in_proj_qkv and layer1 gate_proj; mxfp4 overrides for layer0 up_proj and layer3 k_proj; affine g32/g64/g128 4/8-bit overrides; explicit true override for layer7 q_proj
- **配置量化/覆盖**：`{"group_size":16,"bits":4,"mode":"nvfp4"}`；源清单期望 source_dtype=`mlx-nvfp4-mixed`；独立推导 source_dtype=`mlx-nvfp4-mixed`、format=`mlx-nvfp4`、量化模块=183、高精度模块=4、schemes={"4bit-g128": 1, "4bit-g32": 2, "4bit-g64": 1, "8bit-g128": 3, "mxfp4-g32": 2, "mxfp8-g32": 2, "nvfp4-g16": 170, "nvfp4-g16+global_scale": 2}
- **高精度保留模块**（4）：`model.language_model.embed_tokens`, `model.language_model.layers.0.linear_attn.in_proj_a`, `model.language_model.layers.3.self_attn.v_proj`, `model.language_model.layers.23.self_attn.o_proj`
- **配置/权重/分词器 SHA-256**：config.json=`dc70c1b9e4d7c4b3`, config_sentence_transformers.json=`e6b3f196dca5c86a`, model.safetensors=`20ff9fb94a821c40`, tokenizer.json=`40e444c744512f42`
- **同源参考**：`/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t53b3-mlx-cross-backend-fidelity/tools/t53b2_reference/references/WeMM-Embedding-Omni-0.9B/mlx_nvfp4_cases.json`（SHA-256 `3570a033602f37ba`，same-source-cpu-fp32-dequantized-pytorch；门限≥0.995；3 条输入 × [64, 128, 256, 512, 1024] 维）；官方高精度余弦仅对照记录。

| 预期/实际项 | 预期 | 实际 | 结果 |
| --- | --- | --- | --- |
| source_dtype | `mlx-nvfp4-mixed` | `mlx-nvfp4-mixed` | PASS |
| requested_quant | `original` | `original` | PASS |
| profile | `ane-fp16+cpu-fp32` | `ane-fp16+cpu-fp32` | PASS |
| effective_profile | `ane-fp16+cpu-fp32` | `ane-fp16+cpu-fp32` | PASS |
| weight_conversion | `mlx-nvfp4-mixed-dequant-to-cpu-fp32-then-ane-fp16` | `mlx-nvfp4-mixed-dequant-to-cpu-fp32-then-ane-fp16` | PASS |
| output_dimensions / mrl_dimensions | `1024 / [64, 128, 256, 512, 1024]` | `1024 / [64, 128, 256, 512, 1024]` | PASS |
| normalization / pooling | `bf16_prefix / last` | `bf16_prefix / last` | PASS |
| weight_source_sha256 | `9ae85e6fdd9003f518eff6d83e4ff875fbc8a51bc9eafd17eb9b98e73f83fdaf` | `9ae85e6fdd9003f518eff6d83e4ff875fbc8a51bc9eafd17eb9b98e73f83fdaf` | PASS |
| index_signature_preimage | `GhostAneEmbed\|index-signature-v1\|model=wemm-embedding-omni-0.9b\|dimensions=1024\|normalization=bf16_prefix\|weight_source_sha256=9ae85e6fdd9003f518eff6d83e4ff875fbc8a51bc9eafd17eb9b98e73f83fdaf\|profile=ane-fp16+cpu-fp32\|compute_units=privateANE+CPU\|source_dtype=mlx-nvfp4-mixed` | `GhostAneEmbed\|index-signature-v1\|model=wemm-embedding-omni-0.9b\|dimensions=1024\|normalization=bf16_prefix\|weight_source_sha256=9ae85e6fdd9003f518eff6d83e4ff875fbc8a51bc9eafd17eb9b98e73f83fdaf\|profile=ane-fp16+cpu-fp32\|compute_units=privateANE+CPU\|source_dtype=mlx-nvfp4-mixed` | PASS |
| IndexSignature d=64 | `8d19c0234558e3d5275a8c1b132657caa13209b2b4cf650e7ff912ff6ab9ff26` | `8d19c0234558e3d5275a8c1b132657caa13209b2b4cf650e7ff912ff6ab9ff26` | PASS |
| IndexSignature d=128 | `5ddf4952c15eaddb2c6c74061f794b8161f2096524714841ad2a8975bdc4fc33` | `5ddf4952c15eaddb2c6c74061f794b8161f2096524714841ad2a8975bdc4fc33` | PASS |
| IndexSignature d=256 | `061d41290352e95eddb2a36f8bc98aabdef58123821c8db9f497e8c1bdbfe122` | `061d41290352e95eddb2a36f8bc98aabdef58123821c8db9f497e8c1bdbfe122` | PASS |
| IndexSignature d=512 | `b66856fd62ec8dabe78fceaa562b4e20d0c97a3786c5778481848834d73fd28f` | `b66856fd62ec8dabe78fceaa562b4e20d0c97a3786c5778481848834d73fd28f` | PASS |
| IndexSignature d=1024 | `0b03064fb24c52a5093d34742bd678726781166bad523ba84a234367495f8ae2` | `0b03064fb24c52a5093d34742bd678726781166bad523ba84a234367495f8ae2` | PASS |
| 冷启动日志（prepared/kernels/device/quant） | cache_hit=false status=miss_prepared kernels=96 layers=24(gdn=18 full_attention=6) device=ane+cpu formal_ane_success=true；source_dtype/profile/weight_conversion 一致 | cache_hit=false status=miss_prepared kernels=96 layers=24 lines=96 device=ane+cpu formal=true quant_errors=[] | PASS |
| manifest/index/kernel blob 审计 | 全部一致，index 路径由 identity 公式独立重算 | manifest=True、index=True、kernel blob=True、metadata=True | PASS |

**逐项向量参考对照（冷启动，输入/预期/实际）**

| case | 输入 | 维度 | 类型 | token 预期/实际 | 有限 | L2 范数 | 同源 CPU FP32 余弦（≥0.995） | 官方高精度余弦（对照） | 最大绝对差 vs 同源 | IndexSignature 预期=实际 | 结果 |
| --- | --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| `text-en-basic` | `hello world` | 64 | mrl | 7/7 | True | 1.000070657 | **0.999927791** | 0.984513293 | 0.003417968 | 8d19c02345=OK | **PASS** |
| `text-en-basic` | `hello world` | 128 | mrl | 7/7 | True | 0.999919703 | **0.999922958** | 0.976126783 | 0.002929688 | 5ddf4952c1=OK | **PASS** |
| `text-en-basic` | `hello world` | 256 | mrl | 7/7 | True | 0.999924066 | **0.999914288** | 0.973146201 | 0.002441406 | 061d412903=OK | **PASS** |
| `text-en-basic` | `hello world` | 512 | mrl | 7/7 | True | 0.999802717 | **0.999905468** | 0.969586390 | 0.001953125 | b66856fd62=OK | **PASS** |
| `text-en-basic` | `hello world` | 1024 | mrl | 7/7 | True | 0.999982318 | **0.999902483** | 0.968104186 | 0.001464844 | 0b03064fb2=OK | **PASS** |
| `text-zh-basic` | `微信多模态嵌入模型` | 64 | mrl | 11/11 | True | 1.000147313 | **0.999952536** | 0.990966476 | 0.003417969 | 8d19c02345=OK | **PASS** |
| `text-zh-basic` | `微信多模态嵌入模型` | 128 | mrl | 11/11 | True | 0.999948388 | **0.999948715** | 0.985940817 | 0.002685547 | 5ddf4952c1=OK | **PASS** |
| `text-zh-basic` | `微信多模态嵌入模型` | 256 | mrl | 11/11 | True | 1.000101435 | **0.999936390** | 0.979613979 | 0.002197266 | 061d412903=OK | **PASS** |
| `text-zh-basic` | `微信多模态嵌入模型` | 512 | mrl | 11/11 | True | 1.000015517 | **0.999925334** | 0.975077252 | 0.001953125 | b66856fd62=OK | **PASS** |
| `text-zh-basic` | `微信多模态嵌入模型` | 1024 | mrl | 11/11 | True | 1.000052846 | **0.999925246** | 0.972647738 | 0.001342773 | 0b03064fb2=OK | **PASS** |
| `text-mixed-short` | `GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。` | 64 | mrl | 24/24 | True | 0.999766229 | **0.999960333** | 0.982505977 | 0.002319336 | 8d19c02345=OK | **PASS** |
| `text-mixed-short` | `GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。` | 128 | mrl | 24/24 | True | 1.000122913 | **0.999924551** | 0.978618236 | 0.002929688 | 5ddf4952c1=OK | **PASS** |
| `text-mixed-short` | `GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。` | 256 | mrl | 24/24 | True | 1.000023709 | **0.999893509** | 0.974149921 | 0.002197266 | 061d412903=OK | **PASS** |
| `text-mixed-short` | `GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。` | 512 | mrl | 24/24 | True | 0.999973495 | **0.999889719** | 0.969865309 | 0.001953125 | b66856fd62=OK | **PASS** |
| `text-mixed-short` | `GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。` | 1024 | mrl | 24/24 | True | 0.999896994 | **0.999885454** | 0.969463001 | 0.001464844 | 0b03064fb2=OK | **PASS** |

- 冷启动向量汇总：15/15 通过，同源余弦最小 0.999885454，官方高精度余弦最小（对照）0.968104186。
- 热缓存重启：ready_ms=5320.7，缓存命中/动作=hit/load，冷热输出最大绝对差=0.000000000，manifest 不变=True，index 不变=True，热向量 15/15 通过，同源余弦最小 0.999885454；结果 **PASS**（日志 [cold.log](t53b3-mlx-cross-backend-fidelity.wemm-nvfp4-mixed-overrides.cold.log) / [warm.log](t53b3-mlx-cross-backend-fidelity.wemm-nvfp4-mixed-overrides.warm.log)）。
- 外部 ANE 硬件跟踪（IOKit H1xANELoadBalancer，pid=81585 归属=True）：30 次真实 HTTP 全部 200=True；延迟 p50=44.5807 ms、p95=78.1109 ms、max=78.3117 ms；快照 [ioreg-during](t53b3-mlx-cross-backend-fidelity.wemm-nvfp4-mixed-overrides.ane-ioreg-during.txt)。

**requested_quant 隔离（显式 --ane-quant fp16，同一源/同一后端缓存根）**

- 预期：新建独立 cache entry/cache key/index（requested_quant=`fp16`），source_dtype 不变，profile 仍为 `ane-fp16+cpu-fp32`，原 original 条目字节不变；签名 preimage 追加 `|requested_quant=fp16`；输出应与 original 逐值一致。
- 实际：新 cache_key `09b783c193b55df590e7558f9a59008c91efbf38419115eb4993c8b246eada91`（原 `56c8007ec3d1acbb2962b50ac4cea56732a6334f0db21167dd4d97dee8827b0d`）；entry `/Volumes/外挂/cache/ghostane-t53b3-cache/wemm/wemm-ane-fp16/09b783c193b55df590e7558f9a59008c91efbf38419115eb4993c8b246eada91`；checks=new_cache_dir=True, distinct_cache_key=True, new_index_path=True, manifest_requested_quant_fp16=True, manifest_source_dtype_unchanged=True, manifest_matches_config=True, index_requested_quant_fp16=True, index_source_dtype_unchanged=True, original_manifest_bytes_unchanged=True, original_index_bytes_unchanged=True, log_cache_hit_false=True, log_requested_quant_fp16=True, metadata_audit_pass=True, vectors_pass=True, outputs_identical_to_original=True；issues=[]；输出最大绝对差 vs original=0.000000000；向量 15/15 通过；日志 [fp16.log](t53b3-mlx-cross-backend-fidelity.wemm-nvfp4-mixed-overrides.fp16.log)；结果 **PASS**。

#### wemm-nvfp4-uniform-nvfp4-g16

- **输入**：只读源 `/Volumes/外挂/cache/wemm-mlx-nvfp4/uniform-nvfp4-g16`；uniform plain MLX NVFP4 (FP4 E2M1 packed U32 weights, FP8 E4M3FN group scales every group_size=16 columns, no global_scale, no biases) on all 187 WeMM text-trunk quantizable modules
- **配置量化/覆盖**：`{"group_size":16,"bits":4,"mode":"nvfp4"}`；源清单期望 source_dtype=`mlx-nvfp4-g16`；独立推导 source_dtype=`mlx-nvfp4-g16`、format=`mlx-nvfp4`、量化模块=187、高精度模块=0、schemes={"nvfp4-g16": 187}
- **配置/权重/分词器 SHA-256**：config.json=`16315ddf204b4bc2`, config_sentence_transformers.json=`e6b3f196dca5c86a`, model.safetensors=`6ebb8d7989b0477a`, tokenizer.json=`40e444c744512f42`
- **同源参考**：`/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t53b3-mlx-cross-backend-fidelity/tools/t53b2_reference/references/WeMM-Embedding-Omni-0.9B/mlx_nvfp4_cases.json`（SHA-256 `3570a033602f37ba`，same-source-cpu-fp32-dequantized-pytorch；门限≥0.995；3 条输入 × [64, 128, 256, 512, 1024] 维）；官方高精度余弦仅对照记录。

| 预期/实际项 | 预期 | 实际 | 结果 |
| --- | --- | --- | --- |
| source_dtype | `mlx-nvfp4-g16` | `mlx-nvfp4-g16` | PASS |
| requested_quant | `original` | `original` | PASS |
| profile | `ane-fp16+cpu-fp32` | `ane-fp16+cpu-fp32` | PASS |
| effective_profile | `ane-fp16+cpu-fp32` | `ane-fp16+cpu-fp32` | PASS |
| weight_conversion | `mlx-nvfp4-g16-dequant-to-cpu-fp32-then-ane-fp16` | `mlx-nvfp4-g16-dequant-to-cpu-fp32-then-ane-fp16` | PASS |
| output_dimensions / mrl_dimensions | `1024 / [64, 128, 256, 512, 1024]` | `1024 / [64, 128, 256, 512, 1024]` | PASS |
| normalization / pooling | `bf16_prefix / last` | `bf16_prefix / last` | PASS |
| weight_source_sha256 | `4de818484a6858a00f1fa333520bc616b50ec500e4cd9d068f772532a8d13e72` | `4de818484a6858a00f1fa333520bc616b50ec500e4cd9d068f772532a8d13e72` | PASS |
| index_signature_preimage | `GhostAneEmbed\|index-signature-v1\|model=wemm-embedding-omni-0.9b\|dimensions=1024\|normalization=bf16_prefix\|weight_source_sha256=4de818484a6858a00f1fa333520bc616b50ec500e4cd9d068f772532a8d13e72\|profile=ane-fp16+cpu-fp32\|compute_units=privateANE+CPU\|source_dtype=mlx-nvfp4-g16` | `GhostAneEmbed\|index-signature-v1\|model=wemm-embedding-omni-0.9b\|dimensions=1024\|normalization=bf16_prefix\|weight_source_sha256=4de818484a6858a00f1fa333520bc616b50ec500e4cd9d068f772532a8d13e72\|profile=ane-fp16+cpu-fp32\|compute_units=privateANE+CPU\|source_dtype=mlx-nvfp4-g16` | PASS |
| IndexSignature d=64 | `559e0d5c3b7e84a6bf708741096d1134577211c02bf636b3986407dea80fe972` | `559e0d5c3b7e84a6bf708741096d1134577211c02bf636b3986407dea80fe972` | PASS |
| IndexSignature d=128 | `83c9d6389040e1d4f5424f74928fde629f7d61d8b81532fb980386339d59ab52` | `83c9d6389040e1d4f5424f74928fde629f7d61d8b81532fb980386339d59ab52` | PASS |
| IndexSignature d=256 | `d243b8554d66bc7e384c4d20c73c8627195e3f903cc27b48aa97a3928593ff10` | `d243b8554d66bc7e384c4d20c73c8627195e3f903cc27b48aa97a3928593ff10` | PASS |
| IndexSignature d=512 | `e4058c9bf1afbbbb355ab783334c3e0fe188e84758d86faf01e3302125d59822` | `e4058c9bf1afbbbb355ab783334c3e0fe188e84758d86faf01e3302125d59822` | PASS |
| IndexSignature d=1024 | `fbca0b2765c60c0db14c73faa13fc9401ab3ec147cd47b6e96c7b6315ca56665` | `fbca0b2765c60c0db14c73faa13fc9401ab3ec147cd47b6e96c7b6315ca56665` | PASS |
| 冷启动日志（prepared/kernels/device/quant） | cache_hit=false status=miss_prepared kernels=96 layers=24(gdn=18 full_attention=6) device=ane+cpu formal_ane_success=true；source_dtype/profile/weight_conversion 一致 | cache_hit=false status=miss_prepared kernels=96 layers=24 lines=96 device=ane+cpu formal=true quant_errors=[] | PASS |
| manifest/index/kernel blob 审计 | 全部一致，index 路径由 identity 公式独立重算 | manifest=True、index=True、kernel blob=True、metadata=True | PASS |

**逐项向量参考对照（冷启动，输入/预期/实际）**

| case | 输入 | 维度 | 类型 | token 预期/实际 | 有限 | L2 范数 | 同源 CPU FP32 余弦（≥0.995） | 官方高精度余弦（对照） | 最大绝对差 vs 同源 | IndexSignature 预期=实际 | 结果 |
| --- | --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| `text-en-basic` | `hello world` | 64 | mrl | 7/7 | True | 0.999434310 | **0.999946569** | 0.984977021 | 0.003906250 | 559e0d5c3b=OK | **PASS** |
| `text-en-basic` | `hello world` | 128 | mrl | 7/7 | True | 0.999736829 | **0.999936886** | 0.976258897 | 0.003906250 | 83c9d63890=OK | **PASS** |
| `text-en-basic` | `hello world` | 256 | mrl | 7/7 | True | 0.999990589 | **0.999927076** | 0.972061689 | 0.002441406 | d243b8554d=OK | **PASS** |
| `text-en-basic` | `hello world` | 512 | mrl | 7/7 | True | 0.999988764 | **0.999928414** | 0.965392952 | 0.001937866 | e4058c9bf1=OK | **PASS** |
| `text-en-basic` | `hello world` | 1024 | mrl | 7/7 | True | 1.000115763 | **0.999917177** | 0.963009446 | 0.001510620 | fbca0b2765=OK | **PASS** |
| `text-zh-basic` | `微信多模态嵌入模型` | 64 | mrl | 11/11 | True | 1.000677913 | **0.999951631** | 0.985823112 | 0.003417969 | 559e0d5c3b=OK | **PASS** |
| `text-zh-basic` | `微信多模态嵌入模型` | 128 | mrl | 11/11 | True | 1.000421389 | **0.999924635** | 0.981429611 | 0.003906250 | 83c9d63890=OK | **PASS** |
| `text-zh-basic` | `微信多模态嵌入模型` | 256 | mrl | 11/11 | True | 0.999834616 | **0.999909770** | 0.969544139 | 0.003005981 | d243b8554d=OK | **PASS** |
| `text-zh-basic` | `微信多模态嵌入模型` | 512 | mrl | 11/11 | True | 0.999938270 | **0.999898793** | 0.963731277 | 0.002487183 | e4058c9bf1=OK | **PASS** |
| `text-zh-basic` | `微信多模态嵌入模型` | 1024 | mrl | 11/11 | True | 0.999854043 | **0.999887756** | 0.960469093 | 0.001953125 | fbca0b2765=OK | **PASS** |
| `text-mixed-short` | `GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。` | 64 | mrl | 24/24 | True | 0.999820349 | **0.999961036** | 0.981686581 | 0.003906250 | 559e0d5c3b=OK | **PASS** |
| `text-mixed-short` | `GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。` | 128 | mrl | 24/24 | True | 1.000043560 | **0.999946139** | 0.976499774 | 0.002929688 | 83c9d63890=OK | **PASS** |
| `text-mixed-short` | `GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。` | 256 | mrl | 24/24 | True | 1.000586273 | **0.999926673** | 0.969889971 | 0.002441406 | d243b8554d=OK | **PASS** |
| `text-mixed-short` | `GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。` | 512 | mrl | 24/24 | True | 0.999978816 | **0.999921398** | 0.965237152 | 0.001953125 | e4058c9bf1=OK | **PASS** |
| `text-mixed-short` | `GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。` | 1024 | mrl | 24/24 | True | 0.999905743 | **0.999922252** | 0.963967984 | 0.001953125 | fbca0b2765=OK | **PASS** |

- 冷启动向量汇总：15/15 通过，同源余弦最小 0.999887756，官方高精度余弦最小（对照）0.960469093。
- 热缓存重启：ready_ms=5236.7，缓存命中/动作=hit/load，冷热输出最大绝对差=0.000000000，manifest 不变=True，index 不变=True，热向量 15/15 通过，同源余弦最小 0.999887756；结果 **PASS**（日志 [cold.log](t53b3-mlx-cross-backend-fidelity.wemm-nvfp4-uniform-nvfp4-g16.cold.log) / [warm.log](t53b3-mlx-cross-backend-fidelity.wemm-nvfp4-uniform-nvfp4-g16.warm.log)）。

#### wemm-nvfp4-uniform-nvfp4-g16-global-scale

- **输入**：只读源 `/Volumes/外挂/cache/wemm-mlx-nvfp4/uniform-nvfp4-g16-global-scale`；uniform MLX NVFP4 with per-module scalar F32 global_scale=max|w| (mlx-lm NVFP4 convention) and FP8 E4M3FN group scales every group_size=16 columns on all 187 WeMM text-trunk quantizable modules
- **配置量化/覆盖**：`{"group_size":16,"bits":4,"mode":"nvfp4","global_scale":true}`；源清单期望 source_dtype=`mlx-nvfp4-g16`；独立推导 source_dtype=`mlx-nvfp4-g16`、format=`mlx-nvfp4`、量化模块=187、高精度模块=0、schemes={"nvfp4-g16+global_scale": 187}
- **配置/权重/分词器 SHA-256**：config.json=`0bcc7f5ff985940f`, config_sentence_transformers.json=`e6b3f196dca5c86a`, model.safetensors=`683fbefcb19d0865`, tokenizer.json=`40e444c744512f42`
- **同源参考**：`/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t53b3-mlx-cross-backend-fidelity/tools/t53b2_reference/references/WeMM-Embedding-Omni-0.9B/mlx_nvfp4_cases.json`（SHA-256 `3570a033602f37ba`，same-source-cpu-fp32-dequantized-pytorch；门限≥0.995；3 条输入 × [64, 128, 256, 512, 1024] 维）；官方高精度余弦仅对照记录。

| 预期/实际项 | 预期 | 实际 | 结果 |
| --- | --- | --- | --- |
| source_dtype | `mlx-nvfp4-g16` | `mlx-nvfp4-g16` | PASS |
| requested_quant | `original` | `original` | PASS |
| profile | `ane-fp16+cpu-fp32` | `ane-fp16+cpu-fp32` | PASS |
| effective_profile | `ane-fp16+cpu-fp32` | `ane-fp16+cpu-fp32` | PASS |
| weight_conversion | `mlx-nvfp4-g16-dequant-to-cpu-fp32-then-ane-fp16` | `mlx-nvfp4-g16-dequant-to-cpu-fp32-then-ane-fp16` | PASS |
| output_dimensions / mrl_dimensions | `1024 / [64, 128, 256, 512, 1024]` | `1024 / [64, 128, 256, 512, 1024]` | PASS |
| normalization / pooling | `bf16_prefix / last` | `bf16_prefix / last` | PASS |
| weight_source_sha256 | `227c3c573b492c89831a12474f3fcb243156379ad091b30005787f6113df46c0` | `227c3c573b492c89831a12474f3fcb243156379ad091b30005787f6113df46c0` | PASS |
| index_signature_preimage | `GhostAneEmbed\|index-signature-v1\|model=wemm-embedding-omni-0.9b\|dimensions=1024\|normalization=bf16_prefix\|weight_source_sha256=227c3c573b492c89831a12474f3fcb243156379ad091b30005787f6113df46c0\|profile=ane-fp16+cpu-fp32\|compute_units=privateANE+CPU\|source_dtype=mlx-nvfp4-g16` | `GhostAneEmbed\|index-signature-v1\|model=wemm-embedding-omni-0.9b\|dimensions=1024\|normalization=bf16_prefix\|weight_source_sha256=227c3c573b492c89831a12474f3fcb243156379ad091b30005787f6113df46c0\|profile=ane-fp16+cpu-fp32\|compute_units=privateANE+CPU\|source_dtype=mlx-nvfp4-g16` | PASS |
| IndexSignature d=64 | `e84fcb7068cfb6783686da9fc190f095ccb84303c79514fcafdc78a0aab69dfd` | `e84fcb7068cfb6783686da9fc190f095ccb84303c79514fcafdc78a0aab69dfd` | PASS |
| IndexSignature d=128 | `c9155295f4833eb55d223c324c03a9bd5ef79e55feca2532ce0b06fc45da2a09` | `c9155295f4833eb55d223c324c03a9bd5ef79e55feca2532ce0b06fc45da2a09` | PASS |
| IndexSignature d=256 | `6c774c0a358aa13ba01b666a0662530836de9d07dbb2593b67908de48be1fa9f` | `6c774c0a358aa13ba01b666a0662530836de9d07dbb2593b67908de48be1fa9f` | PASS |
| IndexSignature d=512 | `94d28249c5aa70bb2963986a40bf9ad7b7b95e34ccc850867a574c1c9684b9b2` | `94d28249c5aa70bb2963986a40bf9ad7b7b95e34ccc850867a574c1c9684b9b2` | PASS |
| IndexSignature d=1024 | `a1033618f536fc9e50560ec24e18d159a3559676d01d7683a5f9c0dadeb84430` | `a1033618f536fc9e50560ec24e18d159a3559676d01d7683a5f9c0dadeb84430` | PASS |
| 冷启动日志（prepared/kernels/device/quant） | cache_hit=false status=miss_prepared kernels=96 layers=24(gdn=18 full_attention=6) device=ane+cpu formal_ane_success=true；source_dtype/profile/weight_conversion 一致 | cache_hit=false status=miss_prepared kernels=96 layers=24 lines=96 device=ane+cpu formal=true quant_errors=[] | PASS |
| manifest/index/kernel blob 审计 | 全部一致，index 路径由 identity 公式独立重算 | manifest=True、index=True、kernel blob=True、metadata=True | PASS |

**逐项向量参考对照（冷启动，输入/预期/实际）**

| case | 输入 | 维度 | 类型 | token 预期/实际 | 有限 | L2 范数 | 同源 CPU FP32 余弦（≥0.995） | 官方高精度余弦（对照） | 最大绝对差 vs 同源 | IndexSignature 预期=实际 | 结果 |
| --- | --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| `text-en-basic` | `hello world` | 64 | mrl | 7/7 | True | 1.000017627 | **0.999918204** | 0.981489827 | 0.003906250 | e84fcb7068=OK | **PASS** |
| `text-en-basic` | `hello world` | 128 | mrl | 7/7 | True | 1.000112667 | **0.999891234** | 0.977697581 | 0.004150391 | c9155295f4=OK | **PASS** |
| `text-en-basic` | `hello world` | 256 | mrl | 7/7 | True | 0.999860479 | **0.999878566** | 0.976604188 | 0.003417969 | 6c774c0a35=OK | **PASS** |
| `text-en-basic` | `hello world` | 512 | mrl | 7/7 | True | 1.000103344 | **0.999862717** | 0.972873390 | 0.002807617 | 94d28249c5=OK | **PASS** |
| `text-en-basic` | `hello world` | 1024 | mrl | 7/7 | True | 1.000231418 | **0.999850704** | 0.970996657 | 0.002197266 | a1033618f5=OK | **PASS** |
| `text-zh-basic` | `微信多模态嵌入模型` | 64 | mrl | 11/11 | True | 1.000904253 | **0.999956400** | 0.988939395 | 0.003295898 | e84fcb7068=OK | **PASS** |
| `text-zh-basic` | `微信多模态嵌入模型` | 128 | mrl | 11/11 | True | 0.999914369 | **0.999940138** | 0.985991512 | 0.002563477 | c9155295f4=OK | **PASS** |
| `text-zh-basic` | `微信多模态嵌入模型` | 256 | mrl | 11/11 | True | 0.999806523 | **0.999919545** | 0.984454535 | 0.002258301 | 6c774c0a35=OK | **PASS** |
| `text-zh-basic` | `微信多模态嵌入模型` | 512 | mrl | 11/11 | True | 0.999934191 | **0.999905587** | 0.982252765 | 0.002197266 | 94d28249c5=OK | **PASS** |
| `text-zh-basic` | `微信多模态嵌入模型` | 1024 | mrl | 11/11 | True | 0.999647312 | **0.999898612** | 0.980277434 | 0.001708984 | a1033618f5=OK | **PASS** |
| `text-mixed-short` | `GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。` | 64 | mrl | 24/24 | True | 0.999755952 | **0.999951707** | 0.985022368 | 0.002929687 | e84fcb7068=OK | **PASS** |
| `text-mixed-short` | `GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。` | 128 | mrl | 24/24 | True | 1.000126660 | **0.999918520** | 0.977207489 | 0.003906250 | c9155295f4=OK | **PASS** |
| `text-mixed-short` | `GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。` | 256 | mrl | 24/24 | True | 0.999697928 | **0.999899219** | 0.972657348 | 0.003417969 | 6c774c0a35=OK | **PASS** |
| `text-mixed-short` | `GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。` | 512 | mrl | 24/24 | True | 0.999874089 | **0.999878966** | 0.971381165 | 0.002685547 | 94d28249c5=OK | **PASS** |
| `text-mixed-short` | `GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。` | 1024 | mrl | 24/24 | True | 1.000000504 | **0.999877243** | 0.969067488 | 0.001953125 | a1033618f5=OK | **PASS** |

- 冷启动向量汇总：15/15 通过，同源余弦最小 0.999850704，官方高精度余弦最小（对照）0.969067488。
- 热缓存重启：ready_ms=5229.2，缓存命中/动作=hit/load，冷热输出最大绝对差=0.000000000，manifest 不变=True，index 不变=True，热向量 15/15 通过，同源余弦最小 0.999850704；结果 **PASS**（日志 [cold.log](t53b3-mlx-cross-backend-fidelity.wemm-nvfp4-uniform-nvfp4-g16-global-scale.cold.log) / [warm.log](t53b3-mlx-cross-backend-fidelity.wemm-nvfp4-uniform-nvfp4-g16-global-scale.warm.log)）。

### 4.3 diagnostic 源（仅记录，不计入 formal 门限）

- `wemm-affine-uniform-2bit-g64`（source_dtype=`mlx-affine-2bit-g64`，schemes={"2bit-g64": 187}）：按先前 T27 口径 affine 2-bit 为 diagnostic 源，不纳入正式验收。冷启动通过=False，向量 14/15 通过，同源余弦最小 0.994880400（低于 0.995 的维/输入属于 2-bit 量化自身损失，不冒充 formal 通过）；源只读不变=True。

## 5. 正例、拒绝与恢复行为

- 正例：上节全部 formal 源冷启动 + 热缓存重启向量、元数据、签名、缓存、报告逐项对照；每源冷启动记录 503 loading→200 ok、逐模块布局与实际档位。
- 恢复：每源热重启复用同一缓存条目（Cache HIT，编译/转换 calls=0，manifest/report/index 字节不变，冷热输出最大绝对差 0）；显式 requested_quant=fp16 为独立缓存条目且不改变 original 条目。
- 拒绝行为：重放六族既有派生副本拒绝套件（`--rejections-only`，不占用 ANE），逐套件记录退出码/检查数/失败数与原始日志。

| 拒绝套件 | 退出码 | checks | failures | 结果 | 日志 |
| --- | ---: | ---: | ---: | --- | --- |
| `gemma-affine-rejections` | 0 | 29 | 0 | **PASS** | [rejections](t53b3-mlx-cross-backend-fidelity.gemma-affine.rejections.txt) |
| `gemma-mxfp-rejections` | 0 | 58 | 0 | **PASS** | [rejections](t53b3-mlx-cross-backend-fidelity.gemma-mxfp.rejections.txt) |
| `gemma-nvfp4-rejections` | 0 | 66 | 0 | **PASS** | [rejections](t53b3-mlx-cross-backend-fidelity.gemma-nvfp4.rejections.txt) |
| `wemm-affine-rejections` | 0 | 39 | 0 | **PASS** | [rejections](t53b3-mlx-cross-backend-fidelity.wemm-affine.rejections.txt) |
| `wemm-mxfp-rejections` | 0 | 87 | 0 | **PASS** | [rejections](t53b3-mlx-cross-backend-fidelity.wemm-mxfp.rejections.txt) |
| `wemm-nvfp4-rejections` | 0 | 97 | 0 | **PASS** | [rejections](t53b3-mlx-cross-backend-fidelity.wemm-nvfp4.rejections.txt) |

## 6. 自动化测试与可重放命令

| 套件 | 退出码 | checks/tests | failures | 结果 | 日志 |
| --- | ---: | ---: | ---: | --- | --- |
| `verify_checks_tests` | 0 | 19 | 0 | **PASS** | [log](t53b3-mlx-cross-backend-fidelity.verify_checks_tests.txt) |
| `gemma_mlx_converter_tests` | 0 | 108 | 0 | **PASS** | [log](t53b3-mlx-cross-backend-fidelity.gemma_mlx_converter_tests.txt) |
| `model_metadata_tests` | 0 | 154 | 0 | **PASS** | [log](t53b3-mlx-cross-backend-fidelity.model_metadata_tests.txt) |
| `ane_quant_tests` | 0 | 196 | 0 | **PASS** | [log](t53b3-mlx-cross-backend-fidelity.ane_quant_tests.txt) |
| `wemm_mlx_source_tests` | 0 | 94 | 0 | **PASS** | [log](t53b3-mlx-cross-backend-fidelity.wemm_mlx_source_tests.txt) |
| `wemm_mlx_mxfp_source_tests` | 0 | 70 | 0 | **PASS** | [log](t53b3-mlx-cross-backend-fidelity.wemm_mlx_mxfp_source_tests.txt) |
| `wemm_mlx_nvfp4_source_tests` | 0 | 93 | 0 | **PASS** | [log](t53b3-mlx-cross-backend-fidelity.wemm_mlx_nvfp4_source_tests.txt) |

可重放命令（真实回放前须获独占 ANE 窗口；所有子进程按精确 PID terminate/kill，HOME/TMPDIR 隔离）：

```bash
export HOME=/tmp/ghostane-t53b3-home CFFIXED_USER_HOME=/tmp/ghostane-t53b3-home TMPDIR=/tmp/ghostane-t53b3-tmp
mkdir -p $HOME $TMPDIR
/usr/bin/python3 -B tools/t53b3_reference/test_verify_checks.py
/usr/bin/python3 -B tools/t53b3_reference/collect_evidence.py --exe build/ghost-ane-embed \
  --out-dir docs/evidence --prefix t53b3-mlx-cross-backend-fidelity \
  --cache-dir /Volumes/外挂/cache/ghostane-t53b3-cache --home-dir /tmp/ghostane-t53b3-home --tmp-dir /tmp/ghostane-t53b3-tmp --preflight-only
/usr/bin/python3 -B tools/t53b3_reference/collect_evidence.py --exe build/ghost-ane-embed \
  --out-dir docs/evidence --prefix t53b3-mlx-cross-backend-fidelity \
  --cache-dir /Volumes/外挂/cache/ghostane-t53b3-cache --home-dir /tmp/ghostane-t53b3-home --tmp-dir /tmp/ghostane-t53b3-tmp
/usr/bin/python3 -B tools/t53b3_reference/render_evidence_md.py --json docs/evidence/t53b3-mlx-cross-backend-fidelity.json --out docs/evidence/t53b3-mlx-cross-backend-fidelity.md
```

- 构建：`cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo -DGHOSTANE_GEMMA_MLX_SOURCES_MANIFEST=/Volumes/外挂/cache/gemma-mlx-affine/manifest.json -DGHOSTANE_GEMMA_MLX_MXFP_SOURCES_MANIFEST=/Volumes/外挂/cache/gemma-mlx-mxfp/manifest.json -DGHOSTANE_GEMMA_MLX_NVFP4_SOURCES_MANIFEST=/Volumes/外挂/cache/gemma-mlx-nvfp4/manifest.json -DGHOSTANE_WEMM_MLX_SOURCES_MANIFEST=/Volumes/外挂/cache/wemm-mlx-affine/manifest.json -DGHOSTANE_WEMM_MLX_MXFP_SOURCES_MANIFEST=/Volumes/外挂/cache/wemm-mlx-mxfp/manifest.json -DGHOSTANE_WEMM_MLX_NVFP4_SOURCES_MANIFEST=/Volumes/外挂/cache/wemm-mlx-nvfp4/manifest.json`，随后 `cmake --build build --target ghost-ane-embed gemma_mlx_converter_tests model_metadata_tests ane_quant_tests gemma_mlx_blackbox_tests gemma_mlx_mxfp_blackbox_tests gemma_mlx_nvfp4_blackbox_tests wemm_mlx_source_tests wemm_mlx_mxfp_source_tests wemm_mlx_nvfp4_source_tests wemm_mlx_blackbox_tests wemm_mlx_mxfp_blackbox_tests wemm_mlx_nvfp4_blackbox_tests`。
- 外部参考生成器（离线、非运行时依赖）：各源清单/参考文件的生成命令见对应 `tools/t17_reference/README.md`、`t18a_reference/README.md`、`t18b_reference/README.md`、`t27_reference/README.md`、`t53b1_reference/README.md`、`t53b2_reference/README.md`；其输入/输出 SHA-256 已记录于上表与证据 JSON。

## 7. 结论与未决边界

- 汇总：formal 源 25 个，冷就绪 25、热就绪 25；冷向量 765/765、热向量 765/765 通过；冷/热同源余弦最小 0.999392344 / 0.999392344；冷热最大绝对差 0.000000000；官方高精度余弦最小（对照）0.589283432；formal 全部通过=True；源只读不变=True；Gemma manifest/report/cache 审计全部通过=True；WeMM manifest/index/kernel/cache 审计全部通过=True；缓存 key 全唯一 Gemma/WeMM=True/True；4/5 维签名全唯一 Gemma/WeMM=True/True；requested_quant 隔离=True；拒绝套件=True；自动化测试=True。
- 跨后端结论：两后端分别以各自同源 CPU FP32 反量化参考核对 affine、MXFP4/MXFP8、NVFP4（plain/global_scale 及混合覆盖）的分组、尺度、实际档位与 4/5 维 IndexSignature，差异仅在报告聚合标签约定（见 3.1），未发现需回修的功能/数值/缓存/签名边界差异；本工单不修改引擎源码。
- 未决边界：动态 MoE、生成、远程媒体下载、宿主集成、媒体塔张量导入与长上下文/批量吞吐性能不属于本单；WeMM affine uniform-2bit-g64 仅作 diagnostic 记录；性能分位/吞吐以各实施项与 T55 逐款证据为准。

