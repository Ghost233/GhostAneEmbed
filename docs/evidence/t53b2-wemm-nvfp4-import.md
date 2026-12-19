# T53b2 WeMM NVFP4 导入证据（真实 WeMM 私有 ANE 服务，零 Python 原生反量化）

- 工单：Ghost233/GhostAneEmbed#73 [T53b2] WeMM NVFP4 导入 (父项 Ghost233/Ghost233HomeRepo#13)
- 分支：`issue/73-t53b2-wemm-nvfp4-import`（隔离 worktree，未自行提交，由 lead 统一核验/合入）
- 采集时间（UTC）：2026-12-19T04:49:12Z；采集耗时：68.901 s
- 主机：arm64 / macOS-27.2.1-arm64-arm-64bit / hw.model=Mac17,8 / macOS 27.2.1 / 内存 68719476736 字节
- 引擎 binary：`/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t53b2-wemm-nvfp4-import/build/ghost-ane-embed`，SHA-256 `bef785953d2923eb06f67970ff1fb6e1ad260426bd61db98adcecbee30d7b423`；`otool -L` 见 `t53b2-wemm-nvfp4-import.otool-L.txt`，contains_python=False、links_AppleNeuralEngine=False。运行时零 Python/MLX 依赖；Python 仅用于外部源生成、参考生成与证据采集。
- 外部证据采集器：`tools/t53b2_reference/collect_evidence.py`（仅 Python 标准库驱动真实进程与 HTTP；不进入构建/运行路径）。

## 1. 输入版本、配置与只读性

- 官方源：`tencent/WeMM-Embedding-Omni-0.9B` @ `tencent/WeMM-Embedding-Omni-0.9B@027287f57de3d701f73361bfd35a141c997ebd81`，只读 `/Volumes/外挂/cache/wemm-embedding-omni-0.9B-official`；官方参考基线 T19 `tools/wemm_reference/references/WeMM-Embedding-Omni-0.9B`。
- 官方输入 SHA-256：
  - `config.json`: `10311c0ed6d37e1f48528f5b16bcf23166bd9b26bbb0c1797747948bdf696939`
  - `config_sentence_transformers.json`: `e6b3f196dca5c86a1d19bf9b60c1171793bd383ce2b4587701228ac8c0d37e87`
  - `model.safetensors`: `31da1f3998c44fb90a5bcd4ae3be6c99ccfbaa96f36fb33f928cc52b91d93e34`
  - `tokenizer.json`: `40e444c744512f423da4c8443c47c21e22ff76056ba4e9796a81c04c13a9daf0`
- 只读测试用 WeMM MLX NVFP4 源目录（不入库，位于 `/Volumes/外挂/cache/wemm-mlx-nvfp4/`，文件 0444 / 目录 0555）：生成器 `tools/t53b2_reference/build_mlx_sources.py`（外部 MLX 0.33.0 的 `mx.quantize(..., mode=nvfp4[, global_scale=gs])` 或 mxfp4/mxfp8/affine 覆盖，原始 BF16 权重直接量化；model.safetensors 头 `__metadata__={format:mlx}`，只含 320 个文本主干逻辑张量。NVFP4 输出 U32 打包 weight（每 U32 8 个 E2M1 码）+ U8 FP8 E4M3FN 分组尺度 scales（每 group_size=16 列一个尺度，无 biases），可选逐模块标量 F32 global_scale（mlx-lm 约定 max|w|）；mxfp4/mxfp8 输出 U32 打包 weight + U8 UE8M0 共享尺度（每 32 列）；affine 覆盖输出 U32 weight + BF16 scales/biases。源清单 SHA-256 `c7204d61d7cf28fa02ab240df5cf12993ace1a0066508efbdb1e40b5126faad0`。
- 源目录快照（inode/mode/bytes/mtime_ns/SHA-256，前后逐项一致）见 `t53b2-wemm-nvfp4-import.source-stat-before.txt` / `t53b2-wemm-nvfp4-import.source-stat-after.txt`；全部只读源前后一致：{'mixed-overrides': True, 'uniform-nvfp4-g16': True, 'uniform-nvfp4-g16-global-scale': True}。
- 结构口径：WeMM-Embedding-Omni-0.9B 文本主干（WeMMEmbeddingOmniModel / qwen3_5_text），hidden 1024、24 层（18 层 GDN linear_attention + 6 层 gated full_attention）、intermediate 3584、vocab 248078、embedding_token_id=248077、pooling=last + pooling_normalization=bf16_prefix、MRL [64,128,256,512,1024]、短文本桶 64 token。
- 量化配置：config.json 的 quantization（与等值 quantization_config 别名）；支持 affine（bits 2/3/4/5/6/8、group_size 32/64/128）、mxfp4（bits=4、group_size=32）、mxfp8（bits=8、group_size=32）、nvfp4（bits=4、group_size=16，可选 global_scale=true 启用逐模块标量 F32 <module>.global_scale）；逐模块覆盖支持 false（保留高精度 BF16 权重）、true（使用默认）与对象（bits/group_size/mode[/global_scale] 可混合 nvfp4/mxfp4/mxfp8/affine），未知模式/未知字段/错配 global_scale 明确拒绝。187 个可量化文本模块 = model.language_model.embed_tokens + 每层 GDN 5 个线性投影（in_proj_qkv/z/b/a、out_proj）或全注意力 4 个（q/k/v/o）+ 每层 MLP gate/up/down；1D 归一化/A_log/dt_bias、3D conv1d 保留 BF16 高精度。
- 实际执行档位：requested_quant=original（另有显式 fp16 隔离验证）；effective_profile=profile=ane-fp16+cpu-fp32；source_dtype / weight_conversion 逐源：`mlx-nvfp4-g16` → `mlx-nvfp4-g16-dequant-to-cpu-fp32-then-ane-fp16`；`mlx-nvfp4-mixed` → `mlx-nvfp4-mixed-dequant-to-cpu-fp32-then-ane-fp16`。主干实际使用私有 ANE FP16 kernel（24 层 × 4 = 96 次/请求），GDN 递推/卷积、softmax/RoPE/RMSNorm、token embedding 查表与 bf16_prefix 池化保持 CPU FP32。
- 范围边界：T53b2 聚焦 WeMM-Embedding-Omni-0.9B 的 MLX NVFP4（均匀 plain、均匀 global_scale 与 nvfp4/mxfp4/mxfp8/affine/false 混合覆盖）文本包导入，保留原生 24 层私有 ANE 执行与 bf16_prefix MRL（64/128/256/512/1024）；MLX 源中的视觉/听觉塔张量明确拒绝；不包含动态 MoE、生成、远程媒体下载与宿主集成。

## 2. 独立参考与验收口径

- 同源 CPU FP32 反量化参考（门槛）：`same-source-cpu-fp32-dequantized-pytorch`。独立 numpy CPU FP32 按 OCP 语义反量化同一 NVFP4/mixed 源：nvfp4 每 U32 字节流 LSB-first 八个 E2M1 码、每 16 个连续输入列共享一个 U8 FP8 E4M3FN 尺度（0x7F/0xFF NaN 拒绝，次正规/零/负号按 OCP E4M3FN 语义），无 biases；rule 启用 global_scale=true 时额外乘以标量 F32 global_scale/(448*6)（有限且 >0）；mxfp4/mxfp8 每 32 列共享一个 U8 UE8M0 尺度 2^(s-127)（s=0 为 2^-127，0xFF 拒绝）；affine 覆盖按 T17 连续小端位流 q*scale+bias（BF16 scales/biases 精确扩展 FP32）。替换官方 PyTorch `2.14.1` + transformers `5.11.0` 模型文本权重后在 CPU FP32 运行官方前向与 bf16_prefix 池化。参考文件 `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t53b2-wemm-nvfp4-import/tools/t53b2_reference/references/WeMM-Embedding-Omni-0.9B/mlx_nvfp4_cases.json`（SHA-256 `3570a033602f37ba495d9633ef9977be5ec4a1d41b5662b1f4e468812ca85439`）。
- 官方 FP32 基线自检对已存 T19 参考向量最小余弦：1.000000000（覆盖 3 输入 × 5 维）。
- 验收门限：每个正式源、每条输入、每个输出维度：有限值、L2 范数 |norm-1| ≤ 0.005、同源 CPU FP32 反量化参考余弦 ≥ 0.995、token 数精确一致、返回字段与 5 维 IndexSignature 一致。官方高精度参考余弦仅作对照记录，不作已量化源门槛（NVFP4/plain/global_scale/mixed 相对高精度源本身有量化损失）。
- 超长/媒体/批量等不属于 T53b2 文本包范围；既有 WeMM 任务前缀与 MRL 语义由回归测试保持。

## 3. 正式源逐项验收（真实进程冷启动 + 热缓存重启）

| 源 | source_dtype | 配置量化/高精度模块 | 实际 schemes | 冷就绪 ms | 热就绪 ms | weight_prepare 冷/热 ms | ANE compile 冷/热 ms | 冷 cache_key | 热 cache_hit | 同源余弦 min 冷 / 热 | 冷热 max diff | manifest/index 不变 | 源只读不变 | 结果 |
| --- | --- | --- | --- | ---: | ---: | --- | --- | --- | --- | ---: | ---: | --- | --- | --- |
| `uniform-nvfp4-g16` | `mlx-nvfp4-g16` | 187 / 0 | nvfp4-g16×187 | 9845.6 | 7550.3 | 2707.1 / 1498.5 | 5341.7 / 4831.9 | `f67184242e7edeb4…` | True | 0.999887756 / 0.999887756 | 0.000000000 | True / True | True | **PASS** |
| `uniform-nvfp4-g16-global-scale` | `mlx-nvfp4-g16` | 187 / 0 | nvfp4-g16+global_scale×187 | 6506.0 | 8670.3 | 1590.5 / 2057.0 | 3468.5 / 5807.3 | `f44131dcae93faf7…` | True | 0.999850704 / 0.999850704 | 0.000000000 | True / True | True | **PASS** |
| `mixed-overrides` | `mlx-nvfp4-mixed` | 183 / 4 | 4bit-g128×1, 4bit-g32×2, 4bit-g64×1, 8bit-g128×3, mxfp4-g32×2, mxfp8-g32×2, nvfp4-g16×170, nvfp4-g16+global_scale×2 | 6772.0 | 6109.7 | 1600.1 / 1301.7 | 3652.2 / 3949.4 | `56c8007ec3d1acbb…` | True | 0.999885454 / 0.999885454 | 0.000000000 | True / True | True | **PASS** |

- 冷启动每个源均观测到 HTTP 503 loading 后转为 200 ok；热启动复用同一 source_dtype 隔离的 prepared FP16 缓存（cache_hit=true、weights_hash_ms=0.0，96 个 FP16 blob 尺寸/manifest/index 字节不变），本进程仍按设计重新编译/加载私有 ANE in-memory model。
- 每个源 /props 与 /v1/models 记录 requested_quant=original、source_dtype、effective_profile=profile=ane-fp16+cpu-fp32、weight_conversion、weight_source_files 只读文件 SHA-256；5 个 MRL 维度 IndexSignature 逐维按含 source_dtype 的 preimage 独立重算一致，且与 BF16 / 其他 source_dtype 签名不同。
- 缓存键包含 format_version/config SHA/weights SHA/bucket/profile/requested_quant/source_dtype（96 核私有 ANE FP16 缓存目录沿用 wemm-ane-fp16-repack-v3）；index 文件身份包含模型路径 + requested_quant + source_dtype；manifest 记录 source_dtype、默认 mode/bits/group_size（NVFP4 另记 default_global_scale）、逐模块 mode/bits/group_size（NVFP4 另记 scale_encoding=e4m3fn、global_scale）与 high_precision_modules，format=mlx-nvfp4（含任一 NVFP4 模块）/mlx-mxfp/mlx-affine。
- 执行分布、准备与延迟记录：每源日志保存 wemm ANE trunk prepared:（weight_prepare/ane_compile/ane_load/total/peak_rss/cache 字段）与 wemm kernel 96 行；uniform-nvfp4-g16 在热启动后额外执行 30 次真实 HTTP 请求并采集 IOReg（其他源表中显示 —）。

| 源 | 冷 total_prepare ms | 冷 peak RSS MB | 热 total_prepare ms | 热 peak RSS MB | 热 workload 请求数 | 热 p50 ms | 热 p95 ms | 热 max ms | IOReg pid 归属 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `uniform-nvfp4-g16` | 9773.4 | 509.6 | 7468.1 | 292.8 | 30 | 50.1597 | 85.6935 | 90.979 | True |
| `uniform-nvfp4-g16-global-scale` | 6369.4 | 558.5 | 8612.7 | 400.1 | — | — | — | — | — |
| `mixed-overrides` | 6653.9 | 529.9 | 6042.5 | 361.0 | — | — | — | — | — |

## 4. 正式源逐项参考对照（输入、预期、实际；冷/热一致）

### uniform-nvfp4-g16（`mlx-nvfp4-g16`，187 个量化模块 + 0 个高精度模块）

| case | 输入 | 维度 | token 预期/实际 | 有限 | L2 范数 | 同源 CPU FP32 余弦（≥0.995） | 官方高精度余弦（对照） | max abs vs 同源 | 结果 |
| --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: | --- |
| `text-en-basic` | hello world | 1024 | 7/7 | True | 1.000115763 | **0.999917177** | 0.963009446 | 0.001510620 | PASS |
| `text-en-basic` | hello world | 64 | 7/7 | True | 0.999434310 | **0.999946569** | 0.984977021 | 0.003906250 | PASS |
| `text-en-basic` | hello world | 128 | 7/7 | True | 0.999736829 | **0.999936886** | 0.976258897 | 0.003906250 | PASS |
| `text-en-basic` | hello world | 256 | 7/7 | True | 0.999990589 | **0.999927076** | 0.972061689 | 0.002441406 | PASS |
| `text-en-basic` | hello world | 512 | 7/7 | True | 0.999988764 | **0.999928414** | 0.965392952 | 0.001937866 | PASS |
| `text-zh-basic` | 微信多模态嵌入模型 | 1024 | 11/11 | True | 0.999854043 | **0.999887756** | 0.960469093 | 0.001953125 | PASS |
| `text-zh-basic` | 微信多模态嵌入模型 | 64 | 11/11 | True | 1.000677913 | **0.999951631** | 0.985823112 | 0.003417969 | PASS |
| `text-zh-basic` | 微信多模态嵌入模型 | 128 | 11/11 | True | 1.000421389 | **0.999924635** | 0.981429611 | 0.003906250 | PASS |
| `text-zh-basic` | 微信多模态嵌入模型 | 256 | 11/11 | True | 0.999834616 | **0.999909770** | 0.969544139 | 0.003005981 | PASS |
| `text-zh-basic` | 微信多模态嵌入模型 | 512 | 11/11 | True | 0.999938270 | **0.999898793** | 0.963731277 | 0.002487183 | PASS |
| `text-mixed-short` | GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。 | 1024 | 24/24 | True | 0.999905743 | **0.999922252** | 0.963967984 | 0.001953125 | PASS |
| `text-mixed-short` | GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。 | 64 | 24/24 | True | 0.999820349 | **0.999961036** | 0.981686581 | 0.003906250 | PASS |
| `text-mixed-short` | GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。 | 128 | 24/24 | True | 1.000043560 | **0.999946139** | 0.976499774 | 0.002929688 | PASS |
| `text-mixed-short` | GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。 | 256 | 24/24 | True | 1.000586273 | **0.999926673** | 0.969889971 | 0.002441406 | PASS |
| `text-mixed-short` | GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。 | 512 | 24/24 | True | 0.999978816 | **0.999921398** | 0.965237152 | 0.001953125 | PASS |

- 冷/热输出最大绝对差：0.000000000；热向量对同源参考最小余弦：0.999887756；热 manifest/index 字节不变：True/True；热 cache_hit=True。

### uniform-nvfp4-g16-global-scale（`mlx-nvfp4-g16`，187 个量化模块 + 0 个高精度模块）

| case | 输入 | 维度 | token 预期/实际 | 有限 | L2 范数 | 同源 CPU FP32 余弦（≥0.995） | 官方高精度余弦（对照） | max abs vs 同源 | 结果 |
| --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: | --- |
| `text-en-basic` | hello world | 1024 | 7/7 | True | 1.000231418 | **0.999850704** | 0.970996657 | 0.002197266 | PASS |
| `text-en-basic` | hello world | 64 | 7/7 | True | 1.000017627 | **0.999918204** | 0.981489827 | 0.003906250 | PASS |
| `text-en-basic` | hello world | 128 | 7/7 | True | 1.000112667 | **0.999891234** | 0.977697581 | 0.004150391 | PASS |
| `text-en-basic` | hello world | 256 | 7/7 | True | 0.999860479 | **0.999878566** | 0.976604188 | 0.003417969 | PASS |
| `text-en-basic` | hello world | 512 | 7/7 | True | 1.000103344 | **0.999862717** | 0.972873390 | 0.002807617 | PASS |
| `text-zh-basic` | 微信多模态嵌入模型 | 1024 | 11/11 | True | 0.999647312 | **0.999898612** | 0.980277434 | 0.001708984 | PASS |
| `text-zh-basic` | 微信多模态嵌入模型 | 64 | 11/11 | True | 1.000904253 | **0.999956400** | 0.988939395 | 0.003295898 | PASS |
| `text-zh-basic` | 微信多模态嵌入模型 | 128 | 11/11 | True | 0.999914369 | **0.999940138** | 0.985991512 | 0.002563477 | PASS |
| `text-zh-basic` | 微信多模态嵌入模型 | 256 | 11/11 | True | 0.999806523 | **0.999919545** | 0.984454535 | 0.002258301 | PASS |
| `text-zh-basic` | 微信多模态嵌入模型 | 512 | 11/11 | True | 0.999934191 | **0.999905587** | 0.982252765 | 0.002197266 | PASS |
| `text-mixed-short` | GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。 | 1024 | 24/24 | True | 1.000000504 | **0.999877243** | 0.969067488 | 0.001953125 | PASS |
| `text-mixed-short` | GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。 | 64 | 24/24 | True | 0.999755952 | **0.999951707** | 0.985022368 | 0.002929687 | PASS |
| `text-mixed-short` | GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。 | 128 | 24/24 | True | 1.000126660 | **0.999918520** | 0.977207489 | 0.003906250 | PASS |
| `text-mixed-short` | GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。 | 256 | 24/24 | True | 0.999697928 | **0.999899219** | 0.972657348 | 0.003417969 | PASS |
| `text-mixed-short` | GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。 | 512 | 24/24 | True | 0.999874089 | **0.999878966** | 0.971381165 | 0.002685547 | PASS |

- 冷/热输出最大绝对差：0.000000000；热向量对同源参考最小余弦：0.999850704；热 manifest/index 字节不变：True/True；热 cache_hit=True。

### mixed-overrides（`mlx-nvfp4-mixed`，183 个量化模块 + 4 个高精度模块）

| case | 输入 | 维度 | token 预期/实际 | 有限 | L2 范数 | 同源 CPU FP32 余弦（≥0.995） | 官方高精度余弦（对照） | max abs vs 同源 | 结果 |
| --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: | --- |
| `text-en-basic` | hello world | 1024 | 7/7 | True | 0.999982318 | **0.999902483** | 0.968104186 | 0.001464844 | PASS |
| `text-en-basic` | hello world | 64 | 7/7 | True | 1.000070657 | **0.999927791** | 0.984513293 | 0.003417968 | PASS |
| `text-en-basic` | hello world | 128 | 7/7 | True | 0.999919703 | **0.999922958** | 0.976126783 | 0.002929688 | PASS |
| `text-en-basic` | hello world | 256 | 7/7 | True | 0.999924066 | **0.999914288** | 0.973146201 | 0.002441406 | PASS |
| `text-en-basic` | hello world | 512 | 7/7 | True | 0.999802717 | **0.999905468** | 0.969586390 | 0.001953125 | PASS |
| `text-zh-basic` | 微信多模态嵌入模型 | 1024 | 11/11 | True | 1.000052846 | **0.999925246** | 0.972647738 | 0.001342773 | PASS |
| `text-zh-basic` | 微信多模态嵌入模型 | 64 | 11/11 | True | 1.000147313 | **0.999952536** | 0.990966476 | 0.003417969 | PASS |
| `text-zh-basic` | 微信多模态嵌入模型 | 128 | 11/11 | True | 0.999948388 | **0.999948715** | 0.985940817 | 0.002685547 | PASS |
| `text-zh-basic` | 微信多模态嵌入模型 | 256 | 11/11 | True | 1.000101435 | **0.999936390** | 0.979613979 | 0.002197266 | PASS |
| `text-zh-basic` | 微信多模态嵌入模型 | 512 | 11/11 | True | 1.000015517 | **0.999925334** | 0.975077252 | 0.001953125 | PASS |
| `text-mixed-short` | GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。 | 1024 | 24/24 | True | 0.999896994 | **0.999885454** | 0.969463001 | 0.001464844 | PASS |
| `text-mixed-short` | GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。 | 64 | 24/24 | True | 0.999766229 | **0.999960333** | 0.982505977 | 0.002319336 | PASS |
| `text-mixed-short` | GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。 | 128 | 24/24 | True | 1.000122913 | **0.999924551** | 0.978618236 | 0.002929688 | PASS |
| `text-mixed-short` | GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。 | 256 | 24/24 | True | 1.000023709 | **0.999893509** | 0.974149921 | 0.002197266 | PASS |
| `text-mixed-short` | GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。 | 512 | 24/24 | True | 0.999973495 | **0.999889719** | 0.969865309 | 0.001953125 | PASS |

- 冷/热输出最大绝对差：0.000000000；热向量对同源参考最小余弦：0.999885454；热 manifest/index 字节不变：True/True；热 cache_hit=True。

## 5. 逐层布局与混合模块核对（配置 vs manifest）

- 每个正式源的 manifest quantization 已独立与源 config.json 推导结果核对：默认 mode/bits/group_size/global_scale、逐模块有效 mode/bits/group_size/global_scale/scale_encoding、量化模块集合、高精度模块集合与 format/source_dtype 全部一致；manifest 副本见 `t53b2-wemm-nvfp4-import.<源>.cold.manifest.json`。
- 逐源 schemes：`uniform-nvfp4-g16` → `mlx-nvfp4-g16` nvfp4-g16×187；`uniform-nvfp4-g16-global-scale` → `mlx-nvfp4-g16` nvfp4-g16+global_scale×187；`mixed-overrides` → `mlx-nvfp4-mixed` 4bit-g128×1, 4bit-g32×2, 4bit-g64×1, 8bit-g128×3, mxfp4-g32×2, mxfp8-g32×2, nvfp4-g16×170, nvfp4-g16+global_scale×2。

mixed-overrides（默认 plain nvfp4-g16；逐模块 false/true/对象覆盖：nvfp4+global_scale 2 个（layer0 in_proj_b、layer3 q_proj）、plain nvfp4 默认/显式 170 个（含 layer7 q_proj=true）、mxfp8 2 个、mxfp4 2 个、affine 7 个、高精度保留 4 个）逐层实际布局（* = config.quantization 显式覆盖）：

| 层/范围 | 类型 | 实际精度布局（逐模块） |
| --- | --- | --- |
| global | — | `model.language_model.embed_tokens`=BF16（override） |
| layer 0 | linear_attention | `linear_attn.in_proj_qkv`=mxfp8-g32*; `linear_attn.in_proj_z`=8bit-g128*; `linear_attn.in_proj_b`=nvfp4-g16+global_scale*; `linear_attn.in_proj_a`=BF16*; `linear_attn.out_proj`=4bit-g32*; `mlp.gate_proj`=4bit-g64*; `mlp.up_proj`=mxfp4-g32*; `mlp.down_proj`=8bit-g128* |
| layer 1 | linear_attention | `linear_attn.in_proj_qkv`=nvfp4-g16; `linear_attn.in_proj_z`=nvfp4-g16; `linear_attn.in_proj_b`=nvfp4-g16; `linear_attn.in_proj_a`=nvfp4-g16; `linear_attn.out_proj`=nvfp4-g16; `mlp.gate_proj`=mxfp8-g32*; `mlp.up_proj`=nvfp4-g16; `mlp.down_proj`=nvfp4-g16 |
| layer 2 | linear_attention | `linear_attn.in_proj_qkv`=nvfp4-g16; `linear_attn.in_proj_z`=nvfp4-g16; `linear_attn.in_proj_b`=nvfp4-g16; `linear_attn.in_proj_a`=nvfp4-g16; `linear_attn.out_proj`=nvfp4-g16; `mlp.gate_proj`=nvfp4-g16; `mlp.up_proj`=nvfp4-g16; `mlp.down_proj`=nvfp4-g16 |
| layer 3 | full_attention | `self_attn.q_proj`=nvfp4-g16+global_scale*; `self_attn.k_proj`=mxfp4-g32*; `self_attn.v_proj`=BF16*; `self_attn.o_proj`=4bit-g32*; `mlp.gate_proj`=nvfp4-g16; `mlp.up_proj`=nvfp4-g16; `mlp.down_proj`=8bit-g128* |
| layer 4 | linear_attention | `linear_attn.in_proj_qkv`=nvfp4-g16; `linear_attn.in_proj_z`=nvfp4-g16; `linear_attn.in_proj_b`=nvfp4-g16; `linear_attn.in_proj_a`=nvfp4-g16; `linear_attn.out_proj`=nvfp4-g16; `mlp.gate_proj`=nvfp4-g16; `mlp.up_proj`=nvfp4-g16; `mlp.down_proj`=nvfp4-g16 |
| layer 5 | linear_attention | `linear_attn.in_proj_qkv`=nvfp4-g16; `linear_attn.in_proj_z`=nvfp4-g16; `linear_attn.in_proj_b`=nvfp4-g16; `linear_attn.in_proj_a`=nvfp4-g16; `linear_attn.out_proj`=nvfp4-g16; `mlp.gate_proj`=nvfp4-g16; `mlp.up_proj`=nvfp4-g16; `mlp.down_proj`=nvfp4-g16 |
| layer 6 | linear_attention | `linear_attn.in_proj_qkv`=nvfp4-g16; `linear_attn.in_proj_z`=nvfp4-g16; `linear_attn.in_proj_b`=nvfp4-g16; `linear_attn.in_proj_a`=nvfp4-g16; `linear_attn.out_proj`=nvfp4-g16; `mlp.gate_proj`=nvfp4-g16; `mlp.up_proj`=nvfp4-g16; `mlp.down_proj`=nvfp4-g16 |
| layer 7 | full_attention | `self_attn.q_proj`=nvfp4-g16*; `self_attn.k_proj`=nvfp4-g16; `self_attn.v_proj`=nvfp4-g16; `self_attn.o_proj`=nvfp4-g16; `mlp.gate_proj`=nvfp4-g16; `mlp.up_proj`=nvfp4-g16; `mlp.down_proj`=nvfp4-g16 |
| layer 8 | linear_attention | `linear_attn.in_proj_qkv`=nvfp4-g16; `linear_attn.in_proj_z`=nvfp4-g16; `linear_attn.in_proj_b`=nvfp4-g16; `linear_attn.in_proj_a`=nvfp4-g16; `linear_attn.out_proj`=nvfp4-g16; `mlp.gate_proj`=nvfp4-g16; `mlp.up_proj`=nvfp4-g16; `mlp.down_proj`=nvfp4-g16 |
| layer 9 | linear_attention | `linear_attn.in_proj_qkv`=nvfp4-g16; `linear_attn.in_proj_z`=nvfp4-g16; `linear_attn.in_proj_b`=nvfp4-g16; `linear_attn.in_proj_a`=nvfp4-g16; `linear_attn.out_proj`=nvfp4-g16; `mlp.gate_proj`=nvfp4-g16; `mlp.up_proj`=nvfp4-g16; `mlp.down_proj`=nvfp4-g16 |
| layer 10 | linear_attention | `linear_attn.in_proj_qkv`=nvfp4-g16; `linear_attn.in_proj_z`=nvfp4-g16; `linear_attn.in_proj_b`=nvfp4-g16; `linear_attn.in_proj_a`=nvfp4-g16; `linear_attn.out_proj`=nvfp4-g16; `mlp.gate_proj`=nvfp4-g16; `mlp.up_proj`=nvfp4-g16; `mlp.down_proj`=nvfp4-g16 |
| layer 11 | full_attention | `self_attn.q_proj`=nvfp4-g16; `self_attn.k_proj`=nvfp4-g16; `self_attn.v_proj`=nvfp4-g16; `self_attn.o_proj`=nvfp4-g16; `mlp.gate_proj`=nvfp4-g16; `mlp.up_proj`=nvfp4-g16; `mlp.down_proj`=nvfp4-g16 |
| layer 12 | linear_attention | `linear_attn.in_proj_qkv`=nvfp4-g16; `linear_attn.in_proj_z`=nvfp4-g16; `linear_attn.in_proj_b`=nvfp4-g16; `linear_attn.in_proj_a`=nvfp4-g16; `linear_attn.out_proj`=nvfp4-g16; `mlp.gate_proj`=nvfp4-g16; `mlp.up_proj`=nvfp4-g16; `mlp.down_proj`=nvfp4-g16 |
| layer 13 | linear_attention | `linear_attn.in_proj_qkv`=nvfp4-g16; `linear_attn.in_proj_z`=nvfp4-g16; `linear_attn.in_proj_b`=nvfp4-g16; `linear_attn.in_proj_a`=nvfp4-g16; `linear_attn.out_proj`=nvfp4-g16; `mlp.gate_proj`=nvfp4-g16; `mlp.up_proj`=nvfp4-g16; `mlp.down_proj`=nvfp4-g16 |
| layer 14 | linear_attention | `linear_attn.in_proj_qkv`=nvfp4-g16; `linear_attn.in_proj_z`=nvfp4-g16; `linear_attn.in_proj_b`=nvfp4-g16; `linear_attn.in_proj_a`=nvfp4-g16; `linear_attn.out_proj`=nvfp4-g16; `mlp.gate_proj`=nvfp4-g16; `mlp.up_proj`=nvfp4-g16; `mlp.down_proj`=nvfp4-g16 |
| layer 15 | full_attention | `self_attn.q_proj`=nvfp4-g16; `self_attn.k_proj`=nvfp4-g16; `self_attn.v_proj`=nvfp4-g16; `self_attn.o_proj`=nvfp4-g16; `mlp.gate_proj`=nvfp4-g16; `mlp.up_proj`=nvfp4-g16; `mlp.down_proj`=nvfp4-g16 |
| layer 16 | linear_attention | `linear_attn.in_proj_qkv`=nvfp4-g16; `linear_attn.in_proj_z`=nvfp4-g16; `linear_attn.in_proj_b`=nvfp4-g16; `linear_attn.in_proj_a`=nvfp4-g16; `linear_attn.out_proj`=nvfp4-g16; `mlp.gate_proj`=nvfp4-g16; `mlp.up_proj`=nvfp4-g16; `mlp.down_proj`=nvfp4-g16 |
| layer 17 | linear_attention | `linear_attn.in_proj_qkv`=nvfp4-g16; `linear_attn.in_proj_z`=nvfp4-g16; `linear_attn.in_proj_b`=nvfp4-g16; `linear_attn.in_proj_a`=nvfp4-g16; `linear_attn.out_proj`=nvfp4-g16; `mlp.gate_proj`=nvfp4-g16; `mlp.up_proj`=nvfp4-g16; `mlp.down_proj`=nvfp4-g16 |
| layer 18 | linear_attention | `linear_attn.in_proj_qkv`=nvfp4-g16; `linear_attn.in_proj_z`=nvfp4-g16; `linear_attn.in_proj_b`=nvfp4-g16; `linear_attn.in_proj_a`=nvfp4-g16; `linear_attn.out_proj`=nvfp4-g16; `mlp.gate_proj`=nvfp4-g16; `mlp.up_proj`=nvfp4-g16; `mlp.down_proj`=nvfp4-g16 |
| layer 19 | full_attention | `self_attn.q_proj`=nvfp4-g16; `self_attn.k_proj`=nvfp4-g16; `self_attn.v_proj`=nvfp4-g16; `self_attn.o_proj`=nvfp4-g16; `mlp.gate_proj`=nvfp4-g16; `mlp.up_proj`=nvfp4-g16; `mlp.down_proj`=nvfp4-g16 |
| layer 20 | linear_attention | `linear_attn.in_proj_qkv`=nvfp4-g16; `linear_attn.in_proj_z`=nvfp4-g16; `linear_attn.in_proj_b`=nvfp4-g16; `linear_attn.in_proj_a`=nvfp4-g16; `linear_attn.out_proj`=nvfp4-g16; `mlp.gate_proj`=nvfp4-g16; `mlp.up_proj`=nvfp4-g16; `mlp.down_proj`=nvfp4-g16 |
| layer 21 | linear_attention | `linear_attn.in_proj_qkv`=nvfp4-g16; `linear_attn.in_proj_z`=nvfp4-g16; `linear_attn.in_proj_b`=nvfp4-g16; `linear_attn.in_proj_a`=nvfp4-g16; `linear_attn.out_proj`=nvfp4-g16; `mlp.gate_proj`=nvfp4-g16; `mlp.up_proj`=nvfp4-g16; `mlp.down_proj`=nvfp4-g16 |
| layer 22 | linear_attention | `linear_attn.in_proj_qkv`=nvfp4-g16; `linear_attn.in_proj_z`=nvfp4-g16; `linear_attn.in_proj_b`=nvfp4-g16; `linear_attn.in_proj_a`=nvfp4-g16; `linear_attn.out_proj`=nvfp4-g16; `mlp.gate_proj`=nvfp4-g16; `mlp.up_proj`=nvfp4-g16; `mlp.down_proj`=nvfp4-g16 |
| layer 23 | full_attention | `self_attn.q_proj`=nvfp4-g16; `self_attn.k_proj`=nvfp4-g16; `self_attn.v_proj`=nvfp4-g16; `self_attn.o_proj`=BF16*; `mlp.gate_proj`=nvfp4-g16; `mlp.up_proj`=nvfp4-g16; `mlp.down_proj`=4bit-g128* |


## 6. requested_quant 隔离（显式 fp16 请求模式）

- 源：`uniform-nvfp4-g16`；实际 source_dtype=`mlx-nvfp4-g16` 不变；requested_quant=fp16；effective_profile=profile=ane-fp16+cpu-fp32；weight_conversion=`mlx-nvfp4-g16-dequant-to-cpu-fp32-then-ane-fp16`。
- 冷 cache_key：`6a0d9fc4e4cb56abae82f4364018b07644ae66e04259f5d38c6e07f3e94f52f6`（与 original 模式的 cache_key 不同：True）；manifest requested_quant=fp16、source_dtype 一致；源目录只读不变。
- IndexSignature preimage：`GhostAneEmbed|index-signature-v1|model=wemm-embedding-omni-0.9b|dimensions=1024|normalization=bf16_prefix|weight_source_sha256=4de818484a6858a00f1fa333520bc616b50ec500e4cd9d068f772532a8d13e72|profile=ane-fp16+cpu-fp32|compute_units=privateANE+CPU|source_dtype=mlx-nvfp4-g16|requested_quant=fp16`
- fp16 请求 3 输入 × 5 维同源余弦最小值 0.999887756；与 original 模式输出最大绝对差 0.000000000；全部通过：True。日志 `t53b2-wemm-nvfp4-import.uniform-nvfp4-g16.fp16.log`。

## 7. 拒绝行为（派生副本；真实 CLI --pack-only，非零退出与诊断）

| 用例 | 输入/篡改 | 预期诊断 | 实际退出码 | 实际命中诊断 | 结果 | 日志 |
| --- | --- | --- | ---: | --- | --- | --- |
| `mode-mxfp3` | unknown mxfp3 mode rejected explicitly listing nvfp4 as supported | unsupported MLX quantization mode 'mxfp3', supported modes: affine, mxfp4, mxfp8, nvfp4 | 1 | True | PASS | `t53b2-wemm-nvfp4-import.reject-mode-mxfp3.log` |
| `nvfp4-bits-8` | nvfp4 default bits=8 rejected | nvfp4 requires bits=4, got bits=8 | 1 | True | PASS | `t53b2-wemm-nvfp4-import.reject-nvfp4-bits-8.log` |
| `nvfp4-group-32` | nvfp4 default group_size=32 rejected | nvfp4 requires group_size=16, got group_size=32 | 1 | True | PASS | `t53b2-wemm-nvfp4-import.reject-nvfp4-group-32.log` |
| `nvfp4-group-64` | nvfp4 default group_size=64 rejected | nvfp4 requires group_size=16, got group_size=64 | 1 | True | PASS | `t53b2-wemm-nvfp4-import.reject-nvfp4-group-64.log` |
| `global-scale-non-boolean` | non-boolean top-level global_scale rejected naming field | config.quantization.global_scale, must be a boolean | 1 | True | PASS | `t53b2-wemm-nvfp4-import.reject-global-scale-non-boolean.log` |
| `override-nvfp4-bits-8` | per-module nvfp4 override bits=8 rejected naming module | model.language_model.layers.0.mlp.gate_proj, nvfp4 requires bits=4, got bits=8 | 1 | True | PASS | `t53b2-wemm-nvfp4-import.reject-override-nvfp4-bits-8.log` |
| `override-nvfp4-group-32` | per-module nvfp4 override group_size=32 rejected naming module | model.language_model.layers.3.self_attn.q_proj, nvfp4 requires group_size=16, got group_size=32 | 1 | True | PASS | `t53b2-wemm-nvfp4-import.reject-override-nvfp4-group-32.log` |
| `override-mxfp4-global-scale-true` | per-module global_scale=true on mxfp4 override rejected naming module/field | model.language_model.layers.0.mlp.gate_proj.global_scale, only supported for MLX nvfp4, mode is 'mxfp4' | 1 | True | PASS | `t53b2-wemm-nvfp4-import.reject-override-mxfp4-global-scale-true.log` |
| `override-affine-global-scale-true` | per-module global_scale=true on affine override rejected naming module/field | model.language_model.layers.0.mlp.gate_proj.global_scale, only supported for MLX nvfp4, mode is 'affine' | 1 | True | PASS | `t53b2-wemm-nvfp4-import.reject-override-affine-global-scale-true.log` |
| `override-unknown-field` | unknown field on nvfp4 override rejected listing expected fields | model.language_model.layers.0.mlp.gate_proj, unsupported field 'scale_encoding', expected bits, group_size, mode, global_scale | 1 | True | PASS | `t53b2-wemm-nvfp4-import.reject-override-unknown-field.log` |
| `unknown-module` | unknown per-module override key rejected | typo_proj, not a WeMM text-trunk quantizable module | 1 | True | PASS | `t53b2-wemm-nvfp4-import.reject-unknown-module.log` |
| `quant-method-bitsandbytes` | non-MLX quant_method=bitsandbytes rejected | quant_method, must be "mlx" or "affine" | 1 | True | PASS | `t53b2-wemm-nvfp4-import.reject-quant-method-bitsandbytes.log` |
| `alias-disagree` | quantization and quantization_config disagreement rejected | disagree | 1 | True | PASS | `t53b2-wemm-nvfp4-import.reject-alias-disagree.log` |
| `missing-quantization-settings` | NVFP4 U32 tensors without MLX quantization settings rejected clearly | packed U32 dtype, no MLX affine quantization settings | 1 | True | PASS | `t53b2-wemm-nvfp4-import.reject-missing-quantization-settings.log` |
| `stray-stats-disabled` | stray scales/global_scale for a config-disabled NVFP4 module rejected | model.language_model.embed_tokens, stray MLX NVFP4 stats, not quantized by config.quantization | 1 | True | PASS | `t53b2-wemm-nvfp4-import.reject-stray-stats-disabled.log` |
| `missing-scales` | NVFP4 module missing .scales tensor rejected naming tensor/expected encoding | model.language_model.layers.0.mlp.gate_proj.scales, missing tensor, U8 FP8 E4M3FN group scale bytes required | 1 | True | PASS | `t53b2-wemm-nvfp4-import.reject-missing-scales.log` |
| `missing-weight` | NVFP4 module missing .weight tensor rejected naming tensor | model.language_model.layers.3.self_attn.q_proj.weight, missing tensor, packed U32 weight required | 1 | True | PASS | `t53b2-wemm-nvfp4-import.reject-missing-weight.log` |
| `unexpected-biases` | unexpected .biases tensor on plain NVFP4 module rejected explicitly | model.language_model.layers.0.mlp.gate_proj.biases, unexpected biases tensor, nvfp4 mode carries no biases | 1 | True | PASS | `t53b2-wemm-nvfp4-import.reject-unexpected-biases.log` |
| `unexpected-global-scale` | unexpected .global_scale tensor on plain NVFP4 module rejected explicitly | model.language_model.layers.0.mlp.gate_proj.global_scale, unexpected global_scale tensor, does not enable global_scale | 1 | True | PASS | `t53b2-wemm-nvfp4-import.reject-unexpected-global-scale.log` |
| `missing-global-scale` | NVFP4 rule global_scale=true but scalar tensor missing rejected naming tensor | model.language_model.layers.0.mlp.gate_proj.global_scale, missing tensor, F32 scalar global_scale required | 1 | True | PASS | `t53b2-wemm-nvfp4-import.reject-missing-global-scale.log` |
| `wrong-global-scale-dtype` | NVFP4 global_scale dtype F16 rejected naming expected F32 | model.language_model.layers.0.mlp.gate_proj.global_scale, has dtype 'F16', expected F32 scalar global_scale | 1 | True | PASS | `t53b2-wemm-nvfp4-import.reject-wrong-global-scale-dtype.log` |
| `wrong-global-scale-shape` | NVFP4 global_scale non-scalar shape [1] rejected naming expected [] scalar F32 | model.language_model.layers.0.mlp.gate_proj.global_scale, has shape [1], expected [] scalar F32 (4 bytes) | 1 | True | PASS | `t53b2-wemm-nvfp4-import.reject-wrong-global-scale-shape.log` |
| `wrong-scales-shape-group-32` | NVFP4 group scales shaped for group_size=32 ([3584,32]) rejected with expected [3584,64] | model.language_model.layers.0.mlp.gate_proj.scales, has shape [3584, 32], expected [3584, 64] | 1 | True | PASS | `t53b2-wemm-nvfp4-import.reject-wrong-scales-shape-group-32.log` |
| `wrong-scales-dtype` | NVFP4 group scales dtype F32 rejected naming expected U8 FP8 E4M3FN bytes | model.language_model.layers.0.mlp.gate_proj.scales, has dtype 'F32', expected U8 FP8 E4M3FN group scale bytes | 1 | True | PASS | `t53b2-wemm-nvfp4-import.reject-wrong-scales-dtype.log` |
| `wrong-weight-dtype` | NVFP4 weight dtype U16 rejected naming expected U32 | model.language_model.layers.0.mlp.gate_proj.weight, has dtype 'U16', expected U32 packed uint32 | 1 | True | PASS | `t53b2-wemm-nvfp4-import.reject-wrong-weight-dtype.log` |
| `wrong-weight-shape` | NVFP4 packed weight shape inconsistent with canonical logical [3584,1024] rejected | model.language_model.layers.0.mlp.gate_proj.weight, has shape [3584, 64], expected logical [3584, 1024] | 1 | True | PASS | `t53b2-wemm-nvfp4-import.reject-wrong-weight-shape.log` |
| `missing-high-precision` | missing high-precision A_log tensor rejected naming tensor | model.language_model.layers.0.linear_attn.A_log, missing tensor | 1 | True | PASS | `t53b2-wemm-nvfp4-import.reject-missing-high-precision.log` |
| `non-text-tensor` | non-text tensor in NVFP4 text package rejected with scope diagnostic | unsupported non-text tensor, model.visual.blocks.0.attn.qkv.weight | 1 | True | PASS | `t53b2-wemm-nvfp4-import.reject-non-text-tensor.log` |
| `invalid-e4m3fn-scale-nan-7f` | NVFP4 group scale E4M3FN NaN code 0x7F rejected locating row/group | model.language_model.layers.0.mlp.gate_proj.scales, invalid E4M3FN NaN scale code 0x7F, row 0 group 0 | 1 | True | PASS | `t53b2-wemm-nvfp4-import.reject-invalid-e4m3fn-scale-nan-7f.log` |
| `invalid-e4m3fn-scale-nan-ff` | NVFP4 group scale E4M3FN NaN code 0xFF rejected locating row/group | model.language_model.layers.0.mlp.gate_proj.scales, invalid E4M3FN NaN scale code 0xFF, row 0 group 1 | 1 | True | PASS | `t53b2-wemm-nvfp4-import.reject-invalid-e4m3fn-scale-nan-ff.log` |
| `invalid-global-scale-zero` | NVFP4 global_scale zero rejected naming finite positive requirement | model.language_model.layers.0.mlp.gate_proj.global_scale, must be a finite positive float32 scalar | 1 | True | PASS | `t53b2-wemm-nvfp4-import.reject-invalid-global-scale-zero.log` |
| `invalid-global-scale-negative` | NVFP4 global_scale negative rejected naming finite positive requirement | model.language_model.layers.0.mlp.gate_proj.global_scale, must be a finite positive float32 scalar | 1 | True | PASS | `t53b2-wemm-nvfp4-import.reject-invalid-global-scale-negative.log` |
| `invalid-global-scale-nan` | NVFP4 global_scale NaN rejected naming finite positive requirement | model.language_model.layers.0.mlp.gate_proj.global_scale, must be a finite positive float32 scalar | 1 | True | PASS | `t53b2-wemm-nvfp4-import.reject-invalid-global-scale-nan.log` |
| `invalid-global-scale-inf` | NVFP4 global_scale +inf rejected naming finite positive requirement | model.language_model.layers.0.mlp.gate_proj.global_scale, must be a finite positive float32 scalar | 1 | True | PASS | `t53b2-wemm-nvfp4-import.reject-invalid-global-scale-inf.log` |
| `missing-tokenizer` | missing tokenizer.json rejected with diagnostic | missing 'tokenizer.json' | 1 | True | PASS | `t53b2-wemm-nvfp4-import.reject-missing-tokenizer.log` |
| `missing-model` | missing model.safetensors rejected with diagnostic | missing 'model.safetensors' | 1 | True | PASS | `t53b2-wemm-nvfp4-import.reject-missing-model.log` |

- 拒绝场景覆盖：nvfp4/mxfp3 模式诊断、nvfp4 bits=4/group_size=16 错配、逐模块 nvfp4 bits/group_size 错配、global_scale 非布尔字段、mxfp4/affine 覆盖上 global_scale=true、未知覆盖字段、未知模块键、quant_method、别名冲突、缺失量化配置、禁用模块残留 scales（stray MLX NVFP4 stats）、缺 .scales/.weight、plain NVFP4 意外 .biases/.global_scale、启用 global_scale 规则但缺标量 F32 global_scale、global_scale dtype F16、形状 [1] 非标量、group_size=32 错造 scales 形状 [3584,32]（应 [3584,64]）、scales dtype F32、weight dtype U16、weight 形状不符、缺高精度张量、非文本张量、组尺度 E4M3FN NaN 码 0x7F/0xFF（row 0 group 0/1）、global_scale 为 0/-1/NaN/+inf、缺 tokenizer/model。
- 拒绝场景仅在 /tmp 派生副本（symlink 或稀疏头/负载补丁副本）上运行；只读源目录前后快照一致。

## 8. 自动化测试与可重放命令

- T53b2 专用纯单测 `./build/wemm_mlx_nvfp4_source_tests`：93 checks / 0 failures / exit 0（T18b NVFP4 9 例夹具整矩阵与逐行解码覆盖 plain 与 global_scale、混合 nvfp4/mxfp4/mxfp8/affine/false、组尺度/全局尺度诊断与结构拒绝、source_dtype IndexSignature 5 维隔离、cache key/index 隔离）；日志副本 `t53b2-wemm-nvfp4-import.unit-tests.txt`。
- T27/T53b1/T53b2 共享 `./build/wemm_mlx_source_tests`：94 checks / 0 failures / exit 0（T17 affine 21 例回归、T53b1 MXFP 解析回归、T53b2 NVFP4/global_scale 解析与混合覆盖、IndexSignature）；日志副本 `t53b2-wemm-nvfp4-import.parser-unit-tests.txt`。
- 真实进程黑盒 `./build/wemm_mlx_nvfp4_blackbox_tests`：169 checks / 0 failures / exit 0。日志副本 `t53b2-wemm-nvfp4-import.blackbox-tests.txt`。
- 离线派生拒绝重放 --rejections-only：97 checks / exit 0；日志 `t53b2-wemm-nvfp4-import.rejections-tests.txt`。
- T53b1 MXFP 回归 wemm_mlx_mxfp_blackbox_tests --rejections-only：87 checks / exit 0（含更新后的 nvfp4 支持诊断与 stale biases 载荷诊断）；日志 `t53b2-wemm-nvfp4-import.t53b1-rejections-tests.txt`。
- T27 回归 wemm_mlx_blackbox_tests --rejections-only：39 checks / exit 0；日志 `t53b2-wemm-nvfp4-import.t27-rejections-tests.txt`。
- 回归纯单测 `./build/wemm_mlx_mxfp_source_tests`：70 checks / 0 failures / exit 0。
- 回归纯单测 `./build/model_metadata_tests`：147 checks / 0 failures / exit 0。
- 回归纯单测 `./build/gemma_mlx_converter_tests`：108 checks / 0 failures / exit 0。
- 回归纯单测 `./build/ane_quant_tests`：166 checks / 0 failures / exit 0。
- 生成源（外部 MLX 0.33.0 环境，不入构建/运行路径）：`/Volumes/外挂/cache/t17-mlx-venv/bin/python -B tools/t53b2_reference/build_mlx_sources.py --official-dir /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official --out-dir /Volumes/外挂/cache/wemm-mlx-nvfp4`。
- 生成参考（外部官方 PyTorch CPU FP32 环境）：`/Volumes/外挂/cache/wemm-ref-venv/bin/python -B tools/t53b2_reference/generate_reference.py --official-dir /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official --sources-manifest /Volumes/外挂/cache/wemm-mlx-nvfp4/manifest.json --official-reference-dir tools/wemm_reference/references/WeMM-Embedding-Omni-0.9B --out tools/t53b2_reference/references/WeMM-Embedding-Omni-0.9B/mlx_nvfp4_cases.json`。
- 采集真实进程证据：`python3 -B tools/t53b2_reference/collect_evidence.py --exe build/ghost-ane-embed --sources-manifest /Volumes/外挂/cache/wemm-mlx-nvfp4/manifest.json --reference tools/t53b2_reference/references/WeMM-Embedding-Omni-0.9B/mlx_nvfp4_cases.json --cache-dir /Volumes/外挂/cache/ghostane-t53b2-cache --home-dir /tmp/ghostane-t53b2-home --tmp-dir /tmp/ghostane-t53b2-tmp --out-dir docs/evidence --prefix t53b2-wemm-nvfp4-import`。
- 证据 JSON：`t53b2-wemm-nvfp4-import.json`（含完整实际向量、逐项预期、日志/清单/源代码路径）；原始日志、manifest 副本、IOReg、otool、源快照与拒绝日志均在同目录。

## 9. 结论与未决边界

- 三个只读 MLX WeMM 文本包（uniform-nvfp4-g16 plain、uniform-nvfp4-g16-global-scale、mixed-overrides）通过真实进程 CLI/HTTP：组尺度与全局尺度分别校验、逐模块布局与 manifest 核对、96 核私有 ANE FP16 缓存与 5 维 bf16_prefix IndexSignature 按 source_dtype 隔离、同源 CPU FP32 反量化参考余弦 ≥0.995、冷热复用与源只读不变全部满足；派生异常（含 E4M3FN NaN 组尺度与非法 global_scale）均显式拒绝。
- 未决边界：NVFP4/plain/global_scale/mixed 对官方高精度向量的余弦（约 0.960/0.969/0.968）是量化自身损失，仅作对照记录；验收以同源 CPU FP32 反量化参考为准。真实 ANE 执行结果以本次采集为准；媒体塔、长上下文/批量、动态 MoE、生成、远程媒体下载与宿主集成不在本单。

