# T53b1 WeMM MXFP4 与 MXFP8 导入证据（真实 WeMM 私有 ANE 服务，零 Python 原生反量化）

- 工单：Ghost233/GhostAneEmbed#72 [T53b1] WeMM MXFP4 与 MXFP8 导入 (父项 Ghost233/Ghost233HomeRepo#13)
- 分支：`issue/72-t53b1-wemm-mxfp-import`（隔离 worktree，未自行提交，由 lead 统一核验/合入）
- 采集时间（UTC）：2026-12-19T02:59:50Z；采集耗时：99.859 s
- 主机：arm64 / macOS-27.2.1-arm64-arm-64bit / hw.model=Mac17,8 / macOS 27.2.1 / 内存 68719476736 字节
- 引擎 binary：`/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t53b1-wemm-mxfp-import/build/ghost-ane-embed`，SHA-256 `0fd994814ea797cec0c2f082f829677132b44d215605be705d84842fe1a4190a`；`otool -L` 见 `t53b1-wemm-mxfp-import.otool-L.txt`，contains_python=False、links_AppleNeuralEngine=False。运行时零 Python/MLX 依赖；Python 仅用于外部源生成、参考生成与证据采集。
- 外部证据采集器：`tools/t53b1_reference/collect_evidence.py`（仅 Python 标准库驱动真实进程与 HTTP；不进入构建/运行路径）。

## 1. 输入版本、配置与只读性

- 官方源：`tencent/WeMM-Embedding-Omni-0.9B` @ `tencent/WeMM-Embedding-Omni-0.9B@027287f57de3d701f73361bfd35a141c997ebd81`，只读 `/Volumes/外挂/cache/wemm-embedding-omni-0.9B-official`；官方参考基线 T19 `tools/wemm_reference/references/WeMM-Embedding-Omni-0.9B`。
- 官方输入 SHA-256：
  - `config.json`: `10311c0ed6d37e1f48528f5b16bcf23166bd9b26bbb0c1797747948bdf696939`
  - `config_sentence_transformers.json`: `e6b3f196dca5c86a1d19bf9b60c1171793bd383ce2b4587701228ac8c0d37e87`
  - `model.safetensors`: `31da1f3998c44fb90a5bcd4ae3be6c99ccfbaa96f36fb33f928cc52b91d93e34`
  - `tokenizer.json`: `40e444c744512f423da4c8443c47c21e22ff76056ba4e9796a81c04c13a9daf0`
- 只读测试用 WeMM MLX MXFP 源目录（不入库，位于 `/Volumes/外挂/cache/wemm-mlx-mxfp/`，文件 0444 / 目录 0555）：生成器 `tools/t53b1_reference/build_mlx_sources.py`（外部 MLX 0.33.0 的 `mx.quantize(..., mode="mxfp4"|"mxfp8"|"affine")`，原始 BF16 权重直接量化；model.safetensors 头 `__metadata__={"format":"mlx"}`，只含 320 个文本主干逻辑张量。MXFP4/MXFP8 输出 U32 打包 weight + U8 UE8M0 共享尺度 scales（每 32 列一个尺度，无 biases）；affine 覆盖输出 U32 weight + BF16 scales/biases。源清单 SHA-256 `95f59a5987baf98c3e012b8b246a2b6d646527fe47abaf12c42d2a0ddbf518aa`。
- 源目录快照（inode/mode/bytes/mtime_ns/SHA-256，前后逐项一致）见 `t53b1-wemm-mxfp-import.source-stat-before.txt` / `t53b1-wemm-mxfp-import.source-stat-after.txt`；全部只读源前后一致：{'mixed-overrides': True, 'uniform-mxfp4-g32': True, 'uniform-mxfp8-g32': True}。
- 结构口径：WeMM-Embedding-Omni-0.9B 文本主干（WeMMEmbeddingOmniModel / qwen3_5_text），hidden 1024、24 层（18 层 GDN linear_attention + 6 层 gated full_attention）、intermediate 3584、vocab 248078、embedding_token_id=248077、pooling=last + pooling_normalization=bf16_prefix、MRL [64,128,256,512,1024]、短文本桶 64 token。
- 量化配置：config.json 的 quantization（与等值 quantization_config 别名）；支持 affine（bits 2/3/4/5/6/8、group_size 32/64/128）、mxfp4（bits=4、group_size=32）、mxfp8（bits=8、group_size=32）；逐模块覆盖支持 false（保留高精度 BF16 权重）、true（使用默认）与对象（bits/group_size/mode 可混合 mxfp4/mxfp8/affine），nvfp4 与未知模式明确拒绝。187 个可量化文本模块 = model.language_model.embed_tokens + 每层 GDN 5 个线性投影（in_proj_qkv/z/b/a、out_proj）或全注意力 4 个（q/k/v/o）+ 每层 MLP gate/up/down；1D 归一化/A_log/dt_bias、3D conv1d 保留 BF16 高精度。
- 实际执行档位：requested_quant=original（另有显式 fp16 隔离验证）；effective_profile=profile=ane-fp16+cpu-fp32；source_dtype / weight_conversion 逐源：`mlx-mxfp-mixed` → `mlx-mxfp-mixed-dequant-to-cpu-fp32-then-ane-fp16`；`mlx-mxfp4-g32` → `mlx-mxfp4-g32-dequant-to-cpu-fp32-then-ane-fp16`；`mlx-mxfp8-g32` → `mlx-mxfp8-g32-dequant-to-cpu-fp32-then-ane-fp16`。主干实际使用私有 ANE FP16 kernel（24 层 × 4 = 96 次/请求），GDN 递推/卷积、softmax/RoPE/RMSNorm、token embedding 查表与 bf16_prefix 池化保持 CPU FP32。
- 范围边界：T53b1 聚焦 WeMM-Embedding-Omni-0.9B 的 MLX MXFP4/MXFP8/混合文本包导入，保留原生 24 层私有 ANE 执行与 bf16_prefix MRL（64/128/256/512/1024）；MLX 源中的视觉/听觉塔张量明确拒绝；不包含动态 MoE、生成、远程媒体下载与宿主集成。

## 2. 独立参考与验收口径

- 同源 CPU FP32 反量化参考（门槛）：`same-source-cpu-fp32-dequantized-pytorch`。独立 numpy CPU FP32 按 OCP 语义反量化同一 MXFP/affine 源：mxfp4 每字节 LSB-first 两个 E2M1 码、mxfp8 每字节一个 E4M3FN 码、每 32 个连续输入列共享一个 U8 UE8M0 尺度 2^(s-127)（s=0 为 2^-127，0xFF 拒绝），无 biases；affine 覆盖按 T17 连续小端位流 q*scale+bias（BF16 scales/biases 精确扩展 FP32）。替换官方 PyTorch `2.14.1` + transformers `5.11.0` 模型文本权重后在 CPU FP32 运行官方前向与 bf16_prefix 池化。参考文件 `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t53b1-wemm-mxfp-import/tools/t53b1_reference/references/WeMM-Embedding-Omni-0.9B/mlx_mxfp_cases.json`（SHA-256 `ce26b99c894f43fa62280ad75ec402b3eddf62cb328f0fd549488579f5f526a0`）。
- 官方 FP32 基线自检对已存 T19 参考向量最小余弦：1.000000000（覆盖 3 输入 × 5 维）。
- 验收门限：每个正式源、每条输入、每个输出维度：有限值、L2 范数 |norm-1| ≤ 0.005、同源 CPU FP32 反量化参考余弦 ≥ 0.995、token 数精确一致、返回字段与 5 维 IndexSignature 一致。官方高精度参考余弦仅作对照记录，不作已量化源门槛（MXFP4/mixed 相对高精度源本身有量化损失）。
- 超长/媒体/批量等不属于 T53b1 文本包范围；既有 WeMM 任务前缀与 MRL 语义由回归测试保持。

## 3. 正式源逐项验收（真实进程冷启动 + 热缓存重启）

| 源 | source_dtype | 配置量化/高精度模块 | 实际 schemes | 冷就绪 ms | 热就绪 ms | weight_prepare 冷/热 ms | ANE compile 冷/热 ms | 冷 cache_key | 热 cache_hit | 同源余弦 min 冷 / 热 | 冷热 max diff | manifest/index 不变 | 源只读不变 | 结果 |
| --- | --- | --- | --- | ---: | ---: | --- | --- | --- | --- | ---: | ---: | --- | --- | --- |
| `uniform-mxfp4-g32` | `mlx-mxfp4-g32` | 187 / 0 | mxfp4-g32×187 | 7824.0 | 7919.4 | 1749.0 / 1572.5 | 4641.6 / 5389.1 | `4538cbb9db50ef3c…` | True | 0.999900404 / 0.999900404 | 0.000000000 | True / True | True | **PASS** |
| `uniform-mxfp8-g32` | `mlx-mxfp8-g32` | 187 / 0 | mxfp8-g32×187 | 12692.8 | 15752.4 | 2088.4 / 2785.4 | 7564.5 / 10179.7 | `28fbeb9fb1bd2e72…` | True | 0.999879348 / 0.999879348 | 0.000000000 | True / True | True | **PASS** |
| `mixed-overrides` | `mlx-mxfp-mixed` | 183 / 4 | 4bit-g128×1, 4bit-g32×2, 4bit-g64×1, 8bit-g128×3, mxfp4-g32×172, mxfp8-g32×4 | 13352.9 | 11418.7 | 3258.6 / 2018.1 | 7452.5 / 7686.8 | `4af0e3b0fc456abb…` | True | 0.999857313 / 0.999857313 | 0.000000000 | True / True | True | **PASS** |

- 冷启动每个源均观测到 HTTP 503 loading 后转为 200 ok；热启动复用同一 source_dtype 隔离的 prepared FP16 缓存（cache_hit=true、weights_hash_ms=0.0，96 个 FP16 blob 尺寸/manifest/index 字节不变），本进程仍按设计重新编译/加载私有 ANE in-memory model。
- 每个源 /props 与 /v1/models 记录 requested_quant=original、source_dtype、effective_profile=profile=ane-fp16+cpu-fp32、weight_conversion、weight_source_files 只读文件 SHA-256；5 个 MRL 维度 IndexSignature 逐维按含 source_dtype 的 preimage 独立重算一致，且与 BF16 / 其他 source_dtype 签名不同。
- 缓存键包含 format_version/config SHA/weights SHA/bucket/profile/requested_quant/source_dtype（96 核私有 ANE FP16 缓存目录沿用 wemm-ane-fp16-repack-v3）；index 文件身份包含模型路径 + requested_quant + source_dtype；manifest 记录 source_dtype、默认 mode/bits/group_size、逐模块 mode/bits/group_size 与 high_precision_modules，format=mlx-mxfp（含任一 MXFP 模块）。
- 执行分布、准备与延迟记录：每源日志保存 wemm ANE trunk prepared:（weight_prepare/ane_compile/ane_load/total/peak_rss/cache 字段）与 wemm kernel 96 行；uniform-mxfp4-g32 在热启动后额外执行 30 次真实 HTTP 请求并采集 IOReg（其他源表中显示 —）。

| 源 | 冷 total_prepare ms | 冷 peak RSS MB | 热 total_prepare ms | 热 peak RSS MB | 热 workload 请求数 | 热 p50 ms | 热 p95 ms | 热 max ms | IOReg pid 归属 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `uniform-mxfp4-g32` | 7776.4 | 609.8 | 7861.4 | 375.5 | 30 | 54.698 | 90.5293 | 90.735 | True |
| `uniform-mxfp8-g32` | 11605.9 | 1099.4 | 14797.9 | 1020.3 | — | — | — | — | — |
| `mixed-overrides` | 13227.8 | 585.7 | 11332.0 | 322.0 | — | — | — | — | — |

## 4. 正式源逐项参考对照（输入、预期、实际；冷/热一致）

### uniform-mxfp4-g32（`mlx-mxfp4-g32`，187 个量化模块 + 0 个高精度模块）

| case | 输入 | 维度 | token 预期/实际 | 有限 | L2 范数 | 同源 CPU FP32 余弦（≥0.995） | 官方高精度余弦（对照） | max abs vs 同源 | 结果 |
| --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: | --- |
| `text-en-basic` | hello world | 1024 | 7/7 | True | 1.000044724 | **0.999916064** | 0.948078384 | 0.001464844 | PASS |
| `text-en-basic` | hello world | 64 | 7/7 | True | 0.999297755 | **0.999969350** | 0.972910999 | 0.002929687 | PASS |
| `text-en-basic` | hello world | 128 | 7/7 | True | 0.999952295 | **0.999938925** | 0.963980686 | 0.002441407 | PASS |
| `text-en-basic` | hello world | 256 | 7/7 | True | 0.999976718 | **0.999924922** | 0.957594131 | 0.002014160 | PASS |
| `text-en-basic` | hello world | 512 | 7/7 | True | 0.999846008 | **0.999916206** | 0.953028456 | 0.001953126 | PASS |
| `text-zh-basic` | 微信多模态嵌入模型 | 1024 | 11/11 | True | 0.999772952 | **0.999933229** | 0.965049318 | 0.001953126 | PASS |
| `text-zh-basic` | 微信多模态嵌入模型 | 64 | 11/11 | True | 1.000132452 | **0.999973201** | 0.985143777 | 0.001953125 | PASS |
| `text-zh-basic` | 微信多模态嵌入模型 | 128 | 11/11 | True | 0.999640508 | **0.999964845** | 0.982544652 | 0.001953125 | PASS |
| `text-zh-basic` | 微信多模态嵌入模型 | 256 | 11/11 | True | 0.999774140 | **0.999951858** | 0.974996814 | 0.001953125 | PASS |
| `text-zh-basic` | 微信多模态嵌入模型 | 512 | 11/11 | True | 1.000087999 | **0.999941801** | 0.969731072 | 0.001953125 | PASS |
| `text-mixed-short` | GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。 | 1024 | 24/24 | True | 0.999907190 | **0.999900404** | 0.955884980 | 0.001953124 | PASS |
| `text-mixed-short` | GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。 | 64 | 24/24 | True | 1.000307333 | **0.999939905** | 0.974019967 | 0.003074646 | PASS |
| `text-mixed-short` | GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。 | 128 | 24/24 | True | 0.999961022 | **0.999917652** | 0.970077661 | 0.002929688 | PASS |
| `text-mixed-short` | GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。 | 256 | 24/24 | True | 1.000350686 | **0.999912589** | 0.964040698 | 0.002441406 | PASS |
| `text-mixed-short` | GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。 | 512 | 24/24 | True | 1.000300236 | **0.999904325** | 0.958690738 | 0.002197266 | PASS |

- 冷/热输出最大绝对差：0.000000000；热向量对同源参考最小余弦：0.999900404；热 manifest/index 字节不变：True/True；热 cache_hit=True。

### uniform-mxfp8-g32（`mlx-mxfp8-g32`，187 个量化模块 + 0 个高精度模块）

| case | 输入 | 维度 | token 预期/实际 | 有限 | L2 范数 | 同源 CPU FP32 余弦（≥0.995） | 官方高精度余弦（对照） | max abs vs 同源 | 结果 |
| --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: | --- |
| `text-en-basic` | hello world | 1024 | 7/7 | True | 1.000330771 | **0.999879348** | 0.997888343 | 0.001708984 | PASS |
| `text-en-basic` | hello world | 64 | 7/7 | True | 1.000125986 | **0.999954932** | 0.999021670 | 0.002929688 | PASS |
| `text-en-basic` | hello world | 128 | 7/7 | True | 1.000413583 | **0.999935505** | 0.998644026 | 0.002929688 | PASS |
| `text-en-basic` | hello world | 256 | 7/7 | True | 1.000214915 | **0.999903533** | 0.998256409 | 0.002929688 | PASS |
| `text-en-basic` | hello world | 512 | 7/7 | True | 1.000031444 | **0.999890662** | 0.997985365 | 0.001953125 | PASS |
| `text-zh-basic` | 微信多模态嵌入模型 | 1024 | 11/11 | True | 1.000141975 | **0.999902493** | 0.998278453 | 0.001953125 | PASS |
| `text-zh-basic` | 微信多模态嵌入模型 | 64 | 11/11 | True | 0.999604746 | **0.999958049** | 0.999343479 | 0.002929687 | PASS |
| `text-zh-basic` | 微信多模态嵌入模型 | 128 | 11/11 | True | 1.000094733 | **0.999941175** | 0.999076835 | 0.002441407 | PASS |
| `text-zh-basic` | 微信多模态嵌入模型 | 256 | 11/11 | True | 0.999405660 | **0.999915521** | 0.998648188 | 0.002136230 | PASS |
| `text-zh-basic` | 微信多模态嵌入模型 | 512 | 11/11 | True | 1.000241742 | **0.999914191** | 0.998421906 | 0.001953125 | PASS |
| `text-mixed-short` | GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。 | 1024 | 24/24 | True | 1.000036826 | **0.999901813** | 0.997081871 | 0.001770020 | PASS |
| `text-mixed-short` | GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。 | 64 | 24/24 | True | 1.000268066 | **0.999936629** | 0.998021797 | 0.004028320 | PASS |
| `text-mixed-short` | GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。 | 128 | 24/24 | True | 0.999400668 | **0.999921010** | 0.997686768 | 0.003295898 | PASS |
| `text-mixed-short` | GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。 | 256 | 24/24 | True | 1.000281819 | **0.999913130** | 0.997513281 | 0.002807617 | PASS |
| `text-mixed-short` | GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。 | 512 | 24/24 | True | 1.000110383 | **0.999905283** | 0.997169471 | 0.002197266 | PASS |

- 冷/热输出最大绝对差：0.000000000；热向量对同源参考最小余弦：0.999879348；热 manifest/index 字节不变：True/True；热 cache_hit=True。

### mixed-overrides（`mlx-mxfp-mixed`，183 个量化模块 + 4 个高精度模块）

| case | 输入 | 维度 | token 预期/实际 | 有限 | L2 范数 | 同源 CPU FP32 余弦（≥0.995） | 官方高精度余弦（对照） | max abs vs 同源 | 结果 |
| --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: | --- |
| `text-en-basic` | hello world | 1024 | 7/7 | True | 0.999767733 | **0.999857313** | 0.967509119 | 0.002929688 | PASS |
| `text-en-basic` | hello world | 64 | 7/7 | True | 1.000089208 | **0.999923829** | 0.984415917 | 0.003906250 | PASS |
| `text-en-basic` | hello world | 128 | 7/7 | True | 0.999393545 | **0.999905040** | 0.977226756 | 0.003906250 | PASS |
| `text-en-basic` | hello world | 256 | 7/7 | True | 1.000092131 | **0.999887968** | 0.974614602 | 0.002441406 | PASS |
| `text-en-basic` | hello world | 512 | 7/7 | True | 0.999980107 | **0.999868610** | 0.969682983 | 0.002929688 | PASS |
| `text-zh-basic` | 微信多模态嵌入模型 | 1024 | 11/11 | True | 0.999753980 | **0.999925573** | 0.971551877 | 0.001953125 | PASS |
| `text-zh-basic` | 微信多模态嵌入模型 | 64 | 11/11 | True | 1.000157609 | **0.999965122** | 0.987571006 | 0.002929688 | PASS |
| `text-zh-basic` | 微信多模态嵌入模型 | 128 | 11/11 | True | 0.999776565 | **0.999955522** | 0.984004799 | 0.003906250 | PASS |
| `text-zh-basic` | 微信多模态嵌入模型 | 256 | 11/11 | True | 1.000239971 | **0.999936193** | 0.977563791 | 0.002441406 | PASS |
| `text-zh-basic` | 微信多模态嵌入模型 | 512 | 11/11 | True | 0.999759037 | **0.999931558** | 0.975233696 | 0.001953125 | PASS |
| `text-mixed-short` | GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。 | 1024 | 24/24 | True | 1.000007706 | **0.999908852** | 0.963198490 | 0.001586914 | PASS |
| `text-mixed-short` | GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。 | 64 | 24/24 | True | 0.999589013 | **0.999967400** | 0.981705684 | 0.002929687 | PASS |
| `text-mixed-short` | GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。 | 128 | 24/24 | True | 1.000125796 | **0.999948425** | 0.974815125 | 0.002441406 | PASS |
| `text-mixed-short` | GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。 | 256 | 24/24 | True | 0.999756871 | **0.999926914** | 0.970182561 | 0.002441406 | PASS |
| `text-mixed-short` | GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。 | 512 | 24/24 | True | 1.000227095 | **0.999921112** | 0.965285302 | 0.001708984 | PASS |

- 冷/热输出最大绝对差：0.000000000；热向量对同源参考最小余弦：0.999857313；热 manifest/index 字节不变：True/True；热 cache_hit=True。

## 5. 逐层布局与混合模块核对（配置 vs manifest）

- 每个正式源的 manifest quantization 已独立与源 config.json 推导结果核对：默认 mode/bits/group_size、逐模块有效 mode/bits/group_size、量化模块集合、高精度模块集合与 format/source_dtype 全部一致；manifest 副本见 `t53b1-wemm-mxfp-import.<源>.cold.manifest.json`。
- 逐源 schemes：`uniform-mxfp4-g32` → `mlx-mxfp4-g32` mxfp4-g32×187；`uniform-mxfp8-g32` → `mlx-mxfp8-g32` mxfp8-g32×187；`mixed-overrides` → `mlx-mxfp-mixed` 4bit-g128×1, 4bit-g32×2, 4bit-g64×1, 8bit-g128×3, mxfp4-g32×172, mxfp8-g32×4。

mixed-overrides（默认 mxfp4-g32；逐模块 false/true/对象覆盖：mxfp8 4 个、affine 7 个、mxfp4 172 个、高精度保留 4 个）逐层实际布局（* = config.quantization 显式覆盖）：

| 层/范围 | 类型 | 实际精度布局（逐模块） |
| --- | --- | --- |
| global | — | `model.language_model.embed_tokens`=BF16（override） |
| layer 0 | linear_attention | `linear_attn.in_proj_qkv`=mxfp8-g32*; `linear_attn.in_proj_z`=8bit-g128*; `linear_attn.in_proj_b`=mxfp8-g32*; `linear_attn.in_proj_a`=BF16*; `linear_attn.out_proj`=4bit-g32*; `mlp.gate_proj`=4bit-g64*; `mlp.up_proj`=mxfp4-g32*; `mlp.down_proj`=8bit-g128* |
| layer 1 | linear_attention | `linear_attn.in_proj_qkv`=mxfp4-g32; `linear_attn.in_proj_z`=mxfp4-g32; `linear_attn.in_proj_b`=mxfp4-g32; `linear_attn.in_proj_a`=mxfp4-g32; `linear_attn.out_proj`=mxfp4-g32; `mlp.gate_proj`=mxfp8-g32*; `mlp.up_proj`=mxfp4-g32; `mlp.down_proj`=mxfp4-g32 |
| layer 2 | linear_attention | `linear_attn.in_proj_qkv`=mxfp4-g32; `linear_attn.in_proj_z`=mxfp4-g32; `linear_attn.in_proj_b`=mxfp4-g32; `linear_attn.in_proj_a`=mxfp4-g32; `linear_attn.out_proj`=mxfp4-g32; `mlp.gate_proj`=mxfp4-g32; `mlp.up_proj`=mxfp4-g32; `mlp.down_proj`=mxfp4-g32 |
| layer 3 | full_attention | `self_attn.q_proj`=mxfp8-g32*; `self_attn.k_proj`=mxfp4-g32*; `self_attn.v_proj`=BF16*; `self_attn.o_proj`=4bit-g32*; `mlp.gate_proj`=mxfp4-g32; `mlp.up_proj`=mxfp4-g32; `mlp.down_proj`=8bit-g128* |
| layer 4 | linear_attention | `linear_attn.in_proj_qkv`=mxfp4-g32; `linear_attn.in_proj_z`=mxfp4-g32; `linear_attn.in_proj_b`=mxfp4-g32; `linear_attn.in_proj_a`=mxfp4-g32; `linear_attn.out_proj`=mxfp4-g32; `mlp.gate_proj`=mxfp4-g32; `mlp.up_proj`=mxfp4-g32; `mlp.down_proj`=mxfp4-g32 |
| layer 5 | linear_attention | `linear_attn.in_proj_qkv`=mxfp4-g32; `linear_attn.in_proj_z`=mxfp4-g32; `linear_attn.in_proj_b`=mxfp4-g32; `linear_attn.in_proj_a`=mxfp4-g32; `linear_attn.out_proj`=mxfp4-g32; `mlp.gate_proj`=mxfp4-g32; `mlp.up_proj`=mxfp4-g32; `mlp.down_proj`=mxfp4-g32 |
| layer 6 | linear_attention | `linear_attn.in_proj_qkv`=mxfp4-g32; `linear_attn.in_proj_z`=mxfp4-g32; `linear_attn.in_proj_b`=mxfp4-g32; `linear_attn.in_proj_a`=mxfp4-g32; `linear_attn.out_proj`=mxfp4-g32; `mlp.gate_proj`=mxfp4-g32; `mlp.up_proj`=mxfp4-g32; `mlp.down_proj`=mxfp4-g32 |
| layer 7 | full_attention | `self_attn.q_proj`=mxfp4-g32*; `self_attn.k_proj`=mxfp4-g32; `self_attn.v_proj`=mxfp4-g32; `self_attn.o_proj`=mxfp4-g32; `mlp.gate_proj`=mxfp4-g32; `mlp.up_proj`=mxfp4-g32; `mlp.down_proj`=mxfp4-g32 |
| layer 8 | linear_attention | `linear_attn.in_proj_qkv`=mxfp4-g32; `linear_attn.in_proj_z`=mxfp4-g32; `linear_attn.in_proj_b`=mxfp4-g32; `linear_attn.in_proj_a`=mxfp4-g32; `linear_attn.out_proj`=mxfp4-g32; `mlp.gate_proj`=mxfp4-g32; `mlp.up_proj`=mxfp4-g32; `mlp.down_proj`=mxfp4-g32 |
| layer 9 | linear_attention | `linear_attn.in_proj_qkv`=mxfp4-g32; `linear_attn.in_proj_z`=mxfp4-g32; `linear_attn.in_proj_b`=mxfp4-g32; `linear_attn.in_proj_a`=mxfp4-g32; `linear_attn.out_proj`=mxfp4-g32; `mlp.gate_proj`=mxfp4-g32; `mlp.up_proj`=mxfp4-g32; `mlp.down_proj`=mxfp4-g32 |
| layer 10 | linear_attention | `linear_attn.in_proj_qkv`=mxfp4-g32; `linear_attn.in_proj_z`=mxfp4-g32; `linear_attn.in_proj_b`=mxfp4-g32; `linear_attn.in_proj_a`=mxfp4-g32; `linear_attn.out_proj`=mxfp4-g32; `mlp.gate_proj`=mxfp4-g32; `mlp.up_proj`=mxfp4-g32; `mlp.down_proj`=mxfp4-g32 |
| layer 11 | full_attention | `self_attn.q_proj`=mxfp4-g32; `self_attn.k_proj`=mxfp4-g32; `self_attn.v_proj`=mxfp4-g32; `self_attn.o_proj`=mxfp4-g32; `mlp.gate_proj`=mxfp4-g32; `mlp.up_proj`=mxfp4-g32; `mlp.down_proj`=mxfp4-g32 |
| layer 12 | linear_attention | `linear_attn.in_proj_qkv`=mxfp4-g32; `linear_attn.in_proj_z`=mxfp4-g32; `linear_attn.in_proj_b`=mxfp4-g32; `linear_attn.in_proj_a`=mxfp4-g32; `linear_attn.out_proj`=mxfp4-g32; `mlp.gate_proj`=mxfp4-g32; `mlp.up_proj`=mxfp4-g32; `mlp.down_proj`=mxfp4-g32 |
| layer 13 | linear_attention | `linear_attn.in_proj_qkv`=mxfp4-g32; `linear_attn.in_proj_z`=mxfp4-g32; `linear_attn.in_proj_b`=mxfp4-g32; `linear_attn.in_proj_a`=mxfp4-g32; `linear_attn.out_proj`=mxfp4-g32; `mlp.gate_proj`=mxfp4-g32; `mlp.up_proj`=mxfp4-g32; `mlp.down_proj`=mxfp4-g32 |
| layer 14 | linear_attention | `linear_attn.in_proj_qkv`=mxfp4-g32; `linear_attn.in_proj_z`=mxfp4-g32; `linear_attn.in_proj_b`=mxfp4-g32; `linear_attn.in_proj_a`=mxfp4-g32; `linear_attn.out_proj`=mxfp4-g32; `mlp.gate_proj`=mxfp4-g32; `mlp.up_proj`=mxfp4-g32; `mlp.down_proj`=mxfp4-g32 |
| layer 15 | full_attention | `self_attn.q_proj`=mxfp4-g32; `self_attn.k_proj`=mxfp4-g32; `self_attn.v_proj`=mxfp4-g32; `self_attn.o_proj`=mxfp4-g32; `mlp.gate_proj`=mxfp4-g32; `mlp.up_proj`=mxfp4-g32; `mlp.down_proj`=mxfp4-g32 |
| layer 16 | linear_attention | `linear_attn.in_proj_qkv`=mxfp4-g32; `linear_attn.in_proj_z`=mxfp4-g32; `linear_attn.in_proj_b`=mxfp4-g32; `linear_attn.in_proj_a`=mxfp4-g32; `linear_attn.out_proj`=mxfp4-g32; `mlp.gate_proj`=mxfp4-g32; `mlp.up_proj`=mxfp4-g32; `mlp.down_proj`=mxfp4-g32 |
| layer 17 | linear_attention | `linear_attn.in_proj_qkv`=mxfp4-g32; `linear_attn.in_proj_z`=mxfp4-g32; `linear_attn.in_proj_b`=mxfp4-g32; `linear_attn.in_proj_a`=mxfp4-g32; `linear_attn.out_proj`=mxfp4-g32; `mlp.gate_proj`=mxfp4-g32; `mlp.up_proj`=mxfp4-g32; `mlp.down_proj`=mxfp4-g32 |
| layer 18 | linear_attention | `linear_attn.in_proj_qkv`=mxfp4-g32; `linear_attn.in_proj_z`=mxfp4-g32; `linear_attn.in_proj_b`=mxfp4-g32; `linear_attn.in_proj_a`=mxfp4-g32; `linear_attn.out_proj`=mxfp4-g32; `mlp.gate_proj`=mxfp4-g32; `mlp.up_proj`=mxfp4-g32; `mlp.down_proj`=mxfp4-g32 |
| layer 19 | full_attention | `self_attn.q_proj`=mxfp4-g32; `self_attn.k_proj`=mxfp4-g32; `self_attn.v_proj`=mxfp4-g32; `self_attn.o_proj`=mxfp4-g32; `mlp.gate_proj`=mxfp4-g32; `mlp.up_proj`=mxfp4-g32; `mlp.down_proj`=mxfp4-g32 |
| layer 20 | linear_attention | `linear_attn.in_proj_qkv`=mxfp4-g32; `linear_attn.in_proj_z`=mxfp4-g32; `linear_attn.in_proj_b`=mxfp4-g32; `linear_attn.in_proj_a`=mxfp4-g32; `linear_attn.out_proj`=mxfp4-g32; `mlp.gate_proj`=mxfp4-g32; `mlp.up_proj`=mxfp4-g32; `mlp.down_proj`=mxfp4-g32 |
| layer 21 | linear_attention | `linear_attn.in_proj_qkv`=mxfp4-g32; `linear_attn.in_proj_z`=mxfp4-g32; `linear_attn.in_proj_b`=mxfp4-g32; `linear_attn.in_proj_a`=mxfp4-g32; `linear_attn.out_proj`=mxfp4-g32; `mlp.gate_proj`=mxfp4-g32; `mlp.up_proj`=mxfp4-g32; `mlp.down_proj`=mxfp4-g32 |
| layer 22 | linear_attention | `linear_attn.in_proj_qkv`=mxfp4-g32; `linear_attn.in_proj_z`=mxfp4-g32; `linear_attn.in_proj_b`=mxfp4-g32; `linear_attn.in_proj_a`=mxfp4-g32; `linear_attn.out_proj`=mxfp4-g32; `mlp.gate_proj`=mxfp4-g32; `mlp.up_proj`=mxfp4-g32; `mlp.down_proj`=mxfp4-g32 |
| layer 23 | full_attention | `self_attn.q_proj`=mxfp4-g32; `self_attn.k_proj`=mxfp4-g32; `self_attn.v_proj`=mxfp4-g32; `self_attn.o_proj`=BF16*; `mlp.gate_proj`=mxfp4-g32; `mlp.up_proj`=mxfp4-g32; `mlp.down_proj`=4bit-g128* |


## 6. requested_quant 隔离（显式 fp16 请求模式）

- 源：`uniform-mxfp4-g32`；实际 source_dtype=`mlx-mxfp4-g32` 不变；requested_quant=fp16；effective_profile=profile=ane-fp16+cpu-fp32；weight_conversion=`mlx-mxfp4-g32-dequant-to-cpu-fp32-then-ane-fp16`。
- 冷 cache_key：`cb5903205dcafa3e0355b40879e42bebaf5d86f1ea64e796edea18f76701ff97`（与 original 模式的 cache_key 不同：True）；manifest requested_quant=fp16、source_dtype 一致；源目录只读不变。
- IndexSignature preimage：`GhostAneEmbed|index-signature-v1|model=wemm-embedding-omni-0.9b|dimensions=1024|normalization=bf16_prefix|weight_source_sha256=e00ebb0b995583ebcb97c723e80c68e14b1988593c4f4c947c465cb3dc3da9e6|profile=ane-fp16+cpu-fp32|compute_units=privateANE+CPU|source_dtype=mlx-mxfp4-g32|requested_quant=fp16`
- fp16 请求 3 输入 × 5 维同源余弦最小值 0.999900404；与 original 模式输出最大绝对差 0.000000000；全部通过：True。日志 `t53b1-wemm-mxfp-import.uniform-mxfp4-g32.fp16.log`。

## 7. 拒绝行为（派生副本；真实 CLI --pack-only，非零退出与诊断）

| 用例 | 输入/篡改 | 预期诊断 | 实际退出码 | 实际命中诊断 | 结果 | 日志 |
| --- | --- | --- | ---: | --- | --- | --- |
| `mode-nvfp4` | reserved nvfp4 mode rejected explicitly | unsupported MLX quantization mode 'nvfp4', supported modes: affine, mxfp4, mxfp8 | 1 | True | PASS | `t53b1-wemm-mxfp-import.reject-mode-nvfp4.log` |
| `mode-mxfp3` | unknown mxfp3 mode rejected explicitly | unsupported MLX quantization mode 'mxfp3', supported modes: affine, mxfp4, mxfp8 | 1 | True | PASS | `t53b1-wemm-mxfp-import.reject-mode-mxfp3.log` |
| `mxfp4-bits-8` | mxfp4 default bits=8 rejected | mxfp4 requires bits=4, got bits=8 | 1 | True | PASS | `t53b1-wemm-mxfp-import.reject-mxfp4-bits-8.log` |
| `mxfp4-group-16` | mxfp4 default group_size=16 rejected | mxfp4 requires group_size=32, got group_size=16 | 1 | True | PASS | `t53b1-wemm-mxfp-import.reject-mxfp4-group-16.log` |
| `mxfp4-group-64` | mxfp4 default group_size=64 rejected | mxfp4 requires group_size=32, got group_size=64 | 1 | True | PASS | `t53b1-wemm-mxfp-import.reject-mxfp4-group-64.log` |
| `mxfp8-bits-4` | mxfp8 default bits=4 rejected | mxfp8 requires bits=8, got bits=4 | 1 | True | PASS | `t53b1-wemm-mxfp-import.reject-mxfp8-bits-4.log` |
| `mxfp8-group-64` | mxfp8 default group_size=64 rejected | mxfp8 requires group_size=32, got group_size=64 | 1 | True | PASS | `t53b1-wemm-mxfp-import.reject-mxfp8-group-64.log` |
| `override-mxfp8-bits-4` | per-module mxfp8 override bits=4 rejected naming module | model.language_model.layers.3.self_attn.q_proj, mxfp8 requires bits=8, got bits=4 | 1 | True | PASS | `t53b1-wemm-mxfp-import.reject-override-mxfp8-bits-4.log` |
| `override-mxfp4-group-64` | per-module mxfp4 override group_size=64 rejected naming module | model.language_model.layers.0.mlp.gate_proj, mxfp4 requires group_size=32, got group_size=64 | 1 | True | PASS | `t53b1-wemm-mxfp-import.reject-override-mxfp4-group-64.log` |
| `override-affine-bits-7` | per-module affine override bits=7 rejected naming module | model.language_model.layers.0.mlp.gate_proj, unsupported MLX affine bits=7, supported bits: 2, 3, 4, 5, 6, 8 | 1 | True | PASS | `t53b1-wemm-mxfp-import.reject-override-affine-bits-7.log` |
| `override-mode-nvfp4` | per-module nvfp4 override rejected naming module | model.language_model.layers.0.mlp.gate_proj, unsupported MLX quantization mode 'nvfp4' | 1 | True | PASS | `t53b1-wemm-mxfp-import.reject-override-mode-nvfp4.log` |
| `override-global-scale-field` | per-module global_scale field rejected | model.language_model.layers.0.mlp.gate_proj, unsupported field 'global_scale', expected bits, group_size, mode | 1 | True | PASS | `t53b1-wemm-mxfp-import.reject-override-global-scale-field.log` |
| `unknown-module` | unknown per-module override key rejected | typo_proj, not a WeMM text-trunk quantizable module | 1 | True | PASS | `t53b1-wemm-mxfp-import.reject-unknown-module.log` |
| `quant-method-bitsandbytes` | non-MLX quant_method=bitsandbytes rejected | quant_method, must be "mlx" or "affine" | 1 | True | PASS | `t53b1-wemm-mxfp-import.reject-quant-method-bitsandbytes.log` |
| `alias-disagree` | quantization and quantization_config disagreement rejected | disagree | 1 | True | PASS | `t53b1-wemm-mxfp-import.reject-alias-disagree.log` |
| `missing-quantization-settings` | MXFP U32 tensors without MLX quantization settings rejected clearly | packed U32 dtype, no MLX affine quantization settings | 1 | True | PASS | `t53b1-wemm-mxfp-import.reject-missing-quantization-settings.log` |
| `stray-stats-disabled` | stray scales for a config-disabled MXFP module rejected | model.language_model.embed_tokens, stray MLX MXFP stats, not quantized by config.quantization | 1 | True | PASS | `t53b1-wemm-mxfp-import.reject-stray-stats-disabled.log` |
| `missing-scales` | MXFP4 module missing .scales tensor rejected naming tensor | model.language_model.layers.0.mlp.gate_proj.scales, missing tensor | 1 | True | PASS | `t53b1-wemm-mxfp-import.reject-missing-scales.log` |
| `missing-weight` | MXFP4 module missing .weight tensor rejected naming tensor | model.language_model.layers.3.self_attn.q_proj.weight, missing tensor | 1 | True | PASS | `t53b1-wemm-mxfp-import.reject-missing-weight.log` |
| `unexpected-biases` | unexpected .biases tensor on MXFP4 module rejected explicitly | model.language_model.layers.0.mlp.gate_proj.biases, unexpected biases tensor, MXFP modes carry no biases | 1 | True | PASS | `t53b1-wemm-mxfp-import.reject-unexpected-biases.log` |
| `unexpected-global-scale` | unexpected .global_scale tensor on MXFP4 module rejected explicitly | model.language_model.layers.0.mlp.gate_proj.global_scale, unexpected tensor, MXFP modes carry no biases or global_scale | 1 | True | PASS | `t53b1-wemm-mxfp-import.reject-unexpected-global-scale.log` |
| `wrong-scales-shape-group-64` | MXFP4 scales shaped for group_size=64 ([3584,16]) rejected with expected [3584,32] | model.language_model.layers.0.mlp.gate_proj.scales, has shape, expected [3584, 32] | 1 | True | PASS | `t53b1-wemm-mxfp-import.reject-wrong-scales-shape-group-64.log` |
| `wrong-scales-dtype` | MXFP4 scales dtype F32 rejected naming expected U8 UE8M0 | model.language_model.layers.0.mlp.gate_proj.scales, has dtype 'F32', expected U8 UE8M0 shared scale | 1 | True | PASS | `t53b1-wemm-mxfp-import.reject-wrong-scales-dtype.log` |
| `wrong-weight-dtype` | MXFP4 weight dtype U16 rejected naming expected U32 | model.language_model.layers.0.mlp.gate_proj.weight, has dtype 'U16', expected U32 packed uint32 | 1 | True | PASS | `t53b1-wemm-mxfp-import.reject-wrong-weight-dtype.log` |
| `wrong-weight-shape` | MXFP4 weight shape inconsistent with canonical [3584,1024] rejected | model.language_model.layers.0.mlp.gate_proj.weight, has shape [3584, 64], expected logical [3584, 1024] | 1 | True | PASS | `t53b1-wemm-mxfp-import.reject-wrong-weight-shape.log` |
| `missing-high-precision` | missing high-precision A_log tensor rejected naming tensor | model.language_model.layers.0.linear_attn.A_log, missing tensor | 1 | True | PASS | `t53b1-wemm-mxfp-import.reject-missing-high-precision.log` |
| `non-text-tensor` | non-text tensor in MXFP text package rejected with scope diagnostic | unsupported non-text tensor, model.visual.blocks.0.attn.qkv.weight | 1 | True | PASS | `t53b1-wemm-mxfp-import.reject-non-text-tensor.log` |
| `invalid-e8m0-scale-ff` | MXFP4 E8M0 NaN scale 0xFF rejected locating row/group | model.language_model.layers.0.mlp.gate_proj.scales, invalid E8M0 NaN scale code 0xFF, row 0 group 0 | 1 | True | PASS | `t53b1-wemm-mxfp-import.reject-invalid-e8m0-scale-ff.log` |
| `invalid-e4m3-nan-7f` | MXFP8 E4M3 NaN code 0x7F rejected locating row/col | model.language_model.layers.0.mlp.gate_proj.weight, invalid E4M3 NaN code 0x7F, row 0 col 0 | 1 | True | PASS | `t53b1-wemm-mxfp-import.reject-invalid-e4m3-nan-7f.log` |
| `invalid-e4m3-nan-ff` | MXFP8 E4M3 NaN code 0xFF rejected locating row/col | model.language_model.layers.0.mlp.gate_proj.weight, invalid E4M3 NaN code 0xFF, row 0 col 1 | 1 | True | PASS | `t53b1-wemm-mxfp-import.reject-invalid-e4m3-nan-ff.log` |
| `overflow-mxfp4` | MXFP4 overflow (-6 * 2^127) rejected locating row/col/codes | model.language_model.layers.0.mlp.gate_proj.weight, decodes to non-finite float32, row 0 col 0, element code 0x0F, E8M0 scale 0xFE | 1 | True | PASS | `t53b1-wemm-mxfp-import.reject-overflow-mxfp4.log` |
| `overflow-mxfp8` | MXFP8 overflow (448 * 2^120) rejected locating row/col/codes | model.language_model.layers.0.mlp.gate_proj.weight, decodes to non-finite float32, row 0 col 0, element code 0x7E, E8M0 scale 0xF7 | 1 | True | PASS | `t53b1-wemm-mxfp-import.reject-overflow-mxfp8.log` |
| `missing-tokenizer` | missing tokenizer.json rejected with diagnostic | missing 'tokenizer.json' | 1 | True | PASS | `t53b1-wemm-mxfp-import.reject-missing-tokenizer.log` |
| `missing-model` | missing model.safetensors rejected with diagnostic | missing 'model.safetensors' | 1 | True | PASS | `t53b1-wemm-mxfp-import.reject-missing-model.log` |

- 拒绝场景覆盖：nvfp4/未知模式、mxfp4/mxfp8 bits 与 group_size 错配、逐模块 mxfp4/mxfp8/affine 错配与未知字段、未知模块键、quant_method、别名冲突、缺失量化配置、禁用模块残留 scales、缺 .scales/.weight、MXFP 模块意外 .biases/.global_scale、按 group_size=64 错造的 scales 形状 [3584,16]（应 [3584,32]）、scales dtype F32、weight dtype U16、weight 形状不符、缺高精度张量、非文本张量、E8M0 0xFF、E4M3 NaN 0x7F/0xFF、MXFP4/MXFP8 overflow、缺 tokenizer/model。
- 拒绝场景仅在 /tmp 派生副本（symlink 或稀疏头/负载补丁副本）上运行；只读源目录前后快照一致。

## 8. 自动化测试与可重放命令

- T53b1 专用纯单测 `./build/wemm_mlx_mxfp_source_tests`：70 checks / 0 failures / exit 0（T18a MLX MXFP 10 例夹具整矩阵与逐行解码、混合 mxfp4/mxfp8/affine/false、结构/尺度/NaN/overflow 拒绝、source_dtype IndexSignature 5 维隔离、cache key/index 隔离）；日志副本 `t53b1-wemm-mxfp-import.unit-tests.txt`。
- T27/T53b1 共享 `./build/wemm_mlx_source_tests`：71 checks / 0 failures / exit 0（T17 affine 21 例回归、MXFP4/MXFP8 配置解析与混合覆盖、IndexSignature）；日志副本 `t53b1-wemm-mxfp-import.parser-unit-tests.txt`。
- 真实进程黑盒 `./build/wemm_mlx_mxfp_blackbox_tests`：159 checks / 0 failures / exit 0。日志副本 `t53b1-wemm-mxfp-import.blackbox-tests.txt`。
- 离线派生拒绝重放 `--rejections-only`：87 checks / exit 0；日志 `t53b1-wemm-mxfp-import.rejections-tests.txt`。
- T27 回归 `wemm_mlx_blackbox_tests --rejections-only`：39 checks / exit 0（含更新后的 mxfp4/g64 错分组诊断）；日志 `t53b1-wemm-mxfp-import.t27-rejections-tests.txt`。
- 回归纯单测 `./build/model_metadata_tests`：147 checks / 0 failures / exit 0。
- 回归纯单测 `./build/gemma_mlx_converter_tests`：108 checks / 0 failures / exit 0。
- 回归纯单测 `./build/ane_quant_tests`：134 checks / 0 failures / exit 0。
- 生成源（外部 MLX 0.33.0 环境，不入构建/运行路径）：`/Volumes/外挂/cache/t17-mlx-venv/bin/python -B tools/t53b1_reference/build_mlx_sources.py --official-dir /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official --out-dir /Volumes/外挂/cache/wemm-mlx-mxfp`。
- 生成参考（外部官方 PyTorch CPU FP32 环境）：`/Volumes/外挂/cache/wemm-ref-venv/bin/python -B tools/t53b1_reference/generate_reference.py --official-dir /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official --sources-manifest /Volumes/外挂/cache/wemm-mlx-mxfp/manifest.json --official-reference-dir tools/wemm_reference/references/WeMM-Embedding-Omni-0.9B --out tools/t53b1_reference/references/WeMM-Embedding-Omni-0.9B/mlx_mxfp_cases.json`。
- 采集真实进程证据：`python3 -B tools/t53b1_reference/collect_evidence.py --exe build/ghost-ane-embed --sources-manifest /Volumes/外挂/cache/wemm-mlx-mxfp/manifest.json --reference tools/t53b1_reference/references/WeMM-Embedding-Omni-0.9B/mlx_mxfp_cases.json --cache-dir /Volumes/外挂/cache/ghostane-t53b1-cache --home-dir /tmp/ghostane-t53b1-home --tmp-dir /tmp/ghostane-t53b1-tmp --out-dir docs/evidence --prefix t53b1-wemm-mxfp-import`。
- 证据 JSON：`t53b1-wemm-mxfp-import.json`（含完整实际向量、逐项预期、日志/清单/源代码路径）；原始日志、manifest 副本、IOReg、otool、源快照与拒绝日志均在同目录。

## 9. 结论与未决边界

- 三个只读 MLX WeMM 文本包（uniform mxfp4-g32、uniform mxfp8-g32、mixed-overrides）通过真实进程 CLI/HTTP：逐格式尺度/混合模块与 manifest 核对、96 核私有 ANE FP16 缓存与 5 维 bf16_prefix IndexSignature 按 source_dtype 隔离、同源 CPU FP32 反量化参考余弦 ≥0.995、冷热复用与源只读不变全部满足；派生异常均显式拒绝。
- 未决边界：MXFP4/mixed 对官方高精度向量的余弦（约 0.948/0.963）是量化自身损失，仅作对照记录；验收以同源 CPU FP32 反量化参考为准。真实 ANE 执行结果以本次采集为准；媒体塔、长上下文/批量、动态 MoE、生成、远程媒体下载与宿主集成不在本单。

