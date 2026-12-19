# T27 WeMM MLX 文本包证据（真实 WeMM 私有 ANE 服务，零 Python 原生反量化）

- 工单：Ghost233/GhostAneEmbed#36 [T27] WeMM MLX 文本包 (父项 Ghost233/Ghost233HomeRepo#13)
- 分支：`issue/36-t27-wemm-mlx-text-pack`（隔离 worktree，未自行提交，由 lead 统一核验/合入）
- 采集时间（UTC）：2026-12-19T00:17:31Z；采集耗时：153.309 s
- 主机：arm64 / macOS-27.2.1-arm64-arm-64bit / hw.model=Mac17,8 / macOS 27.2.1 / 内存 68719476736 字节
- 引擎 binary：`/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t27-wemm-mlx-text-pack/build/ghost-ane-embed`，SHA-256 `1c1475407412dfeeae02842bd4e0c2597a01e760634f0887a1a509487cd8aa93`；`otool -L` 见 `t27-wemm-mlx-text-pack.otool-L.txt`，contains_python=False、links_AppleNeuralEngine=False。运行时零 Python/MLX 依赖；Python 仅用于外部参考生成与证据采集。
- 外部证据采集器：`tools/t27_reference/collect_evidence.py`（仅 Python 标准库驱动真实进程与 HTTP；不进入构建/运行路径）。

## 1. 输入版本、配置与只读性

- 官方源：`tencent/WeMM-Embedding-Omni-0.9B` @ `tencent/WeMM-Embedding-Omni-0.9B@027287f57de3d701f73361bfd35a141c997ebd81`，只读 `/Volumes/外挂/cache/wemm-embedding-omni-0.9B-official`；官方参考基线 T19 `tools/wemm_reference/references/WeMM-Embedding-Omni-0.9B`。
- 官方输入 SHA-256：
  - `config.json`: `10311c0ed6d37e1f48528f5b16bcf23166bd9b26bbb0c1797747948bdf696939`
  - `config_sentence_transformers.json`: `e6b3f196dca5c86a1d19bf9b60c1171793bd383ce2b4587701228ac8c0d37e87`
  - `model.safetensors`: `31da1f3998c44fb90a5bcd4ae3be6c99ccfbaa96f36fb33f928cc52b91d93e34`
  - `tokenizer.json`: `40e444c744512f423da4c8443c47c21e22ff76056ba4e9796a81c04c13a9daf0`
- 只读测试用 WeMM MLX affine 源目录（不入库，位于 `/Volumes/外挂/cache/wemm-mlx-affine/`，文件 0444 / 目录 0555）：生成器 `tools/t27_reference/build_mlx_sources.py`（外部 MLX 0.33.0 的 `mx.quantize(..., mode="affine")`，原始 BF16 权重直接量化，scales/biases 为 BF16；model.safetensors 头 `__metadata__={"format":"mlx"}`，只含 320 个文本主干逻辑张量）。源清单 SHA-256 `ece1897aea7ce7c900fee57a380ed224c9494599131e75484bea645ba0c122f1`。
- 源目录快照（inode/mode/bytes/mtime_ns/SHA-256，前后逐项一致）见 `t27-wemm-mlx-text-pack.source-stat-before.txt` / `t27-wemm-mlx-text-pack.source-stat-after.txt`；全部只读源前后一致：{'mixed-overrides': True, 'uniform-2bit-g64': True, 'uniform-3bit-g64': True, 'uniform-4bit-g64': True, 'uniform-5bit-g64': True, 'uniform-6bit-g64': True, 'uniform-8bit-g64': True}。
- 结构口径：WeMM-Embedding-Omni-0.9B 文本主干（WeMMEmbeddingOmniModel / qwen3_5_text），hidden 1024、24 层（18 层 GDN linear_attention + 6 层 gated full_attention）、intermediate 3584、vocab 248078、embedding_token_id=248077、pooling=last + pooling_normalization=bf16_prefix、MRL [64,128,256,512,1024]、短文本桶 64 token。
- 量化配置：config.json 的 quantization（与等值 quantization_config 别名）；默认 affine bits ∈ {2,3,4,5,6,8}、group_size ∈ {32,64,128}，逐模块覆盖支持 false（保留高精度 BF16 权重）、true（使用默认）与对象（bits/group_size/mode）。187 个可量化文本模块 = model.language_model.embed_tokens + 每层 GDN 5 个线性投影（in_proj_qkv/z/b/a、out_proj）或全注意力 4 个（q/k/v/o）+ 每层 MLP gate/up/down；1D 归一化/A_log/dt_bias、3D conv1d 保留 BF16 高精度。
- 实际执行档位：requested_quant=original（另有显式 fp16 隔离验证）；source_dtype=mlx-affine-<bits>bit-g<group> 或 mlx-affine-mixed；effective_profile=ane-fp16+cpu-fp32；weight_conversion=mlx-affine-dequant-to-cpu-fp32-then-ane-fp16。主干实际使用私有 ANE FP16 kernel（24 层 × 4 = 96 次/请求），GDN 递推/卷积、softmax/RoPE/RMSNorm、token embedding 查表与 bf16_prefix 池化保持 CPU FP32。
- 范围边界：T27 只导入 WeMM 文本包，保留原生 24 层私有 ANE 执行与 bf16_prefix MRL（64/128/256/512/1024）；MLX 源中的视觉/听觉塔张量明确拒绝（不在文本包范围）；不包含动态 MoE、生成、远程媒体下载与宿主集成。

## 2. 独立参考与验收口径

- 同源 CPU FP32 反量化参考（门槛）：`same-source-cpu-fp32-dequantized-pytorch`；独立 numpy CPU FP32 按 MLX U32 小端连续位流（LSB-first，跨字节 3/5/6-bit）反量化 q*scale+bias（BF16 scales/biases 精确扩展 FP32），替换官方 PyTorch `2.14.1` + transformers `5.11.0` 模型文本权重后在 CPU FP32 运行官方前向与 bf16_prefix 池化。参考文件 `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t27-wemm-mlx-text-pack/tools/t27_reference/references/WeMM-Embedding-Omni-0.9B/mlx_affine_cases.json`（SHA-256 `6b66c34f51b8f72a00c23876fca2d481597343f4638e1b8faa01f9edae459e57`）。
- 官方 FP32 基线自检对已存 T19 参考向量最小余弦：1.000000000（覆盖 3 输入 × 5 维）。
- 验收门限：每个正式源、每条输入、每个输出维度：有限值、L2 范数 |norm-1| ≤ 0.005、同源 CPU FP32 反量化参考余弦 ≥ 0.995、token 数精确一致、返回字段与 IndexSignature 一致。官方高精度参考余弦仅作对照记录，不作已量化源门槛。
- 超长/媒体/批量等不属于 T27 文本包范围；T25a/T25b 的模板、任务前缀与 MRL 语义继续由既有实现保持（本次回归见测试记录）。

## 3. 正式源逐项验收（真实进程冷启动 + 热缓存重启）

| 源 | source_dtype | 配置量化/高精度模块 | 量化 schemes | 冷就绪 ms | 热就绪 ms | weight_prepare 冷/热 ms | ANE compile 冷/热 ms | 冷 cache_key | 热 cache_hit | 同源余弦 min 冷 / 热 | 冷热 max diff | manifest/index 不变 | 源只读不变 | 结果 |
| --- | --- | --- | --- | ---: | ---: | --- | --- | --- | --- | ---: | ---: | --- | --- | --- |
| `uniform-3bit-g64` | `mlx-affine-3bit-g64` | 187 / 0 | 3bit-g64×187 | 8987.7 | 9097.4 | 1619.4 / 1344.8 | 6002.6 / 6699.1 | `f8e9b2b3517cc8b6…` | True | 0.999798213 / 0.999798213 | 0.000000000 | True / True | True | **PASS** |
| `uniform-4bit-g64` | `mlx-affine-4bit-g64` | 187 / 0 | 4bit-g64×187 | 10407.3 | 8726.1 | 1676.7 / 1331.1 | 7314.7 / 6586.8 | `425c866464232614…` | True | 0.999870267 / 0.999870267 | 0.000000000 | True / True | True | **PASS** |
| `uniform-5bit-g64` | `mlx-affine-5bit-g64` | 187 / 0 | 5bit-g64×187 | 10543.9 | 9952.2 | 1678.8 / 1691.8 | 7563.8 / 7434.9 | `b53eaf4a2c065884…` | True | 0.999883839 / 0.999883839 | 0.000000000 | True / True | True | **PASS** |
| `uniform-6bit-g64` | `mlx-affine-6bit-g64` | 187 / 0 | 6bit-g64×187 | 9790.0 | 9698.6 | 1638.1 / 1411.4 | 6510.3 / 7332.2 | `f248358ed3d14728…` | True | 0.999854862 / 0.999854862 | 0.000000000 | True / True | True | **PASS** |
| `uniform-8bit-g64` | `mlx-affine-8bit-g64` | 187 / 0 | 8bit-g64×187 | 11084.6 | 7514.3 | 1741.8 / 1368.0 | 7637.3 / 5374.8 | `8a7ba5a12a1d4b60…` | True | 0.999856686 / 0.999856686 | 0.000000000 | True / True | True | **PASS** |
| `mixed-overrides` | `mlx-affine-mixed` | 183 / 4 | 2bit-g128×2, 2bit-g32×1, 3bit-g32×1, 4bit-g128×1, 4bit-g64×170, 5bit-g32×2, 6bit-g128×2, 6bit-g32×1, 8bit-g128×3 | 8949.7 | 9183.0 | 1479.2 / 1339.1 | 5921.7 / 6863.5 | `ac3d1644082eae6e…` | True | 0.999878069 / 0.999878069 | 0.000000000 | True / True | True | **PASS** |

- 冷启动每个源均观测到 HTTP 503 loading 后转为 200 ok；热启动复用同一 source_dtype 隔离的 prepared FP16 缓存（cache_hit=true、weights_hash_ms=0.0，96 个 FP16 blob 尺寸/manifest/index 字节不变），本进程仍按设计重新编译/加载私有 ANE in-memory model。
- 每个源 /props 与 /v1/models 记录 requested_quant=original、source_dtype、effective_profile=profile=ane-fp16+cpu-fp32、weight_conversion、weight_source_files 只读文件 SHA-256；5 个 MRL 维度 IndexSignature 逐维等于独立按 preimage 计算的 SHA-256，且与同权重哈希的 BF16 源签名（无 source_dtype 后缀）不同。
- 缓存键包含 format_version/config SHA/weights SHA/bucket/profile/requested_quant/source_dtype；index 文件身份包含模型路径 + requested_quant + source_dtype；manifest 记录 default_bits/default_group_size、183/187 个逐模块 bits/group_size 与 high_precision_modules。
- 执行分布、准备与延迟记录：每源日志保存 wemm ANE trunk prepared:（weight_prepare/ane_compile/ane_load/total/peak_rss/cache 字段）与 wemm kernel 96 行；仅 uniform-4bit-g64 在热启动后额外执行 30 次真实 HTTP 请求并采集 IOReg（其他源表中显示 —）。

| 源 | 冷 total_prepare ms | 冷 peak RSS MB | 热 total_prepare ms | 热 peak RSS MB | 热 workload 请求数 | 热 p50 ms | 热 p95 ms | 热 max ms | IOReg pid 归属 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `uniform-3bit-g64` | 8932.7 | 646.2 | 9017.2 | 397.8 | — | — | — | — | — |
| `uniform-4bit-g64` | 10298.3 | 705.2 | 8662.0 | 397.7 | 30 | 47.1991 | 80.8792 | 81.3497 | True |
| `uniform-5bit-g64` | 10435.7 | 763.5 | 9880.2 | 397.7 | — | — | — | — | — |
| `uniform-6bit-g64` | 9529.4 | 822.8 | 9651.1 | 398.0 | — | — | — | — | — |
| `uniform-8bit-g64` | 10974.3 | 942.0 | 7442.7 | 397.9 | — | — | — | — | — |
| `mixed-overrides` | 8787.9 | 699.9 | 9139.2 | 382.8 | — | — | — | — | — |

## 4. 正式源逐项参考对照（输入、预期、实际；冷/热一致）

### uniform-3bit-g64（`mlx-affine-3bit-g64`，187 个量化模块）

| case | 输入 | 维度 | token 预期/实际 | 有限 | L2 范数 | 同源 CPU FP32 余弦（≥0.995） | 官方高精度余弦（对照） | max abs vs 同源 | 结果 |
| --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: | --- |
| `text-en-basic` | hello world | 1024 | 7/7 | True | 1.000337554 | **0.999798213** | 0.869718697 | 0.002441406 | PASS |
| `text-en-basic` | hello world | 64 | 7/7 | True | 1.000807934 | **0.999878426** | 0.935204831 | 0.005859375 | PASS |
| `text-en-basic` | hello world | 128 | 7/7 | True | 0.999589625 | **0.999847257** | 0.921493941 | 0.004577637 | PASS |
| `text-en-basic` | hello world | 256 | 7/7 | True | 1.000242812 | **0.999821640** | 0.895843369 | 0.003906250 | PASS |
| `text-en-basic` | hello world | 512 | 7/7 | True | 0.999771144 | **0.999809253** | 0.877520327 | 0.003234863 | PASS |
| `text-zh-basic` | 微信多模态嵌入模型 | 1024 | 11/11 | True | 0.999735369 | **0.999899782** | 0.879070336 | 0.001953125 | PASS |
| `text-zh-basic` | 微信多模态嵌入模型 | 64 | 11/11 | True | 1.000180576 | **0.999964509** | 0.940603123 | 0.002441406 | PASS |
| `text-zh-basic` | 微信多模态嵌入模型 | 128 | 11/11 | True | 0.999729546 | **0.999944375** | 0.917070739 | 0.002929688 | PASS |
| `text-zh-basic` | 微信多模态嵌入模型 | 256 | 11/11 | True | 0.999602250 | **0.999913226** | 0.903906302 | 0.003906250 | PASS |
| `text-zh-basic` | 微信多模态嵌入模型 | 512 | 11/11 | True | 1.000388746 | **0.999907967** | 0.885718092 | 0.001953125 | PASS |
| `text-mixed-short` | GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。 | 1024 | 24/24 | True | 0.999817781 | **0.999873827** | 0.857577741 | 0.002075195 | PASS |
| `text-mixed-short` | GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。 | 64 | 24/24 | True | 1.000247066 | **0.999924931** | 0.930387967 | 0.004638672 | PASS |
| `text-mixed-short` | GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。 | 128 | 24/24 | True | 0.999797159 | **0.999911805** | 0.900769482 | 0.003906250 | PASS |
| `text-mixed-short` | GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。 | 256 | 24/24 | True | 0.999987978 | **0.999897840** | 0.882707043 | 0.002929688 | PASS |
| `text-mixed-short` | GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。 | 512 | 24/24 | True | 0.999947867 | **0.999879951** | 0.855781669 | 0.002685547 | PASS |

- 冷/热输出最大绝对差：0.000000000；热向量对同源参考最小余弦：0.999798213；热 manifest/index 字节不变：True/True；热 cache_hit=True。

### uniform-4bit-g64（`mlx-affine-4bit-g64`，187 个量化模块）

| case | 输入 | 维度 | token 预期/实际 | 有限 | L2 范数 | 同源 CPU FP32 余弦（≥0.995） | 官方高精度余弦（对照） | max abs vs 同源 | 结果 |
| --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: | --- |
| `text-en-basic` | hello world | 1024 | 7/7 | True | 1.000171099 | **0.999896548** | 0.972260790 | 0.001464844 | PASS |
| `text-en-basic` | hello world | 64 | 7/7 | True | 1.000106777 | **0.999927618** | 0.988075819 | 0.003417969 | PASS |
| `text-en-basic` | hello world | 128 | 7/7 | True | 1.000249935 | **0.999920386** | 0.982135495 | 0.002929688 | PASS |
| `text-en-basic` | hello world | 256 | 7/7 | True | 0.999663243 | **0.999911712** | 0.977250713 | 0.002441406 | PASS |
| `text-en-basic` | hello world | 512 | 7/7 | True | 0.999986084 | **0.999900692** | 0.974081395 | 0.001953125 | PASS |
| `text-zh-basic` | 微信多模态嵌入模型 | 1024 | 11/11 | True | 1.000000502 | **0.999901425** | 0.969048444 | 0.001586914 | PASS |
| `text-zh-basic` | 微信多模态嵌入模型 | 64 | 11/11 | True | 1.000082023 | **0.999946285** | 0.988844487 | 0.003417969 | PASS |
| `text-zh-basic` | 微信多模态嵌入模型 | 128 | 11/11 | True | 1.000100346 | **0.999930396** | 0.984099359 | 0.002929688 | PASS |
| `text-zh-basic` | 微信多模态嵌入模型 | 256 | 11/11 | True | 0.999823068 | **0.999918396** | 0.978144920 | 0.002441407 | PASS |
| `text-zh-basic` | 微信多模态嵌入模型 | 512 | 11/11 | True | 1.000060367 | **0.999909618** | 0.972782360 | 0.001953125 | PASS |
| `text-mixed-short` | GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。 | 1024 | 24/24 | True | 0.999991096 | **0.999870267** | 0.960806238 | 0.001831055 | PASS |
| `text-mixed-short` | GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。 | 64 | 24/24 | True | 1.000104135 | **0.999933901** | 0.981434605 | 0.003417969 | PASS |
| `text-mixed-short` | GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。 | 128 | 24/24 | True | 1.000063300 | **0.999922464** | 0.974576699 | 0.003906250 | PASS |
| `text-mixed-short` | GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。 | 256 | 24/24 | True | 0.999741395 | **0.999895260** | 0.968260269 | 0.002929687 | PASS |
| `text-mixed-short` | GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。 | 512 | 24/24 | True | 0.999917004 | **0.999877795** | 0.963831459 | 0.002441406 | PASS |

- 冷/热输出最大绝对差：0.000000000；热向量对同源参考最小余弦：0.999870267；热 manifest/index 字节不变：True/True；热 cache_hit=True。

### uniform-5bit-g64（`mlx-affine-5bit-g64`，187 个量化模块）

| case | 输入 | 维度 | token 预期/实际 | 有限 | L2 范数 | 同源 CPU FP32 余弦（≥0.995） | 官方高精度余弦（对照） | max abs vs 同源 | 结果 |
| --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: | --- |
| `text-en-basic` | hello world | 1024 | 7/7 | True | 1.000237737 | **0.999886117** | 0.991666110 | 0.001953124 | PASS |
| `text-en-basic` | hello world | 64 | 7/7 | True | 0.999833861 | **0.999953427** | 0.996341540 | 0.003417969 | PASS |
| `text-en-basic` | hello world | 128 | 7/7 | True | 0.999959700 | **0.999929685** | 0.994256666 | 0.003417969 | PASS |
| `text-en-basic` | hello world | 256 | 7/7 | True | 1.000112755 | **0.999915569** | 0.992952673 | 0.002441407 | PASS |
| `text-en-basic` | hello world | 512 | 7/7 | True | 0.999921547 | **0.999894590** | 0.991826602 | 0.002197266 | PASS |
| `text-zh-basic` | 微信多模态嵌入模型 | 1024 | 11/11 | True | 1.000032057 | **0.999909317** | 0.993208837 | 0.001621246 | PASS |
| `text-zh-basic` | 微信多模态嵌入模型 | 64 | 11/11 | True | 0.999659821 | **0.999965822** | 0.997599509 | 0.002685547 | PASS |
| `text-zh-basic` | 微信多模态嵌入模型 | 128 | 11/11 | True | 1.000418802 | **0.999950163** | 0.996656467 | 0.002441406 | PASS |
| `text-zh-basic` | 微信多模态嵌入模型 | 256 | 11/11 | True | 0.999775612 | **0.999923998** | 0.994966697 | 0.002555847 | PASS |
| `text-zh-basic` | 微信多模态嵌入模型 | 512 | 11/11 | True | 1.000087743 | **0.999917077** | 0.993993165 | 0.002094269 | PASS |
| `text-mixed-short` | GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。 | 1024 | 24/24 | True | 1.000176903 | **0.999883839** | 0.988473867 | 0.001525879 | PASS |
| `text-mixed-short` | GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。 | 64 | 24/24 | True | 0.999763797 | **0.999947450** | 0.994886529 | 0.003906250 | PASS |
| `text-mixed-short` | GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。 | 128 | 24/24 | True | 1.000048988 | **0.999923369** | 0.991840059 | 0.002685547 | PASS |
| `text-mixed-short` | GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。 | 256 | 24/24 | True | 0.999902128 | **0.999900693** | 0.990019480 | 0.002929688 | PASS |
| `text-mixed-short` | GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。 | 512 | 24/24 | True | 1.000080059 | **0.999891535** | 0.989250903 | 0.001953125 | PASS |

- 冷/热输出最大绝对差：0.000000000；热向量对同源参考最小余弦：0.999883839；热 manifest/index 字节不变：True/True；热 cache_hit=True。

### uniform-6bit-g64（`mlx-affine-6bit-g64`，187 个量化模块）

| case | 输入 | 维度 | token 预期/实际 | 有限 | L2 范数 | 同源 CPU FP32 余弦（≥0.995） | 官方高精度余弦（对照） | max abs vs 同源 | 结果 |
| --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: | --- |
| `text-en-basic` | hello world | 1024 | 7/7 | True | 1.000008332 | **0.999877971** | 0.998114854 | 0.001708984 | PASS |
| `text-en-basic` | hello world | 64 | 7/7 | True | 1.000393282 | **0.999952910** | 0.998945664 | 0.002990723 | PASS |
| `text-en-basic` | hello world | 128 | 7/7 | True | 1.000205234 | **0.999944118** | 0.998664988 | 0.002929688 | PASS |
| `text-en-basic` | hello world | 256 | 7/7 | True | 1.000213306 | **0.999910412** | 0.998511406 | 0.002685547 | PASS |
| `text-en-basic` | hello world | 512 | 7/7 | True | 0.999943355 | **0.999889560** | 0.998246471 | 0.002197266 | PASS |
| `text-zh-basic` | 微信多模态嵌入模型 | 1024 | 11/11 | True | 1.000104742 | **0.999910238** | 0.998262060 | 0.001464844 | PASS |
| `text-zh-basic` | 微信多模态嵌入模型 | 64 | 11/11 | True | 0.999677896 | **0.999960508** | 0.999272565 | 0.002441406 | PASS |
| `text-zh-basic` | 微信多模态嵌入模型 | 128 | 11/11 | True | 1.000046299 | **0.999942985** | 0.999057814 | 0.002929688 | PASS |
| `text-zh-basic` | 微信多模态嵌入模型 | 256 | 11/11 | True | 0.999960215 | **0.999927088** | 0.998637125 | 0.002441406 | PASS |
| `text-zh-basic` | 微信多模态嵌入模型 | 512 | 11/11 | True | 1.000021698 | **0.999915807** | 0.998375960 | 0.002441406 | PASS |
| `text-mixed-short` | GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。 | 1024 | 24/24 | True | 1.000109132 | **0.999854862** | 0.997783406 | 0.001880646 | PASS |
| `text-mixed-short` | GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。 | 64 | 24/24 | True | 1.000038981 | **0.999927946** | 0.999100929 | 0.004356384 | PASS |
| `text-mixed-short` | GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。 | 128 | 24/24 | True | 1.000486514 | **0.999898147** | 0.998602441 | 0.003639221 | PASS |
| `text-mixed-short` | GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。 | 256 | 24/24 | True | 0.999853727 | **0.999860581** | 0.998069275 | 0.002975464 | PASS |
| `text-mixed-short` | GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。 | 512 | 24/24 | True | 0.999797715 | **0.999854935** | 0.997902869 | 0.002460480 | PASS |

- 冷/热输出最大绝对差：0.000000000；热向量对同源参考最小余弦：0.999854862；热 manifest/index 字节不变：True/True；热 cache_hit=True。

### uniform-8bit-g64（`mlx-affine-8bit-g64`，187 个量化模块）

| case | 输入 | 维度 | token 预期/实际 | 有限 | L2 范数 | 同源 CPU FP32 余弦（≥0.995） | 官方高精度余弦（对照） | max abs vs 同源 | 结果 |
| --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: | --- |
| `text-en-basic` | hello world | 1024 | 7/7 | True | 1.000029500 | **0.999882119** | 0.999809310 | 0.001953125 | PASS |
| `text-en-basic` | hello world | 64 | 7/7 | True | 1.000057203 | **0.999936426** | 0.999922377 | 0.002929688 | PASS |
| `text-en-basic` | hello world | 128 | 7/7 | True | 1.000114779 | **0.999926259** | 0.999893359 | 0.002929688 | PASS |
| `text-en-basic` | hello world | 256 | 7/7 | True | 1.000424994 | **0.999908498** | 0.999858711 | 0.002319336 | PASS |
| `text-en-basic` | hello world | 512 | 7/7 | True | 1.000275904 | **0.999896358** | 0.999826003 | 0.001953125 | PASS |
| `text-zh-basic` | 微信多模态嵌入模型 | 1024 | 11/11 | True | 1.000060126 | **0.999915636** | 0.999825643 | 0.001655579 | PASS |
| `text-zh-basic` | 微信多模态嵌入模型 | 64 | 11/11 | True | 1.000350658 | **0.999962453** | 0.999940159 | 0.003906250 | PASS |
| `text-zh-basic` | 微信多模态嵌入模型 | 128 | 11/11 | True | 1.000190298 | **0.999954461** | 0.999911099 | 0.002441406 | PASS |
| `text-zh-basic` | 微信多模态嵌入模型 | 256 | 11/11 | True | 1.000141563 | **0.999932952** | 0.999858992 | 0.002639771 | PASS |
| `text-zh-basic` | 微信多模态嵌入模型 | 512 | 11/11 | True | 1.000007408 | **0.999921577** | 0.999824851 | 0.002136230 | PASS |
| `text-mixed-short` | GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。 | 1024 | 24/24 | True | 1.000112195 | **0.999856686** | 0.999755025 | 0.001953125 | PASS |
| `text-mixed-short` | GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。 | 64 | 24/24 | True | 0.999700186 | **0.999914087** | 0.999893211 | 0.004882812 | PASS |
| `text-mixed-short` | GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。 | 128 | 24/24 | True | 1.000547273 | **0.999899884** | 0.999865901 | 0.003662109 | PASS |
| `text-mixed-short` | GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。 | 256 | 24/24 | True | 0.999554372 | **0.999874665** | 0.999816352 | 0.003173828 | PASS |
| `text-mixed-short` | GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。 | 512 | 24/24 | True | 0.999806789 | **0.999866628** | 0.999780712 | 0.002441406 | PASS |

- 冷/热输出最大绝对差：0.000000000；热向量对同源参考最小余弦：0.999856686；热 manifest/index 字节不变：True/True；热 cache_hit=True。

### mixed-overrides（`mlx-affine-mixed`，183 个量化模块）

| case | 输入 | 维度 | token 预期/实际 | 有限 | L2 范数 | 同源 CPU FP32 余弦（≥0.995） | 官方高精度余弦（对照） | max abs vs 同源 | 结果 |
| --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: | --- |
| `text-en-basic` | hello world | 1024 | 7/7 | True | 0.999975197 | **0.999878069** | 0.972171417 | 0.001953125 | PASS |
| `text-en-basic` | hello world | 64 | 7/7 | True | 1.000321355 | **0.999942125** | 0.989056296 | 0.003540039 | PASS |
| `text-en-basic` | hello world | 128 | 7/7 | True | 1.000375543 | **0.999911015** | 0.983947220 | 0.003051758 | PASS |
| `text-en-basic` | hello world | 256 | 7/7 | True | 0.999623114 | **0.999896250** | 0.979145250 | 0.002441407 | PASS |
| `text-en-basic` | hello world | 512 | 7/7 | True | 0.999735227 | **0.999878103** | 0.973956853 | 0.002441406 | PASS |
| `text-zh-basic` | 微信多模态嵌入模型 | 1024 | 11/11 | True | 0.999968507 | **0.999883512** | 0.968974912 | 0.002197266 | PASS |
| `text-zh-basic` | 微信多模态嵌入模型 | 64 | 11/11 | True | 1.000446684 | **0.999928047** | 0.988365786 | 0.004882813 | PASS |
| `text-zh-basic` | 微信多模态嵌入模型 | 128 | 11/11 | True | 1.000329680 | **0.999919092** | 0.984453867 | 0.003417968 | PASS |
| `text-zh-basic` | 微信多模态嵌入模型 | 256 | 11/11 | True | 0.999967765 | **0.999892881** | 0.976283274 | 0.003906250 | PASS |
| `text-zh-basic` | 微信多模态嵌入模型 | 512 | 11/11 | True | 1.000134118 | **0.999884567** | 0.973629643 | 0.002929687 | PASS |
| `text-mixed-short` | GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。 | 1024 | 24/24 | True | 0.999803881 | **0.999895869** | 0.968636109 | 0.001953125 | PASS |
| `text-mixed-short` | GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。 | 64 | 24/24 | True | 0.999924055 | **0.999924285** | 0.985165413 | 0.003906249 | PASS |
| `text-mixed-short` | GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。 | 128 | 24/24 | True | 0.999739284 | **0.999902456** | 0.981491054 | 0.003417969 | PASS |
| `text-mixed-short` | GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。 | 256 | 24/24 | True | 0.999973958 | **0.999901173** | 0.975719277 | 0.003906250 | PASS |
| `text-mixed-short` | GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。 | 512 | 24/24 | True | 0.999856648 | **0.999887145** | 0.971229056 | 0.002929688 | PASS |

- 冷/热输出最大绝对差：0.000000000；热向量对同源参考最小余弦：0.999878069；热 manifest/index 字节不变：True/True；热 cache_hit=True。

## 5. 逐层布局与混合精度核对（配置 vs manifest）

- 每个正式源的 manifest quantization 已独立与源 config.json 推导结果核对：默认规则、逐模块 effective bits/group_size、量化模块集合、高精度模块集合全部一致（见第 3 节表与 t27-wemm-mlx-text-pack.<源>.cold.manifest.json 副本）。

mixed-overrides（默认 4bit-g64；逐模块 false/true/对象覆盖）逐层实际布局（* = config.quantization 显式覆盖）：

| 层/范围 | 类型 | 实际精度布局（逐模块） |
| --- | --- | --- |
| global | — | `model.language_model.embed_tokens`=BF16（override） |
| layer 0 | linear_attention | `linear_attn.in_proj_qkv`=6bit-g32*; `linear_attn.in_proj_z`=8bit-g128*; `linear_attn.in_proj_b`=2bit-g128*; `linear_attn.in_proj_a`=BF16*; `linear_attn.out_proj`=5bit-g32*; `mlp.gate_proj`=3bit-g32*; `mlp.up_proj`=2bit-g32*; `mlp.down_proj`=8bit-g128* |
| layer 1 | linear_attention | `linear_attn.in_proj_qkv`=4bit-g64; `linear_attn.in_proj_z`=4bit-g64; `linear_attn.in_proj_b`=4bit-g64; `linear_attn.in_proj_a`=4bit-g64; `linear_attn.out_proj`=4bit-g64; `mlp.gate_proj`=6bit-g128*; `mlp.up_proj`=4bit-g64; `mlp.down_proj`=4bit-g64 |
| layer 2 | linear_attention | `linear_attn.in_proj_qkv`=4bit-g64; `linear_attn.in_proj_z`=4bit-g64; `linear_attn.in_proj_b`=4bit-g64; `linear_attn.in_proj_a`=4bit-g64; `linear_attn.out_proj`=4bit-g64; `mlp.gate_proj`=4bit-g64; `mlp.up_proj`=4bit-g64; `mlp.down_proj`=4bit-g64 |
| layer 3 | full_attention | `self_attn.q_proj`=4bit-g128*; `self_attn.k_proj`=2bit-g128*; `self_attn.v_proj`=BF16*; `self_attn.o_proj`=5bit-g32*; `mlp.gate_proj`=4bit-g64; `mlp.up_proj`=4bit-g64; `mlp.down_proj`=8bit-g128* |
| layer 4 | linear_attention | `linear_attn.in_proj_qkv`=4bit-g64; `linear_attn.in_proj_z`=4bit-g64; `linear_attn.in_proj_b`=4bit-g64; `linear_attn.in_proj_a`=4bit-g64; `linear_attn.out_proj`=4bit-g64; `mlp.gate_proj`=4bit-g64; `mlp.up_proj`=4bit-g64; `mlp.down_proj`=4bit-g64 |
| layer 5 | linear_attention | `linear_attn.in_proj_qkv`=4bit-g64; `linear_attn.in_proj_z`=4bit-g64; `linear_attn.in_proj_b`=4bit-g64; `linear_attn.in_proj_a`=4bit-g64; `linear_attn.out_proj`=4bit-g64; `mlp.gate_proj`=4bit-g64; `mlp.up_proj`=4bit-g64; `mlp.down_proj`=4bit-g64 |
| layer 6 | linear_attention | `linear_attn.in_proj_qkv`=4bit-g64; `linear_attn.in_proj_z`=4bit-g64; `linear_attn.in_proj_b`=4bit-g64; `linear_attn.in_proj_a`=4bit-g64; `linear_attn.out_proj`=4bit-g64; `mlp.gate_proj`=4bit-g64; `mlp.up_proj`=4bit-g64; `mlp.down_proj`=4bit-g64 |
| layer 7 | full_attention | `self_attn.q_proj`=4bit-g64*; `self_attn.k_proj`=4bit-g64; `self_attn.v_proj`=4bit-g64; `self_attn.o_proj`=4bit-g64; `mlp.gate_proj`=4bit-g64; `mlp.up_proj`=4bit-g64; `mlp.down_proj`=4bit-g64 |
| layer 8 | linear_attention | `linear_attn.in_proj_qkv`=4bit-g64; `linear_attn.in_proj_z`=4bit-g64; `linear_attn.in_proj_b`=4bit-g64; `linear_attn.in_proj_a`=4bit-g64; `linear_attn.out_proj`=4bit-g64; `mlp.gate_proj`=4bit-g64; `mlp.up_proj`=4bit-g64; `mlp.down_proj`=4bit-g64 |
| layer 9 | linear_attention | `linear_attn.in_proj_qkv`=4bit-g64; `linear_attn.in_proj_z`=4bit-g64; `linear_attn.in_proj_b`=4bit-g64; `linear_attn.in_proj_a`=4bit-g64; `linear_attn.out_proj`=4bit-g64; `mlp.gate_proj`=4bit-g64; `mlp.up_proj`=4bit-g64; `mlp.down_proj`=4bit-g64 |
| layer 10 | linear_attention | `linear_attn.in_proj_qkv`=4bit-g64; `linear_attn.in_proj_z`=4bit-g64; `linear_attn.in_proj_b`=4bit-g64; `linear_attn.in_proj_a`=4bit-g64; `linear_attn.out_proj`=4bit-g64; `mlp.gate_proj`=4bit-g64; `mlp.up_proj`=4bit-g64; `mlp.down_proj`=4bit-g64 |
| layer 11 | full_attention | `self_attn.q_proj`=4bit-g64; `self_attn.k_proj`=4bit-g64; `self_attn.v_proj`=4bit-g64; `self_attn.o_proj`=4bit-g64; `mlp.gate_proj`=4bit-g64; `mlp.up_proj`=4bit-g64; `mlp.down_proj`=4bit-g64 |
| layer 12 | linear_attention | `linear_attn.in_proj_qkv`=4bit-g64; `linear_attn.in_proj_z`=4bit-g64; `linear_attn.in_proj_b`=4bit-g64; `linear_attn.in_proj_a`=4bit-g64; `linear_attn.out_proj`=4bit-g64; `mlp.gate_proj`=4bit-g64; `mlp.up_proj`=4bit-g64; `mlp.down_proj`=4bit-g64 |
| layer 13 | linear_attention | `linear_attn.in_proj_qkv`=4bit-g64; `linear_attn.in_proj_z`=4bit-g64; `linear_attn.in_proj_b`=4bit-g64; `linear_attn.in_proj_a`=4bit-g64; `linear_attn.out_proj`=4bit-g64; `mlp.gate_proj`=4bit-g64; `mlp.up_proj`=4bit-g64; `mlp.down_proj`=4bit-g64 |
| layer 14 | linear_attention | `linear_attn.in_proj_qkv`=4bit-g64; `linear_attn.in_proj_z`=4bit-g64; `linear_attn.in_proj_b`=4bit-g64; `linear_attn.in_proj_a`=4bit-g64; `linear_attn.out_proj`=4bit-g64; `mlp.gate_proj`=4bit-g64; `mlp.up_proj`=4bit-g64; `mlp.down_proj`=4bit-g64 |
| layer 15 | full_attention | `self_attn.q_proj`=4bit-g64; `self_attn.k_proj`=4bit-g64; `self_attn.v_proj`=4bit-g64; `self_attn.o_proj`=4bit-g64; `mlp.gate_proj`=4bit-g64; `mlp.up_proj`=4bit-g64; `mlp.down_proj`=4bit-g64 |
| layer 16 | linear_attention | `linear_attn.in_proj_qkv`=4bit-g64; `linear_attn.in_proj_z`=4bit-g64; `linear_attn.in_proj_b`=4bit-g64; `linear_attn.in_proj_a`=4bit-g64; `linear_attn.out_proj`=4bit-g64; `mlp.gate_proj`=4bit-g64; `mlp.up_proj`=4bit-g64; `mlp.down_proj`=4bit-g64 |
| layer 17 | linear_attention | `linear_attn.in_proj_qkv`=4bit-g64; `linear_attn.in_proj_z`=4bit-g64; `linear_attn.in_proj_b`=4bit-g64; `linear_attn.in_proj_a`=4bit-g64; `linear_attn.out_proj`=4bit-g64; `mlp.gate_proj`=4bit-g64; `mlp.up_proj`=4bit-g64; `mlp.down_proj`=4bit-g64 |
| layer 18 | linear_attention | `linear_attn.in_proj_qkv`=4bit-g64; `linear_attn.in_proj_z`=4bit-g64; `linear_attn.in_proj_b`=4bit-g64; `linear_attn.in_proj_a`=4bit-g64; `linear_attn.out_proj`=4bit-g64; `mlp.gate_proj`=4bit-g64; `mlp.up_proj`=4bit-g64; `mlp.down_proj`=4bit-g64 |
| layer 19 | full_attention | `self_attn.q_proj`=4bit-g64; `self_attn.k_proj`=4bit-g64; `self_attn.v_proj`=4bit-g64; `self_attn.o_proj`=4bit-g64; `mlp.gate_proj`=4bit-g64; `mlp.up_proj`=4bit-g64; `mlp.down_proj`=4bit-g64 |
| layer 20 | linear_attention | `linear_attn.in_proj_qkv`=4bit-g64; `linear_attn.in_proj_z`=4bit-g64; `linear_attn.in_proj_b`=4bit-g64; `linear_attn.in_proj_a`=4bit-g64; `linear_attn.out_proj`=4bit-g64; `mlp.gate_proj`=4bit-g64; `mlp.up_proj`=4bit-g64; `mlp.down_proj`=4bit-g64 |
| layer 21 | linear_attention | `linear_attn.in_proj_qkv`=4bit-g64; `linear_attn.in_proj_z`=4bit-g64; `linear_attn.in_proj_b`=4bit-g64; `linear_attn.in_proj_a`=4bit-g64; `linear_attn.out_proj`=4bit-g64; `mlp.gate_proj`=4bit-g64; `mlp.up_proj`=4bit-g64; `mlp.down_proj`=4bit-g64 |
| layer 22 | linear_attention | `linear_attn.in_proj_qkv`=4bit-g64; `linear_attn.in_proj_z`=4bit-g64; `linear_attn.in_proj_b`=4bit-g64; `linear_attn.in_proj_a`=4bit-g64; `linear_attn.out_proj`=4bit-g64; `mlp.gate_proj`=4bit-g64; `mlp.up_proj`=4bit-g64; `mlp.down_proj`=4bit-g64 |
| layer 23 | full_attention | `self_attn.q_proj`=4bit-g64; `self_attn.k_proj`=4bit-g64; `self_attn.v_proj`=4bit-g64; `self_attn.o_proj`=BF16*; `mlp.gate_proj`=4bit-g64; `mlp.up_proj`=4bit-g64; `mlp.down_proj`=6bit-g128* |


## 6. requested_quant 隔离（显式 fp16 请求模式）

- 源：`uniform-4bit-g64`；实际 source_dtype=`mlx-affine-4bit-g64` 不变；requested_quant=fp16；effective_profile=profile=ane-fp16+cpu-fp32；weight_conversion=`mlx-affine-dequant-to-cpu-fp32-then-ane-fp16`。
- 冷 cache_key：`172f0fed15f559e19e214f6b38e4796a96f8f9cc8f99e7ded3ef27aab059badf`（与 original 模式的 cache_key 不同：True）；manifest requested_quant=fp16、source_dtype 一致；源目录只读不变。
- IndexSignature preimage：`GhostAneEmbed|index-signature-v1|model=wemm-embedding-omni-0.9b|dimensions=1024|normalization=bf16_prefix|weight_source_sha256=a4e181b74baeb3949309a8effdc4f05ddfd179d952f9141d1f46e9a67407e526|profile=ane-fp16+cpu-fp32|compute_units=privateANE+CPU|source_dtype=mlx-affine-4bit-g64|requested_quant=fp16`
- fp16 请求 3 输入 × 5 维同源余弦最小值 0.999870267；与 original 模式输出最大绝对差 0.000000000；全部通过：True。日志 `t27-wemm-mlx-text-pack.uniform-4bit-g64.fp16.log`。

## 7. 拒绝行为（派生副本；真实 CLI --pack-only，非零退出与诊断）

| 用例 | 输入/篡改 | 预期诊断 | 实际退出码 | 实际命中诊断 | 结果 | 日志 |
| --- | --- | --- | ---: | --- | --- | --- |
| `bits-1` | quantization default bits=1 | bits=1, supported bits: 2, 3, 4, 5, 6, 8 | 1 | True | PASS | `t27-wemm-mlx-text-pack.reject-bits-1.log` |
| `bits-7` | quantization default bits=7 | bits=7, supported bits: 2, 3, 4, 5, 6, 8 | 1 | True | PASS | `t27-wemm-mlx-text-pack.reject-bits-7.log` |
| `group-16` | quantization default group_size=16 | group_size=16, supported group_size: 32, 64, 128 | 1 | True | PASS | `t27-wemm-mlx-text-pack.reject-group-16.log` |
| `group-256` | quantization default group_size=256 | group_size=256, supported group_size: 32, 64, 128 | 1 | True | PASS | `t27-wemm-mlx-text-pack.reject-group-256.log` |
| `mode-mxfp4` | non-affine mode=mxfp4 | mode 'mxfp4', only 'affine' is supported | 1 | True | PASS | `t27-wemm-mlx-text-pack.reject-mode-mxfp4.log` |
| `quant-method-bitsandbytes` | non-affine quant_method=bitsandbytes | quant_method, must be "mlx" or "affine" | 1 | True | PASS | `t27-wemm-mlx-text-pack.reject-quant-method-bitsandbytes.log` |
| `unknown-module` | unknown per-module override key | typo_proj, not a WeMM text-trunk quantizable module | 1 | True | PASS | `t27-wemm-mlx-text-pack.reject-unknown-module.log` |
| `override-bits-9` | per-module override bits=9 | model.language_model.layers.3.self_attn.q_proj, bits=9 | 1 | True | PASS | `t27-wemm-mlx-text-pack.reject-override-bits-9.log` |
| `alias-disagree` | quantization and quantization_config disagree | disagree | 1 | True | PASS | `t27-wemm-mlx-text-pack.reject-alias-disagree.log` |
| `missing-quantization-settings` | quantized U32 tensors without MLX quantization settings | packed U32 dtype, no MLX affine quantization settings | 1 | True | PASS | `t27-wemm-mlx-text-pack.reject-missing-quantization-settings.log` |
| `stray-stats-disabled` | stray scales/biases for config-disabled module | model.language_model.embed_tokens, stray MLX affine stats, not quantized by config.quantization | 1 | True | PASS | `t27-wemm-mlx-text-pack.reject-stray-stats-disabled.log` |
| `missing-scales` | MLX packed module missing .scales tensor | model.language_model.layers.0.mlp.gate_proj.scales, missing tensor | 1 | True | PASS | `t27-wemm-mlx-text-pack.reject-missing-scales.log` |
| `missing-biases` | MLX packed module missing .biases tensor | model.language_model.layers.0.mlp.gate_proj.biases, missing tensor | 1 | True | PASS | `t27-wemm-mlx-text-pack.reject-missing-biases.log` |
| `missing-weight` | MLX packed module missing .weight tensor | model.language_model.layers.3.self_attn.q_proj.weight, missing tensor | 1 | True | PASS | `t27-wemm-mlx-text-pack.reject-missing-weight.log` |
| `wrong-scales-shape` | MLX packed module wrong scales shape | model.language_model.layers.0.mlp.gate_proj.scales, has shape, expected [3584, 16] | 1 | True | PASS | `t27-wemm-mlx-text-pack.reject-wrong-scales-shape.log` |
| `wrong-weight-dtype` | MLX packed module weight dtype U16 (not U32) | model.language_model.layers.0.mlp.gate_proj.weight, U16, expected U32 packed uint32 | 1 | True | PASS | `t27-wemm-mlx-text-pack.reject-wrong-weight-dtype.log` |
| `missing-high-precision` | missing high-precision A_log tensor | model.language_model.layers.0.linear_attn.A_log, missing tensor | 1 | True | PASS | `t27-wemm-mlx-text-pack.reject-missing-high-precision.log` |
| `non-text-tensor` | non-text tensor in MLX text package | unsupported non-text tensor, model.visual.blocks.0.attn.qkv.weight | 1 | True | PASS | `t27-wemm-mlx-text-pack.reject-non-text-tensor.log` |
| `missing-tokenizer` | missing tokenizer.json | missing 'tokenizer.json' | 1 | True | PASS | `t27-wemm-mlx-text-pack.reject-missing-tokenizer.log` |
| `missing-model` | missing model.safetensors | missing 'model.safetensors' | 1 | True | PASS | `t27-wemm-mlx-text-pack.reject-missing-model.log` |

- 拒绝场景仅在 /tmp 派生副本（symlink 或稀疏头副本）上运行；只读源目录前后快照一致。

## 8. 诊断性 2-bit 极端源（记录差异，非正式验收门限）

2-bit 属于 T17 解码核可处理的边界位宽；本次额外生成诊断源用于验证布局/反量化，记录真实 ANE FP16 执行与同源 CPU FP32 反量化参考的偏差。该极端源不列入 T27 正式验收 manifest sources。

- `uniform-2bit-g64`（`mlx-affine-2bit-g64`）：冷就绪 9074.0 ms，同源余弦最小 0.994880400，全部 15 项通过=False；manifest 布局与 config 一致=True；源只读不变=True。

| case | 维度 | token 预期/实际 | L2 范数 | 同源余弦 | 官方高精度余弦（对照） | max abs | 结果 |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| `text-en-basic` | 1024 | 7/7 | 1.000126440 | 0.996981861 | 0.354725363 | 0.007324219 | PASS |
| `text-en-basic` | 64 | 7/7 | 0.998402299 | 0.998061803 | 0.639135894 | 0.018737793 | PASS |
| `text-en-basic` | 128 | 7/7 | 0.999959067 | 0.997316882 | 0.478032758 | 0.014953613 | PASS |
| `text-en-basic` | 256 | 7/7 | 1.000165214 | 0.997360376 | 0.398318930 | 0.012695313 | PASS |
| `text-en-basic` | 512 | 7/7 | 1.000012495 | 0.997011624 | 0.370645370 | 0.010253906 | PASS |
| `text-zh-basic` | 1024 | 11/11 | 0.999752757 | 0.994880400 | 0.272753636 | 0.012573242 | FAIL |
| `text-zh-basic` | 64 | 11/11 | 0.999923351 | 0.997668060 | 0.674625547 | 0.021484375 | PASS |
| `text-zh-basic` | 128 | 11/11 | 1.000377501 | 0.996506323 | 0.461011862 | 0.022949218 | PASS |
| `text-zh-basic` | 256 | 11/11 | 1.000134429 | 0.995592859 | 0.301485919 | 0.022949219 | PASS |
| `text-zh-basic` | 512 | 11/11 | 0.999866396 | 0.995039938 | 0.262147060 | 0.017944336 | PASS |
| `text-mixed-short` | 1024 | 24/24 | 1.000057373 | 0.995527915 | 0.282534093 | 0.010498047 | PASS |
| `text-mixed-short` | 64 | 24/24 | 0.999997770 | 0.997300176 | 0.467958626 | 0.027221680 | PASS |
| `text-mixed-short` | 128 | 24/24 | 0.999906256 | 0.996007027 | 0.410863796 | 0.023796082 | PASS |
| `text-mixed-short` | 256 | 24/24 | 0.999776023 | 0.995444742 | 0.290404365 | 0.020751953 | PASS |
| `text-mixed-short` | 512 | 24/24 | 1.000213992 | 0.995460177 | 0.272213373 | 0.014892578 | PASS |

- 说明：同一源 CPU FP32 自检输出与同源参考余弦约 0.999996（解码正确），且仅将反量化权重舍入 FP16 的 CPU 模拟余弦约 0.99999997；差异来自私有 ANE 的 FP16 激活/累加数值精度在 2-bit 极端源上的放大（仅 text-zh-basic 1024 维一项 0.994880 < 0.995，其余项均 ≥0.995）。3/4/5/6/8-bit 与 mixed 正式源均 ≥0.9997，满足门限。

## 9. 自动化测试与可重放命令

- 单测：`./build/wemm_mlx_source_tests` 51 checks / 0 failures（T17 21 个 MLX 夹具全位宽解码、解析/覆盖/拒绝、IndexSignature source_dtype 隔离）；日志副本 `t27-wemm-mlx-text-pack.unit-tests.txt`。
- 黑盒：`./build/wemm_mlx_blackbox_tests ./build/ghost-ane-embed /Volumes/外挂/cache/wemm-mlx-affine/manifest.json tools/t27_reference/references/WeMM-Embedding-Omni-0.9B/mlx_affine_cases.json`：正式 6 源 + rejects 共 177 checks / 0 failures / exit 0（其中拒绝子集 39 checks / 0 failures）；日志副本 `t27-wemm-mlx-text-pack.blackbox-tests.txt`、拒绝重放 `t27-wemm-mlx-text-pack.rejections-tests.txt`。
- 非 ANE 回归：ctest 12 项中 11 项通过、wemm_task_prompt 1 项因模型夹具缺失跳过（ctest exit 0），含 wemm_unit/model_metadata/ane_quant/gemma_mlx_converter 等，见 `t27-wemm-mlx-text-pack.ctest-quick.txt`；官方 BF16 dense 源 CPU FP32 自检 300/300 checks 通过（exit 0，actual device=cpu，ane_used=false），见 `t27-wemm-mlx-text-pack.dense-cpu-regression.json`。
- 生成源与参考：`tools/t27_reference/build_mlx_sources.py`（MLX 外部环境）、`tools/t27_reference/generate_reference.py`（外部 PyTorch 环境）；运行引擎本身不需要 Python。
- 证据 JSON：`t27-wemm-mlx-text-pack.json`（含完整实际向量、逐项预期、日志/清单/源代码路径）；原始日志、manifest 副本、IOReg、otool、拒绝日志均在同目录。

## 10. 结论与未决边界

- 正式 3/4/5/6/8-bit 与 mixed-overrides 共 6 个 MLX affine WeMM 文本包通过真实进程 CLI/HTTP：逐层布局与混合精度按 config 核对、冷热缓存/源只读/IndexSignature/source_dtype 隔离与同源 CPU FP32 反量化参考余弦门槛全部满足。
- 未决边界：2-bit 仅在诊断性极端源中记录 ANE FP16 数值精度导致单项余弦 0.994880（CPU FP32 同源约 0.999996）；不把它列入正式验收门限，若未来要求 2-bit 正式档位需增加 ANE 数值补偿设计。

