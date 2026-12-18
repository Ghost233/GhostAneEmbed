# T25b WeMM 维度与签名证据（真实引擎进程）

- 工单：GhostAneEmbed #32 [T25b] WeMM 维度与签名（父项 Home Repo #13，用户故事 16）
- 采集/整理时间（UTC）：2026-12-18T21:51:23Z
- 主机：macOS 27.2.1 / arm64 / macOS-27.2.1-arm64-arm-64bit
- 原生二进制：`0ee8166fd5ff5de8083e6a7fb3aae8bf2d8c6981ee363b2ac12014035456b03e`（`build/ghost-ane-embed`，C++20/ObjC++ 引擎，运行时零 Python 依赖）
- 模型：`tencent/WeMM-Embedding-Omni-0.9B` @ `027287f57de3d701f73361bfd35a141c997ebd81`；只读源目录 `/Volumes/外挂/cache/wemm-embedding-omni-0.9B-official`
- 官方参考：`tools/wemm_reference/references/WeMM-Embedding-Omni-0.9B`，manifest sha256 `a75caca29a49d4da63f9c602aaabb1349d92dfdfef4ef64c1c3b75193c071dac`，vectors.npz sha256 `436402c7afbea0f7342d96e9cc0e073eb335c3924220aa0ac677ab52f93f07fb`（外部 PyTorch 独立采集的 bf16_prefix MRL 参考）
- 证据类型：real-process CLI/HTTP blackbox runs captured in docs/evidence plus independent offline hashlib/reference verification
- 真实进程黑盒原始输出：`t25b-wemm-dim-signature.serving-blackbox.txt`（365 checks / 0 failures）与 `t25b-wemm-dim-signature.vision-regression.txt`（88 checks / 0 failures）；机器可读主结果：`t25b-wemm-dim-signature.json`

## 输入版本、只读源指纹与配置

| 只读源文件 | 独立 SHA-256（标准库 hashlib） | 用途 |
| --- | --- | --- |
| `config.json` | `10311c0ed6d37e1f48528f5b16bcf23166bd9b26bbb0c1797747948bdf696939` | `matryoshka_dimensions=[64,128,256,512,1024]`、`embedding_dimension=1024`、`pooling_normalization=bf16_prefix` |
| `model.safetensors` | `31da1f3998c44fb90a5bcd4ae3be6c99ccfbaa96f36fb33f928cc52b91d93e34` | 只读 BF16 权重源（1,921,263,018 bytes） |
| `tokenizer.json` | `40e444c744512f423da4c8443c47c21e22ff76056ba4e9796a81c04c13a9daf0` | 原生 WeMM 用户轮模板与 `<embedding>` 248077 分词 |

- 权重源聚合指纹（独立 hashlib `GhostAneEmbed|weight-source-v1`）：`047f7b43bf7face5fafb4e1843cf5cebea9424c4f7e2e2f3767afc51831b4557`
- 只读模型源目录条目、大小、mtime 在整个真实进程黑盒运行前后一致（服务只读 mmap，不写源目录）。
- 模型原生输出 1024 维；`config.json` 声明 `matryoshka_dimensions=[64, 128, 256, 512, 1024]`、`embedding_dimension=1024`、`embedding_inference.pooling_normalization=bf16_prefix`。
- 实际执行档位：`requested_quant=original`；`profile/effective_profile=ane-fp16+cpu-fp32`；`compute_units=privateANE+CPU`；`source_dtype=bf16-safetensors`；固定 64-token 短文本桶（含原生用户轮模板与末尾 `<embedding>` 248077）。

## 契约与实现（先截断后归一化）

- WeMM 原生 `bf16_prefix` 池化：取最后有效 `<embedding>` token 的 final RMSNorm hidden，保留前 1024 维并转 bfloat16；若请求维度 d<1024，先截断到前 d 维；再在 bfloat16 精度下对该前缀做 L2 归一化（分母 max(norm,1e-12)，商再舍入到 bfloat16），以 float32 返回。因此输出所有分量 bf16 可精确表示，范数误差在 bf16 精度内（门限 0.005）。
- 复用的既有实现：`mrl_prefix_pool(hidden, H, output_dimension, d)`（`src/wemm_tensor.cpp`）；`WemmAneModel::forward_short/forward_sequence` 增加可选 dimension 参数直接在最终 hidden 上按 d 池化；`WemmEmbeddingEngine` 从 config 收集 `mrl_dimensions` 并覆写 `embed_text` / 扩展 `embed_multimodal`；`embedding_http` 把校验后的维度传入后端，对 `bf16_prefix` 后端校验宽度并原样输出（不做 HTTP 侧二次 FP64 归一化），Gemma `l2` 路径保持 `normalize_mrl` 不变。
- `/props` 与 `/v1/models` 共享同一能力文档，报告 `output_dimensions=1024`、`mrl_dimensions=[64,128,256,512,1024]`、`normalization=bf16_prefix`、`index_signature`（1024 默认）、`index_signature_preimage`、`index_signatures`（五维）；`/v1/embeddings` 响应报告本次 `dimensions`、`normalization` 与对应 `index_signature`。

## 逐维签名预期（独立 hashlib）

单维签名预像：`GhostAneEmbed|index-signature-v1|model=wemm-embedding-omni-0.9b|dimensions=<d>|normalization=bf16_prefix|weight_source_sha256=<aggregate>|profile=ane-fp16+cpu-fp32|compute_units=privateANE+CPU`（显式 fp16 追加 `|requested_quant=fp16`）。

| 维度 | original 预期 index_signature | fp16 预期 index_signature | 不同 | 真实进程核验 |
| ---: | --- | --- | --- | --- |
| 64 | `6576c169c254d5dcc082ee0962f6247d51867d75a0f849cb75bef2efec648d01` | `32d121d5b4a3d8fef2f80760331e23851ab53f106de3e8d862a91acb5ed0c244` | True | PASS（/props、/v1/models、响应均与独立夹具一致） |
| 128 | `65074b7eb93ee21ba96b9030571135c1c78187d413de53ed3f79f8f9df2f057e` | `caf2d9d2a184b3e015d42589b43ffb2892aacf18b5cb267fc5ac6c1157d45cdb` | True | PASS（/props、/v1/models、响应均与独立夹具一致） |
| 256 | `c178b36ded29938a3f7c5cda2a884c64956f10cec5548af0c8e8c22c01478fee` | `9bffc1661bcfc435783ed9be568173718f6a180aaa8e66620dca1506d97059ac` | True | PASS（/props、/v1/models、响应均与独立夹具一致） |
| 512 | `c677ad8e15bf5c692421e80050226796d8876f4121740a460fc8e284291d174e` | `8f181bce6e21d2234bd0ee2da760d600269e21bb976fd488b28bfe1c188ca0ae` | True | PASS（/props、/v1/models、响应均与独立夹具一致） |
| 1024 | `efe0c60bcebf5293c8da80e1d5f29b4a52580ea275249fb5753f70d3bf22b60e` | `5f752279841453cf37f43f6e929138643015a6ad61b0925218cdda240261790d` | True | PASS（/props、/v1/models、响应均与独立夹具一致） |

- `/props index_signature_preimage`（1024 original）实际与预期逐字节一致：`GhostAneEmbed|index-signature-v1|model=wemm-embedding-omni-0.9b|dimensions=1024|normalization=bf16_prefix|weight_source_sha256=047f7b43bf7face5fafb4e1843cf5cebea9424c4f7e2e2f3767afc51831b4557|profile=ane-fp16+cpu-fp32|compute_units=privateANE+CPU`；`/v1/models` 响应逐字节等于 `{"object":"list","data":[<props>]}`。
- 真实进程黑盒逐项 PASS 记录：T25b GET /props and GET /v1/models return HTTP 200；T25b /props and /v1/models bodies are strict JSON；T25b /props identifies the single WeMM-Embedding-Omni-0.9B model；T25b /props reports native 1024, bf16_prefix normalization, original request and actual ANE/CPU profile；T25b /props mrl_dimensions is [64, 128, 256, 512, 1024]；T25b /props weight source aggregate and per-file SHA-256 match independently hashed pinned sources；T25b /props default 1024 index_signature, preimage, scheme and algorithm match independent SHA-256；T25b /props index_signatures has independent SHA-256 fixtures for all five dimensions；T25b /v1/models wraps the identical capability document (dimensions and signatures included)


## 正例：三官方输入 × 五维 MRL（真实 HTTP，逐项输入/预期/实际）

预期（每个 case × d）：HTTP 200 严格 JSON；`data[0].embedding` 恰 d 个有限值；全部值 bf16 可精确表示；`dimensions=d`、`normalization=bf16_prefix`、model/object/index 字段与真实 `usage` 正确；响应 `index_signature` 等于独立预期；L2 范数误差 ≤ 0.005；对 T19 官方 `vectors.npz` `<case>__<d>`（bf16_prefix 先截断后归一化参考）余弦 ≥ 0.999；d<1024 时与“对 native 1024 响应前 d 维做 FP64 重归一化”的最大绝对差 > 1e-4；显式 d=1024 与省略 dimensions 的默认响应向量逐值相等。

| case | 输入 raw | 维度 | HTTP | 实际 L2 范数 | 范数误差 | bf16 精确 | 官方余弦 | 与 full→renorm 最大绝对差 | 结果 |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | --- |
| text-en-basic | `hello world` | 64 | 200 | 0.999805000 | 0.000195000 | True | 0.999949000 | 0.001627000 | PASS |
| text-en-basic | `hello world` | 128 | 200 | 0.999802000 | 0.000198000 | True | 0.999926000 | 0.001001000 | PASS |
| text-en-basic | `hello world` | 256 | 200 | 0.999535000 | 0.000465000 | True | 0.999906000 | 0.000823000 | PASS |
| text-en-basic | `hello world` | 512 | 200 | 0.999195000 | 0.000805000 | True | 0.999884000 | 0.000600000 | PASS |
| text-en-basic | `hello world` | 1024 | 200 | 0.999969000 | 0.000031000 | True | 0.999880000 | 0.000000000 | PASS |
| text-zh-basic | `微信多模态嵌入模型` | 64 | 200 | 0.999580000 | 0.000420000 | True | 0.999957000 | 0.001471000 | PASS |
| text-zh-basic | `微信多模态嵌入模型` | 128 | 200 | 1.000366000 | 0.000366000 | True | 0.999937000 | 0.000877000 | PASS |
| text-zh-basic | `微信多模态嵌入模型` | 256 | 200 | 1.000168000 | 0.000168000 | True | 0.999921000 | 0.001186000 | PASS |
| text-zh-basic | `微信多模态嵌入模型` | 512 | 200 | 1.000056000 | 0.000056000 | True | 0.999913000 | 0.000588000 | PASS |
| text-zh-basic | `微信多模态嵌入模型` | 1024 | 200 | 1.000103000 | 0.000103000 | True | 0.999906000 | 0.000000000 | PASS |
| text-mixed-short | `GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。` | 64 | 200 | 1.000127000 | 0.000127000 | True | 0.999927000 | 0.000630000 | PASS |
| text-mixed-short | `GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。` | 128 | 200 | 0.999982000 | 0.000018000 | True | 0.999903000 | 0.001466000 | PASS |
| text-mixed-short | `GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。` | 256 | 200 | 1.000120000 | 0.000120000 | True | 0.999906000 | 0.001092000 | PASS |
| text-mixed-short | `GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。` | 512 | 200 | 1.000025000 | 0.000025000 | True | 0.999897000 | 0.000527000 | PASS |
| text-mixed-short | `GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。` | 1024 | 200 | 1.000041000 | 0.000041000 | True | 0.999889000 | 0.000000000 | PASS |

| 维度 | 预期余弦下限 | 实测最小余弦 | 预期范数误差上限 | 实测最大范数误差 | 实测最大 full→renorm 差值 | 结果 |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 64 | 0.999 | 0.999927000 | 0.005 | 0.000420000 | 0.001627000 | PASS |
| 128 | 0.999 | 0.999903000 | 0.005 | 0.000366000 | 0.001466000 | PASS |
| 256 | 0.999 | 0.999906000 | 0.005 | 0.000465000 | 0.001186000 | PASS |
| 512 | 0.999 | 0.999884000 | 0.005 | 0.000805000 | 0.000600000 | PASS |
| 1024 | 0.999 | 0.999880000 | 0.005 | 0.000103000 | 0（与省略默认响应逐值相等） | PASS |

- 实测多行逐项：15/15 MRL 向量 + 3/3 省略默认 1024 请求全部 PASS；原生 1024 向量范数误差 ≤ 0.000103、官方余弦最小 0.999880（与 T23 一致）。
- 省略 `dimensions` 默认 1024，与显式 `dimensions=1024` 向量逐值相等；响应均携带对应维度的 IndexSignature。
- 约 15 项“bf16 可精确表示”与范数/余弦/先截断后归一化检查全部 PASS；日志断言摘录：T25b all 15 MRL responses carry exactly the requested number of values；T25b all 15 MRL responses are finite；T25b all MRL response components are bf16-representable (bf16_prefix pooling)；T25b all MRL responses report dimensions, bf16_prefix normalization and standard fields；T25b all MRL responses report the real evaluated token usage；T25b all 15 MRL responses carry the correct per-dimension IndexSignature；T25b every sub-native MRL vector follows truncate-then-normalize rather than full-then-renorm (worst gap 0.001627)；T25b dimensions=64: all cases cos>=0.999 (min 0.999927) and norm error<=0.005 (worst 0.000420)；T25b dimensions=128: all cases cos>=0.999 (min 0.999903) and norm error<=0.005 (worst 0.000366)；T25b dimensions=256: all cases cos>=0.999 (min 0.999906) and norm error<=0.005 (worst 0.000465)；T25b dimensions=512: all cases cos>=0.999 (min 0.999884) and norm error<=0.005 (worst 0.000805)；T25b dimensions=1024: all cases cos>=0.999 (min 0.999880) and norm error<=0.005 (worst 0.000103)；valid request after all rejections still succeeds with the identical baseline vector；T25b valid dimensions=64 request recovers after illegal-dimension rejections with the identical vector；T25b startup log records bf16_prefix MRL protocol, order and supported dimensions；T25b request log records dim=64 for MRL requests on the 7-token case；T25b request log records dim=128 for MRL requests on the 7-token case；T25b request log records dim=256 for MRL requests on the 7-token case；T25b request log records dim=512 for MRL requests on the 7-token case；T25b request log records dim=1024 for MRL requests on the 7-token case


## 非法维度拒绝与恢复（逐项输入/预期/实际）

预期：下列请求均 HTTP 400 JSON `{"error":...}`，错误提及 `dimensions`；整数不在支持集合时还列出 `[64, 128, 256, 512, 1024]`；在 HTTP 校验层直接拒绝、不调用后端；拒绝后合法请求恢复并与拒绝前逐值相等。

| 请求 dimensions 字面量 | 预期 | 实际 HTTP | 实际结果 | 结果 |
| --- | --- | ---: | --- | --- |
| `0` | HTTP 400 naming dimensions and supported set [64, 128, 256, 512, 1024] | 400 | HTTP 400 JSON error mentioning dimensions and [64, 128, 256, 512, 1024] | PASS |
| `-1` | HTTP 400 naming dimensions and supported set [64, 128, 256, 512, 1024] | 400 | HTTP 400 JSON error mentioning dimensions and [64, 128, 256, 512, 1024] | PASS |
| `-64` | HTTP 400 naming dimensions and supported set [64, 128, 256, 512, 1024] | 400 | HTTP 400 JSON error mentioning dimensions and [64, 128, 256, 512, 1024] | PASS |
| `1` | HTTP 400 naming dimensions and supported set [64, 128, 256, 512, 1024] | 400 | HTTP 400 JSON error mentioning dimensions and [64, 128, 256, 512, 1024] | PASS |
| `16` | HTTP 400 naming dimensions and supported set [64, 128, 256, 512, 1024] | 400 | HTTP 400 JSON error mentioning dimensions and [64, 128, 256, 512, 1024] | PASS |
| `32` | HTTP 400 naming dimensions and supported set [64, 128, 256, 512, 1024] | 400 | HTTP 400 JSON error mentioning dimensions and [64, 128, 256, 512, 1024] | PASS |
| `63` | HTTP 400 naming dimensions and supported set [64, 128, 256, 512, 1024] | 400 | HTTP 400 JSON error mentioning dimensions and [64, 128, 256, 512, 1024] | PASS |
| `65` | HTTP 400 naming dimensions and supported set [64, 128, 256, 512, 1024] | 400 | HTTP 400 JSON error mentioning dimensions and [64, 128, 256, 512, 1024] | PASS |
| `127` | HTTP 400 naming dimensions and supported set [64, 128, 256, 512, 1024] | 400 | HTTP 400 JSON error mentioning dimensions and [64, 128, 256, 512, 1024] | PASS |
| `129` | HTTP 400 naming dimensions and supported set [64, 128, 256, 512, 1024] | 400 | HTTP 400 JSON error mentioning dimensions and [64, 128, 256, 512, 1024] | PASS |
| `255` | HTTP 400 naming dimensions and supported set [64, 128, 256, 512, 1024] | 400 | HTTP 400 JSON error mentioning dimensions and [64, 128, 256, 512, 1024] | PASS |
| `257` | HTTP 400 naming dimensions and supported set [64, 128, 256, 512, 1024] | 400 | HTTP 400 JSON error mentioning dimensions and [64, 128, 256, 512, 1024] | PASS |
| `511` | HTTP 400 naming dimensions and supported set [64, 128, 256, 512, 1024] | 400 | HTTP 400 JSON error mentioning dimensions and [64, 128, 256, 512, 1024] | PASS |
| `513` | HTTP 400 naming dimensions and supported set [64, 128, 256, 512, 1024] | 400 | HTTP 400 JSON error mentioning dimensions and [64, 128, 256, 512, 1024] | PASS |
| `768` | HTTP 400 naming dimensions and supported set [64, 128, 256, 512, 1024] | 400 | HTTP 400 JSON error mentioning dimensions and [64, 128, 256, 512, 1024] | PASS |
| `2047` | HTTP 400 naming dimensions and supported set [64, 128, 256, 512, 1024] | 400 | HTTP 400 JSON error mentioning dimensions and [64, 128, 256, 512, 1024] | PASS |
| `2048` | HTTP 400 naming dimensions and supported set [64, 128, 256, 512, 1024] | 400 | HTTP 400 JSON error mentioning dimensions and [64, 128, 256, 512, 1024] | PASS |
| `4096` | HTTP 400 naming dimensions and supported set [64, 128, 256, 512, 1024] | 400 | HTTP 400 JSON error mentioning dimensions and [64, 128, 256, 512, 1024] | PASS |
| `1024.0` | HTTP 400 naming dimensions | 400 | HTTP 400 JSON error mentioning dimensions | PASS |
| `256.5` | HTTP 400 naming dimensions | 400 | HTTP 400 JSON error mentioning dimensions | PASS |
| `"256"` | HTTP 400 naming dimensions | 400 | HTTP 400 JSON error mentioning dimensions | PASS |
| `true` | HTTP 400 naming dimensions | 400 | HTTP 400 JSON error mentioning dimensions | PASS |
| `false` | HTTP 400 naming dimensions | 400 | HTTP 400 JSON error mentioning dimensions | PASS |
| `null` | HTTP 400 naming dimensions | 400 | HTTP 400 JSON error mentioning dimensions | PASS |
| `[64]` | HTTP 400 naming dimensions | 400 | HTTP 400 JSON error mentioning dimensions | PASS |
| `{"value":256}` | HTTP 400 naming dimensions | 400 | HTTP 400 JSON error mentioning dimensions | PASS |
| `1e20` | HTTP 400 naming dimensions | 400 | HTTP 400 JSON error mentioning dimensions | PASS |
| `18446744073709551616` | HTTP 400 naming dimensions | 400 | HTTP 400 JSON error mentioning dimensions | PASS |

- 28/28 非法维度用例 PASS（0、负数、1/16/32/63/65/127/129/255/257/511/513/768/2047/2048/4096、1024.0、256.5、字符串 "256"、true、false、null、[64]、{"value":256}、1e20、18446744073709551616）。
- 拒绝后恢复：默认 1024 请求 HTTP 200 且向量与拒绝前逐值相同；`dimensions=64` 请求 HTTP 200 且向量与拒绝前逐值相同、携带 dim-64 签名。
- 后端调用计数在拒绝期间不变：真实服务日志在拒绝后仍只记录此前成功请求（`wemm request rejected` 不增加，非法维度全部在 HTTP 层 400）。

## 多模态补充：T40 image+text 首例五维（真实 HTTP）

- case `image-square-only`，输入 `{"image":"tools/wemm_vision_reference/images/square_gradient_96x96.png"}`；vision 参考仅含 1024 维 final，因此余弦对官方 1024 final 的 L2 归一化前 d 维切片（与官方 MRL d 同方向）；数值池化语义由文本 MRL 官方逐维参考与 bf16/截断不变量证明。

| 维度 | HTTP | 实际 L2 范数 | 范数误差 | bf16 精确 | 官方 final 前缀方向余弦 | 与 full→renorm 差值 | 签名/usage | 结果 |
| ---: | ---: | ---: | ---: | --- | ---: | ---: | --- | --- |
| 64 | 200 | 1.000336000 | 0.000336000 | True | 0.999981000 | 0.001815000 | 均一致 | PASS |
| 128 | 200 | 1.000069000 | 0.000069000 | True | 0.999976000 | 0.000886000 | 均一致 | PASS |
| 256 | 200 | 1.000039000 | 0.000039000 | True | 0.999966000 | 0.001107000 | 均一致 | PASS |
| 512 | 200 | 0.999678000 | 0.000322000 | True | 0.999956000 | 0.000703000 | 均一致 | PASS |
| 1024 | 200 | 1.000250000 | 0.000250000 | True | 0.999951000 | 0.000000000 | 均一致 | PASS |

- 视觉回归 `wemm_vision_blackbox_tests` 88 checks / 0 failures；`/props` 在 vision-bearing checkpoint 报告同一 bf16_prefix MRL 五维与五个签名；非法维度 2048 与字符串 "256" 均 HTTP 400 并恢复。

## 硬件/执行分布与外部采集状态

- T25b 未改动 24 层 ANE 主干 kernel（96 个常驻 FP16 MIL/IOSurface kernel）；真实进程日志逐次确认 `ane_layers=24 ane_kernels=96 dim=<d>` 与 token 数/耗时分解；同一 WeMM 0.9B 私有 ANE 引擎的外部 IOReport/ioreg 硬件跟踪见 T23 证据：`docs/evidence/t23-wemm-0.9b-text-service.trace-wemm-service.json` 与 `docs/evidence/t23-wemm-0.9b-text-service.md`（未在 T25b 重复采集；避免以汇总冒充逐款跟踪，特此注明）。
- 外部采集脚本 `tools/t25b_reference/collect_evidence.py` 与说明 `tools/t25b_reference/README.md` 已交付，可在 ANE 资源空闲时重放并保存原始 HTTP/ioreg 硬件跟踪文件；本次真实进程黑盒正式运行已完成（365 checks / 0 failures），外部采集器重跑尝试因同时段其它任务约 50 个并发引擎进程争用共享 ANE 资源，服务在等待窗口内未就绪（进程均已按精确 PID 终止），该次采集不作为通过证据。

## 验证命令与退出码

| 命令 | 退出码 | 结果 |
| --- | ---: | --- |
| `./build/wemm_tests` | 0 | 54 checks, 0 failures |
| `./build/model_metadata_tests` | 0 | 136 checks, 0 failures（含 WeMM 五维独立 SHA-256 夹具） |
| `./build/embedding_http_tests` | 0 | 191 checks, 0 failures（bf16_prefix 维度透传/不再二次归一化/非法维度） |
| `./build/ane_quant_tests` | 0 | 98 checks, 0 failures（五维签名元数据） |
| `./build/instance_alias_tests` | 0 | 57 checks, 0 failures |
| `./build/wemm_serving_tests ./build/ghost-ane-embed <WeMM> <T19 reference>` | 0 | 365 checks, 0 failures（真实 WeMM 进程 T25b 正例/拒绝/恢复/日志/只读源） |
| `./build/wemm_vision_blackbox_tests ./build/ghost-ane-embed <WeMM> <vision reference> <images>` | 0 | 88 checks, 0 failures（T40 回归 + 多模态 MRL） |
| `ctest --test-dir build -R "^(wemm_unit|model_metadata|embedding_http|ane_quant|instance_alias)$"` | 0 | 5/5 tests passed |
| `./build/ghost-ane-embed --help` | 0 | 含 64/128/256/512/1024 与先截断后归一化说明（`t25b-wemm-dim-signature.help.txt`） |

- 未重跑的历史重型黑盒：`ane_quant_blackbox_tests`（已按五维更新期望但未执行，T28 已有原始/显式档位独立档案）、其它 Gemma 历史黑盒；按测试分层纪律不重复。
- 未决风险：外部采集器原始 HTTP/ioreg 重跑受共享 ANE 资源争用影响未完成；T25b 的 CLI/HTTP 真实进程黑盒与独立参考/哈希核对已通过，ANE 硬件归属证据引用同引擎 T23/T40 独立跟踪。

## 汇总

- 总体结果：PASS（真实进程黑盒 365+88 checks 全部 0 failures；五个单测 536 checks 全部 0 failures；独立 hashlib 五维签名与 T19 官方逐维余弦全部通过）。
- 范围边界：长上下文服务 T24、任务前缀 T25a、批量 T25c 不在本单；显式 fp16 五维签名的真实进程黑盒未在本单重复运行，由单测独立夹具与更新后的历史期望覆盖。
