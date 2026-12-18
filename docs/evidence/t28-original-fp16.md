# T28 原始权重与显式 FP16 证据（--ane-quant original / fp16）

工单：Ghost233/GhostAneEmbed#37（关联 Home Repo 总 issue #13，用户故事 13、14）。

- 采集时间（UTC）：2026-12-18T18:54:12Z
- 机器/系统：arm64 / macOS-27.2.1-arm64-arm-64bit
- 引擎二进制：`/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t28-original-explicit-fp16/build/ghost-ane-embed`（sha256 `033028ee4a9db404c5947ccf3c1bd51ed375ec69e40039ace0d5486349a43b5c`）
- 基准 HEAD：b8ce31d02767fdabe572c9086c555959213b1cc385b85de67cf16881c5bd2e33
- 运行时：ghost-ane-embed 原生进程零 Python 依赖；本采集器与独立 numpy 复核仅用于外部验收。

## 语义与口径

- --ane-quant 默认 original；本构建实现 original 与显式 fp16。auto、w8a16、w8a8、w4a16 是保留但未实现的档位，明确非零报错（退出码 1）；未知值/缺少值/重复/非服务模式用法退出码 2。
- 查询字段分开报告：requested_quant（请求模式）、source_dtype（只读源实际类型）、effective_profile 与 profile（实际执行档位）、weight_conversion（源到执行的转换路线）。GET /props、GET /v1/models 与 POST /v1/embeddings 均携带这些字段。
- Gemma：源是 fp16 ML Program + bf16 外部嵌入表，original 与显式 fp16 的实际执行档位都是 fp16（源图直通，不二次量化）；两种请求模式通过 requested_quant 区分。
- WeMM：源是 bf16 safetensors；私有 ANE kernel 权重为 FP16，因此 original 仍执行必要的 BF16→FP16 编码（不冒充未转换），不进一步做 W8A16/W8A8/W4A16；显式 fp16 同样实际执行 ane-fp16+cpu-fp32，由 requested_quant 区分。
- 误差口径：最大绝对误差与均方根误差按有限且未溢出元素统计；溢出计数单列。

## CLI 逐项输入 / 预期 / 实际

| 输入 | 预期 | 实际退出码 | 结果 |
| --- | --- | --- | --- |
| `--help` | exit 0; documents --ane-quant implemented original/fp16, reserved auto/w8a16/w8a8/w4a16, unknown exit code 2, metadata fields | 0 | PASS |
| `--ane-quant auto` | non-zero exit (1); explicit diagnostic says only original and fp16 are implemented in this build | 1 | PASS |
| `--ane-quant w8a16` | non-zero exit (1); explicit diagnostic says only original and fp16 are implemented in this build | 1 | PASS |
| `--ane-quant w8a8` | non-zero exit (1); explicit diagnostic says only original and fp16 are implemented in this build | 1 | PASS |
| `--ane-quant w4a16` | non-zero exit (1); explicit diagnostic says only original and fp16 are implemented in this build | 1 | PASS |
| `--ane-quant bogus` | exit code 2; invalid value diagnostic naming --ane-quant and only original/fp16 implemented | 2 | PASS |
| `--ane-quant FP16` | exit code 2; invalid value diagnostic naming --ane-quant and only original/fp16 implemented | 2 | PASS |
| `--ane-quant auto2` | exit code 2; invalid value diagnostic naming --ane-quant and only original/fp16 implemented | 2 | PASS |
| `--ane-quant` | exit code 2; requires a value | 2 | PASS |
| `--ane-quant fp16 --ane-quant original` | exit code 2; duplicate option rejected | 2 | PASS |
| `--ane-quant fp16 --self-check -m /nonexistent` | exit code 2; --ane-quant is serving-only | 2 | PASS |
| `--ane-quant original --version` | exit 0; version printed | 0 | PASS |

## 原始权重统计与 BF16→FP16 转换误差

### gemma

- 源文件：`embeddings.bf16`，134217728 元素，BF16 little-endian external embedding table (262144 x 512)。
- 原始 BF16 值域：[-0.5234375, 0.392578125]，abs max 0.5234375，非有限源值 0。
- 原始 BF16→FP16：溢出计数 0，最大绝对误差 2.98023224e-08，均方根误差 2.26726921e-10，非零误差元素 12138，次正规下溢到零 80。
- 输入路径 BF16→FP32×√512→FP16：值域 [-11.844038, 8.88302898]，abs max 11.844038，溢出计数 0，最大绝对误差 0.00361442566，均方根误差 0.000210606828，非零误差元素 134217727，次正规下溢到零 4。
- ML Program 权重：FP16 ML Program (EmbeddingGemma2Text.mlpackage, compute_precision FLOAT16 validated by T03/T13a)；转换路线 `source-fp16-passthrough-no-requantization`；未施加 BF16→FP16 转换（误差 0/溢出 0）。

### wemm

- 源文件：`model.safetensors`；引擎实际加载文本主干范围 model.language_model.*：320 个张量 / 752145216 元素，dtype 分布 {'BF16': 320}。
- 主干源值域：[-13.0625, 8.375]，abs max 13.0625，非有限源值 0。
- 主干 BF16→FP16：溢出计数 0，最大绝对误差 2.98023224e-08，均方根误差 4.21972718e-10，非零误差元素 234221，次正规下溢到零 1424。
- 整份 checkpoint 全部 BF16 张量（含媒体塔，参考对照）：718 张量 / 960585537 元素；值域 [-23, 23.625]，溢出 0，最大绝对误差 2.98023224e-08，均方根误差 4.23136635e-10。
- ANE 编码：bf16-source-to-required-ane-fp16-no-lower-bit-requant；必需原因：private AppleNeuralEngine MIL conv kernels accept FP16 weight blobs in this build。

## gemma 服务实测

### 元数据与档位字段

| 运行 | ready | requested_quant | source_dtype | effective_profile / profile | weight_conversion | /props 签名 |
| --- | --- | --- | --- | --- | --- | --- |
| default_original_cold | True | `original` | `fp16-mlprogram+bf16-embedding-table` | `fp16` / `fp16` | `source-fp16-passthrough-no-requantization` | `0eef29abb723974fdad0778fd1c15932f79d6047deff01edc7b6fffefb0ac403` |
| explicit_original_warm | True | `original` | `fp16-mlprogram+bf16-embedding-table` | `fp16` / `fp16` | `source-fp16-passthrough-no-requantization` | `0eef29abb723974fdad0778fd1c15932f79d6047deff01edc7b6fffefb0ac403` |
| fp16_cold | True | `fp16` | `fp16-mlprogram+bf16-embedding-table` | `fp16` / `fp16` | `source-fp16-passthrough-no-requantization` | `cbb9694b021f55b898c2793c55ac46b746e54394f109e0aed1621da4b9ba5206` |
| fp16_warm | True | `fp16` | `fp16-mlprogram+bf16-embedding-table` | `fp16` / `fp16` | `source-fp16-passthrough-no-requantization` | `cbb9694b021f55b898c2793c55ac46b746e54394f109e0aed1621da4b9ba5206` |

- 字段在 /props、/v1/models、/v1/embeddings 全部一致：True。
- original 签名 `0eef29abb723974fdad0778fd1c15932f79d6047deff01edc7b6fffefb0ac403`，fp16 签名 `cbb9694b021f55b898c2793c55ac46b746e54394f109e0aed1621da4b9ba5206`；不同：True；每维签名全部不同：True。
- original preimage：`GhostAneEmbed|index-signature-v1|model=embeddinggemma-2|dimensions=768|normalization=l2|weight_source_sha256=e8a4b78fdd9c3a6785e8a461477e59228fce48af8d72a9b7d6ba8053bb1baee8|profile=fp16|compute_units=cpuAndNeuralEngine`
- fp16 preimage：`GhostAneEmbed|index-signature-v1|model=embeddinggemma-2|dimensions=768|normalization=l2|weight_source_sha256=e8a4b78fdd9c3a6785e8a461477e59228fce48af8d72a9b7d6ba8053bb1baee8|profile=fp16|compute_units=cpuAndNeuralEngine|requested_quant=fp16`（等于 original + |requested_quant=fp16：True）。

### 官方参考向量对比（输入 / 预期 / 实际）

| 运行 | 用例 | 输入摘要 | 预期 | 维度 | 有限 | L2 范数 | 官方余弦 ≥ 门限 | max_abs_diff | 结果 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| default_original_cold | `text-en-short` | hello world | 余弦 ≥ 0.999 | 768 | True | 0.999999995 | 0.999995605115 ≥ 0.999 | 0.000343754957 | PASS |
| default_original_cold | `text-en-sentence` | The quick brown fox jumps over the lazy dog. | 余弦 ≥ 0.999 | 768 | True | 1.000000000 | 0.999984093537 ≥ 0.999 | 0.000655552333 | PASS |
| default_original_cold | `text-zh-basic` | 北京今天的天气怎么样？ | 余弦 ≥ 0.999 | 768 | True | 0.999999997 | 0.999997235884 ≥ 0.999 | 0.000286234497 | PASS |
| default_original_cold | `text-code` | def add(a, b):     return a + b  | 余弦 ≥ 0.999 | 768 | True | 1.000000001 | 0.999991984831 ≥ 0.999 | 0.000538364025 | PASS |
| default_original_cold | `text-multilingual` | GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。 | 余弦 ≥ 0.999 | 768 | True | 1.000000005 | 0.999993889630 ≥ 0.999 | 0.000449381785 | PASS |
| default_original_cold | `text-raw-literal` | task: search result / query: What is the capi... | 余弦 ≥ 0.999 | 768 | True | 0.999999998 | 0.999997156520 ≥ 0.999 | 0.000266000778 | PASS |
| default_original_cold | `text-punctuation-whitespace` |   Leading and trailing spaces, commas, semico... | 余弦 ≥ 0.999 | 768 | True | 1.000000000 | 0.999994433434 ≥ 0.999 | 0.000356175015 | PASS |
| default_original_cold | `text-near-bucket` | A local embedding service should be predictab... | 余弦 ≥ 0.999 | 768 | True | 1.000000003 | 0.999995499240 ≥ 0.999 | 0.000393126129 | PASS |
| default_original_cold | `text-at-bucket-64` | EmbeddingGemma 2 maps text into a shared vect... | 余弦 ≥ 0.999 | 768 | True | 1.000000000 | 0.999995401067 ≥ 0.999 | 0.000364790667 | PASS |
| explicit_original_warm | `text-en-short` | hello world | 余弦 ≥ 0.999 | 768 | True | 0.999999995 | 0.999995605115 ≥ 0.999 | 0.000343754957 | PASS |
| explicit_original_warm | `text-en-sentence` | The quick brown fox jumps over the lazy dog. | 余弦 ≥ 0.999 | 768 | True | 1.000000000 | 0.999984093537 ≥ 0.999 | 0.000655552333 | PASS |
| explicit_original_warm | `text-zh-basic` | 北京今天的天气怎么样？ | 余弦 ≥ 0.999 | 768 | True | 0.999999997 | 0.999997235884 ≥ 0.999 | 0.000286234497 | PASS |
| explicit_original_warm | `text-code` | def add(a, b):     return a + b  | 余弦 ≥ 0.999 | 768 | True | 1.000000001 | 0.999991984831 ≥ 0.999 | 0.000538364025 | PASS |
| explicit_original_warm | `text-multilingual` | GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。 | 余弦 ≥ 0.999 | 768 | True | 1.000000005 | 0.999993889630 ≥ 0.999 | 0.000449381785 | PASS |
| explicit_original_warm | `text-raw-literal` | task: search result / query: What is the capi... | 余弦 ≥ 0.999 | 768 | True | 0.999999998 | 0.999997156520 ≥ 0.999 | 0.000266000778 | PASS |
| explicit_original_warm | `text-punctuation-whitespace` |   Leading and trailing spaces, commas, semico... | 余弦 ≥ 0.999 | 768 | True | 1.000000000 | 0.999994433434 ≥ 0.999 | 0.000356175015 | PASS |
| explicit_original_warm | `text-near-bucket` | A local embedding service should be predictab... | 余弦 ≥ 0.999 | 768 | True | 1.000000003 | 0.999995499240 ≥ 0.999 | 0.000393126129 | PASS |
| explicit_original_warm | `text-at-bucket-64` | EmbeddingGemma 2 maps text into a shared vect... | 余弦 ≥ 0.999 | 768 | True | 1.000000000 | 0.999995401067 ≥ 0.999 | 0.000364790667 | PASS |
| fp16_cold | `text-en-short` | hello world | 余弦 ≥ 0.999 | 768 | True | 0.999999995 | 0.999995605115 ≥ 0.999 | 0.000343754957 | PASS |
| fp16_cold | `text-en-sentence` | The quick brown fox jumps over the lazy dog. | 余弦 ≥ 0.999 | 768 | True | 1.000000000 | 0.999984093537 ≥ 0.999 | 0.000655552333 | PASS |
| fp16_cold | `text-zh-basic` | 北京今天的天气怎么样？ | 余弦 ≥ 0.999 | 768 | True | 0.999999997 | 0.999997235884 ≥ 0.999 | 0.000286234497 | PASS |
| fp16_cold | `text-code` | def add(a, b):     return a + b  | 余弦 ≥ 0.999 | 768 | True | 1.000000001 | 0.999991984831 ≥ 0.999 | 0.000538364025 | PASS |
| fp16_cold | `text-multilingual` | GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。 | 余弦 ≥ 0.999 | 768 | True | 1.000000005 | 0.999993889630 ≥ 0.999 | 0.000449381785 | PASS |
| fp16_cold | `text-raw-literal` | task: search result / query: What is the capi... | 余弦 ≥ 0.999 | 768 | True | 0.999999998 | 0.999997156520 ≥ 0.999 | 0.000266000778 | PASS |
| fp16_cold | `text-punctuation-whitespace` |   Leading and trailing spaces, commas, semico... | 余弦 ≥ 0.999 | 768 | True | 1.000000000 | 0.999994433434 ≥ 0.999 | 0.000356175015 | PASS |
| fp16_cold | `text-near-bucket` | A local embedding service should be predictab... | 余弦 ≥ 0.999 | 768 | True | 1.000000003 | 0.999995499240 ≥ 0.999 | 0.000393126129 | PASS |
| fp16_cold | `text-at-bucket-64` | EmbeddingGemma 2 maps text into a shared vect... | 余弦 ≥ 0.999 | 768 | True | 1.000000000 | 0.999995401067 ≥ 0.999 | 0.000364790667 | PASS |
| fp16_warm | `text-en-short` | hello world | 余弦 ≥ 0.999 | 768 | True | 0.999999995 | 0.999995605115 ≥ 0.999 | 0.000343754957 | PASS |
| fp16_warm | `text-en-sentence` | The quick brown fox jumps over the lazy dog. | 余弦 ≥ 0.999 | 768 | True | 1.000000000 | 0.999984093537 ≥ 0.999 | 0.000655552333 | PASS |
| fp16_warm | `text-zh-basic` | 北京今天的天气怎么样？ | 余弦 ≥ 0.999 | 768 | True | 0.999999997 | 0.999997235884 ≥ 0.999 | 0.000286234497 | PASS |
| fp16_warm | `text-code` | def add(a, b):     return a + b  | 余弦 ≥ 0.999 | 768 | True | 1.000000001 | 0.999991984831 ≥ 0.999 | 0.000538364025 | PASS |
| fp16_warm | `text-multilingual` | GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。 | 余弦 ≥ 0.999 | 768 | True | 1.000000005 | 0.999993889630 ≥ 0.999 | 0.000449381785 | PASS |
| fp16_warm | `text-raw-literal` | task: search result / query: What is the capi... | 余弦 ≥ 0.999 | 768 | True | 0.999999998 | 0.999997156520 ≥ 0.999 | 0.000266000778 | PASS |
| fp16_warm | `text-punctuation-whitespace` |   Leading and trailing spaces, commas, semico... | 余弦 ≥ 0.999 | 768 | True | 1.000000000 | 0.999994433434 ≥ 0.999 | 0.000356175015 | PASS |
| fp16_warm | `text-near-bucket` | A local embedding service should be predictab... | 余弦 ≥ 0.999 | 768 | True | 1.000000003 | 0.999995499240 ≥ 0.999 | 0.000393126129 | PASS |
| fp16_warm | `text-at-bucket-64` | EmbeddingGemma 2 maps text into a shared vect... | 余弦 ≥ 0.999 | 768 | True | 1.000000000 | 0.999995401067 ≥ 0.999 | 0.000364790667 | PASS |

### 缓存键、入口隔离与切换恢复

| 运行 | 决策/命中 | 缓存键 | requested_quant | 实际 profile | 编译/准备调用 |
| --- | --- | --- | --- | --- | --- |
| default_original_cold | miss/compile | `e6bd1a8dfd3197208795418220325f7b7b3d6621ed702531fbe5191cab0fc50e` | `original` | `fp16` | compile_calls=1 |
| explicit_original_warm | hit/load | `e6bd1a8dfd3197208795418220325f7b7b3d6621ed702531fbe5191cab0fc50e` | `original` | `fp16` | compile_calls=0 |
| fp16_cold | miss/compile | `08da471ae7cab26fbf46cccd767150b7a40c29642e9caceeb09ef97cf89f6405` | `fp16` | `fp16` | compile_calls=1 |
| fp16_warm | hit/load | `08da471ae7cab26fbf46cccd767150b7a40c29642e9caceeb09ef97cf89f6405` | `fp16` | `fp16` | compile_calls=0 |

- original 缓存键：`e6bd1a8dfd3197208795418220325f7b7b3d6621ed702531fbe5191cab0fc50e`；fp16 缓存键：`08da471ae7cab26fbf46cccd767150b7a40c29642e9caceeb09ef97cf89f6405`；二者不同：True。
- 跨档位篡改：输入 replace original manifest requested_quant=original with requested_quant=fp16；预期：cross-mode manifest is rejected, never reused as original; rebuilt and restored to original；实际：ready=True，恢复 original 清单=True，日志：`ghost-ane-embed: coreml cache decision=invalid action=compile key=e6bd1a8dfd3197208795418220325f7b7b3d6621ed702531fbe5191cab0fc50e source_fingerprint=010b870911c64c0debc1e7532e181ce1755956923cd531707ebe49f8ca94a8ec profile=fp16 compute_units=cpuAndNeuralEngine bucket_tokens=64 manifest=/Volumes/外挂/cache/ghostane-t28-cache/gemma/coreml/e6bd1a8dfd3197208795418220325f7b7b3d6621ed702531fbe5191cab0fc50e/manifest.json artifact=/Volumes/外挂/cache/ghostane-t28-cache/gemma/coreml/e6bd1a8dfd3197208795418220325f7b7b3d6621ed702531fbe5191cab0fc50e/EmbeddingGemma2Text.mlmodelc validate_ms=0.185 compile_ms=7408.243 load_ms=28547.574 total_ms=66684.884 compile_calls=1 reason="manifest config mismatch for requested_quant: found 'fp16', expected 'original'"`。

### original vs 显式 fp16 实测输出

| 用例 | 输入摘要 | 预期 | 余弦(original, fp16) | max_abs_diff | 逐值相同 |
| --- | --- | --- | --- | --- | --- |
| `text-en-short` | hello world | original and explicit fp16 both clear official cosine >= 0.999 | 1.000000000000 | 0 | True |
| `text-en-sentence` | The quick brown fox jumps over the lazy dog. | original and explicit fp16 both clear official cosine >= 0.999 | 1.000000000000 | 0 | True |
| `text-zh-basic` | 北京今天的天气怎么样？ | original and explicit fp16 both clear official cosine >= 0.999 | 1.000000000000 | 0 | True |
| `text-code` | def add(a, b):     return a + b  | original and explicit fp16 both clear official cosine >= 0.999 | 1.000000000000 | 0 | True |
| `text-multilingual` | GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。 | original and explicit fp16 both clear official cosine >= 0.999 | 1.000000000000 | 0 | True |
| `text-raw-literal` | task: search result / query: What is the capi... | original and explicit fp16 both clear official cosine >= 0.999 | 1.000000000000 | 0 | True |
| `text-punctuation-whitespace` |   Leading and trailing spaces, commas, semico... | original and explicit fp16 both clear official cosine >= 0.999 | 1.000000000000 | 0 | True |
| `text-near-bucket` | A local embedding service should be predictab... | original and explicit fp16 both clear official cosine >= 0.999 | 1.000000000000 | 0 | True |
| `text-at-bucket-64` | EmbeddingGemma 2 maps text into a shared vect... | original and explicit fp16 both clear official cosine >= 0.999 | 1.000000000000 | 0 | True |

- 最小值：余弦 1.000000000000，max_abs_diff 0；全部逐值相同：True。
- 只读源前后（size/mtime/sha256）完全一致：True。

## wemm 服务实测

### 元数据与档位字段

| 运行 | ready | requested_quant | source_dtype | effective_profile / profile | weight_conversion | /props 签名 |
| --- | --- | --- | --- | --- | --- | --- |
| default_original_cold | True | `original` | `bf16-safetensors` | `ane-fp16+cpu-fp32` / `ane-fp16+cpu-fp32` | `bf16-source-to-required-ane-fp16-no-lower-bit-requant` | `efe0c60bcebf5293c8da80e1d5f29b4a52580ea275249fb5753f70d3bf22b60e` |
| explicit_original_warm | True | `original` | `bf16-safetensors` | `ane-fp16+cpu-fp32` / `ane-fp16+cpu-fp32` | `bf16-source-to-required-ane-fp16-no-lower-bit-requant` | `efe0c60bcebf5293c8da80e1d5f29b4a52580ea275249fb5753f70d3bf22b60e` |
| fp16_cold | True | `fp16` | `bf16-safetensors` | `ane-fp16+cpu-fp32` / `ane-fp16+cpu-fp32` | `bf16-source-to-required-ane-fp16-no-lower-bit-requant` | `5f752279841453cf37f43f6e929138643015a6ad61b0925218cdda240261790d` |
| fp16_warm | True | `fp16` | `bf16-safetensors` | `ane-fp16+cpu-fp32` / `ane-fp16+cpu-fp32` | `bf16-source-to-required-ane-fp16-no-lower-bit-requant` | `5f752279841453cf37f43f6e929138643015a6ad61b0925218cdda240261790d` |

- 字段在 /props、/v1/models、/v1/embeddings 全部一致：True。
- original 签名 `efe0c60bcebf5293c8da80e1d5f29b4a52580ea275249fb5753f70d3bf22b60e`，fp16 签名 `5f752279841453cf37f43f6e929138643015a6ad61b0925218cdda240261790d`；不同：True；每维签名全部不同：True。
- original preimage：`GhostAneEmbed|index-signature-v1|model=wemm-embedding-omni-0.9b|dimensions=1024|normalization=bf16_prefix|weight_source_sha256=047f7b43bf7face5fafb4e1843cf5cebea9424c4f7e2e2f3767afc51831b4557|profile=ane-fp16+cpu-fp32|compute_units=privateANE+CPU`
- fp16 preimage：`GhostAneEmbed|index-signature-v1|model=wemm-embedding-omni-0.9b|dimensions=1024|normalization=bf16_prefix|weight_source_sha256=047f7b43bf7face5fafb4e1843cf5cebea9424c4f7e2e2f3767afc51831b4557|profile=ane-fp16+cpu-fp32|compute_units=privateANE+CPU|requested_quant=fp16`（等于 original + |requested_quant=fp16：True）。

### 官方参考向量对比（输入 / 预期 / 实际）

| 运行 | 用例 | 输入摘要 | 预期 | 维度 | 有限 | L2 范数 | 官方余弦 ≥ 门限 | max_abs_diff | 结果 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| default_original_cold | `text-en-basic` | hello world | 余弦 ≥ 0.999 | 1024 | True | 0.999968836 | 0.999880200351 ≥ 0.999 | 0.00195312495 | PASS |
| default_original_cold | `text-zh-basic` | 微信多模态嵌入模型 | 余弦 ≥ 0.999 | 1024 | True | 1.000102553 | 0.999906088653 ≥ 0.999 | 0.00158691408 | PASS |
| default_original_cold | `text-mixed-short` | GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。 | 余弦 ≥ 0.999 | 1024 | True | 1.000040831 | 0.999889235511 ≥ 0.999 | 0.0017089844 | PASS |
| explicit_original_warm | `text-en-basic` | hello world | 余弦 ≥ 0.999 | 1024 | True | 0.999968836 | 0.999880200351 ≥ 0.999 | 0.00195312495 | PASS |
| explicit_original_warm | `text-zh-basic` | 微信多模态嵌入模型 | 余弦 ≥ 0.999 | 1024 | True | 1.000102553 | 0.999906088653 ≥ 0.999 | 0.00158691408 | PASS |
| explicit_original_warm | `text-mixed-short` | GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。 | 余弦 ≥ 0.999 | 1024 | True | 1.000040831 | 0.999889235511 ≥ 0.999 | 0.0017089844 | PASS |
| fp16_cold | `text-en-basic` | hello world | 余弦 ≥ 0.999 | 1024 | True | 0.999968836 | 0.999880200351 ≥ 0.999 | 0.00195312495 | PASS |
| fp16_cold | `text-zh-basic` | 微信多模态嵌入模型 | 余弦 ≥ 0.999 | 1024 | True | 1.000102553 | 0.999906088653 ≥ 0.999 | 0.00158691408 | PASS |
| fp16_cold | `text-mixed-short` | GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。 | 余弦 ≥ 0.999 | 1024 | True | 1.000040831 | 0.999889235511 ≥ 0.999 | 0.0017089844 | PASS |
| fp16_warm | `text-en-basic` | hello world | 余弦 ≥ 0.999 | 1024 | True | 0.999968836 | 0.999880200351 ≥ 0.999 | 0.00195312495 | PASS |
| fp16_warm | `text-zh-basic` | 微信多模态嵌入模型 | 余弦 ≥ 0.999 | 1024 | True | 1.000102553 | 0.999906088653 ≥ 0.999 | 0.00158691408 | PASS |
| fp16_warm | `text-mixed-short` | GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。 | 余弦 ≥ 0.999 | 1024 | True | 1.000040831 | 0.999889235511 ≥ 0.999 | 0.0017089844 | PASS |

### 缓存键、入口隔离与切换恢复

| 运行 | 决策/命中 | 缓存键 | requested_quant | 实际 profile | 编译/准备调用 |
| --- | --- | --- | --- | --- | --- |
| default_original_cold | cache_hit=false / miss_prepared | `99ab552ea6a0f3ba45c39ff398c2f542e534c666be3913364b647da2a6461c03` | `original` | `ane-fp16+cpu-fp32` | see cache status |
| explicit_original_warm | cache_hit=true / hit | `99ab552ea6a0f3ba45c39ff398c2f542e534c666be3913364b647da2a6461c03` | `original` | `ane-fp16+cpu-fp32` | see cache status |
| fp16_cold | cache_hit=false / miss_prepared | `51ddf56dacee1c7ba046f45d921d576e80588e03e34619f1a69ea5e43e9e3f36` | `fp16` | `ane-fp16+cpu-fp32` | see cache status |
| fp16_warm | cache_hit=true / hit | `51ddf56dacee1c7ba046f45d921d576e80588e03e34619f1a69ea5e43e9e3f36` | `fp16` | `ane-fp16+cpu-fp32` | see cache status |

- original 缓存键：`99ab552ea6a0f3ba45c39ff398c2f542e534c666be3913364b647da2a6461c03`；fp16 缓存键：`51ddf56dacee1c7ba046f45d921d576e80588e03e34619f1a69ea5e43e9e3f36`；二者不同：True。
- 跨档位篡改：输入 replace original manifest requested_quant=original with requested_quant=fp16；预期：cross-mode manifest is rejected, never reused as original; rebuilt and restored to original；实际：ready=True，恢复 original 清单=True，日志：`ghost-ane-embed: wemm ANE trunk prepared: layers=24 (gdn=18 full_attention=6) kernels=96 profile=ane-fp16+cpu-fp32 bucket=64 output_dim=1024 tokenizer_load_ms=234.1 weight_prepare_ms=1597.6 ane_compile_ms=14934.8 ane_load_ms=519.7 total_prepare_ms=18855.4 peak_rss_mb=1366.0 cache_hit=false cache_enabled=1 cache_status=miss_prepared cache_key=99ab552ea6a0f3ba45c39ff398c2f542e534c666be3913364b647da2a6461c03 cache_lookup_ms=0.6 weights_hash_ms=1166.5 cache_read_ms=0.0 cache_write_ms=374.0 source_weights_sha256=31da1f3998c44fb90a5bcd4ae3be6c99ccfbaa96f36fb33f928cc52b91d93e34`。

### original vs 显式 fp16 实测输出

| 用例 | 输入摘要 | 预期 | 余弦(original, fp16) | max_abs_diff | 逐值相同 |
| --- | --- | --- | --- | --- | --- |
| `text-en-basic` | hello world | original and explicit fp16 both clear official cosine >= 0.999 | 1.000000000000 | 0 | True |
| `text-zh-basic` | 微信多模态嵌入模型 | original and explicit fp16 both clear official cosine >= 0.999 | 1.000000000000 | 0 | True |
| `text-mixed-short` | GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。 | original and explicit fp16 both clear official cosine >= 0.999 | 1.000000000000 | 0 | True |

- 最小值：余弦 1.000000000000，max_abs_diff 0；全部逐值相同：True。
- 只读源前后（size/mtime/sha256）完全一致：True。

## 结论与边界

- original 默认不主动二次量化：Gemma 直接直通源 fp16 ML Program（外部 bf16 嵌入表原始 BF16→FP16 最大绝对误差约 2.98e-8、溢出 0；按图输入路径 ×√512 后转 fp16 的常规舍入最大绝对误差约 3.6e-3、RMS 约 2.1e-4，溢出 0，全部有限且官方余弦 ≥ 0.999）；WeMM 只做私有 ANE kernel 必需的 BF16→FP16 编码（主干最大绝对误差约 2.98e-8、RMS 约 4.2e-10，溢出 0），不引入更低比特量化。
- 两条正式服务路径均可在 /props、/v1/models 与 /v1/embeddings 查询 requested_quant、source_dtype、effective_profile/profile、weight_conversion；original 与 fp16 的缓存键、清单、索引文件与 IndexSignature 均独立，跨档位误标清单会被拒绝并重建。
- 本单未实现 auto、w8a16、w8a8、w4a16 选择/量化；这属于后续档位工单。T28 证据只覆盖已落地的 EmbeddingGemma 2 Core ML 与 WeMM-Embedding-Omni-0.9B 文本服务。
- 机器可读证据：`docs/evidence/t28-original-fp16.json`；完整 HTTP 响应：`docs/evidence/t28-original-fp16.responses.json`；--help 原文：`docs/evidence/t28-original-fp16.help.txt`。

