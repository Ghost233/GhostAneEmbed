# T06 维度与索引签名证据（真实 Core ML / ANE 服务）

- 工单：GhostAneEmbed #7 [T06] 维度与索引签名（父项 Home Repo #13；用户故事 16、18）
- 分支 / 派单基准：`issue/7-t06-dimensions-signature` / `97853b6c893211c0920773f803d95b79354c8339b4e8e8d52c9e93c7b68b0ea0`
- 采集时间：2026-12-18T16:16:57.541385+00:00
- 主机：arm64 / 27.2.1 (build 26B131) / binary sha256 `910a50f0cd467be98a4ce9883f9e870017cd6ea736453c478a98c8bcfce72fb2`
- 原生 C++20 / Objective-C++ Core ML 引擎进程；运行时零 Python 依赖（Python 仅用于外部官方参考采集与本证据脚本）

## 输入版本、配置与实际档位

- 官方参考模型：`google/embeddinggemma-2` @ `f9972ac22e696a105c482202646979e33e4b5a1e`
- T03 全维参考：`cases.json` sha256 `90775a092247503c9934110903d00e376bd512ac3347bbe23fcff9443c71a3b1`
- T06 MRL 官方参考：`mrl_cases.json` sha256 `2a40805926f2d40b052bc58cbca00f7eed7ff523295b491046f51c212b36b5a9`（外部 PyTorch FP32，9 cases × 4 维，768 维与 T03 cases.json 最大绝对差 0.0）
- 参考环境：official-pytorch-fp32-cpu（torch 2.14.1 / transformers 5.22.2，FP32 compute over the official BF16 checkpoint weights）
- 模型：embeddinggemma-2；文本模态，短桶 64 tokens（embed_64），默认输出 768 维，MRL 可选 [128, 256, 512, 768]，归一化 l2。
- 实际档位：fp16 ML Program（compute_precision FLOAT16），MLComputeUnitsCPUAndNeuralEngine；输出 float32 向量由宿主按官方 MRL 规则截断前 d 维并在 FP64 精度下重新 L2 归一化。
- 只读权重源指纹（SHA-256，覆盖 5 个只读源文件）：`e8a4b78fdd9c3a6785e8a461477e59228fce48af8d72a9b7d6ba8053bb1baee8`

| 只读源文件 | 实际 SHA-256 | 预期 SHA-256 | 结果 |
| --- | --- | --- | --- |
| `EmbeddingGemma2Text.mlpackage/Data/com.apple.CoreML/model.mlmodel` | `2f6f3333c9c6e6ac6d5fc15c7c8cb0c866c463cf34ad75b1cf0fd44355d6d430` | `2f6f3333c9c6e6ac6d5fc15c7c8cb0c866c463cf34ad75b1cf0fd44355d6d430` | PASS |
| `EmbeddingGemma2Text.mlpackage/Data/com.apple.CoreML/weights/weight.bin` | `44cdb8da93ec8c128e4a00972179a9551773a3c14b7db06374fa79deca01583d` | `44cdb8da93ec8c128e4a00972179a9551773a3c14b7db06374fa79deca01583d` | PASS |
| `EmbeddingGemma2Text.mlpackage/Manifest.json` | `d1e7de8b974456250e398a86cdb62b9c2bfc6fd41bc63da63c311a3a386d1dc3` | `d1e7de8b974456250e398a86cdb62b9c2bfc6fd41bc63da63c311a3a386d1dc3` | PASS |
| `embeddings.bf16` | `56ebbdbfd706c827f3fae1d97aa39135c7ddc0f1e6d9b12f8565f84bbfbda877` | `56ebbdbfd706c827f3fae1d97aa39135c7ddc0f1e6d9b12f8565f84bbfbda877` | PASS |
| `tokenizer.json` | `4d777ef5bdc1aa36227abdfb77c3e49e7b9c892d16e1b6bda41c393504828be4` | `4d777ef5bdc1aa36227abdfb77c3e49e7b9c892d16e1b6bda41c393504828be4` | PASS |

- 源目录只读哈希在服务与变体测试后复核保持不变：True
- 首次就绪启动耗时（缓存编译选择）：7236.5 ms；加载期 /health 503 loading 采样 1098 次。
- 启动日志：`ghost-ane-embed: embedding model loaded: model=embeddinggemma-2 function=embed_64 bucket=64 tokens package=/Volumes/外挂/cache/gemma-coreml/junmo-k-embeddinggemma-2-ane/EmbeddingGemma2Text.mlpackage tokenizer=tokenizer.json (vocab=262144, merges=514906, added=24)`
- 缓存：`ghost-ane-embed: compiled Core ML model cache: /Volumes/外挂/cache/ghostane-t06-cache/coreml/eb88eea034dbf1616403cbb071a2e882f96488b103a6aab06ce4adddd77784cb/EmbeddingGemma2Text.mlmodelc`
- Core ML compute plan 预检：`ghost-ane-embed: compute plan: function=embed_64 ops=7551; neural_engine ops=4321 weight=1.000000; unassigned ops=3230 weight=0.000000`
- 就绪日志：`ghost-ane-embed: embedding engine ready: model=embeddinggemma-2 compute_units=cpuAndNeuralEngine profile=fp16 bucket=64 tokens (/health 200 ok)`
- 运行期 ANE 观测（ioreg H1xANELoadBalancer）：进程存活并完成 20 次真实 MRL 推理请求，ioreg 观察到 pid 61721, ghost-ane-embed 对应的 H1xANELoadBalancerDirectPathClient
- 硬件节点（ioreg H11ANEIn）：ANE cores=16，architecture=h17，FirmwareLoaded=Yes。

## 索引签名口径

- 权重源聚合：`SHA256(GhostAneEmbed|weight-source-v1| + 按相对路径排序的 label=sha256 以 | 连接)` = `e8a4b78fdd9c3a6785e8a461477e59228fce48af8d72a9b7d6ba8053bb1baee8`。
- 单维度签名：`SHA256(GhostAneEmbed|index-signature-v1|model=embeddinggemma-2|dimensions=d|normalization=l2|weight_source_sha256=...|profile=fp16|compute_units=cpuAndNeuralEngine)`。
- 768 维签名 preimage 由 `/props` 直接给出：`GhostAneEmbed|index-signature-v1|model=embeddinggemma-2|dimensions=768|normalization=l2|weight_source_sha256=e8a4b78fdd9c3a6785e8a461477e59228fce48af8d72a9b7d6ba8053bb1baee8|profile=fp16|compute_units=cpuAndNeuralEngine`。

| 维度 | 预期 index_signature（独立 hashlib） | /props 实际 | /v1/models 实际 | POST /v1/embeddings 响应实际 | 结果 |
| ---: | --- | --- | --- | --- | --- |
| 128 | `93a595e10a0ba34e6344c224b94ba49ba4147af820e54d54bee076ebbc04c283` | `93a595e10a0ba34e6344c224b94ba49ba4147af820e54d54bee076ebbc04c283` | `93a595e10a0ba34e6344c224b94ba49ba4147af820e54d54bee076ebbc04c283` | `93a595e10a0ba34e6344c224b94ba49ba4147af820e54d54bee076ebbc04c283` | PASS |
| 256 | `0f3ccfc4796c80d2cd9bdebb68a8f8d3c1ae8d24ae4d9fa8fa1105c45bcd39fc` | `0f3ccfc4796c80d2cd9bdebb68a8f8d3c1ae8d24ae4d9fa8fa1105c45bcd39fc` | `0f3ccfc4796c80d2cd9bdebb68a8f8d3c1ae8d24ae4d9fa8fa1105c45bcd39fc` | `0f3ccfc4796c80d2cd9bdebb68a8f8d3c1ae8d24ae4d9fa8fa1105c45bcd39fc` | PASS |
| 512 | `d9e55ece003da4ef35c77ea73645245ded04516d8b77d048898743cf1ba88859` | `d9e55ece003da4ef35c77ea73645245ded04516d8b77d048898743cf1ba88859` | `d9e55ece003da4ef35c77ea73645245ded04516d8b77d048898743cf1ba88859` | `d9e55ece003da4ef35c77ea73645245ded04516d8b77d048898743cf1ba88859` | PASS |
| 768 | `0eef29abb723974fdad0778fd1c15932f79d6047deff01edc7b6fffefb0ac403` | `0eef29abb723974fdad0778fd1c15932f79d6047deff01edc7b6fffefb0ac403` | `0eef29abb723974fdad0778fd1c15932f79d6047deff01edc7b6fffefb0ac403` | `0eef29abb723974fdad0778fd1c15932f79d6047deff01edc7b6fffefb0ac403` | PASS |

## 就绪门控与模型能力（逐项输入 / 预期 / 实际）

| 项 | 请求 | 预期 | 实际 HTTP / status / ready | 结果 |
| --- | --- | --- | --- | --- |
| unloaded.GET /health | `GET /health` | HTTP 503 status not_loaded | HTTP 503 `{"status":"not_loaded"}` | PASS |
| unloaded.GET /props | `GET /props` | HTTP 503 status not_loaded ready=false and no index_signature | HTTP 503 `{"status":"not_loaded","ready":false,"error":"embedding model not loaded: start the service with -m <model-directory>"}` | PASS |
| unloaded.GET /v1/models | `GET /v1/models` | HTTP 503 status not_loaded ready=false and no index_signature | HTTP 503 `{"status":"not_loaded","ready":false,"error":"embedding model not loaded: start the service with -m <model-directory>"}` | PASS |
| unloaded.POST /v1/embeddings | `POST /v1/embeddings body={"input": "hello world", "dimensions": 128}` | HTTP 503; inference not available before a model is loaded | HTTP 503 `{"error":"model not loaded: start the service with -m <model-directory>"}` | PASS |
| loading.GET /props | `GET /props` | HTTP 503 status loading ready=false ("status":"loading") | HTTP 503 `{"status":"loading","ready":false,"error":"model is loading"}` | PASS |
| loading.GET /v1/models | `GET /v1/models` | HTTP 503 status loading ready=false ("status":"loading") | HTTP 503 `{"status":"loading","ready":false,"error":"model is loading"}` | PASS |
| loading.POST /v1/embeddings | `POST /v1/embeddings body={"input": "hello world", "dimensions": 128}` | HTTP 503 status loading ready=false (model is loading) | HTTP 503 `{"error":"model is loading"}` | PASS |

### GET /props 字段核对（就绪 200）

| 字段 | 预期 | 实际 | 结果 |
| --- | --- | --- | --- |
| `object` | `model` | `"model"` | PASS |
| `id` | `embeddinggemma-2` | `"embeddinggemma-2"` | PASS |
| `model` | `embeddinggemma-2` | `"embeddinggemma-2"` | PASS |
| `owned_by` | `ghostane` | `"ghostane"` | PASS |
| `context_length` | `64` | `64` | PASS |
| `modalities` | `['text']` | `["text"]` | PASS |
| `output_dimensions` | `768` | `768` | PASS |
| `mrl_dimensions` | `[128, 256, 512, 768]` | `[128, 256, 512, 768]` | PASS |
| `normalization` | `l2` | `"l2"` | PASS |
| `profile` | `fp16` | `"fp16"` | PASS |
| `compute_units` | `cpuAndNeuralEngine` | `"cpuAndNeuralEngine"` | PASS |
| `function` | `embed_64` | `"embed_64"` | PASS |
| `bucket_tokens` | `64` | `64` | PASS |
| `weight_source_sha256` | `e8a4b78fdd9c3a6785e8a461477e59228fce48af8d72a9b7d6ba8053bb1baee8` | `"e8a4b78fdd9c3a6785e8a461477e59228fce48af8d72a9b7d6ba8053bb1baee8"` | PASS |
| `weight_source_files` | `{'EmbeddingGemma2Text.mlpackage/Data/com.apple.CoreML/model.mlmodel': '2f6f3333c9c6e6ac6d5fc15c7c8cb0c866c463cf34ad75b1cf0fd44355d6d430', 'EmbeddingGemma2Text.mlpackage/Data/com.ap` | `{"EmbeddingGemma2Text.mlpackage/Data/com.apple.CoreML/model.mlmodel": "2f6f3333c9c6e6ac6d5fc15c7c8cb0c866c463cf34ad75b1cf0fd44355d6d430", "EmbeddingGemma2Text.mlpackage/Data/com...` | PASS |
| `index_signature_algorithm` | `sha256` | `"sha256"` | PASS |
| `index_signature_scheme` | `GhostAneEmbed|index-signature-v1` | `"GhostAneEmbed|index-signature-v1"` | PASS |
| `index_signature` | `0eef29abb723974fdad0778fd1c15932f79d6047deff01edc7b6fffefb0ac403` | `"0eef29abb723974fdad0778fd1c15932f79d6047deff01edc7b6fffefb0ac403"` | PASS |
| `index_signature_preimage` | `GhostAneEmbed|index-signature-v1|model=embeddinggemma-2|dimensions=768|normalization=l2|weight_source_sha256=e8a4b78fdd9c3a6785e8a461477e59228fce48af8d72a9b7d6ba8053bb1baee8|profil` | `"GhostAneEmbed|index-signature-v1|model=embeddinggemma-2|dimensions=768|normalization=l2|weight_source_sha256=e8a4b78fdd9c3a6785e8a461477e59228fce48af8d72a9b7d6ba8053bb1baee8|pr...` | PASS |
| `index_signatures` | `{'128': '93a595e10a0ba34e6344c224b94ba49ba4147af820e54d54bee076ebbc04c283', '256': '0f3ccfc4796c80d2cd9bdebb68a8f8d3c1ae8d24ae4d9fa8fa1105c45bcd39fc', '512': 'd9e55ece003da4ef35c77` | `{"128": "93a595e10a0ba34e6344c224b94ba49ba4147af820e54d54bee076ebbc04c283", "256": "0f3ccfc4796c80d2cd9bdebb68a8f8d3c1ae8d24ae4d9fa8fa1105c45bcd39fc", "512": "d9e55ece003da4ef35...` | PASS |

### GET /v1/models 字段核对（就绪 200；object=list, data[0]=同一能力文档）

| 字段 | 预期 | 实际 | 结果 |
| --- | --- | --- | --- |
| `object` | `model` | `"model"` | PASS |
| `id` | `embeddinggemma-2` | `"embeddinggemma-2"` | PASS |
| `model` | `embeddinggemma-2` | `"embeddinggemma-2"` | PASS |
| `owned_by` | `ghostane` | `"ghostane"` | PASS |
| `context_length` | `64` | `64` | PASS |
| `modalities` | `['text']` | `["text"]` | PASS |
| `output_dimensions` | `768` | `768` | PASS |
| `mrl_dimensions` | `[128, 256, 512, 768]` | `[128, 256, 512, 768]` | PASS |
| `normalization` | `l2` | `"l2"` | PASS |
| `profile` | `fp16` | `"fp16"` | PASS |
| `compute_units` | `cpuAndNeuralEngine` | `"cpuAndNeuralEngine"` | PASS |
| `function` | `embed_64` | `"embed_64"` | PASS |
| `bucket_tokens` | `64` | `64` | PASS |
| `weight_source_sha256` | `e8a4b78fdd9c3a6785e8a461477e59228fce48af8d72a9b7d6ba8053bb1baee8` | `"e8a4b78fdd9c3a6785e8a461477e59228fce48af8d72a9b7d6ba8053bb1baee8"` | PASS |
| `weight_source_files` | `{'EmbeddingGemma2Text.mlpackage/Data/com.apple.CoreML/model.mlmodel': '2f6f3333c9c6e6ac6d5fc15c7c8cb0c866c463cf34ad75b1cf0fd44355d6d430', 'EmbeddingGemma2Text.mlpackage/Data/com.ap` | `{"EmbeddingGemma2Text.mlpackage/Data/com.apple.CoreML/model.mlmodel": "2f6f3333c9c6e6ac6d5fc15c7c8cb0c866c463cf34ad75b1cf0fd44355d6d430", "EmbeddingGemma2Text.mlpackage/Data/com...` | PASS |
| `index_signature_algorithm` | `sha256` | `"sha256"` | PASS |
| `index_signature_scheme` | `GhostAneEmbed|index-signature-v1` | `"GhostAneEmbed|index-signature-v1"` | PASS |
| `index_signature` | `0eef29abb723974fdad0778fd1c15932f79d6047deff01edc7b6fffefb0ac403` | `"0eef29abb723974fdad0778fd1c15932f79d6047deff01edc7b6fffefb0ac403"` | PASS |
| `index_signature_preimage` | `GhostAneEmbed|index-signature-v1|model=embeddinggemma-2|dimensions=768|normalization=l2|weight_source_sha256=e8a4b78fdd9c3a6785e8a461477e59228fce48af8d72a9b7d6ba8053bb1baee8|profil` | `"GhostAneEmbed|index-signature-v1|model=embeddinggemma-2|dimensions=768|normalization=l2|weight_source_sha256=e8a4b78fdd9c3a6785e8a461477e59228fce48af8d72a9b7d6ba8053bb1baee8|pr...` | PASS |
| `index_signatures` | `{'128': '93a595e10a0ba34e6344c224b94ba49ba4147af820e54d54bee076ebbc04c283', '256': '0f3ccfc4796c80d2cd9bdebb68a8f8d3c1ae8d24ae4d9fa8fa1105c45bcd39fc', '512': 'd9e55ece003da4ef35c77` | `{"128": "93a595e10a0ba34e6344c224b94ba49ba4147af820e54d54bee076ebbc04c283", "256": "0f3ccfc4796c80d2cd9bdebb68a8f8d3c1ae8d24ae4d9fa8fa1105c45bcd39fc", "512": "d9e55ece003da4ef35...` | PASS |
| `object/data` | `{'object': 'list', 'data_length': 1}` | `{"object": "list", "data_length": 1}` | PASS |

- GET /props 重复请求逐字节一致：True；GET /v1/models 重复请求逐字节一致：True。
- 重启真实服务进程后 /props 与首个进程逐字节一致：True（重启就绪耗时 7226.2 ms）。
- 非 GET 方法（POST /props）：HTTP 405 `{"error":"method not allowed: use GET /props"}`，PASS=True。

## MRL 128 / 256 / 512 / 768 对照官方 PyTorch FP32 参考（逐项输入 / 预期 / 实际）

- 门限：有限值；|L2 范数 - 1| <= 1e-5；对官方 MRL 参考 cosine >= 0.999；响应携带对应维度签名。
- 实测最小余弦：{"128": 0.9999898696744994, "256": 0.9999868311882589, "512": 0.999985529454495, "768": 0.9999840935370612}；36 项全部 PASS=True。

| case | 输入（raw） | 请求维度 | 预期维度 / 预期余弦下限 | HTTP | 实际维度 | 实际 L2 范数 | 实际余弦 | max_abs_diff | 响应签名（前 16 hex） | 有限值 | usage(prompt/total) | 结果 |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- | --- |
| text-en-short-d128 | `hello world` | 128 | 128 / >= 0.999 | 200 | 128 | 0.999999992 | 0.999997430 | 0.000576 | `93a595e10a0ba34e` | True | 4/4 | PASS |
| text-en-short-d256 | `hello world` | 256 | 256 / >= 0.999 | 200 | 256 | 1.000000009 | 0.999996614 | 0.000497 | `0f3ccfc4796c80d2` | True | 4/4 | PASS |
| text-en-short-d512 | `hello world` | 512 | 512 / >= 0.999 | 200 | 512 | 0.999999995 | 0.999995854 | 0.000397 | `d9e55ece003da4ef` | True | 4/4 | PASS |
| text-en-short-d768 | `hello world` | 768 | 768 / >= 0.999 | 200 | 768 | 0.999999995 | 0.999995605 | 0.000344 | `0eef29abb723974f` | True | 4/4 | PASS |
| text-en-sentence-d128 | `The quick brown fox jumps over the lazy dog.` | 128 | 128 / >= 0.999 | 200 | 128 | 1.000000011 | 0.999989870 | 0.001071 | `93a595e10a0ba34e` | True | 12/12 | PASS |
| text-en-sentence-d256 | `The quick brown fox jumps over the lazy dog.` | 256 | 256 / >= 0.999 | 200 | 256 | 1.000000010 | 0.999986831 | 0.000931 | `0f3ccfc4796c80d2` | True | 12/12 | PASS |
| text-en-sentence-d512 | `The quick brown fox jumps over the lazy dog.` | 512 | 512 / >= 0.999 | 200 | 512 | 1.000000002 | 0.999985529 | 0.000744 | `d9e55ece003da4ef` | True | 12/12 | PASS |
| text-en-sentence-d768 | `The quick brown fox jumps over the lazy dog.` | 768 | 768 / >= 0.999 | 200 | 768 | 1.000000000 | 0.999984094 | 0.000656 | `0eef29abb723974f` | True | 12/12 | PASS |
| text-zh-basic-d128 | `北京今天的天气怎么样？` | 128 | 128 / >= 0.999 | 200 | 128 | 0.999999987 | 0.999998494 | 0.000476 | `93a595e10a0ba34e` | True | 8/8 | PASS |
| text-zh-basic-d256 | `北京今天的天气怎么样？` | 256 | 256 / >= 0.999 | 200 | 256 | 1.000000009 | 0.999997813 | 0.000404 | `0f3ccfc4796c80d2` | True | 8/8 | PASS |
| text-zh-basic-d512 | `北京今天的天气怎么样？` | 512 | 512 / >= 0.999 | 200 | 512 | 1.000000001 | 0.999997449 | 0.000325 | `d9e55ece003da4ef` | True | 8/8 | PASS |
| text-zh-basic-d768 | `北京今天的天气怎么样？` | 768 | 768 / >= 0.999 | 200 | 768 | 0.999999997 | 0.999997236 | 0.000286 | `0eef29abb723974f` | True | 8/8 | PASS |
| text-code-d128 | `def add(a, b):
    return a + b
` | 128 | 128 / >= 0.999 | 200 | 128 | 0.999999997 | 0.999995375 | 0.000683 | `93a595e10a0ba34e` | True | 16/16 | PASS |
| text-code-d256 | `def add(a, b):
    return a + b
` | 256 | 256 / >= 0.999 | 200 | 256 | 1.000000019 | 0.999992927 | 0.000776 | `0f3ccfc4796c80d2` | True | 16/16 | PASS |
| text-code-d512 | `def add(a, b):
    return a + b
` | 512 | 512 / >= 0.999 | 200 | 512 | 0.999999993 | 0.999992033 | 0.000613 | `d9e55ece003da4ef` | True | 16/16 | PASS |
| text-code-d768 | `def add(a, b):
    return a + b
` | 768 | 768 / >= 0.999 | 200 | 768 | 1.000000001 | 0.999991985 | 0.000538 | `0eef29abb723974f` | True | 16/16 | PASS |
| text-multilingual-d128 | `GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。` | 128 | 128 / >= 0.999 | 200 | 128 | 0.999999983 | 0.999995638 | 0.000722 | `93a595e10a0ba34e` | True | 22/22 | PASS |
| text-multilingual-d256 | `GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。` | 256 | 256 / >= 0.999 | 200 | 256 | 0.999999999 | 0.999994510 | 0.000625 | `0f3ccfc4796c80d2` | True | 22/22 | PASS |
| text-multilingual-d512 | `GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。` | 512 | 512 / >= 0.999 | 200 | 512 | 1.000000001 | 0.999994091 | 0.000501 | `d9e55ece003da4ef` | True | 22/22 | PASS |
| text-multilingual-d768 | `GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。` | 768 | 768 / >= 0.999 | 200 | 768 | 1.000000005 | 0.999993890 | 0.000449 | `0eef29abb723974f` | True | 22/22 | PASS |
| text-raw-literal-d128 | `task: search result | query: What is the capital of France?` | 128 | 128 / >= 0.999 | 200 | 128 | 1.000000009 | 0.999998088 | 0.000433 | `93a595e10a0ba34e` | True | 16/16 | PASS |
| text-raw-literal-d256 | `task: search result | query: What is the capital of France?` | 256 | 256 / >= 0.999 | 200 | 256 | 1.000000007 | 0.999997465 | 0.000385 | `0f3ccfc4796c80d2` | True | 16/16 | PASS |
| text-raw-literal-d512 | `task: search result | query: What is the capital of France?` | 512 | 512 / >= 0.999 | 200 | 512 | 1.000000004 | 0.999997158 | 0.000298 | `d9e55ece003da4ef` | True | 16/16 | PASS |
| text-raw-literal-d768 | `task: search result | query: What is the capital of France?` | 768 | 768 / >= 0.999 | 200 | 768 | 0.999999998 | 0.999997157 | 0.000266 | `0eef29abb723974f` | True | 16/16 | PASS |
| text-punctuation-whitespace-d128 | `  Leading and trailing spaces, commas, semicolons; tabs	ok!  ` | 128 | 128 / >= 0.999 | 200 | 128 | 1.000000006 | 0.999997180 | 0.000581 | `93a595e10a0ba34e` | True | 18/18 | PASS |
| text-punctuation-whitespace-d256 | `  Leading and trailing spaces, commas, semicolons; tabs	ok!  ` | 256 | 256 / >= 0.999 | 200 | 256 | 1.000000007 | 0.999995628 | 0.000502 | `0f3ccfc4796c80d2` | True | 18/18 | PASS |
| text-punctuation-whitespace-d512 | `  Leading and trailing spaces, commas, semicolons; tabs	ok!  ` | 512 | 512 / >= 0.999 | 200 | 512 | 1.000000004 | 0.999994916 | 0.000403 | `d9e55ece003da4ef` | True | 18/18 | PASS |
| text-punctuation-whitespace-d768 | `  Leading and trailing spaces, commas, semicolons; tabs	ok!  ` | 768 | 768 / >= 0.999 | 200 | 768 | 1.000000000 | 0.999994433 | 0.000356 | `0eef29abb723974f` | True | 18/18 | PASS |
| text-near-bucket-d128 | `A local embedding service should be predictable. It loads one model, reports its` | 128 | 128 / >= 0.999 | 200 | 128 | 1.000000020 | 0.999997355 | 0.000667 | `93a595e10a0ba34e` | True | 53/53 | PASS |
| text-near-bucket-d256 | `A local embedding service should be predictable. It loads one model, reports its` | 256 | 256 / >= 0.999 | 200 | 256 | 0.999999998 | 0.999996260 | 0.000559 | `0f3ccfc4796c80d2` | True | 53/53 | PASS |
| text-near-bucket-d512 | `A local embedding service should be predictable. It loads one model, reports its` | 512 | 512 / >= 0.999 | 200 | 512 | 1.000000002 | 0.999995740 | 0.000447 | `d9e55ece003da4ef` | True | 53/53 | PASS |
| text-near-bucket-d768 | `A local embedding service should be predictable. It loads one model, reports its` | 768 | 768 / >= 0.999 | 200 | 768 | 1.000000003 | 0.999995499 | 0.000393 | `0eef29abb723974f` | True | 53/53 | PASS |
| text-at-bucket-64-d128 | `EmbeddingGemma 2 maps text into a shared vector space. Short requests are served` | 128 | 128 / >= 0.999 | 200 | 128 | 1.000000011 | 0.999997231 | 0.000610 | `93a595e10a0ba34e` | True | 64/64 | PASS |
| text-at-bucket-64-d256 | `EmbeddingGemma 2 maps text into a shared vector space. Short requests are served` | 256 | 256 / >= 0.999 | 200 | 256 | 1.000000009 | 0.999996398 | 0.000514 | `0f3ccfc4796c80d2` | True | 64/64 | PASS |
| text-at-bucket-64-d512 | `EmbeddingGemma 2 maps text into a shared vector space. Short requests are served` | 512 | 512 / >= 0.999 | 200 | 512 | 0.999999996 | 0.999995691 | 0.000412 | `d9e55ece003da4ef` | True | 64/64 | PASS |
| text-at-bucket-64-d768 | `EmbeddingGemma 2 maps text into a shared vector space. Short requests are served` | 768 | 768 / >= 0.999 | 200 | 768 | 1.000000000 | 0.999995401 | 0.000365 | `0eef29abb723974f` | True | 64/64 | PASS |

### 默认维度与截断关系

- 省略 dimensions：HTTP 200，响应 dimensions=768，与显式 dimensions=768 向量逐值相等=True，签名正确=True，PASS=True。
- 每个 case 的 d=128/256/512 实际向量等于实际 768 维向量前 d 维重新 L2 归一化（最大绝对差 <= 1e-5）：True（全局最大差 3.648e-08）。

## 非法维度拒绝与恢复（逐项输入 / 预期 / 实际）

| 用例 | 请求 dimensions 字面量 | 预期 | 实际 HTTP | 实际错误 | 结果 |
| --- | --- | --- | ---: | --- | --- |
| invalid-dimensions-0 | `0` | HTTP 400 JSON error mentioning dimensions; rejected before backend call | 400 | `{"error":"'dimensions' value 0 is not supported; supported dimensions are [128, 256, 512, 768]"}` | PASS |
| invalid-dimensions--1 | `-1` | HTTP 400 JSON error mentioning dimensions; rejected before backend call | 400 | `{"error":"'dimensions' value -1 is not supported; supported dimensions are [128, 256, 512, 768]"}` | PASS |
| invalid-dimensions--128 | `-128` | HTTP 400 JSON error mentioning dimensions; rejected before backend call | 400 | `{"error":"'dimensions' value -128 is not supported; supported dimensions are [128, 256, 512, 768]"}` | PASS |
| invalid-dimensions-64 | `64` | HTTP 400 JSON error mentioning dimensions; rejected before backend call | 400 | `{"error":"'dimensions' value 64 is not supported; supported dimensions are [128, 256, 512, 768]"}` | PASS |
| invalid-dimensions-127 | `127` | HTTP 400 JSON error mentioning dimensions; rejected before backend call | 400 | `{"error":"'dimensions' value 127 is not supported; supported dimensions are [128, 256, 512, 768]"}` | PASS |
| invalid-dimensions-257 | `257` | HTTP 400 JSON error mentioning dimensions; rejected before backend call | 400 | `{"error":"'dimensions' value 257 is not supported; supported dimensions are [128, 256, 512, 768]"}` | PASS |
| invalid-dimensions-384 | `384` | HTTP 400 JSON error mentioning dimensions; rejected before backend call | 400 | `{"error":"'dimensions' value 384 is not supported; supported dimensions are [128, 256, 512, 768]"}` | PASS |
| invalid-dimensions-513 | `513` | HTTP 400 JSON error mentioning dimensions; rejected before backend call | 400 | `{"error":"'dimensions' value 513 is not supported; supported dimensions are [128, 256, 512, 768]"}` | PASS |
| invalid-dimensions-1024 | `1024` | HTTP 400 JSON error mentioning dimensions; rejected before backend call | 400 | `{"error":"'dimensions' value 1024 is not supported; supported dimensions are [128, 256, 512, 768]"}` | PASS |
| invalid-dimensions-128.0 | `128.0` | HTTP 400 JSON error mentioning dimensions; rejected before backend call | 400 | `{"error":"'dimensions' must be an integer choosing one of the supported MRL dimensions"}` | PASS |
| invalid-dimensions-256.5 | `256.5` | HTTP 400 JSON error mentioning dimensions; rejected before backend call | 400 | `{"error":"'dimensions' must be an integer choosing one of the supported MRL dimensions"}` | PASS |
| invalid-dimensions-"256" | `"256"` | HTTP 400 JSON error mentioning dimensions; rejected before backend call | 400 | `{"error":"'dimensions' must be an integer choosing one of the supported MRL dimensions"}` | PASS |
| invalid-dimensions-true | `true` | HTTP 400 JSON error mentioning dimensions; rejected before backend call | 400 | `{"error":"'dimensions' must be an integer choosing one of the supported MRL dimensions"}` | PASS |
| invalid-dimensions-false | `false` | HTTP 400 JSON error mentioning dimensions; rejected before backend call | 400 | `{"error":"'dimensions' must be an integer choosing one of the supported MRL dimensions"}` | PASS |
| invalid-dimensions-null | `null` | HTTP 400 JSON error mentioning dimensions; rejected before backend call | 400 | `{"error":"'dimensions' must be an integer choosing one of the supported MRL dimensions"}` | PASS |
| invalid-dimensions-[256] | `[256]` | HTTP 400 JSON error mentioning dimensions; rejected before backend call | 400 | `{"error":"'dimensions' must be an integer choosing one of the supported MRL dimensions"}` | PASS |
| invalid-dimensions-{"value":256} | `{"value":256}` | HTTP 400 JSON error mentioning dimensions; rejected before backend call | 400 | `{"error":"'dimensions' must be an integer choosing one of the supported MRL dimensions"}` | PASS |
| invalid-dimensions-1e20 | `1e20` | HTTP 400 JSON error mentioning dimensions; rejected before backend call | 400 | `{"error":"'dimensions' must be an integer choosing one of the supported MRL dimensions"}` | PASS |
| invalid-dimensions-18446744073709551616 | `18446744073709551616` | HTTP 400 JSON error mentioning dimensions; rejected before backend call | 400 | `{"error":"'dimensions' must be an integer choosing one of the supported MRL dimensions"}` | PASS |

- 拒绝全部发生后恢复：合法 dimensions=128 返回 HTTP 200，向量与拒绝前基线逐值相等=True，签名正确=True，PASS=True。

## 源目录 / 维度变化导致签名确定性变化

- 替换源目录：在 `/tmp/ghostane-t06-home/tmp/ghostane-t06-source-we8mvo9r` 临时目录中，Core ML 包与 tokenizer 只读符号链接，复制 `embeddings.bf16` 并翻转末字节（58 → 197）；非破坏性，原始源目录未改动。
- 原始源目录指纹：`e8a4b78fdd9c3a6785e8a461477e59228fce48af8d72a9b7d6ba8053bb1baee8`；变体源目录独立重算指纹：`93d54984dcb018f40cb0336a17fee01348f8f9936fbdfa5bf9813a846a6d28c5`；实际 /props：`93d54984dcb018f40cb0336a17fee01348f8f9936fbdfa5bf9813a846a6d28c5`；指纹变化=True；5 个源文件中仅 embeddings.bf16 哈希变化=True。

| 维度 | 原始签名 | 变体预期签名（独立 hashlib） | 变体实际 /props 签名 | 与原始不同 | 与预期一致 | 结果 |
| ---: | --- | --- | --- | --- | --- | --- |
| 128 | `93a595e10a0ba34e6344c224b94ba49ba4147af820e54d54bee076ebbc04c283` | `9d304b70a04915b90674c23e1665176c2cbd0f441c9eb587a6c69ba67eb676c1` | `9d304b70a04915b90674c23e1665176c2cbd0f441c9eb587a6c69ba67eb676c1` | True | True | PASS |
| 256 | `0f3ccfc4796c80d2cd9bdebb68a8f8d3c1ae8d24ae4d9fa8fa1105c45bcd39fc` | `f7b087cd762e31cf0ef68582c92505b3f4930006b8c55511f7ee0b2d19aaf093` | `f7b087cd762e31cf0ef68582c92505b3f4930006b8c55511f7ee0b2d19aaf093` | True | True | PASS |
| 512 | `d9e55ece003da4ef35c77ea73645245ded04516d8b77d048898743cf1ba88859` | `5598f6e40485e6f63940b0522d388bf5072f0e27dc2758d4bc0a7145927f109d` | `5598f6e40485e6f63940b0522d388bf5072f0e27dc2758d4bc0a7145927f109d` | True | True | PASS |
| 768 | `0eef29abb723974fdad0778fd1c15932f79d6047deff01edc7b6fffefb0ac403` | `04751172e9d5abefcd029133aca0a40df46d39ba1add989d10aa68a9e9ff7848` | `04751172e9d5abefcd029133aca0a40df46d39ba1add989d10aa68a9e9ff7848` | True | True | PASS |

- 变体服务响应 POST /v1/embeddings dimensions=128 签名与变体 /props 一致：True。
- 时长与内存补充：首次就绪 7236.5 ms；缓存命中重启 7226.2 ms；源变体（同一缓存目录）就绪 7323.3 ms。

## 汇总

- 检查项总数：123；通过：123；失败：0。
- 未覆盖：长文本桶 128–8192（T07）、批量输入（T08）、媒体模态、WeMM 签名（T25b）不在本工单范围。
- 总体结果：PASS。
