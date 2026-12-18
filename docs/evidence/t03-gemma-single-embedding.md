# T03 Gemma 单条文本向量证据（真实 Core ML / ANE 服务）

- 工单：GhostAneEmbed #3 [T03] Gemma 单条文本向量（父项 Home Repo #13）
- 分支 / 派单基准：`issue/3-t03-gemma-single-embed` / `8469d8648b3a2356d1a714b3c93a462740a06cd1fe5d8e919b979c6f9374181d`
- 采集时间：2026-12-18T15:02:51.921039+00:00
- 主机：arm64 / 27.2.1 (build 26B131) / binary sha256 `673af5e8e0db78fc65590b0e5420f5935c141884f4710e74b423c131002e84d4`
- 原生 C++20 / Objective-C++ Core ML 引擎进程；运行时零 Python 依赖（Python 仅用于外部官方参考采集与本证据脚本）

## 输入版本与配置

- 官方参考模型：`google/embeddinggemma-2` @ `f9972ac22e696a105c482202646979e33e4b5a1e`
- 参考向量文件：`tools/gemma_embedding_reference/references/google-embeddinggemma-2/cases.json` sha256 `90775a092247503c9934110903d00e376bd512ac3347bbe23fcff9443c71a3b1`（9 条正例）
- 参考采集：official-pytorch-fp32-cpu（torch 2.14.1 / transformers 5.22.2，FP32 compute over the official BF16 checkpoint weights）
- 兼容 Core ML 包：`junmo-k/embeddinggemma-2-ane` @ `97558c0a567bd56e04f1a9945d69a16e1628587b`，`EmbeddingGemma2Text.mlpackage`（fp16 ML Program (compute_precision FLOAT16), minimum macOS 15，compute_units `cpuAndNeuralEngine (the package is tuned and verified for the ANE only)`）
- 外置词表/权重：`embeddings.bf16`（262144 × 512 BF16，row → fp32 × √512 → fp16）、`tokenizer.json`（vocab 262144，merges 514906，added 24）

| 输入 | SHA-256 |
| --- | --- |
| `official/model.safetensors` | `197a32965d4b1105faf060417baa899e193fb73cd401f42ec9295234d5553d79` |
| `official/tokenizer.json` | `4d777ef5bdc1aa36227abdfb77c3e49e7b9c892d16e1b6bda41c393504828be4` |
| `official/config.json` | `b8f1e9931b57fbc054acdb445c41765d55b0074c58d145fa82839941ad1b5bb3` |
| `official/tokenizer_config.json` | `17bd5d6e9364ca49a534e1502076593317c298d4a663623091ed45388f004874` |
| `official/modules.json` | `3d02572a0455b832de67fb8e63a54981bc7e8b46e337c95e917bd8122a533bfd` |
| `official/1_Pooling/config.json` | `8759bdf7c77efc7df7723f64856a593c8943b71ee38baf2a88771fbaf78438f9` |
| `official/2_Normalize/config.json` | `cdb09dfca347a56aa2d691744e38d5ad3c7cbc2834e7181272b9a15328b82524` |
| `package/EmbeddingGemma2Text.mlpackage/Manifest.json` | `d1e7de8b974456250e398a86cdb62b9c2bfc6fd41bc63da63c311a3a386d1dc3` |
| `package/EmbeddingGemma2Text.mlpackage/Data/com.apple.CoreML/model.mlmodel` | `2f6f3333c9c6e6ac6d5fc15c7c8cb0c866c463cf34ad75b1cf0fd44355d6d430` |
| `package/EmbeddingGemma2Text.mlpackage/Data/com.apple.CoreML/weights/weight.bin` | `44cdb8da93ec8c128e4a00972179a9551773a3c14b7db06374fa79deca01583d` |
| `package/embeddings.bf16` | `56ebbdbfd706c827f3fae1d97aa39135c7ddc0f1e6d9b12f8565f84bbfbda877` |
| `package/tokenizer.json` | `4d777ef5bdc1aa36227abdfb77c3e49e7b9c892d16e1b6bda41c393504828be4` |

## 实际档位、设备与 ANE 观测

- 服务模型：`embeddinggemma-2`，单进程单模型；功能 `embed_64`，短桶 64 tokens（bos + body + eos）。
- 执行档位：fp16 ML Program（compute_precision FLOAT16），`MLComputeUnitsCPUAndNeuralEngine`；输出为图内均值池化 + 投影 + L2 归一化的 768 维 float32 向量（不二次量化、不改写原生池化）。
- 编译缓存：`/Volumes/外挂/cache/ghostane-t03-cache/coreml/eb88eea034dbf1616403cbb071a2e882f96488b103a6aab06ce4adddd77784cb/EmbeddingGemma2Text.mlmodelc`（源目录只读；按 Manifest/model/weights/OS 指纹复用）。
- Core ML compute plan 预检（实际服务启动日志）：`ghost-ane-embed: compute plan: function=embed_64 ops=7551; neural_engine ops=4321 weight=1.000000; unassigned ops=3230 weight=0.000000`
- 运行期设备观测（真实服务进程存活且完成推理时 `ioreg -l -w0 -r -c H1xANELoadBalancer`）：进程存活并完成 50 次真实推理请求，ioreg 观察到 `pid 87364, ghost-ane-embed` 对应的 `H1xANELoadBalancerDirectPathClient`
- 硬件节点（`ioreg -l -w0 -r -c H11ANEIn`）：ANE cores=16，architecture=h17，firmware loaded=Yes。
- 完整硬件节点快照：`/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t03-gemma-single-embed/docs/evidence/t03-gemma-single-embedding.ane-ioreg-H11ANEIn.txt`；ANEDriverRoot 客户端快照：`/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t03-gemma-single-embed/docs/evidence/t03-gemma-single-embedding.ane-ioreg-during.txt`。
- 说明：compute plan 仅作预检；通过条件同时要求真实服务进程在完成推理时被 IOKit 记录为 `H1xANELoadBalancerDirectPathClient` 客户端，并与官方参考余弦达标。

## 正例：raw 文本 → 768 维向量（逐项输入 / 预期 / 实际）

| case | 输入（raw，未加任务前缀） | 预期 token 数 | 实际 usage prompt/total | 预期余弦门限 | 实际余弦 | max_abs_diff | L2 范数 | 有限值 | 结果 |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | --- | --- |
| text-en-short | `hello world` | 4 | 4/4 | 0.999 | 0.999995605 | 0.000342187 | 0.999913155 | True | PASS |
| text-en-sentence | `The quick brown fox jumps over the lazy dog.` | 12 | 12/12 | 0.999 | 0.999984094 | 0.000647062 | 0.999730765 | True | PASS |
| text-zh-basic | `北京今天的天气怎么样？` | 8 | 8/8 | 0.999 | 0.999997236 | 0.000306755 | 0.999817618 | True | PASS |
| text-code | `def add(a, b):\n    return a + b\n` | 16 | 16/16 | 0.999 | 0.999991985 | 0.000546685 | 1.000344160 | True | PASS |
| text-multilingual | `GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。` | 22 | 22/22 | 0.999 | 0.999993890 | 0.000462830 | 1.000140116 | True | PASS |
| text-raw-literal | `task: search result \| query: What is the capital of France?` | 16 | 16/16 | 0.999 | 0.999997157 | 0.000269681 | 0.999975922 | True | PASS |
| text-punctuation-whitespace | `  Leading and trailing spaces, commas, semicolons; tabs	ok!  ` | 18 | 18/18 | 0.999 | 0.999994433 | 0.000368804 | 0.999617032 | True | PASS |
| text-near-bucket | `A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable.` | 53 | 53/53 | 0.999 | 0.999995499 | 0.000390939 | 0.999905649 | True | PASS |
| text-at-bucket-64 | `EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds` | 64 | 64/64 | 0.999 | 0.999995401 | 0.000366091 | 0.999658759 | True | PASS |

响应字段核对：每条实际响应均为 HTTP 200，`object=list`、`model=embeddinggemma-2`（未传 model 时）、`data` 恰 1 项、`data[0].index=0`、`data[0].object=embedding`、`embedding` 768 维有限值且未附加非标准 `encoding_format` 字段；`usage.prompt_tokens == usage.total_tokens == 实际分词数`（`/tokenize` 实际 token id 逐项等于官方参考 `token_ids`）。

### 请求开关：model 与 encoding_format=float

- 请求：`{"input": "hello world", "model": "my-embedding-index", "encoding_format": "float"}`
- 预期：HTTP 200，`model=my-embedding-index` 回显（llama-server 语义），`encoding_format=float`，向量与默认响应一致。
- 实际：HTTP 200，model=`my-embedding-index`，`data[0].index=0`，embedding 与该 case 默认响应逐值相等=True；结果 PASS。

### CLI 兼容开关（--embedding / --embeddings / 省略）

| 启动开关 | 加载期 /health | 就绪 /health | POST /v1/embeddings | 与省略模式向量逐值相等 | 退出码 | 结果 |
| --- | --- | --- | --- | --- | ---: | --- |
| `--embedding` | 503 {"status":"loading"} | 200 {"status":"ok"} | HTTP 200 usage={"prompt_tokens": 4, "total_tokens": 4} | True | 0 | PASS |
| `--embeddings` | 503 {"status":"loading"} | 200 {"status":"ok"} | HTTP 200 usage={"prompt_tokens": 4, "total_tokens": 4} | True | 0 | PASS |

## 加载期间 503 与就绪 200

- 实际服务启动（省略开关）在加载期间 `/health` 共采样到 503 `{"status":"loading"}` 646 次；首次健康响应为 HTTP 503 `{"status":"loading"}`。
- 加载期间向 `/v1/embeddings` 发真实请求：预期 HTTP 503 且说明加载中；实际 HTTP 503 `{"error":"model is loading"}`。
- 就绪后 `/health`：HTTP 200 `{"status":"ok"}`（从进程启动到首次 200 实测 8116.1 ms）。

## 拒绝、超长输入与恢复（真实服务）

| 用例 | 请求摘要 | 预期 | 实际 | 结果 |
| --- | --- | --- | --- | --- |
| encoding_format-base64 | `{"input": "hi", "encoding_format": "base64"}` | HTTP 400; only float encoding supported | HTTP 400 `{"error":"encoding_format 'base64' is not supported; only 'float' is supported"}` | PASS |
| batch-input-array | `{"input": ["a", "b"]}` | HTTP 400; batch input not implemented in T03 | HTTP 400 `{"error":"'input' must be a single string; batch input arrays are rejected in this build"}` | PASS |
| missing-input | `{"model": "x"}` | HTTP 400; input required | HTTP 400 `{"error":"'input' is required and must be a string"}` | PASS |
| dimensions-mrl | `{"input": "hi", "dimensions": 256}` | HTTP 400; dimensions/MRL not implemented in T03 | HTTP 400 `{"error":"'dimensions' is not supported in this build (MRL truncation is not implemented)"}` | PASS |
| unknown-field | `{"input": "hi", "nope": 1}` | HTTP 400; unknown field rejected | HTTP 400 `{"error":"unknown field 'nope'"}` | PASS |
| non-raw-input-type | `{"input": "hi", "input_type": "query"}` | HTTP 400; only raw input_type supported | HTTP 400 `{"error":"'input_type' 'query' is not supported in this build; only 'raw' is supported (task prefixes are not implemented)"}` | PASS |
| messages-field | `{"messages": [{"role": "user", "content": "hi"}]}` | HTTP 400; messages unsupported in T03 | HTTP 400 `{"error":"'messages' is not supported in this build (use a single raw text input)"}` | PASS |
| overflow-77-tokens | `{"input": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa...` | HTTP 400; no silent truncation; real token count 77 > 64 | HTTP 400 `{"error":"input is too long: 77 tokens exceeds the 64-token short bucket supported by this build"}` | PASS |

- 拒绝后恢复：再次发送正例 `text-en-short`，预期 HTTP 200 且向量与基线逐值相等；实际 HTTP 200，逐值相等=True；结果 PASS。
- 超长输入（官方 tokenizer 得 77 tokens > 64）返回 HTTP 400 并报告真实 token 数与 64 桶上限，未静默截断。

## 汇总

- 正例：9/9 PASS；最小余弦 0.999984094（门限 0.999）；最大 L2 范数误差 0.000382968；全部有限值=True；usage/字段全部匹配=True；分词 ids 全部匹配=True。
- 拒绝用例：8/8 PASS；CLI 开关：PASS；恢复：PASS。
- 服务 SIGTERM 退出码：omitted=0，--embedding=0，--embeddings=0。
- 总结果：PASS。

## 边界

本证据仅覆盖 T03：兼容 EmbeddingGemma 2 Core ML 包的单个 64-token 短桶、单条 raw 文本。批量（T08）、MRL/512·256·128 维（T06）、更长桶 128–8192（T07）、媒体塔、自建转换（T13a）不在本单范围；服务对相应请求显式 400 拒绝（如 dimensions、batch input、非 raw input_type、超过 64 tokens）。
