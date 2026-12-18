# T05a Gemma 任务前缀证据（真实引擎进程 CLI / HTTP）

- 工单：GhostAneEmbed #5 [T05a] Gemma 任务前缀（父项 Home Repo #13，用户故事 15）。
- 工作分支：`issue/5-t05a-gemma-task-prefix`；基线提交：`a63e99087e376aa37f047ebf23d4d5e311b90c6b98e145854ecde43f1abe8630`。
- 采集时间：2026-12-18T20:47:57.150025+00:00；主机：arm64 / 27.2.1 (build 26B131)。
- 真实引擎二进制：`/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t05a-gemma-task-prefix/build/ghost-ane-embed`（1888816 bytes，sha256 `3d2845e11c1fc376cbe317651acac37dc5c3fd9a9ff59dcd38fc232cfc7099a9`）。
- 官方参考：`google/embeddinggemma-2` @ `f9972ac22e696a105c482202646979e33e4b5a1e`，官方 PyTorch FP32 CPU（torch 2.14.1, transformers 5.22.2）；参考文件 sha256 `bc11e207ac677883c493fb3d4e7f0cd1d2ebe49a74a31402a6f8138a12b42b08`，manifest sha256 `cf372f089c73b6b4937377452330004635480bb14948f47db6c6509653819e86`。
- 官方 prompt 配置：`config_sentence_transformers.json`（1565 bytes，sha256 `031e56a498d33c349ab489a21885bcfe25b4fcba841149dc99e1e90d4a7c28f5`），pinned 20 个 prompt key；参考门限 cosine >= 0.999。
- 模型只读源目录：`/Volumes/外挂/cache/gemma-coreml/junmo-k-embeddinggemma-2-ane`；采集前后逐文件 sha256 一致=True。
- 独立运行环境：HOME=`/tmp/ghostane-t05a-home`，CFFIXED_USER_HOME=`/tmp/ghostane-t05a-home`，TMPDIR=`/tmp/ghostane-t05a-tmp`，独立缓存副本=`/private/tmp/ghostane-t05a-cache`。

## 官方模板与路由口径

- `input_type` 省略等同 `raw`：不添加、不删除任何模板或标记，文本原样进入现有 `[<bos>] + tokenizer(effective_text) + [<eos>]` 路径。
- `input_type=query`：使用官方 config 的 `query` => `task: search result | query: `；`input_type=document`：使用官方 `document` => `title: none | text: `。
- 输入已以任一官方 query 模板（`task: <task> | query: `）或带真实标题的官方文档格式（`title: <title> | text: ...`）开头时原样保留，不再叠加第二层模板；原始标记（如字面 `<bos>`/`<eos>`）不被改写。
- 可选 `prompt_name` 直接选择官方 config 的 prompt key（含 Clustering / Classification / STS；支持官方大小写及 `clustering`/`classification`/`sts`/`search_query`/`search_document` 等大小写/下划线写法），不能与 non-raw `input_type` 并用。
- 前缀 token 计入同一 64-token 短桶预算；超长显式 400 并报告含前缀的真实 token 数，不静默截断。

官方 EmbeddingGemma 2 `config_sentence_transformers.json` 的 20 个 prompt key（逐项固定于参考与单元测试）：

| prompt key | 官方模板 |
| --- | --- |
| BitextMining | `task: search result | query: ` |
| Classification | `task: classification | query: ` |
| Clustering | `task: clustering | query: ` |
| CodeRetrieval | `task: code retrieval | query: ` |
| Document | `title: none | text: ` |
| FactChecking | `task: fact checking | query: ` |
| InstructionRetrieval | `task: code retrieval | query: ` |
| MultilabelClassification | `task: classification | query: ` |
| PairClassification | `task: sentence similarity | query: ` |
| QuestionAnswering | `task: question answering | query: ` |
| Reranking | `task: search result | query: ` |
| Retrieval | `task: search result | query: ` |
| Retrieval-document | `title: none | text: ` |
| Retrieval-query | `task: search result | query: ` |
| STS | `task: sentence similarity | query: ` |
| SearchQuery | `task: search result | query: ` |
| SentenceSimilarity | `task: sentence similarity | query: ` |
| Summarization | `task: sentence similarity | query: ` |
| document | `title: none | text: ` |
| query | `task: search result | query: ` |

## 真实服务启动、实际档位与设备记录

- 启动命令：`/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t05a-gemma-task-prefix/build/ghost-ane-embed -m /Volumes/外挂/cache/gemma-coreml/junmo-k-embeddinggemma-2-ane --host 127.0.0.1 --port 60066 --cache-dir /private/tmp/ghostane-t05a-cache`；进程 PID 21192；端口 127.0.0.1:60066。
- `/health` 就绪：HTTP 200 `{"status":"ok"}`；加载期 503 loading 采样数=531；加载期 `/v1/embeddings` 探测=503。
- `/props` 实际能力字段：`{"model":"embeddinggemma-2","id":"embeddinggemma-2","context_length":64,"modalities":["text","image"],"output_dimensions":768,"mrl_dimensions":[128,256,512,768],"normalization":"l2","profile":"fp16","compute_units":"cpuAndNeuralEngine","requested_quant":"original","source_dtype":"fp16-mlprogram+bf16-embedding-table","effective_profile":"fp16","weight_conversion":"source-fp16-passthrough-no-requantization","function":"embed_64","bucket_tokens":64,"weight_source_sha256":"e8a4b78fdd9c3a6785e8a461477e59228fce48af8d72a9b7d6ba8053bb1baee8","index_signature":"0eef29abb723974fdad0778fd1c15932f79d6047deff01edc7b6fffefb0ac403"}`。
- 启动日志计算计划/档位行：`ghost-ane-embed: Core ML cache root: /private/tmp/ghostane-t05a-cache (source=cli:--cache-dir) | ghost-ane-embed: coreml cache decision=hit action=load key=e6bd1a8dfd3197208795418220325f7b7b3d6621ed702531fbe5191cab0fc50e source_fingerprint=010b870911c64c0debc1e7532e181ce1755956923cd531707ebe49f8ca94a8ec profile=fp16 compute_units=cpuAndNeuralEngine bucket_tokens=64 manifest=/private/tmp/ghostane-t05a-cache/coreml/e6bd1a8dfd3197208795418220325f7b7b3d6621ed702531fbe5191cab0fc50e/manifest.json artifact=/private/tmp/ghostane-t05a-cache/coreml/e6bd1a8dfd3197208795418220325f7b7b3d6621ed702531fbe5191cab0fc50e/EmbeddingGemma2Text.mlmodelc validate_ms=312.988 compile_ms=0.000 load_ms=2099.416 total_ms=7443.443 compile_calls=0 reason="manifest and artifact checksums verified (4 compiled files, 0 generated assets)" | ghost-ane-embed: compute plan: function=embed_64 ops=7551; neural_engine ops=4321 weight=1.000000; unassigned ops=3230 weight=0.000000 | ghost-ane-embed: embedding engine ready: model=embeddinggemma-2 compute_units=cpuAndNeuralEngine profile=fp16 bucket=64 tokens (/health 200 ok) | ghost-ane-embed: ane quant: requested_quant=original source_dtype=fp16-mlprogram+bf16-embedding-table effective_profile=fp16 profile=fp16 weight_conversion=source-fp16-passthrough-no-requantization`。
- 运行期 ANE 观测：执行 `ioreg -l -w0 -r -c H1xANELoadBalancer` 匹配 `pid 21192, ghost-ane-embed`=True；`H11ANEIn` 节点=`{"IOClass":"H11ANEIn","CFBundleIdentifier":"com.apple.driver.AppleH16ANEInterface","IOProviderClass":"AppleARMIODevice","FirmwareLoaded":"Yes","IONameMatch":"ane,t8132exclave","ANEDevicePropertyNumANECores":"16","ANEDevicePropertyTypeANEArchitectureTypeStr":"h17","ANEDevicePropertyANEVersion":"256","ANEDevicePropertyANEMinorVersion":"17","ANEDevicePropertyBondedModeSupported":"0","IOPowerManagement":"{\"DevicePowerState\"=1,\"CurrentPowerState\"=1,\"CapabilityFlags\"=32768,\"MaxPowerState\"=1}"}`；快照文件 `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t05a-gemma-task-prefix/docs/evidence/t05a-gemma-task-prefix.ane-ioreg-during.txt` / `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t05a-gemma-task-prefix/docs/evidence/t05a-gemma-task-prefix.ane-ioreg-H11ANEIn.txt`。
- 关停：SIGTERM 退出码 0；服务日志 `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t05a-gemma-task-prefix/docs/evidence/t05a-gemma-task-prefix.service.log`。

## 正例：逐项输入、预期与官方参考对照（17 项）

| case | 请求（输入 + 选项） | 预期生效文本与模板语义 | 预期 token 数 | HTTP | 实际 token 数 | 实际 L2 范数 | 实际余弦 vs 官方 | max_abs_diff | 有限值 | 结果 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| raw-omitted-en | `{"input":"What causes the northern lights?"}` | `What causes the northern lights?` (key=none, added=False, preserved=False) | 8 | 200 | 8/8 | 1.000000001 | 0.999994782 | 0.000486 | True | PASS |
| raw-explicit-en | `{"input":"What causes the northern lights?","input_type":"raw"}` | `What causes the northern lights?` (key=none, added=False, preserved=False) | 8 | 200 | 8/8 | 1.000000001 | 0.999994782 | 0.000486 | True | PASS |
| raw-literal-prefixed | `{"input":"task: search result | query: What causes the northern lights?"}` | `task: search result | query: What causes the northern lights?` (key=none, added=False, preserved=False) | 15 | 200 | 15/15 | 1.000000000 | 0.999995939 | 0.000385 | True | PASS |
| raw-special-markers | `{"input":"keep <bos> and <eos> markers"}` | `keep <bos> and <eos> markers` (key=none, added=False, preserved=False) | 9 | 200 | 9/9 | 1.000000000 | 0.999994594 | 0.000388 | True | PASS |
| query-search-en | `{"input":"What causes the northern lights?","input_type":"query"}` | `task: search result | query: What causes the northern lights?` (key=query, added=True, preserved=False) | 15 | 200 | 15/15 | 1.000000000 | 0.999995939 | 0.000385 | True | PASS |
| query-already-prefixed | `{"input":"task: search result | query: What causes the northern lights?","input_type":"query"}` | `task: search result | query: What causes the northern lights?` (key=query, added=False, preserved=True) | 15 | 200 | 15/15 | 1.000000000 | 0.999995939 | 0.000385 | True | PASS |
| query-zh | `{"input":"北京今天的天气怎么样？","input_type":"query"}` | `task: search result | query: 北京今天的天气怎么样？` (key=query, added=True, preserved=False) | 15 | 200 | 15/15 | 0.999999999 | 0.999996727 | 0.000320 | True | PASS |
| query-existing-classification | `{"input":"task: classification | query: What causes the northern lights?","input_type":"query"}` | `task: classification | query: What causes the northern lights?` (key=query, added=False, preserved=True) | 14 | 200 | 14/14 | 0.999999989 | 0.999993777 | 0.000517 | True | PASS |
| document-untitled-en | `{"input":"The northern lights are caused by charged particles from the sun.","input_type":"document"}` | `title: none | text: The northern lights are caused by charged particles from the sun.` (key=document, added=True, preserved=False) | 20 | 200 | 20/20 | 1.000000007 | 0.999995871 | 0.000348 | True | PASS |
| document-already-untitled | `{"input":"title: none | text: The northern lights are caused by charged particles from the sun.","input_type":"document"}` | `title: none | text: The northern lights are caused by charged particles from the sun.` (key=document, added=False, preserved=True) | 20 | 200 | 20/20 | 1.000000007 | 0.999995871 | 0.000348 | True | PASS |
| document-titled | `{"input":"title: Northern Lights | text: Charged particles from the sun cause the northern lights.","input_type":"document"}` | `title: Northern Lights | text: Charged particles from the sun cause the northern lights.` (key=document, added=False, preserved=True) | 19 | 200 | 19/19 | 1.000000001 | 0.999995206 | 0.000415 | True | PASS |
| document-zh | `{"input":"引力波是时空的涟漪，由加速的质量产生。","input_type":"document"}` | `title: none | text: 引力波是时空的涟漪，由加速的质量产生。` (key=document, added=True, preserved=False) | 23 | 200 | 23/23 | 0.999999996 | 0.999995842 | 0.000349 | True | PASS |
| prompt-classification | `{"input":"cat","prompt_name":"Classification"}` | `task: classification | query: cat` (key=Classification, added=True, preserved=False) | 9 | 200 | 9/9 | 0.999999990 | 0.999984862 | 0.000596 | True | PASS |
| prompt-clustering | `{"input":"cat","prompt_name":"Clustering"}` | `task: clustering | query: cat` (key=Clustering, added=True, preserved=False) | 9 | 200 | 9/9 | 1.000000003 | 0.999997091 | 0.000256 | True | PASS |
| prompt-sts | `{"input":"cat","prompt_name":"STS"}` | `task: sentence similarity | query: cat` (key=STS, added=True, preserved=False) | 10 | 200 | 10/10 | 1.000000003 | 0.999998402 | 0.000240 | True | PASS |
| prompt-search-query-alias | `{"input":"What causes the northern lights?","prompt_name":"search_query"}` | `task: search result | query: What causes the northern lights?` (key=SearchQuery, added=True, preserved=False) | 15 | 200 | 15/15 | 1.000000000 | 0.999995939 | 0.000385 | True | PASS |
| prompt-search-document-alias | `{"input":"The northern lights are caused by charged particles from the sun.","prompt_name":"search_document"}` | `title: none | text: The northern lights are caused by charged particles from the sun.` (key=Document, added=True, preserved=False) | 20 | 200 | 20/20 | 1.000000007 | 0.999995871 | 0.000348 | True | PASS |

- 17 项正例全部通过=True；实测最小余弦=0.999984862（门限 >= 0.999）；最大绝对差=0.000596。
- 每项实际响应保持 `model=embeddinggemma-2`、`object=list`、`data[0].index=0`、`dimensions=768`、`normalization=l2`、`index_signature == /props.index_signature`；无 `encoding_format` 非标准字段。

## 明确区分与不重复添加（逐项预期 / 实际）

| 检查 | 输入 | 预期 | 实际 | 结果 |
| --- | --- | --- | --- | --- |
| omitted-input_type-equals-raw | `What causes the northern lights?` | `omitted input_type byte-identical to explicit input_type=raw and both equal official raw reference` | `responses_equal=True, vectors_equal=True` | PASS |
| flat-object-query-matches-top-level-query | `{"input":{"text":"What causes the northern lights?","input_type":"query"}}` | `flat text-only object input_type=query returns the same vector as top-level input_type=query` | `flat object query vector equal=True` | PASS |
| same-text-raw-vs-query-distinct | `What causes the northern lights?` | `distinct` | `distinct=True, cosine=0.906504829, max_abs_diff=0.183564` | PASS |
| same-text-raw-vs-document-distinct | `What causes the northern lights?` | `distinct` | `distinct=True, cosine=0.804302046, max_abs_diff=0.205107` | PASS |
| same-text-query-vs-document-distinct | `What causes the northern lights?` | `distinct` | `distinct=True, cosine=0.870792550, max_abs_diff=0.062856` | PASS |
| raw-literal-equals-query-template | `task: search result | query: What causes the northern lights?` | `equal` | `equal=True, cosine=1.000000000, max_abs_diff=0.000000` | PASS |
| query-already-prefixed-no-duplicate | `task: search result | query: What causes the northern lights?` | `equal` | `equal=True, cosine=1.000000000, max_abs_diff=0.000000` | PASS |
| prompt-search_query-alias-no-duplicate | `What causes the northern lights?` | `equal` | `equal=True, cosine=1.000000000, max_abs_diff=0.000000` | PASS |
| document-already-untitled-no-duplicate | `title: none | text: The northern lights are caused by charged particles from the sun.` | `equal` | `equal=True, cosine=1.000000000, max_abs_diff=0.000000` | PASS |
| prompt-search_document-alias-no-duplicate | `The northern lights are caused by charged particles from the sun.` | `equal` | `equal=True, cosine=1.000000000, max_abs_diff=0.000000` | PASS |
| titled-document-not-double-prefixed | `title: Northern Lights | text: Charged particles from the sun cause the northern lights.` | `distinct` | `distinct=True, cosine=0.933299301, max_abs_diff=0.048986` | PASS |
| existing-classification-template-preserved | `task: classification | query: What causes the northern lights?` | `distinct` | `distinct=True, cosine=0.904751925, max_abs_diff=0.056864` | PASS |

- `raw` 与 `query`/`document` 对同一文本生成不同向量；因此省略/raw 请求不是隐式任务前缀请求，三者精确区分。
- 已带官方前缀输入、别名请求与规范首轮请求的向量逐值相等（最大绝对差 0），证明未重复添加模板且 token/向量一致。

## 前缀计入上下文预算、超长拒绝与恢复（逐项输入 / 预期 / 实际）

| 检查 | 输入摘要 | 预期 | 实际 | 结果 |
| --- | --- | --- | --- | --- |
| raw-at-64-token-edge | `EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64... (308 chars)` | HTTP 200 with valid vector, usage.prompt_tokens == 64 (raw fits 64-token bucket) | `HTTP 200, usage={'prompt_tokens': 64, 'total_tokens': 64}, dimensions=768, finite=True` | PASS |
| query-template-overflow | `EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64... + input_type=query` | HTTP 400; explicit too-long error reports real prefix-inclusive token count 71 > 64 (no silent truncation) | `HTTP 400, body={"error":"input is too long: 71 tokens exceeds the 64-token short bucket supported by this build"}` | PASS |
| document-template-overflow | `EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64... + input_type=document` | HTTP 400; explicit too-long error reports real prefix-inclusive token count 70 > 64 (no silent truncation) | `HTTP 400, body={"error":"input is too long: 70 tokens exceeds the 64-token short bucket supported by this build"}` | PASS |

## 拒绝与恢复（逐项输入 / 预期 / 实际）

| 检查 | 请求体 | 预期 | 实际 HTTP | 实际错误/响应 | 结果 |
| --- | --- | --- | ---: | --- | --- |
| invalid-input-type-clustering | `{"input":"hi","input_type":"clustering"}` | HTTP 400 listing raw/query/document | 400 | `{"error":"'input_type' 'clustering' is not supported; supported values are raw, query and document"}` | PASS |
| invalid-input-type-case-sensitive | `{"input":"hi","input_type":"Query"}` | HTTP 400 listing raw/query/document | 400 | `{"error":"'input_type' 'Query' is not supported; supported values are raw, query and document"}` | PASS |
| invalid-input-type-null | `{"input":"hi","input_type":null}` | HTTP 400 naming input_type | 400 | `{"error":"'input_type' must be a string choosing one of raw, query or document"}` | PASS |
| invalid-input-type-array | `{"input":"hi","input_type":["query"]}` | HTTP 400 naming input_type | 400 | `{"error":"'input_type' must be a string choosing one of raw, query or document"}` | PASS |
| unknown-prompt-name | `{"input":"hi","prompt_name":"NoSuchTask"}` | HTTP 400 error naming offending prompt_name | 400 | `{"error":"unknown 'prompt_name' 'NoSuchTask'; supported official EmbeddingGemma 2 prompt names are BitextMining, Classification, Clustering, CodeRetrieval, Document, FactChecking, InstructionRetrieval, MultilabelClassification, PairClassifi` | PASS |
| empty-prompt-name | `{"input":"hi","prompt_name":""}` | HTTP 400 naming prompt_name | 400 | `{"error":"'prompt_name' must be a non-empty string naming an official EmbeddingGemma 2 prompt"}` | PASS |
| non-string-prompt-name | `{"input":"hi","prompt_name":123}` | HTTP 400 naming prompt_name | 400 | `{"error":"'prompt_name' must be a non-empty string naming an official EmbeddingGemma 2 prompt"}` | PASS |
| prompt-name-conflicts-with-nonraw-input-type | `{"input":"hi","input_type":"query","prompt_name":"Classification"}` | HTTP 400 conflict naming prompt_name and input_type | 400 | `{"error":"'prompt_name' cannot be combined with non-raw 'input_type' 'query'; omit 'input_type' (default raw) when selecting an official prompt_name"}` | PASS |
| flat-object-input-type-conflict | `{"input":{"text":"hello","input_type":"query"},"input_type":"document"}` | HTTP 400 conflict naming input_type | 400 | `{"error":"'input_type' inside the input object conflicts with the top-level 'input_type'"}` | PASS |
| flat-object-invalid-input-type | `{"input":{"text":"hello","input_type":"clustering"}}` | HTTP 400 naming input_type | 400 | `{"error":"'input_type' 'clustering' is not supported; supported values are raw, query and document inside input objects"}` | PASS |
| image-object-nonraw-input-type-rejected | `{"input":{"text":"cat","image":"/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t05a-gemma-task-prefix/tools/gemma_vision_reference/images/vision_shapes_160x120.webp"},"input_type":"query"}` | HTTP 400 text-only diagnostic; never decodes media | 400 | `{"error":"'input_type' task prefixes are only supported for text-only inputs in this build; image inputs must be sent with raw/omitted 'input_type'"}` | PASS |
| image-object-prompt-name-rejected | `{"input":{"text":"cat","image":"/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t05a-gemma-task-prefix/tools/gemma_vision_reference/images/vision_shapes_160x120.webp"},"prompt_name":"STS"}` | HTTP 400 text-only diagnostic; never decodes media | 400 | `{"error":"'prompt_name' task prefixes are only supported for text-only inputs in this build; image inputs must be sent without a task prefix"}` | PASS |

- 拒绝后恢复：合法 raw 请求 HTTP 200，与拒绝前 raw 基线向量逐值相等=True，PASS=True。

## 汇总与范围

- 检查总数：49；通过：49；失败：0；总体：PASS。
- 适用范围：EmbeddingGemma 2 文本、64-token 短桶、768 维（MRL 128/256/512/768 已在 T06 验证且本单未改签名/归一化）；任务语义 raw/query/document 及官方 prompt_name 路由。
- 不在本单范围：长文本分桶/T07、批量/T08、视觉媒体任务前缀（本实现对媒体显式 400 拒绝）、WeMM 任务语义 T25a、其他模型或量化档位。
- 机器可读完整记录：`/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t05a-gemma-task-prefix/docs/evidence/t05a-gemma-task-prefix.json`；采集脚本 stdout/stderr 与服务日志见同目录。
- 原生复核记录（退出码均为 0）：`t05a-gemma-task-prefix.unit-tests.txt`（gemma_task_prompt / embedding_http / model_metadata / http_auth / ane_quant / gemma_cache / wemm_unit / blackbox 秒级核心单测），`t05a-gemma-task-prefix.blackbox-tests.txt`（真实服务 `embedding_blackbox_tests`，含本单 T05a 官方参考 17 项与预算/拒绝/恢复，614 checks 0 failures），`t05a-gemma-task-prefix.ctest.txt`（ctest 8/8 通过），`t05a-gemma-task-prefix.help.txt`（`--help` 退出码 0）。
