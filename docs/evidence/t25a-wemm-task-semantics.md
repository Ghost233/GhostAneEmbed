# T25a「WeMM 输入任务语义」可复现证据

- 结论：通过；机器可读主证据 `t25a-wemm-task-semantics.json`。
- 官方模型：`tencent/WeMM-Embedding-Omni-0.9B` @ `027287f57de3d701f73361bfd35a141c997ebd81`，只读目录 `/Volumes/外挂/cache/wemm-embedding-omni-0.9B-official`。
- 官方配置事实：`config_sentence_transformers.json` 中 `prompts={}`；官方 SentenceTransformer 的 `encode()` / `encode_query()` / `encode_document()` 对该模型均不添加任务前缀，仅用 WeMM 原生用户轮模板加末尾 `<embedding>`(248077)。因此正式目录的 raw/query/document 返回同一官方向量；**不编造非官方前缀**。
- 配置模板验证：第二段真实服务使用临时目录（只读权重/配置符号链接 + 临时 `config_sentence_transformers.json`）注入测试用 `query`/`document`/`Classification` 指令，仅验证数据驱动、幂等与预算能力，不宣称这些是官方模型随附模板。其独立官方参考由 `tools/t25a_reference/generate_reference.py` 调官方 `processor.prepare({text,instruction})` + PyTorch FP32 `AutoModel` 生成。
- 实际档位：`requested_quant=original`，`profile=ane-fp16+cpu-fp32`，私有 ANE 24 层主干 + CPU FP32 辅助；真实服务日志见同前缀 `.official-service.log` / `.configured-service.log`，逐请求 `final_token_id=248077 final_token_matches=true` 与 `wemm request ok` 计数与成功请求一致。
- README/运行时零 Python 依赖；本采集器、官方参考生成器只在验收 Python venv 中运行。

## A. 官方 prompts={}（原始只读目录） 服务逐项结果

- 模型目录：`/Volumes/外挂/cache/wemm-embedding-omni-0.9B-official`；缓存：`/tmp/ghostane-t25a-cache`；PID 5951；就绪 8237 ms；SIGTERM 退出码 0。
- 成功请求 10；日志 `wemm request ok:` 10 行；末尾标记匹配 10 行。

| 输入/任务 | 输入 | 预期 | 实际结果 | 判定 |
| --- | --- | --- | --- | --- |
| `official/raw-default` | `{"input": "hello world"}` | HTTP 200；prompts={} 原生 raw，7 tokens，与官方 PyTorch FP32 raw 参考余弦≥0.999 | HTTP 200; 7/7 tokens; 1024 维; L2范数 0.999969; cos(T19 raw)=0.999880 | PASS |
| `official/raw-explicit` | `{"input": "hello world", "input_type": "raw"}` | HTTP 200；显式 raw 等同省略，7 tokens、向量相同 | HTTP 200; 7/7 tokens; 1024 维; L2范数 0.999969; maxdiff(official/raw-default)=0 | PASS |
| `official/query` | `{"input": "hello world", "input_type": "query"}` | HTTP 200；官方 prompts={} 无虚构前缀，7 tokens、与 raw 相同且匹配官方 FP32 | HTTP 200; 7/7 tokens; 1024 维; L2范数 0.999969; cos(T19 raw)=0.999880; maxdiff(official/raw-default)=0 | PASS |
| `official/document` | `{"input": "hello world", "input_type": "document"}` | HTTP 200；官方 prompts={} 无虚构前缀，7 tokens、与 raw 相同且匹配官方 FP32 | HTTP 200; 7/7 tokens; 1024 维; L2范数 0.999969; cos(T19 raw)=0.999880; maxdiff(official/raw-default)=0 | PASS |
| `official/flat-object-query` | `{"input": {"text": "hello world", "input_type": "query"}}` | HTTP 200；扁平纯文本对象 input_type 路径亦等同 raw | HTTP 200; 7/7 tokens; 1024 维; L2范数 0.999969; maxdiff(official/raw-default)=0 | PASS |
| `official/prerendered-raw` | `{"input": "\n\n<\|im_start\|>user\nhello world<\|im_end\|>\n<embedding>"}` | HTTP 200；官方 _plain_text 拆包并重渲一次，无双层 user 前缀/双 <embedding> | HTTP 200; 7/7 tokens; 1024 维; L2范数 0.999969; maxdiff(official/raw-default)=0 | PASS |
| `official/prerendered-raw-no-marker` | `{"input": "<\|im_start\|>user\nhello world<\|im_end\|>\n"}` | HTTP 200；不要求输入必须带尾随 <embedding>，补恰一个 | HTTP 200; 7/7 tokens; 1024 维; L2范数 0.999969; maxdiff(official/raw-default)=0 | PASS |
| `official/prerendered-query` | `{"input": "\n\n<\|im_start\|>user\nhello world<\|im_end\|>\n<embedding>", "input_type": "query"}` | HTTP 200；已包装 raw 输入在空模板目录下仍与 raw 相同 | HTTP 200; 7/7 tokens; 1024 维; L2范数 0.999969; maxdiff(official/raw-default)=0 | PASS |
| `official/boundary-raw-57` | `26 × hello world (311 chars)` | HTTP 200；官方分词 57 tokens 在 64 桶内，usage=57 | HTTP 200; 57/57 tokens; 1024 维; L2范数 0.999988 | PASS |
| `official/unknown-prompt-name` | `{"input": "hello world", "prompt_name": "NoSuchTask"}` | HTTP 400；未配置 prompt_name 点名值与空目录 | HTTP 400; unknown or unconfigured 'prompt_name' 'NoSuchTask' for WeMM; this model's config_sentence_transformers.json defines no non-empty prompts | PASS |
| `official/empty-prompt-name` | `{"input": "hello world", "prompt_name": ""}` | HTTP 400；空 prompt_name 在前端拒绝 | HTTP 400; 'prompt_name' must be a non-empty string naming a configured model prompt | PASS |
| `official/conflict` | `{"input": "hello world", "input_type": "query", "prompt_name": "query"}` | HTTP 400；non-raw input_type 与 prompt_name 冲突 | HTTP 400; 'prompt_name' 'query' cannot be combined with non-raw 'input_type' 'query'; omit 'input_type' (default raw) when selecting a configured model prompt_name | PASS |
| `official/invalid-type-string` | `{"input": "hello world", "input_type": "clustering"}` | HTTP 400；未知 input_type 点名非法值 | HTTP 400; 'input_type' 'clustering' is not supported; supported values are raw, query and document | PASS |
| `official/invalid-type-number` | `{"input": "hello world", "input_type": 7}` | HTTP 400；非字符串 input_type | HTTP 400; 'input_type' must be a string choosing one of raw, query or document | PASS |
| `official/invalid-type-bool` | `{"input": "hello world", "input_type": true}` | HTTP 400；布尔 input_type | HTTP 400; 'input_type' must be a string choosing one of raw, query or document | PASS |
| `official/malformed-missing-close` | `{"input": "<\|im_start\|>user\nhello world<\|im_end\|>\nextra"}` | HTTP 400；已包装输入缺少合法 <\|im_end\|> 闭合，官方诊断原文 | HTTP 400; invalid pre-rendered WeMM input: Embedding chat requires one user turn without a generation prompt | PASS |
| `official/recovery` | `{"input": "hello world"}` | HTTP 200；全部拒绝后立即恢复，向量逐值等于基线 | HTTP 200; 7/7 tokens; 1024 维; L2范数 0.999969; maxdiff(official/raw-default)=0 | PASS |

## B. 临时配置模板（官方权重只读符号链接 + 测试 prompts） 服务逐项结果

- 模型目录：`/tmp/ghostane-t25a-tmp/ghostane-t25a-collect-mxdtflfu/configured-model`；缓存：`/tmp/ghostane-t25a-cache`；PID 6075；就绪 16930 ms；SIGTERM 退出码 0。
- 成功请求 14；日志 `wemm request ok:` 14 行；末尾标记匹配 14 行。

| 输入/任务 | 输入 | 预期 | 实际结果 | 判定 |
| --- | --- | --- | --- | --- |
| `configured/raw-default` | `{"input": "hello world"}` | HTTP 200；raw 不注入配置模板，7 tokens，匹配 T19 官方 raw FP32 | HTTP 200; 7/7 tokens; 1024 维; L2范数 0.999969; cos(T19 raw)=0.999880 | PASS |
| `configured/query` | `{"input": "hello world", "input_type": "query"}` | HTTP 200；注入 config prompts.query + 换行，16 tokens，与官方 processor(instruction=...) FP32 余弦≥0.999，明确区别于 raw | HTTP 200; 16/16 tokens; 1024 维; L2范数 1.000183; cos(official configured)=0.999821; distinct cosines=configured/raw-default=0.9140 | PASS |
| `configured/document` | `{"input": "hello world", "input_type": "document"}` | HTTP 200；注入 config prompts.document + 换行，14 tokens，匹配官方 FP32，区别于 raw/query | HTTP 200; 14/14 tokens; 1024 维; L2范数 1.000026; cos(official configured)=0.999851; distinct cosines=configured/raw-default=0.9692, configured/query=0.9167 | PASS |
| `configured/classification` | `{"input": "hello world", "prompt_name": "Classification"}` | HTTP 200；prompt_name 选择任意已配置键，14 tokens，匹配官方 FP32，区别于 raw/query/document | HTTP 200; 14/14 tokens; 1024 维; L2范数 1.000174; cos(official configured)=0.999841; distinct cosines=configured/raw-default=0.8642, configured/query=0.8557, configured/document=0.8732 | PASS |
| `configured/explicit-raw-classification` | `{"input": "hello world", "input_type": "raw", "prompt_name": "Classification"}` | HTTP 200；显式 raw + prompt_name 等同省略 input_type | HTTP 200; 14/14 tokens; 1024 维; L2范数 1.000174; maxdiff(configured/classification)=0 | PASS |
| `configured/prompt-name-query` | `{"input": "hello world", "prompt_name": "query"}` | HTTP 200；prompt_name=query 与 input_type=query 选择同一配置模板 | HTTP 200; 16/16 tokens; 1024 维; L2范数 1.000183; cos(official configured)=0.999821; maxdiff(configured/query)=0 | PASS |
| `configured/prerendered-query-plain` | `{"input": "\n\n<\|im_start\|>user\nhello world<\|im_end\|>\n<embedding>", "input_type": "query"}` | HTTP 200；已渲染 raw 用户轮拆包后应用 query 一次，16 tokens，无重复标记 | HTTP 200; 16/16 tokens; 1024 维; L2范数 1.000183; maxdiff(configured/query)=0 | PASS |
| `configured/already-prefixed-query` | `{"input": "Retrieve relevant passages that answer the query.\nhello world", "input_type": "query"}` | HTTP 200；已带配置 query 前缀不再叠加，16 tokens，向量等于规范请求 | HTTP 200; 16/16 tokens; 1024 维; L2范数 1.000183; maxdiff(configured/query)=0 | PASS |
| `configured/prerendered-already-prefixed-query` | `{"input": "\n<\|im_start\|>user\nRetrieve relevant passages that answer the query.\nhello world<\|im_end\|>\n<embedding>", "input_type": "query"}` | HTTP 200；已包装且已有 query 前缀，拆包/防重复后仍单前缀单标记 | HTTP 200; 16/16 tokens; 1024 维; L2范数 1.000183; maxdiff(configured/query)=0 | PASS |
| `configured/already-prefixed-document` | `{"input": "Represent this document for retrieval.\nhello world", "input_type": "document"}` | HTTP 200；已带配置 document 前缀不再叠加 | HTTP 200; 14/14 tokens; 1024 维; L2范数 1.000026; maxdiff(configured/document)=0 | PASS |
| `configured/already-prefixed-classification` | `{"input": "Classify the following text.\nhello world", "prompt_name": "Classification"}` | HTTP 200；prompt_name 内容已带同前缀不再叠加 | HTTP 200; 14/14 tokens; 1024 维; L2范数 1.000174; maxdiff(configured/classification)=0 | PASS |
| `configured/conflict` | `{"input": "hello world", "input_type": "query", "prompt_name": "Classification"}` | HTTP 400；non-raw input_type + prompt_name 冲突 | HTTP 400; 'prompt_name' 'Classification' cannot be combined with non-raw 'input_type' 'query'; omit 'input_type' (default raw) when selecting a configured model prompt_name | PASS |
| `configured/unknown-prompt-name` | `{"input": "hello world", "prompt_name": "NoSuchTask"}` | HTTP 400；未知/未配置 prompt_name 点名值及已配置键 | HTTP 400; unknown or unconfigured 'prompt_name' 'NoSuchTask' for WeMM; configured prompt names are Classification, document, query | PASS |
| `configured/empty-prompt-name` | `{"input": "hello world", "prompt_name": ""}` | HTTP 400；空 prompt_name | HTTP 400; 'prompt_name' must be a non-empty string naming a configured model prompt | PASS |
| `configured/malformed-wrapper` | `{"input": "\n<\|im_start\|>user\nhello world", "input_type": "document"}` | HTTP 400；缺少闭合的已包装用户轮被拒绝 | HTTP 400; invalid pre-rendered WeMM input: Embedding chat requires one user turn without a generation prompt | PASS |
| `configured/boundary-raw-57` | `26 × hello world (311 chars)` | HTTP 200；raw 57 tokens（64 桶内），不截断 | HTTP 200; 57/57 tokens; 1024 维; L2范数 0.999988 | PASS |
| `configured/boundary-query-66` | `26 × hello world (311 chars)` | HTTP 400；配置 query 模板计入真实预算 66 tokens > 64，报告真实计数且不截断 | HTTP 400; input is too long: 66 tokens (native WeMM user-turn template plus trailing <embedding> marker, including any configured task prompt) exceeds the 64-token short-text bucket; long-context chunked serving is not implemented in this build (no silent truncation) | PASS |
| `configured/boundary-classification-64` | `26 × hello world (311 chars)` | HTTP 200；Classification 模板恰好计入 64 tokens，边界通过 | HTTP 200; 64/64 tokens; 1024 维; L2范数 1.000117 | PASS |
| `configured/recovery-after-rejects` | `{"input": "hello world", "input_type": "query"}` | HTTP 200；超限/非法请求后立即恢复并等于 query 基线 | HTTP 200; 16/16 tokens; 1024 维; L2范数 1.000183; maxdiff(configured/query)=0 | PASS |

## 重放与回归

- 官方参考（配置模板三例）由 `generate_reference.py` 离线生成：`tools/t25a_reference/references/WeMM-Embedding-Omni-0.9B-t25a/`。
- 真实进程黑盒：`wemm_task_blackbox_tests` 执行同口径双服务断言，输出见 `docs/evidence/t25a-wemm-task-semantics.blackbox-tests.txt`。
- 纯单测：`wemm_task_prompt_tests`（配置文件/数据驱动/幂等/官方诊断/精确官方 token id 含 57、64、66 边界）、`wemm_tokenizer_tests`、`embedding_http_tests`、`wemm_tests`，输出见同前缀 `.unit-tests.txt`。
- 只读源：正式服务前后目录条目/大小/mtime 与 `config_sentence_transformers.json` SHA-256 不变，由黑盒断言。
