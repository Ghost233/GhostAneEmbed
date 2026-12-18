# T33 有序消息与嵌套批次证据（真实 EmbeddingGemma 2 引擎）

- 工单：GhostAneEmbed #45 [T33] 有序消息与批次（父项 Home Repo #13，对应用户故事 5、6）
- 分支 / 派单基准 HEAD：`issue/45-t33-ordered-messages-batch` / `33abb8e750de7f7b18e0a98a181f35072756ae001d01327a0ac4ecc3baa046a8`（仅作为核对基线，本 worktree 未执行任何 Git 写操作）
- 采集时间：`2026-12-18T22:44:58Z`（UTC；最终真实进程证据轮）
- 主机：Apple M5 Pro（Mac17,8），macOS 27.2.1（26B131），arm64；Darwin 内核 27.2.0
- 被测原生二进制：`/tmp/ghostane-t33-build/ghost-ane-embed`，2,664,336 bytes，SHA-256 `2a6fe15746fa48ed1cbe6b1f1f5e032b7a50264e0901b7c54bea3f48a7172324`（构建目录在仓库外，不入库）
- 测试二进制 `messages_blackbox_tests` SHA-256 `0d79dcdf1fb4d15730f7a4bec03400ad220f10dd7e3b98e2999ede4077d1c367`；单元测试 `embedding_http_tests` 同次构建
- 运行时零 Python 依赖：引擎与测试均为原生 C++20 / Objective-C++，未链接私有 `AppleNeuralEngine.framework`；官方 PyTorch 参考向量取自固定的 `cases.json`，本证据与测试均不运行 Python
- 范围口径（按 Issue #45「先用文本段跑通」）：`messages` 支持字符串 content 或 `[{type:"text",text}]` 有序文本 part；单组消息列表形成一个样本，嵌套消息列表数组形成按顺序隔离的独立样本批次；`messages` 与 `input` 互斥；`messages` 内非 text 媒体 part 与非法结构明确 400，媒体 messages 留 T35/T43b

## 结论

- 全部单测（`embedding_http_tests`，含本工单新增的 messages 单组/嵌套批/拒绝/恢复/孤立/选项检查）：**463 checks，0 failures，退出码 0**；另有 18 个快速回归套件 `ctest` **18/18 passed，9.83 s**。
- 真实服务进程黑盒 `messages_blackbox_tests`：**71 checks，0 failures，退出码 0**；服务 SIGTERM 退出码 0；全部 57 个正例/拒绝用例逐项写入证据 JSON（`cases[].input/expected/actual/verdict`，全部 PASS）。
- 单组：9 条官方参考文本作为一条 user 消息发送，均仅返回 **1 个 768 维向量**（`data[0].index=0`），`usage.prompt_tokens == total_tokens ==` 官方 token 数（4/12/8/16/22/16/18/53/64），对官方 PyTorch FP32 参考余弦最小 **`0.999984093537`**（门限 0.999），L2 范数误差 ≤ 3.8e-9，向量与等价 `{"input":...}` 响应**逐字节一致**且 `max_abs_diff=0`。
- 有序文本段（同一组内 2–3 条消息 / 多个 content part / 消息+part 混排）：始终只返回 **1 个样本向量**，段数不成为样本数；`usage` 为拼接后整段文本的一次实际评估 token 数（例如两段英文消息 = 12 tokens、两个 text part "hello"+"world" = 4 tokens、三条消息 "alpha beta gamma" = 5 tokens），并对 raw 等价请求逐字节一致。
- 嵌套批次：4 组官方混合（4+12+4+8 tokens）返回 4 项，`data[i].index == i`，`usage=28/28`，每项与其单独 `messages` 请求向量 `max_abs_diff=0`，对官方余弦最小 **`0.999984093537`**；重复、逆序、6 组（含三消息 role 序）、单组嵌套、4 组隔离变体（替换/移动伴随组、相邻重复）全部目标向量逐值不变（diff=0）；`dimensions=128` 批次返回 2×128 维、签名 `93a595e1…04c283`、usage=16/16、每项等于 128 维单独请求；`input_type=query/document` 与 raw 请求逐字节/逐值一致；既有 `input` 字符串数组与扁平文本对象行为保持不变。
- 拒绝与恢复：**28/28** 非法载荷（互斥/缺字段、非数组/空数组、对象与嵌套混排、三层嵌套、空组、role/content/part 结构错误、空文本、媒体 part、未知字段、非法 dimensions/encoding_format、prompt_name 冲突、嵌套批尾组非法、后端超长单组与嵌套批中间组、非法 JSON）全部 HTTP 400 JSON 错误、无 `data`，每次拒绝后合法请求立即恢复且响应与基线逐字节一致；嵌套批超长中间组错误保留真实 `77` tokens 与 `-c 64` 上限并带前缀 `batch element at index 1:`，不截断、不返回部分向量。
- 实际档位与 ANE 证据：`/props` 报告 `fp16 / cpuAndNeuralEngine / embed_64 / 64 tokens`，`requested_quant=original`、`effective_profile=fp16`、`source_dtype=fp16-mlprogram+bf16-embedding-table`；启动 compute plan `neural_engine ops=4321 weight=1.000000`；热缓存命中 `compile_calls=0`；运行期外部 IOKit 快照将真实工作负载进程归属为 `"IOUserClientCreator" = "pid 2316, ghost-ane-embed"`；独立 `ane_trace` IOReport 计数显示 ANE 活动通道显著上升（见第 6 节；系统级计数含主机并发活动）。
- 描述性性能（单进程热缓存、顺序 HTTP/1.1 客户端）：单组 `hello world` p50 **`3.945 ms`** / p95 `4.108 ms` / p99 `4.329 ms`，有效吞吐 `249.53 vectors/s`（`998.13 tokens/s`）；4 组嵌套批（28 tokens）p50 **`14.978 ms`** / p95 `15.351 ms` / p99 `15.532 ms`，`264.01 vectors/s`（`1848.10 tokens/s`）；同等 4×50 独立单组请求序列 `248.56 vectors/s`（`1739.89 tokens/s`），批 API 本轮为同条件单条等价序列的 `1.0622×`（仅描述性单机观测）。Prometheus 增量精确对上 350 个 HTTP 200 嵌入请求与 3200 prompt/total tokens。

## 输入版本、配置与隔离环境

| 项 | 值 |
| --- | --- |
| 官方参考模型 | `google/embeddinggemma-2` @ `f9972ac22e696a105c482202646979e33e4b5a1e`，profile `official-pytorch-fp32-cpu`（torch 2.14.1 / transformers 5.22.2，官方 BF16 权重上 FP32 计算） |
| 参考文件 | `tools/gemma_embedding_reference/references/google-embeddinggemma-2/cases.json` SHA-256 `90775a092247503c9934110903d00e376bd512ac3347bbe23fcff9443c71a3b1`；9 条正例，token 数 `[4,12,8,16,22,16,18,53,64]`，`overflow.input` 为官方 77-token 超长输入 |
| 兼容 Core ML 源（只读） | `/Volumes/外挂/cache/gemma-coreml/junmo-k-embeddinggemma-2-ane`（`EmbeddingGemma2Text.mlpackage`、`embeddings.bf16`、`tokenizer.json`，另含视觉资源但在本轮保持 `vision tower state=lazy-unloaded`） |
| 编译缓存 | 由只读源 `/Volumes/外挂/cache/ghostane-wave5-main-cache` 用 `cp -cR` 克隆到独立 `/tmp/ghostane-t33-cache`；命中 key `e6bd1a8dfd3197208795418220325f7b7b3d6621ed702531fbe5191cab0fc50e`，`decision=hit action=load compile_calls=0` |
| 隔离环境 | `HOME=/tmp/ghostane-t33-home`、`CFFIXED_USER_HOME=/tmp/ghostane-t33-home`、`TMPDIR=/tmp/ghostane-t33-tmp`；`GHOSTANE_TEST_HOME=/tmp/ghostane-t33-home`、`GHOSTANE_TEST_CACHE_DIR=/tmp/ghostane-t33-cache` |
| 实际启动参数 | `ghost-ane-embed -m <read-only-model-dir> --host 127.0.0.1 --port <动态空闲端口> --cache-dir /tmp/ghostane-t33-cache -c 64 --metrics` |
| 实际档位（`/props` 与启动日志） | `model=embeddinggemma-2`、`requested_quant=original`、`profile=fp16`、`effective_profile=fp16`、`source_dtype=fp16-mlprogram+bf16-embedding-table`、`weight_conversion=source-fp16-passthrough-no-requantization`、`compute_units=cpuAndNeuralEngine`、`function=embed_64`、`bucket_tokens=64`、`normalization=l2`、`pooling=mean`、`allow_truncate=false`、`truncation_policy=reject-overlong` |
| 上下文配置 | 显式 `-c 64`（T07）：`context_length=64`，`max_context_length=8192`；使固定 77-token 官方 overflow 输入真实触发后端超长拒绝；包内 13 个长度桶仍可用，本证据仅使用 `embed_64` |
| 权重源指纹与签名 | `weight_source_sha256=e8a4b78fdd9c3a6785e8a461477e59228fce48af8d72a9b7d6ba8053bb1baee8`；768 维签名 `0eef29abb723974fdad0778fd1c15932f79d6047deff01edc7b6fffefb0ac403`；128 维签名 `93a595e10a0ba34e6344c224b94ba49ba4147af820e54d54bee076ebbc04c283` |
| 启动缓存与就绪 | 日志 `compute plan: function=embed_64 ops=7551; neural_engine ops=4321 weight=1.000000; unassigned ops=3230 weight=0.000000`、`coreml cache decision=hit … compile_calls=0`；客户端观测启动到 `/health` 200：`ready_after_ms=7034.92`；加载期 `/health` 503 loading，合法 messages 请求实测 HTTP 503 `{"error":"model is loading"}` |
| 服务退出 | SIGTERM 后退出码 0 |

实现口径：HTTP 层把 `messages` 的每个样本按序拼接文本（`append_piece` 单空格规则），再复用既有 `embed_text` 路径（raw / 顶层 `input_type` / `prompt_name` / `dimensions` 全部照旧）；单组按单样本评估，嵌套批按组顺序逐项评估（Gemma 每组独立 `embed_raw_text`；不依赖 raw 字符串数组批量开关），所以消息数、content part 数、消息内文本段数都不会成为样本数。`role` 校验为 `system/developer/user/assistant/tool`，T33 不合成官方聊天模板标记。

## 1. 单组消息：9 条官方参考逐项（768 维）

每条官方输入分别发送 `{"input": <raw input>}` 与 `{"messages":[{"role":"user","content": <raw input>}]}`：

| 官方 case id | tokens | messages 数据项 | L2 范数 | 余弦 vs 官方参考 | max_abs_diff vs raw input | 响应与 raw input 逐字节一致 | 结果 |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `text-en-short` | 4 | 1 (index 0) | 0.999999994780 | 0.999995605115 | 0 | true | PASS |
| `text-en-sentence` | 12 | 1 (index 0) | 0.999999999910 | 0.999984093537 | 0 | true | PASS |
| `text-zh-basic` | 8 | 1 (index 0) | 0.999999996971 | 0.999997235884 | 0 | true | PASS |
| `text-code` | 16 | 1 (index 0) | 1.000000001220 | 0.999991984831 | 0 | true | PASS |
| `text-multilingual` | 22 | 1 (index 0) | 1.000000004730 | 0.999993889630 | 0 | true | PASS |
| `text-raw-literal` | 16 | 1 (index 0) | 0.999999998394 | 0.999997156520 | 0 | true | PASS |
| `text-punctuation-whitespace` | 18 | 1 (index 0) | 1.000000000320 | 0.999994433434 | 0 | true | PASS |
| `text-near-bucket` | 53 | 1 (index 0) | 1.000000003430 | 0.999995499240 | 0 | true | PASS |
| `text-at-bucket-64` | 64 | 1 (index 0) | 1.000000000440 | 0.999995401067 | 0 | true | PASS |

全部 messages 响应均为 HTTP 200、`object=list`、`model=embeddinggemma-2`、`dimensions=768`、`normalization=l2`、`index_signature` 为 768 维默认签名、无 `encoding_format` 字段、有限值与单位 L2 范数；`usage.prompt_tokens == usage.total_tokens ==` 官方 token 数。原始输入由 `cases.json` 固定（含代码换行、前后空格与 tab、中文、多语言等）。

## 2. 有序文本段：一组一个样本，不按段数计样本

| 用例 | 输入（完整请求体见 JSON） | 段数 | 数据项 | usage prompt/total | L2 范数 | 与 raw 等价请求 | 余弦 vs 官方 | 结果 |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | --- |
| `messages-single-two-messages-ordered` | user "The quick brown" + assistant "fox jumps over the lazy dog." | 2 | **1** (index 0) | 12/12 | 0.999999999910 | 逐字节一致，diff=0 | 0.999984093537 | PASS |
| `messages-single-content-parts-ordered` | user content `[{type:"text","hello"},{type:"text","world"}]` | 2 | **1** (index 0) | 4/4 | 0.999999994780 | 逐字节一致，diff=0 | 0.999995605115 | PASS |
| `messages-single-message-plus-parts-ordered` | user "hello" + assistant content `[{type:"text","world"}]` | 2 | **1** (index 0) | 4/4 | 0.999999994780 | 逐字节一致，diff=0 | 0.999995605115 | PASS |
| `messages-single-separator-raw-equivalence` | user "alpha" + assistant "beta"（拼成 "alpha beta"） | 2 | **1** (index 0) | 4/4 | 0.999999997291 | 逐字节一致，diff=0 | —（无官方 case） | PASS |
| `messages-single-trailing-space-separator` | user "hello " + assistant "world"（前段已以空格结尾不重复插入） | 2 | **1** (index 0) | 4/4 | 0.999999994780 | 逐字节一致，diff=0 | 0.999995605115 | PASS |
| `messages-single-three-messages-roles` | system "alpha" + user "beta" + assistant "gamma"（拼成 "alpha beta gamma"） | 3 | **1** (index 0) | 5/5 | 1.000000003450 | 逐字节一致，diff=0 | —（无官方 case） | PASS |
| `messages-single-supported-roles` | role 依次 `system/developer/user/assistant/tool`，content "hello world" | 各 1 | 各 1 | 各 4/4 | — | 5/5 均与 raw 等价请求逐字节一致 | 与官方 short 相同 | PASS |

## 3. 嵌套消息批次：顺序、index、usage、隔离与选项

### 3.1 正例批次（768 维）

| 用例 | 组顺序（G0="hello world"；G1=两消息官方句；G2=两 text part；G3=中文；G4=三消息 "alpha beta gamma"） | 数据项 | usage prompt/total | 每项 vs 单独 messages 请求 | 最小官方余弦 | 结果 |
| --- | --- | ---: | ---: | --- | ---: | --- |
| `messages-nested-official-mix` | G0, G1, G2, G3 | 4 (index 0..3) | 28/28 | 全部 diff=0，余弦=1 | 0.999984093537 | PASS |
| `messages-nested-duplicates` | G0, G3, G0 | 3 (index 0..2) | 16/16 | 全部 diff=0；index 0 与 2 逐值相同 | 0.999995605115 | PASS |
| `messages-nested-reversed` | G3, G2, G1, G0 | 4 (index 0..3) | 28/28 | 全部 diff=0，逆序正确映射 | 0.999984093537 | PASS |
| `messages-nested-six-groups-with-roles` | G0, G1, G2, G3, G4, G1 | 6 (index 0..5) | 45/45 | 全部 diff=0 | 0.999984093537 | PASS |
| `messages-nested-one-group-equals-single` | 单组嵌套 `[G0]` | 1 (index 0) | 4/4 | 响应与单独单组请求逐字节一致 | 0.999995605115 | PASS |
| `messages-single-query-equals-raw-query` | 单组 + 顶层 `input_type=query` | 1 | 11/11 | 与 raw `input_type=query` 响应逐字节一致 | —（query 模板） | PASS |
| `messages-nested-document-matches-raw-document` | 嵌套 [G0, G1] + 顶层 `input_type=document` | 2 (index 0..1) | 28/28 | 每项与对应 raw document 单条向量 diff=0 | —（document 模板） | PASS |
| `input-contract-regression-after-messages` | 既有 `input` 字符串数组 `["hello world","北京今天的天气怎么样？"]` + 扁平文本对象 `{"input":{"text":"hello world"}}` | 2 / 1 | 12/12 | 数组两项等于各自 raw 单条 diff=0；扁平对象与字符串 input 响应逐字节一致 | 0.999984093537 | PASS |

`messages-nested-official-mix` 逐项明细：

| index | 组 | 拼接文本 | 维度 | L2 范数 | max_abs_diff vs 单独请求 | 余弦 vs 官方参考 | 精确匹配 | 结果 |
| ---: | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| 0 | G0 | hello world | 768 | 0.999999994780 | 0 | 0.999995605115 | true | PASS |
| 1 | G1 | The quick brown fox jumps over the lazy dog. | 768 | 0.999999999910 | 0 | 0.999984093537 | true | PASS |
| 2 | G2 | hello world | 768 | 0.999999994780 | 0 | 0.999995605115 | true | PASS |
| 3 | G3 | 北京今天的天气怎么样？ | 768 | 0.999999996971 | 0 | 0.999997235884 | true | PASS |

### 3.2 隔离：替换、移动伴随组与重复目标

目标为 G1（两消息官方句，12 tokens；单条 messages 基线向量）。每个变体的所有项均与各自单条请求 diff=0，目标项逐值不变：

| 变体 | 组顺序 | 目标 index | 预期 usage / 实际 prompt,total | 目标 diff vs 单条 | 结果 |
| --- | --- | ---: | --- | ---: | --- |
| `messages-isolation-companions-right` | G0, G1, G3 | 1 | 4+12+8=24 / 24,24 | 0 | PASS |
| `messages-isolation-companion-replaced` | G0, G1, G4 | 1 | 4+12+5=21 / 21,21 | 0 | PASS |
| `messages-isolation-target-moved` | G3, G0, G4, G1 | 3 | 8+4+5+12=29 / 29,29 | 0 | PASS |
| `messages-isolation-adjacent-duplicates` | G1, G1 | 0 与 1 | 12+12=24 / 24,24 | 0（两项均相同） | PASS |

### 3.3 嵌套批 MRL 128

`{"messages":[[G0],[G1]],"dimensions":128}`：HTTP 200，2 项 index 0/1，`dimensions=128`，`normalization=l2`，签名 `93a595e10a0ba34e6344c224b94ba49ba4147af820e54d54bee076ebbc04c283`，`usage.prompt_tokens=total_tokens=16`；两项均 128 维有限单位向量（L2 范数 `0.99999999156` / `1.0000000109`），与各自 128 维单独 messages 请求 `max_abs_diff=0`。

## 4. 拒绝与恢复（28/28 整体 HTTP 400，随后合法请求逐字节恢复）

每次拒绝后紧接发送基线 `{"messages":[{"role":"user","content":"hello world"}]}`，28/28 恢复 HTTP 200 且响应与基线逐字节一致（JSON 中 `actual.recovery_http_status=200`、`recovery_byte_identical_to_valid_baseline=true`）。所有拒绝响应均不含 `data` 字段（`no_data_field=true`）。

| 用例 / 输入摘要 | 预期（HTTP 400 JSON error 点名） | 实际错误（节选；完整错误与请求体见 JSON） | 恢复 | 结果 |
| --- | --- | --- | --- | --- |
| `both-input-and-messages`：同时带 `input` 与 `messages` | 点名两者且 mutually exclusive，无 data | `'input' and 'messages' are mutually exclusive; provide exactly one of them in a single request` | 200，逐字节一致 | PASS |
| `neither-input-nor-messages`：仅有 `model` | 点名两者且 required/mutually exclusive | `one of 'input' or 'messages' is required and must be provided; 'input' and 'messages' are mutually exclusive` | 200，逐字节一致 | PASS |
| `messages-null` / `messages-not-array`：null 或对象 | messages 必须为消息数组或组数组 | `'messages' must be an array of {role, content} message objects (one group) or an array of message-list groups (batch)` | 200，逐字节一致 | PASS |
| `messages-empty-array`：`messages:[]` | messages 错误并点名 empty | `'messages' must not be an empty array; send one non-empty message-list group or a non-empty array of groups` | 200，逐字节一致 | PASS |
| `single-group-mixed-with-nested`：对象与内层数组混排 | messages 不允许混排 | `'messages' must not mix message objects and nested message-list groups` | 200，逐字节一致 | PASS |
| `nested-group-empty`：`[[]]` | group 0 不可为空 | `'messages' group 0 must not be empty` | 200，逐字节一致 | PASS |
| `triple-nested`：三层数组 | group 0 message 0 必须为对象 | `'messages' group 0 message 0 must be an object with 'role' and 'content'` | 200，逐字节一致 | PASS |
| `missing-role`：消息缺 role | 点名 role | `'messages' message 0 is missing required 'role'` | 200，逐字节一致 | PASS |
| `unknown-role`：`role:"wizard"` | 点名 role 与 wizard | `'messages' message 0: unsupported 'role' 'wizard'; supported roles are system, developer, user, assistant and tool` | 200，逐字节一致 | PASS |
| `missing-content`：消息缺 content | 点名 content | `'messages' message 0 is missing required 'content'` | 200，逐字节一致 | PASS |
| `content-empty-array`：`content:[]` | 点名 content 与 empty | `'messages' message 0: 'content' array must not be empty` | 200，逐字节一致 | PASS |
| `text-part-missing-type`：part 无 type | 点名 type | `'messages' message 0 content part 0 must contain a non-empty string 'type'` | 200，逐字节一致 | PASS |
| `text-part-missing-text`：`{type:"text"}` | 点名 text | `'messages' message 0 content part 0 of type 'text' requires a string 'text' field` | 200，逐字节一致 | PASS |
| `text-part-unknown-field`：text part 多出 `bogus` | unknown field + bogus | `unknown field 'bogus' in 'messages' message 0 content part 0` | 200，逐字节一致 | PASS |
| `empty-text-content`：`content:""` | 非空文本诊断 | `'messages' must contain non-empty text content` | 200，逐字节一致 | PASS |
| `media-image-part`：text+image+text 交错 part | 点名 image 与 text parts only，不下载/不解码 | `unsupported content part type 'image' in 'messages' message 0: ordered messages support text parts only in this build; image, audio and video parts are not implemented for messages` | 200，逐字节一致 | PASS |
| `media-audio-part`：audio part | 点名 audio | `unsupported content part type 'audio' in 'messages' message 0: … text parts only …` | 200，逐字节一致 | PASS |
| `media-video-part`：video part | 点名 video | `unsupported content part type 'video' in 'messages' message 0: … text parts only …` | 200，逐字节一致 | PASS |
| `media-image-url-remote`：`image_url` 指向 `http://example.com/a.png` | 点名 image_url；HTTP 层拒绝，不拉取远程媒体 | `unsupported content part type 'image_url' in 'messages' message 0: … text parts only …` | 200，逐字节一致 | PASS |
| `unknown-top-level-field`：多出 `bogus` | unknown field + bogus | `unknown field 'bogus'` | 200，逐字节一致 | PASS |
| `unsupported-dimensions`：`dimensions:384` | 点名 dimensions 与 384 | `'dimensions' value 384 is not supported; supported dimensions are [128, 256, 512, 768]` | 200，逐字节一致 | PASS |
| `base64-encoding`：`encoding_format:"base64"` | 仅 float | `encoding_format 'base64' is not supported; only 'float' is supported` | 200，逐字节一致 | PASS |
| `prompt-name-conflict`：`input_type:"query"` + `prompt_name:"STS"` | 点名 prompt_name 与 input_type | `'prompt_name' cannot be combined with non-raw 'input_type' 'query'; omit 'input_type' (default raw) when selecting an official prompt_name` | 200，逐字节一致 | PASS |
| `nested-invalid-trailing-group`：第二组 content 全空 | group 1 + non-empty text | `'messages' group 1 must contain non-empty text content` | 200，逐字节一致 | PASS |
| `overlong-single-group`：官方 77-token overflow 作为单组 content | 后端拒绝 400：too long、真实 77、64；无 data | `input is too long: 77 tokens exceeds the configured 64-token context limit; start the service with --allow-truncate to explicitly truncate the input` | 200，逐字节一致 | PASS |
| `overlong-nested-batch`：中间 index 1 组为 77-token overflow | 400 前缀 `batch element at index 1:`，含 too long/77/64；不返回前项与部分 data | `batch element at index 1: input is too long: 77 tokens exceeds the configured 64-token context limit; start the service with --allow-truncate to explicitly truncate the input` | 200，逐字节一致 | PASS |
| `malformed-json`：截断的 messages JSON | invalid JSON | `invalid JSON: unterminated JSON object at offset 27` | 200，逐字节一致 | PASS |

说明：HTTP 解析/结构/选项拒绝均发生在调用后端之前；单测（463 checks）另覆盖了后端拒绝在嵌套组中间停止评估（`seen_texts = {alpha, too long beta}`）、routed `input_type=query` 批错误前缀、后端内部错误/非有限向量的 500 批索引与逐次恢复。HTTP 单测使用 fake backend，不冒充真实服务；真实服务结果以本节黑盒为准。

## 5. 性能、内存与 Prometheus 对账

**条件**：单个真实 `ghost-ane-embed` 进程，热缓存启动（`cache hit`），`--metrics` 开启，显式 `-c 64`；测试与引擎同主机（Apple M5 Pro / macOS 27.2.1），顺序 HTTP/1.1 客户端，每请求新建连接、无流水线；延迟为完整 HTTP 往返（连接 + 发送 + 收完响应体，不含客户端 JSON 解析）；分位数为排序样本线性插值 `position = p*(n-1)`。计时前已做 10 次单组与 5 次四组批预热。以下为单机单轮描述性观测（主机可能并发其他任务），不作为绝对性能上限或跨机比较常数。

| 场景 | 请求构成 | 请求数 / 输出 | p50 ms | p95 ms | p99 ms | mean ms | 墙钟 ms | 有效向量吞吐 | 有效 token 吞吐 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 单组 `hello world`（4 tokens） | 100 个 `messages:[{role:"user",content:"hello world"}]` 请求 | 100 请求 / 100 向量 / 400 tokens | 3.945 | 4.108 | 4.329 | 3.955 | 400.75 | 249.53 vectors/s | 998.13 tokens/s |
| 4 组嵌套批（28 tokens） | 每请求 `messages:[[G0],[G1],[G2],[G3]]`（4+12+4+8 tokens） | 50 请求 / 200 向量 / 1400 tokens | 14.978 | 15.351 | 15.532 | 14.988 | 757.54 | 264.01 vectors/s | 1848.10 tokens/s |
| 同等 4 组独立单条序列 | 每轮 4 个单组 `messages` 请求，共 50 轮 | 200 请求 / 200 向量 / 1400 tokens | 单请求 3.948；轮次 16.049 | 单请求 4.230；轮次 16.518 | 单请求 4.314；轮次 16.633 | 单请求 3.970；轮次 16.231 | 804.65 | 248.56 vectors/s | 1739.89 tokens/s |

- 本轮所有场景 100/100、50/50、200/200 均 HTTP 200 且向量有效、token 用量分别精确为 400、1400、1400。
- 相同 4 组负载下，嵌套批 API 的有效向量吞吐为独立单条序列的 `1.0622×`（`264.01 / 248.56`），墙钟 `757.54 ms vs 804.65 ms`；该差异仅为本轮顺序客户端的描述性观测，不宣称模型内拼批或多向量并行推理加速（实现逐组独立推理）。
- **Prometheus 对账**：基准（计时前）`ghostane_http_requests_total{endpoint="/v1/embeddings",method="POST",status="200"}=98`、`ghostane_embedding_prompt_tokens_total=1158`、`ghostane_embedding_total_tokens_total=1158`；计时后对应 `448`、`4358`、`4358`。增量精确等于预期：HTTP 200 嵌入请求 `350 = 100 + 50 + 200`，prompt/total tokens `3200 = 100×4 + 50×28 + 200×7（每轮 4+12+4+8=28，50 轮）`。原始抓取见 [metrics-before](t33-ordered-messages-batch.metrics-before.prom) 与 [metrics-after](t33-ordered-messages-batch.metrics-after.prom)。
- **外部内存观测**：测试线程以独立 `libproc proc_pid_rusage(RUSAGE_INFO_V0)` 每 10 ms 采样被测子进程，计时工作负载窗口共 149 个样本：峰值 RSS `950,288,384 bytes（906.27 MiB）`，峰值物理足迹 `246,859,264 bytes（235.42 MiB）`；是采样观测峰值，不声称硬性上界。

## 6. 实际 ANE 使用与外部硬件跟踪

- `/props`（同时见 [service.log](t33-ordered-messages-batch.service.log)）：`profile=fp16`、`effective_profile=fp16`、`requested_quant=original`、`source_dtype=fp16-mlprogram+bf16-embedding-table`、`compute_units=cpuAndNeuralEngine`、`function=embed_64`、`bucket_tokens=64`、`context_length=64`、`normalization=l2`；视觉塔保持 `lazy-unloaded`（本轮仅文本 messages）。
- Core ML compute plan（原始启动日志）：`ghost-ane-embed: compute plan: function=embed_64 ops=7551; neural_engine ops=4321 weight=1.000000; unassigned ops=3230 weight=0.000000`；热缓存 `decision=hit action=load … compile_calls=0`。
- **独立 IOKit 观测（嵌套批负载期间）**：使用可复现脚本 [ane-workload.sh](t33-ordered-messages-batch.ane-workload.sh)（外部直接启动真实引擎、10 次预热 + 60 次 4 组嵌套批请求，每组 28 tokens；在进程存活且第 20 次请求后执行系统 `ioreg` 快照；服务按精确 PID SIGTERM 回收）。本轮记录：`pid=2316`、`port=53105`、`warmup=10/10`、`nested_batch_requests_ok=60/60`、`vectors=240`、`tokens=1680`、`service_exit=0`（[workload](t33-ordered-messages-batch.ane-workload.txt)）。快照中 `H1xANELoadBalancerDirectPathClient` 含 `"IOUserClientCreator" = "pid 2316, ghost-ane-embed"`（[ioreg H1xANELoadBalancer](t33-ordered-messages-batch.ane-ioreg-H1xANELoadBalancer.txt)）；`H11ANEIn` 含 `ANEDevicePropertyNumANECores=16`、`ANEDevicePropertyTypeANEArchitectureTypeStr="h17"`（[ioreg H11ANEIn](t33-ordered-messages-batch.ane-ioreg-H11ANEIn.txt)）。**并发主机注意**：该次系统快照还记录了主机上其他进程（另两个 `ghost-ane-embed` PID 2608/3383 与 QQ/aned 等）的 ANE 客户端条目；只有 PID 2316 对应本工单工作负载，此处按 PID 归属，不把整份快照都视为本进程独占。
- **独立 IOReport 硬件计数观测**：仓库 [tools/ane_trace](../../tools/ane_trace/README.md) v1.0（`dlopen` 系统 `libIOReport.dylib`，非引擎内部统计）包裹同一 [ane-workload.sh](t33-ordered-messages-batch.ane-workload.sh)：`--interval 50 --idle-ms 1200`；本轮 trace 子进程退出码 0、工作负载记录 `pid=5994`、`port=60099`、`warmup=10/10`、`nested_batch_requests_ok=60/60`、`vectors=240`、`tokens=1680`、`service_exit=0`；空闲窗口 1247.87 ms（1 样本），工作窗口 10888.2 ms（104 样本，含热缓存启动加载与 10+60 次嵌套批）。原始计数器（未换算、未推断）：`PMP0/AF BW/ANE L0 RD` 空闲 `5479` → 工作窗口 `47625`；`PMP0/DCS BW/ANE L0 RD` `5480` → `47626`；`PMP0/SOC-NI Util BW/SOC-NI8 ANE UP` `7` → `5602`；`PMP0/SOC-NI Util BW/SOC-NI9 ANEXL U` 空闲未出现（0）→ `5475`。完整通道、频段驻留与区间见 [ane-trace.json](t33-ordered-messages-batch.ane-trace.json)，工具原始输出见 [ane-trace-tool.txt](t33-ordered-messages-batch.ane-trace-tool.txt)。
- 口径说明：`ane_trace` 是本机系统级 IOReport 通道；测试期间主机存在其他并行 worktree/系统 ANE 活动（见上文 ioreg PID 2608 等），空闲窗口不是完全静止系统，因此不把系统级计数差额单独当作本进程独占算力证明。本进程归属以 IOKit `pid 2316`、`/props` 实际档位与 compute plan、官方余弦及真实请求输出共同佐证；本轮仅文本 messages 路径，不触发任何媒体塔。

## 7. 复现命令与实际结果

```bash
# 1) 仓库外构建（不污染 worktree）；模型目录只读，缓存目录可替换
cmake -S . -B /tmp/ghostane-t33-build -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DGHOSTANE_GEMMA_COREML_DIR=/Volumes/外挂/cache/gemma-coreml/junmo-k-embeddinggemma-2-ane
cmake --build /tmp/ghostane-t33-build --target ghost-ane-embed messages_blackbox_tests \
  embedding_http_tests ane_trace -j18
mkdir -p /tmp/ghostane-t33-home/Library/Caches /tmp/ghostane-t33-tmp
# 只读预热缓存克隆到独立 /tmp 缓存（避免冷编译；本证据使用 cp -cR）
cp -cR /Volumes/外挂/cache/ghostane-wave5-main-cache /tmp/ghostane-t33-cache

# 2) 本工单纯单元测试（463 checks）
env HOME=/tmp/ghostane-t33-home CFFIXED_USER_HOME=/tmp/ghostane-t33-home TMPDIR=/tmp/ghostane-t33-tmp \
  GHOSTANE_TEST_HOME=/tmp/ghostane-t33-home GHOSTANE_TEST_CACHE_DIR=/tmp/ghostane-t33-cache \
  /tmp/ghostane-t33-build/embedding_http_tests

# 3) 真实进程 messages 黑盒 + 逐项证据输出（71 checks）
env HOME=/tmp/ghostane-t33-home CFFIXED_USER_HOME=/tmp/ghostane-t33-home TMPDIR=/tmp/ghostane-t33-tmp \
  GHOSTANE_TEST_HOME=/tmp/ghostane-t33-home GHOSTANE_TEST_CACHE_DIR=/tmp/ghostane-t33-cache \
  /tmp/ghostane-t33-build/messages_blackbox_tests /tmp/ghostane-t33-build/ghost-ane-embed \
  /Volumes/外挂/cache/gemma-coreml/junmo-k-embeddinggemma-2-ane \
  tools/gemma_embedding_reference/references/google-embeddinggemma-2 \
  --evidence docs/evidence/t33-ordered-messages-batch.json \
  --service-log docs/evidence/t33-ordered-messages-batch.service.log \
  --metrics-before docs/evidence/t33-ordered-messages-batch.metrics-before.prom \
  --metrics-after docs/evidence/t33-ordered-messages-batch.metrics-after.prom \
  > docs/evidence/t33-ordered-messages-batch.blackbox-tests.txt

# 4) 快速相关回归（18 个无模型/秒级套件，9.83 s）
env HOME=/tmp/ghostane-t33-home CFFIXED_USER_HOME=/tmp/ghostane-t33-home TMPDIR=/tmp/ghostane-t33-tmp \
  ctest --test-dir /tmp/ghostane-t33-build --output-on-failure \
  -R '^(blackbox|embedding_http|gemma_task_prompt|http_timeout|cli_long_text|gemma_text_buckets|model_metadata|pooling|metrics|concurrency|gemma_tokenizer_json|gemma_vision|gemma_audio|gemma_cache|http_auth|ane_quant|instance_alias|selfcheck_cli)$' \
  > docs/evidence/t33-ordered-messages-batch.ctest.txt

# 5) 外部硬件跟踪（辅助脚本见 docs/evidence/t33-ordered-messages-batch.ane-workload.sh）
env HOME=/tmp/ghostane-t33-home CFFIXED_USER_HOME=/tmp/ghostane-t33-home TMPDIR=/tmp/ghostane-t33-tmp \
  docs/evidence/t33-ordered-messages-batch.ane-workload.sh
env HOME=/tmp/ghostane-t33-home CFFIXED_USER_HOME=/tmp/ghostane-t33-home TMPDIR=/tmp/ghostane-t33-tmp \
  /tmp/ghostane-t33-build/ane_trace --interval 50 --idle-ms 1200 \
  --output docs/evidence/t33-ordered-messages-batch.ane-trace.json -- \
  docs/evidence/t33-ordered-messages-batch.ane-workload.sh
```

实际运行结果（全部在本 worktree 最终代码上执行，退出码 0）：

| 命令/套件 | 结果 | 原始输出 |
| --- | --- | --- |
| `embedding_http_tests`（纯单元，含既有 T03–T08/T34/T36 检查） | 463 checks，0 failures，exit 0 | [unit-tests.txt](t33-ordered-messages-batch.unit-tests.txt) |
| `messages_blackbox_tests`（真实进程，热缓存，`-c 64`，`--metrics`） | 71 checks，0 failures，exit 0；服务加载期 503→就绪、SIGTERM 退出码 0 | [blackbox-tests.txt](t33-ordered-messages-batch.blackbox-tests.txt) |
| 快速相关 `ctest` 18 套件 | 18/18 passed，9.83 s，exit 0 | [ctest.txt](t33-ordered-messages-batch.ctest.txt) |
| `--help`（列明 messages 文本段支持与媒体 part 400） | exit 0 | [help.txt](t33-ordered-messages-batch.help.txt) |
| 外部 ioreg 负载（60/60 嵌套批，240 向量/1680 tokens） | `service_exit=0`，PID 2316 归属命中 | [workload](t33-ordered-messages-batch.ane-workload.txt)、[ioreg H1xANELoadBalancer](t33-ordered-messages-batch.ane-ioreg-H1xANELoadBalancer.txt)、[ioreg H11ANEIn](t33-ordered-messages-batch.ane-ioreg-H11ANEIn.txt) |
| 外部 `ane_trace` 包裹同一负载 | child exit 0，工作窗口 10888.2 ms / 104 样本 | [ane-trace.json](t33-ordered-messages-batch.ane-trace.json)、[ane-trace-tool.txt](t33-ordered-messages-batch.ane-trace-tool.txt) |

说明：快速 `ctest` 仅选与本工单相关的无模型秒级套件；未重复运行历史重型真实服务大黑盒（`embedding_blackbox`、`batch_text_blackbox`、`wemm_serving`、`gemma_long_text_blackbox` 等）与无关的离线长自检 `offline_selfcheck`；各后端计算路径未改动，相关单元套件（`gemma_vision`、`gemma_audio`、`gemma_task_prompt`、`gemma_text_buckets`、`pooling` 等）均通过。

## 产物索引（SHA-256）

- 机器可读逐项证据：[t33-ordered-messages-batch.json](t33-ordered-messages-batch.json) `345b30202914762f55d02743621f4bbe9702d7ed0b9112973d56c92928c3783d`（含 environment、reference、service/props、57 个 cases 的 input/expected/actual/verdict、performance、metrics_reconciliation、memory_observation）。
- 原始服务日志：[t33-ordered-messages-batch.service.log](t33-ordered-messages-batch.service.log) `adfaaec7c0ba54d7bdfbd652c0288a7d484572ab515499304a193065cd9944c2`。
- Metrics 原始抓取：[before](t33-ordered-messages-batch.metrics-before.prom) `fc9d16e3733745a705d452e547290ae29ac21a2e3314e937a265994577c83c09`、[after](t33-ordered-messages-batch.metrics-after.prom) `2d07075821ebfe39d91241c89e4f32203e62c575b6f2936b45a033c98152ac68`。
- 测试原始输出：[blackbox-tests.txt](t33-ordered-messages-batch.blackbox-tests.txt) `af40c27054975273b5f24f02e3d4582b36c76a3fae5d17411885914c6643c9db`、[unit-tests.txt](t33-ordered-messages-batch.unit-tests.txt) `5ab25e300e614cd3a15a3acaa7b3320e3c9b88bfe6f47e83421297176e5740be`、[ctest.txt](t33-ordered-messages-batch.ctest.txt) `938634de287797f3281536d4b1e77865f9f65a3e2aaf62d8942afe0affd30954`、[help.txt](t33-ordered-messages-batch.help.txt) `73863ed7f706dc29fa9d81462f5743474b009fffe63ccdd446f70c73246a5dc0`。
- 硬件跟踪：[ane-trace.json](t33-ordered-messages-batch.ane-trace.json) `2398a4e4bed6ff332df9c7c008ca65d9149ed5f61d665dadb69896c9cca96725`、[ane-trace-tool.txt](t33-ordered-messages-batch.ane-trace-tool.txt) `72b06c65fb4855c3f2fe94e49d43a8ddfff0c8d0f5516af4c013206c219dbd03`、[ane-workload.txt](t33-ordered-messages-batch.ane-workload.txt) `bd3c00a12e483c53e6f8c6b7d489dba12b758cc320600bd3503b0e3acd585cf4`、[ane-workload.sh](t33-ordered-messages-batch.ane-workload.sh) `e0fa18e9c7eb55b694465cccce54697b583c296bb8464d5caba91d22b63d9f51`、[ioreg H1xANELoadBalancer](t33-ordered-messages-batch.ane-ioreg-H1xANELoadBalancer.txt) `0814c7b1a6b776abbd3ce46727eabb742e3bfc74845a59d674c482b55bcc05d5`、[ioreg H11ANEIn](t33-ordered-messages-batch.ane-ioreg-H11ANEIn.txt) `8ba79490549409b106214d87e122bbbe5fe3366d9df855af12751bc6581bb22e`。

## 范围、边界与未决风险

- 本工单只实现 `messages` 的文本段（Issue #45「先用文本段跑通」）；`messages` 内媒体 part（image/image_url/audio/input_audio/video/file 等）明确 400，媒体 messages 的交错与多组融合留给 T35/T43b。`role` 仅校验与保序，不合成官方聊天模板标记；需要角色模板语义的调用方请在后续需求中明确。
- 证据的真实进程仅运行 EmbeddingGemma 2（热缓存、`-c 64`、fp16 / cpuAndNeuralEngine / embed_64）；WeMM 的 `messages` 文本路径（含嵌套批，经相同 HTTP 处理器 + 每组独立用户轮模板）仅由 `embedding_http_tests` 的 `supports_batch=false` fake backend 覆盖；未在本工单重新运行 `wemm_serving` 重型真实服务套件（已移除其被 T33 取代的 messages 必拒绝断言）。
- 嵌套批按组逐项复用既有单样本评估，不把多组拼入同一模型序列；性能数字是当前 M5 Pro 单轮顺序客户端的描述性观测，含并发主机噪声，不替代 T55 逐款实测或跨型号验收。
- 源模型目录、只读缓存模板与其他 worktree 未修改；本 worktree 未执行 `git add/commit/push` 或切分支。
