# T10 服务鉴权证据（真实引擎进程 CLI / HTTP）

- 工单：GhostAneEmbed #12 [T10] 服务鉴权（父项 Home Repo #13，用户故事 18）
- 分支 / 派单基准：`issue/12-t10-service-auth` / `1e2b11ea9c07352e4fd7e5ef369613ecd14ba34370fcf5427edbd04bff190be8`
- 采集时间：2026-12-18T20:08:10Z（本地 2026-12-19T04:08:10+08:00）
- 主机：arm64 / macOS 27.2.1（Build 26B131）
- 原生二进制 SHA-256：`1a083b7b367a8c53246f223e69b19904f52de63040bd84ba818d2abfba86f387`
- 运行时：原生 C++20 / Objective-C++，严格零 Python 依赖（本文整理 JSON/表格的 Python 仅在外部做证据检查，不参与服务启动或推理）
- 鉴权口径已由 lead 确认：按 llama-server 兼容子集，`GET/HEAD /health` 保持公开，其余全部路由统一要求 `Authorization: Bearer <key>`，不支持 `x-api-key`。

## 输入版本、配置与实际档位

- 权重源（只读）：`/Volumes/外挂/cache/gemma-coreml/junmo-k-embeddinggemma-2-ane`（兼容 EmbeddingGemma 2 Core ML 包：`EmbeddingGemma2Text.mlpackage`、`embeddings.bf16`、`tokenizer.json`；保留视觉资源但启动仅加载文本塔）。
- 输入指纹（只读源文件）：`EmbeddingGemma2Text.mlpackage/Manifest.json` SHA-256 `d1e7de8b974456250e398a86cdb62b9c2bfc6fd41bc63da63c311a3a386d1dc3`；`embeddings.bf16` SHA-256 `56ebbdbfd706c827f3fae1d97aa39135c7ddc0f1e6d9b12f8565f84bbfbda877`；`tokenizer.json` SHA-256 `4d777ef5bdc1aa36227abdfb77c3e49e7b9c892d16e1b6bda41c393504828be4`。
- 实际档位与设备（服务日志确认）：`model=embeddinggemma-2 function=embed_64 bucket=64 compute_units=cpuAndNeuralEngine profile=fp16 requested_quant=original source_dtype=fp16-mlprogram+bf16-embedding-table effective_profile=fp16 weight_conversion=source-fp16-passthrough-no-requantization`。
- 计算计划（三次启动一致）：`compute plan: function=embed_64 ops=7551; neural_engine ops=4321 weight=1.000000; unassigned ops=3230 weight=0.000000`。
- 预热缓存：从 `/Volumes/外挂/cache/ghostane-wave5-main-cache` 克隆到工单隔离目录 `/Volumes/外挂/cache/ghostane-t10-auth-work/cache`（共享预热目录只作来源，不作为服务写入目标）。三次真实服务启动均为 `coreml cache decision=hit action=load key=e6bd1a8dfd3197208795418220325f7b7b3d6621ed702531fbe5191cab0fc50e source_fingerprint=010b870911c64c0debc1e7532e181ce1755956923cd531707ebe49f8ca94a8ec profile=fp16 compute_units=cpuAndNeuralEngine bucket_tokens=64 ... compile_calls=0`。
- 官方参考向量：`tools/gemma_embedding_reference/references/google-embeddinggemma-2/cases.json`（SHA-256 `90775a092247503c9934110903d00e376bd512ac3347bbe23fcff9443c71a3b1`；`google/embeddinggemma-2 @ f9972ac22e696a105c482202646979e33e4b5a1e`；门限 `cosine_min=0.999`；9 条用例，正例使用 `text-en-short` / `hello world`）。
- 请求格式：`POST /v1/embeddings`，body `{"input":"hello world","encoding_format":"float"}`；鉴权头 `Authorization: Bearer <key>`。
- 隔离环境：`HOME`/`CFFIXED_USER_HOME=/tmp/ghostane-t10-home`，`TMPDIR=/tmp/ghostane-t10-tmp`，`GHOSTANE_TEST_CACHE_DIR=/Volumes/外挂/cache/ghostane-t10-auth-work/cache`。测试夹具密钥均为合成值，不冒充真实凭据；本证据文件、黑盒输出、服务日志与错误输出均不出现明文 key（已 grep 验证无命中）。

## 汇总

- 独立单元测试 `http_auth`：**182 checks, 0 failures**，退出码 0（[完整输出](t10-service-auth.unit-tests.txt)）。
- 真实服务黑盒 `http_auth_blackbox`：**68 checks, 0 failures**，all_passed=true，退出码 0（[完整逐项输出](t10-service-auth.blackbox-tests.txt)，[机器可读逐项结果](t10-service-auth.json)）。
- 定向 CTest（`http_auth|http_auth_blackbox|blackbox|embedding_http|model_metadata|gemma_cache|ane_quant|wemm_unit`）：**8/8 passed**，退出码 0（[CTest 输出](t10-service-auth.ctest.txt)）。
- 未启用鉴权：`/v1/embeddings` 无凭据 200，返回 768 维有限向量，L2 范数 0.999999995，对官方参考余弦 0.999995605；带任意 `Authorization` 头同样 200 且响应逐字节相同；`/props`、`/v1/models`、`/tokenize` 均 200。
- `--api-key`（1 个 key）：无凭据/错凭据/非 Bearer/空 token/`x-api-key`/重复 Authorization/受保护其他路由与未知路径均 401（`WWW-Authenticate: Bearer` + `Content-Type: application/json` + 固定 JSON 错误体）；401 后正确凭据恢复 200 并完成真实编码；`GET /health` 无凭据 200。
- `--api-key-file`（注释、空行、CRLF、首尾空白、2 行 key）：两行 key 均 200 编码；缺失/错误 401；缺失文件、0 字节文件、仅注释文件、非法行文件均以退出码 1 在加载模型/监听前失败；错误只含路径与行号，不回显 key。
- 向量一致性：三种正例（未启用、`--api-key`、`--api-key-file` 两把 key）的 HTTP 200 响应体彼此逐字节一致；对官方参考最小/唯一余弦 0.999995605（≥ 0.999）；768 维全部有限，L2 范数 0.999999995。
- 鉴权不改变计算路径：仍为 Core ML `cpuAndNeuralEngine` / FP16 `embed_64`，缓存热命中 `compile_calls=0`。T10 未新增计算后端或硬件档位，因此不冒称新增 ANE 硬件跟踪；沿用 T03/T28/T34 的外部参考与设备跟踪结论。

## 1. 帮助、CLI 参数错误与 key 文件启动拒绝（真实进程）

服务进程在加载模型与绑定端口之前完成鉴权配置校验：`--api-key` 缺值/空值/含空白/未知 `--api-key*` 选项为退出码 2；`--api-key-file` 文件缺失、非普通文件、无可用 key 或非法行为退出码 1。错误输出不回显任何 key 材料；未知选项附带值统一以 `<redacted>` 输出。

| 用例 | 输入 | 预期 | 实际结果 | 判定 |
| --- | --- | --- | --- | --- |
| reference-pinned | official reference dataset tools/gemma_embedding_reference/references/google-embeddinggemma-2/cases.json | google/embeddinggemma-2 @ f9972ac22e696a105c482202646979e33e4b5a1e; cosine_min >= 0.999 | google/embeddinggemma-2 @ f9972ac22e696a105c482202646979e33e4b5a1e; cosine_min=0.999000; cases=9 | PASS |
| reference-case-present | reference case id text-en-short (input hello world) | case present with 768-d embedding | input=hello world; embedding_dims=768 | PASS |
| cli-help-documents-auth | ghost-ane-embed --help | exit 0; help lists --api-key, --api-key-file, Authorization: Bearer, WWW-Authenticate: Bearer and public /health | exit code 0; documents_auth=true; output=ghost-ane-embed 0.1.0 - ANE-first native multimodal embedding service \|  \| Usage: ghost-ane-embed [options] \|  \| Options: \|   -m, --model <path>         Model path (read-only): EmbeddingGemma 2 GGUF file in serving \| | PASS |
| startup-inline-key-missing-value | ghost-ane-embed --api-key (no value) | exit code 2; usage error names --api-key; no key echoed | exit code 2; output=ghost-ane-embed: option '--api-key' requires a non-empty value (use --api-key=<key> if the key starts with '-') \| Try 'ghost-ane-embed --help' for more information. \| | PASS |
| startup-inline-key-empty-value | ghost-ane-embed --api-key '' | exit code 2; usage error names --api-key; no key echoed | exit code 2; output=ghost-ane-embed: option '--api-key' requires a non-empty value (use --api-key=<key> if the key starts with '-') \| Try 'ghost-ane-embed --help' for more information. \| | PASS |
| startup-inline-key-invalid-whitespace | ghost-ane-embed --api-key '<synthetic key containing a space>' | exit code 2; invalid value error; key material not echoed | exit code 2; no_key_material=true; output=ghost-ane-embed: invalid value for '--api-key': keys must be non-empty single tokens without whitespace or control characters \| Try 'ghost-ane-embed --help' for more information. \| | PASS |
| startup-unknown-api-key-option-redacted | ghost-ane-embed --api-key-extra=<synthetic secret> | exit code 2; unknown option error; option value redacted from stderr | exit code 2; no_key_material=true; output=ghost-ane-embed: unknown option '--api-key-extra=<redacted>' \| Try 'ghost-ane-embed --help' for more information. \| | PASS |
| startup-key-file-missing | ghost-ane-embed ... --api-key-file /tmp/ghostane-t10-tmp/ghostane-t10-fixtures-VZsWvi/missing-keys.txt | non-zero exit (1); explicit cannot-read error naming the path; service never listens | exit code 1; output=ghost-ane-embed: cannot read API key file '/tmp/ghostane-t10-tmp/ghostane-t10-fixtures-VZsWvi/missing-keys.txt': No such file or directory \| | PASS |
| startup-key-file-empty | ghost-ane-embed ... --api-key-file /tmp/ghostane-t10-tmp/ghostane-t10-fixtures-VZsWvi/empty-keys.txt (0 bytes) | non-zero exit (1); explicit empty key-file error; service never listens | exit code 1; output=ghost-ane-embed: API key file '/tmp/ghostane-t10-tmp/ghostane-t10-fixtures-VZsWvi/empty-keys.txt' contains no usable keys \| | PASS |
| startup-key-file-comments-only | ghost-ane-embed ... --api-key-file /tmp/ghostane-t10-tmp/ghostane-t10-fixtures-VZsWvi/comments-only-keys.txt | non-zero exit (1); file has no usable keys; service never listens | exit code 1; output=ghost-ane-embed: API key file '/tmp/ghostane-t10-tmp/ghostane-t10-fixtures-VZsWvi/comments-only-keys.txt' contains no usable keys \| | PASS |
| startup-key-file-invalid-line | ghost-ane-embed ... --api-key-file /tmp/ghostane-t10-tmp/ghostane-t10-fixtures-VZsWvi/invalid-key-line.txt (line 3 contains a space inside synthetic key material) | non-zero exit (1); error names line 3; no key material or other file keys echoed | exit code 1; no_key_material=true; output=ghost-ane-embed: invalid API key in file '/tmp/ghostane-t10-tmp/ghostane-t10-fixtures-VZsWvi/invalid-key-line.txt' at line 3: keys must be non-empty single tokens without whitespace or control characters \| | PASS |

原始 stderr/stdout：[help](t10-service-auth.help.txt)、[missing --api-key](t10-service-auth.startup-inline-missing-value.log)、[empty --api-key](t10-service-auth.startup-inline-empty-value.log)、[invalid --api-key](t10-service-auth.startup-inline-invalid-value.log)、[unknown api-key option](t10-service-auth.startup-unknown-api-option.log)、[missing key file](t10-service-auth.startup-missing-key-file.log)、[empty key file](t10-service-auth.startup-empty-key-file.log)、[comments-only key file](t10-service-auth.startup-comments-only-key-file.log)、[invalid key file line](t10-service-auth.startup-invalid-key-line.log)。

单元测试 `http_auth_tests` 额外覆盖：常量时间比对（等长/不同长/前缀/尾随字节/嵌入 NUL）、key token 非法字符（空白/Tab/CR/LF/NUL/DEL/控制字节）、key 文件目录/注释/CRLF/非法行防回显、鉴权关闭放行全部路径、启用后大小写 scheme/多空格/Tab、多 key 全部受理、重复或冲突 Authorization 头拒绝、`x-api-key` 拒绝、`GET/HEAD /health` 公开而 `POST /health` 拒绝、CLI 重复 `--api-key` 累积/与 `--api-key-file` 组合/等号形式/非服务模式拒绝/重复 key 错误脱敏，以及 `--help` 文本同步。

## 2. 未启用鉴权：所有接口保持原样

启动参数不含 `--api-key` / `--api-key-file`；日志无 `HTTP API key authentication enabled` 提示。

| 用例 | 输入 | 预期 | 实际结果 | 判定 |
| --- | --- | --- | --- | --- |
| disabled-service-ready | ghost-ane-embed -m <gemma> --cache-dir <warm-cache> (no auth flags) | service becomes ready (GET /health 200 ok) | ready=true | PASS |
| disabled-health-no-credentials | GET /health with no Authorization header | HTTP 200 {"status":"ok"} (same as before T10) | HTTP 200; Content-Type: application/json; body={"status":"ok"} | PASS |
| disabled-health-ignores-arbitrary-header | GET /health with arbitrary Authorization: Bearer <unconfigured-key> | HTTP 200 (auth disabled ignores credentials) | HTTP 200; Content-Type: application/json; body={"status":"ok"} | PASS |
| disabled-embeddings-no-credentials | POST /v1/embeddings body={"input":"hello world","encoding_format":"float"} headers=none | HTTP 200 with JSON embedding (existing behavior preserved) | HTTP 200; Content-Type: application/json; body_bytes=11012 | PASS |
| disabled-embeddings-shape | POST /v1/embeddings (auth disabled) | HTTP 200; JSON data[0].embedding has 768 finite float values | HTTP 200; dimensions=768; finite=true | PASS |
| disabled-embeddings-l2 | POST /v1/embeddings (auth disabled) | L2 norm within 0.01 of 1.0 (normalized embedding) | L2 norm=0.999999995 | PASS |
| disabled-embeddings-official-cosine | POST /v1/embeddings input hello world (auth disabled) | cosine against official google/embeddinggemma-2 reference >= 0.999000 | cosine=0.999995605 | PASS |
| disabled-embeddings-ignore-arbitrary-header | POST /v1/embeddings with arbitrary Authorization: Bearer <unconfigured-key> | HTTP 200 (auth disabled does not reject requests) | HTTP 200; Content-Type: application/json; body_bytes=11012 | PASS |
| disabled-props-no-credentials | GET /props with no Authorization header | HTTP 200 (existing behavior preserved) | HTTP 200; Content-Type: application/json; body_bytes=1904 | PASS |
| disabled-models-no-credentials | GET /v1/models with no Authorization header | HTTP 200 (existing behavior preserved) | HTTP 200; Content-Type: application/json; body_bytes=1931 | PASS |
| disabled-tokenize-no-credentials | POST /tokenize with no Authorization header | HTTP 200 with tokens (existing behavior preserved) | HTTP 200; Content-Type: application/json; body={"tokens":[2,23391,1902,1]} | PASS |
| disabled-log-no-auth-notice | service stderr/stdout while running without auth flags | log has no 'API key authentication enabled' notice | contains_auth_notice=false; log_bytes=2404 | PASS |
| disabled-service-clean-shutdown | SIGTERM to service process after disabled-auth requests | clean exit code 0 | exit code 0 | PASS |

完整服务日志：[t10-service-auth.service-disabled.log](t10-service-auth.service-disabled.log)。

## 3. `--api-key` 单 key 启动

启动参数包含一个合成 key；服务日志首行仅打印 `HTTP API key authentication enabled (1 key; Authorization: Bearer; GET/HEAD /health remains public)`，不打印 key。用例按“缺失 401 → 错误 401 → 各类畸形凭据 401 → 正确凭据恢复 200 编码”顺序执行；401 与 200 响应均检查无 key 回显。

| 用例 | 输入 | 预期 | 实际结果 | 判定 |
| --- | --- | --- | --- | --- |
| inline-service-ready | ghost-ane-embed -m <gemma> ... --api-key <synthetic-inline-key> | service becomes ready (public GET /health 200 ok while auth is enabled) | ready=true | PASS |
| inline-public-health-no-credentials | GET /health with no Authorization header (auth enabled) | HTTP 200 {"status":"ok"} (llama-server compatible public probe) | HTTP 200; Content-Type: application/json; body={"status":"ok"} | PASS |
| inline-public-health-wrong-credentials | GET /health with wrong Authorization: Bearer <wrong-key> (auth enabled) | HTTP 200 {"status":"ok"} (public probe ignores credentials) | HTTP 200; Content-Type: application/json; body={"status":"ok"} | PASS |
| inline-embeddings-missing-credentials | POST /v1/embeddings body={"input":"hello world","encoding_format":"float"} headers=none | HTTP 401; WWW-Authenticate: Bearer; Content-Type: application/json; JSON error object; no key echo | HTTP 401; WWW-Authenticate: Bearer; Content-Type: application/json; body={"error":"missing or invalid API key"}; key_echo=false:yes | PASS |
| inline-embeddings-wrong-credentials | POST /v1/embeddings with Authorization: Bearer <wrong-test-key> | HTTP 401; WWW-Authenticate: Bearer; Content-Type: application/json; JSON error object; no key echo | HTTP 401; WWW-Authenticate: Bearer; Content-Type: application/json; body={"error":"missing or invalid API key"}; key_echo=false:yes | PASS |
| inline-401-uniform-error-body | compare missing-credentials 401 body vs wrong-credentials 401 body | both 401 responses carry the same JSON error body (no credential oracle) | HTTP 401; WWW-Authenticate: Bearer; Content-Type: application/json; body={"error":"missing or invalid API key"} | PASS |
| inline-embeddings-non-bearer-scheme | POST /v1/embeddings with Authorization: Basic <base64> | HTTP 401; WWW-Authenticate: Bearer; Content-Type: application/json; JSON error object; no key echo | HTTP 401; WWW-Authenticate: Bearer; Content-Type: application/json; body={"error":"missing or invalid API key"}; key_echo=false:yes | PASS |
| inline-embeddings-empty-bearer-token | POST /v1/embeddings with Authorization: Bearer <empty> | HTTP 401; WWW-Authenticate: Bearer; Content-Type: application/json; JSON error object; no key echo | HTTP 401; WWW-Authenticate: Bearer; Content-Type: application/json; body={"error":"missing or invalid API key"}; key_echo=false:yes | PASS |
| inline-x-api-key-header-not-accepted | POST /v1/embeddings with x-api-key: <configured-inline-test-key> only | HTTP 401; WWW-Authenticate: Bearer; Content-Type: application/json; JSON error object; no key echo | HTTP 401; WWW-Authenticate: Bearer; Content-Type: application/json; body={"error":"missing or invalid API key"}; key_echo=false:yes | PASS |
| inline-props-missing-credentials | GET /props headers=none | HTTP 401; WWW-Authenticate: Bearer; Content-Type: application/json; JSON error object; no key echo | HTTP 401; WWW-Authenticate: Bearer; Content-Type: application/json; body={"error":"missing or invalid API key"}; key_echo=false:yes | PASS |
| inline-models-missing-credentials | GET /v1/models headers=none | HTTP 401; WWW-Authenticate: Bearer; Content-Type: application/json; JSON error object; no key echo | HTTP 401; WWW-Authenticate: Bearer; Content-Type: application/json; body={"error":"missing or invalid API key"}; key_echo=false:yes | PASS |
| inline-tokenize-missing-credentials | POST /tokenize headers=none | HTTP 401; WWW-Authenticate: Bearer; Content-Type: application/json; JSON error object; no key echo | HTTP 401; WWW-Authenticate: Bearer; Content-Type: application/json; body={"error":"missing or invalid API key"}; key_echo=false:yes | PASS |
| inline-detokenize-missing-credentials | POST /detokenize headers=none | HTTP 401; WWW-Authenticate: Bearer; Content-Type: application/json; JSON error object; no key echo | HTTP 401; WWW-Authenticate: Bearer; Content-Type: application/json; body={"error":"missing or invalid API key"}; key_echo=false:yes | PASS |
| inline-unknown-route-missing-credentials | GET /not-a-route headers=none | HTTP 401; WWW-Authenticate: Bearer; Content-Type: application/json; JSON error object; no key echo | HTTP 401; WWW-Authenticate: Bearer; Content-Type: application/json; body={"error":"missing or invalid API key"}; key_echo=false:yes | PASS |
| inline-post-health-missing-credentials | POST /health headers=none (only GET/HEAD /health is public) | HTTP 401; WWW-Authenticate: Bearer; Content-Type: application/json; JSON error object; no key echo | HTTP 401; WWW-Authenticate: Bearer; Content-Type: application/json; body={"error":"missing or invalid API key"}; key_echo=false:yes | PASS |
| inline-props-valid-credentials | GET /props with Authorization: Bearer <configured-inline-test-key> | HTTP 200 with model metadata (Bearer grants access) | HTTP 200; Content-Type: application/json; body_bytes=1904 | PASS |
| inline-models-valid-credentials | GET /v1/models with Authorization: Bearer <configured-inline-test-key> | HTTP 200 with model list (Bearer grants access) | HTTP 200; Content-Type: application/json; body_bytes=1931 | PASS |
| inline-tokenize-valid-credentials | POST /tokenize with Authorization: Bearer <configured-inline-test-key> | HTTP 200 with tokens (Bearer grants access) | HTTP 200; Content-Type: application/json; body={"tokens":[2,23391,1902,1]} | PASS |
| inline-embeddings-valid-credentials | POST /v1/embeddings body={"input":"hello world","encoding_format":"float"} with Authorization: Bearer <configured-inline-test-key> | HTTP 200 after 401 rejections (correct credentials restore access) | HTTP 200; Content-Type: application/json; body_bytes=11012 | PASS |
| inline-embeddings-shape | POST /v1/embeddings with Authorization: Bearer <configured-inline-test-key> | HTTP 200; JSON data[0].embedding has 768 finite float values | HTTP 200; dimensions=768; finite=true | PASS |
| inline-embeddings-l2 | POST /v1/embeddings with Authorization: Bearer <configured-inline-test-key> | L2 norm within 0.01 of 1.0 (normalized embedding) | L2 norm=0.999999995 | PASS |
| inline-embeddings-official-cosine | POST /v1/embeddings input hello world with Authorization: Bearer <configured-inline-test-key> | cosine against official google/embeddinggemma-2 reference >= 0.999000 | cosine=0.999995605 | PASS |
| inline-embeddings-matches-unauth-baseline | compare authenticated response with auth-disabled baseline for same input | HTTP 200 response body is byte-identical to unauthenticated baseline | byte_identical=true | PASS |
| inline-valid-response-no-key-echo | search authenticated 200 response headers/body for the configured key | configured key is never echoed in the response | key_echo=false | PASS |
| inline-service-log-no-plaintext-key | service stdout/stderr after startup and authenticated + rejected requests | log contains auth-enabled notice; no plaintext configured or supplied key | contains_auth_notice=true; contains_inline_key=false; log_bytes=2521 | PASS |
| inline-service-clean-shutdown | SIGTERM to --api-key service after requests | clean exit code 0 | exit code 0 | PASS |
| inline-shutdown-log-no-plaintext-key | complete --api-key service log after shutdown | no plaintext key anywhere in log | contains_inline_key=false; contains_wrong_key=false | PASS |

完整服务日志：[t10-service-auth.service-api-key.log](t10-service-auth.service-api-key.log)。

## 4. `--api-key-file` 按行加载 key 启动

key 文件内容依次为：注释行、空行、首尾带空格且 CRLF 结尾的 key 行、空行、注释行、第二把 key 行（末尾换行）。服务日志首行仅打印 `HTTP API key authentication enabled (2 keys; Authorization: Bearer; GET/HEAD /health remains public)`，不打印任何 key。两把 key 均能通过鉴权并得到与未启用基线逐字节一致的 200 编码结果；401 后正确凭据恢复 200。

| 用例 | 输入 | 预期 | 实际结果 | 判定 |
| --- | --- | --- | --- | --- |
| file-service-ready | ghost-ane-embed -m <gemma> ... --api-key-file <file with 2 keys + comments> | service becomes ready (public GET /health 200 ok while file-based auth is enabled) | ready=true | PASS |
| file-public-health-no-credentials | GET /health with no Authorization header (file auth enabled) | HTTP 200 {"status":"ok"} (llama-server compatible public probe) | HTTP 200; Content-Type: application/json; body={"status":"ok"} | PASS |
| file-embeddings-missing-credentials | POST /v1/embeddings headers=none (file auth enabled) | HTTP 401; WWW-Authenticate: Bearer; Content-Type: application/json; JSON error object; no key echo | HTTP 401; WWW-Authenticate: Bearer; Content-Type: application/json; body={"error":"missing or invalid API key"}; key_echo=false:yes | PASS |
| file-embeddings-wrong-credentials | POST /v1/embeddings with Authorization: Bearer <wrong-test-key> | HTTP 401; WWW-Authenticate: Bearer; Content-Type: application/json; JSON error object; no key echo | HTTP 401; WWW-Authenticate: Bearer; Content-Type: application/json; body={"error":"missing or invalid API key"}; key_echo=false:yes | PASS |
| file-props-missing-credentials | GET /props headers=none | HTTP 401; WWW-Authenticate: Bearer; Content-Type: application/json; JSON error object; no key echo | HTTP 401; WWW-Authenticate: Bearer; Content-Type: application/json; body={"error":"missing or invalid API key"}; key_echo=false:yes | PASS |
| file-embeddings-primary-valid-credentials | POST /v1/embeddings with Authorization: Bearer <file-primary-key> (after 401 rejections) | HTTP 200 (correct credentials restore access and encode) | HTTP 200; Content-Type: application/json; body_bytes=11012 | PASS |
| file-embeddings-primary-shape | POST /v1/embeddings with <file-primary-key> | HTTP 200; JSON data[0].embedding has 768 finite float values | HTTP 200; dimensions=768; finite=true | PASS |
| file-embeddings-primary-l2 | POST /v1/embeddings with <file-primary-key> | L2 norm within 0.01 of 1.0 (normalized embedding) | L2 norm=0.999999995 | PASS |
| file-embeddings-primary-official-cosine | POST /v1/embeddings input hello world with <file-primary-key> | cosine against official google/embeddinggemma-2 reference >= 0.999000 | cosine=0.999995605 | PASS |
| file-embeddings-primary-matches-unauth-baseline | compare file-primary authenticated response with auth-disabled baseline | HTTP 200 response body is byte-identical to unauthenticated baseline | byte_identical=true | PASS |
| file-embeddings-secondary-valid-credentials | POST /v1/embeddings with Authorization: Bearer <file-secondary-key> (second line of key file) | HTTP 200 (every key line in the file is accepted) | HTTP 200; Content-Type: application/json; body_bytes=11012 | PASS |
| file-embeddings-secondary-matches-unauth-baseline | compare file-secondary authenticated response with auth-disabled baseline | HTTP 200 response body is byte-identical to unauthenticated baseline | byte_identical=true | PASS |
| file-props-valid-credentials | GET /props with Authorization: Bearer <file-primary-key> | HTTP 200 with model metadata (file-loaded key grants access) | HTTP 200; Content-Type: application/json; body_bytes=1904 | PASS |
| file-valid-responses-no-key-echo | search all file-auth 200 response bodies for either configured key | no configured key is echoed in responses | key_echo=false | PASS |
| file-service-log-no-plaintext-key | service stdout/stderr after startup and primary/secondary/rejected requests | log contains auth-enabled notice with 2 keys; no plaintext key material | contains_auth_notice=true; contains_2_keys_notice=true; contains_file_primary=false; contains_file_secondary=false; log_bytes=2521 | PASS |
| file-service-clean-shutdown | SIGTERM to --api-key-file service after requests | clean exit code 0 | exit code 0 | PASS |
| file-shutdown-log-no-plaintext-key | complete --api-key-file service log after shutdown | no plaintext primary/secondary key anywhere in log | contains_file_primary=false; contains_file_secondary=false | PASS |

完整服务日志：[t10-service-auth.service-api-key-file.log](t10-service-auth.service-api-key-file.log)。

## 5. 常量时间比较与防泄露实现说明

- `src/http_auth.cpp` 的 `constant_time_equal` 将两输入按较长长度补齐后逐字节累积差异，不因内容提前返回；`HttpAuthMiddleware::authorize` 对全部已配置 key 依次比较并累积结果（不短路），缺失/错误/畸形凭据共用同一固定 401 JSON 错误体，避免凭据 oracle。
- `--api-key` 校验失败、未知 `--api-key*` 选项、未知选项附带的 `=value`、意外位置参数重复已配置 key 时均脱敏；`--api-key-file` 非法行只报告路径与行号，不打印该行内容。服务日志只含启用状态与 key 数量。
- HTTP 层保留请求头的原始重复项（规范化头名并去首尾空白），因此多个 `Authorization` 头不会被静默合并或取第一个，而是统一 401；响应可附加 `WWW-Authenticate: Bearer`（拒绝含 CR/LF 的头以防响应拆分）。
- 证据卫生：对 `docs/evidence` 检索合成 key 明文（inline/file primary/file secondary/wrong/非法行/未知选项/repeat 等）无任何命中。

## 6. 复现命令

```bash
# 配置与构建（模型目录仅作为测试输入；源码/CMake 不硬编码本机路径）
cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DGHOSTANE_GEMMA_COREML_DIR=/path/to/read-only/junmo-k-embeddinggemma-2-ane
cmake --build build -j

# 1) 单元测试（无模型依赖）
./build/http_auth_tests

# 2) 真实服务黑盒测试 + 机器可读证据刷新
#    先将预热缓存克隆到工单隔离目录（示例；共享预热缓存只读复用）
mkdir -p /path/to/t10-work && cp -cR /path/to/warm-main-cache /path/to/t10-work/cache
mkdir -p /tmp/ghostane-t10-home/tmp /tmp/ghostane-t10-tmp
HOME=/tmp/ghostane-t10-home CFFIXED_USER_HOME=/tmp/ghostane-t10-home TMPDIR=/tmp/ghostane-t10-tmp \
GHOSTANE_TEST_CACHE_DIR=/path/to/t10-work/cache GHOSTANE_TEST_HOME=/tmp/ghostane-t10-home \
GHOSTANE_T10_EVIDENCE_DIR="$PWD/docs/evidence" \
./build/http_auth_blackbox_tests ./build/ghost-ane-embed \
  /path/to/read-only/junmo-k-embeddinggemma-2-ane \
  tools/gemma_embedding_reference/references/google-embeddinggemma-2

# 3) 本工单定向 CTest（避免无关历史大黑盒）
HOME=/tmp/ghostane-t10-home CFFIXED_USER_HOME=/tmp/ghostane-t10-home TMPDIR=/tmp/ghostane-t10-tmp \
GHOSTANE_TEST_CACHE_DIR=/path/to/t10-work/cache GHOSTANE_TEST_HOME=/tmp/ghostane-t10-home \
ctest --test-dir build --output-on-failure \
  -R '^(http_auth|http_auth_blackbox|blackbox|embedding_http|model_metadata|gemma_cache|ane_quant|wemm_unit)$'
```

本次采集实际使用：二进制 `./build/ghost-ane-embed`、模型目录 `/Volumes/外挂/cache/gemma-coreml/junmo-k-embeddinggemma-2-ane`、隔离预热缓存 `/Volumes/外挂/cache/ghostane-t10-auth-work/cache`（克隆自 `/Volumes/外挂/cache/ghostane-wave5-main-cache`）、工作临时目录 `/tmp/ghostane-t10-home` 与 `/tmp/ghostane-t10-tmp`。

## 附：原始证据文件

- [t10-service-auth.json](t10-service-auth.json)：机器可读 68 项黑盒结果（逐项 name/input/expected/actual/passed，含参考模型 revision、二进制度量、缓存目录与生成时间；不含明文测试 key）。
- [t10-service-auth.blackbox-tests.txt](t10-service-auth.blackbox-tests.txt)：黑盒测试真实 stdout。
- [t10-service-auth.unit-tests.txt](t10-service-auth.unit-tests.txt)：182 项单元测试真实 stdout。
- [t10-service-auth.ctest.txt](t10-service-auth.ctest.txt)：定向 CTest 真实输出（8/8 passed）。
- [t10-service-auth.help.txt](t10-service-auth.help.txt)：`--help` 真实输出。
- 服务与启动失败原始日志：本目录 `t10-service-auth.service-*.log` 与 `t10-service-auth.startup-*.log`。
