# GhostAneEmbed

以 ANE 为主的独立多模态嵌入原生服务（C++20 / Objective-C++，CMake）。
规格与决策见 [docs/specs/ane-embedding.md](docs/specs/ane-embedding.md)、[docs/adr/](docs/adr/) 与 [GLOSSARY.md](GLOSSARY.md)。

## 构建与运行

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build build -j
```

当前阶段已实现 T01 服务壳、T02 原生 Gemma 分词器、T03 EmbeddingGemma 2 单条短文本 Core ML / ANE 向量服务、T06 维度与索引签名、T07 EmbeddingGemma 2 长文本长度桶选择（至 8192 tokens、`-c/--ctx-size`、`--allow-truncate` 与默认超长拒绝）、T09b `-to/--timeout` 连接读写超时与恢复、T10 `--api-key` / `--api-key-file` 服务鉴权、T13a 自动编译与内容寻址缓存、T14 Gemma 原始 safetensors 零 Python 原生转换、T23 WeMM-Embedding-Omni-0.9B 私有 ANE 二十四层混合主干短文本向量服务、T28 `--ane-quant original`（默认）与显式 `fp16` 档位隔离，以及 T34 EmbeddingGemma 2 单图与图文联合服务（懒加载视觉塔、本地图片路径 / data URI、禁止远程下载）。

- `-m/--model <embeddinggemma-2-F16.gguf>`：只读加载 GGUF 元数据中的 `tokenizer.ggml.*` 词表与分词器（要求 `tokenizer.ggml.model=gemma4`），提供 `/tokenize`、`/detokenize`；未加载推理模型，`/health` 保持 `503 {"status":"not_loaded"}`，`/v1/embeddings` 返回 503。
- `-m/--model <model-dir>`：加载兼容的 EmbeddingGemma 2 Core ML 包与外置词表，提供真实 `POST /v1/embeddings`（单条 raw 文本；多函数包按上下文/实际 token 数选择 `embed_64` … `winl8192_b512` 长度桶，默认上限 8192 tokens）。目录需包含：
  - `EmbeddingGemma2Text.mlpackage`：fp16 ML Program、多函数包（至少含 `embed_64`，输入签名 `inputs_embeds[1,64,512]`、`global_bias/local_bias[1,1,64,64]`、`pool[8,64]` 均为 float16，输出 `embedding[8,768]` float32；更长长度桶函数按包内实际函数发现并懒加载，契约见下方 T07 小节）；
  - `embeddings.bf16`：262144 × 512 小端 BF16 外置嵌入表（268435456 字节）；
  - `tokenizer.json`：官方 EmbeddingGemma 2 tokenizer（BPE + byte fallback + `<bos>`/`<eos>` post-processor；vocab 262144、merges 514906、added 24）。
  可直接使用兼容的社区包 `junmo-k/embeddinggemma-2-ane` 的上述文件；源目录只读，不修改、不入库。
- `-mm, --mmproj <path>` 或模型目录内自动发现（`EmbeddingGemma2Vision.mlpackage` + `position_embeddings.f16`）：启用 EmbeddingGemma 2 图像/图文联合能力。视觉包为同一社区包的多函数 FP16 ML Program（`vision_70/140/280`，默认 `vision_280`，`MLComputeUnitsCPUAndNeuralEngine`）。启动时只加载文本塔与校验视觉资源是否存在；视觉塔在首次收到图片请求时按内容寻址缓存懒编译/加载（`vision_280`），图片序列使用同一文本多函数包的 `embed_512`（512-token bucket）并按需懒加载。没有视觉资源的模型目录仍以纯文本模式正常启动（`modalities=["text"]`），图片请求返回明确 HTTP 501；视觉资源可用时 `/props` 与 `/v1/models` 准确声明 `modalities=["text","image"]`，但启动日志保持 `gemma vision tower: state=lazy-unloaded`，直到首张图片请求才出现 `gemma vision tower ready: state=lazy-loaded` 与 `compute plan: function=vision_280`。
- 未传 `-m`：保持 T01 服务壳，`/health` 返回 503 `not_loaded`，`/tokenize`、`/detokenize` 与 `/v1/embeddings` 均返回 503。

T03 实际执行档位与设备：

- 权重/计算图：`junmo-k/embeddinggemma-2-ane` 的 fp16 ML Program（`compute_precision FLOAT16`），使用 `MLComputeUnitsCPUAndNeuralEngine`；`embed_64` 在 `cpuAndNeuralEngine` 计算计划下全部加权算子首选 `neural_engine`，并在运行时由 IOKit 记录 `ghost-ane-embed` 进程的 `H1xANELoadBalancerDirectPathClient` 客户端。
- 启动时自动准备编译缓存（T13a）：缓存根优先级严格为 `--cache-dir <dir>` > 环境变量 `GHOST_ANE_EMBED_CACHE_DIR` > 独立默认用户缓存 `$HOME/Library/Caches/GhostAneEmbed`（随后回退 passwd 主目录，最后 `/tmp/GhostAneEmbed`）；帮助文本与本节均列明该优先级，原始模型目录始终只读。
- `-to, --timeout <seconds>`：每个已接受 HTTP 连接的读写超时秒数（正整数 `1-86400`，默认 `600`，与 llama-server 默认一致；`-to` 与 `--timeout` 等价）。请求读取（请求头与请求体共用从 accept 起算的一个绝对截止时间，覆盖只发送半截头/半截 body 以及持续滴流但不空闲的慢读）或响应写出（从开始写响应起算的绝对截止时间，覆盖不读取响应导致 socket 发送缓冲填满的慢写）到达截止时间时，服务端记录 `http_server: connection timeout phase=...` 日志并主动关闭该连接、回收资源，不调用业务处理（请求读取超时）也不让慢连接无限期占用服务主循环；超时结束后下一条正常请求立即恢复编码。`0`、负数、小数、越界、非数字、缺值或重复传参均以退出码 2 报用法错误。
- 首次启动（缓存缺失）调用 `MLModel.compileModelAtURL` 一次，将编译产物与 `manifest.json` 原子发布到 `<cache-root>/coreml/<cache-key>/`。缓存键是内容寻址 SHA-256：覆盖只读源目录所有常规文件（含包内 `Manifest.json`、`model.mlmodel`、`weight.bin`、`embeddings.bf16`、`tokenizer.json`）的逐文件大小与内容 SHA-256 聚合指纹、模型名、功能名 `embed_64`、桶 `64` tokens、compute units `cpuAndNeuralEngine`、实际档位 `fp16`、请求模式 `requested_quant`（T28：`original`/`fp16`）与 OS 版本。
- 再次启动先校验 `manifest.json` 的格式、cache key、源指纹与文件清单、配置/档位/OS 及 artifact 每个文件的字节数与 SHA-256；校验通过（cache hit）直接从缓存加载，不调用 `compileModelAtURL`，也不改写 manifest/artifact。源或配置变化会选中新条目或触发失效重编译；缺失/损坏的 manifest 或 artifact、以及“manifest 有效但 Core ML 加载失败”的情况会带明确诊断安全重建（临时 staging 目录编译，原子替换 artifact 并 fsync+rename 写 manifest）；不可写缓存路径以非零退出并报告缓存路径与原因。
- 启动加载期间 `GET /health` 返回 `503 {"status":"loading"}`，`POST /v1/embeddings` 返回 `503 {"error":"model is loading"}`；加载完成后 `/health` 返回 `200 {"status":"ok"}`。
- 分词：raw 文本不自动添加任务前缀，按 `[<bos>] + encode(text, add_special_tokens=False) + [<eos>]` 形成输入序列；外置词表行按 `bf16 -> fp32 × √512 -> fp16` 写入 `inputs_embeds`。
- 向量：图内原生均值池化 + 投影 + L2 归一化，返回 768 维有限 float32；测试与证据对官方 `google/embeddinggemma-2` FP32 PyTorch 参考余弦 ≥ 0.999（实测最小 0.999984）。
- T03/T06 原始范围为短桶 `embed_64`（最多 64 tokens，含 `<bos>/<eos>`）；T07 已接入长文本长度桶至 8192 tokens、`-c/--ctx-size` 与 `--allow-truncate`（见下方 T07 小节）。超过有效上下文默认仍返回 400 并报告真实 token 数，绝不静默截断；仅在显式 `--allow-truncate` 时截断并把实际评估用量写入 `usage`。批量（T08）、messages、`--pack-only`（T13b）等仍在各自工单范围。

```bash
# T03 真实服务示例（模型目录与缓存可按实际路径替换）
# 缓存根优先级：--cache-dir > GHOST_ANE_EMBED_CACHE_DIR > $HOME/Library/Caches/GhostAneEmbed
./build/ghost-ane-embed -m /path/to/embeddinggemma-2-ane-dir \
  --host 127.0.0.1 --port 8080 --cache-dir /path/to/writable/cache
curl -s http://127.0.0.1:8080/v1/embeddings -H 'Content-Type: application/json' \
  -d '{"input":"hello world","encoding_format":"float"}'
```

## HTTP 接口

### HTTP 连接读写超时与恢复（T09b）

- `-to/--timeout` 由 CLI 传入 `HttpServer`，默认 `600` 秒；`--help` 与上文同时列明范围、默认值和退出码。
- 连接采用非阻塞 socket + `poll()` 绝对截止时间（`steady_clock`）：请求读取从连接被接受起计时，请求头和请求体共享同一截止时间，慢速逐字节发送也不能通过每次 `recv` 有新进展来延长占用；响应写出从开始发送时重新计时，整个响应共用同一截止时间。
- 到达截止时间：慢读连接在请求头/体阶段直接关闭（不调用处理函数、无响应体）并记录 `phase=request_headers` 或 `phase=request_body`；慢写连接中止写出、关闭连接回收资源并记录 `phase=response_write` 及 `bytes_sent` / `bytes_total`。日志均带 `timeout_s=<配置值>` 与 `elapsed_ms`。
- 正常请求不受影响：短请求在当前 `-to 1` 实测下编码约 4–13 ms；每个超时用例后紧接的 `POST /v1/embeddings` 均立即返回 200、768 维有限且 L2 归一化，与基线向量余弦为 1.0。逐项证据见 [docs/evidence/t09b-rw-timeout.md](docs/evidence/t09b-rw-timeout.md)。

### POST /v1/embeddings（T03 / T06 / T07）

请求 JSON：

```json
{"input": "raw text", "model": "embeddinggemma-2", "encoding_format": "float"}
```

- `input`：必填，纯文本为单个字符串（raw 输入，不自动加任务前缀）；字符串数组（批量）与 `messages` 返回 400；扁平图文对象与有序对象数组见下方 T34 扩展。
- **T34 扁平图文扩展**：`input` 可为扁平对象 `{"image": <source>, "text": <可选字符串>}`，或有序扁平对象数组（例如 `[{"text":"before"},{"image":...},{"text":"after"}]`）。`<source>` 仅接受本地图片文件路径或 `data:image/{png,jpeg,webp};base64,...` URI；`http://` 与 `https://` 远程 URL 在 HTTP 层直接 400 拒绝（`never downloads remote media`），`file://` 等其他 scheme 同样 400，损坏/缺失本地文件返回 400，拒绝后后续正常请求恢复。文本含 `<|image|>` 占位符时保持其位置；否则单图占位符追加在文本之后（仅图时为 `<|image|>`）。本单仅允许每请求一张图；多图、有序 `messages` 批次（T33）、交错多图（T35）、音频（T36）、视频（T37）明确 400 拒绝；超过 512 token 的图文输入明确 400，不静默截断。`dimensions` MRL 与 `encoding_format=float` 继续适用，`usage.prompt_tokens` 为实际评估行数（文本 token、特殊 token 与 image soft tokens 之和）。
- `model`：可选字符串；省略时响应模型为 `embeddinggemma-2`，显式提供时按 llama-server 语义回显。
- `encoding_format`：可选；默认且仅支持 `float`，`base64` 返回 400。
- `input_type`：可选；本单仅接受 `raw`，`query`/`document` 返回 400（不做自动任务前缀）。
- `dimensions`：可选整数，支持 EmbeddingGemma 2 的 MRL 维度 `128`、`256`、`512`、`768`；省略时默认 `768`。按官方规则保留原生向量的前 `d` 维并重新 L2 归一化（FP64 计算范数后输出 float32）。`0`、负数、`64`、`127`、`257`、`384`、`513`、`1024`、浮点（如 `128.0`、`256.5`）、字符串、布尔、`null`、数组/对象均明确返回 400，错误提及 `dimensions`；拒绝后后续合法请求仍正常 200。
- 未知字段、非法 JSON/字段类型返回 400；超过有效上下文（`-c/--ctx-size`，默认 `0` → 模型默认最大长度桶 8192；仅 `embed_64` 的原始转换包为 64）默认返回 HTTP 400，错误中给出真实 token 数、上下文上限与 `--allow-truncate` 提示；仅显式 `--allow-truncate` 时按 T07 截断策略处理并在 `usage` 报告实际评估 token 数。Gemma 成功响应还携带 `function`、`bucket_tokens`、`truncated`、`original_tokens` 可观测字段。
- 加载中/未加载返回 503；加载完成后成功返回 200：

```json
{
  "model": "embeddinggemma-2",
  "dimensions": 128,
  "normalization": "l2",
  "index_signature": "93a595e1…04c283",
  "object": "list",
  "usage": {"prompt_tokens": 4, "total_tokens": 4},
  "data": [{"object": "embedding", "index": 0, "embedding": [/* 128 finite floats */]}]
}
```

`usage.prompt_tokens == usage.total_tokens` 为模型实际评估的 token 数（含 `<bos>/<eos>`）；`data` 按输入顺序返回，当前单文本实现恰 1 项且 `data[0].index = 0`；`encoding_format=float` 响应对象不附加非标准 `encoding_format` 字段。响应顶层 `dimensions`、`normalization` 与 `index_signature` 标明该向量的输出维度与索引签名，客户端必须按 `index_signature` 判断索引能否混用。

CLI 兼容 `--embedding`、`--embeddings` 与省略该开关，三者行为一致；`--cache-dir <dir>` 指定编译缓存根，优先级严格为 `--cache-dir` > `GHOST_ANE_EMBED_CACHE_DIR` > 默认 `$HOME/Library/Caches/GhostAneEmbed`。帮助文本列明实际支持范围、缓存键绑定与 manifest/重建/诊断语义。

### 长文本长度桶、`-c/--ctx-size` 与 `--allow-truncate`（T07）

- **CLI 参数**：`-c, --ctx-size <n>` 设置 EmbeddingGemma 2 服务有效上下文上限（tokens）。`0` 为默认，取模型默认 = 包内实际可用的最大长度桶（社区多函数包为 `8192`；仅生成 `embed_64` 的 T14 原始转换包为 `64`）。显式值范围 `0-8192`，并不得大于包内最大可用桶，否则服务加载失败并给出清晰诊断。支持 `-c 64`、`-c=64`、`-c64`、`--ctx-size 64`、`--ctx-size=64`；缺值、负数、小数、非数字、超过 `8192` 或重复传参均为用法错误（退出码 2）。`--allow-truncate` 为无值开关，只在服务模式有效；与 `--self-check` / `--chunk-state-check` 组合时报错退出 2。WeMM 服务保持固定 64-token 短桶：只接受 `-c 0` / `-c 64`，明确拒绝 `--allow-truncate` 与其他 `-c` 值，不静默忽略。帮助文本列明范围、默认值、拒绝与截断口径。
- **长度桶契约**：启动只加载主函数 `embed_64`；同一 `EmbeddingGemma2Text.mlpackage` 内实际存在的其他受支持文本函数按需懒加载，并按精确函数名缓存各自 `MLModel` 句柄（首次加载记录 `gemma text bucket lazy-loaded: state=loaded function=… profile=fp16 compute_units=cpuAndNeuralEngine bucket_tokens=… slots=… artifact=… load_ms=…`）。它们共享同一个已编译 `.mlmodelc` 与缓存条目；缓存键/manifest 仍绑定启动主函数 `embed_64` / 桶 `64`（保持 T13a/T14/T28/T34 已有缓存兼容与档位隔离），不重复编译整个多函数包。

| 函数 | 桶 tokens | 槽数 `K` | 计划 | 输入契约（fp16 除输出；单条文本从 row 0 起放真实 token，其后行置零） |
| --- | ---: | ---: | --- | --- |
| `embed_64` | 64 | 8 | `packed_square` | `inputs_embeds[1,S,512]`、`global_bias[1,1,S,S]`、`local_bias[1,1,S,S]`（有效行对外 `-10000`，`local_bias` 另加 `|i-j|<=512`）、`pool[K,S]`（slot0 有效行为 `1/n`） |
| `embed_128` / `embed_256` / `embed_512` / `embed_768` / `embed_1024` / `embed_1280` | 128 / 256 / 512 / 768 / 1024 / 1280 | 8 / 8 / 16 / 24 / 32 / 40 | `packed_square` | 同上 |
| `winp1536_b512` / `winp2048_b512` | 1536 / 2048 | 48 / 64 | `packed_window` | `inputs_embeds[1,S,512]`、`global_bias[1,1,S,S]`、`band_bias[1,1,S,1536]`（row r 对应 key k=`floor(r/512)*512-512+c`；同序列且 `|r-k|<=512` 才允许）、`pool[K,S]` |
| `winl3072_b512` / `winl4096_b512` / `winl6144_b512` / `winl8192_b512` | 3072 / 4096 / 6144 / 8192 | 1 | `long_window` | `inputs_embeds[1,S,512]`、`band_bias[1,1,S,1536]`、`key_bias[1,1,1,S]`（k<n 为 0，否则 `-10000`）、`pool[1,S]`（有效行 `2^-10`，避免大 n 时 fp16 下溢，归一化中尺度抵消） |

- **选桶规则**：每个请求对 raw 文本分词得到真实模型 token 序列 `[<bos>] + encode(text) + [<eos>]`，选桶为覆盖实际评估 token 数的最小可用桶：`embed_64` 覆盖 1..64、`embed_128` 覆盖 65..128、`embed_256` 覆盖 129..256、`embed_512` 覆盖 257..512、`embed_768` 覆盖 513..768、`embed_1024` 覆盖 769..1024、`embed_1280` 覆盖 1025..1280、`winp1536_b512` 覆盖 1281..1536、`winp2048_b512` 覆盖 1537..2048、`winl3072_b512` 覆盖 2049..3072、`winl4096_b512` 覆盖 3073..4096、`winl6144_b512` 覆盖 4097..6144、`winl8192_b512` 覆盖 6145..8192。因 `<bos>/<eos>` 必在，实际最短可行输入为 2 tokens。`-c` 只限制实际评估 token 数；若上下文上限落在两桶之间（例如 `-c 100`、`-c 3000`），仍可使用大于上限但覆盖评估数的最小桶，超出评估数的模型行由 mask 屏蔽。
- **超长默认拒绝**：实际 token 数超过有效上下文（`-c`，默认 `0` → 模型最大桶 8192）时返回 HTTP 400，错误明确包含真实 token 数、有效上下文上限与 `--allow-truncate` 提示（例如 `input is too long: 8302 tokens exceeds the configured 8192-token context limit; start the service with --allow-truncate to explicitly truncate the input`），绝不静默截断、不返回向量；拒绝后后续合法请求正常恢复。
- **显式截断**：仅在服务启动带 `--allow-truncate` 时允许超长。截断策略保留 `<bos>` 与 `<eos>` 及前导正文前缀：上限 `C>=2` 时保留 `token_ids[0..C-2)` 再追加 `<eos>`，得到恰好 `C` 个模型实际评估 token（`C=1` 特例仅保留首个 `<bos>`）；截断后按评估数选桶并只对实际截断序列做一次模型推理。未超限输入保持原样且 `truncated=false`。
- **响应与用量**：Gemma 成功响应新增顶层可观测字段 `function`（实际执行的函数）、`bucket_tokens`（实际桶大小）、`truncated`（是否发生显式截断）、`original_tokens`（截断前真实 token 数）；`usage.prompt_tokens == usage.total_tokens ==` 实际评估 token 数（截断后为 `C`，而非截断前的原始数）。`/props` 与 `/v1/models` 新增 `max_context_length`、`length_buckets`（`[{function,tokens,slots,schedule}]` 按升序）、`allow_truncate`、`truncation_policy`（`reject-overlong` 或 `explicit-truncate-to-context-limit`）；`context_length` 为有效上下文；启动主函数 `function=embed_64` / `bucket_tokens=64` 保持兼容。`index_signature` 覆盖模型/维度/归一化/权重源指纹/档位，不变。
- **证据**：逐桶上下边界、官方参考余弦、真实进程拒绝/截断恢复、实际用量、设备与耗时见 [docs/evidence/t07-long-text-truncation.md](docs/evidence/t07-long-text-truncation.md)（机器可读 [t07-long-text-truncation.json](docs/evidence/t07-long-text-truncation.json)），官方长参考由 [generate_long_reference.py](tools/gemma_embedding_reference/generate_long_reference.py) 在仓库外 PyTorch FP32 CPU 采集，证据采集脚本 [collect_long_evidence.py](tools/gemma_embedding_reference/collect_long_evidence.py) 仅用标准库驱动真实服务。

### GET /props 与 GET /v1/models（T06）

就绪后返回实例唯一模型的能力描述；两个端点共享同一能力文档（`/v1/models` 包装为 `{"object":"list","data":[<能力文档>]}`，`data[0].id = embeddinggemma-2`），重复请求逐字节一致：

| 字段 | 含义 |
| --- | --- |
| `model` / `id` | `embeddinggemma-2`（单进程单模型） |
| `context_length` | 有效服务上下文（`-c/--ctx-size`）：`0` 默认取模型默认 = 包内最大可用桶；社区完整包默认 `8192`，仅 `embed_64` 的转换包为 `64` |
| `modalities` | `["text"]` |
| `output_dimensions` | 默认输出 `768` 维 |
| `mrl_dimensions` | `[128, 256, 512, 768]` |
| `normalization` | `l2` |
| `profile` / `compute_units` | 实际档位 `fp16` / `cpuAndNeuralEngine`（fp16 ML Program，启动主函数 `embed_64` + 按需懒加载长度桶） |
| `function` / `bucket_tokens` | 启动主函数/桶（`embed_64` / `64`）；每次请求实际执行的函数与桶见 `/v1/embeddings` 响应同名字段 |
| `max_context_length` | 模型包内实际可用的最大长度桶 tokens（完整包 `8192`；仅 `embed_64` 包 `64`） |
| `length_buckets` | 包内实际可用文本长度桶升序列表 `[{function,tokens,slots,schedule}]`（T07；完整 13 桶见 T07 小节） |
| `allow_truncate` / `truncation_policy` | 服务是否显式允许截断；`reject-overlong`（默认）或 `explicit-truncate-to-context-limit`（`--allow-truncate`） |
| `requested_quant` | 用户请求的 `--ane-quant` 模式：`original`（默认）或 `fp16`（T28） |
| `source_dtype` | 只读源实际数据类型：Gemma 为 `fp16-mlprogram+bf16-embedding-table`；WeMM 为 `bf16-safetensors` |
| `effective_profile` | 实际执行档位：Gemma 为 `fp16`；WeMM 为 `ane-fp16+cpu-fp32`（与 `profile` 同义并列报告） |
| `weight_conversion` | 源到执行的转换路线：Gemma `source-fp16-passthrough-no-requantization`；WeMM `bf16-source-to-required-ane-fp16-no-lower-bit-requant` |
| `weight_source_sha256` | 只读权重源聚合指纹（SHA-256，覆盖 Core ML 包 3 文件、`embeddings.bf16`、`tokenizer.json`） |
| `weight_source_files` | 上述 5 个只读源文件各自的 SHA-256 |
| `index_signature` | 默认 768 维的确定性 IndexSignature（SHA-256 hex） |
| `index_signature_preimage` | 默认签名的精确原文，便于独立复核 |
| `index_signatures` | 每个可选维度 `128/256/512/768` 对应的 IndexSignature |

签名口径（均以 `|` 连接，`SHA-256` 小写 hex）：

- 权重源聚合：`SHA256("GhostAneEmbed|weight-source-v1|" + 按相对路径字典序的 "label=sha256" 列表)` → `weight_source_sha256`。
- 单维度签名：默认 `original` 模式为 `SHA256("GhostAneEmbed|index-signature-v1|model=<model>|dimensions=<d>|normalization=<normalization>|weight_source_sha256=<aggregate>|profile=<profile>|compute_units=<compute_units>")`（v1 原文保持不变，兼容既有索引）；显式 `fp16` 模式追加 `|requested_quant=fp16` 后再取 SHA-256。模型、维度、归一化、权重源指纹、实际档位或请求模式任一变化都会改变签名；`/v1/embeddings` 响应携带本次请求维度的 `index_signature`。
- 就绪门控：未加载返回 HTTP 503 `{"status":"not_loaded","ready":false,...}`；加载中返回 HTTP 503 `{"status":"loading","ready":false,...}`；不会在未就绪时输出模型签名。非 GET 方法返回 405。

### POST /tokenize

请求 JSON：

```json
{"content": "hello world", "add_special": true, "parse_special": true, "with_pieces": false}
```

- `content`：必填字符串。
- `add_special`：可选布尔，默认 `true`；为 `true` 时按官方 post-processor 在首尾加入 `<bos>`/`<eos>`。
- `parse_special`：可选布尔，默认 `true`；为 `true` 时识别文本中的 added/special token；为 `false` 时把它们按普通文本走 BPE
  （对应官方 tokenizers 的 `encode_special_tokens=true` 语义）。
- `with_pieces`：可选布尔，默认 `false`；为 `true` 时返回 `{"id":N,"piece":"原始词表片段"}` 对象（片段为词表原文，
  如 `▁world`、`<bos>`、`<0xE5>`，与官方 `decode_tokens(ids, skip_special_tokens=false)` 一致）。
- 未知字段与错误类型返回 400，错误 JSON 为 `{"error":"..."}`。

响应：`{"tokens":[2,23391,1902,1]}` 或 `with_pieces=true` 时 `{"tokens":[{"id":2,"piece":"<bos>"}, ...]}`。

### POST /detokenize

请求 JSON：

```json
{"tokens": [2, 23391, 1902, 1], "skip_special_tokens": true}
```

- `tokens`：必填非负整数数组，每个 id 必须在 `[0, 262144)`；非整数、负数或越界 id 返回 400 并指明位置与值。
- `skip_special_tokens`：可选布尔，默认 `true`；`false` 时保留特殊标记原文（如 `<bos>hello<eos>`）。

响应：`{"content":"hello world"}`（JSON 转义；无效字节回退序列按官方解码器输出 U+FFFD）。

### 与 llama-server 默认值的差异（T02 约定）

字段名沿用 llama-server（`content`、`add_special`、`parse_special`、`with_pieces`、`tokens`、
`skip_special_tokens`），默认值按官方 EmbeddingGemma 2 tokenizer 对齐：

1. `/tokenize` 的 `add_special` 默认 `true`（llama-server 默认 `false`）；显式传 `false` 可省略自动 `<bos>/<eos>`。
2. `/detokenize` 新增 `skip_special_tokens`，默认 `true`（llama-server 无此开关且默认保留特殊标记），
   因此默认 `/tokenize` → `/detokenize` 可还原原文；显式传 `false` 则输出 `<bos>...<eos>`。
3. T02 的 `content` 仅接受字符串（非字符串返回 400）；未知字段严格拒绝（400 并给出字段名）。

### HTTP 鉴权（T10）

`--api-key <key>`（可重复）与 `--api-key-file <path>`（可与前者组合）在服务模式启用 API key 鉴权；两者都未提供时鉴权关闭，所有接口保持原有行为。`--api-key=<key>` 与 `--api-key-file=<path>` 的等号写法同样接受；`--api-key` 的独立取值不得以 `-` 开头（以 `-` 开头的 key 请用等号写法或文件）。key 必须是非空单 token，不含 ASCII 空白或控制字符。CLI 缺值、空值、非法值、重复 `--api-key-file` 以及非服务模式（`--self-check` / `--chunk-state-check`）使用这两个选项均以退出码 2 报错；key 值永不出现在 stderr、日志或 HTTP 响应中（`--api-key` 会保留在进程参数列表中，生产部署优先使用 `--api-key-file`）。

- **key 文件**：按行读取；每行去掉首尾空格/Tab/CR/LF，空行与首个非空白字符为 `#` 的行为注释忽略；每行一个非空单 token key。文件不存在、不可读、非普通文件（如目录）、无可用 key（空文件或仅注释）或某行含内部空白/控制字符时，服务在加载模型和监听端口前以退出码 1 失败；诊断只含路径与行号（非法行），绝不回显该行 key 或其他 key。
- **鉴权口径（llama-server 兼容子集）**：启用后，`GET /health` 与 `HEAD /health` 保持公开（不带凭据仍返回 200 `{"status":"ok"}`，加载期为 503）；其余全部路由（`POST /v1/embeddings`、`GET /props`、`GET /v1/models`、`POST /tokenize`、`POST /detokenize`、`GET /metrics` 及未知路径等）必须携带恰好一个 `Authorization: Bearer <key>` 头（scheme 大小写不敏感，凭据精确匹配任一已配置 key）。缺失凭据、错误凭据、非 Bearer scheme、空 token、重复 Authorization 头、`x-api-key` 或 `POST /health` 均返回 HTTP 401，含 `WWW-Authenticate: Bearer` 与固定 JSON 错误体 `{"error":"missing or invalid API key"}`；不区分缺失与错误凭据，不回显提供的或配置的 key，也不支持 `x-api-key`。401 后携带正确凭据的下一次请求恢复正常 200 并完成嵌入编码。
- **常量时间比较**：`src/http_auth.{h,cpp}` 逐字节累积差异、不按内容提前返回，并对全部已配置 key 依次比较；多 key 通过重复 `--api-key` 或 key 文件多行配置。
- **日志**：启动时仅打印启用状态与 key 数量（例如 `HTTP API key authentication enabled (1 key; Authorization: Bearer; GET/HEAD /health remains public)`），不记录任何 key。

```bash
# 推荐：从仅当前用户可读的文件加载 key（文件内容示例：# comment / key1 / key2）
./build/ghost-ane-embed -m /path/to/embeddinggemma-2-ane-dir \
  --cache-dir /path/to/cache --api-key-file /path/to/api-keys.txt
curl -s http://127.0.0.1:8080/v1/embeddings -H 'Authorization: Bearer <key>' \
  -H 'Content-Type: application/json' -d '{"input":"hello world","encoding_format":"float"}'
```

## 分词对齐与可复现证据

官方参考固定为 `google/embeddinggemma-2` revision `f9972ac22e696a105c482202646979e33e4b5a1e` 的
`tokenizer.json`（sha256 `4d777ef5…8be4`），由外部 `tokenizers==1.0.0` 生成预期；原生运行时不需要 Python。
T02 证据与重放方法见 [tools/gemma_tokenizer_reference/README.md](tools/gemma_tokenizer_reference/README.md)，
逐项输入/预期/实际结果见
[tools/gemma_tokenizer_reference/references/google-embeddinggemma-2/report.md](tools/gemma_tokenizer_reference/references/google-embeddinggemma-2/report.md)。

## T03 Gemma 单条文本向量证据

- 官方 PyTorch FP32 参考与用例：`tools/gemma_embedding_reference/references/google-embeddinggemma-2/`（9 条 raw 文本，含中文、代码、多语言、近 64 token 与恰好 64 token；参考模型 revision 同上，`model.safetensors` sha256 `197a3296…`）；采集与复核方法见 [tools/gemma_embedding_reference/README.md](tools/gemma_embedding_reference/README.md)。
- 真实服务逐项输入/预期/实际结果、加载 503→200、`--embedding`/`--embeddings`/省略开关、拒绝/恢复、Core ML compute plan 与运行期 IOKit ANE 客户端观测见 [docs/evidence/t03-gemma-single-embedding.md](docs/evidence/t03-gemma-single-embedding.md)（机器可读结果 [t03-gemma-single-embedding.json](docs/evidence/t03-gemma-single-embedding.json)）。
- 运行时严格零 Python 依赖；Python 仅用于外部官方参考采集与独立证据脚本。

## T06 维度与索引签名证据

- 官方 PyTorch FP32 MRL 参考：`tools/gemma_embedding_reference/references/google-embeddinggemma-2/mrl_cases.json`（9 条 raw 文本 × 4 维 `128/256/512/768`；768 维与 T03 `cases.json` 逐值一致），由外部验收环境运行 `tools/gemma_embedding_reference/generate_mrl_reference.py` 生成。
- 逐项输入/预期/实际结果（`/props`、`/v1/models` 全字段、未加载/加载中/就绪门控、36 项 MRL 向量有限值/L2 范数/官方余弦/响应签名、非法维度拒绝与恢复、重启确定性、源目录变化后签名变化、只读源哈希复核、compute plan 与运行期 ANE 观测）见 [docs/evidence/t06-dimensions-signature.md](docs/evidence/t06-dimensions-signature.md)（机器可读 [t06-dimensions-signature.json](docs/evidence/t06-dimensions-signature.json)）。
- 实测最小余弦：128 维 `0.999989870`、256 维 `0.999986831`、512 维 `0.999985529`、768 维 `0.999984094`，全部 ≥ `0.999`；L2 范数误差与截断关系均在 `1e-5` 内。
- 复现：`tools/gemma_embedding_reference/collect_mrl_evidence.py`（仅标准库，驱动真实 `ghost-ane-embed` 进程；运行时严格零 Python 依赖），命令示例见 [tools/gemma_embedding_reference/README.md](tools/gemma_embedding_reference/README.md)。

## T07 长文本与截断证据

- 官方 PyTorch FP32 CPU 长文本参考：`tools/gemma_embedding_reference/references/google-embeddinggemma-2/long_cases.json`（sha256 `a52bf745…cf67`，由外部验收 venv 运行 `tools/gemma_embedding_reference/generate_long_reference.py` 生成；同一官方模型 revision），覆盖 13 个文本函数桶的 26 个上下边界用例与 8302-token 超长输入的显式截断参考向量。
- 真实 `ghost-ane-embed` 进程逐项输入/预期/实际结果、`/props` 能力、各桶懒加载与热请求耗时、峰值 RSS、运行期 `ioreg` ANE 客户端/硬件节点、超长默认 400、`--allow-truncate` 实际用量、`-c 128` 拒绝/恢复与 CLI 非法参数见 [docs/evidence/t07-long-text-truncation.md](docs/evidence/t07-long-text-truncation.md)（机器可读 [t07-long-text-truncation.json](docs/evidence/t07-long-text-truncation.json)；服务日志与硬件快照为同前缀 `.service-*.log` / `.ane-ioreg-*.txt`）。
- 实测：26/26 边界正例全部通过；逐用例官方余弦最小 `0.999926665` ≥ `0.999`，最大 L2 范数误差 `9.76e-9`；逐桶最小余弦：`embed_64 0.999992633`、`embed_128 0.999993105`、`embed_256 0.999976210`、`embed_512 0.999968714`、`embed_768 0.999965071`、`embed_1024 0.999968237`、`embed_1280 0.999958667`、`winp1536_b512 0.999954380`、`winp2048_b512 0.999939835`、`winl3072_b512 0.999975108`、`winl4096_b512 0.999967819`、`winl6144_b512 0.999948519`、`winl8192_b512 0.999926665`。
- 口径实测：`-c 0` `/props.context_length=max_context_length=8192`；`-c 128` 接受恰好 128 tokens（`embed_128`）并对 129 tokens 返回 400；8302-token raw 输入 `/tokenize` 确认 8302、默认 `/v1/embeddings` 返回 400（含真实 8302、`8192-token` 与 `--allow-truncate` 提示、无向量），随后合法请求恢复；默认上下文加 `--allow-truncate` 截到 8192 评估 tokens（`winl8192_b512`，`usage=8192`、`original_tokens=8302`、`truncated=true`，对官方截断参考余弦 `0.999926665`）；`-c 128 --allow-truncate` 将 200 tokens 截为 128（`embed_128`，`usage=128`、`original_tokens=200`、`truncated=true`，对官方 `embed_128` upper-128 余弦 `0.999993843`）。
- 耗时与设备：同缓存热启动 `cache_decision=hit` / `compile_calls=0`，`validate_ms=208.488`、`load_ms=2184.149`、`total_ms=7574.045`，进程启动到 `/health` 200 墙钟 `7593.88 ms`（期间 503 loading）；12 个更长桶函数首次按需懒加载并复用同一 `.mlmodelc`，首次懒加载 `load_ms` 实测约 `1.8 s`（`embed_1280`）至 `60.4 s`（`embed_1024`）随函数与系统编译缓存状态而异；全部加载后代表性上边界输入热请求中位延迟 `4.46 ms`（`embed_64`）… `1075.13 ms`（`winl8192_b512`，8192 tokens）；服务 A 峰值常驻内存 `1712880 KiB ≈ 1672.7 MiB`；启动 `embed_64` 计算计划 7551 ops（4321 首选 neural_engine、权重 1.0），全部懒加载日志 `compute_units=cpuAndNeuralEngine profile=fp16`，运行期 `ioreg -l -w0 -r -c H1xANELoadBalancer` 命中 `pid <N>, ghost-ane-embed`（13 snippets），`H11ANEIn` 记录 16 ANE cores / h17 / FirmwareLoaded=Yes。
- 复现：外部验收 venv 运行 `generate_long_reference.py`、真实服务证据由 `tools/gemma_embedding_reference/collect_long_evidence.py`（仅标准库）采集；原生复核 `gemma_text_buckets_tests`、`cli_long_text_tests` 与 `gemma_long_text_blackbox`。详细命令与缓存/HOME 说明见 [tools/gemma_embedding_reference/README.md](tools/gemma_embedding_reference/README.md)。

## T13a Gemma 自动编译与缓存证据

- 缓存实现独立抽为 `src/coreml_cache.{h,cpp}`（缓存根解析、只读源指纹、cache key、manifest 序列化/校验、artifact 盘点、临时 staging 与原子发布），`src/gemma_embedding.mm` 仅接入校验命中/编译发布/加载决策与计时，避免与其他工单的权重重打包改动冲突。
- 原生单元测试 `gemma_cache_tests` 覆盖优先级、源文件/配置字段到 key 的绑定、manifest 往返、artifact 校验、原子替换与不可写路径诊断；真实进程黑盒测试 `gemma_cache_blackbox_tests` 覆盖冷启动 miss/compile、热启动 hit/load（无编译调用、缓存文件 inode/mtime/SHA 不变、冷热向量逐值一致）、`--cache-dir` / `GHOST_ANE_EMBED_CACHE_DIR` / 默认缓存根优先级、只读源临时副本改动后的新 key 重编译（旧条目不动）、manifest 元数据不匹配、损坏 manifest/artifact 安全重建、不可写路径诊断与只读源前后 SHA-256 不变。
- 逐项输入/预期/实际证据见 [docs/evidence/t13a-gemma-compile-cache.md](docs/evidence/t13a-gemma-compile-cache.md)（机器可读结果 [t13a-gemma-compile-cache.json](docs/evidence/t13a-gemma-compile-cache.json)）；采集与重放方法见 [tools/gemma_embedding_reference/README.md](tools/gemma_embedding_reference/README.md)。

## T34 Gemma 图文联合（单图 / 图文）

- 官方多模态参考：`tools/gemma_vision_reference/references/google-embeddinggemma-2/vision_cases.json`（7 条用例：PNG/JPEG/WebP 单图与图+文、显式 `<|image|>` 占位符位置；每条含 128/256/512/768 MRL 参考向量），由外部验收环境运行 `tools/gemma_vision_reference/generate_reference.py` 对 `google/embeddinggemma-2 @ f9972ac2…` FP32 CPU 官方 `AutoProcessor + AutoModel` 采集；引擎运行时零 Python 依赖。
- 图片解码与预处理：`src/image_decode.{h,mm}` 用 Apple ImageIO/CoreGraphics 解码本地 PNG/JPEG/WebP 与 `data:image/...;base64,...`，严格 base64/URI/路径校验，永不发起网络访问；`src/gemma_vision.{h,mm}` 独立承载预处理（官方等比 bicubic 缩放、16×16 patch、位置表向量、valid mask、9 宫格池化）、视觉塔懒加载与 `vision_280` 推理；`src/gemma_embedding.mm` 仅接入多模态序列装配（`<bos>` + 文本/占位展开 `<|image>` + image soft tokens + `<image|>` + `<eos>`）与 `embed_512` 懒加载调用。
- 逐项输入/预期/实际结果、懒加载前后日志、compute plan（`vision_280`：3801 ops，其中 2183 ops 首选 neural_engine，权重 1.0）、运行期 IOKit `H1xANELoadBalancerDirectPathClient` 观测、热缓存命中（`compile_calls=0`）、缺视觉资源时文本可用与 501 诊断、同图本地路径与 data URI 响应逐字节一致均见 [docs/evidence/t34-gemma-vision-text.md](docs/evidence/t34-gemma-vision-text.md) 与机器可读 [t34-gemma-vision-text.json](docs/evidence/t34-gemma-vision-text.json)，完整日志 `docs/evidence/t34-gemma-vision-text.service-*.log`。
- 实测最小余弦（对官方 FP32 参考，7 用例 × 768d 与 MRL 128/256/512）：`0.999854`（门限 `0.999`）；最大 L2 范数误差 `7.8e-9`；冷启动首次图片请求（含视觉 `vision_280` 懒编译/加载与 `embed_512` 懒加载）约 `76.2 s`，同缓存热启动首次图片请求（`vision_280` cache hit，仍懒加载）约 `2.77 s`。
- JPEG 说明：官方参考用 Pillow/torchvision 解码；ImageIO 对低质量/4:2:0 JPEG 的 IDCT/色度上采样细节与 libjpeg 不同，锐利边缘合成图上可能使余弦低于 0.999。正例 JPEG 夹具采用 4:4:4 高质量编码（quality=98），跨解码器官方模型余弦实测 `0.999898`；ImageIO 仍承担全部 JPEG 解码。边界：多图/交错（T35）、messages 批次（T33）、音频（T36）、视频（T37）、预加载/空闲释放（T39a/T39b）、长文本桶（T07）不在本单。

## WeMM 分块状态连续性（T21）

WeMM-Embedding-Omni-0.9B 的 CPU FP32 参考路径支持分块长序列执行：`--self-check`
可附加 `--chunk-size <tokens>` 用分块路径复跑黄金向量；`--chunk-state-check <cases.json>`
以每个请求全新的状态逐块跑显式 token 序列，跨块保持 18 层 GDN conv1d 状态缓冲/FP32
递推矩阵、RoPE 绝对位置偏移和 6 层全注意力 KV 缓存，并验证 64、512、2048、8192、
32768 token 长度边界、块边界对齐及连续请求之间状态彻底清空。示例：

```bash
./build/ghost-ane-embed -m /path/to/WeMM-Embedding-Omni-0.9B \
  --chunk-state-check tools/wemm_reference/cases/long-sequence.json \
  --chunk-sizes 512,3000 \
  --chunk-reference-dir tools/wemm_reference/references/WeMM-Embedding-Omni-0.9B-long-state \
  --self-check-output /tmp/t21-long.json
```

官方长序列参考由外部 `tools/wemm_reference` 的 `chunk-reference` / `chunk-compare`
采集和独立复核；原生引擎运行时零 Python 依赖。逐项证据见
[docs/evidence/t21-wemm-chunk-state.md](docs/evidence/t21-wemm-chunk-state.md)。

## WeMM-Embedding-Omni-0.9B 正式文本服务（T23）

`ghost-ane-embed -m <WeMM-0.9B-dir>` 自动识别 WeMM 模型目录（含 `config.json`、`model.safetensors`、`tokenizer.json`，且非 EmbeddingGemma 2 Core ML 包），单进程只服务这一个模型；`--embedding`、`--embeddings` 与省略开关行为一致。启动期间 `GET /health` 返回 `503 {"status":"loading"}`、`POST /v1/embeddings` 返回 `503 {"error":"model is loading"}`；全部 24 层主干 ANE kernel 准备完成后 `GET /health` 返回 `200 {"status":"ok"}`。

```bash
./build/ghost-ane-embed -m /path/to/WeMM-Embedding-Omni-0.9B \
  --host 127.0.0.1 --port 8080 --cache-dir /path/to/writable/cache
curl -s http://127.0.0.1:8080/v1/embeddings -H 'Content-Type: application/json' \
  -d '{"input":"hello world","encoding_format":"float"}'
```

- **执行分布**：24 层混合主干（18 层 GDN `linear_attention` + 6 层输出门控 `full_attention`）全部重型线性投影与 MLP 在真实私有 `AppleNeuralEngine.framework` 上执行：每层 4 个常驻 FP16 MIL 1×1 conv / IOSurface FP32 I/O kernel，共 96 个；同输入投影融合为 GDN `[qkv,z,b,a] 1024→8224`、全注意力 `[q,k,v] 1024→5120`、MLP `[gate,up] 1024→7168`，另有 GDN `out_proj 2048→1024`、全注意力 `o_proj 2048→1024` 与 MLP `down 3584→1024`。权重源为只读 BF16 safetensors，ANE 权重/计算档位为 FP16。
- **CPU FP32 辅助**：18 层 GDN 的状态递推（causal conv1d + SiLU、gated delta recurrence、gated RMSNorm/SiLU 门控）与 6 层全注意力核心（q/k RMSNorm、partial RoPE、GQA 输出门控 softmax）、层间 RMSNorm、残差、token embedding 只读 mmap 查表与最终 `bf16_prefix` 池化保持 CPU FP32；没有 CPU 冒充 ANE 的静默回退。
- **原生语义**：原生 `tokenizer.json` 分词器渲染 WeMM 用户轮模板并以 `<embedding>`（248077）结尾；默认 1024 维，按模型原生 `bf16_prefix` 做 bf16 精度 L2 归一化。
- **短文本契约**：本单仅实现 64 tokens 短桶（含模板与末尾 `<embedding>`）单条 raw 字符串。超过 64 tokens 返回 HTTP 400 并报告真实 token 数与上限，不静默截断；批量数组、`messages`、非 raw `input_type`、`dimensions`（MRL）、`base64` 编码、未知字段和非法 JSON 均显式 400 且不影响后续请求。`/tokenize`、`/detokenize` 在 WeMM 服务下显式返回 501（不冒充兼容）。
- **准备与缓存**：首次准备从只读源解宽/融合并写 `<cache-dir>/wemm-ane-fp16` 下的 96 个 FP16 权重 blob（约 949 MB）与 manifest；缓存键覆盖 `config.json` SHA-256、完整 `model.safetensors` SHA-256、fp16 实际档位、短桶长度与 `requested_quant`（`original`/`fp16`），索引文件名也按 `requested_quant` 区分，两种模式共享缓存根时各自独立、绝不串用；热启动按源文件 size/mtime 门禁核对 manifest（含 `requested_quant`）与全部 blob 大小后复用，跳过源权重读取、融合与整文件哈希；私有 ANE 内核仍在进程内动态加载/编译。`--cache-dir` 不可写时自动无损回退为无缓存准备。
- **数值**：官方三例 HTTP 向量均为有限 1024 维，L2 范数误差 ≤ 1.03e-4；对 T19 官方 PyTorch FP32 余弦最小 0.999880，对 T20 CPU FP32 余弦最小 0.999882（FP16 高精度源门限 0.999）。
- **私有接口不可用**：`GHOSTANE_ANE_LIBRARY_PATH` 指向缺失库或缺少 `_ANE*` 类的库时，真实服务进程以退出码 1 失败，stderr 点名 `stage=dlopen` / `stage=resolve_classes`、要求类与“never falls back to CPU”，不会记录 ready 或冒充正式 ANE 成功。`otool -L` 无 `AppleNeuralEngine` 链接，Core ML 与 T20/T22 路径不变。
- **证据与重放**：逐项输入/预期/实际、设备跟踪与命令见 [docs/evidence/t23-wemm-0.9b-text-service.md](docs/evidence/t23-wemm-0.9b-text-service.md)，机器可读结果见 [t23-wemm-0.9b-text-service.json](docs/evidence/t23-wemm-0.9b-text-service.json)；外部采集/独立复核工具见 [tools/wemm_serving_reference/README.md](tools/wemm_serving_reference/README.md)。
- **范围边界**：长上下文分块服务 T24、任务前缀 T25a、WeMM MRL 签名 T25b、批量 T25c、GGUF/MLX 打包 T26/T27 不在本单；媒体输入、生成与动态 MoE 不在本服务内。

## T28 原始权重与显式 FP16（`--ane-quant original` / `fp16`）

- **CLI 约定**：新增 `--ane-quant <mode>`，默认 `original`，支持显式 `fp16`；两者在服务启动、`GET /props`、`GET /v1/models` 与 `POST /v1/embeddings` 中均可区分查询。尚未实现的档位 `auto`、`w8a16`、`w8a8`、`w4a16` 明确报错退出（退出码 1，说明当前构建仅实现 `original` 与 `fp16`）；未知值、缺少值、重复选项与非服务模式（`--self-check` / `--chunk-state-check`）用法以退出码 2 报错；`--help` 与本节同步说明。
- **档位语义**：`original` 尽量保留源数值，只允许必需的反量化、布局转换与编译，不主动二次量化。Gemma 源本身是 fp16 ML Program + bf16 外部嵌入表，`original` 与显式 `fp16` 均直通源 fp16 图（实际档位 `fp16`，不二次量化）；WeMM 源是 bf16 safetensors，而私有 ANE kernel 权重为 FP16，因此两种模式都执行必需的 BF16→FP16 编码（`original` 不冒充未转换，不进一步做 W8A16/W8A8/W4A16）。请求模式由 `requested_quant` 明确区分，实际执行档位由 `effective_profile`/`profile` 报告，源类型由 `source_dtype` 报告，转换路线由 `weight_conversion` 报告。
- **缓存与签名隔离**：Core ML `CoreMlCacheConfig.requested_quant` 进入 cache key 与 manifest 校验；WeMM 的 `requested_quant` 进入缓存键、每模式独立 index 文件名与 manifest 校验。original 与 fp16 的缓存键、清单路径、blob 目录互不相同，热启动各命中自己的条目；把 original 清单的 `requested_quant` 改为 fp16 后，original 启动会判定清单不匹配并重建恢复，绝不串用。`IndexSignature` 对显式 fp16 追加 `|requested_quant=fp16`，original 保持原 v1 签名，二者 `/props`、`/v1/models`、`/v1/embeddings` 签名均不同。
- **数值与证据**：外部验收采集器逐项记录原始权重值域、BF16→FP16 最大绝对误差/均方根误差/溢出计数（Gemma 外部 `embeddings.bf16` 原始与 ×√512 输入路径；WeMM 文本主干 BF16 safetensors 及全 checkpoint 对照），Gemma 9 条与 WeMM 3 条官方参考向量余弦（均 ≥ 0.999）、original vs fp16 实测输出对照、缓存键/清单独立性、跨档位篡改恢复、非法档位退出码与只读源前后 SHA-256 不变。逐项输入/预期/实际见 [docs/evidence/t28-original-fp16.md](docs/evidence/t28-original-fp16.md)（机器可读 [t28-original-fp16.json](docs/evidence/t28-original-fp16.json)）；采集与重放方法见 [tools/t28_reference/README.md](tools/t28_reference/README.md)。

## T09b 读写超时与恢复证据

- 原生实现：`src/http_server.{h,cpp}` 以非阻塞 socket + `poll()` 绝对截止时间约束已接受连接的请求读取（头/体共享 accept 起算截止时间）与响应写出（响应开始起写算截止时间）；超时直接关闭并记录 `http_server: connection timeout phase=...`，下一条请求恢复。`src/cli.{h,cpp}` / `src/main.cpp` 接入 `-to/--timeout <seconds>`（默认 600，正整数 1–86400，非法/缺值/重复退出码 2）。
- 独立单元测试 `http_timeout_tests`（48 checks）覆盖 CLI 契约、进程内真实 loopback `HttpServer` 的半截头/半截 body/滴流慢读与 4 MiB 响应慢写截断恢复、以及挂有慢客户端时停止响应性（约 97 ms，不等待 60 s 超时）。
- 真实进程黑盒 `http_timeout_blackbox_tests`（25 checks，`-to 1`，只读模型源 + 预热缓存 `coreml cache decision=hit action=load compile_calls=0`）逐项记录基线编码、半截头/半截 body/滴流慢读、`/tokenize` 800 KB 大响应慢写与每次超时后紧接 `/v1/embeddings` 的恢复；实测各超时 `elapsed_ms=1000`，慢写 `bytes_sent=678428 < bytes_total=800120`，4 次恢复请求均 200、768 维有限、L2≈1、与基线余弦 1.0，耗时 4 ms。
- 逐项输入/预期/实际与复现命令见 [docs/evidence/t09b-rw-timeout.md](docs/evidence/t09b-rw-timeout.md)，机器可读记录 [t09b-rw-timeout.json](docs/evidence/t09b-rw-timeout.json)，原始输出见 [unit-tests](docs/evidence/t09b-rw-timeout.unit-tests.txt)、[blackbox](docs/evidence/t09b-rw-timeout.blackbox-tests.txt)、[ctest](docs/evidence/t09b-rw-timeout.ctest.txt)、[help](docs/evidence/t09b-rw-timeout.help.txt)、[env](docs/evidence/t09b-rw-timeout.env.txt)。

## T10 服务鉴权证据

- **逐项证据**：真实引擎进程 CLI/HTTP 的 68 项黑盒检查与 182 项纯单元检查全部通过（0 failures）。逐项输入、预期、实际结果、启动拒绝与 401 响应原文、服务日志见 [docs/evidence/t10-service-auth.md](docs/evidence/t10-service-auth.md)，机器可读结果见 [docs/evidence/t10-service-auth.json](docs/evidence/t10-service-auth.json)；原始 stdout 见 [unit-tests](docs/evidence/t10-service-auth.unit-tests.txt)、[blackbox-tests](docs/evidence/t10-service-auth.blackbox-tests.txt)、[ctest](docs/evidence/t10-service-auth.ctest.txt) 与 [help](docs/evidence/t10-service-auth.help.txt)。
- **实测要点**：未启用鉴权时 `/v1/embeddings` 无凭据返回 200，`/props`、`/v1/models`、`/tokenize` 均原样可用；`--api-key` 单 key 与 `--api-key-file`（注释、空行、CRLF、首尾空白、两行 key）启动下，缺失/错误/畸形凭据一律 HTTP 401（`WWW-Authenticate: Bearer` + 固定 JSON 错误体），401 后正确凭据恢复 200 完成编码；两把文件 key 均有效；`GET/HEAD /health` 公开 200。所有正例 768 维有限向量，L2 范数 0.999999995，对官方参考余弦 0.999995605，且启用鉴权后的响应与未启用基线逐字节一致。缺少/0 字节/仅注释/非法行 key 文件以退出码 1 启动失败，非法/缺值/空值 `--api-key` 与未知 `--api-key*` 选项以退出码 2 失败，错误输出与日志均无明文 key。
- **运行档位与缓存**：只读模型 `/Volumes/外挂/cache/gemma-coreml/junmo-k-embeddinggemma-2-ane`，预热缓存克隆到工单隔离目录（`compile_calls=0`、`decision=hit action=load`），实际 `requested_quant=original`、`profile=fp16`、`compute_units=cpuAndNeuralEngine`、`embed_64` 64-token 桶；T10 未改动计算路径或新增硬件档位，沿用既有 T03/T28/T34 ANE 证据。
- **复现**：`cmake -S . -B build -DGHOSTANE_GEMMA_COREML_DIR=<dir> && cmake --build build -j`；`./build/http_auth_tests`；`GHOSTANE_TEST_CACHE_DIR=<isolated-warm-cache> GHOSTANE_TEST_HOME=<writable-home> GHOSTANE_T10_EVIDENCE_DIR=<dir> ./build/http_auth_blackbox_tests ./build/ghost-ane-embed <gemma-dir> tools/gemma_embedding_reference/references/google-embeddinggemma-2`；完整命令、环境变量与退出码见证据文档。

## 测试

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DGHOSTANE_GEMMA_GGUF=/path/to/embeddinggemma-2-F16.gguf \
  -DGHOSTANE_GEMMA_COREML_DIR=/path/to/embeddinggemma-2-ane-dir
cmake --build build -j
ctest --test-dir build --output-on-failure
```

- `blackbox`：T01 CLI/就绪探针测试。
- `gemma_tokenizer_blackbox`：驱动真实服务进程，逐项比对官方 43 条 `/tokenize`、101 条 `/detokenize` 用例；未提供或找不到 GGUF 时显式报告 SKIP（返回码 77）。
- `embedding_http`：`/v1/embeddings` 请求校验、响应字段、usage、拒绝与错误分类的纯单元测试（不依赖模型）。
- `http_timeout`：T09b 纯单元测试（不依赖模型）：`-to/--timeout` 默认值/别名/边界/非法/缺值/重复退出码与 `--help`；进程内真实 loopback `HttpServer` 验证半截头、半截 body、无空闲滴流、阻塞大响应慢读/慢写的截止时间关闭、截断与前向恢复。
- `http_timeout_blackbox`：T09b 真实 `ghost-ane-embed` 进程黑盒验收：`-to 1` 热缓存启动、`/props` 实际档位、基线 `/v1/embeddings`、半截头/半截 body/滴流慢读与不读取大 `/tokenize` 响应的慢写均在约 1 s 由服务端主动结束，且每次超时后紧接的正常 `/v1/embeddings` 立即 200 并输出有效向量。模型目录通过 `-DGHOSTANE_GEMMA_COREML_DIR` 或 `GHOSTANE_GEMMA_COREML_DIR` 提供；只读复用预热编译缓存通过 `-DGHOSTANE_TIMEOUT_TEST_CACHE_DIR` 或 `GHOSTANE_TIMEOUT_TEST_CACHE_DIR` 提供；缺失模型目录时显式 SKIP（返回码 77）。`--evidence <json>` 可重放生成逐项输入/预期/实际证据。
- `http_auth`：T10 服务鉴权纯单元测试（不依赖模型）：常量时间比对、key token 校验、key 文件解析/错误与防回显、鉴权中间件关闭/启用/多 key/401 challenge/公开 `/health`、CLI `--api-key` / `--api-key-file` 解析与 `--help`。
- `http_auth_blackbox`：T10 真实服务进程黑盒验收：未启用鉴权、`--api-key` 单 key、`--api-key-file`（注释/空行/CRLF/首尾空白与多 key）三类启动，缺失/错误/非 Bearer/重复头/`x-api-key` 等 401 拒绝、401 后正确凭据恢复 200 编码、`GET/HEAD /health` 公开、官方参考余弦与未启用基线逐字节一致、缺/空/仅注释/非法行 key 文件与非法 CLI 启动失败、日志与错误输出无明文 key。模型目录通过 `-DGHOSTANE_GEMMA_COREML_DIR` / `GHOSTANE_GEMMA_COREML_DIR` 提供，缺失时 SKIP（返回码 77）；`GHOSTANE_TEST_CACHE_DIR` 指向隔离的可写预热缓存，`GHOSTANE_TEST_HOME` 指向隔离的可写 HOME/TMPDIR，`GHOSTANE_T10_EVIDENCE_DIR` 可选保存原始服务日志与证据 JSON。
- `model_metadata`：权重源指纹与 IndexSignature 独立 SHA-256 夹具、维度校验、MRL 截断重归一化、`/props`/`/v1/models` 能力文档与就绪门控的纯单元测试（不依赖模型）。
- `gemma_tokenizer_json`：原生 Gemma `tokenizer.json` 加载/BPE/诊断单元测试（合成夹具，不依赖模型）。
- `embedding_blackbox`：以真实服务进程驱动兼容 Core ML 包，逐项比对官方 T03/T06 参考向量（含 128/256/512/768 维官方 MRL 参考）、`/props`/`/v1/models` 能力与每维签名、非法维度拒绝与恢复、`/tokenize`、usage、`encoding_format=float`、`model` 回显、`--embedding`/`--embeddings`/省略开关、加载期元数据 503、就绪 200、超长/字段拒绝与恢复；未提供模型目录时 SKIP（返回码 77）。可用环境变量 `GHOSTANE_GEMMA_COREML_DIR` 指定模型目录，`GHOSTANE_TEST_CACHE_DIR` 复用编译缓存，`GHOSTANE_TEST_HOME` 指定子进程可写的 Core ML 缓存 HOME（本机沙箱建议设为 `/tmp/...` 可写路径，避免 Core ML 在沙箱内加载外部卷 HOME 失败）。
- `gemma_cache`：T13a 缓存纯单元测试（合成文件，不依赖模型目录或 Core ML）。
- `gemma_cache_blackbox`：T13a 真实服务进程黑盒验收；模型目录通过 `-DGHOSTANE_GEMMA_COREML_DIR=<dir>` 或 `GHOSTANE_GEMMA_COREML_DIR` 提供，未提供时 SKIP（返回码 77）。测试在隔离临时 HOME/缓存目录中运行并自行校验原始只读源前后 SHA-256 不变。
- `gemma_vision`：T34 纯单元测试（不依赖模型）：ImageIO/CoreGraphics 解码 PNG/JPEG/WebP、本地路径与 data URI 解码逐字节一致、HTTP 400 远程 URL/scheme/data URI 校验、严格 base64、目标缩放尺寸与预处理（patch/positions/valid/pool）、扁平对象/有序数组请求规范化、`-mm/--mmproj` CLI 解析、视觉资源解析（显式/自动/不完整回退纯文本）。
- `gemma_vision_blackbox`：T34 真实服务黑盒验收；`GHOSTANE_GEMMA_COREML_DIR` 提供模型目录且含视觉资源时运行（缺少视觉资源时 SKIP 77）。覆盖 `/props`、`/v1/models` 模态声明、启动懒加载状态与首图懒加载/缓存日志、7 条官方参考用例的本地路径/data URI/MRL 对照、远程 URL 与非法媒体拒绝/恢复、文本在视觉加载前后一致、热缓存命中、以及无视觉资源目录的纯文本可用性与 501 诊断。
- `ane_quant`：T28 档位枚举、解析/退出码分类、策略元数据、`requested_quant` 签名与 Core ML cache key/manifest 分离的无模型单元测试。
- `ane_quant_blackbox`：T28 真实服务进程黑盒验收，覆盖 EmbeddingGemma 2 Core ML 与 WeMM 0.9B 两条正式路径：CLI 非法/未知/缺失/重复档位退出码、默认 original 与显式 fp16 的 `/props`/`/v1/models`/`/v1/embeddings` 字段、官方参考向量、缓存键/清单独立、热启动各自命中、跨档位篡改清单拒绝与重建恢复、original vs fp16 实测输出和只读源不变；模型目录通过 `-DGHOSTANE_GEMMA_COREML_DIR` / `-DWEMM_MODEL_DIR`（或环境变量）提供，两个都缺失时 SKIP（返回码 77）。
- `wemm_unit`、`wemm_tokenizer`、`wemm_selfcheck`、`wemm_chunk_state`：T20/T21 WeMM CPU FP32 自检与分块状态回归（`WEMM_MODEL_DIR` 可选）。
- `wemm_ane_segment`：T22 离线自检，真实私有 ANE 后端运行 WeMM 0.9B 第 0 层 `in_proj_qkv` 投影，复用 T20 CPU FP32 GDN 递推，再在 ANE 运行 `out_proj`，核对段输出与 CPU/官方参考（cosine ≥ 0.999）、私有接口不可用诊断与 T20 隔离；报告与设备跟踪工具见 [docs/self-check.md](docs/self-check.md) 与 `tools/ane_trace/`。
- `wemm_serving`：T23 真实服务黑盒验收，自动识别 WeMM 目录，采样加载期 503 → 就绪 200、官方三例对 T19/T20 余弦 ≥ 0.999、原生长度/范数/usage、拒绝与恢复、冷/热缓存准备、`--embedding`/`--embeddings`/省略兼容、只读源和私有 ANE 不可用非零诊断；未提供 `WEMM_MODEL_DIR` 时显式 SKIP（返回码 77）。

T03 全量 CTest 输出示例见 [docs/evidence/t03-gemma-single-embedding.ctest.txt](docs/evidence/t03-gemma-single-embedding.ctest.txt)。
