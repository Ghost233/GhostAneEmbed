# GhostAneEmbed

以 ANE 为主的独立多模态嵌入原生服务（C++20 / Objective-C++，CMake）。
规格与决策见 [docs/specs/ane-embedding.md](docs/specs/ane-embedding.md)、[docs/adr/](docs/adr/) 与 [GLOSSARY.md](GLOSSARY.md)。

## 构建与运行

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build build -j
```

当前阶段已实现 T01 服务壳、T02 原生 Gemma 分词器、T03 EmbeddingGemma 2 单条短文本 Core ML / ANE 向量服务，以及 T23 WeMM-Embedding-Omni-0.9B 私有 ANE 二十四层混合主干短文本向量服务。

- `-m/--model <embeddinggemma-2-F16.gguf>`：只读加载 GGUF 元数据中的 `tokenizer.ggml.*` 词表与分词器（要求 `tokenizer.ggml.model=gemma4`），提供 `/tokenize`、`/detokenize`；未加载推理模型，`/health` 保持 `503 {"status":"not_loaded"}`，`/v1/embeddings` 返回 503。
- `-m/--model <model-dir>`：加载兼容的 EmbeddingGemma 2 Core ML 包与外置词表，提供真实 `POST /v1/embeddings`（单条 raw 文本，短桶 64 tokens）。目录需包含：
  - `EmbeddingGemma2Text.mlpackage`：fp16 ML Program、多函数包（至少含 `embed_64`，输入签名 `inputs_embeds[1,64,512]`、`global_bias/local_bias[1,1,64,64]`、`pool[8,64]` 均为 float16，输出 `embedding[8,768]` float32）；
  - `embeddings.bf16`：262144 × 512 小端 BF16 外置嵌入表（268435456 字节）；
  - `tokenizer.json`：官方 EmbeddingGemma 2 tokenizer（BPE + byte fallback + `<bos>`/`<eos>` post-processor；vocab 262144、merges 514906、added 24）。
  可直接使用兼容的社区包 `junmo-k/embeddinggemma-2-ane` 的上述文件；源目录只读，不修改、不入库。
- 未传 `-m`：保持 T01 服务壳，`/health` 返回 503 `not_loaded`，`/tokenize`、`/detokenize` 与 `/v1/embeddings` 均返回 503。

T03 实际执行档位与设备：

- 权重/计算图：`junmo-k/embeddinggemma-2-ane` 的 fp16 ML Program（`compute_precision FLOAT16`），使用 `MLComputeUnitsCPUAndNeuralEngine`；`embed_64` 在 `cpuAndNeuralEngine` 计算计划下全部加权算子首选 `neural_engine`，并在运行时由 IOKit 记录 `ghost-ane-embed` 进程的 `H1xANELoadBalancerDirectPathClient` 客户端。
- 启动时用 `MLModel.compileModelAtURL` 编译包并缓存到 `--cache-dir`（默认 `$HOME/Library/Caches/GhostAneEmbed`，可用 `GHOST_ANE_EMBED_CACHE_DIR` 覆盖）；缓存键覆盖包的 `Manifest.json`、`model.mlmodel`、`weight.bin` SHA-256、功能名、compute units 与系统版本。
- 启动加载期间 `GET /health` 返回 `503 {"status":"loading"}`，`POST /v1/embeddings` 返回 `503 {"error":"model is loading"}`；加载完成后 `/health` 返回 `200 {"status":"ok"}`。
- 分词：raw 文本不自动添加任务前缀，按 `[<bos>] + encode(text, add_special_tokens=False) + [<eos>]` 形成输入序列；外置词表行按 `bf16 -> fp32 × √512 -> fp16` 写入 `inputs_embeds`。
- 向量：图内原生均值池化 + 投影 + L2 归一化，返回 768 维有限 float32；测试与证据对官方 `google/embeddinggemma-2` FP32 PyTorch 参考余弦 ≥ 0.999（实测最小 0.999984）。
- 本单仅支持短桶 `embed_64`（最多 64 tokens，含 `<bos>/<eos>`）；超长输入返回 400 并报告真实 token 数，不静默截断。更长桶、批量、MRL、媒体输入与自动转换不在 T03 范围，对应请求显式 400 拒绝。

```bash
# T03 真实服务示例（模型目录与缓存可按实际路径替换）
./build/ghost-ane-embed -m /path/to/embeddinggemma-2-ane-dir \
  --host 127.0.0.1 --port 8080 --cache-dir /path/to/writable/cache
curl -s http://127.0.0.1:8080/v1/embeddings -H 'Content-Type: application/json' \
  -d '{"input":"hello world","encoding_format":"float"}'
```

## HTTP 接口

### POST /v1/embeddings（T03）

请求 JSON：

```json
{"input": "raw text", "model": "embeddinggemma-2", "encoding_format": "float"}
```

- `input`：必填，本单仅接受单个字符串（raw 输入，不自动加任务前缀）；字符串数组（批量）、对象、`messages` 返回 400。
- `model`：可选字符串；省略时响应模型为 `embeddinggemma-2`，显式提供时按 llama-server 语义回显。
- `encoding_format`：可选；默认且仅支持 `float`，`base64` 返回 400。
- `input_type`：可选；本单仅接受 `raw`，`query`/`document` 返回 400（不做自动任务前缀）。
- `dimensions`（MRL）、未知字段、非法 JSON/字段类型返回 400；超过 64 tokens 返回 400，错误中给出实际 token 数与短桶上限。
- 加载中/未加载返回 503；加载完成后成功返回 200：

```json
{
  "model": "embeddinggemma-2",
  "object": "list",
  "usage": {"prompt_tokens": 4, "total_tokens": 4},
  "data": [{"object": "embedding", "index": 0, "embedding": [/* 768 finite floats */]}]
}
```

`usage.prompt_tokens == usage.total_tokens` 为模型实际评估的 token 数（含 `<bos>/<eos>`）；`data` 按输入顺序返回，本单恰 1 项且 `data[0].index = 0`；`encoding_format=float` 响应对象不附加非标准 `encoding_format` 字段。

CLI 兼容 `--embedding`、`--embeddings` 与省略该开关，三者行为一致；`--cache-dir <dir>` 指定编译缓存根。帮助文本列明实际支持范围。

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
- **准备与缓存**：首次准备从只读源解宽/融合并写 `<cache-dir>/wemm-ane-fp16` 下的 96 个 FP16 权重 blob（约 949 MB）与 manifest；缓存键覆盖 `config.json` SHA-256、完整 `model.safetensors` SHA-256、fp16 档位与短桶长度。热启动按源文件 size/mtime 门禁核对 manifest 与全部 blob 大小后复用，跳过源权重读取、融合与整文件哈希；私有 ANE 内核仍在进程内动态加载/编译。`--cache-dir` 不可写时自动无损回退为无缓存准备。
- **数值**：官方三例 HTTP 向量均为有限 1024 维，L2 范数误差 ≤ 1.03e-4；对 T19 官方 PyTorch FP32 余弦最小 0.999880，对 T20 CPU FP32 余弦最小 0.999882（FP16 高精度源门限 0.999）。
- **私有接口不可用**：`GHOSTANE_ANE_LIBRARY_PATH` 指向缺失库或缺少 `_ANE*` 类的库时，真实服务进程以退出码 1 失败，stderr 点名 `stage=dlopen` / `stage=resolve_classes`、要求类与“never falls back to CPU”，不会记录 ready 或冒充正式 ANE 成功。`otool -L` 无 `AppleNeuralEngine` 链接，Core ML 与 T20/T22 路径不变。
- **证据与重放**：逐项输入/预期/实际、设备跟踪与命令见 [docs/evidence/t23-wemm-0.9b-text-service.md](docs/evidence/t23-wemm-0.9b-text-service.md)，机器可读结果见 [t23-wemm-0.9b-text-service.json](docs/evidence/t23-wemm-0.9b-text-service.json)；外部采集/独立复核工具见 [tools/wemm_serving_reference/README.md](tools/wemm_serving_reference/README.md)。
- **范围边界**：长上下文分块服务 T24、任务前缀 T25a、WeMM MRL 签名 T25b、批量 T25c、GGUF/MLX 打包 T26/T27 不在本单；媒体输入、生成与动态 MoE 不在本服务内。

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
- `gemma_tokenizer_json`：原生 Gemma `tokenizer.json` 加载/BPE/诊断单元测试（合成夹具，不依赖模型）。
- `embedding_blackbox`：以真实服务进程驱动兼容 Core ML 包，逐项比对官方参考向量、`/tokenize`、usage、`encoding_format=float`、`model` 回显、`--embedding`/`--embeddings`/省略开关、加载期 503、就绪 200、超长/字段拒绝与恢复；未提供模型目录时 SKIP（返回码 77）。可用环境变量 `GHOSTANE_GEMMA_COREML_DIR` 指定模型目录，`GHOSTANE_TEST_CACHE_DIR` 复用编译缓存，`GHOSTANE_TEST_HOME` 指定子进程可写的 Core ML 缓存 HOME。
- `wemm_unit`、`wemm_tokenizer`、`wemm_selfcheck`、`wemm_chunk_state`：T20/T21 WeMM CPU FP32 自检与分块状态回归（`WEMM_MODEL_DIR` 可选）。
- `wemm_ane_segment`：T22 离线自检，真实私有 ANE 后端运行 WeMM 0.9B 第 0 层 `in_proj_qkv` 投影，复用 T20 CPU FP32 GDN 递推，再在 ANE 运行 `out_proj`，核对段输出与 CPU/官方参考（cosine ≥ 0.999）、私有接口不可用诊断与 T20 隔离；报告与设备跟踪工具见 [docs/self-check.md](docs/self-check.md) 与 `tools/ane_trace/`。
- `wemm_serving`：T23 真实服务黑盒验收，自动识别 WeMM 目录，采样加载期 503 → 就绪 200、官方三例对 T19/T20 余弦 ≥ 0.999、原生长度/范数/usage、拒绝与恢复、冷/热缓存准备、`--embedding`/`--embeddings`/省略兼容、只读源和私有 ANE 不可用非零诊断；未提供 `WEMM_MODEL_DIR` 时显式 SKIP（返回码 77）。

T03 全量 CTest 输出示例见 [docs/evidence/t03-gemma-single-embedding.ctest.txt](docs/evidence/t03-gemma-single-embedding.ctest.txt)。
