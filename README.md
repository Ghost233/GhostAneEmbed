# GhostAneEmbed

以 ANE 为主的独立多模态嵌入原生服务（C++20 / Objective-C++，CMake）。
规格与决策见 [docs/specs/ane-embedding.md](docs/specs/ane-embedding.md)、[docs/adr/](docs/adr/) 与 [GLOSSARY.md](GLOSSARY.md)。

## 构建与运行

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build build -j
```

T01/T02 阶段服务壳与原生 Gemma 分词器：

```bash
./build/ghost-ane-embed -m /path/to/embeddinggemma-2-F16.gguf --host 127.0.0.1 --port 8080
```

`-m/--model` 以只读方式读取 GGUF 元数据中的 `tokenizer.ggml.*` 词表与分词器
（要求 `tokenizer.ggml.model=gemma4`；当前支持 EmbeddingGemma 2 GGUF，不修改源文件）。
未传 `-m` 时保持 T01 服务壳：`/tokenize`、`/detokenize` 返回 503 并说明未加载分词器。
目录或非 GGUF 文件会给出明确诊断；T02 尚不支持直接读取 HF 目录的 `tokenizer.json`。

T02 仅加载分词器，尚未加载推理模型，因此 `GET /health` 仍返回 `503 {"status":"not_loaded"}`，
不冒充 T03 推理就绪。分词端点不截断输入，返回完整 token 列表供调用方判断是否超过上下文预算（Gemma 至 8192）。

## HTTP 接口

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
证据与重放方法见 [tools/gemma_tokenizer_reference/README.md](tools/gemma_tokenizer_reference/README.md)，
逐项输入/预期/实际结果见
[tools/gemma_tokenizer_reference/references/google-embeddinggemma-2/report.md](tools/gemma_tokenizer_reference/references/google-embeddinggemma-2/report.md)。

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

## 测试

```bash
cmake -S . -B build -DGHOSTANE_GEMMA_GGUF=/path/to/embeddinggemma-2-F16.gguf
cmake --build build -j
ctest --test-dir build --output-on-failure
```

- `blackbox`：T01 CLI/就绪探针测试。
- `gemma_tokenizer_blackbox`：驱动真实服务进程，逐项比对官方 43 条 `/tokenize`、101 条 `/detokenize` 用例
  （含中英文、特殊标记、空白、字节回退、`with_pieces`、`parse_special`/`skip_special_tokens` 开关），
  并覆盖缺资源/坏资源诊断与请求拒绝；未提供或找不到 GGUF 时该测试显式报告 SKIP（返回码 77）。
