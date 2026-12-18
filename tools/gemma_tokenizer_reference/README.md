# Gemma 分词官方参考与 T02 可复现证据

本目录保存 T02「Gemma 文本分词往返」的独立官方参考与真实原生进程实测证据。
运行时 `ghost-ane-embed` 完全为 C++20 原生实现，不需要 Python；Python 仅用于外部独立采集官方参考
（`generate_reference.py`，需要 `tokenizers==1.0.0`）与标准库复核脚本（`collect_evidence.py`）。

## 官方参考来源

- 模型: `google/embeddinggemma-2`
- revision: `f9972ac22e696a105c482202646979e33e4b5a1e`
- `tokenizer.json` sha256: `4d777ef5bdc1aa36227abdfb77c3e49e7b9c892d16e1b6bda41c393504828be4`
- `tokenizer_config.json` sha256: `17bd5d6e9364ca49a534e1502076593317c298d4a663623091ed45388f004874`
- 参考库: `tokenizers==1.0.0`（非运行时依赖）
- 对齐调用: `encode(text, add_special_tokens=add_special, encode_special_tokens=not parse_special)`、
  `decode(ids, skip_special_tokens=skip_special_tokens)`、`decode_tokens(ids, skip_special_tokens=False)`
- 本地只读权重源: `embeddinggemma-2-F16.gguf`（sha256 `0d4350867eddbb94af485501a3d07e9374c47779d88f8a39cd1abd6a8e2d0901`，
  557950240 bytes）；其内嵌 GGUF `tokenizer.ggml.*` 元数据的 262144 tokens、514906 merges、
  24 个 added/special tokens 已逐项核对与官方 `tokenizer.json` 完全一致（`tokenizer.ggml.model=gemma4`）。

## 文件

- `generate_reference.py`：从官方 `tokenizer.json` 生成 `cases.json` 与 `manifest.json`（仅在更新参考时使用）。
- `collect_evidence.py`：仅用 Python 标准库启动真实 `ghost-ane-embed -m <gguf>` 进程，逐项调用 HTTP
  `/tokenize`、`/detokenize`，并记录就绪语义、请求拒绝、缺资源/坏资源诊断；输出 `actual.json`、`report.md`、`service.log`。
- `references/google-embeddinggemma-2/`:
  - `manifest.json`：官方模型 revision、文件 sha256、生成器与用例计数。
  - `cases.json`：43 条 tokenize 输入与预期 ids/pieces、101 条 detokenize 输入与预期文本。
  - `actual.json`：真实原生进程逐项实际结果、输入/预期/实际对照与环境元数据（二进制/GGUF/cases 的 sha256、
    设备、源文件 size/mtime 只读检查）。
  - `report.md`：逐项写明输入、预期与实际结果的验收报告（含服务日志、拒绝与缺资源诊断）。
  - `service.log`：本次证据采集时真实服务的启动日志。

## 重新生成官方参考（外部独立采集）

官方文件需自行从 Hugging Face 固定 revision 取回并核对 sha256；脚本会校验文件哈希，不匹配即失败：

```bash
uv run --with tokenizers==1.0.0 python tools/gemma_tokenizer_reference/generate_reference.py \
  --tokenizer /path/to/tokenizer.json \
  --tokenizer-config /path/to/tokenizer_config.json \
  --out-dir tools/gemma_tokenizer_reference/references/google-embeddinggemma-2
```

## 重新采集真实进程证据

先按仓库根 README 构建 `build/ghost-ane-embed`，然后：

```bash
python3 tools/gemma_tokenizer_reference/collect_evidence.py \
  --binary build/ghost-ane-embed \
  --model /path/to/embeddinggemma-2-F16.gguf \
  --cases tools/gemma_tokenizer_reference/references/google-embeddinggemma-2/cases.json \
  --out-dir tools/gemma_tokenizer_reference/references/google-embeddinggemma-2
```

脚本仅依赖 Python 标准库，退出码 0 表示全部检查 PASS；不会修改源 GGUF 或官方文件。

## CTest 自动复核（无 Python 依赖）

```bash
cmake -S . -B build -DGHOSTANE_GEMMA_GGUF=/path/to/embeddinggemma-2-F16.gguf
cmake --build build -j
ctest --test-dir build --output-on-failure
```

`gemma_tokenizer_blackbox` 以真实服务进程的 CLI/HTTP 为统一入口，直接读取 `cases.json` 逐项比对，
覆盖中英文、特殊标记、空白、字节回退、`with_pieces`、`parse_special`、`skip_special_tokens` 与拒绝/诊断行为；
GGUF 路径未提供时测试打印 SKIP 并返回 77。
