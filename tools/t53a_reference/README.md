# T53a GGUF 跨后端保真与拒绝联验：外部参考与证据工具

本目录只含外部参考/证据工具，不参与引擎构建或运行时。`ghost-ane-embed`
运行时为零 Python 原生 C++/ObjC++；Python 仅用于外部独立 GGUF 清单/尺度扫描、
参考向量读取与证据采集。所有只读 GGUF 源位于仓库外 `/Volumes/外挂/cache/`
与只读 LM Studio 模型目录，采集器只读打开；派生拒绝副本仅写入 `TMPDIR` 稀疏
文件并在每次拒绝后删除。

## 文件

- `gguf_inventory.py`：独立 GGUF v2/v3 头/元数据/张量信息解析（struct+mmap），
  按 GGML 类型统计张量数、元素、块数、payload 字节，并实际扫描每个量化块的
  FP16 `d`/`dmin` 与 IQ4_XS `scales_h`/`scales_l`，记录 min/max、零/次正规/
  负/非有限计数。不导入引擎代码。
- `collect_evidence.py`：驱动真实 `ghost-ane-embed` CLI/HTTP 进程（串行单进程），
  逐源冷启动+热缓存启动，读取 `/health`、`/props`、`/v1/models`、`/v1/embeddings`，
  对照各源官方/同源 CPU FP32 参考，审计 conversion_report/manifest/index 的逐张量
  清单、`source_dtype`、cache key 与 `IndexSignature`，采集外部 IOReg 归属、负载/
  内存；随后在共享缓存根上用稀疏派生副本执行跨后端 CLI 拒绝，并在拒绝后启动真实
  有效进程验证缓存与向量恢复。
- `render_report.py`：把 `docs/evidence/t53a-gguf-cross-backend-fidelity.json`
  渲染为同前缀 Markdown。

## 只读源与外部参考

Gemma：
- F16：`/Volumes/外挂/lmstudio/models/unsloth/embeddinggemma-2-GGUF/embeddinggemma-2-F16.gguf`（官方只读源）
- BF16：`/Volumes/外挂/cache/gemma-gguf/embeddinggemma-2-BF16.gguf`（上游 `unsloth/embeddinggemma-2-GGUF`）
- F32：`/Volumes/外挂/cache/ghostane-t53a-gguf/embeddinggemma-2-F32.gguf`（本机外部只读 llama-quantize 从 F16 派生；上游无 F32 下载文件，派生文件已 chmod 444，不入库）
- Q8_0/Q2_K/Q3_K_M：`/Volumes/外挂/cache/gemma-gguf/` 下外部 llama-quantize 派生只读源
- UD-IQ4_K_XL / UD-Q6_K_XL：`/Volumes/外挂/cache/gemma-gguf-ud/` 下只读 UD 混合精度源

WeMM：`/Volumes/外挂/cache/wemm-gguf/manifest.json` 的 8 个正式源中选 7 个代表性源
（official-q6-k、official-q8-0、generated-bf16、generated-f16、generated-q2-k、
generated-q4-k-m、generated-q5-k-m），只读使用。

参考向量目录（均已入库）：
- Gemma 高精度源：`tools/gemma_embedding_reference/references/google-embeddinggemma-2`（官方 FP32 compute over BF16 checkpoint；门限 ≥0.999）
- Gemma Q8_0：`tools/t16a_reference/references/q8_0`
- Gemma Q2_K/Q3_K_M：`tools/t16b_reference/references/{q2_k,q3_k_m}`
- Gemma UD-IQ4_K_XL/UD-Q6_K_XL：`tools/t16c_reference/references/{ud_iq4_k_xl,ud_q6_k_xl}`
- WeMM：`tools/t26_reference/references/WeMM-Embedding-Omni-0.9B/gguf_cases.json`

## 生成只读 F32 派生源（外部工具，仅证据准备）

```sh
mkdir -p /Volumes/外挂/cache/ghostane-t53a-gguf
Q='/Users/ghost233/Library/Application Support/GhostModelDeck/engines/llama.cpp/v1.1.1/llama-quantize'
"$Q" --allow-requantize \
  /Volumes/外挂/lmstudio/models/unsloth/embeddinggemma-2-GGUF/embeddinggemma-2-F16.gguf \
  /Volumes/外挂/cache/ghostane-t53a-gguf/embeddinggemma-2-F32.gguf F32 4
chmod 444 /Volumes/外挂/cache/ghostane-t53a-gguf/embeddinggemma-2-F32.gguf
```

实际 F32 文件为 412 个 F32 + 1 个 F16（`per_layer_model_proj.weight`，llama-quantize 保留），
嵌入表 `token_embd.weight` 为 F32，`source_dtype=f32-gguf`。

## 离线预检（不启动引擎/不占 ANE）

```sh
HOME=/tmp/ghostane-t53a-home CFFIXED_USER_HOME=/tmp/ghostane-t53a-home TMPDIR=/tmp/ghostane-t53a-tmp \
  /usr/bin/python3 -B tools/t53a_reference/collect_evidence.py \
  --exe build/ghost-ane-embed --cache-root /Volumes/外挂/cache/ghostane-t53a-cache \
  --home-dir /tmp/ghostane-t53a-home --tmp-dir /tmp/ghostane-t53a-tmp \
  --out-dir docs/evidence --offline-only
```

## 真实进程采集（仅独占 ANE 窗口内执行）

```sh
rm -rf /Volumes/外挂/cache/ghostane-t53a-cache
HOME=/tmp/ghostane-t53a-home CFFIXED_USER_HOME=/tmp/ghostane-t53a-home TMPDIR=/tmp/ghostane-t53a-tmp \
  /usr/bin/python3 -B tools/t53a_reference/collect_evidence.py \
  --exe build/ghost-ane-embed --cache-root /Volumes/外挂/cache/ghostane-t53a-cache \
  --home-dir /tmp/ghostane-t53a-home --tmp-dir /tmp/ghostane-t53a-tmp \
  --out-dir docs/evidence --clean-cache
/usr/bin/python3 -B tools/t53a_reference/render_report.py \
  --json docs/evidence/t53a-gguf-cross-backend-fidelity.json \
  --out docs/evidence/t53a-gguf-cross-backend-fidelity.md
```

采集器只按精确 `Popen` PID terminate/wait/kill 自己的子进程，绝不使用宽泛 pkill。
