# T25d WeMM 批量检索联验参考与外部采集工具

本目录是 T25d 的外部验收工具，不进入 `ghost-ane-embed` 运行时。

## 文件

- `generate_reference.py`：离线调用官方 `tencent/WeMM-Embedding-Omni-0.9B`（CPU FP32）的 `AutoProcessor.prepare()` 与 `AutoModel.forward(dimension=d)`，为固定语料 34 个 task/text 用例在 64/128/256/512/1024 五维生成 170 个独立参考向量。
- `references/WeMM-Embedding-Omni-0.9B-t25d/manifest.json`：模型 revision、官方 `prompts={}` 配置事实、临时测试 prompts 目录、语料、34 个 case 的 `input_ids`/真实 token 数、模型源文件 sha256。
- `references/WeMM-Embedding-Omni-0.9B-t25d/vectors.json`：按 `case -> dimension -> float vector` 保存的官方 FP32 参考。
- `collect_evidence.py`：外部采集器，启动真实 `ghost-ane-embed` 进程（先官方只读目录 `prompts={}`，再临时只读权重符号链接 + 测试 prompts 目录），通过公开 HTTP `/v1/embeddings` 逐项采集并与独立参考对照，输出 `docs/evidence/t25d-wemm-batch-retrieval.{md,json,responses.json}`、双服务日志、ioreg 与帮助文本。

## 语料与任务

- 10 个短文档（英文/中文/混合，含 Neural Engine、GDN、MRL、检索索引、情感分类、埃菲尔铁塔、酸面包等主题），5 个查询。
- 官方目录 `config_sentence_transformers.json` 声明 `prompts={}`：raw/query/document 都只使用原生用户轮模板 + `<embedding>`(248077)，不编造前缀。
- 临时测试 prompts（仅验收用，不是 provider 官方模板）：
  - `query`: `Retrieve relevant passages that answer the query.`
  - `document`: `Represent this document for retrieval.`
  - `Classification`: `Classify the following text.`
- 官方参考 case：`raw:<item>` 15 个；配置模板 case：`query:<query>` 5 个、`document:<doc>` 10 个、`classification:<doc>` 4 个；每个 case × 5 维。所有输入连同模板及末尾 `<embedding>` 均 ≤ 64 tokens（生成器逐一断言）。
- 检索：真实引擎仍对全部 10 文档与 5 查询做批次嵌入。严格排序对照包括两类：(1) manifest `retrieval` 声明的精选 5 文档索引（`d_ane,d_gdn,d_zh_multimodal,d_eiffel,d_bread`）× 3 查询（`q_ane,q_gdn,q_zh`）的 Top-3，该索引在所有 MRL 维度与两种任务模式下官方 FP32 参考的 Top-3/Top-4 余弦间隔 ≥0.086；(2) 全量 10 文档 × 5 查询的 Top-1，参考 Top-1/Top-2 余弦间隔 ≥0.18。两者均避免近并列引起的排序歧义；预期排序由官方参考向量计算，实际排序由真实引擎批量向量计算。

## 生成本地参考（离线，需官方只读模型与 Python venv）

```bash
HOME=/tmp/ghostane-t25d-home CFFIXED_USER_HOME=/tmp/ghostane-t25d-home TMPDIR=/tmp/ghostane-t25d-tmp \
  HF_HOME=/tmp/ghostane-t25d-home/hf PYTHONDONTWRITEBYTECODE=1 \
  /Volumes/外挂/cache/wemm-ref-venv/bin/python -B tools/t25d_reference/generate_reference.py \
  --model-dir /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official \
  --out tools/t25d_reference/references/WeMM-Embedding-Omni-0.9B-t25d
```

生成器拒绝覆盖已有目录；34 个 case × 5 维共 170 次官方 CPU FP32 forward。模型目录只读，不写权重或配置。

## 重放真实进程采集（仅在 ANE 独占窗口内）

```bash
HOME=/tmp/ghostane-t25d-home CFFIXED_USER_HOME=/tmp/ghostane-t25d-home TMPDIR=/tmp/ghostane-t25d-tmp \
  /Volumes/外挂/cache/wemm-ref-venv/bin/python -B tools/t25d_reference/collect_evidence.py \
  --exe ./build/ghost-ane-embed \
  --model-dir /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official \
  --reference-dir tools/t25d_reference/references/WeMM-Embedding-Omni-0.9B-t25d \
  --cache-dir /Volumes/外挂/cache/ghostane-t25d-cache \
  --evidence-dir docs/evidence \
  --prefix t25d-wemm-batch-retrieval
```

采集器按精确子进程句柄 SIGTERM 回收两个真实服务进程，记录退出码；仅在 ANE 资源空闲时重放。**不得与其它任务同时运行私有 ANE 进程。**
