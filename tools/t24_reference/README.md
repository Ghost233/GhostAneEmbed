# T24 WeMM 长上下文参考与服务验收工具

本目录是外部验收工具，不进入 `ghost-ane-embed` 运行时；引擎本身不依赖 Python。

## 文件

- `cases/long-text.json`：由 `generate_cases.py` 用官方 tokenizer 校验生成的确定性原始文本输入，覆盖 64/65/512/2048/8192/32768 原生用户轮模板 token 边界，以及
  `65→64`、`2048→512`、`8192→2048`、`32769→32768` 显式截断用例（最后一个超长文本默认策略拒绝；截断后评估序列与 `text-32768` 逐 token 相同）。
- `references/WeMM-Embedding-Omni-0.9B-long-text/`：独立官方 PyTorch FP32（CPU、SDPA、`use_cache=False`）长文本参考包，10 cases / 50 vectors（64/128/256/512/1024 MRL，`bf16_prefix`），包含 manifest、vectors.npz、evaluated_inputs.npz、vectors.json、report.md。
- `generate_cases.py`：外部官方 processor 生成并校验输入（仅验收环境使用 Python）。
- `collect_official.py`：外部官方 PyTorch 采集参考向量；`text-32769-truncated-32768` 与 `text-32768` 的评估 token 序列哈希相同，按 alias 复用其向量而不重复前向。
- `bench_ab.py`：同条件真实服务 A/B 基准（基线单缓冲 vs 双缓冲实验二进制，输出 client/server 延迟与峰值 RSS）。
- `capture_ioreg.py`：真实服务运行期 IORegistry 私有 ANE 归属采集（H1xANELoadBalancer 本进程客户端计数 + H11ANEIn 节点快照）。
- `build_evidence.py`：读取真实服务黑盒 `GHOSTANE_T24_EVIDENCE_DIR` 捕获的 raw HTTP 响应、records.jsonl 与服务日志，独立重算有限值、bf16 可表示、L2 范数、逐维余弦/最大绝对差，以及截断/块数与真实上下文元数据，输出 JSON 与 Markdown 汇总。

## 复现命令（仅验收环境使用 Python/numpy）

~~~bash
export HOME=/tmp/ghostane-t24-home CFFIXED_USER_HOME=/tmp/ghostane-t24-home TMPDIR=/tmp/ghostane-t24-tmp HF_HOME=/Volumes/外挂/cache/hf-home
PY=/Volumes/外挂/cache/wemm-ref-venv/bin/python
MODEL=/Volumes/外挂/cache/wemm-embedding-omni-0.9B-official

# 1. 重新生成并校验原始长文本 cases（可选；仓库已保留生成结果）
$PY tools/t24_reference/generate_cases.py --model-dir $MODEL --out tools/t24_reference/cases/long-text.json

# 2. 独立官方 PyTorch 长文本参考（清空输出目录后才能重跑）
PYTHONPATH=tools/wemm_reference $PY tools/t24_reference/collect_official.py \
  --model-dir $MODEL --cases tools/t24_reference/cases/long-text.json \
  --out tools/t24_reference/references/WeMM-Embedding-Omni-0.9B-long-text --dtype float32 --device cpu

# 3. 真实服务黑盒（私有 ANE，需要独占窗口）；可选 evidence 目录保存 raw 响应与日志
GHOSTANE_T24_EVIDENCE_DIR=/Volumes/外挂/cache/ghostane-t24-evidence ./build/wemm_long_context_blackbox_tests \
  ./build/ghost-ane-embed $MODEL tools/t24_reference/references/WeMM-Embedding-Omni-0.9B-long-text \
  /Volumes/外挂/cache/ghostane-t24-cache

# 4. 外部独立复核 raw HTTP 响应并产出证据 JSON/Markdown
$PY tools/t24_reference/build_evidence.py --evidence-dir /Volumes/外挂/cache/ghostane-t24-evidence \
  --reference-dir tools/t24_reference/references/WeMM-Embedding-Omni-0.9B-long-text \
  --cases tools/t24_reference/cases/long-text.json \
  --out-json docs/evidence/t24-wemm-long-context.json \
  --out-md docs/evidence/t24-wemm-long-context.external-verification.md
~~~

## 口径

- 引擎/真实服务运行时不使用 Python；上述脚本只用于外部参考采集与证据复核。
- 参考长文本由重复固定单元 + 精确 token 数填充构造；token 数由官方 tokenizer 与原生 3-token 前缀/2-token 后缀模板共同核对。
- 显式 `--allow-truncate` 的 WeMM 口径：保留 3-token 原生用户轮前缀与末尾 `<|im_end|>`、`<embedding>`，仅从尾部丢弃普通内容 token；输入已在上下文内不变（`truncated=false`）。
- 双缓冲实验：临时对 `src/ane_private.mm` 应用 `docs/evidence/t24-wemm-long-context.double-buffer.patch` 构建实验二进制后按 `bench_ab.py` 测量；正式源码与交付二进制保持单缓冲（实测未获稳定收益且驱动侧资源翻倍）。
- 精度门限：高精度 BF16 源 FP16 ANE 执行相对官方 PyTorch FP32 逐维余弦 >= 0.999；同时检查有限值、bf16 可表示和 L2 范数误差 <= 0.005。
