# T25a WeMM 输入任务语义外部验收工具

这些脚本只运行在验收 Python/numpy 环境（`/Volumes/外挂/cache/wemm-ref-venv/bin/python`），
不属于 `ghost-ane-embed` 运行时；运行时零 Python 依赖。真实服务只通过公开 CLI/HTTP 驱动。

## 官方事实

- 官方只读模型：`tencent/WeMM-Embedding-Omni-0.9B` @ `027287f57de3d701f73361bfd35a141c997ebd81`。
- `config_sentence_transformers.json` 的 `prompts={}`；官方 `modeling_st_wemm.py` / `processing_wemm_embedding.py` 只支持任意 `instruction`，没有固定 query/document 指令。
- 官方 `processor.prepare({"text", "instruction"})` 在 export 模式将 instruction 放在 user 内容前并以换行连接；只有临时测试 prompts 才会触发它。正式目录 raw/query/document 均使用原生模板加末尾 `<embedding>`，不编造前缀。

## 1. 独立官方 PyTorch FP32 参考（配置模板三例）

`generate_reference.py` 用官方 processor 的任意 `instruction` 路径与 FP32 CPU `AutoModel` 生成测试配置 `query` / `document` / `Classification` 三例向量，以及 57/64/66 token 预算的官方 `input_ids`；这些测试指令不是模型官方随附模板。

```bash
HOME=/tmp/ghostane-t25a-home CFFIXED_USER_HOME=/tmp/ghostane-t25a-home \
TMPDIR=/tmp/ghostane-t25a-tmp HF_HOME=/Volumes/外挂/cache/hf-home \
/Volumes/外挂/cache/wemm-ref-venv/bin/python tools/t25a_reference/generate_reference.py \
  --model-dir /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official \
  --out tools/t25a_reference/references/WeMM-Embedding-Omni-0.9B-t25a
```

生成器拒绝覆盖已有目录；重生成请先删除本任务的新参考目录。产物 `manifest.json` 记录模型文件 SHA-256、运行时版本、输入、官方 processor token ids 和 FP32 向量；`vectors.json` 是便于黑盒读取的向量映射。raw 官方参考复用 T19 已固定版本的 `tools/wemm_reference/references/WeMM-Embedding-Omni-0.9B/vectors.npz`（`text-en-basic__1024`）。

## 2. 真实进程逐项证据

`collect_evidence.py` 启动两段真实 `ghost-ane-embed` 进程：

1. 原始只读官方目录（`prompts={}`）验证 raw/query/document 一致、预渲染拆包、拒绝与恢复；
2. 临时目录：符号链接官方 `config.json` / `tokenizer.json` / `model.safetensors`，另写临时 `config_sentence_transformers.json`（三例测试 prompts），验证配置指令真实应用、nonempty 模板互异并匹配官方 FP32、幂等、冲突/未知值 400、57/64/66 token 预算与恢复。

服务使用独立临时缓存目录；可从预热缓存克隆（不写共享缓存）：

```bash
rm -rf /tmp/ghostane-t25a-cache /tmp/ghostane-t25a-home /tmp/ghostane-t25a-tmp
mkdir -p /tmp/ghostane-t25a-home /tmp/ghostane-t25a-tmp
cp -cR /Volumes/外挂/cache/ghostane-t23-cache /tmp/ghostane-t25a-cache
HOME=/tmp/ghostane-t25a-home CFFIXED_USER_HOME=/tmp/ghostane-t25a-home TMPDIR=/tmp/ghostane-t25a-tmp \
HF_HOME=/Volumes/外挂/cache/hf-home \
/Volumes/外挂/cache/wemm-ref-venv/bin/python tools/t25a_reference/collect_evidence.py \
  --exe ./build/ghost-ane-embed \
  --model-dir /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official \
  --t19-reference-dir tools/wemm_reference/references/WeMM-Embedding-Omni-0.9B \
  --t25a-reference-dir tools/t25a_reference/references/WeMM-Embedding-Omni-0.9B-t25a \
  --cache-dir /tmp/ghostane-t25a-cache \
  --evidence-dir docs/evidence --prefix t25a-wemm-task-semantics
```

输出 `docs/evidence/t25a-wemm-task-semantics.json`（机器可读逐项请求/响应/向量/判定）、`.md`（输入/预期/实际表）及 `.official-service.log` / `.configured-service.log`（真实服务 stderr，含准备、请求与末尾标记日志）。采集器只对自身启动的精确 PID 做 SIGTERM，超时才 SIGKILL 该 PID；临时配置目录随退出清理。

## 3. C++ 纯单测与真实进程黑盒

```bash
cmake --build build -j 8 --target wemm_task_prompt_tests wemm_task_blackbox_tests wemm_tokenizer_tests embedding_http_tests wemm_tests
./build/wemm_task_prompt_tests tests/fixtures/wemm_task_prompt_cases.json \
  /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official/tokenizer.json
./build/wemm_tokenizer_tests /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official/tokenizer.json \
  tests/fixtures/wemm_tokenizer_cases.json
./build/embedding_http_tests
./build/wemm_tests
./build/wemm_task_blackbox_tests ./build/ghost-ane-embed \
  /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official \
  tools/wemm_reference/references/WeMM-Embedding-Omni-0.9B \
  tools/t25a_reference/references/WeMM-Embedding-Omni-0.9B-t25a \
  /tmp/ghostane-t25a-cache
```

`wemm_task_prompt_tests` 的官方 token fixture 由官方 processor 生成；`wemm_task_blackbox_tests` 同样启动两段真实服务（官方目录 + 临时配置目录），不依赖 Python，检查逐项向量/usage/拒绝恢复、日志末尾标记计数与只读源不变。

