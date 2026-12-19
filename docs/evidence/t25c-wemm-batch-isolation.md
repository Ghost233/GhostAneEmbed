# T25c WeMM 批量隔离证据（真实引擎进程）

- 工单：GhostAneEmbed #33 [T25c] WeMM 批量隔离（父项 Home Repo #13，用户故事 3）
- 采集时间（UTC）：2026-12-18T22:48:04.494430+00:00
- 工作目录：`/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t25c-wemm-batch-isolation`
- 主机：macOS-27.2.1-arm64-arm-64bit / arm64 / macOS 27.2.1
- 原生二进制：`4f0c11fb37a228cfe3b6b1c847ea7ddecc5540cb412cb2441e700fd2b1fb779a`（`/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t25c-wemm-batch-isolation/build/ghost-ane-embed`，C++/ObjC++ 引擎，运行时零 Python 依赖）
- 模型：`tencent/WeMM-Embedding-Omni-0.9B` @ `027287f57de3d701f73361bfd35a141c997ebd81`；只读源目录 `/Volumes/外挂/cache/wemm-embedding-omni-0.9B-official`
- 官方参考：`/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t25c-wemm-batch-isolation/tools/wemm_reference/references/WeMM-Embedding-Omni-0.9B`，manifest sha256 `a75caca29a49d4da63f9c602aaabb1349d92dfdfef4ef64c1c3b75193c071dac`，vectors.npz sha256 `436402c7afbea0f7342d96e9cc0e073eb335c3924220aa0ac677ab52f93f07fb`（外部 PyTorch 独立采集的 WeMM bf16_prefix 逐维参考）
- 外部环境：仅采集脚本使用 Python/numpy；`ghost-ane-embed` 运行时零 Python 依赖
- 机器可读主结果：`docs/evidence/t25c-wemm-batch-isolation.json`；原始 HTTP 请求/响应：`t25c-wemm-batch-isolation.responses.json`；服务日志：`t25c-wemm-batch-isolation.service.log`

## 输入版本、只读源指纹与配置

| 只读源文件 | 独立 SHA-256（标准库 hashlib） | /props 实际 | 结果 |
| --- | --- | --- | --- |
| `config.json` | `10311c0ed6d37e1f48528f5b16bcf23166bd9b26bbb0c1797747948bdf696939` | `10311c0ed6d37e1f48528f5b16bcf23166bd9b26bbb0c1797747948bdf696939` | PASS |
| `model.safetensors` | `31da1f3998c44fb90a5bcd4ae3be6c99ccfbaa96f36fb33f928cc52b91d93e34` | `31da1f3998c44fb90a5bcd4ae3be6c99ccfbaa96f36fb33f928cc52b91d93e34` | PASS |
| `tokenizer.json` | `40e444c744512f423da4c8443c47c21e22ff76056ba4e9796a81c04c13a9daf0` | `40e444c744512f423da4c8443c47c21e22ff76056ba4e9796a81c04c13a9daf0` | PASS |

- 权重源聚合指纹（独立 hashlib `GhostAneEmbed|weight-source-v1`）：`047f7b43bf7face5fafb4e1843cf5cebea9424c4f7e2e2f3767afc51831b4557`；/props 实际 `047f7b43bf7face5fafb4e1843cf5cebea9424c4f7e2e2f3767afc51831b4557`
- 只读源目录快照（条目/大小/mtime）服务前后一致：PASS
- 实际档位：`requested_quant=original`、`profile/effective_profile=ane-fp16+cpu-fp32`、`compute_units=privateANE+CPU`、`source_dtype=bf16-safetensors`、固定 64-token 短桶；单进程只服务 wemm-embedding-omni-0.9b
- /props 检查：model_id=PASS, profile_fields=PASS, mrl_dimensions=PASS, weight_source_files=PASS, weight_source_aggregate=PASS, index_signatures=PASS
- 实际准备/缓存启动：`ghost-ane-embed: wemm ANE trunk prepared: layers=24 (gdn=18 full_attention=6) kernels=96 profile=ane-fp16+cpu-fp32 bucket=64 output_dim=1024 tokenizer_load_ms=167.0 weight_prepare_ms=1141.3 ane_compile_ms=3491.0 ane_load_ms=542.1 total_prepare_ms=5801.2 peak_rss_mb=875.1 cache_hit=true cache_enabled=1 cache_status=hit cache_key=99ab552ea6a0f3ba45c39ff398c2f542e534c666be3913364b647da2a6461c03 cache_lookup_ms=8.0 weights_hash_ms=0.0 cache_read_ms=375.4 cache_write_ms=0.0 source_weights_sha256=31da1f3998c44fb90a5bcd4ae3be6c99ccfbaa96f36fb33f928cc52b91d93e34`
- 加载观测：首次 /health 503，loading 采样 218 次，就绪耗时 5838.7 ms；SIGTERM 退出码 0

## 契约与实现

- 真实引擎通过公开 CLI/HTTP 入口运行：`/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t25c-wemm-batch-isolation/build/ghost-ane-embed -m /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official --host 127.0.0.1 --port 52367 --cache-dir /private/tmp/ghostane-t25c-cache`
- 复用：T08/Gemma 的 `EmbeddingBackend::embed_raw_text_batch` 批量 HTTP 解析/保序/usage 求和/逐项输出校验框架；T25b 的 `dimensions` 校验与 bf16_prefix 响应透传；T23/T25b 的 WeMM 短桶分词、24 层主干与 `forward_short` 池化。
- 新增/调整：`embed_raw_text_batch` 透传已校验 MRL 维度；`WemmEmbeddingEngine` 声明支持字符串数组批量并覆写批量方法：整批持有单一推理互斥锁，先分词/校验全部样本（任一项超长/拒绝即整批拒绝并带失败下标，不进入任何前向、不返回部分向量），再逐条调用 `forward_short`；每次前向只使用本次调用新分配的 hidden/GDN conv+recurrence/attention 局部状态，18 层 GDN 与 6 层全注意力从零状态开始，24 层有状态计算不跨样本复用。HTTP 响应 `data[i].index=i`，`usage.prompt_tokens/total_tokens` 由后端逐条真实 token 数相加。

## 正例总览（真实 HTTP，逐项输入/预期/实际）

| case | 输入 | 请求维度 | HTTP | data 条数 | 期望真实 tokens | 实际 usage prompt/total | 与单条 max_abs_diff | 显式=1024 字节一致 | 结果 |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | --- | --- |
| one-element array equals single string | `hello world` | omitted | 200 | 1 | 7 | 7/7 | 0.000000000 | PASS（单元素响应与单条逐字节一致：PASS） | PASS |
| mixed lengths 7/11/24 + duplicate en at 0,3 (default 1024) | `hello world / 微信多模态嵌入模型 / GhostAneEmbed 在 Apple Sil... / hello world` | omitted | 200 | 4 | 49 | 49/49 | 0.000000000 | PASS | PASS |
| official mixed-length trio (7+11+24=42 tokens, default) | `hello world / 微信多模态嵌入模型 / GhostAneEmbed 在 Apple Sil...` | omitted | 200 | 3 | 42 | 42/42 | 0.000000000 | PASS | PASS |
| replacement/reorder/duplicate: target last, replaced neighbour | `微信多模态嵌入模型 / hello world` | omitted | 200 | 2 | 18 | 18/18 | 0.000000000 | PASS | PASS |
| replacement/reorder/duplicate: target middle, mixed-length neighbours | `GhostAneEmbed 在 Apple Sil... / hello world / 微信多模态嵌入模型` | omitted | 200 | 3 | 42 | 42/42 | 0.000000000 | PASS | PASS |
| replacement/reorder/duplicate: target first, replaced long neighbour | `hello world / GhostAneEmbed 在 Apple Sil...` | omitted | 200 | 2 | 31 | 31/31 | 0.000000000 | PASS | PASS |
| replacement/reorder/duplicate: duplicates at 0,1,3 with zh neighbour | `hello world / hello world / 微信多模态嵌入模型 / hello world` | omitted | 200 | 4 | 32 | 32/32 | 0.000000000 | PASS | PASS |
| dimensions=64 batch [en,zh,mixed,en] | `hello world / 微信多模态嵌入模型 / GhostAneEmbed 在 Apple Sil... / hello world` | 64 | 200 | 4 | 49 | 49/49 | 0.000000000 | PASS | PASS |
| dimensions=128 batch [en,zh,mixed,en] | `hello world / 微信多模态嵌入模型 / GhostAneEmbed 在 Apple Sil... / hello world` | 128 | 200 | 4 | 49 | 49/49 | 0.000000000 | PASS | PASS |
| dimensions=256 batch [en,zh,mixed,en] | `hello world / 微信多模态嵌入模型 / GhostAneEmbed 在 Apple Sil... / hello world` | 256 | 200 | 4 | 49 | 49/49 | 0.000000000 | PASS | PASS |
| dimensions=512 batch [en,zh,mixed,en] | `hello world / 微信多模态嵌入模型 / GhostAneEmbed 在 Apple Sil... / hello world` | 512 | 200 | 4 | 49 | 49/49 | 0.000000000 | PASS | PASS |
| dimensions=1024 batch [en,zh,mixed,en] | `hello world / 微信多模态嵌入模型 / GhostAneEmbed 在 Apple Sil... / hello world` | 1024 | 200 | 4 | 49 | 49/49 | 0.000000000 | PASS | PASS |
| omitted dimensions batch [en,zh,mixed,en] equals explicit 1024 | `hello world / 微信多模态嵌入模型 / GhostAneEmbed 在 Apple Sil... / hello world` | omitted | 200 | 4 | 49 | 49/49 | 0.000000000 | PASS（与显式 dimensions=1024 批次逐字节一致：PASS） | PASS |

### 逐样本明细（输入/预期/实际）

| batch | position | input id | input text | 预期单条基线与 tokens | 实际 index/object | 实际宽度 | 有限 | bf16 | L2 范数误差 | 官方余弦 | 与单条 max_abs_diff | 逐值相等 | 结果 |
| --- | ---: | --- | --- | --- | --- | ---: | --- | --- | ---: | ---: | ---: | --- | --- |
| one-element array equals single string | 0 | text-en-basic | `hello world` | same single-request vector at d=1024 / 7 | 0/embedding | 1024 | True | True | 0.000031164 | 0.999880200 | 0.000000000 | True | PASS |
| mixed lengths 7/11/24 + duplicate en at 0,3 (default 1024) | 0 | text-en-basic | `hello world` | same single-request vector at d=1024 / 7 | 0/embedding | 1024 | True | True | 0.000031164 | 0.999880200 | 0.000000000 | True | PASS |
| mixed lengths 7/11/24 + duplicate en at 0,3 (default 1024) | 1 | text-zh-basic | `微信多模态嵌入模型` | same single-request vector at d=1024 / 11 | 1/embedding | 1024 | True | True | 0.000102553 | 0.999906089 | 0.000000000 | True | PASS |
| mixed lengths 7/11/24 + duplicate en at 0,3 (default 1024) | 2 | text-mixed-short | `GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。` | same single-request vector at d=1024 / 24 | 2/embedding | 1024 | True | True | 0.000040831 | 0.999889236 | 0.000000000 | True | PASS |
| mixed lengths 7/11/24 + duplicate en at 0,3 (default 1024) | 3 | text-en-basic | `hello world` | same single-request vector at d=1024 / 7 | 3/embedding | 1024 | True | True | 0.000031164 | 0.999880200 | 0.000000000 | True | PASS |
| official mixed-length trio (7+11+24=42 tokens, default) | 0 | text-en-basic | `hello world` | same single-request vector at d=1024 / 7 | 0/embedding | 1024 | True | True | 0.000031164 | 0.999880200 | 0.000000000 | True | PASS |
| official mixed-length trio (7+11+24=42 tokens, default) | 1 | text-zh-basic | `微信多模态嵌入模型` | same single-request vector at d=1024 / 11 | 1/embedding | 1024 | True | True | 0.000102553 | 0.999906089 | 0.000000000 | True | PASS |
| official mixed-length trio (7+11+24=42 tokens, default) | 2 | text-mixed-short | `GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。` | same single-request vector at d=1024 / 24 | 2/embedding | 1024 | True | True | 0.000040831 | 0.999889236 | 0.000000000 | True | PASS |
| replacement/reorder/duplicate: target last, replaced neighbour | 0 | text-zh-basic | `微信多模态嵌入模型` | same single-request vector at d=1024 / 11 | 0/embedding | 1024 | True | True | 0.000102553 | 0.999906089 | 0.000000000 | True | PASS |
| replacement/reorder/duplicate: target last, replaced neighbour | 1 | text-en-basic | `hello world` | same single-request vector at d=1024 / 7 | 1/embedding | 1024 | True | True | 0.000031164 | 0.999880200 | 0.000000000 | True | PASS |
| replacement/reorder/duplicate: target middle, mixed-length neighbours | 0 | text-mixed-short | `GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。` | same single-request vector at d=1024 / 24 | 0/embedding | 1024 | True | True | 0.000040831 | 0.999889236 | 0.000000000 | True | PASS |
| replacement/reorder/duplicate: target middle, mixed-length neighbours | 1 | text-en-basic | `hello world` | same single-request vector at d=1024 / 7 | 1/embedding | 1024 | True | True | 0.000031164 | 0.999880200 | 0.000000000 | True | PASS |
| replacement/reorder/duplicate: target middle, mixed-length neighbours | 2 | text-zh-basic | `微信多模态嵌入模型` | same single-request vector at d=1024 / 11 | 2/embedding | 1024 | True | True | 0.000102553 | 0.999906089 | 0.000000000 | True | PASS |
| replacement/reorder/duplicate: target first, replaced long neighbour | 0 | text-en-basic | `hello world` | same single-request vector at d=1024 / 7 | 0/embedding | 1024 | True | True | 0.000031164 | 0.999880200 | 0.000000000 | True | PASS |
| replacement/reorder/duplicate: target first, replaced long neighbour | 1 | text-mixed-short | `GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。` | same single-request vector at d=1024 / 24 | 1/embedding | 1024 | True | True | 0.000040831 | 0.999889236 | 0.000000000 | True | PASS |
| replacement/reorder/duplicate: duplicates at 0,1,3 with zh neighbour | 0 | text-en-basic | `hello world` | same single-request vector at d=1024 / 7 | 0/embedding | 1024 | True | True | 0.000031164 | 0.999880200 | 0.000000000 | True | PASS |
| replacement/reorder/duplicate: duplicates at 0,1,3 with zh neighbour | 1 | text-en-basic | `hello world` | same single-request vector at d=1024 / 7 | 1/embedding | 1024 | True | True | 0.000031164 | 0.999880200 | 0.000000000 | True | PASS |
| replacement/reorder/duplicate: duplicates at 0,1,3 with zh neighbour | 2 | text-zh-basic | `微信多模态嵌入模型` | same single-request vector at d=1024 / 11 | 2/embedding | 1024 | True | True | 0.000102553 | 0.999906089 | 0.000000000 | True | PASS |
| replacement/reorder/duplicate: duplicates at 0,1,3 with zh neighbour | 3 | text-en-basic | `hello world` | same single-request vector at d=1024 / 7 | 3/embedding | 1024 | True | True | 0.000031164 | 0.999880200 | 0.000000000 | True | PASS |
| dimensions=64 batch [en,zh,mixed,en] | 0 | text-en-basic | `hello world` | same single-request vector at d=64 / 7 | 0/embedding | 64 | True | True | 0.000195361 | 0.999948537 | 0.000000000 | True | PASS |
| dimensions=64 batch [en,zh,mixed,en] | 1 | text-zh-basic | `微信多模态嵌入模型` | same single-request vector at d=64 / 11 | 1/embedding | 64 | True | True | 0.000419731 | 0.999957186 | 0.000000000 | True | PASS |
| dimensions=64 batch [en,zh,mixed,en] | 2 | text-mixed-short | `GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。` | same single-request vector at d=64 / 24 | 2/embedding | 64 | True | True | 0.000127305 | 0.999927040 | 0.000000000 | True | PASS |
| dimensions=64 batch [en,zh,mixed,en] | 3 | text-en-basic | `hello world` | same single-request vector at d=64 / 7 | 3/embedding | 64 | True | True | 0.000195361 | 0.999948537 | 0.000000000 | True | PASS |
| dimensions=128 batch [en,zh,mixed,en] | 0 | text-en-basic | `hello world` | same single-request vector at d=128 / 7 | 0/embedding | 128 | True | True | 0.000197561 | 0.999925958 | 0.000000000 | True | PASS |
| dimensions=128 batch [en,zh,mixed,en] | 1 | text-zh-basic | `微信多模态嵌入模型` | same single-request vector at d=128 / 11 | 1/embedding | 128 | True | True | 0.000366201 | 0.999936724 | 0.000000000 | True | PASS |
| dimensions=128 batch [en,zh,mixed,en] | 2 | text-mixed-short | `GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。` | same single-request vector at d=128 / 24 | 2/embedding | 128 | True | True | 0.000018264 | 0.999903184 | 0.000000000 | True | PASS |
| dimensions=128 batch [en,zh,mixed,en] | 3 | text-en-basic | `hello world` | same single-request vector at d=128 / 7 | 3/embedding | 128 | True | True | 0.000197561 | 0.999925958 | 0.000000000 | True | PASS |
| dimensions=256 batch [en,zh,mixed,en] | 0 | text-en-basic | `hello world` | same single-request vector at d=256 / 7 | 0/embedding | 256 | True | True | 0.000465464 | 0.999905722 | 0.000000000 | True | PASS |
| dimensions=256 batch [en,zh,mixed,en] | 1 | text-zh-basic | `微信多模态嵌入模型` | same single-request vector at d=256 / 11 | 1/embedding | 256 | True | True | 0.000168233 | 0.999920943 | 0.000000000 | True | PASS |
| dimensions=256 batch [en,zh,mixed,en] | 2 | text-mixed-short | `GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。` | same single-request vector at d=256 / 24 | 2/embedding | 256 | True | True | 0.000120378 | 0.999906222 | 0.000000000 | True | PASS |
| dimensions=256 batch [en,zh,mixed,en] | 3 | text-en-basic | `hello world` | same single-request vector at d=256 / 7 | 3/embedding | 256 | True | True | 0.000465464 | 0.999905722 | 0.000000000 | True | PASS |
| dimensions=512 batch [en,zh,mixed,en] | 0 | text-en-basic | `hello world` | same single-request vector at d=512 / 7 | 0/embedding | 512 | True | True | 0.000805384 | 0.999884404 | 0.000000000 | True | PASS |
| dimensions=512 batch [en,zh,mixed,en] | 1 | text-zh-basic | `微信多模态嵌入模型` | same single-request vector at d=512 / 11 | 1/embedding | 512 | True | True | 0.000056241 | 0.999913045 | 0.000000000 | True | PASS |
| dimensions=512 batch [en,zh,mixed,en] | 2 | text-mixed-short | `GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。` | same single-request vector at d=512 / 24 | 2/embedding | 512 | True | True | 0.000024808 | 0.999896570 | 0.000000000 | True | PASS |
| dimensions=512 batch [en,zh,mixed,en] | 3 | text-en-basic | `hello world` | same single-request vector at d=512 / 7 | 3/embedding | 512 | True | True | 0.000805384 | 0.999884404 | 0.000000000 | True | PASS |
| dimensions=1024 batch [en,zh,mixed,en] | 0 | text-en-basic | `hello world` | same single-request vector at d=1024 / 7 | 0/embedding | 1024 | True | True | 0.000031164 | 0.999880200 | 0.000000000 | True | PASS |
| dimensions=1024 batch [en,zh,mixed,en] | 1 | text-zh-basic | `微信多模态嵌入模型` | same single-request vector at d=1024 / 11 | 1/embedding | 1024 | True | True | 0.000102553 | 0.999906089 | 0.000000000 | True | PASS |
| dimensions=1024 batch [en,zh,mixed,en] | 2 | text-mixed-short | `GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。` | same single-request vector at d=1024 / 24 | 2/embedding | 1024 | True | True | 0.000040831 | 0.999889236 | 0.000000000 | True | PASS |
| dimensions=1024 batch [en,zh,mixed,en] | 3 | text-en-basic | `hello world` | same single-request vector at d=1024 / 7 | 3/embedding | 1024 | True | True | 0.000031164 | 0.999880200 | 0.000000000 | True | PASS |
| omitted dimensions batch [en,zh,mixed,en] equals explicit 1024 | 0 | text-en-basic | `hello world` | same single-request vector at d=1024 / 7 | 0/embedding | 1024 | True | True | 0.000031164 | 0.999880200 | 0.000000000 | True | PASS |
| omitted dimensions batch [en,zh,mixed,en] equals explicit 1024 | 1 | text-zh-basic | `微信多模态嵌入模型` | same single-request vector at d=1024 / 11 | 1/embedding | 1024 | True | True | 0.000102553 | 0.999906089 | 0.000000000 | True | PASS |
| omitted dimensions batch [en,zh,mixed,en] equals explicit 1024 | 2 | text-mixed-short | `GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。` | same single-request vector at d=1024 / 24 | 2/embedding | 1024 | True | True | 0.000040831 | 0.999889236 | 0.000000000 | True | PASS |
| omitted dimensions batch [en,zh,mixed,en] equals explicit 1024 | 3 | text-en-basic | `hello world` | same single-request vector at d=1024 / 7 | 3/embedding | 1024 | True | True | 0.000031164 | 0.999880200 | 0.000000000 | True | PASS |

## T25b 维度协同：五维逐样本基线与批次

| 维度 | 预期响应签名（独立 hashlib 前16位） | 批次数量 | 每项均等于该维度单条基线（max_abs_diff=0） | 每项 bf16 可表示/官方余弦≥0.999/范数误差≤0.005 | 结果 |
| ---: | --- | ---: | --- | --- | --- |
| 64 | `6576c169c254d5dc` | 4 | PASS | PASS | PASS |
| 128 | `65074b7eb93ee21b` | 4 | PASS | PASS | PASS |
| 256 | `c178b36ded29938a` | 4 | PASS | PASS | PASS |
| 512 | `c677ad8e15bf5c69` | 4 | PASS | PASS | PASS |
| 1024 | `efe0c60bcebf5293` | 4 | PASS | PASS | PASS |

## 单条基线（与 T25b 一致，逐项输入/预期/实际）

| case | 请求维度 | HTTP | 宽度 | 有限 | bf16 | L2 范数误差 | 官方余弦 | 期望/实际 tokens | 签名一致 | 结果 |
| --- | ---: | ---: | ---: | --- | --- | ---: | ---: | --- | --- | --- |
| text-en-basic | 1024 | 200 | 1024 | True | True | 0.000031164 | 0.999880200 | 7/7 | PASS | PASS |
| text-en-basic | 64 | 200 | 64 | True | True | 0.000195361 | 0.999948537 | 7/7 | PASS | PASS |
| text-en-basic | 128 | 200 | 128 | True | True | 0.000197561 | 0.999925958 | 7/7 | PASS | PASS |
| text-en-basic | 256 | 200 | 256 | True | True | 0.000465464 | 0.999905722 | 7/7 | PASS | PASS |
| text-en-basic | 512 | 200 | 512 | True | True | 0.000805384 | 0.999884404 | 7/7 | PASS | PASS |
| text-en-basic | 1024 | 200 | 1024 | True | True | 0.000031164 | 0.999880200 | 7/7 | PASS | PASS |
| text-zh-basic | 1024 | 200 | 1024 | True | True | 0.000102553 | 0.999906089 | 11/11 | PASS | PASS |
| text-zh-basic | 64 | 200 | 64 | True | True | 0.000419731 | 0.999957186 | 11/11 | PASS | PASS |
| text-zh-basic | 128 | 200 | 128 | True | True | 0.000366201 | 0.999936724 | 11/11 | PASS | PASS |
| text-zh-basic | 256 | 200 | 256 | True | True | 0.000168233 | 0.999920943 | 11/11 | PASS | PASS |
| text-zh-basic | 512 | 200 | 512 | True | True | 0.000056241 | 0.999913045 | 11/11 | PASS | PASS |
| text-zh-basic | 1024 | 200 | 1024 | True | True | 0.000102553 | 0.999906089 | 11/11 | PASS | PASS |
| text-mixed-short | 1024 | 200 | 1024 | True | True | 0.000040831 | 0.999889236 | 24/24 | PASS | PASS |
| text-mixed-short | 64 | 200 | 64 | True | True | 0.000127305 | 0.999927040 | 24/24 | PASS | PASS |
| text-mixed-short | 128 | 200 | 128 | True | True | 0.000018264 | 0.999903184 | 24/24 | PASS | PASS |
| text-mixed-short | 256 | 200 | 256 | True | True | 0.000120378 | 0.999906222 | 24/24 | PASS | PASS |
| text-mixed-short | 512 | 200 | 512 | True | True | 0.000024808 | 0.999896570 | 24/24 | PASS | PASS |
| text-mixed-short | 1024 | 200 | 1024 | True | True | 0.000040831 | 0.999889236 | 24/24 | PASS | PASS |

## 整批拒绝、失败下标与立即恢复（逐项输入/预期/实际）

| 拒绝输入 | HTTP | 实际 error | 实际 token 数 | 含 data 字段 | 拒绝日志（index/tokens/limit） | 立即发送合法批次恢复 | 恢复 HTTP | 恢复 max_abs_diff | 结果 |
| --- | ---: | --- | ---: | --- | --- | --- | ---: | ---: | --- |
| `overlong at index 0 (default)` | 400 | `batch element at index 0: input is too long: 85 tokens (native WeMM user-turn template plus trailing <embedding> marker) exceeds the 64-token short-text bucket; long-context chunked serving is not implemented in this build (no silent truncation)` | 85 | False | index=0,tokens=85,limit=64 | recovery-after:overlong at index 0 (default) | 200 | 0.000000000 | PASS |
| `overlong at index 1 (default)` | 400 | `batch element at index 1: input is too long: 85 tokens (native WeMM user-turn template plus trailing <embedding> marker) exceeds the 64-token short-text bucket; long-context chunked serving is not implemented in this build (no silent truncation)` | 85 | False | index=1,tokens=85,limit=64 | recovery-after:overlong at index 1 (default) | 200 | 0.000000000 | PASS |
| `overlong at index 2 (default)` | 400 | `batch element at index 2: input is too long: 85 tokens (native WeMM user-turn template plus trailing <embedding> marker) exceeds the 64-token short-text bucket; long-context chunked serving is not implemented in this build (no silent truncation)` | 85 | False | index=2,tokens=85,limit=64 | recovery-after:overlong at index 2 (default) | 200 | 0.000000000 | PASS |
| `overlong at index 2 (dimensions=64)` | 400 | `batch element at index 2: input is too long: 85 tokens (native WeMM user-turn template plus trailing <embedding> marker) exceeds the 64-token short-text bucket; long-context chunked serving is not implemented in this build (no silent truncation)` | 85 | False | index=2,tokens=85,limit=64 | recovery-after:overlong at index 2 (dimensions=64) | 200 | 0.000000000 | PASS |
| `non-string number at index 1` | 400 | `'input' string batch element at index 1 must be a string` | - | False | - | recovery-after:non-string number at index 1 | 200 | 0.000000000 | PASS |
| `null at index 2` | 400 | `'input' string batch element at index 2 must be a string` | - | False | - | recovery-after:null at index 2 | 200 | 0.000000000 | PASS |
| `object at index 3` | 400 | `'input' string batch element at index 3 must be a string` | - | False | - | recovery-after:object at index 3 | 200 | 0.000000000 | PASS |
| `empty array` | 400 | `'input' must not be an empty array` | - | False | - | recovery-after:empty array | 200 | 0.000000000 | PASS |
| `invalid batch dimensions=384` | 400 | `'dimensions' value 384 is not supported; supported dimensions are [64, 128, 256, 512, 1024]` | - | False | - | recovery-after:invalid batch dimensions=384 | 200 | 0.000000000 | PASS |
| `invalid batch input_type=query` | 400 | `batch element at index 0: 'input_type' 'query' is not supported by this backend; only 'raw' is supported (task prefixes are not implemented for this model)` | - | False | - | recovery-after:invalid batch input_type=query | 200 | 0.000000000 | PASS |
| `invalid batch prompt_name=query` | 400 | `batch element at index 0: 'prompt_name' is not supported by this backend; only 'raw' input is supported` | - | False | - | recovery-after:invalid batch prompt_name=query | 200 | 0.000000000 | PASS |
| `invalid batch encoding_format=base64` | 400 | `encoding_format 'base64' is not supported; only 'float' is supported` | - | False | - | recovery-after:invalid batch encoding_format=base64 | 200 | 0.000000000 | PASS |
| `malformed JSON batch` | 400 | `invalid JSON: expected JSON string at offset 1` | - | False | - | recovery-after:malformed JSON batch | 200 | 0.000000000 | PASS |

- 全部拒绝后最终单条请求恢复：HTTP 200，等于拒绝前单条基线：PASS，通过：PASS。
- 失败下标由服务日志确认：{'index': 0, 'tokens': 85, 'limit': 64, 'tokenize_ms': 0.115, 'total_ms': 0.115}, {'index': 1, 'tokens': 85, 'limit': 64, 'tokenize_ms': 0.084, 'total_ms': 0.084}, {'index': 2, 'tokens': 85, 'limit': 64, 'tokenize_ms': 0.076, 'total_ms': 0.076}, {'index': 2, 'tokens': 85, 'limit': 64, 'tokenize_ms': 0.101, 'total_ms': 0.101}

## 执行日志与隔离证据

- 日志检查：prepared_line_present=PASS, per_item_fresh_state_marker=PASS, all_dims_batch_logged=PASS, official_trio_summary_logged=PASS, every_forward_24_layers_96_kernels=PASS, rejected_indices_logged=PASS, rejected_real_token_counts_gt64_limit64=PASS, peak_rss_logged=PASS
- 每条成功前向日志确认 `ane_layers=24 ane_kernels=96` 且输出宽度为请求维度；批摘要确认 `isolation=fresh_zero_state_per_item gdn_layers=18 attention_layers=6`。
- 实际批次摘要日志（来自真实服务日志）：

```
wemm batch ok: samples=1 total_tokens=7 dim=1024 isolation=fresh_zero_state_per_item gdn_layers=18 attention_layers=6 tokenize_ms=0.037 total_ms=39.66 peak_rss_mb=875.1
wemm batch ok: samples=4 total_tokens=49 dim=1024 isolation=fresh_zero_state_per_item gdn_layers=18 attention_layers=6 tokenize_ms=0.115 total_ms=204.097 peak_rss_mb=875.1
wemm batch ok: samples=3 total_tokens=42 dim=1024 isolation=fresh_zero_state_per_item gdn_layers=18 attention_layers=6 tokenize_ms=0.163 total_ms=165.747 peak_rss_mb=875.1
wemm batch ok: samples=2 total_tokens=18 dim=1024 isolation=fresh_zero_state_per_item gdn_layers=18 attention_layers=6 tokenize_ms=0.063 total_ms=84.141 peak_rss_mb=875.1
wemm batch ok: samples=3 total_tokens=42 dim=1024 isolation=fresh_zero_state_per_item gdn_layers=18 attention_layers=6 tokenize_ms=0.115 total_ms=164.623 peak_rss_mb=875.1
wemm batch ok: samples=2 total_tokens=31 dim=1024 isolation=fresh_zero_state_per_item gdn_layers=18 attention_layers=6 tokenize_ms=0.082 total_ms=116.647 peak_rss_mb=875.1
wemm batch ok: samples=4 total_tokens=32 dim=1024 isolation=fresh_zero_state_per_item gdn_layers=18 attention_layers=6 tokenize_ms=0.068 total_ms=157.416 peak_rss_mb=875.1
wemm batch ok: samples=4 total_tokens=49 dim=64 isolation=fresh_zero_state_per_item gdn_layers=18 attention_layers=6 tokenize_ms=0.11 total_ms=200.528 peak_rss_mb=875.1
wemm batch ok: samples=4 total_tokens=49 dim=128 isolation=fresh_zero_state_per_item gdn_layers=18 attention_layers=6 tokenize_ms=0.118 total_ms=203.503 peak_rss_mb=875.1
wemm batch ok: samples=4 total_tokens=49 dim=256 isolation=fresh_zero_state_per_item gdn_layers=18 attention_layers=6 tokenize_ms=0.121 total_ms=201.77 peak_rss_mb=875.1
wemm batch ok: samples=4 total_tokens=49 dim=512 isolation=fresh_zero_state_per_item gdn_layers=18 attention_layers=6 tokenize_ms=0.118 total_ms=203.27 peak_rss_mb=875.1
wemm batch ok: samples=4 total_tokens=49 dim=1024 isolation=fresh_zero_state_per_item gdn_layers=18 attention_layers=6 tokenize_ms=0.107 total_ms=202.845 peak_rss_mb=875.1
wemm batch ok: samples=4 total_tokens=49 dim=1024 isolation=fresh_zero_state_per_item gdn_layers=18 attention_layers=6 tokenize_ms=0.115 total_ms=201.962 peak_rss_mb=875.1
wemm batch ok: samples=2 total_tokens=18 dim=1024 isolation=fresh_zero_state_per_item gdn_layers=18 attention_layers=6 tokenize_ms=0.055 total_ms=86.778 peak_rss_mb=875.1
wemm batch ok: samples=2 total_tokens=18 dim=1024 isolation=fresh_zero_state_per_item gdn_layers=18 attention_layers=6 tokenize_ms=0.043 total_ms=84.653 peak_rss_mb=875.1
wemm batch ok: samples=2 total_tokens=18 dim=1024 isolation=fresh_zero_state_per_item gdn_layers=18 attention_layers=6 tokenize_ms=0.026 total_ms=84.234 peak_rss_mb=875.1
wemm batch ok: samples=2 total_tokens=18 dim=64 isolation=fresh_zero_state_per_item gdn_layers=18 attention_layers=6 tokenize_ms=0.034 total_ms=84.891 peak_rss_mb=875.1
wemm batch ok: samples=2 total_tokens=18 dim=1024 isolation=fresh_zero_state_per_item gdn_layers=18 attention_layers=6 tokenize_ms=0.061 total_ms=84.435 peak_rss_mb=875.1
wemm batch ok: samples=2 total_tokens=18 dim=1024 isolation=fresh_zero_state_per_item gdn_layers=18 attention_layers=6 tokenize_ms=0.065 total_ms=84.167 peak_rss_mb=875.1
wemm batch ok: samples=2 total_tokens=18 dim=1024 isolation=fresh_zero_state_per_item gdn_layers=18 attention_layers=6 tokenize_ms=0.058 total_ms=84.536 peak_rss_mb=875.1
wemm batch ok: samples=2 total_tokens=18 dim=1024 isolation=fresh_zero_state_per_item gdn_layers=18 attention_layers=6 tokenize_ms=0.066 total_ms=86.053 peak_rss_mb=875.1
wemm batch ok: samples=2 total_tokens=18 dim=1024 isolation=fresh_zero_state_per_item gdn_layers=18 attention_layers=6 tokenize_ms=0.064 total_ms=86.769 peak_rss_mb=875.1
wemm batch ok: samples=2 total_tokens=18 dim=1024 isolation=fresh_zero_state_per_item gdn_layers=18 attention_layers=6 tokenize_ms=0.069 total_ms=85.311 peak_rss_mb=875.1
wemm batch ok: samples=2 total_tokens=18 dim=1024 isolation=fresh_zero_state_per_item gdn_layers=18 attention_layers=6 tokenize_ms=0.065 total_ms=85.565 peak_rss_mb=875.1
wemm batch ok: samples=2 total_tokens=18 dim=1024 isolation=fresh_zero_state_per_item gdn_layers=18 attention_layers=6 tokenize_ms=0.06 total_ms=84.381 peak_rss_mb=875.1
wemm batch ok: samples=2 total_tokens=18 dim=1024 isolation=fresh_zero_state_per_item gdn_layers=18 attention_layers=6 tokenize_ms=0.073 total_ms=83.704 peak_rss_mb=875.1
```

## 性能 / 设备记录（同条件实测）

- 准备与缓存启动：`ghost-ane-embed: wemm ANE trunk prepared: layers=24 (gdn=18 full_attention=6) kernels=96 profile=ane-fp16+cpu-fp32 bucket=64 output_dim=1024 tokenizer_load_ms=167.0 weight_prepare_ms=1141.3 ane_compile_ms=3491.0 ane_load_ms=542.1 total_prepare_ms=5801.2 peak_rss_mb=875.1 cache_hit=true cache_enabled=1 cache_status=hit cache_key=99ab552ea6a0f3ba45c39ff398c2f542e534c666be3913364b647da2a6461c03 cache_lookup_ms=8.0 weights_hash_ms=0.0 cache_read_ms=375.4 cache_write_ms=0.0 source_weights_sha256=31da1f3998c44fb90a5bcd4ae3be6c99ccfbaa96f36fb33f928cc52b91d93e34`；就绪墙钟 5838.7 ms。
- 峰值内存：prepared `peak_rss_mb=875.1`；批摘要最大 `peak_rss_mb=875.1`。
- 逐项 forward_ms / total_ms 分布（真实 `wemm request ok` 日志）：单条与批量逐项分别统计。

| 类别 | 指标 | 数量 | min | mean | p50 | p95 | max |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| batch item | batch_item_forward | 69 | 36.780 | 47.006 | 40.642 | 79.914 | 81.038 |
| batch item | batch_item_total | 69 | 36.786 | 47.038 | 40.648 | 79.965 | 81.115 |
| single | single_item_forward | 18 | 38.154 | 63.407 | 52.916 | 98.239 | 137.885 |
| single | single_item_total | 18 | 38.246 | 63.486 | 52.969 | 98.452 | 137.918 |

| 批次 | 样本 | 真实 tokens | 维度 | 服务 batch total_ms | HTTP wall_ms | 有效 tokens/s | 有效 samples/s | 每项 forward_ms | 每项 tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| one-element array equals single string | 1 | 7 | 1024 | 39.660 | 40.279 | 176.5 | 25.21 | 39.540 | 7 |
| mixed lengths 7/11/24 + duplicate en at 0,3 (default 1024) | 4 | 49 | 1024 | 204.097 | 205.001 | 240.1 | 19.60 | 38.785, 47.570, 79.733, 37.551 | 7, 11, 24, 7 |
| official mixed-length trio (7+11+24=42 tokens, default) | 3 | 42 | 1024 | 165.747 | 166.617 | 253.4 | 18.10 | 38.462, 46.691, 80.096 | 7, 11, 24 |
| replacement/reorder/duplicate: target last, replaced neighbour | 2 | 18 | 1024 | 84.141 | 84.907 | 213.9 | 23.77 | 46.167, 37.698 | 11, 7 |
| replacement/reorder/duplicate: target middle, mixed-length neighbours | 3 | 42 | 1024 | 164.623 | 165.500 | 255.1 | 18.22 | 81.038, 37.655, 45.539 | 24, 7, 11 |
| replacement/reorder/duplicate: target first, replaced long neighbour | 2 | 31 | 1024 | 116.647 | 117.332 | 265.8 | 17.15 | 37.077, 79.314 | 7, 24 |
| replacement/reorder/duplicate: duplicates at 0,1,3 with zh neighbour | 4 | 32 | 1024 | 157.416 | 158.269 | 203.3 | 25.41 | 37.414, 36.780, 46.031, 36.784 | 7, 7, 11, 7 |
| dimensions=64 batch [en,zh,mixed,en] | 4 | 49 | 64 | 200.528 | 201.081 | 244.4 | 19.95 | 37.575, 47.080, 78.475, 36.942 | 7, 11, 24, 7 |
| dimensions=128 batch [en,zh,mixed,en] | 4 | 49 | 128 | 203.503 | 204.110 | 240.8 | 19.66 | 37.789, 47.309, 81.016, 36.912 | 7, 11, 24, 7 |
| dimensions=256 batch [en,zh,mixed,en] | 4 | 49 | 256 | 201.770 | 202.972 | 242.9 | 19.82 | 37.050, 48.476, 78.690, 37.034 | 7, 11, 24, 7 |
| dimensions=512 batch [en,zh,mixed,en] | 4 | 49 | 512 | 203.270 | 203.982 | 241.1 | 19.68 | 37.216, 46.571, 80.035, 39.055 | 7, 11, 24, 7 |
| dimensions=1024 batch [en,zh,mixed,en] | 4 | 49 | 1024 | 202.845 | 203.788 | 241.6 | 19.72 | 36.840, 45.892, 78.928, 40.642 | 7, 11, 24, 7 |
| omitted dimensions batch [en,zh,mixed,en] equals explicit 1024 | 4 | 49 | 1024 | 201.962 | 202.886 | 242.6 | 19.81 | 39.268, 45.545, 79.234, 37.463 | 7, 11, 24, 7 |
| recovery-after:overlong at index 0 (default) | 2 | 18 | 1024 | 86.778 | 87.685 | 207.4 | 23.05 | 38.126, 48.474 | 7, 11 |
| recovery-after:overlong at index 1 (default) | 2 | 18 | 1024 | 84.653 | 85.241 | 212.6 | 23.63 | 37.293, 47.174 | 7, 11 |
| recovery-after:overlong at index 2 (default) | 2 | 18 | 1024 | 84.234 | 84.931 | 213.7 | 23.74 | 37.477, 46.570 | 7, 11 |
| recovery-after:overlong at index 2 (dimensions=64) | 2 | 18 | 64 | 84.891 | 85.348 | 212.0 | 23.56 | 37.792, 46.906 | 7, 11 |
| recovery-after:non-string number at index 1 | 2 | 18 | 1024 | 84.435 | 85.072 | 213.2 | 23.69 | 37.987, 46.179 | 7, 11 |
| recovery-after:null at index 2 | 2 | 18 | 1024 | 84.167 | 84.790 | 213.9 | 23.76 | 37.332, 46.597 | 7, 11 |
| recovery-after:object at index 3 | 2 | 18 | 1024 | 84.536 | 85.260 | 212.9 | 23.66 | 37.384, 46.853 | 7, 11 |
| recovery-after:empty array | 2 | 18 | 1024 | 86.053 | 86.814 | 209.2 | 23.24 | 38.823, 46.969 | 7, 11 |
| recovery-after:invalid batch dimensions=384 | 2 | 18 | 1024 | 86.769 | 87.425 | 207.4 | 23.05 | 38.295, 48.227 | 7, 11 |
| recovery-after:invalid batch input_type=query | 2 | 18 | 1024 | 85.311 | 85.986 | 211.0 | 23.44 | 38.516, 46.572 | 7, 11 |
| recovery-after:invalid batch prompt_name=query | 2 | 18 | 1024 | 85.565 | 86.130 | 210.4 | 23.37 | 38.223, 47.124 | 7, 11 |
| recovery-after:invalid batch encoding_format=base64 | 2 | 18 | 1024 | 84.381 | 84.967 | 213.3 | 23.70 | 37.709, 46.418 | 7, 11 |
| recovery-after:malformed JSON batch | 2 | 18 | 1024 | 83.704 | 84.249 | 215.0 | 23.89 | 37.555, 45.895 | 7, 11 |

## 硬件/执行分布与外部采集状态

- 24 层私有 ANE 主干保持 96 个常驻 FP16 kernel；每次真实请求日志记录 `ane_layers=24 ane_kernels=96 dim=<d>`；原始输出 `t25c-wemm-batch-isolation.ane-ioreg-during.txt`（H1xANELoadBalancer），`t25c-wemm-batch-isolation.ane-ioreg-H11ANEIn.txt`（设备属性）。
- ioreg 匹配服务 PID=11210：`"IOUserClientCreator" = "pid 11210, ghost-ane-embed"`；matched=PASS；H11ANEIn={"ANEDevicePropertyNumANECores": "16", "ANEDevicePropertyTypeANEArchitectureTypeStr": "h17", "ANEDevicePropertyANEVersion": "256"}。
- 说明：`collect_evidence.py` 与 `tools/t25b_reference/collect_evidence.py` 共用外部 HTTP/进程工具；仅在 ANE 资源空闲时可重放，采集器失败时按精确 PID 回收子进程并写诊断。
- 未在 T25c 重复测量：长上下文（T24）与媒体塔（T40/T23）耗时不在本单范围；显式 --ane-quant fp16 档位、实际档位/精度与签名隔离由 T25b/T28 证据覆盖，本单验证默认 original（实际 profile=ane-fp16+cpu-fp32）并记录实际档位。

## 验证命令与退出码

- 采集命令：`HOME=/tmp/ghostane-t25c-home CFFIXED_USER_HOME=/tmp/ghostane-t25c-home TMPDIR=/tmp/ghostane-t25c-tmp /Volumes/外挂/cache/wemm-ref-venv/bin/python -B tools/t25c_reference/collect_evidence.py --exe ./build/ghost-ane-embed --model-dir /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official --reference-dir tools/wemm_reference/references/WeMM-Embedding-Omni-0.9B --cache-dir /tmp/ghostane-t25c-cache --evidence-dir docs/evidence --prefix t25c-wemm-batch-isolation`
- 采集器退出码：本报告 `ok=True`；服务 SIGTERM 退出码 `0`。
- 配套验证原始输出如随本次采集保存：`t25c-wemm-batch-isolation.serving-blackbox.txt`（真实进程黑盒）、`t25c-wemm-batch-isolation.embedding-http-tests.txt`（纯单测）、`t25c-wemm-batch-isolation.unit-tests.txt`（秒级回归）、`t25c-wemm-batch-isolation.ctest.txt`（CTest）。
- 配套验证原始输出：`t25c-wemm-batch-isolation.serving-blackbox.txt`（真实进程黑盒）、`t25c-wemm-batch-isolation.embedding-http-tests.txt`（纯单测）、`t25c-wemm-batch-isolation.unit-tests.txt`（秒级回归）、`t25c-wemm-batch-isolation.ctest.txt`（CTest）、`t25c-wemm-batch-isolation.collector-stdout.txt`（采集器 stdout）。

| 验证命令（均在隔离 HOME/CFFIXED_USER_HOME=/tmp/ghostane-t25c-home、TMPDIR=/tmp/ghostane-t25c-tmp 下） | 退出码 | 实际结果 |
| --- | ---: | --- |
| `HOME=... TMPDIR=... ./build/embedding_http_tests` | 0 | 342 checks, 0 failures（WeMM bf16_prefix 五维批量、混合长度、重复、替换/重排邻居、越界整批 400 各 index、无部分数据、非法选项/非字符串、每次恢复、单条等价、签名） |
| `HOME=... TMPDIR=... ./build/wemm_serving_tests ./build/ghost-ane-embed /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official tools/wemm_reference/references/WeMM-Embedding-Omni-0.9B` | 0 | 499 checks, 0 failures（真实进程 T23/T25b 回归 + T25c 混合长度/重复/替换邻居/单元素字节一致/五维 MRL/13 类整批拒绝与立即恢复/服务日志/只读源） |
| `HOME=... TMPDIR=... ./build/wemm_tests` | 0 | 54 checks, 0 failures |
| `HOME=... TMPDIR=... ./build/model_metadata_tests` | 0 | 147 checks, 0 failures |
| `HOME=... TMPDIR=... ./build/ane_quant_tests` | 0 | 98 checks, 0 failures |
| `HOME=... TMPDIR=... ./build/instance_alias_tests` | 0 | 57 checks, 0 failures |
| `ctest --test-dir build -R '^(wemm_unit|model_metadata|embedding_http|ane_quant|instance_alias)$' --output-on-failure` | 0 | 5/5 tests passed, total 0.36 sec |
| `HOME=... TMPDIR=... /Volumes/外挂/cache/wemm-ref-venv/bin/python -B tools/t25c_reference/collect_evidence.py --exe ./build/ghost-ane-embed --model-dir ... --reference-dir ... --cache-dir /tmp/ghostane-t25c-cache --evidence-dir docs/evidence --prefix t25c-wemm-batch-isolation` | 0 | `ok=true`: 18/18 单条基线、26/26 批次（含13个立即恢复批次）、13/13 整批拒绝+恢复、8/8 日志检查、只读源前后一致、ioreg 匹配、SIGTERM 退出码 0 |
| `./build/ghost-ane-embed --help`（采集器捕获） | 0 | 含 `array of raw strings`、`fresh zero-`、`24-layer GDN/attention state` 与整批 400 口径（`t25c-wemm-batch-isolation.help.txt`） |

- 汇总：所有核心正例批次与单条基线 `max_abs_diff = 0`，全部 26 个批次逐项 `exact_equal_single=True`、`bf16_representable=True`、官方余弦 ≥ 0.999、L2 范数误差 ≤ 0.005；13 类整批 400 均无 `data` 字段/无部分向量，拒绝后立即发送合法批次全部恢复 200 且逐值等于基线。
- 性能/环境摘要：热 prepared 缓存命中 `cache_hit=true`，总准备 5801.2 ms（其中 ane_compile 3491.0 ms / ane_load 542.1 ms / weight_prepare 1141.3 ms），就绪墙钟 5838.7 ms；峰值 RSS 875.1 MB；真实引擎批摘要实测 4 项 49 tokens 批次 total_ms 约 202–204 ms、有效吞吐约 241 tokens/s、19.7 samples/s（逐项 forward_ms 约 37–81 ms）；单条基线逐项 forward_ms p50 52.92 ms / p95 98.24 ms、批量逐项 p50 40.64 ms / p95 79.91 ms（同机本次观测，仅描述性，不是绝对上限）。
- 采集时 ANE 资源独占；服务 PID=11210 已按精确子进程句柄 SIGTERM 回收（退出码 0），无测试服务残留；`/tmp` 隔离缓存与 HOME/TMPDIR 不在仓库内。


