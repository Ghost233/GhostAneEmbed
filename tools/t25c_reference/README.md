# T25c WeMM 批量隔离外部验收工具

这些脚本只在外部验收用的 Python/numpy 环境（`/Volumes/外挂/cache/wemm-ref-venv/bin/python`）运行，
不是 `ghost-ane-embed` 运行时依赖；原生引擎进程运行时零 Python 依赖。采集器通过真实服务进程的公开 CLI
与 HTTP 接口驱动，复用 `tools/t25b_reference/collect_evidence.py` 的外部 HTTP/进程/ioreg/哈希工具，
参考向量取自仓库内独立采集的 T19 官方 `bf16_prefix` 逐维参考集
（`tools/wemm_reference/references/WeMM-Embedding-Omni-0.9B`）；每个批次的预期向量是本次真实服务同条件
单条请求的基线，预期 tokens 来自官方参考的 tokenization/input_ids 长度，签名预期由标准库 hashlib 独立计算。

## 采集证据

```bash
# 预热 prepared 权重缓存仅克隆到独立临时目录，不写原始缓存或模型源
rm -rf /tmp/ghostane-t25c-cache /tmp/ghostane-t25c-home /tmp/ghostane-t25c-tmp
cp -cR /Volumes/外挂/cache/ghostane-t28-cache/wemm /tmp/ghostane-t25c-cache
mkdir -p /tmp/ghostane-t25c-home /tmp/ghostane-t25c-tmp
HOME=/tmp/ghostane-t25c-home CFFIXED_USER_HOME=/tmp/ghostane-t25c-home TMPDIR=/tmp/ghostane-t25c-tmp \
/Volumes/外挂/cache/wemm-ref-venv/bin/python -B tools/t25c_reference/collect_evidence.py \
  --exe ./build/ghost-ane-embed \
  --model-dir /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official \
  --reference-dir tools/wemm_reference/references/WeMM-Embedding-Omni-0.9B \
  --cache-dir /tmp/ghostane-t25c-cache \
  --evidence-dir docs/evidence --prefix t25c-wemm-batch-isolation
```

采集器依次：

1. 独立计算只读 `config.json` / `model.safetensors` / `tokenizer.json` 的 SHA-256 与
   `GhostAneEmbed|weight-source-v1` 聚合指纹，并记录服务前后只读源目录条目/大小/mtime 快照；捕获 `--help`。
2. 启动真实服务（默认 `original`），记录加载期 `/health` 503 loading 到 200 ok、`/props` 中的实际档位/
   权重指纹/五维 IndexSignature，以及准备时间、缓存命中状态与峰值内存。
3. 对 T19 官方三例文本（7/11/24 tokens）分别发单条基线请求：省略 `dimensions` 默认 1024；五维
   `[64, 128, 256, 512, 1024]` 显式请求逐项核对官方余弦、bf16 可表示、范数与签名。
4. 发真实字符串数组批量请求：默认 1024 的混合长度/重复（en+zh+mixed+en，49 tokens）、官方三例（42 tokens）、
   单元素数组与单条响应逐字节比较、替换/移除/重排邻居、重复邻居、五维 MRL 批次（每维 4 项 49 tokens）、
   省略 dimensions 与显式 1024 逐字节比较。逐项记录输入、预期（对应单条基线与真实 tokens）、实际 index/object/
   宽度/有限值/bf16/L2 范数误差/官方余弦/与单条 `max_abs_diff`（预期 0）/逐值相等。
5. 发整批拒绝请求：overlong 在 index 0/1/2（默认）与 index 2（dimensions=64）、非字符串在 index 1/2/3、
   空数组、非法 dimensions=384、非 raw `input_type=query`、`prompt_name`、`encoding_format=base64`、坏 JSON；
   每项验证 HTTP 400 JSON error 指明失败下标/真实 token 数与 64 上限、无 `data` 字段，并在其后**立即**发合法批次
   验证恢复 200 且与单条基线逐值相等；最后再发一条单条请求验证恢复。
6. 服务存活期间外部调用 `ioreg -l -w0 -r -c H1xANELoadBalancer` 与 `H11ANEIn` 记录硬件归属与设备属性；
   停止服务（SIGTERM，精确子进程句柄回收）并解析真实服务日志，核对每条 `wemm request ok` 的
   `ane_layers=24 ane_kernels=96`、每条 `wemm batch ok` 的 `isolation=fresh_zero_state_per_item gdn_layers=18
   attention_layers=6`、样本数/真实 tokens/维度、拒绝日志 index/tokens/limit。
7. 写出 `docs/evidence/<prefix>.json`（机器可读主结果）、`<prefix>.md`（逐项输入/预期/实际表格）、
   `.responses.json`（全部原始请求/响应）、`.service.log`、`.help.txt`、`.ane-ioreg-*.txt`。
8. 性能记录：准备时间、缓存启动命中、就绪墙钟、峰值内存、单条与批量逐项 `forward_ms`/`total_ms` 分位分布、
   每批有效 tokens/s 与 samples/s（由真实引擎日志 `wemm batch ok` 的 `total_ms` 与真实 tokens 计算）。
   长上下文与媒体耗时不在 T25c 范围，引用 T24/T40 证据而非重复测量。

如果同时有其它任务的多个 ANE/CPU 重负载进程，WeMM 启动可能报 `[stage=load] ... no ANE resources`；
采集器支持 `--wait-seconds`，失败时仍写出诊断与部分 JSON，并只按精确子进程句柄终止，不留下测试进程。

## 测试入口（无 Python 运行时）

```bash
cmake -S . -B build -DWEMM_MODEL_DIR=/Volumes/外挂/cache/wemm-embedding-omni-0.9B-official
cmake --build build --target ghost-ane-embed embedding_http_tests wemm_serving_tests -j 8
mkdir -p /tmp/ghostane-t25c-home /tmp/ghostane-t25c-tmp
HOME=/tmp/ghostane-t25c-home CFFIXED_USER_HOME=/tmp/ghostane-t25c-home TMPDIR=/tmp/ghostane-t25c-tmp \
./build/embedding_http_tests
HOME=/tmp/ghostane-t25c-home CFFIXED_USER_HOME=/tmp/ghostane-t25c-home TMPDIR=/tmp/ghostane-t25c-tmp \
./build/wemm_serving_tests ./build/ghost-ane-embed \
/Volumes/外挂/cache/wemm-embedding-omni-0.9B-official tools/wemm_reference/references/WeMM-Embedding-Omni-0.9B
```

`embedding_http_tests` 纯单测覆盖 WeMM `bf16_prefix` 批量 seam：五维 MRL、混合长度、重复、替换/重排邻居、
越界 400 各位置失败下标、无部分数据、非法 options/非字符串整批拒绝与每次恢复、单条等价与签名；不依赖模型/ANE。
`wemm_serving_tests` 真实 WeMM 进程黑盒覆盖 T25c 全链路并保留 T23/T25b 回归检查，缺失模型时返回 77 SKIP。
