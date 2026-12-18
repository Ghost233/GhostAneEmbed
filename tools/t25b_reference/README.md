# T25b WeMM 维度与签名外部验收工具

这些脚本只在外部验收用的 Python/numpy 环境（`/Volumes/外挂/cache/wemm-ref-venv/bin/python`）运行，
不是 `ghost-ane-embed` 运行时依赖；原生引擎进程运行时零 Python 依赖。采集器始终通过真实服务进程的
公开 CLI 与 HTTP 接口驱动，参考向量取自仓库内独立采集的 T19 官方 PyTorch `bf16_prefix` MRL 参考集
（`tools/wemm_reference/references/WeMM-Embedding-Omni-0.9B`），签名预期由标准库 `hashlib` 独立计算。

## 采集证据

```bash
# 预热 prepared 权重缓存仅克隆到独立临时目录，不写原始缓存或模型源
rm -rf /tmp/ghostane-t25b-cache
cp -cR /Volumes/外挂/cache/ghostane-t28-cache/wemm /tmp/ghostane-t25b-cache
HOME=/tmp/ghostane-t25b-home CFFIXED_USER_HOME=/tmp/ghostane-t25b-home TMPDIR=/tmp/ghostane-t25b-tmp \
/Volumes/外挂/cache/wemm-ref-venv/bin/python -B tools/t25b_reference/collect_evidence.py \
  --exe ./build/ghost-ane-embed \
  --model-dir /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official \
  --reference-dir tools/wemm_reference/references/WeMM-Embedding-Omni-0.9B \
  --cache-dir /tmp/ghostane-t25b-cache \
  --evidence-dir docs/evidence --prefix t25b-wemm-dim-signature
```

采集器依次：

1. 独立计算只读 `config.json` / `model.safetensors` / `tokenizer.json` 的 SHA-256 与
   `GhostAneEmbed|weight-source-v1` 聚合指纹，并记录服务前后只读源目录条目/大小/mtime 快照。
2. 启动真实服务（默认 `original`），采样 `/health` 加载期 503 `loading`、加载期请求 503 与就绪 200；
   GET `/props` 两次（逐字节确定性）、GET `/v1/models`，独立核算能力字段以及五维 `index_signatures`。
3. 对 T19 官方三例文本 × 五维 `[64, 128, 256, 512, 1024]` 发真实 POST `/v1/embeddings`（另发省略
   `dimensions` 默认请求），记录 HTTP、真实 usage、响应维度/归一化/签名、有限值、L2 范数误差、
   bf16 可精确表示、对官方 `vectors.npz` 的余弦与 max_abs_diff，并与“对 native 1024 前 d 维做 FP64
   重归一化”比较以证明先截断后 bf16 归一化；保存原始 HTTP 响应。
4. 非法维度 28 项（0/负数/不支持整数/浮点/字符串/布尔/null/数组/对象/溢出）逐项真实请求，验证 HTTP 400
   错误提及 `dimensions` 与支持集合，且服务日志中后端成功请求数增量为 0；随后合法 dimensions=64 与
   1024 恢复 200 且向量与拒绝前逐值相等。
5. 可选多模态补充：读取 `tools/wemm_vision_reference` 首个 image+text 官方用例，发真实图片请求及五维
   MRL 请求，验证维度/bf16/签名/范数/与官方 1024 final 前缀方向余弦；该参考仅含 1024 final，
   因此对多模态 MRL 仅核对方向（与官方 MRL d 同方向）及池化不变量，文本 MRL 由官方逐维参考直接对照。
6. 进程存活且已执行 MRL 请求时外部调用 `ioreg -l -w0 -r -c H1xANELoadBalancer` 与 `H11ANEIn`，
   记录 `IOUserClientCreator = pid <pid>, ghost-ane-embed` 与硬件属性；保存原始 ioreg 输出。
7. 以 `--ane-quant fp16` 再启动一次真实服务（共享同一隔离缓存目录），验证五维签名均追加
   `|requested_quant=fp16`、与 original 各维签名不同，并复核向量数值；SIGTERM 退出码 0；保存服务日志。
8. 写出 `docs/evidence/<prefix>.json`（机器可读主结果）、`<prefix>.md`（逐项输入/预期/实际表格）、
   `.props.json/.models.json/.responses.json/.fp16.responses.json/.service-*.log/.help.txt/.ane-ioreg-*.txt`。

如果同时有其它任务的多个 ANE/CPU 重负载进程，WeMM 预热启动可能因共享 ANE 资源争用晚于默认
等待窗口；采集器支持 `--wait-seconds` 且失败时仍写出诊断与部分 JSON，不会留下测试进程。

## 测试入口（无 Python 运行时）

```bash
cmake -S . -B build -DWEMM_MODEL_DIR=/Volumes/外挂/cache/wemm-embedding-omni-0.9B-official
cmake --build build --target ghost-ane-embed wemm_tests model_metadata_tests embedding_http_tests \
  ane_quant_tests instance_alias_tests wemm_serving_tests wemm_vision_blackbox_tests -j 8
./build/wemm_tests && ./build/model_metadata_tests && ./build/embedding_http_tests
HOME=/tmp/ghostane-t25b-home CFFIXED_USER_HOME=/tmp/ghostane-t25b-home TMPDIR=/tmp/ghostane-t25b-tmp \
./build/wemm_serving_tests ./build/ghost-ane-embed \
  /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official \
  tools/wemm_reference/references/WeMM-Embedding-Omni-0.9B
```

`wemm_serving_tests` 真实 WeMM 进程黑盒覆盖 T25b 的 `/props`/`/v1/models` 五维与签名、15 项官方 MRL 正例、
bf16 精确表示/范数/余弦/先截断后归一化证据、28 项非法维度 400 拒绝与恢复、请求/启动日志与只读源；
`wemm_vision_blackbox_tests` 在 T40 视觉回归上追加 image+text 五维 MRL 与非法维度检查。
