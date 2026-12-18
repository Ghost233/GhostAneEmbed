# T28 原始权重与显式 FP16 外部验收工具

这些脚本只运行在验收用 Python/numpy 环境（例如 `/Volumes/外挂/cache/wemm-ref-venv/bin/python`），
不属于 `ghost-ane-embed` 运行时；原生引擎进程严格零 Python 依赖。采集器只读源权重以统计
原始数值与 BF16→FP16 转换误差，并通过公开 CLI 启动真实服务进程、经回环 HTTP 查询
`GET /props`、`GET /v1/models`、`POST /v1/embeddings`，用独立 numpy 与官方参考向量比对。

## 采集证据

```bash
rm -rf /Volumes/外挂/cache/ghostane-t28-cache /tmp/ghostane-t28-home /tmp/ghostane-t28-tmp
/Volumes/外挂/cache/wemm-ref-venv/bin/python tools/t28_reference/collect_evidence.py \
  --exe ./build/ghost-ane-embed \
  --gemma-dir /Volumes/外挂/cache/gemma-coreml/junmo-k-embeddinggemma-2-ane \
  --gemma-reference tools/gemma_embedding_reference/references/google-embeddinggemma-2 \
  --wemm-dir /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official \
  --wemm-reference tools/wemm_reference/references/WeMM-Embedding-Omni-0.9B \
  --cache-dir /Volumes/外挂/cache/ghostane-t28-cache \
  --home-dir /tmp/ghostane-t28-home \
  --evidence-dir docs/evidence --prefix t28-original-fp16
```

采集器输出：

- `docs/evidence/t28-original-fp16.json`：机器可读主证据（CLI 退出码、权重统计、各运行元数据字段、
  官方参考余弦、缓存键/清单、跨档位篡改恢复、original vs fp16 输出、只读源哈希前后快照、完整向量）。
- `docs/evidence/t28-original-fp16.md`：逐项输入/预期/实际表格。
- `docs/evidence/t28-original-fp16.responses.json`：四次正式服务运行（默认 original 冷启动、显式 fp16 冷启动、
  显式 original 热启动、fp16 热启动）的完整 HTTP 响应和参考元数据。
- `docs/evidence/t28-original-fp16.help.txt`：`--help` 原文。
- `docs/evidence/t28-gemma-*.log` 与 `docs/evidence/t28-wemm-*.log`：真实服务进程 stderr 日志（含缓存决策、清单路径、准备诊断与跨档位篡改恢复日志）。
- `docs/evidence/t28-original-fp16.unit-tests.txt` / `.blackbox-tests.txt` / `.ctest.txt`：`ane_quant_tests`（97 checks）、`ane_quant_blackbox_tests`（146 checks）真实输出与完整 16 组 CTest 验收记录。

采集器从全新缓存目录开始，共享缓存根验证两种请求模式的键、索引文件与清单独立；再把 original 清单的
`requested_quant` 改为 `fp16`，重启 original 验证跨档位误标清单被拒绝并重建恢复。源目录前后逐文件
对比大小、mtime 与 SHA-256，确认只读未变。

## 复现的 CTest 回归

```bash
cmake --build build -j8
ctest --test-dir build --output-on-failure
```

`ane_quant` 为无模型单元测试；`ane_quant_blackbox` 驱动两条正式服务路径；其余 14 组既有测试保持
默认 original 行为不变。
