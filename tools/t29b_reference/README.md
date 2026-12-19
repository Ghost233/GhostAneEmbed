# T29b 私有 ANE W8A16 外部验收工具

这些脚本只运行在外部验收用 Python/numpy 环境（例如 `/Volumes/外挂/cache/wemm-ref-venv/bin/python`），
不属于 `ghost-ane-embed` 运行时；原生引擎进程严格零 Python 依赖。采集器只通过公开 CLI 与回环 HTTP
驱动真实 `ghost-ane-embed` 进程，参考向量来自独立的 T19 官方 PyTorch 采集
（`tools/wemm_reference/references/WeMM-Embedding-Omni-0.9B`），不经过引擎计算。

## 采集证据

```bash
rm -rf /Volumes/外挂/cache/ghostane-t29b-cache /tmp/ghostane-t29b-home /tmp/ghostane-t29b-tmp
/Volumes/外挂/cache/wemm-ref-venv/bin/python tools/t29b_reference/collect_evidence.py \
  --exe ./build/ghost-ane-embed \
  --model-dir /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official \
  --reference-dir tools/wemm_reference/references/WeMM-Embedding-Omni-0.9B \
  --gemma-dir /Volumes/外挂/cache/gemma-coreml/junmo-k-embeddinggemma-2-ane \
  --cache-root /Volumes/外挂/cache/ghostane-t29b-cache \
  --evidence-dir docs/evidence --prefix t29b-wemm-w8a16
```

采集器流程：CLI 正例/拒绝（含 Gemma Core ML + w8a16 显式拒绝）→ 同缓存根冷启动
`--ane-quant w8a16`（全 15 个官方用例×5 个 MRL 维度）→ w8a16 暖启动（60 次单条、20 批×3、
15 次长文本代表、超长拒绝恢复、RSS 与逐请求日志分项、运行期 `ioreg` 硬件归属）→ 同条件
fp16 冷/暖启动与 original 冷启动对照 → `--pack-only --ane-quant w8a16` 暖复用 → 把 w8a16
manifest 的 `requested_quant` 改为 `fp16` 验证跨档位误标被拒绝并重建恢复 → 只读源前后快照。
所有子进程由精确 PID `SIGTERM` 停止并 `wait` 回收。

注意：原生 `constexpr_affine_dequantize` W8A16 内核的 ANE 编译准备成本明显高于 FP16；每次服务启动都会重新编译 96 个内核。默认采集器因此只做 2 次 W8A16 启动（冷启动 + 热缓存）。`--include-tamper`（跨档位误标后完整重建）与 `--include-pack-only`（暖 pack-only 重新构造引擎）各自还会增加一次完整 96 内核启动，只在独占窗口有富余时启用。

采集器输出：

- `docs/evidence/t29b-wemm-w8a16.json` / `.md`：机器可读主证据与逐项输入/预期/实际表。
- `docs/evidence/t29b-wemm-w8a16.responses.json`：各运行完整 HTTP 响应。
- `docs/evidence/t29b-wemm-w8a16.{w8a16-cold,w8a16-warm,fp16-cold,fp16-warm,original-cold,w8a16-tamper-recovered}.log`：真实服务 stderr 日志。
- `docs/evidence/t29b-wemm-w8a16.pack-only-warm.json`、`.cli.json`、`.tamper.json`、`.help.txt`。
- `docs/evidence/t29b-wemm-w8a16.ioreg-H1xANELoadBalancer.txt` / `.ioreg-H11ANEIn.txt`：运行期原始 IOKit 快照。

## 独立硬件跟踪

```bash
./build/ane_trace --interval 50 --idle-ms 300 \
  --output docs/evidence/t29b-wemm-w8a16.ane-trace.json -- \
  /Volumes/外挂/cache/wemm-ref-venv/bin/python tools/t29b_reference/service_trace_workload.py \
  --exe ./build/ghost-ane-embed \
  --model-dir /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official \
  --cache-dir /Volumes/外挂/cache/ghostane-t29b-cache \
  --ane-quant w8a16 \
  --log docs/evidence/t29b-wemm-w8a16.trace-workload.log \
  --requests-per-case 10 --ready-idle-ms 1500
```

## 可选媒体模态 smoke

```bash
HOME=/tmp/ghostane-t29b-home CFFIXED_USER_HOME=/tmp/ghostane-t29b-home TMPDIR=/tmp/ghostane-t29b-tmp \
  /Volumes/外挂/cache/wemm-ref-venv/bin/python tools/t29b_reference/media_smoke.py
```

脚本从仓库根运行，使用已预热的 `--ane-quant w8a16` 缓存启动真实服务，记录 `/props` modalities、image+text 与 audio+text 的 HTTP 200/维度/有限值/L2 范数/档位字段与日志 `text_profile=ane-w8a16+cpu-fp32`（媒体塔 CPU FP32），随后文本恢复并 SIGTERM 退出到 `docs/evidence/t29b-wemm-w8a16.media-smoke.{json,log}`。

## 复现回归

```bash
cmake --build build -j8
ctest --test-dir build --output-on-failure
```

`ane_w8a16` 是无模型纯单测（量化/反量化、ANE 权重文件布局与类型头、MIL
`constexpr_affine_dequantize` 生成、缓存 blob 序列化、压缩统计、缓存目录/键/index 隔离）；
`ane_quant_blackbox` 驱动真实 Gemma 与 WeMM 服务（含 w8a16 正例、同缓存根隔离、跨档位误标恢复与
Gemma w8a16 显式拒绝）。
