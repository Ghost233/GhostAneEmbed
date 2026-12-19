# T53d 私有 ANE 自动选档外部验收工具

这些脚本只运行在外部验收 Python/numpy 环境（`/Volumes/外挂/cache/wemm-ref-venv/bin/python`），
不属于 `ghost-ane-embed` 运行时；原生引擎进程严格零 Python 依赖。采集器只通过公开 CLI 与回环 HTTP
驱动真实 `ghost-ane-embed` 进程，参考向量来自仓库已提交的独立 PyTorch 采集：

- 官方参考（fp16/w8a16/w8a8 门限 0.999/0.995/0.995）：`tools/wemm_reference/references/WeMM-Embedding-Omni-0.9B`
- W4A16 同源 CPU FP32 反量化参考（门限 0.995）：`tools/t31b_reference/references/WeMM-W4A16-cpu-fp32-dequant`

## 验证内容

1. 真实 CLI：`--help` 四档/设备/自动缓存说明；未知/缺值/self-check 组合退出码；缺失/损坏/格式错误 records
   文件在监听前退出码 1。
2. 显式 `fp16`/`w8a16`/`w8a8`/`w4a16` 四个真实进程：3 条文本 × 5 个 MRL 维度（64/128/256/512/1024）
   精度（有限值、L2 误差 ≤0.005、逐档参考门限、响应/日志档位与权重字段）和同条件性能负载
   （单条 40 次 + 数组批量 3 条 × 20 次，已预热）。
3. 写入 `docs/evidence/t53d-records/wemm-measured-records.json`：记录值全部来自上述本次实测；
   随后 `--ane-quant auto` 使用真实 records 回放选择，并分别用单档 records 强制选中四个实际档位，
   验证 auto 缓存冷备/热命中、manifest/index 带 `requested_quant=auto`、与显式同档 key/index 隔离、
   输出与显式同档一致、五维 IndexSignature 隔离。
4. 回退矩阵：无 records 源、空数组、设备不匹配、Core ML 后端不借用、源版本不匹配、精度不达标、
   损坏记录项（缺精度/缺性能/零时延/精度门失败）、仅未实现档位名；另验证显式档位忽略 records。
5. 只读模型源前后快照一致；全部真实子进程按精确 PID `SIGTERM` 并 `wait` 回收。

## 复现命令（需独占 ANE 窗口）

先准备隔离 HOME/TMP 和从只读预热缓存克隆的 T53d 缓存根（首次 cold 检查要求缓存根内无 auto 条目；
如需重跑，先删除并重新克隆）：

```bash
mkdir -p /tmp/ghostane-t53d-home /tmp/ghostane-t53d-tmp
rm -rf /Volumes/外挂/cache/ghostane-t53d-cache
cp -R /Volumes/外挂/cache/ghostane-t23-cache /Volumes/外挂/cache/ghostane-t53d-cache
HOME=/tmp/ghostane-t53d-home CFFIXED_USER_HOME=/tmp/ghostane-t53d-home TMPDIR=/tmp/ghostane-t53d-tmp \
  /Volumes/外挂/cache/wemm-ref-venv/bin/python tools/t53d_reference/collect_evidence.py \
  --exe ./build/ghost-ane-embed \
  --model-dir /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official \
  --official-reference-dir tools/wemm_reference/references/WeMM-Embedding-Omni-0.9B \
  --w4-reference-dir tools/t31b_reference/references/WeMM-W4A16-cpu-fp32-dequant \
  --cache-root /Volumes/外挂/cache/ghostane-t53d-cache \
  --evidence-dir docs/evidence --prefix t53d-wemm-auto
```

预计约 4–6 分钟（首次准备四档显式 + auto 各实际档位缓存；之后热命中）。采集器只写
`docs/evidence/t53d-wemm-auto.*` 与 `docs/evidence/t53d-records/*`，不写模型源。完成后检查退出码 0、
`docs/evidence/t53d-wemm-auto.json` 的 `summary.failures == 0`，并核对 Markdown 逐项输入/预期/实际。

## 产物

- `docs/evidence/t53d-wemm-auto.md`：中文逐项证据报告（输入/预期/实际/通过）。
- `docs/evidence/t53d-wemm-auto.json`：机器可读主证据（checks、逐向量、性能、选档、缓存/manifest/签名、退出码）。
- `docs/evidence/t53d-wemm-auto.responses.json`：各真实运行 `/props`、`/v1/models`、15 条 `/v1/embeddings` 完整响应。
- `docs/evidence/t53d-wemm-auto.cli.json`、`.help.txt`、逐运行 `.log`、`ane-ioreg-*.txt`。
- `docs/evidence/t53d-records/`：实测记录与正/负例/损坏夹具，均可直接传给 `--ane-quant-records`。

## 语义说明

- WeMM 私有 ANE auto 候选实际档位：`ane-fp16+cpu-fp32`、`ane-w8a16+cpu-fp32`、`ane-w8a8+cpu-fp32`、
  `ane-w4a16+cpu-fp32`（Core ML Gemma auto 契约保持原样）。
- WeMM 自动选档额外要求记录 `device` 与当前运行时设备（架构/机型/芯片，如 `arm64/Mac17,8/Apple M5 Pro`）一致；
  该设备串在 `/props.quant_selection.device` 公开。
- 选档规则沿用 T32：backend+model+input_version(+device) 匹配 → 按实际 `effective_profile` 去重 →
  逐项精度/性能门限 → 最高实测吞吐，平局较低 p50 再按档位名字典序。
- 选中真实量化档位后执行该档位真实私有 ANE 权重/内核，`requested_quant=auto` 保留在 manifest/index/key/签名中，
  缓存条目位于实际档位根目录下但 key/index 与显式档位隔离；回退保持 `ane-fp16+cpu-fp32` 与 T32 auto fp16 命名空间。
