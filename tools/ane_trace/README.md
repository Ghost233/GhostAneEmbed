# ane_trace — 外部 ANE 硬件计数采集工具

`ane_trace` 是独立于引擎私有 ANE 后端的进程外观察器：通过 `dlopen` 使用系统 `libIOReport.dylib`（无需 root）
采集 `PMP0`、`PMP`、`Interrupt Statistics (by index)`、`AMC Stats` 中 ANE 相关原始计数器的增量。
它包裹真实命令运行，同时记录启动前的空闲基线窗口与工作负载窗口，用于证明特定进程运行期间 ANE 硬件计数器确实活动。

```bash
cmake --build build --target ane_trace
./build/ane_trace --interval 50 --idle-ms 300 --output trace.json -- \
  ./build/ghost-ane-embed -m <model-dir> --self-check --ane-segment \
  --reference-dir <golden-dir> --self-check-output report.json
```

输出为原始 JSON 计数增量，不做无法复现的推断；在本机 M5 Pro 上用于核对的关键路径包括：
`PMP0/AF BW/ANE L0 RD(+WR)`、`PMP0/AF BW/ANE L1 RD(+WR)`、`PMP0/SOC-NI Util BW/SOC-NI8 ANE UP`、
`SOC-NI9 ANEXL U`，以及 `PMP0/DCS Floor/ANE-DCS-BW`、`PMP0/SOC Floor/ANE-LNK0/1-AF-BW` 的频段/电压驻留计数。
空闲基线中各频段/活动通道计数为 0 或仅 F1/VMIN；真实 ANE 段运行时活动通道与 F2+、VMAX 驻留显著增加。
`compare_segment_outputs.py` 是运行时分离的外部独立复核脚本（仅验收环境使用 Python/numpy，读取报告 `results[].values` 并对照 T19 官方 NPZ）：

```bash
/Volumes/外挂/cache/wemm-ref-venv/bin/python tools/ane_trace/compare_segment_outputs.py \
  --report docs/evidence/t22-wemm-0.9b-ane-segment.json \
  --reference-dir tools/wemm_reference/references/WeMM-Embedding-Omni-0.9B
```

具体实测值、对照运行和命令见 `docs/evidence/t22-wemm-0.9b-ane-segment.md`。
