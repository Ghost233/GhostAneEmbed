# 离线自检命令语义（T12 / T20 共用）

`ghost-ane-embed --self-check` 对已有只读模型目录执行独立黄金向量校验，报告结果后退出，不监听任何端口，不冒充正式服务。T20 由本入口接入 WeMM-Embedding-Omni-0.9B 的 CPU FP32 参考路径；后续 T12 的 Gemma 离线自检复用同一组参数、退出码和报告字段。

## 命令

```bash
ghost-ane-embed -m <model-dir> --self-check \
  [--reference-dir <golden-dir>] [--self-check-output <report.json>]
```

- `-m`, `--model <dir>`：只读模型源目录；`--self-check` 时必需。
- `--self-check`：运行黄金向量自检并退出；不启动 HTTP 服务、不绑定端口。
- `--reference-dir <dir>`：黄金参考目录；省略时在当前目录及可执行文件所在目录的祖先中查找 `tools/wemm_reference/references/WeMM-Embedding-Omni-0.9B`。
- `--self-check-output <path>`：把机器可读 JSON 报告写入文件，同时向 stdout 打印逐项摘要；省略时 JSON 报告直接输出到 stdout，摘要输出到 stderr。
- `--help` 列出实际支持的参数；不支持的选项仍按原有 CLI 语义报错。

## 退出码

| 退出码 | 含义 |
| --- | --- |
| 0 | 黄金向量校验全部通过（仅代表参考路径校验通过，不代表正式 ANE 加速成功） |
| 1 | 校验失败：余弦/范数/有限值/分词/分层参考不匹配，报告列出模型、桶、档位和偏差 |
| 2 | 用法错误、缺少 `-m`、模型/权重/参考目录缺失或配置/参考格式错误 |

## 报告字段

JSON 报告包含：

- `results: [{case, dimension, embedding}]`：可直接作为 `wemm_reference compare --profile fp32 --candidate <report.json>` 的候选文件。
- `device: "cpu"`、`profile: "cpu-fp32-reference"`、`ane_used: false`、`formal_ane_success: false`、`reference_only: true`：纯 CPU 参考路径不等于正式 ANE 加速结果。
- `model`：模型 id、revision、源目录、架构、源/计算 dtype、逐文件 SHA-256 及字节数。
- `reference`：参考目录、manifest SHA-256、模型 id/revision 与 profile。
- `execution`：实际执行分布（线性投影 CPU FP32 sgemm、GDN FP32 递推、全注意力 CPU FP32、CPU bf16_prefix 池化、原生 BPE 分词；ANE/GPU 层数为 0）。
- `checks` / `failures`：每项包含 `model`、`case`、`bucket`、`profile`、`passed`、`deviation`（`cosine_gap`、`max_abs_diff`、`norm_abs_error` 或 `reason`）。失败项同样进入 `failures` 并写入摘要的 `FAIL model=... case=... bucket=... profile=...` 行。
- `cases` / `summary` / `timings_ms` / `thresholds`：逐样例词元、24 层分层余弦与偏差、MRL 桶指标与耗时。

## 口径

- CPU FP32 对官方 PyTorch 的余弦门限为 `0.9999`（`thresholds.cosine_min`）；词元化需精确一致；末位有效 token 必须是 `<embedding>`（248077）。
- `bf16_prefix` 池化：先按 `embedding_dimension` 截断并转 bfloat16，再切到 MRL 维度 `[:dimension]`，在 bfloat16 精度下做 L2 归一化后转 float32；L2 范数容差 `0.005`。
- 自检逻辑（校验、报告、失败归因）与 WeMM 的 CPU 参考实现分离；T12 可复用同一自检入口与报告结构，把 Gemma 的黄金向量与档位证据接入同一套退出码语义。
