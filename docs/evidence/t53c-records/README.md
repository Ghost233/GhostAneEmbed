# T53c 可重放测量记录（GhostAneEmbed|quant-selection-records-v1）

本目录记录可直接传给 `--ane-quant auto --ane-quant-records <path>` 的 T53c Core ML 联验输入。所有记录均为 Apple M5 Pro / macOS 27.2.1 / arm64 上已合入实测证据的**回放**或显式标注的**合成拒绝探针**；回放不会产生新的硬件性能声明。

## 公共身份

- `backend`: `gemma-coreml`，`model`: `embeddinggemma-2`
- `input_version`: `6a18f9073dc9aa5d1cb4ed57a55d292bb14c252617761bd688b79fd89b680a80`（官方只读 safetensors 源指纹；由无记录 auto 的 `quant_selection.input_version` / 缓存 manifest `source.sha256` 核对）
- 当前设备匹配串：`Apple M5 Pro`（记录 `device` 含当前芯片名才可参与选档）

## 实测回放值（device: Apple M5 Pro (Mac17,8; macOS 27.2.1; arm64; T29a/T30a/T31a measured)）

| effective_profile | requested_quant | accuracy.reference | accuracy.min_cosine | p50_latency_ms | throughput_vectors_per_second | 实测来源 |
| --- | --- | --- | ---: | ---: | ---: | --- |
| fp16 | fp16 | official-pytorch-fp32 | 0.999984093537 | 4.206 | 265.615 | T31a 同条件对照（最差原生/MRL 余弦；p50；8 条批量中位有效吞吐） |
| w8a16 | w8a16 | official-pytorch-fp32 | 0.999654203116 | 3.986 | 274.077 | T31a 同条件对照（最差原生/MRL 余弦；p50；批量中位有效吞吐） |
| w8a8 | w8a8 | official-pytorch-fp32 | 0.996606041 | 4.490 | 247.871 | T30a 最终 margin 实测（逐用例最小官方余弦；p50；批量中位有效吞吐） |
| w4a16 | w4a16 | same-source-cpu-fp32-dequantized | 0.999984291969 | 3.912 | 293.390 | T31a 同源 CPU FP32 反量化参考（最差原生/MRL 余弦；p50；批量中位有效吞吐） |

精度门槛按共同口径：fp16 对官方 ≥0.999；w8a16/w8a8 对官方 ≥0.995；w4a16 对同源 CPU FP32 反量化参考 ≥0.995；并要求 finite、L2 归一化、逐桶逐维检查为 true。

## 文件用途

| fixture | 内容 | 预期 |
| --- | --- | --- |
| `all-four-qualified.json` | 上述四条实测回放均合格 | 按最高吞吐选 `w4a16`（293.390 > 274.077 > 265.615 > 247.871）；rejected=[] |
| `select-w8a16.json` | fp16/w8a16/w8a8 实测回放 + w4a16 用官方诊断余弦 0.909289（reference=official-pytorch-fp32，合成拒绝探针） | w4a16 以 `invalid-accuracy-reference` 剔除；w8a16 274.077 最快合格，选中 `w8a16` |
| `select-w8a8.json` | 仅 w8a8 实测回放 0.996606041 / 247.871 | 选中实际 `w8a8`（验证自动路径的真实 int8 权重+激活校准策略） |
| `reject-accuracy-and-gates.json` | 合成拒绝探针：fp16 0.9989<0.999；w8a16 0.9949<0.995；w8a8 余弦 0.9966 但 finite/l2/per_bucket=false；w4a16 同源反量化 0.9949<0.995 | 四项分别 `accuracy-below-threshold`/`accuracy-gates-failed` 剔除，回落保真 fp16 |
| `damaged-records.json` | 合成损坏记录：fp16 缺 accuracy；w8a16 缺 performance；w8a8 p50_latency_ms=0 | 分别 `missing-accuracy`/`missing-performance`/`invalid-performance` 剔除，回落保真 fp16 |
| `wrong-device.json` | w4a16 实测值回放但 device=`Apple M4 Max (Mac15,12; ...)` | 设备不匹配在分组前过滤，`no-matching-records`，回落 fp16 |
| `wrong-source.json` | w4a16 实测值回放但 input_version=64 个 `b` | 源版本不匹配，`no-matching-records`，回落 fp16 |

`requested_quant` 仅作来源记录，唯一候选身份是 `effective_profile`；每条记录的性能值是回放输入，不冒充本次 T53c 运行的新硬件测量。
