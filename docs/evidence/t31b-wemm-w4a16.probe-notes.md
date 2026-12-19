# T31b 私有 ANE W4A16 短探针实录（`/tmp` 独立探针）

日期：2026-12-19（Asia/Shanghai）。以下仅为离线/独占窗口内对私有 `_ANEInMemoryModel` 的格式探针实录；
正式端到端证据见同目录 `t31b-wemm-w4a16.md`。探针二进制与临时产物位于 `/tmp`，不进仓库/运行时。

## 探针 1：int4 `constexpr_blockwise_shift_scale` 支持边界

探针通过 `dlopen` 动态加载 `AppleNeuralEngine.framework`，使用私有 `_ANEInMemoryModelDescriptor` / `_ANEInMemoryModel` / `_ANERequest` 进行真实 compile / load / evaluate。

| 用例 | MIL / weight.bin | 结果 |
| --- | --- | --- |
| tiny 4→4 seq16，coremltools 9.0 生成的 iOS18 MIL：`data=tensor<int4,[4,4,1,1]>` BLOBFILE，`scale=inline fp16 [4,1,1,1]`（per-output-channel），单 blob weight.bin 136 B | 精确 coremltools 输出 | **PASS**：compile=1、load=1、evaluate=1；首行 t0=0.5952148，与手算 int4 反量化+FP16 conv 0.595 一致（rc=0） |
| 同上但 `scale` 改为分组 shape `[4,2,1,1]`（inline fp16；与 coremltools 9.0 离线生成参考 MIL 逐字符一致） | 单 blob 或 two-blob | **FAIL**：`_ANECompiler : ANECCompile() FAILED ... InvalidMILProgram`（rc=5） |
| `scale` 为 two-blob weight.bin 中的 fp16 BLOBFILE（`[4,2,1,1]` 或 `[4,1,1,1]` 配合错误 MIL 写法） | coremltools-style / 旧 tensor<> BLOBFILE 写法 | **FAIL**：`InvalidMILProgram`（rc=5） |

结论：私有 `_ANEInMemoryModel` 实证支持原生 signed int4 `constexpr_blockwise_shift_scale` + per-output-channel `[out,1,1,1]` fp16 scale；更细的多块 scale（如 group32）在当前私有编译器被拒绝，因此实际档位如实采用 per-output-channel，代码仍保留通用分组量化函数供量化研究/单测。

## 探针 2：生产格式 tiny 与真实最大形状

生产格式：`src/ane_w4a16.cpp` 生成的两 blob weight.bin（outer header `[2,2,0…]`；blob0 header@64 type=8 packed int4 payload@128；blob1 header@align64(128+packed) type=1 fp16 per-channel scale payload@+64），MIL 使用 coremltools iOS18 精确语法 `BLOBFILE(path = string("..."), offset = uint64(...))`，`scale` shape `[out,1,1,1]`。

- tiny 4→4 seq16：MIL 1472 B、weight.bin 264 B（data_off=64，scale_off=192）；探针输出 `compile=1 load=1 evaluate=1`，全部有限（rc=0）。例如输出首值 0.006267548，与独立解包/反量化 CPU FP64 期望 0.006264534 在 FP16 舍入范围内一致。
- 真实最大形状 1024→8224 seq64：MIL 1503 B、weight.bin 4,227,328 B（data_off=64，scale_off=4,210,816；见 `ours_big_pc64` 产物）；探针输出 `compile=1 load=1 evaluate=1`，全部有限（rc=0）。

两个探针进程均自行退出，`pgrep -fl ghostane_t31b_probe` 无残留；未使用宽泛 pkill。
