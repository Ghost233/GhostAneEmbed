# T30b 私有 ANE W8A8 外部验收与校准工具

这些脚本只运行在外部验收用 Python/numpy 环境（例如 `/Volumes/外挂/cache/wemm-ref-venv/bin/python`），
不属于 `ghost-ane-embed` 运行时；原生引擎进程严格零 Python 依赖。采集器只通过公开 CLI 与回环 HTTP
驱动真实 `ghost-ane-embed` 进程，参考向量来自独立的 T19 官方 PyTorch 采集
（`tools/wemm_reference/references/WeMM-Embedding-Omni-0.9B`），不经过引擎计算。

## 实现边界（实测私有编译器的 W8A8 落法）

T30b 在独占窗口用 `/tmp/t30b_ane_probe`（32×8×16 小矩阵，未进入仓库）与真实
`ghost-ane-embed --pack-only --ane-quant w8a8` 核实：

1. 私有 ANE MIL 原生 `quantize` / `dequantize` 可用：FP32 输入 → cast FP16 →
   `quantize(input=x16, zero_point=azp, scale=aqs, output_dtype=qdt)`（标量 fp16
   scale 常量 + int8 zero_point 常量 + const string `int8`）→ `dequantize` → 输出，
   独立内核编译/加载/求值成功，数值在 fp16 量化步长内与参考一致。
2. 私有编译器拒绝同一 MIL 图中 `quantize/dequantize` 与 `conv` 共存
   （`ANECCompile FAILED / InvalidMILProgram`）：试过 conv 前后放置、
   `constexpr_affine_dequantize` 权重与 FP16 BLOBFILE 权重、标量常量两种语法，均失败；
   单独 FP16/affine-dequantize conv 正常。
3. **硬件容量边界与共享内核**：若每个投影各常驻 1 个激活 qdq 模型 + 1 个 conv 模型，
   24 层 × 4 投影 = 192 个常驻私有 ANE Program；实测在第 63 个投影（126 个常驻 Program）
   `loadWithQoS` 报 `no ANE resources (underlying=0x5)`，对应当前 Apple Silicon 约
   ~126 个常驻私有 ANE Program 槽位上限。W8A8 因此按**唯一 `input_features` 形状**共享
   3 个无权重单位尺度（fp16 1.0, zero_point 0）激活 int8 qdq 内核（官方 WeMM-0.9B 输入
   宽度 1024、2048、3584；instance tag `shared_unit_qdq_in1024/2048/3584`），常驻模型
   = **99**（96 conv + 3 共享激活），低于 126 上限；每次请求仍执行 96 次 ANE 激活 int8
   qdq + 96 次 ANE conv = **192 次真实 ANE 模型评估**。
4. **精度落法（per-input-channel 校准 + host pre/post 缩放，权重保持 T29b W8A16 量化）**：
   - 每个投影的每个输入特征通道 j 有独立标定 fp16 scale
     `sc_j = fp16(max_abs_j_calibrated * 1.25 / 127)`（zero_point=0）；
   - 送共享单位尺度 ANE 内核前，CPU 以 fp32 按通道预乘 `1/sc_j`；共享 ANE 内核以
     `scale=1.0` 做原生 `quantize(int8)/dequantize(fp16)`，输出精确整数 q（fp32）；
   - CPU 按同一通道做 `fp16(q)*fp16(sc_j)` post-dequant 后写入 conv IOSurface；conv 权重
     保持与 T29b 相同的 per-output-channel 对称 int8 量化（不做列缩放，避免权重量化误差）；
   - int8 quantize/dequantize 原语与 conv 均在私有 ANE 硬件执行；CPU 只做校准尺度缩放、
     IOSurface 打包/搬运与既有 GDN/attention 辅助数学。报告中的 `activation_precision`、
     `weight_quantization`、`weight_storage`、manifest `activation_scale_mode` /
     `activation_scale_folding` / `activation_kernels` 如实记录此路线。

## 激活校准来源与范围

`calibrate_w8a8.py` 以官方 PyTorch FP32（CPU）加载只读 checkpoint，并在 96 个投影输入处
挂 hook，在一套 **19 条校准文本**（`calibration_prompts.json`：16 条独立多样领域语料 +
3 条官方参考输入文本；纳入后者是为了让静态 per-input-channel 范围覆盖评估域；参考向量仍由
独立官方 PyTorch T19 采集，不经过引擎）上记录每个内核每个输入通道在所有 token 上的最大绝对值
`max_abs_j`，取

    sc_j = fp16(max_abs_j * safety_margin / 127), safety_margin = 1.25, zero_point = 0

即每内核 per-input-channel 静态对称 int8 激活范围（共 96 内核 / 184,320 个通道尺度）。
运行期数学上 q[t,j] = clip(round_half_to_even(fp16(x[t,j] / sc_j)), -128, 127)，
post-dequant 为 fp16(q) * fp16(sc_j)。生成物：

- `tools/t30b_reference/w8a8_calibration.json`（约 9.9 MB）：96 条校准记录（tag、输入/输出
  维度、逐通道 max_abs、逐通道 fp16 scale bits/float、scale min/max、每内核 scales SHA-256 /
  FNV-1a64 hash、校准来源模型 SHA-256、语料 SHA-256、官方 FP32 运行环境、calibration_id 与
  runtime tag、以及 3 条官方评估输入上的范围覆盖核对）。当前表单：
  `wemm-w8a8-cal-v2-852d82908d5ea27b`（calibration_id
  `852d82908d5ea27b5dabef761f37776e5864529e492cbdbfad4d4d282bf3f47d`）；
  覆盖核对最大利用率 0.8004、0 内核/0 通道超出标定范围、总通道数 184,320。
- `src/wemm_w8a8_calibration.h`（约 1.2 MB）：脚本生成的嵌入式 C++ 表（连续 scale 池 +
  96 条带 scale_offset/scale_hash_fnv1a64 的 entry）；运行时只读此表，不读 Python 文件。

重跑校准与生成（只读官方模型目录，不写源目录）：

```bash
mkdir -p /tmp/ghostane-t30b-home /tmp/ghostane-t30b-tmp /Volumes/外挂/cache/ghostane-t30b-cache/hf
HOME=/tmp/ghostane-t30b-home CFFIXED_USER_HOME=/tmp/ghostane-t30b-home TMPDIR=/tmp/ghostane-t30b-tmp \
HF_HOME=/Volumes/外挂/cache/ghostane-t30b-cache/hf \
/Volumes/外挂/cache/wemm-ref-venv/bin/python tools/t30b_reference/calibrate_w8a8.py \
  --model-dir /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official \
  --prompts tools/t30b_reference/calibration_prompts.json \
  --out-json tools/t30b_reference/w8a8_calibration.json \
  --header-out src/wemm_w8a8_calibration.h \
  --safety-margin 1.25
```

## 采集证据

```bash
rm -rf /Volumes/外挂/cache/ghostane-t30b-cache /tmp/ghostane-t30b-home /tmp/ghostane-t30b-tmp
mkdir -p /Volumes/外挂/cache/ghostane-t30b-cache /tmp/ghostane-t30b-home /tmp/ghostane-t30b-tmp
/Volumes/外挂/cache/wemm-ref-venv/bin/python tools/t30b_reference/collect_evidence.py \
  --exe ./build/ghost-ane-embed \
  --model-dir /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official \
  --reference-dir tools/wemm_reference/references/WeMM-Embedding-Omni-0.9B \
  --gemma-dir /Volumes/外挂/cache/gemma-coreml/junmo-k-embeddinggemma-2-ane \
  --cache-root /Volumes/外挂/cache/ghostane-t30b-cache \
  --evidence-dir docs/evidence --prefix t30b-wemm-w8a8 \
  --include-pack-only --include-tamper
```

采集流程：CLI 正例/拒绝（含 w8a8 解析、w4a16 保留拒绝、Gemma Core ML + w8a8 显式拒绝不写缓存）
→ 同缓存根冷启动 `--ane-quant w8a8`（官方 3 条文本 × 5 个 MRL 维度 = 15 项）→ w8a8 暖缓存
（60 次单条、20 批×3、15 次长文本代表、超长 400 后恢复、RSS 与逐请求日志分项、运行期 `ioreg` 硬件归属）
→ 同条件 w8a16 冷/暖、fp16 冷/暖、original 冷对照（同为 3×5 MRL 与同负载性能）
→ 可选 `--pack-only --ane-quant w8a8` 暖复用 → 可选把 w8a8 manifest 的 `requested_quant`
改为 `w8a16` 验证跨档位误标被拒绝并重建恢复 → 只读源前后快照。
所有子进程由精确 PID `SIGTERM` 停止并 `wait` 回收。

W8A8 每个进程都会重新编译 3 个共享单位尺度激活 qdq 内核与 96 个 conv 内核（99 个常驻私有 ANE
模型，每次请求 192 次 ANE 模型评估），准备时间/峰值内存/执行次数在报告的实测项中如实记录。

采集器输出：

- `docs/evidence/t30b-wemm-w8a8.json` / `.md`：机器可读主证据与逐项输入/预期/实际表（含校准表/覆盖核对）。
- `docs/evidence/t30b-wemm-w8a8.responses.json`：各运行完整 HTTP 响应。
- `docs/evidence/t30b-wemm-w8a8.{w8a8-cold,w8a8-warm,w8a16-cold,w8a16-warm,fp16-cold,fp16-warm,original-cold,w8a8-tamper-recovered}.log`：真实服务 stderr 日志。
- `docs/evidence/t30b-wemm-w8a8.pack-only-warm.json`、`.cli.json`、`.tamper.json`、`.help.txt`。
- `docs/evidence/t30b-wemm-w8a8.ioreg-H1xANELoadBalancer.txt` / `.ioreg-H11ANEIn.txt`：运行期原始 IOKit 快照。

## 独立硬件跟踪

```bash
./build/ane_trace --interval 50 --idle-ms 300 \
  --output docs/evidence/t30b-wemm-w8a8.ane-trace.json -- \
  /Volumes/外挂/cache/wemm-ref-venv/bin/python tools/t30b_reference/service_trace_workload.py \
  --exe ./build/ghost-ane-embed \
  --model-dir /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official \
  --cache-dir /Volumes/外挂/cache/ghostane-t30b-cache \
  --ane-quant w8a8 \
  --log docs/evidence/t30b-wemm-w8a8.trace-workload.log \
  --requests-per-case 10 --ready-idle-ms 1500
```

## 可选媒体模态 smoke（W8A8 文本主干）

```bash
HOME=/tmp/ghostane-t30b-home CFFIXED_USER_HOME=/tmp/ghostane-t30b-home TMPDIR=/tmp/ghostane-t30b-tmp \
  /Volumes/外挂/cache/wemm-ref-venv/bin/python tools/t30b_reference/media_smoke.py \
  --exe ./build/ghost-ane-embed --cache-dir /Volumes/外挂/cache/ghostane-t30b-cache
```

启动已预热 w8a8 缓存的真实服务，验证 `/props` modalities/档位字段、image+text 与 audio+text 的
HTTP 200/维度/有限值/L2 范数/w8a8 元数据与日志 `text_profile=ane-w8a8+cpu-fp32`（媒体塔 CPU FP32），
随后文本恢复并 SIGTERM 退出到 `docs/evidence/t30b-wemm-w8a8.media-smoke.{json,log}`。

## 合并 trace / media 到主证据

`ane_trace` 与 `media_smoke.py` 完成后（二者各自驱动真实服务，不修改主报告）：

```bash
/Volumes/外挂/cache/wemm-ref-venv/bin/python tools/t30b_reference/finalize_evidence.py \
  --evidence-dir docs/evidence --prefix t30b-wemm-w8a8
```

该离线脚本只读取已采集 JSON，把 `ane_trace` 的 idle/workload 通道计数与媒体 smoke 摘要注入
`docs/evidence/t30b-wemm-w8a8.json`，追加 2 项补充检查（trace 通道非零/child exit 0 与媒体 HTTP 200/退出 0）
并重渲染 `.md`；最终为采集器 26 项 + 补充 2 项 = 28/28 PASS（若覆盖写入，须在 trace/media 之前
的完整采集流程结束后运行）。

## 复现回归

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build build -j8
./build/ane_w8a8_tests
./build/ane_w8a16_tests
./build/ane_quant_tests
./build/ane_quant_auto_tests
./build/pack_only_tests
```

`ane_w8a8` 是无模型纯单测（per-input-channel 激活 int8 量化/反量化与 FNV-1a64 hash、共享单位尺度 MIL 原生 `quantize/dequantize` 内核与复用 T29b 的 `constexpr_affine_dequantize` conv 内核、`.w8a8` v2 32B 头缓存 blob 往返/scale hash/损坏拒绝、嵌入 per-channel 校准表 96 条/184320 通道不变量、wemm-ane-w8a8 v2 根/格式/键/index/精度隔离；66 checks）。
`ane_quant_blackbox` 驱动真实 Gemma 与 WeMM 服务，包含 w8a8 正例、冷/热缓存、同缓存根隔离、跨档位误标恢复与 Gemma w8a8 显式拒绝。
