# T22 WeMM 0.9B 首个 ANE 计算段证据

- 工单：GhostAneEmbed #28 [T22] WeMM 首个 ANE 计算段（父项 Home Repo #13，用户故事 12、20）
- 分支 / 派单基准：`issue/28-t22-wemm-ane-segment`，基线 `8469d8648b3a2356d1a714b3c93a462740a06cd1fe5d8e919b979c6f9374181d`
- 日期：2026-12-18
- 主机：Apple M5 Pro（`hw.model=Mac17,8`），macOS 27.2.1（build 26B131，arm64）
- 只读模型源：`/Volumes/外挂/cache/wemm-embedding-omni-0.9B-official`（测试未写入；仅写入 worktree 与本机临时目录）
- 黄金参考：`tools/wemm_reference/references/WeMM-Embedding-Omni-0.9B/`（T19 外部 PyTorch 采集，只读）
- 运行时依赖：编译出的 `ghost-ane-embed`、`ane_trace`、`wemm_ane_segment_tests` 均不依赖 Python；外部独立复核才使用验收环境 `/Volumes/外挂/cache/wemm-ref-venv/bin/python`

## 范围与实际执行链路

本工单交付**离线自检路径**中的 WeMM 0.9B 第 0 层（`linear_attention` / GDN）首个 ANE 计算段：

1. 用 T20 的 `WemmModel` 对官方样例执行完整 CPU FP32 前向，取真实第 0 层输入与 `trace.layers[0].mixer` 作为 CPU FP32 参考；
   并用 `rmsnorm_rows` + `model.language_model.layers.0.input_layernorm.weight` 计算第 0 层归一化输入。
2. **ANE 段 1**：在真实私有 `AppleNeuralEngine.framework` 上运行 `in_proj_qkv`（1024→6144），
   MIL `conv` 1×1、权重/计算 FP16、IOSurface FP32 通道优先 I/O，空间维按 16 对齐（L=7/11→pad 16，L=24→pad 32）。
3. **CPU FP32 递推**：复用 T20 的 `wemm_gdn` / `wemm_tensor`：`causal_conv1d_silu`、`gated_delta_recurrence`、
   gated `rmsnorm_rows`、`silu`；GDN 状态保持 FP32；`in_proj_z` / `in_proj_b` / `in_proj_a` 是 CPU FP32 小型线性投影（不是 ANE 段）。
4. **ANE 段 2**：在同一私有 ANE 后端运行 `out_proj`（2048→1024），得到第 0 层 mixer 输出。

真实执行分布：ANE 负责 2 个投影 kernel；CPU 负责 tokenizer、嵌入查表、完整 T20 参考前向、2 个 ANE kernel 之间的
GDN 递推/门控/小投影。`execution.cpu_fallback=false`，`execution.full_model_ane=false`，`formal_ane_success=false`。

## 输入版本、配置、实际档位与设备

报告文件：`docs/evidence/t22-wemm-0.9b-ane-segment.json`（784 KB，含逐样例原始段输出 `results[].values`）。

- 模型：`tencent/WeMM-Embedding-Omni-0.9B` @ `027287f57de3d701f73361bfd35a141c997ebd81`；源 BF16 safetensors，只读 mmap；
  报告逐一核对 manifest 中 9 个源文件的 SHA-256 与字节数（`source/*` 9/9 通过）。核心文件：
  `config.json` `10311c0e…6939`，`tokenizer.json` `40e444c7…daf0`，`model.safetensors` `31da1f39…3e34`。
- 参考：manifest SHA-256 `a75caca29a49d4da63f9c602aaabb1349d92dfdfef4ef64c1c3b75193c071dac`；T19 `recurrence/layer_00.mixer` 为官方 PyTorch 输出。
- 模型配置：24 层（18 GDN + 6 full attention），hidden 1024，GDN 16 heads × (128 key, 128 value)，conv kernel 4，
  MLP intermediate 3584，`rms_norm_eps=1e-6`。
- **实际档位**：`profile=wemm-ane-fp16-segment-l0-gdn`；ANE 权重 blob 与计算为 FP16，IOSurface I/O 为 FP32；
  GDN 状态为 CPU FP32；`device=ane+cpu`。
- 私有后端报告：`_ANEClient`、`_ANEInMemoryModelDescriptor`、`_ANEInMemoryModel`、`_ANERequest`、`_ANEIOSurfaceObject` 全部动态解析成功；
  `_ANEClient sharedConnection` 非空；`dlopen(RTLD_NOW|RTLD_LOCAL)`，不链接 AppleNeuralEngine；
  `_ANEDeviceInfo`：`has_ane=true`、`num_anes=1`、`num_ane_cores=16`、`architecture_type=h17g`、`product_name=macOS`。

## 正例：真实权重、真实私有 ANE、T19/T20 参考核对

### 命令与实际退出码

```bash
./build/ghost-ane-embed -m /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official \
  --self-check --ane-segment \
  --reference-dir tools/wemm_reference/references/WeMM-Embedding-Omni-0.9B \
  --self-check-output docs/evidence/t22-wemm-0.9b-ane-segment.json
# exit 0
```

标准输出：`docs/evidence/t22-wemm-0.9b-ane-segment.stdout.txt`（摘要），标准错误：`.stderr.txt`。
报告摘要：`status=passed`、`mode=ane-segment-self-check`、`ane_used=true`、`formal_ane_success=false`，27/27 checks、3/3 cases 通过，0 失败；
源目录运行前后条目/大小/mtime 未变化（测试断言）。

### 逐样例指标（门限 cosine ≥ 0.999）

| case | tokens | pad | in_proj_qkv vs CPU FP32（cos / max_abs） | out_proj vs CPU FP32（cos / max_abs） | mixer vs CPU FP32（cos / max_abs） | mixer vs T19 官方（cos / max_abs） | mixer L2 相对误差 |
| --- | ---: | ---: | --- | --- | --- | --- | ---: |
| text-en-basic | 7 | 16 | 0.999999970169 / 0.00692558 | 0.999973511629 / 0.00121507 | 0.999973545327 / 0.00121605 | **0.999973545317** / 0.00121607 | 0.000247113 |
| text-zh-basic | 11 | 16 | 0.999999969030 / 0.00692558 | 0.999979114375 / 0.00121507 | 0.999979102572 / 0.00121605 | **0.999979102551** / 0.00121606 | 0.000088541 |
| text-mixed-short | 24 | 32 | 0.999999967832 / 0.00832748 | 0.999976237602 / 0.00121507 | 0.999976226955 / 0.00121605 | **0.999976226960** / 0.00121606 | 0.000054185 |

同时通过：`recurrence/gated_input_vs_cpu_fp32`（3 样例 cos ≈ 0.99999998）、`segment/mixer_l2_norm`（有限值、相对 L2 漂移 ≤ 1%）。
全部检查含有限值、元素数匹配；任何 NaN/Inf/尺寸不匹配都判失败。

### 独立外部复核（不经过引擎代码）

```bash
/Volumes/外挂/cache/wemm-ref-venv/bin/python tools/ane_trace/compare_segment_outputs.py \
  --report docs/evidence/t22-wemm-0.9b-ane-segment.json \
  --reference-dir tools/wemm_reference/references/WeMM-Embedding-Omni-0.9B
# 读取 results[].values，对照 T19 官方 NPZ recurrence/layer_00.mixer
```

输出文件 `docs/evidence/t22-wemm-0.9b-ane-segment.external-compare.txt`（exit 0）：

- text-en-basic：元素 7168，cosine 0.999973545317，max_abs_diff 0.00121606514
- text-zh-basic：元素 11264，cosine 0.999979102551，max_abs_diff 0.00121606141
- text-mixed-short：元素 24576，cosine 0.999976226960，max_abs_diff 0.00121606141

与引擎报告中的 `segment/mixer_vs_official` 一致（差 < 1e-9）。

### 耗时记录（单次证据运行，仅作记录，不作性能结论）

样本计数 201 次真实 `evaluateWithQoS` / kernel；总计 1206 次评估，`ane_evaluate_ms=296.9`（含冷/热波动）。

| case | kernel | compile ms | load ms | eval min / median / p95 / mean / max ms |
| --- | --- | ---: | ---: | --- |
| text-en-basic | in_proj_qkv (1024→6144, L=7) | 1062.5 | 40.1 | 0.157 / 0.208 / 0.508 / 0.325 / 7.779 |
| text-en-basic | out_proj (2048→1024, L=7) | 129.2 | 12.4 | 0.101 / 0.157 / 1.424 / 0.303 / 2.417 |
| text-zh-basic | in_proj_qkv (L=11) | 213.8 | 6.6 | 0.177 / 0.224 / 0.579 / 0.275 / 1.289 |
| text-zh-basic | out_proj (L=11) | 92.9 | 10.6 | 0.100 / 0.147 / 0.397 / 0.213 / 5.005 |
| text-mixed-short | in_proj_qkv (L=24) | 128.6 | 5.8 | 0.175 / 0.216 / 0.298 / 0.223 / 0.594 |
| text-mixed-short | out_proj (L=24) | 83.1 | 7.0 | 0.100 / 0.126 / 0.194 / 0.138 / 0.432 |

全过程：`source_hash_ms=6318.7`、`tokenizer_load_ms=1522.5`、`model_load_ms=1420.6`、`forward_total_ms=3249.7`、
`ane_compile_ms=1710.1`、`ane_load_ms=82.5`、`total_ms=15316.1`。本次运行有并行环境负载/页缓存波动，故首 kernel compile 较慢；
不据此声称优化收益。

## 真实设备跟踪（独立进程外 IOReport 采集）

工具：`tools/ane_trace/ane_trace.cpp`（CMake target `ane_trace`），独立于引擎私有 ANE 后端，`dlopen("/usr/lib/libIOReport.dylib")`，
无 root、无 Python，采样间隔 50 ms、启动前空闲基线 300 ms。
关键命令（全部实际退出码 0，child_exit_code=0）：

```bash
./build/ane_trace --interval 50 --idle-ms 300 --output docs/evidence/t22-wemm-0.9b-ane-segment.trace-sleep-control.json -- /bin/sleep 1
./build/ane_trace --interval 50 --idle-ms 300 --output docs/evidence/t22-wemm-0.9b-ane-segment.trace-t20-cpu-control.json -- \
  ./build/ghost-ane-embed -m /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official --self-check \
  --reference-dir tools/wemm_reference/references/WeMM-Embedding-Omni-0.9B --self-check-output build/t20_control_report.json
./build/ane_trace --interval 50 --idle-ms 300 --output docs/evidence/t22-wemm-0.9b-ane-segment.trace.json -- \
  ./build/ghost-ane-embed -m /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official --self-check --ane-segment \
  --reference-dir tools/wemm_reference/references/WeMM-Embedding-Omni-0.9B --self-check-output build/trace_cli_report.json
```

在同一干净主机窗口（三次采集间隔 2 秒）实测原始计数器增量：

| 采集 | 窗口 | ANE L0 RD+WR events | ANE L1 RD+WR events | SOC-NI8 ANE UP | SOC-NI9 ANEXL U | ANE-DCS-BW F2 / F3 / F5-F8 ticks | ANE-LNK VMAX ticks |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: |
| sleep 控制 | idle 300 ms | 0 | 0 | 0 | 0 | 0 / 0 / 0 | 0 |
| sleep 控制 | workload 1.1 s | 0 | 0 | 0 | 0 | 0 / 0 / 0（仅 F1=25,259,311） | 0（仅 VMIN） |
| T20 CPU 自检控制 | idle 300 ms | 0 | 0 | 0 | 0 | 0 / 0 / 0 | 0 |
| T20 CPU 自检控制 | workload 8.0 s | 0 | 0 | 0 | 0 | 0 / 0 / 0（仅 F1=190,802,726） | 0（仅 VMIN） |
| **T22 ANE 段自检** | idle 300 ms | 0 | 0 | 0 | 0 | 0 / 0 / 0（仅 F1=8,257,605） | 0（仅 VMIN） |
| **T22 ANE 段自检** | workload 5.6 s（49 samples） | **10,014** | **10,017** | **951** | **913** | **F2=49,364,934 / F3=1,889,621 / F5=1,081,345 / F6=764,591 / F7=895,656 / F8=660,820** | **52,477,837**（VMIN=78,719,961；VOVD=2,168,149） |

（`AF BW` 与 `DCS BW` 的 L0/L1 通道同值；完整原始 JSON 见 `trace.json`、`trace-sleep-control.json`、`trace-t20-cpu-control.json`；
工作负载窗口还有 `SOC-NI Util BW`、`AMC Stats` 等 17 个选中通道的原始值。）

结论边界：IOReport 是**全机**计数，不是进程内断言；但同一窗口的 idle 基线、sleep 控制与 T20 CPU 控制均只落在 ANE 空闲态
（仅 F1/VMIN），而 T22 ANE 段运行时 ANE L0/L1 内存通道活动、SOC-NI `ANE UP` / `ANEXL U`、
`ANE-DCS-BW` F2+ 频段与 `ANE-LNK VMAX` 驻留同时出现，且段输出与 CPU/官方参考吻合。这组独立设备跟踪证明该段计算确实经过 ANE 硬件，
而不是退回 CPU 冒充。

## 拒绝与隔离行为

1. **私有框架 dlopen 失败**（`GHOSTANE_ANE_LIBRARY_PATH=/nonexistent/...`，实际 exit 2、无信号、无崩溃）：
   `stage=dlopen`，stderr 点名请求的 framework 路径与 dlerror，并注明 offline ANE segment only; Core ML and T01/T02/T20 reference paths are unaffected。
   完整记录：`docs/evidence/t22-wemm-0.9b-ane-segment.negative-dlopen.txt`。
2. **可加载库缺少私有类**（`GHOSTANE_ANE_LIBRARY_PATH=/usr/lib/libSystem.B.dylib`，实际 exit 2）：
   `stage=resolve_classes`，逐一列出缺失的 `_ANEClient`、`_ANEInMemoryModelDescriptor`、`_ANEInMemoryModel`、`_ANERequest`、`_ANEIOSurfaceObject`。
   完整记录：`docs/evidence/t22-wemm-0.9b-ane-segment.negative-resolve-classes.txt`。
3. **不改 T20 / 不影响 Core ML**：`otool -L build/ghost-ane-embed` 无 AppleNeuralEngine 链接（只有 Accelerate/CoreFoundation/Foundation/IOSurface/ICU/zlib/libc++/libSystem/libobjc）；
   新模式仅在 `--self-check --ane-segment` 分支进入；`wemm_ane_segment_tests` 在 `GHOSTANE_ANE_LIBRARY_PATH` 指向不存在库时仍运行
   `--self-check`（T20）并通过，报告保持 `device=cpu`、`profile=cpu-fp32-reference`、`ane_used=false`。
   当前分支不含 Core ML 模型加载实现；隔离性由不链接私有框架、只动态局部加载、T01/T02/T20 回归与上述无效库下 T20 通过共同保证。
4. **参考篡改拒绝**：`wemm_ane_segment_tests` 将 `text-en-basic.npz` 的 `recurrence/layer_00.mixer` 全取负 → exit 1，
   摘要与失败项给出 `profile=wemm-ane-fp16-segment-l0-gdn`、`bucket=segment/mixer_vs_official`、`cosine_gap`；
   将 `text-zh-basic.npz` 的 `recurrence/layer_00.mixer` 首元素改 NaN → exit 1，报告 `actual=null`、`deviation.reason` 含 non-finite，仍为合法 JSON。
5. **CLI 拒绝**：缺 `--self-check` 时的 `--ane-segment`、缺 `-m` 的 `--self-check --ane-segment` 均非零退出并有明确诊断；`--help` 列出实际选项。
6. **只读约束**：全部运行前后模型目录条目大小/mtime 相同；临时 MIL/权重只写入系统 `NSTemporaryDirectory()` 后清理，不写源目录。

## 自动化测试与重放记录

| 命令 | 真实退出码 | 结果 / 证据文件 |
| --- | ---: | --- |
| `cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo -DWEMM_MODEL_DIR=<model> && cmake --build build -j 8` | 0 | 0 warnings，生成 ghost-ane-embed / ane_trace / 6 个测试目标 |
| `./build/wemm_ane_segment_tests ./build/ghost-ane-embed <model> <ref>` | 0 | **229 checks, 0 failures**；`t22-wemm-0.9b-ane-segment.tests.txt` |
| `ctest --test-dir build --output-on-failure` | 0 | **6/6 passed**（Gemma tokenizer 因未提供 GGUF 显式 SKIP，与基线一致）；`t22-wemm-0.9b-ane-segment.ctest.txt`（blackbox、wemm_unit、wemm_tokenizer、wemm_selfcheck、wemm_ane_segment 全通过） |
| `./build/ghost-ane-embed -m <model> --self-check --ane-segment ...` | 0 | 27/27 checks，3/3 cases PASS；`.json/.stdout.txt/.stderr.txt` |
| 外部 numpy 复核（验收 venv） | 0 | 3/3 cosine ≥ 0.999；`.external-compare.txt` |
| `./build/ane_trace ... -- /bin/sleep 1` | 0 | child_exit=0，仅 F1/VMIN；`.trace-sleep-control.json` |
| `./build/ane_trace ... -- <T20 --self-check>` | 0 | child_exit=0，仅 F1/VMIN；`.trace-t20-cpu-control.json` |
| `./build/ane_trace ... -- <T22 --self-check --ane-segment>` | 0 | child_exit=0，17 个 ANE 活动通道与 F2+/VMAX；`.trace.json` |
| `GHOSTANE_ANE_LIBRARY_PATH=/nonexistent/... <T22>` | 2 | stage=dlopen；`.negative-dlopen.txt` |
| `GHOSTANE_ANE_LIBRARY_PATH=/usr/lib/libSystem.B.dylib <T22>` | 2 | stage=resolve_classes；`.negative-resolve-classes.txt` |
| `otool -L build/ghost-ane-embed` | 0 | 无 AppleNeuralEngine 链接；`.otool-L.txt` |
| `./build/ghost-ane-embed --help` | 0 | 新选项与隔离/诊断说明；`.help.txt` |

## 未决与范围说明

- 本证据只覆盖 **T22 离线单层段自检**（第 0 层 GDN `in_proj_qkv` → CPU FP32 GDN → `out_proj`），不是正式服务、全模型 ANE 加速或
  正式性能结论；报告明确 `formal_ane_success=false`、`full_model_ane=false`。
- 未宣称全部主干都在 ANE：CPU 仍承担词表查表、T20 参考前向、z/b/a 小投影、causal conv/GDN 递推/gated norm/门控。
- 覆盖官方 T19 短文本样例长度 7/11/24 token（ANE 空间填充 16/16/32）；64/512/2048/8192/32768 长度桶、MRL 逐桶逐维、
  长序列分块、多模态与完整模型服务属于对应后续工单 / T20、T24、T25b 等，本单不冒称覆盖。
- 私有 `AppleNeuralEngine.framework` 接口未公开且可能随 macOS 更新变化；实现通过运行时类/selector 探测与逐阶段错误
  （dlopen/resolve_classes/resolve_selectors/connection/compile/load/io_surface/evaluate）把接口不可用限定为清晰非零退出，不崩溃、不静默回退 CPU。
- 硬件计数器是全机 IOReport 视图，无 root 级按进程归属；通过同窗口空闲基线、sleep 与 T20 CPU 对照及运行期通道分布交叉验证，
  不使用单条计数伪造归属。转瞬即逝的后台 ANE 噪声可能影响机器负载高时的短窗口，重放时应保持主机相对空闲并检查基线通道。

