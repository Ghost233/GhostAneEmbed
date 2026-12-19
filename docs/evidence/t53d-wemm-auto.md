# T53d 私有 ANE 自动选档联验证据（WeMM-Embedding-Omni-0.9B）

工单：Ghost233/GhostAneEmbed#76（父项 Home Repo #13，用户故事 14）。

- 采集时间（UTC）：2026-12-19T05:31:36Z
- 机器 / 系统：macOS-27.2.1-arm64-arm-64bit / arm64（Apple M5 Pro）
- 工作树 HEAD / 分支：096a981ad5df9cb1bfe31f3d50a0d508bcf76c32fa5a50268e4021029ace7ed7 / issue/76-t53d-private-ane-auto-quant
- 引擎二进制：/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t53d-private-ane-auto-quant/build/ghost-ane-embed（sha256 73e6dc9c8efe9473c67ea2e5a1ccfa86ed988643602ee6bf7d9c3327bd89d588，运行时零 Python 依赖；Python 仅用于外部验收/参考比较）
- 只读模型源：/Volumes/外挂/cache/wemm-embedding-omni-0.9B-official（前后文件清单/大小/mtime/小文件 SHA-256 不变：True）
- 独立参考：官方 PyTorch FP32 `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t53d-private-ane-auto-quant/tools/wemm_reference/references/WeMM-Embedding-Omni-0.9B`；W4A16 同源 CPU FP32 反量化 `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t53d-private-ane-auto-quant/tools/t31b_reference/references/WeMM-W4A16-cpu-fp32-dequant`
- 输入版本 input_version（/props.weight_source_sha256）：`047f7b43bf7face5fafb4e1843cf5cebea9424c4f7e2e2f3767afc51831b4557`
- 运行设备 device（/props.quant_selection.device）：`arm64/Mac17,8/Apple M5 Pro`
- 缓存根：/Volumes/外挂/cache/ghostane-t53d-cache（由只读 t23-cache 克隆，随后由真实引擎准备各档）
- 检查汇总：209 checks / 0 failures；子进程退出码记录：{'explicit-fp16': 0, 'explicit-w8a16': 0, 'explicit-w8a8': 0, 'explicit-w4a16': 0, 'auto-no-records': 0, 'auto-full-measured': 0, 'auto-select-fp16': 0, 'auto-select-w8a16': 0, 'auto-select-w8a8': 0, 'auto-select-w8a8-warm': 0, 'auto-select-w4a16': 0, 'auto-select-w4a16-warm': 0, 'auto-empty-records': 0, 'auto-device-mismatch': 0, 'auto-backend-mismatch': 0, 'auto-input-version-mismatch': 0, 'auto-accuracy-fail': 0, 'auto-damaged-records': 0, 'auto-unimplemented-alias': 0, 'explicit-w4a16-ignores-records': 0}

## 结论与实现语义

- WeMM 私有 ANE 的 `ane_quant_implemented_profiles` 纳入四个真实可执行档位：`ane-fp16+cpu-fp32`、`ane-w8a16+cpu-fp32`、`ane-w8a8+cpu-fp32`、`ane-w4a16+cpu-fp32`；Core ML EmbeddingGemma 2 的 implemented 集合保持 `{fp16}`，既有 auto 契约未改动。
- `--ane-quant auto` 复用 T32 记录/阈值规则：先按 backend、model、只读 input_version 过滤，WeMM 额外按运行时 device 过滤；按实际 `effective_profile` 去重分组；逐记录检查 finite、L2 归一化、逐桶逐维标记、参考类型与余弦门限（FP16 官方 ≥0.999；W8A16/W8A8 官方 ≥0.995；W4A16 同源 CPU FP32 反量化 ≥0.995）及正性能数据；在已实现的合格候选中按最高实测吞吐选档，平局取较低 p50 再按档位名。
- 选中真实量化档位后，引擎按该档位实际模式准备/加载权重与私有 ANE 内核，元数据 `requested_quant=auto`、`effective_profile/profile` 为实际档位、`weight_*` 为实际精度/存储；auto 缓存条目放在实际档位根目录下但 key/index/manifest 均带 `requested_quant=auto`，与显式档位隔离。
- 无记录/空记录/设备不匹配/后端或源版本不匹配/精度不达标/损坏记录项/仅有未实现档位名时，稳定回退保真基线 `ane-fp16+cpu-fp32` 并报告原因；语法损坏或缺失的 records 文件仍按 T32 契约在监听前退出码 1 拒绝。

## CLI 逐项输入 / 预期 / 实际

| 输入（真实 ghost-ane-embed 进程） | 预期 | 实际 | 结果 |
| --- | --- | --- | --- |
| `ghost-ane-embed --help` | exit 0; help documents four WeMM auto profiles, device match, requested_quant=auto cache isolation and records option | exit=0; help contains T53d contract | PASS |
| `ghost-ane-embed --ane-quant auto --version` | exit 0 | exit=0; auto accepted in CLI parsing | PASS |
| `ghost-ane-embed --ane-quant bogus --version` | exit 2; unknown --ane-quant value | exit=2; unknown rejected | PASS |
| `ghost-ane-embed --ane-quant` | exit 2; missing --ane-quant value | exit=2; missing value rejected | PASS |
| `ghost-ane-embed --ane-quant auto --ane-quant-records /tmp/x --self-check -m /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official` | exit 2; --ane-quant-records is serving-only | exit=2; serving-only rejected | PASS |
| `ghost-ane-embed -m /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official --host 127.0.0.1 --port 52946 --cache-dir /Volumes/外挂/cache/ghostane-t53d-cache --ane-quant auto --ane-quant-records /tmp/ghostane-t53d-tmp/t53d-records-that-do-not-exist.json` | exit 1; missing records file exits 1 before listen; no listening | exit=1; error contains 'cannot read quant records file'; listening=False | PASS |
| `ghost-ane-embed -m /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official --host 127.0.0.1 --port 52947 --cache-dir /Volumes/外挂/cache/ghostane-t53d-cache --ane-quant auto --ane-quant-records /Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t53d-private-ane-auto-quant/docs/evidence/t53d-records/wemm-malformed.json` | exit 1; malformed JSON records file exits 1 before listen; no listening | exit=1; error contains 'invalid quant records JSON'; listening=False | PASS |
| `ghost-ane-embed -m /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official --host 127.0.0.1 --port 52948 --cache-dir /Volumes/外挂/cache/ghostane-t53d-cache --ane-quant auto --ane-quant-records /Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t53d-private-ane-auto-quant/docs/evidence/t53d-records/wemm-bad-format.json` | exit 1; wrong records format exits 1 before listen; no listening | exit=1; error contains 'format'; listening=False | PASS |

## 显式档位精度与性能实测（选档记录来源）

所有档位使用同一只读源、同一 3 条文本 × 5 个 MRL 维度精度用例和同一性能负载（单条 40 次、数组批量 3 条 × 20 次，已预热）。记录值直接来自下表的本次真实进程实测，不是复用其他后端或历史数据。

| 档位 | requested / effective | 权重/激活精度 | 参考 / 门限 | 最小余弦 | 精度通过 | 最大 L2 误差 | 单条 p50 ms | 批量 3 条 p50 ms | 有效吞吐 vectors/s | tokens/s | cache（冷/热） | 峰值 RSS MB | ANE layers/kernels | 退出码 |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- | ---: |
| fp16 | fp16 / ane-fp16+cpu-fp32 | fp16 / fp16 | official-pytorch-fp32 ≥ 0.999 | 0.999880200 | 15/15 | 0.000805 | 38.271 | 166.831 | 17.665 | 247.3 | hit=false status=miss_prepared key=3d36c707e89ac9f1… | 2079.6 | 24/96 | 0 |
| w8a16 | w8a16 / ane-w8a16+cpu-fp32 | int8-per-output-channel-symmetric / fp16 | official-pytorch-fp32 ≥ 0.995 | 0.999451447 | 15/15 | 0.001056 | 35.399 | 153.953 | 19.040 | 266.6 | hit=false status=miss_prepared key=89f455feea8e2bdf… | 2084.8 | 24/96 | 0 |
| w8a8 | w8a8 / ane-w8a8+cpu-fp32 | int8-per-output-channel-symmetric / int8-per-input-channel-calibrated-symmetric-shared-unit-qdq-dequantized-to-fp16 | official-pytorch-fp32 ≥ 0.995 | 0.998841885 | 15/15 | 0.000718 | 58.724 | 224.927 | 12.379 | 173.3 | hit=false status=miss_prepared key=1eb3b265d03c4e11… | 2207.6 | 24/192 | 0 |
| w4a16 | w4a16 / ane-w4a16+cpu-fp32 | int4-per-output-channel-symmetric / fp16 | same-source-cpu-fp32-dequantized ≥ 0.995 | 0.999981452 | 15/15 | 0.000475 | 34.973 | 190.439 | 15.646 | 219.1 | hit=false status=miss_prepared key=93ee65e3426d03f1… | 2220.0 | 24/96 | 0 |

### 精度逐项（输入 / 预期 / 实际）

每格为 `余弦 / L2 误差 / 字段匹配`；完整逐项记录（含 HTTP 响应与每维输出）见 JSON 与 responses 文件。预期：HTTP 200、对应维度、有限值、L2 误差 ≤0.005、余弦达到该档门限、元数据档位/精度字段一致。

| 输入（case__dim） | fp16（≥0.999） | w8a16（≥0.995） | w8a8（≥0.995） | w4a16（≥0.995） | 自动回退 fp16 |
| --- | --- | --- | --- | --- | --- |
| text-en-basic__64 | 0.999949 / 1.95e-04 / o | 0.999792 / 5.41e-04 / o | 0.999601 / 7.18e-04 / o | 0.999986 / 3.83e-04 / o | 0.999949 / 1.95e-04 / o |
| text-en-basic__128 | 0.999926 / 1.98e-04 / o | 0.999701 / 4.24e-04 / o | 0.999390 / 2.59e-04 / o | 0.999988 / 1.11e-04 / o | 0.999926 / 1.98e-04 / o |
| text-en-basic__256 | 0.999906 / 4.65e-04 / o | 0.999641 / 4.84e-04 / o | 0.999129 / 4.35e-04 / o | 0.999984 / 2.99e-05 / o | 0.999906 / 4.65e-04 / o |
| text-en-basic__512 | 0.999884 / 8.05e-04 / o | 0.999594 / 4.47e-04 / o | 0.998931 / 1.16e-04 / o | 0.999983 / 8.92e-05 / o | 0.999884 / 8.05e-04 / o |
| text-en-basic__1024 | 0.999880 / 3.12e-05 / o | 0.999517 / 3.74e-05 / o | 0.998842 / 5.16e-05 / o | 0.999981 / 2.44e-04 / o | 0.999880 / 3.12e-05 / o |
| text-zh-basic__64 | 0.999957 / 4.20e-04 / o | 0.999883 / 8.41e-05 / o | 0.999723 / 3.05e-04 / o | 0.999993 / 4.75e-04 / o | 0.999957 / 4.20e-04 / o |
| text-zh-basic__128 | 0.999937 / 3.66e-04 / o | 0.999830 / 9.96e-05 / o | 0.999579 / 9.81e-05 / o | 0.999990 / 2.12e-04 / o | 0.999937 / 3.66e-04 / o |
| text-zh-basic__256 | 0.999921 / 1.68e-04 / o | 0.999738 / 2.31e-04 / o | 0.999414 / 4.71e-04 / o | 0.999989 / 2.31e-04 / o | 0.999921 / 1.68e-04 / o |
| text-zh-basic__512 | 0.999913 / 5.62e-05 / o | 0.999685 / 2.20e-05 / o | 0.999299 / 1.84e-06 / o | 0.999989 / 6.88e-05 / o | 0.999913 / 5.62e-05 / o |
| text-zh-basic__1024 | 0.999906 / 1.03e-04 / o | 0.999646 / 2.41e-04 / o | 0.999222 / 8.38e-05 / o | 0.999990 / 7.16e-05 / o | 0.999906 / 1.03e-04 / o |
| text-mixed-short__64 | 0.999927 / 1.27e-04 / o | 0.999770 / 1.06e-03 / o | 0.999627 / 3.44e-04 / o | 0.999990 / 3.32e-04 / o | 0.999927 / 1.27e-04 / o |
| text-mixed-short__128 | 0.999903 / 1.83e-05 / o | 0.999660 / 4.51e-04 / o | 0.999473 / 2.82e-04 / o | 0.999987 / 3.47e-04 / o | 0.999903 / 1.83e-05 / o |
| text-mixed-short__256 | 0.999906 / 1.20e-04 / o | 0.999561 / 2.25e-04 / o | 0.999310 / 4.08e-04 / o | 0.999985 / 4.28e-04 / o | 0.999906 / 1.20e-04 / o |
| text-mixed-short__512 | 0.999897 / 2.48e-05 / o | 0.999497 / 2.47e-05 / o | 0.999212 / 8.33e-05 / o | 0.999982 / 1.06e-04 / o | 0.999897 / 2.48e-05 / o |
| text-mixed-short__1024 | 0.999889 / 4.08e-05 / o | 0.999451 / 1.44e-04 / o | 0.999093 / 3.09e-04 / o | 0.999983 / 2.13e-04 / o | 0.999889 / 4.08e-05 / o |

## 自动选档与回退联验矩阵

| 场景 / 输入 records | 预期选择 | 实际 requested / effective / decision / reason / selected | 记录计数（总/匹配/唯一/拒绝） | 缓存根 / 状态 / key | 最小余弦 | 结果 |
| --- | --- | --- | --- | --- | ---: | --- |
| 无 records 源（--ane-quant auto，不传 records） | fallback-original / no-records-source / ane-fp16+cpu-fp32 / auto fp16 冷缓存 | auto / ane-fp16+cpu-fp32 / fallback-original / no-records-source / None | 0/0/0/0 | wemm-ane-fp16 / miss_prepared / 19ba50b0f6631982… | 0.999880200 | PASS |
| 全量实测记录（4 档合格，自动选最快）`wemm-measured-records.json` | selected / ane-w8a16+cpu-fp32（4 档按实测吞吐排序） | auto / ane-w8a16+cpu-fp32 / selected / fastest-qualified-profile / ane-w8a16+cpu-fp32 | 4/4/4/0 | wemm-ane-w8a16 / miss_prepared / 8c0d87735da09907… | 0.999451447 | PASS |
| 单档正例 `wemm-select-fp16.json` | selected / ane-fp16+cpu-fp32（唯一合格候选） | auto / ane-fp16+cpu-fp32 / selected / fastest-qualified-profile / ane-fp16+cpu-fp32 | 1/1/1/0 | wemm-ane-fp16 / hit / 19ba50b0f6631982… | 0.999880200 | PASS |
| 单档正例 `wemm-select-w8a16.json` | selected / ane-w8a16+cpu-fp32（唯一合格候选） | auto / ane-w8a16+cpu-fp32 / selected / fastest-qualified-profile / ane-w8a16+cpu-fp32 | 1/1/1/0 | wemm-ane-w8a16 / hit / 8c0d87735da09907… | 0.999451447 | PASS |
| 单档正例 `wemm-select-w8a8.json` | selected / ane-w8a8+cpu-fp32（唯一合格候选） | auto / ane-w8a8+cpu-fp32 / selected / fastest-qualified-profile / ane-w8a8+cpu-fp32 | 1/1/1/0 | wemm-ane-w8a8 / miss_prepared / 6baa2aa14c509925… | 0.998841885 | PASS |
| 单档正例 `wemm-select-w4a16.json` | selected / ane-w4a16+cpu-fp32（唯一合格候选） | auto / ane-w4a16+cpu-fp32 / selected / fastest-qualified-profile / ane-w4a16+cpu-fp32 | 1/1/1/0 | wemm-ane-w4a16 / miss_prepared / 17ba10d6aa9f4769… | 0.999981452 | PASS |
| 空数组 `wemm-empty-records.json`（合法无候选） | fallback / no-records / ane-fp16+cpu-fp32 / auto fp16 cache hit | auto / ane-fp16+cpu-fp32 / fallback-original / no-records / None | 0/0/0/0 | wemm-ane-fp16 / hit / 19ba50b0f6631982… | 0.999880200 | PASS |
| 设备不匹配 `wemm-device-mismatch.json`（device 改为其他设备） | fallback / no-matching-records / ane-fp16+cpu-fp32（不借用他机性能） | auto / ane-fp16+cpu-fp32 / fallback-original / no-matching-records / None | 4/0/0/0 | wemm-ane-fp16 / hit / 19ba50b0f6631982… | 0.999880200 | PASS |
| 后端不匹配 `wemm-backend-mismatch.json`（Core ML Gemma 高吞吐记录） | fallback / no-matching-records / ane-fp16+cpu-fp32（不借用 Core ML 性能） | auto / ane-fp16+cpu-fp32 / fallback-original / no-matching-records / None | 1/0/0/0 | wemm-ane-fp16 / hit / 19ba50b0f6631982… | 0.999880200 | PASS |
| 输入版本不匹配 `wemm-input-version-mismatch.json` | fallback / no-matching-records / ane-fp16+cpu-fp32 | auto / ane-fp16+cpu-fp32 / fallback-original / no-matching-records / None | 4/0/0/0 | wemm-ane-fp16 / hit / 19ba50b0f6631982… | 0.999880200 | PASS |
| 精度不达标 `wemm-accuracy-fail.json`（四档均低于各自门限） | fallback / no-qualified-profiles；rejected 四项 accuracy-below-threshold | auto / ane-fp16+cpu-fp32 / fallback-original / no-qualified-profiles / None | 4/4/4/4 | wemm-ane-fp16 / hit / 19ba50b0f6631982… | 0.999880200 | PASS |
| 损坏记录项 `wemm-damaged-records.json`（缺精度/缺性能/零时延/门控失败） | fallback / no-qualified-profiles；rejected 分别为 missing-accuracy、missing-performance、invalid-performance、accuracy-gates-failed | auto / ane-fp16+cpu-fp32 / fallback-original / no-qualified-profiles / None | 4/4/4/4 | wemm-ane-fp16 / hit / 19ba50b0f6631982… | 0.999880200 | PASS |
| 非实际档位名 `wemm-unimplemented-alias.json`（effective_profile=w4a16） | fallback / no-implemented-profiles；profile-not-implemented | auto / ane-fp16+cpu-fp32 / fallback-original / no-implemented-profiles / None | 1/1/1/1 | wemm-ane-fp16 / hit / 19ba50b0f6631982… | 0.999880200 | PASS |
| 显式优先 `--ane-quant w4a16 --ane-quant-records wemm-select-w8a16.json` | requested_quant=w4a16 / ane-w4a16+cpu-fp32 / 无 quant_selection / 命中显式 w4 缓存 | w4a16 / ane-w4a16+cpu-fp32 / explicit / records-ignored / None | 0/0/0/0 | wemm-ane-w4a16 / hit / 93ee65e3426d03f1… | 0.999981452 | PASS |

### 选中/回退后的精度与显式一致性

| 运行 | 实际档位 | 参考 / 门限 | 精度通过 | 最小余弦 | 最大 L2 误差 | 与显式同档最大绝对差 | 说明 |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| auto-no-records | ane-fp16+cpu-fp32 | official-pytorch-fp32 ≥ 0.999 | 15/15 | 0.999880200 | 0.000805 | - |  |
| auto-full-measured | ane-w8a16+cpu-fp32 | official-pytorch-fp32 ≥ 0.995 | 15/15 | 0.999451447 | 0.001056 | 0.000e+00 | selected fastest w8a16; auto output matches explicit same profile |
| auto-select-fp16 | ane-fp16+cpu-fp32 | official-pytorch-fp32 ≥ 0.999 | 15/15 | 0.999880200 | 0.000805 | 0.000e+00 | selected profile auto output matches explicit same profile |
| auto-select-w8a16 | ane-w8a16+cpu-fp32 | official-pytorch-fp32 ≥ 0.995 | 15/15 | 0.999451447 | 0.001056 | 0.000e+00 | selected profile auto output matches explicit same profile |
| auto-select-w8a8 | ane-w8a8+cpu-fp32 | official-pytorch-fp32 ≥ 0.995 | 15/15 | 0.998841885 | 0.000718 | 0.000e+00 | selected profile auto output matches explicit same profile |
| auto-select-w8a8-warm | ane-w8a8+cpu-fp32 | official-pytorch-fp32 ≥ 0.995 | 15/15 | 0.998841885 | 0.000718 | 0.000e+00 | warm hit; auto output stable vs cold auto |
| auto-select-w4a16 | ane-w4a16+cpu-fp32 | same-source-cpu-fp32-dequantized ≥ 0.995 | 15/15 | 0.999981452 | 0.000475 | 0.000e+00 | selected profile auto output matches explicit same profile |
| auto-select-w4a16-warm | ane-w4a16+cpu-fp32 | same-source-cpu-fp32-dequantized ≥ 0.995 | 15/15 | 0.999981452 | 0.000475 | 0.000e+00 | warm hit; auto output stable vs cold auto |
| auto-empty-records | ane-fp16+cpu-fp32 | official-pytorch-fp32 ≥ 0.999 | 15/15 | 0.999880200 | 0.000805 | 0.000e+00 | fallback fidelity output matches explicit fp16 |
| auto-device-mismatch | ane-fp16+cpu-fp32 | official-pytorch-fp32 ≥ 0.999 | 15/15 | 0.999880200 | 0.000805 | 0.000e+00 | fallback fidelity output matches explicit fp16 |
| auto-backend-mismatch | ane-fp16+cpu-fp32 | official-pytorch-fp32 ≥ 0.999 | 15/15 | 0.999880200 | 0.000805 | 0.000e+00 | fallback fidelity output matches explicit fp16 |
| auto-input-version-mismatch | ane-fp16+cpu-fp32 | official-pytorch-fp32 ≥ 0.999 | 15/15 | 0.999880200 | 0.000805 | 0.000e+00 | fallback fidelity output matches explicit fp16 |
| auto-accuracy-fail | ane-fp16+cpu-fp32 | official-pytorch-fp32 ≥ 0.999 | 15/15 | 0.999880200 | 0.000805 | 0.000e+00 | fallback fidelity output matches explicit fp16 |
| auto-damaged-records | ane-fp16+cpu-fp32 | official-pytorch-fp32 ≥ 0.999 | 15/15 | 0.999880200 | 0.000805 | 0.000e+00 | fallback fidelity output matches explicit fp16 |
| auto-unimplemented-alias | ane-fp16+cpu-fp32 | official-pytorch-fp32 ≥ 0.999 | 15/15 | 0.999880200 | 0.000805 | 0.000e+00 | fallback fidelity output matches explicit fp16 |
| explicit-w4a16-ignores-records | ane-w4a16+cpu-fp32 | same-source-cpu-fp32-dequantized ≥ 0.995 | 15/15 | 0.999981452 | 0.000475 | 0.000e+00 | explicit priority run matches explicit w4a16 |

## 档位、缓存键与索引/manifest 隔离

| 实际档位 | cache root | 显式 key（index 文件名前缀） | auto key（index 文件名前缀） | key 不同 | auto index requested/profile | auto manifest requested / profile / effective_profile / weight_storage | 结果 |
| --- | --- | --- | --- | ---: | --- | --- | --- |
| ane-fp16+cpu-fp32 | wemm-ane-fp16 | 3d36c707e89ac9f1… (index-75a37a9adf23…) | 19ba50b0f6631982… (index-960ca32ff893…) | True | auto / ane-fp16 | auto / ane-fp16 / ane-fp16+cpu-fp32 / fp16-row-major-ane-weight-file | PASS |
| ane-w8a16+cpu-fp32 | wemm-ane-w8a16 | 89f455feea8e2bdf… (index-ba66f0fad719…) | 8c0d87735da09907… (index-57bbcda26f30…) | True | auto / ane-w8a16 | auto / ane-w8a16 / ane-w8a16+cpu-fp32 / int8-qweight+fp16-per-output-channel-scale+int8-zero-point | PASS |
| ane-w8a8+cpu-fp32 | wemm-ane-w8a8 | 1eb3b265d03c4e11… (index-5889715a88ff…) | 6baa2aa14c509925… (index-0b048ec1d8be…) | True | auto / ane-w8a8 | auto / ane-w8a8 / ane-w8a8+cpu-fp32 / int8-qweight+fp16-per-output-channel-scale+int8-zero-point-ane-weight-file-constexpr-affine-dequantize | PASS |
| ane-w4a16+cpu-fp32 | wemm-ane-w4a16 | 93ee65e3426d03f1… (index-4662db9089be…) | 17ba10d6aa9f4769… (index-6f4d41592e9b…) | True | auto / ane-w4a16+cpu-fp32 | auto / ane-w4a16+cpu-fp32 / ane-w4a16+cpu-fp32 / int4-packed-qweight+fp16-per-output-channel-scale | PASS |

- auto 4 个实际档位 key 两两不同：True
- auto 4 个实际档位签名与对应显式档位在 64/128/256/512/1024 五维均不同：True
- auto 选中 fp16 与 auto 回退 fp16 共用同一 auto key/IndexSignature（同实际档位同 requested_quant=auto），且均不同于显式 fp16：True

## IndexSignature 隔离（五维 MRL）

| 维度 | explicit fp16 | auto fp16（选中与回退相同） | explicit w8a16 | auto w8a16 | explicit w8a8 | auto w8a8 | explicit w4a16 | auto w4a16 | 对应 auto≠explicit | 四个 auto 两两不同 |
| ---: | --- | --- | --- | --- | --- | --- | --- | --- | ---: | ---: |
| 64 | 32d121d5b4a3d8fe… | 1c5960d6ae321a15… | c43b2be4bb4d7b1d… | 02e51b7e3a83e3e0… | cf695bafbeeb9568… | 154579d1f6bb5e4c… | 24819a1c49844027… | 44a6212e83c58635… | True | True |
| 128 | caf2d9d2a184b3e0… | a9fc125787d11fd0… | 00b3b51449bfd3b9… | f3a15609acd72511… | b7bf1b0afb55fb1c… | cc51312eb80d4c67… | 8c7a707466f350a6… | 76aaba7e8216d7a3… | True | True |
| 256 | 9bffc1661bcfc435… | 139358c48e12a174… | 36b614fb216b5893… | 9246d438b308fa6d… | de4879a9cc7560c1… | be4212163afeb66d… | 4a8be9fa0406be74… | 0e0463d4936c2a10… | True | True |
| 512 | 8f181bce6e21d223… | ab3c5f4f3c961a23… | 0c983ca0a0a84993… | d8a3a6471ad98d0b… | cea21475b52d5fd2… | 2924c2a80957f070… | a8530a78181d330f… | 1ecdce273623497e… | True | True |
| 1024 | 5f752279841453cf… | 824f68957a840518… | c6260ca9301d212d… | 24e3eb1b52112f0d… | c6d068eb06f9339e… | ec955c8c5f2d425f… | e3ddeb14598c2f61… | f6de9483e9519ff2… | True | True |

完整 64-hex 签名、preimage 与逐档字段见 [t53d-wemm-auto.json](t53d-wemm-auto.json)。

## 记录文件与负例夹具（可重放）

均保存在 `docs/evidence/t53d-records/`：
- `wemm-measured-records.json`：四个显式档位本次实测精度/性能记录（auto 正例全量输入）。
- `wemm-select-{fp16,w8a16,w8a8,w4a16}.json`：仅保留单一档位记录的强制选择正例。
- `wemm-empty-records.json`、`wemm-device-mismatch.json`、`wemm-backend-mismatch.json`、`wemm-input-version-mismatch.json`、`wemm-accuracy-fail.json`、`wemm-damaged-records.json`、`wemm-unimplemented-alias.json`：合法 JSON 但应回退/不借用的场景。
- `wemm-malformed.json`、`wemm-bad-format.json`：语法/格式损坏文件，服务启动前 exit 1 拒绝。

## 未决风险与范围

- 本证据覆盖 WeMM 0.9B 官方 BF16 safetensors + 64-token 短桶的真实 auto 选档/回退/隔离；其他源格式（GGUF/MLX）、长序列桶与媒体塔不在 T53d 新增范围，沿用对应工单证据。
- 选档记录中的性能值来自本次同机同负载实测，是描述性数据而非绝对上限；系统负载会改变数值，但选择规则始终以记录中的实测吞吐/时延为准。
- 未执行任何 git add/commit/push；所有真实引擎子进程按精确 PID SIGTERM 并 wait 回收。

