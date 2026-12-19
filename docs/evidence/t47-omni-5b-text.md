# T47 · WeMM-Embedding-Omni-5B 文本主干独立验收证据

- 工单：Ghost233/GhostAneEmbed#63（关联总工单 Ghost233/Ghost233HomeRepo#13，Timeline `tree=tree-612fa460725aa93b; tasks=issue-63`）
- 模型：`tencent/WeMM-Embedding-Omni-5B`（只读 3-shard safetensors，`/Volumes/外挂/cache/wemm-embedding-omni-5B-official`）
- 主机与系统：Apple M5 Pro（`Mac17,8`，`arm64`，64 GiB RAM，`macOS-27.2.1-arm64`）
- 引擎：`./build/ghost-ane-embed`（`ghost-ane-embed 0.1.0`，分支 `issue/63-t47-omni-5b-text-acceptance`，零 Python 运行时依赖，未静态链接私有 `AppleNeuralEngine.framework`）
- 外部参考环境：`/Volumes/外挂/cache/wemm-ref-venv/bin/python`（Python 3.12.15 / PyTorch 2.14.1 / Transformers 5.11.0 / NumPy 2.5.3）
- 执行档位：默认 `--ane-quant original` → `ane-fp16+cpu-fp32`（`privateANE+CPU`，116 个 FP16 私有 ANE 投影内核 + 尾 12 层 `mlp_down` CPU Accelerate FP32 + CPU FP32 GDN 递推/注意力辅助计算；详见第 6 节）
- 隔离环境：`HOME=/tmp/ghostane-t47-home`、`CFFIXED_USER_HOME=/tmp/ghostane-t47-home`、`TMPDIR=/Volumes/外挂/cache/ghostane-t47-cache/tmp`、独立缓存 `/Volumes/外挂/cache/ghostane-t47-cache/ane-cache`

## 1. 输入版本、配置、非对称 GDN 与只读源核对

| 项目 | 值 |
| --- | --- |
| `architectures` / `model_type` | `WeMMEmbeddingOmniModel` / `qwen3_5` / `qwen3_5_text` |
| 主干几何 | `hidden_size=2560`, `num_hidden_layers=32`（24 GDN + 8 full attention）, `num_attention_heads=16`, `num_key_value_heads=4`, `head_dim=256`, `intermediate_size=9216`, `vocab_size=248078` |
| 非对称 GDN 布局 | `linear_num_key_heads=16`, `linear_num_value_heads=32`, `linear_key_head_dim=128`, `linear_value_head_dim=128`（`v/k=2`，官方 `modeling_qwen3_5.py` 使用 `repeat_interleave(num_v_heads // num_k_heads, dim=2)`；主线 `kh = h * key_heads / heads` 精确等价） |
| 实测第 0 / 3 层张量形状 | L0: `in_proj_qkv=[8192,2560]`, `in_proj_z=[4096,2560]`, `in_proj_b/a=[32,2560]`, `out_proj=[2560,4096]`, `conv1d=[8192,1,4]`, `A_log/dt_bias=[32]`, `norm=[128]`；L3: `q_proj=[8192,2560]`, `k_proj/v_proj=[1024,2560]`, `o_proj=[2560,4096]` |
| 原生池化与维度 | `pooling_type=last`, `pooling_marker=<embedding>`（id `248077`）, `pooling_normalization=bf16_prefix`, `output_dimensions=2560`, `mrl_dimensions=[64, 128, 256, 512, 1024, 2560]`, `max_tokens=32768`, `function=wemm_ane_32l_h2560_64` |
| `config.json` SHA-256 | `deed51f57083845b5a66ded30cc2cc7d50702e9246dd2a3c92bc951c51b6ff65` |
| `tokenizer.json` SHA-256 | `9f42668a40f4f3e71cbd14654cc87c86d10a22181188399bbc75bc878799fabe` |
| `model.safetensors.index.json` SHA-256 | `9a95fa3849c4fb50787a8f6391c8379a48ceee32a0cc7f74a2bacb5982ed5d7c` |
| `model-00001-of-00003.safetensors` SHA-256 | `c1ce19d8eaa1fc200c118e5119a23b2bb931735fcafa041d49cd6aa8221ebf3b` |
| `model-00002-of-00003.safetensors` SHA-256 | `8b5bdfcfdd84ebc6b38a6454cf7204a02cd830c3159591e1e4ff555f4b26cbf5` |
| `model-00003-of-00003.safetensors` SHA-256 | `d661e0478f103b8f901dad3e4e05b1ee038fd575ab16d25c218aa27d4d8fd7ca` |
| 聚合 `weight_source_sha256` | `1d4c803a6109544a16e8bebf0a11a85017eb683b91a59073781abc7d6fd6cdea` |
| 2560 维 `index_signature` | `2f6fe29e8cc19851e6ea5ebb6f85263dfff88473a2f394c7d946f745116343e9` |
| `index_signature_preimage` | `GhostAneEmbed|index-signature-v1|model=wemm-embedding-omni-5b|dimensions=2560|normalization=bf16_prefix|weight_source_sha256=1d4c803a6109544a16e8bebf0a11a85017eb683b91a59073781abc7d6fd6cdea|profile=ane-fp16+cpu-fp32|compute_units=privateANE+CPU` |
| MRL `index_signatures` | `64`: `c90ef97f...428efa`, `128`: `460d4636...a2f90d9`, `256`: `30c036d5...a008aa`, `512`: `517d083f...70e80af`, `1024`: `58915e77...8fed76`, `2560`: `2f6fe29e...6343e9` |
| 只读源前后校验 | `source_readonly_unchanged=true` |
| 媒体塔诚实状态 | `vision`/`audio` 均上报 `available=false, loaded=false, state=unavailable`，理由为 `geometry is not yet adapted for hidden_size=2560 (implemented: 1024)`；图像/视频/音频请求返回 HTTP `501`（属后续 `#69 [T52b]`） |

## 2. 向量精度与边界验收（vs 官方 PyTorch CPU FP32）

阈值：FP16 档余弦 `>= 0.999`，有限值，`|L2 - 1| <= 0.005`（`bf16_prefix`）。

| 用例 | 维度 | Token（实测/参考） | HTTP | 余弦相似度 | `max_abs` | L2 范数 | `|L2-1|` | 延迟 (ms) | 结果 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `short_en_weather` | 64 | 13 / 13 | 200 | `0.9999572393` | `0.00390625` | `0.99988164` | `0.00011836` | `380.07` | PASS |
| `short_en_weather` | 128 | 13 / 13 | 200 | `0.9999371400` | `0.00292969` | `0.99990050` | `0.00009950` | `246.65` | PASS |
| `short_en_weather` | 256 | 13 / 13 | 200 | `0.9999242563` | `0.00341797` | `1.00013815` | `0.00013815` | `198.59` | PASS |
| `short_en_weather` | 512 | 13 / 13 | 200 | `0.9999112289` | `0.00292969` | `0.99973865` | `0.00026135` | `197.50` | PASS |
| `short_en_weather` | 1024 | 13 / 13 | 200 | `0.9998982467` | `0.00195313` | `1.00022945` | `0.00022945` | `245.79` | PASS |
| `short_en_weather` | 2560 | 13 / 13 | 200 | `0.9999011399` | `0.00195313` | `0.99981202` | `0.00018798` | `209.14` | PASS |
| `short_zh_ai` | 2560 | 18 / 18 | 200 | `0.9999334210` | `0.00146484` | `1.00000788` | `0.00000788` | `241.31` | PASS |
| `short_code_math` | 2560 | 25 / 25 | 200 | `0.9997135543` | `0.00170898` | `0.99987100` | `0.00012900` | `293.09` | PASS |
| `len_512_en` | 2560 | 510 / 510 | 200 | `0.9996224349` | `0.00222778` | `1.00039421` | `0.00039421` | `4602.62` | PASS |
| `len_2048_mixed` | 2560 | 2725 / 2725 | 200 | `0.9995307432` | `0.00219727` | `1.00024118` | `0.00024118` | `25978.26` | PASS |
| `len_8192_en` | 2560 | 8196 / 8196 | 200 | `0.9995256435` | `0.00213623` | `0.99991542` | `0.00008458` | `86629.84` | PASS |
| `boundary_32768`（独立热启动请求，见 `.boundary-32768.json`） | 2560 | 32768 / 32768 | 200 | n/a（仅有限/范数/边界） | n/a | `1.00012323` | `0.00012323` | `627370.82` | PASS |

- 批处理隔离（`batch_check`）：HTTP `200`，3 条输入余弦 `[0.9999011398509541, 0.9999334210253683, 0.9997135542598373]`，与单条请求逐位一致（`pass=true`）。
- `boundary_32768` 文本 SHA-256：`22ee9b73a8c0193b5d9623a6db294fe379a483b81e7983b752bdb711e016c1b9`（`overhead_tokens=4`）；`chunks=512`，`ane_kernels=59392`，`ane_eval_ms=41613.068`，`ane_pack_ms=37066.429`，`ane_unpack_ms=55314.628`，`cpu_aux_ms=492632.240`，`peak_rss_mb=4879.8`。

## 3. CLI / HTTP 拒绝与边界检查

| 检查项 | 预期 | 实测 | 关键诊断 | 结果 |
| --- | --- | --- | --- | --- |
| `--version` | rc `0` | rc `0` | `ghost-ane-embed 0.1.0` | PASS |
| `--pooling mean` | rc `1` | rc `1` | 明确拒绝并指名 `wemm-embedding-omni-5b`（仅支持 `last` + `<embedding>` 248077） | PASS |
| `--ane-quant w8a8` | rc `1` | rc `1` | `expected 96 calibrated projection kernels but model layout has 128` | PASS |
| `bad_dim=2561` | HTTP `400` | `400` | 支持 `[64, 128, 256, 512, 1024, 2560]` | PASS |
| `remote_image_url` | HTTP `400` | `400` | 禁止下载远端媒体 | PASS |
| `unadapted_vision_501` | HTTP `501` | `501` | 无 vision tower，纯文本服务仍可用 | PASS |
| `unadapted_audio_501` | HTTP `501` | `501` | 无 audio tower，其他模态仍可用 | PASS |
| `overlong_gt_32768`（32780 tok） | HTTP `400` | `400` | 明确拒绝超长输入，无静默截断 | PASS |
| `input_messages_conflict` | HTTP `400` | `400` | `'input' and 'messages' are mutually exclusive` | PASS |
| `/tokenize` | 如实上报 | `501` | `tokenizer endpoints are not implemented for WeMM serving in this build` | PASS |

## 4. 冷/热启动缓存、延迟与内存

| 指标 | 冷启动 (`cache_status=miss_prepared`) | 热启动 (`cache_status=hit`) |
| --- | ---: | ---: |
| 就绪耗时 (`ready_seconds`) | `25.354 s` | `18.202 s`（boundary 独立热启动：`20.776 s`） |
| `total_prepare_ms` | `25188.1` | `17964.5` |
| `weights_hash_ms` | `5256.2` | `0.0` |
| `cache_read_ms` / `cache_write_ms` | `0.0` / `1491.8` | `1169.2` / `0.0` |
| `ane_compile_ms` / `ane_load_ms` | `10243.5` / `576.3` | `9747.4` / `447.3` |
| `cached_weight_bytes` (116 ANE 核) | `6571950080` (~6.12 GiB) | `6571950080` |
| 准备阶段 `peak_rss_mb` | `9026.2` | `2179.1` |
| `cache_key` | `ff67915d83cc472621f1723ad16bdecbbd2b0639c4795730d5fb9295b74712a9` | 同左 |
| 热启动首条余弦 (`short_en_weather` d=2560) | `0.9999011398509541` | `0.9999011398509541`（逐位一致） |

- 短文本延迟（11 样本，`short_en_weather` d=2560）：`p50=211.6 ms`, `p95=227.02 ms`, `p99=227.23 ms`, `min=201.19 ms`, `max=227.28 ms`。
- 长文本分项耗时（冷启动服务）：`510 tok`: `4601.5 ms` (`ane_eval=556.5`, `cpu_aux=2726.0`, `chunks=8`)；`2725 tok`: `25976.9 ms` (`ane_eval=3063.0`, `cpu_aux=15832.5`, `chunks=43`)；`8196 tok`: `86628.5 ms` (`ane_eval=9428.3`, `cpu_aux=56425.5`, `chunks=129`, `peak_rss=10083.7 MB`)。

## 5. 硬件执行证据（`ioreg` 与 `ane_trace`）

- `ioreg -r -c H1xANELoadBalancer`：冷启动服务就绪时精确持有 **`116`** 个 `ghost-ane-embed` 客户端；按精确 PID 退出后归零（**`0`**）。
- `ane_trace`（`interval_ms=50`，`workload_rc=0`）：对比 `t47-omni-5b-text.trace-sleep.json` 与 `t47-omni-5b-text.trace-workload.json`：

| 通道 | 休眠基线 (`trace-sleep.json` workload) | 推理负载 (`trace-workload.json` workload) |
| --- | --- | --- |
| `PMP0/AF BW/ANE L0 RD` | 仅 `2GB/s`（`delta=4461`） | `31` 个活跃带宽档位，峰值达 **`64GB/s`**（`677` 次），`62GB/s`（`219`），`60GB/s`（`90`），`delta=95451` |
| `PMP0/AF BW/ANE L1 RD` | 仅 `2GB/s`（`delta=4461`） | `31` 个活跃带宽档位，峰值达 **`64GB/s`**（`703` 次），`delta=95450` |
| `PMP0/AF BW/ANE L1 RD+WR` | 仅 `2GB/s` | `31` 个活跃带宽档位，峰值达 **`64GB/s`**（`1038` 次），`delta=95451` |
| `PMP0/SOC-NI Util BW/SOC-NI8 ANE UP` | `delta=2` | `delta=3466`，活跃至 `64GB/s`（`677` 次） |
| `PMP0/SOC-NI Util BW/SOC-NI9 ANEXL U` | 无 | `delta=3264`，活跃至 `64GB/s`（`767` 次） |
| `PMP0/DCS Floor/ANE-DCS-BW` | 100% `F1` | `7` 个活跃档位（含 `F3..F8`） |
| `PMP0/SOC Floor/ANE-LNK0-AF-BW` | 100% `VMIN` | 出现 `VMAX`（27.48M）、`VOVD`（33.18M）、`VNOM`（15.88M） |
| `PMP0/SOC Floor/ANE-LNK1-AF-BW` | 100% `VMIN` | 出现 `VMAX`（27.62M）、`VOVD`（33.02M）、`VNOM`（15.88M） |

## 6. 实证根治：32 层 128 核触及私有 ANE 124 实例上限

在 Apple M5 Pro / macOS 27.2.1 实机上，原 32 层布局需要 128 个独立 `_ANEInMemoryModel`（4 核/层 × 32），在第 126 个核加载时触发 `com.apple.appleneuralengine Code=54 "Program load failed — no ANE resources (transient; retry)" _ANEErrorLoadStage=4`。通过独立 `/tmp` 探针验证了 4 项硬约束：

1. 活体 `_ANEInMemoryModel` 实例上限为 **124**（第 125 个 `loadWithQoS` 必报 `Code=54`）。
2. 多 procedure MIL（`func main` + `func p1`）不可用：不同权重文件报 `Code=10 verifyBundleAtPath: invalid model`；合并/同权重文件可编译加载但 `proc[1]` 执行报 `Code=34 Request cancelled`。
3. 仅调用 `unloadWithQoS` 而不释放 `_model` **不会**归还 `Code=54` 槽位（仅 dealloc 才会释放）。
4. 融合 FP16 `mlp_swiglu` MIL 可降至 96 核，但 ANE FP16 `sigmoid` 经 32 层累积后在长文本上跌破 `0.999`（`512: 0.99893`, `2048: 0.99860`, `8192: 0.99830`）；MIL 内使用 FP32 中间 `sigmoid/mul` 会导致 `ANECCompile()` 失败。

**最终方案**（`src/wemm_ane_model.cpp`）：设置 `kMaxResidentAnePrograms = 116`（预留 8 个槽位余量）。`0.9B`/`3B`（96 核）与 `W8A8`（99 核）**零改动**；对于 32 层（128 核）等超限模型，保留 **116/128（90.6%）** 个投影核常驻私有 ANE（全部 32 层 `gdn_in/out`、`attn_qkv/o`、`mlp_gate_up` + layers `0..19` 的 `mlp_down`），仅将尾 12 个 `mlp_down`（layers `20..31`）下放到已链接的 CPU Accelerate FP32（`cblas_sgemm`，`linear_forward`），无 `Code=54`、无 unload/reload 抖动、无新增依赖，并将 `512/2048/8192` 余弦全部拉升至 `0.99962 / 0.99953 / 0.99953`。

## 7. 离线单元测试与静态审计

- `./build/wemm_multishard_config_tests`：**69 checks, 0 failure(s)**（含新增 `T47 Omni 5B` 配置、命名、`IndexSignature` 隔离、3-shard 非对称 GDN `repeat_interleave(2)` vs 错误 tiled 配对 `cos=1.000000 vs 0.533321`、`forward` vs `forward_chunked`）。
- `./build/wemm_tests`：**54 checks, 0 failures**。
- `otool -L ./build/ghost-ane-embed`：仅链接系统公开框架与库（`Accelerate`, `CoreML`, `Foundation`, `IOSurface` 等），未链接私有 `AppleNeuralEngine.framework` 或 Python。
- 源码改动无硬编码 `/Volumes/` 路径。

## 8. 复现命令

```bash
# 1) 构建与离线单测
cmake --build build --target ghost-ane-embed ane_trace wemm_multishard_config_tests wemm_tests -j 8
./build/wemm_multishard_config_tests
./build/wemm_tests

# 2) 采集官方 PyTorch CPU FP32 参考（仅离线参考工具，服务零 Python 依赖）
PYTHONDONTWRITEBYTECODE=1 /Volumes/外挂/cache/wemm-ref-venv/bin/python -u tools/t47_reference/collect_official.py \
  --model-dir /Volumes/外挂/cache/wemm-embedding-omni-5B-official \
  --out-dir /Volumes/外挂/cache/ghostane-t47-cache/references-5b-fp32

# 3) 实机冷/热 ANE 验收（含 ioreg 与 ane_trace）
PYTHONDONTWRITEBYTECODE=1 HOME=/tmp/ghostane-t47-home CFFIXED_USER_HOME=/tmp/ghostane-t47-home \
  TMPDIR=/Volumes/外挂/cache/ghostane-t47-cache/tmp \
  /Volumes/外挂/cache/wemm-ref-venv/bin/python -u tools/t47_reference/run_acceptance.py \
  --exe ./build/ghost-ane-embed --ane-trace ./build/ane_trace \
  --model-dir /Volumes/外挂/cache/wemm-embedding-omni-5B-official \
  --reference-dir /Volumes/外挂/cache/ghostane-t47-cache/references-5b-fp32 \
  --cache-dir /Volumes/外挂/cache/ghostane-t47-cache/ane-cache \
  --evidence-dir docs/evidence --home-dir /tmp/ghostane-t47-home \
  --tmp-dir /Volumes/外挂/cache/ghostane-t47-cache/tmp --prefix t47-omni-5b-text
```

## 9. 证据文件清单

- `docs/evidence/t47-omni-5b-text.md`（本报告）
- `docs/evidence/t47-omni-5b-text.json` / `.responses.json`
- `docs/evidence/t47-omni-5b-text.boundary-32768.json` / `.boundary-32768.log`
- `docs/evidence/t47-omni-5b-text.service-cold.log` / `.service-warm.log`
- `docs/evidence/t47-omni-5b-text.ane-ioreg-H11ANEIn.txt` / `.ane-ioreg-during.txt`
- `docs/evidence/t47-omni-5b-text.trace-sleep.json` / `.trace-workload.json` / `.trace-workload.log`
- `tools/t47_reference/collect_official.py` / `tools/t47_reference/run_acceptance.py`
