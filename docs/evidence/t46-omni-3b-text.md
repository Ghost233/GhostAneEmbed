# T46 · WeMM-Embedding-Omni-3B 文本主干独立验收证据

- 工单：Ghost233/GhostAneEmbed#62（关联总工单 Ghost233/Ghost233HomeRepo#13，对应用户故事 9、20）
- 模型：`tencent/WeMM-Embedding-Omni-3B`（只读双 shard safetensors，`/Volumes/外挂/cache/wemm-embedding-omni-3B-official`，`dr-xr-xr-x`）
- 主机与系统：Apple M5 Pro（`Mac17,8`，`arm64`，64 GiB RAM，`macOS-27.2.1-arm64`）
- 引擎：`./build/ghost-ane-embed`（`ghost-ane-embed 0.1.0`，分支 `issue/62-t46-omni-3b-text-acceptance`，零 Python 运行时依赖）
- 外部参考环境：`/Volumes/外挂/cache/wemm-ref-venv/bin/python`（Python 3.12.15 / PyTorch 2.14.1 / Transformers 5.11.0 / NumPy 2.5.3 / Safetensors 0.8.0）
- 执行档位：默认 `--ane-quant original` → `ane-fp16+cpu-fp32`（`privateANE+CPU`，96 个 FP16 ANE 投影/MLP 内核，CPU FP32 GDN 递推与注意力辅助计算）
- 隔离环境：`HOME=/tmp/ghostane-t46-home`、`CFFIXED_USER_HOME=/tmp/ghostane-t46-home`、`TMPDIR=/tmp/ghostane-t46-tmp`、独立缓存 `/Volumes/外挂/cache/ghostane-t46-cache/ane-cache`

## 1. 输入版本、配置与只读源核对

| 项目 | 值 |
| --- | --- |
| `architectures` / `model_type` | `WeMMEmbeddingOmniModel` / `qwen3_5` / `qwen3_5_text` |
| 主干几何 | `hidden_size=2048`, `num_hidden_layers=24`（18 GDN + 6 full attention）, `num_attention_heads=8`, `num_key_value_heads=2`, `head_dim=256`, `intermediate_size=6144`, `linear_num_key_heads=16`, `linear_num_value_heads=16`, `linear_key_head_dim=128`, `linear_value_head_dim=128`, `vocab_size=248078` |
| 原生池化与维度 | `pooling_type=LAST`, `pooling_marker=<embedding>`（id `248077`）, `pooling_normalization=bf16_prefix`, `output_dimensions=2048`, `mrl_dimensions=[64, 128, 256, 512, 1024, 2048]`, `max_tokens=32768` |
| 双 shard 资产 | `model.safetensors.index.json`（1163 个张量：shard1=760 / 4.6G，shard2=403 / 1.5G）；文本主干 320/320 全为 BF16，`missing=0`，`bad_shape=0`；其余前缀 `audio=545`, `visual=297`, `logit_scale=1` |
| `config.json` SHA-256 | `5166ba35d846c4701119aa98c748cd31389be219e213ff5a9648388b670cb5bd` |
| `tokenizer.json` SHA-256 | `9f42668a40f4f3e71cbd14654cc87c86d10a22181188399bbc75bc878799fabe` |
| `model.safetensors.index.json` SHA-256 | `c7564d707672d7c535783584bf090e1fea0210807705f162f368c9de6bba538d` |
| `model-00001-of-00002.safetensors` SHA-256 | `4c682762650e878d4288112b0185b2078e0394ab4d876c6623861e2db157da92` |
| `model-00002-of-00002.safetensors` SHA-256 | `419a10803fa8f11ff7b4ed02d3106c9d09435e14766d58ac2c69581170fefebb` |
| 聚合 `weight_source_sha256` | `502141e48322adfc57fba2174402e74259bde70095c06df028bf7e0a7efe3871` |
| 2048 维 `index_signature` | `f62acb9651bfca88b0350205132652746f66278f6f8cee48419c69027cfef733` |
| `index_signature_preimage` | `GhostAneEmbed|index-signature-v1|model=wemm-embedding-omni-3b|dimensions=2048|normalization=bf16_prefix|weight_source_sha256=502141e48322adfc57fba2174402e74259bde70095c06df028bf7e0a7efe3871|profile=ane-fp16+cpu-fp32|compute_units=privateANE+CPU` |
| 只读源前后校验 | `source_readonly_unchanged=true`（参考采集与真实服务全流程前后文件名、字节数、mtime 均未变） |
| 媒体塔诚实状态 | 3B `vision_config`（`depth=24, out_hidden_size=2048`）与 `audio_config`（Whisper `32x1280`, `num_mel_bins=128`, Q-Former `out_hidden_size=2048`）尚未适配（归后续 `#68 [T52a]`），本单 `/props` 与 `/v1/models` 诚实上报 `modalities=["text"]`、`vision.available=false (unavailable)`、`audio.available=false (unavailable)`，`vision_source.hidden=0 / out_hidden=0`，媒体请求返回 HTTP 501。 |

## 2. 向量精度、维度、有限值与 L2 归一化（对比官方 PyTorch CPU FP32 参考）

门限：高精度源 FP16 对官方 CPU FP32 余弦 `>= 0.999`，`|L2 - 1| <= 0.005`（`bf16_prefix` 协议），有限值，`usage.prompt_tokens` 精确匹配官方分词数。

| 用例 | 桶 | tokens | 维度 | HTTP | finite | L2 norm | `|L2-1|` | 对官方 FP32 余弦 | max_abs | 耗时 (ms) | 结果 |
| --- | --- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `short_en_weather` | 64 | 13 | 64 | 200 | true | 0.9996148 | 3.85e-4 | **0.9999331456** | 0.003418 | 142.43 | PASS |
| `short_en_weather` | 64 | 13 | 128 | 200 | true | 1.0000216 | 2.16e-5 | **0.9999144095** | 0.002930 | 72.99 | PASS |
| `short_en_weather` | 64 | 13 | 256 | 200 | true | 1.0002440 | 2.44e-4 | **0.9998719554** | 0.003067 | 72.78 | PASS |
| `short_en_weather` | 64 | 13 | 512 | 200 | true | 0.9997438 | 2.56e-4 | **0.9998449315** | 0.002625 | 72.04 | PASS |
| `short_en_weather` | 64 | 13 | 1024 | 200 | true | 0.9999030 | 9.70e-5 | **0.9998309041** | 0.002094 | 72.84 | PASS |
| `short_en_weather` | 64 | 13 | 2048 | 200 | true | 0.9997874 | 2.13e-4 | **0.9998476222** | 0.001465 | 75.30 | PASS |
| `short_zh_ai` | 64 | 18 | 2048 | 200 | true | 0.9999026 | 9.74e-5 | **0.9998792656** | 0.001221 | 90.21 | PASS |
| `short_code_math` | 64 | 25 | 2048 | 200 | true | 1.0000257 | 2.57e-5 | **0.9997980145** | 0.001709 | 111.99 | PASS |
| `len_512_en` | 512 | 510 | 2048 | 200 | true | 0.9999172 | 8.28e-5 | **0.9999130824** | 0.001282 | 1810.75 | PASS |
| `len_2048_mixed` | 2048 | 2725 | 2048 | 200 | true | 1.0000122 | 1.22e-5 | **0.9998566152** | 0.001274 | 10147.51 | PASS |
| `len_8192_en` | 8192 | 8196 | 2048 | 200 | true | 0.9998805 | 1.20e-4 | **0.9998972650** | 0.001495 | 34535.01 | PASS |

- 最低余弦：**`0.9997980145`**（`short_code_math`，远高于 FP16 门限 `0.999`）；全部 11 组（6 个 MRL 维度 + 4 个长度桶 64/512/2048/8192）均 PASS。
- 批量隔离校验（3 条短文本同批）：HTTP 200，逐项对官方余弦 `[0.9998476221931658, 0.9998792655552255, 0.9997980145349133]`，与单条请求完全一致，零串扰。

## 3. CLI / HTTP 拒绝与边界回归

| 检查项 | 输入/命令 | 预期 | 实际 | 结果 |
| --- | --- | --- | --- | :---: |
| `--version` | `ghost-ane-embed --version` | exit 0 | exit 0, `ghost-ane-embed 0.1.0` | PASS |
| `--pooling mean` | `-m <3B> --pooling mean` | 非零拒绝并点名 3B | exit 1，报错明确点名 `model 'wemm-embedding-omni-3b' only supports its native 'last' pooling over the final <embedding> token (token id 248077)` | PASS |
| `--ane-quant w8a8` | `-m <3B> --ane-quant w8a8` | 非零拒绝（校准表不匹配） | exit 1，明确报错 `projection 0 'layer00.gdn_in_proj' 2048->8224 does not match calibration entry 'layer00.gdn_in_proj' 1024->8224` | PASS |
| 加载期 `/health` | 冷启动期间轮询 | HTTP 503 `loading` | 连续采样 5 次均返回 HTTP 503 `{"status":"loading"}`，就绪后返回 200 | PASS |
| 非法维度 | `dimensions=2049` | HTTP 400 | HTTP 400，列出 `[64, 128, 256, 512, 1024, 2048]` | PASS |
| 远程图片 URL | `{"input":{"image":"https://example.com/a.png"}}` | HTTP 400 | HTTP 400，明确拒绝远程媒体下载 | PASS |
| 未适配视觉塔 | `{"input":{"image":"data:image/png;base64,..."}}` | HTTP 501 | HTTP 501，诚实提示无 vision tower，纯文本服务仍可用 | PASS |
| 未适配音频塔 | `{"input":{"audio":"data:audio/wav;base64,..."}}` | HTTP 501 | HTTP 501，诚实提示无 audio tower | PASS |
| 超长边界 `>32768` | `"a " * 32775`（32780 tokens） | HTTP 400 | HTTP 400，明确提示 `32780 tokens ... exceeds the configured 32768-token context limit`（无静默截断） | PASS |
| `input`/`messages` 互斥 | 同时传递 `input` 与 `messages` | HTTP 400 | HTTP 400，明确拒绝 | PASS |
| `/tokenize` | `{"content": "..."}` | 诚实能力声明 | HTTP 501（当前 WeMM 服务端未实现 `/tokenize` 端点，与 0.9B 一致） | 已记录 |

## 4. 准备时间、冷/热缓存与执行性能分布

| 阶段/负载 | `cache_status` | 准备时间 (ms) | `weights_hash_ms` | `cache_read_ms` | `ane_compile_ms` | `ane_load_ms` | 峰值 RSS (MB) | 说明 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 冷启动（`service-cold.log`） | `miss_prepared` | 19095.5 | 3067.3 | 0.0 | 11318.5 | 379.1 | 3347.0（就绪后 3792.5） | 96 个 FP16 内核，缓存产物 `2,745,434,112` 字节，`cache_key=60978e4c...` |
| 热启动（`trace-workload.log`） | `hit` | 13649.3 | **0.0** | 220.6 | 9320.1 | 603.5 | **664.2**（10 请求后 841.5） | 免重读 6.1G 分片，峰值内存较冷启动下降约 4.5× |

> 注：`run_acceptance.py` 中紧接冷启退出后的第一次热启（`service-warm.log`）触发了一次 macOS `aned` 瞬态 `InMemoryModelCache` 写权限竞态（`Could not create .../model.hwx.tmp.additional_weights.bin`，exit 1，原始记录保留在 `docs/evidence/t46-omni-3b-text.json` 与 `service-warm.log` 未篡改）；随后紧接着执行的 `trace-workload.log` 热启一次成功命中缓存（`cache_hit=true`, `cache_status=hit`, `weights_hash_ms=0.0`）。

- 短文本延迟（13 tokens，11 样本）：`min=79.55 ms`, `p50=80.55 ms`, `p95=81.48 ms`, `p99=81.67 ms`, `max=81.72 ms`。
- 请求级设备时间分解（真实服务日志）：
  - 13 tokens（1 chunk, 96 kernel evals）：`total=79.2 ms`（`ane_eval=34.0 ms`, `ane_pack=9.3 ms`, `ane_unpack=13.1 ms`, `cpu_aux=21.7 ms`）
  - 510 tokens（8 chunks, 768 evals）：`total=1809.3 ms`（`ane_eval=289.3 ms`, `ane_pack=291.9 ms`, `ane_unpack=363.5 ms`, `cpu_aux=859.6 ms`）
  - 2725 tokens（43 chunks, 4128 evals）：`total=10146.5 ms`（`ane_eval=1578.7 ms`, `ane_pack=1558.8 ms`, `ane_unpack=1943.7 ms`, `cpu_aux=5042.6 ms`）
  - 8196 tokens（129 chunks, 12384 evals）：`total=34533.8 ms`（`ane_eval=4770.0 ms`, `ane_pack=4713.0 ms`, `ane_unpack=5864.5 ms`, `cpu_aux=19098.2 ms`；同期官方 PyTorch CPU FP32 为 `35071.9 ms`）

## 5. ANE 硬件归属证据（`ioreg` + `ane_trace`）

1. **`ioreg` 在线客户端归属**（`t46-omni-3b-text.ane-ioreg-during.txt`）：
   - `ANEDriverRoot <class H1xANELoadBalancer>` 下出现 4 个 `H1xANELoadBalancerDirectPathClient` 节点，`"IOUserClientCreator" = "pid 42257, ghost-ane-embed"`；进程退出后复查计数归零（0）。
2. **`ane_trace` 进程外 IOReport 计数对比**（`t46-omni-3b-text.trace-sleep.json` vs `t46-omni-3b-text.trace-workload.json`）：

| 通道 | sleep 对照（1.14s） | 3B 真实服务负载（16.67s，含 10 次短文本请求） |
| --- | --- | --- |
| `PMP0|AF BW|ANE L0 RD+WR` | delta=4788（100% `2GB/s`） | delta=**72961**（**1,152** 次落入 `4..64GB/s`，含 `64GB/s` **112** 次） |
| `PMP0|AF BW|ANE L1 RD+WR` | delta=4788（100% `2GB/s`） | delta=**72960**（**1,182** 次落入 `4..64GB/s`，含 `64GB/s` **249** 次） |
| `PMP0|DCS Floor|ANE-DCS-BW` | 100% `F2`（`F3..F8=0`） | `F3=2,850,820`, `F5=2,818,049`, `F6=3,762,847`, `F7=4,139,698`, `F8=5,515,948` |
| `PMP0|SOC Floor|ANE-LNK0-AF-BW` | 100% `VMAX`（`VOVD=0`） | `VOVD=17,607,345` |
| `PMP0|SOC Floor|ANE-LNK1-AF-BW` | 100% `VMAX`（`VOVD=0`） | `VOVD=17,580,036` |
| `PMP0|SOC-NI Util BW|SOC-NI8 ANE UP` | delta=2（全在 `2GB/s`） | delta=**2424**（请求窗口单 100ms 采样峰值 246） |
| `PMP0|SOC-NI Util BW|SOC-NI9 ANEXL U` | 0（未出现） | delta=**1813**（请求窗口单 100ms 采样峰值 249） |

## 6. 复现命令

```bash
# 1. 构建与纯 C++ 离线单测
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target ghost-ane-embed ane_trace wemm_multishard_config_tests -j 8
./build/wemm_multishard_config_tests

# 2. 外部独立参考向量采集（不进入引擎运行时）
HOME=/tmp/ghostane-t46-home CFFIXED_USER_HOME=/tmp/ghostane-t46-home TMPDIR=/tmp/ghostane-t46-tmp \
  /Volumes/外挂/cache/wemm-ref-venv/bin/python tools/t46_reference/collect_official.py \
  --model-dir /Volumes/外挂/cache/wemm-embedding-omni-3B-official \
  --out-dir /Volumes/外挂/cache/ghostane-t46-cache/references-3b-fp32 \
  --dtype float32 --include-long-8192

# 3. 真实引擎进程端到端验收 + ioreg + ane_trace
HOME=/tmp/ghostane-t46-home CFFIXED_USER_HOME=/tmp/ghostane-t46-home TMPDIR=/tmp/ghostane-t46-tmp \
  /Volumes/外挂/cache/wemm-ref-venv/bin/python -u tools/t46_reference/run_acceptance.py \
  --exe ./build/ghost-ane-embed --ane-trace ./build/ane_trace \
  --model-dir /Volumes/外挂/cache/wemm-embedding-omni-3B-official \
  --reference-dir /Volumes/外挂/cache/ghostane-t46-cache/references-3b-fp32 \
  --cache-dir /Volumes/外挂/cache/ghostane-t46-cache/ane-cache \
  --evidence-dir docs/evidence --prefix t46-omni-3b-text
```

## 7. 已知非阻塞观察与后续衔接

1. `src/main.cpp:1259` 启动横幅仍打印静态文案 `loading WeMM-Embedding-Omni-0.9B private ANE trunk`（而 `pooling constraint`、`embedding engine ready`、`/props`、`/v1/models`、`index_signature` 均正确报告 `wemm-embedding-omni-3b`）。为保证交付证据与受测二进制严格一致，未在采证后改动该文案，可由后续 `T52a` 或清理单顺手泛化。
2. 3B 的视觉塔（`depth=24, out_hidden_size=2048`）与音频塔（Whisper `32x1280`, `num_mel_bins=128`）归 `#68 [T52a]`；本单已确保诚实上报 `unavailable` / HTTP 501。
3. `run_acceptance.py` 在冷启退出后紧接着热启时遇到一次 `aned` `InMemoryModelCache` 瞬态竞态，建议后续验收脚本在两次独立进程重启间保留 1–2s 冷却；本单 `trace-workload.log` 已独立证明热缓存命中（`cache_hit=true, weights_hash_ms=0.0, peak_rss_mb=664.2`）。
4. 未执行的 `w8a8` 量化：3B 无匹配的嵌入式激活校准表，已明确报错拒绝（exit 1）。
