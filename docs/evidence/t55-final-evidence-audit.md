# T55 全系列验收证据汇总（只读审计）

- 工单：Ghost233/GhostAneEmbed#89（[T55] 全系列验收证据汇总）；父项 Home Repo 总 issue #13；Timeline tree=tree-612fa460725aa93b / issue-89。
- 分支/基线：issue/89-t55-final-evidence-audit @ f607b69；审计日期 2026-12-20（Asia/Shanghai）。
- 性质：只读证据审计与汇总；不补开发、不改生产代码、不代替逐款实测。硬约束：不做 FP32 级验证；任何内存/参考工作集预计 >10GB 的作业全部排除；未启动 ghost-ane-embed、ane_trace、模型权重加载或任何重任务。
- 机器可读：[t55-final-evidence-audit.json](t55-final-evidence-audit.json)。全部引用证据文件与相对链接经静态存在性核验。

## 0. 结论摘要

- **总状态：未完成全系列验收，本单不关闭任何开放工单。** 八款模型均有分列；两款 9B（Omni-9B 与无音频 WeMM-Embedding-9B）严格分开。
- **全系列只有 FP16/original 有较广覆盖；W8A16/W8A8/W4A16 没有一款覆盖到全模态×全长度×全部来源。** Gemma 三档量化只限官方 safetensors 文本 64-token 短桶；WeMM 仅 Omni-0.9B 三档量化有真实文本短桶记录（原始 BF16 源），其余六款 WeMM 均无低精度通过证据（Omni 3B/4B/5B/9B 的 W8A8 因校准布局不匹配明确拒绝）。
- **Gemma**：fp16 预构建包文本 13 桶 native 768 全通过，媒体四模态广泛通过；但逐桶×逐 MRL 全矩阵未齐全（MRL 低维主要短桶/抽样）；raw 自动转换长视频桶、GGUF/MLX 来源的长桶/视频/量化档存在缺口。
- **WeMM-Embedding-Omni-0.9B**：original/fp16 文本 6 长度×5 MRL 全矩阵通过，媒体四模态+GGUF 配套通过；三档量化仅文本短桶有质量/性能，媒体只有 HTTP smoke，不能记质量通过。
- **Omni-3B**：文本、PNG 图像/音频、最终视频候选通过；原始 JPEG 大图六维<0.999 保留；文本/媒体长桶仅 native 抽样，32768 接受与质量未验；低精度三档无 3B 记录。
- **Omni-5B**：文本与 PNG 图像/音频通过；原始 JPEG 大图失败保留；32768 仅有限/范数；视频 #84 仅离线、无真实参考/服务；低精度三档无记录。
- **Omni-9B**：文本主干对官方 FP32 的 6 个 native 4096 向量通过（BF16 参考 1 例失败保留）；低维只有 BF16 参考。媒体仅 BF16 诊断 14/24 行≥0.999、10/24 行<0.999，最终 FP32 门禁未跑（#70 OPEN）；视频 #85 仅离线；低精度三档无记录。
- **WeMM-Embedding-2B/4B**：original/fp16 文本全 4 桶×6 MRL 共 36/36 通过，图像与视频真实服务通过；音频按设计不适用并显式 501；32768 仅边界有限/范数、无官方余弦；三档量化与派生来源无记录。
- **WeMM-Embedding-9B（无音频）**：仅 T54j 离线处理器/原生前端准备；没有任何真实服务、参考向量、MRL、性能或 ANE 证据。#67（T51）与 #88（T54j）均 OPEN，四档全部不能记通过。

### 状态词汇

| 状态 | 含义 |
| --- | --- |
| pass | 通过（仅限所列证据范围） |
| partial | 部分覆盖（有通过记录，仍有缺口） |
| not_evidenced | 无验收证据（不能记为通过） |
| not_accepted | 未通过/未完成最终门禁 |
| offline_only | 仅离线候选（不构成验收通过） |
| not_applicable | 不适用（设计上显式拒绝） |
| pass_in_tested_scope | 来源在已列测试范围通过，不等于全组合覆盖 |

“partial”不表示失败：它表示已有可核查的正例通过记录，但该行所列范围不是全组合，缺口未关闭。任何缺证据项均不记为通过。

## 1. 八款模型总览

| 模型 | 家族 | 适用模态（非适用另注） | 输出维 / MRL | 上下文与长度证据 | 总体 |
| --- | --- | --- | --- | --- | --- |
| EmbeddingGemma 2（Gemma 家族） | Gemma | text,image,audio,video | 768 / [128, 256, 512, 768] | 8192；13桶 | partial |
| WeMM-Embedding-Omni-0.9B | WeMM | text,image,audio,video | 1024 / [64, 128, 256, 512, 1024] | 32768；已测长度 [64, 65, 512, 2048, 8192, 32768] | partial |
| WeMM-Embedding-Omni-3B | WeMM | text,image,audio,video | 2048 / [64, 128, 256, 512, 1024, 2048] | 32768；已测长度 [64, 512, 2048, 8192] | partial |
| WeMM-Embedding-Omni-5B | WeMM | text,image,audio,video | 2560 / [64, 128, 256, 512, 1024, 2560] | 32768；已测长度 [64, 512, 2048, 8192, 32768] | partial |
| WeMM-Embedding-Omni-9B | WeMM | text,image,audio,video | 4096 / [64, 128, 256, 512, 1024, 2048, 4096] | 32768；已测长度 [64, 512, 2048, 8192, 32768] | partial |
| WeMM-Embedding-2B（无音频 VL 版） | WeMM | text,image,video；audio不适用 | 2048 / [64, 128, 256, 512, 1024, 2048] | 32768；已测长度 [64, 512, 2048, 8192, 32768] | partial |
| WeMM-Embedding-4B（无音频 VL 版） | WeMM | text,image,video；audio不适用 | 2560 / [64, 128, 256, 512, 1024, 2560] | 32768；已测长度 [64, 512, 2048, 8192, 32768] | partial |
| WeMM-Embedding-9B（无音频 VL 版） | WeMM | text,image,video；audio不适用 | 4096 / [64, 128, 256, 512, 1024, 2048, 4096] | 32768 | not_accepted |

## 2. EmbeddingGemma 2（Gemma 家族）

- 模型/来源：google/embeddinggemma-2 @ f9972ac22e696a105c482202646979e33e4b5a1e；兼容预构建包 junmo-k/embeddinggemma-2-ane；派生 GGUF/MLX 源见表
- 适用模态：text, image, audio, video
- 声明能力：输出 768 维；MRL [128, 256, 512, 768]；上下文/桶：8192；[64, 128, 256, 512, 768, 1024, 1280, 1536, 2048, 3072, 4096, 6144, 8192]。
- 总体结论：**partial**（不是全系列通过）。

### 2.1 四个目标档位分列

| 目标档位 | 状态 | 实际档位 | 已证范围 | 缺口/说明 | 证据 |
| --- | --- | --- | --- | --- | --- |
| FP16（original/fp16 实际档位 fp16） | partial | fp16 | 预构建兼容 Core ML 包：文本 13 桶 native 768；图像/音频/视频/混合上下文广泛通过。官方 safetensors/GGUF/MLX：短桶文本与选定媒体通过。 | 逐桶逐 MRL 全矩阵不完整：长桶主要 native 768，低维只在短桶/选定媒体实测。 官方 raw 自动转换的长文本/长视频桶未逐桶验收（T45a 明确 >512 行视频超出其单范围）；GGUF/MLX 未覆盖全部媒体/长桶。 | [t03-gemma-single-embedding.md](t03-gemma-single-embedding.md)、[t03-gemma-single-embedding.json](t03-gemma-single-embedding.json)；[t06-dimensions-signature.md](t06-dimensions-signature.md)、[t06-dimensions-signature.json](t06-dimensions-signature.json)；[t07-long-text-truncation.md](t07-long-text-truncation.md)、[t07-long-text-truncation.json](t07-long-text-truncation.json)；[t08-batch-text-isolation.md](t08-batch-text-isolation.md)、[t08-batch-text-isolation.json](t08-batch-text-isolation.json)；[t14-gemma-raw-convert.md](t14-gemma-raw-convert.md)、[t14-gemma-raw-convert.json](t14-gemma-raw-convert.json)；[t15-gguf-high-precision.md](t15-gguf-high-precision.md)；[t16b-gguf-k-quant.md](t16b-gguf-k-quant.md)、[t16b-gguf-k-quant.json](t16b-gguf-k-quant.json)；[t16c-ud-mixed-precision.md](t16c-ud-mixed-precision.md)、[t16c-ud-mixed-precision.json](t16c-ud-mixed-precision.json)；[t17-mlx-affine-import.md](t17-mlx-affine-import.md)；[t18a-mlx-mxfp-import.md](t18a-mlx-mxfp-import.md)；[t18b-mlx-nvfp4-import.md](t18b-mlx-nvfp4-import.md)；[t34-gemma-vision-text.md](t34-gemma-vision-text.md)；[t35-multi-image-interleaved.md](t35-multi-image-interleaved.md)；[t36-gemma-audio-tower.md](t36-gemma-audio-tower.md)；[t37-gemma-video.md](t37-gemma-video.md)、[t37-gemma-video.json](t37-gemma-video.json)；[t38-shared-media-context.md](t38-shared-media-context.md)；[t45a-gemma-vision-auto-convert.md](t45a-gemma-vision-auto-convert.md)；[t45b-gemma-audio-auto-convert.md](t45b-gemma-audio-auto-convert.md)；[t53a-gguf-cross-backend-fidelity.md](t53a-gguf-cross-backend-fidelity.md)、[t53a-gguf-cross-backend-fidelity.mainline-applicability.md](t53a-gguf-cross-backend-fidelity.mainline-applicability.md)；[t53b3-mlx-cross-backend-fidelity.md](t53b3-mlx-cross-backend-fidelity.md)、[t53b3-mlx-cross-backend-fidelity.json](t53b3-mlx-cross-backend-fidelity.json)；[t54c1-gemma-gguf-media.md](t54c1-gemma-gguf-media.md)；[t54c2-gemma-mlx-multitower.md](t54c2-gemma-mlx-multitower.md) |
| W8A16 | partial | w8a16 | 仅官方高精度 safetensors 文本主干、64-token 短桶、MRL 128/256/512/768（9 用例×4 维）通过；对官方 FP32 最小余弦 0.999654203116 ≥0.995。 | 更长桶 128–8192 未实测；图像/音频/视频未覆盖，--mmproj 明确拒绝（仅文本主干）。 预构建 Core ML/GGUF/MLX/已量化源明确拒绝。 | [t29a-coreml-w8a16.md](t29a-coreml-w8a16.md)、[t29a-coreml-w8a16.json](t29a-coreml-w8a16.json)；[t31a-coreml-w4a16.md](t31a-coreml-w4a16.md)、[t31a-coreml-w4a16.json](t31a-coreml-w4a16.json)；[t53c-coreml-auto-quant.md](t53c-coreml-auto-quant.md)、[t53c-coreml-auto-quant.json](t53c-coreml-auto-quant.json) |
| W8A8 | partial | w8a8 | 仅官方 safetensors 文本主干、64-token 短桶、MRL 128/256/512/768（9×4）通过；对官方 FP32 最小余弦 0.996606041 ≥0.995；校准 t30a-w8a8-v1（57 条语料，margin 1.0/pooled 1.25）。 | 更长桶 128–8192 未实测；媒体/--mmproj 不支持。 预构建/GGUF/MLX/已量化源明确拒绝；冷启动峰值 RSS 含转换/编译，不可外推长序列/媒体。 | [t30a-coreml-w8a8.md](t30a-coreml-w8a8.md)；[t53c-coreml-auto-quant.md](t53c-coreml-auto-quant.md)、[t53c-coreml-auto-quant.json](t53c-coreml-auto-quant.json) |
| W4A16 | partial | w4a16 | 仅官方 safetensors 文本主干、64-token 短桶、MRL 128/256/512/768（9×4）通过；对同源 CPU FP32 反量化参考最小余弦 0.999984291969 ≥0.995。 | 更长桶 128–8192 未实测；媒体/--mmproj 不支持，仅文本主干。 对未量化官方参考诊断最小余弦 0.909289 <0.999（量化损失记录；按同源反量化门限通过，但不得宣称对官方原模型高保真）。 预构建/GGUF/MLX/已量化源明确拒绝。 | [t31a-coreml-w4a16.md](t31a-coreml-w4a16.md)、[t31a-coreml-w4a16.json](t31a-coreml-w4a16.json)；[t53c-coreml-auto-quant.md](t53c-coreml-auto-quant.md)、[t53c-coreml-auto-quant.json](t53c-coreml-auto-quant.json) |

### 2.2 适用模态、长度桶与 MRL

- **text — partial**：13/13 桶上下边界均实测（64/128/256/512/768/1024/1280/1536/2048/3072/4096/6144/8192），fp16 预构建包 native 768，26/26，最小余弦 0.999926665；低精度三档仅短桶 64。  
  - 长度桶/边界：13/13 桶上下边界均实测（64/128/256/512/768/1024/1280/1536/2048/3072/4096/6144/8192），fp16 预构建包 native 768，26/26，最小余弦 0.999926665；低精度三档仅短桶 64。  
  - MRL：短桶 64：fp16/w8a16/w8a8/w4a16/auto 均覆盖 128/256/512/768；GGUF/MLX 短桶同四维；长桶仅 native 768，未逐桶复验各 MRL 低维。  
  - 缺口：缺 13 桶×4 MRL 的完整逐桶逐维实测，尤其长桶低维与低精度长桶。  
  - 证据：[t06-dimensions-signature.md](t06-dimensions-signature.md)、[t06-dimensions-signature.json](t06-dimensions-signature.json)；[t07-long-text-truncation.md](t07-long-text-truncation.md)、[t07-long-text-truncation.json](t07-long-text-truncation.json)；[t08-batch-text-isolation.md](t08-batch-text-isolation.md)、[t08-batch-text-isolation.json](t08-batch-text-isolation.json)；[t14-gemma-raw-convert.md](t14-gemma-raw-convert.md)、[t14-gemma-raw-convert.json](t14-gemma-raw-convert.json)；[t28-original-fp16.md](t28-original-fp16.md)；[t29a-coreml-w8a16.md](t29a-coreml-w8a16.md)、[t29a-coreml-w8a16.json](t29a-coreml-w8a16.json)；[t30a-coreml-w8a8.md](t30a-coreml-w8a8.md)；[t31a-coreml-w4a16.md](t31a-coreml-w4a16.md)、[t31a-coreml-w4a16.json](t31a-coreml-w4a16.json)；[t53a-gguf-cross-backend-fidelity.md](t53a-gguf-cross-backend-fidelity.md)、[t53a-gguf-cross-backend-fidelity.mainline-applicability.md](t53a-gguf-cross-backend-fidelity.mainline-applicability.md)；[t53b3-mlx-cross-backend-fidelity.md](t53b3-mlx-cross-backend-fidelity.md)、[t53b3-mlx-cross-backend-fidelity.json](t53b3-mlx-cross-backend-fidelity.json)；[t53c-coreml-auto-quant.md](t53c-coreml-auto-quant.md)、[t53c-coreml-auto-quant.json](t53c-coreml-auto-quant.json)
- **image — partial**：T35 覆盖 embed_512..winl8192 共 10 个多模态桶；T34 短图 embed_512；T38/T54a2 混合；T45a raw 自动转换只验 ≤512 行。  
  - 长度桶/边界：T35 覆盖 embed_512..winl8192 共 10 个多模态桶；T34 短图 embed_512；T38/T54a2 混合；T45a raw 自动转换只验 ≤512 行。  
  - MRL：T34 全 7 用例四维；T35 代表用例；T38 10 条混合全四维；T45a 单用例；T54c2 MLX 多塔仅抽测 256。  
  - 缺口：10 桶×4 MRL 未逐项全测；raw 自动转换无 1024–8192 图片证据；GGUF/MLX 媒体导入无视频证据。  
  - 证据：[t34-gemma-vision-text.md](t34-gemma-vision-text.md)；[t35-multi-image-interleaved.md](t35-multi-image-interleaved.md)；[t38-shared-media-context.md](t38-shared-media-context.md)；[t45a-gemma-vision-auto-convert.md](t45a-gemma-vision-auto-convert.md)；[t54a1-interleaved-order-offline-limits.md](t54a1-interleaved-order-offline-limits.md)；[t54a2-cross-model-media-context.md](t54a2-cross-model-media-context.md)；[t54c1-gemma-gguf-media.md](t54c1-gemma-gguf-media.md)；[t54c2-gemma-mlx-multitower.md](t54c2-gemma-mlx-multitower.md)
- **audio — partial**：命中 embed_64(24 行纯音频)、embed_128(82 行消息)、embed_512(短音频/音文/混合)、embed_768(533/534 行混合)、winp1536_b512(1304 行图+音+长文本)；T36/T45b 静态 audio_512（≤512 soft tokens，20.48 s）。  
  - 长度桶/边界：命中 embed_64(24 行纯音频)、embed_128(82 行消息)、embed_512(短音频/音文/混合)、embed_768(533/534 行混合)、winp1536_b512(1304 行图+音+长文本)；T36/T45b 静态 audio_512（≤512 soft tokens，20.48 s）。  
  - MRL：T38 10 条混合/单模态全四维；T54a1/a2 主要 768；T36/T45b 仅 768。  
  - 缺口：音频专项未覆盖 embed_256/1024/1280/2048/3072/4096/6144/8192；共享上下文最长仅 1536 桶带短音频；长音频静态上限未验。  
  - 证据：[t36-gemma-audio-tower.md](t36-gemma-audio-tower.md)；[t38-shared-media-context.md](t38-shared-media-context.md)；[t45b-gemma-audio-auto-convert.md](t45b-gemma-audio-auto-convert.md)；[t54a1-interleaved-order-offline-limits.md](t54a1-interleaved-order-offline-limits.md)；[t54a2-cross-model-media-context.md](t54a2-cross-model-media-context.md)；[t54d-modality-tower-reload.md](t54d-modality-tower-reload.md)
- **video — partial**：T37 8 例实际命中 embed_512、embed_768、embed_1024、embed_1280、winp1536_b512、winp2048_b512、winl4096_b512；T54a2 276 行；T45a raw 仅 embed_512。  
  - 长度桶/边界：T37 8 例实际命中 embed_512、embed_768、embed_1024、embed_1280、winp1536_b512、winp2048_b512、winl4096_b512；T54a2 276 行；T45a raw 仅 embed_512。  
  - MRL：T37 仅 video-short-only 覆盖 128/256/512/768；T45a 同短例四维；其余视频桶仅 native 768。  
  - 缺口：未见 winl3072_b512/winl6144_b512/winl8192_b512 视频桶；逐桶×全 MRL 未覆盖；raw 自动转换 >512 行视频未验收。  
  - 证据：[t37-gemma-video.md](t37-gemma-video.md)、[t37-gemma-video.json](t37-gemma-video.json)；[t45a-gemma-vision-auto-convert.md](t45a-gemma-vision-auto-convert.md)；[t54a2-cross-model-media-context.md](t54a2-cross-model-media-context.md)

### 2.3 来源、格式与适用性

| 来源 | 变体/格式 | 档位 | 模态 | 状态与备注 | 证据 |
| --- | --- | --- | --- | --- | --- |
| 兼容预构建 Core ML 包（junmo-k/embeddinggemma-2-ane + 视觉/音频包） | fp16 多函数文本包 + BF16 外置词表；vision_280/vision_140/audio_512 FP16 ML Program | original, fp16 | text, image, audio, video | pass_in_tested_scope；低精度三档对预构建源明确拒绝（T29a/T30a/T31a/T53c）。 | [t03-gemma-single-embedding.md](t03-gemma-single-embedding.md)、[t03-gemma-single-embedding.json](t03-gemma-single-embedding.json)；[t07-long-text-truncation.md](t07-long-text-truncation.md)、[t07-long-text-truncation.json](t07-long-text-truncation.json)；[t08-batch-text-isolation.md](t08-batch-text-isolation.md)、[t08-batch-text-isolation.json](t08-batch-text-isolation.json)；[t34-gemma-vision-text.md](t34-gemma-vision-text.md)；[t35-multi-image-interleaved.md](t35-multi-image-interleaved.md)；[t37-gemma-video.md](t37-gemma-video.md)、[t37-gemma-video.json](t37-gemma-video.json)；[t38-shared-media-context.md](t38-shared-media-context.md)；[t39a-preload-modality-towers.md](t39a-preload-modality-towers.md)；[t45a-gemma-vision-auto-convert.md](t45a-gemma-vision-auto-convert.md)；[t45b-gemma-audio-auto-convert.md](t45b-gemma-audio-auto-convert.md)；[t54a1-interleaved-order-offline-limits.md](t54a1-interleaved-order-offline-limits.md)；[t54d-modality-tower-reload.md](t54d-modality-tower-reload.md) |
| 官方高精度 safetensors（google/embeddinggemma-2，原生转换） | BF16 safetensors；原生生成文本/视觉/音频包 | original, fp16, w8a16, w8a8, w4a16 | text, image, audio, video | partial；四档均仅该源可用；文本证据为 64 桶 + MRL 四维；媒体自动转换 fp16 只验短桶（图片/短音频/≤512 行视频）；更长文本桶未见 raw 源专项。 | [t14-gemma-raw-convert.md](t14-gemma-raw-convert.md)、[t14-gemma-raw-convert.json](t14-gemma-raw-convert.json)；[t28-original-fp16.md](t28-original-fp16.md)；[t29a-coreml-w8a16.md](t29a-coreml-w8a16.md)、[t29a-coreml-w8a16.json](t29a-coreml-w8a16.json)；[t30a-coreml-w8a8.md](t30a-coreml-w8a8.md)；[t31a-coreml-w4a16.md](t31a-coreml-w4a16.md)、[t31a-coreml-w4a16.json](t31a-coreml-w4a16.json)；[t45a-gemma-vision-auto-convert.md](t45a-gemma-vision-auto-convert.md)；[t45b-gemma-audio-auto-convert.md](t45b-gemma-audio-auto-convert.md)；[t53c-coreml-auto-quant.md](t53c-coreml-auto-quant.md)、[t53c-coreml-auto-quant.json](t53c-coreml-auto-quant.json) |
| GGUF | F16/BF16/F32、Q8_0、Q2_K–Q6_K、Q4_K_M+Q8_0 混合、UD 混合（IQ4_NL/IQ4_XS/Q4_K/Q6_K/Q8_0）；T53a 代表正式源 8 个；T54c1 BF16/Q8_0 + 视觉/音频 Core ML 包 | original, fp16 | text, image, audio | partial；文本短桶+MRL 四维通过；T53a 证据采自原候选 614e290…（非主线最终二进制；如发布要求最终哈希需重采）。T54c1 仅 BF16/Q8_0 + 图像/音频配套，未验视频/长桶；低精度源拒绝。 | [t15-gguf-high-precision.md](t15-gguf-high-precision.md)；[t16a-gguf-q8-0.md](t16a-gguf-q8-0.md)；[t16b-gguf-k-quant.md](t16b-gguf-k-quant.md)、[t16b-gguf-k-quant.json](t16b-gguf-k-quant.json)；[t16c-ud-mixed-precision.md](t16c-ud-mixed-precision.md)、[t16c-ud-mixed-precision.json](t16c-ud-mixed-precision.json)；[t53a-gguf-cross-backend-fidelity.md](t53a-gguf-cross-backend-fidelity.md)、[t53a-gguf-cross-backend-fidelity.mainline-applicability.md](t53a-gguf-cross-backend-fidelity.mainline-applicability.md)；[t54c1-gemma-gguf-media.md](t54c1-gemma-gguf-media.md) |
| MLX 文本包 / MLX 多塔包 | affine 2/3/4/5/6/8-bit，group 32/64/128 导入单测，真实正式源 T53b3 13 个（含 mixed/MXFP4/MXFP8/NVFP4 global）；T54c2 多塔 3 源（text 4-bit g64；vision/audio affine 或 BF16） | original, fp16 | text, image, audio | partial；文本短桶+四维 MRL 对同源反量化 ≥0.995；T53b3 整体 min 0.999392344。多塔仅图像/音频短桶，抽测 MRL 256，未验视频/长桶；低精度档拒绝。 | [t17-mlx-affine-import.md](t17-mlx-affine-import.md)；[t18a-mlx-mxfp-import.md](t18a-mlx-mxfp-import.md)；[t18b-mlx-nvfp4-import.md](t18b-mlx-nvfp4-import.md)；[t53b3-mlx-cross-backend-fidelity.md](t53b3-mlx-cross-backend-fidelity.md)、[t53b3-mlx-cross-backend-fidelity.json](t53b3-mlx-cross-backend-fidelity.json)；[t54c2-gemma-mlx-multitower.md](t54c2-gemma-mlx-multitower.md) |

### 2.4 已产出的质量/性能记录摘要

- **fp16 预构建文本短桶（T08）**（参考：官方 FP32）：single_p50_ms=4.1；single_p95_ms=4.495；single_p99_ms=4.781；batch_9x100_p50_ms=34.782；batch_effective_vectors_per_s=257.7；peak_rss_mib=915.08；physical_footprint_mib=242.35。证据：[t08-batch-text-isolation.md](t08-batch-text-isolation.md)、[t08-batch-text-isolation.json](t08-batch-text-isolation.json)
- **fp16 预构建文本 13 桶（T07）**（参考：官方 FP32）：embed_64_hot_median_ms=4.459；winl8192_b512_hot_median_ms=1075.13；winl8192_upper_first_request_ms=3626.215；peak_rss_kib=1712880；ane_ioreg=真实进程命中。证据：[t07-long-text-truncation.md](t07-long-text-truncation.md)、[t07-long-text-truncation.json](t07-long-text-truncation.json)
- **官方 safetensors 四档文本短桶（T29a/T30a/T31a；各自口径，非同一轮统一基准）**（参考：fp16/W8A16/W8A8 官方≥0.995；W4A16 同源反量化≥0.995）：fp16_p50_ms_T31a=4.206；fp16_batch_vectors_s_T31a=265.615；w8a16_p50_ms_T29a=4.046；w8a16_batch_vectors_s_T29a=267.627；w8a8_p50_ms_T30a=4.49；w8a8_batch_vectors_s_T30a=247.871；w4a16_p50_ms_T31a=3.912；w4a16_batch_vectors_s_T31a=293.39；peak_rss_kib_w8a16_T29a=320816；peak_rss_kib_w8a8_T30a_cold=1307456；peak_rss_kib_w4a16_T31a=323184；ane_ioreg=各档真实进程命中；compute plan neural_engine weight=1.0。证据：[t29a-coreml-w8a16.md](t29a-coreml-w8a16.md)、[t29a-coreml-w8a16.json](t29a-coreml-w8a16.json)；[t30a-coreml-w8a8.md](t30a-coreml-w8a8.md)；[t31a-coreml-w4a16.md](t31a-coreml-w4a16.md)、[t31a-coreml-w4a16.json](t31a-coreml-w4a16.json)
- **fp16 媒体/重载（T37/T39a/T45b/T54d）**（参考：官方 FP32）：video_cold_first_ms=213638.004；video_warm_first_ms=38842.45；video_warm_short_p50_ms=336.735；video_long_3938_rows_ms=4376.636；cached_audio_hot_p50_ms=90.402；T39a_preload_warm_first_image_ms=445.3；T39a_preload_warm_first_audio_ms=124.8。证据：[t37-gemma-video.md](t37-gemma-video.md)、[t37-gemma-video.json](t37-gemma-video.json)；[t39a-preload-modality-towers.md](t39a-preload-modality-towers.md)；[t45b-gemma-audio-auto-convert.md](t45b-gemma-audio-auto-convert.md)；[t54d-modality-tower-reload.md](t54d-modality-tower-reload.md)

### 2.5 缺口与退回责任项

- W8A16/W8A8/W4A16 只在官方高精度 safetensors 的文本 64-token 短桶+MRL 128/256/512/768 有质量/性能记录；12 个更长桶与所有媒体未覆盖（--mmproj 明确拒绝）；预构建/GGUF/MLX/已量化源对低精度明确拒绝。
- 全系列逐桶逐维不完整：13 文本桶仅 fp16 native 768 全测；MRL 低维主要短桶/少量媒体抽样；音频缺 256/1024/1280/2048/3072/4096/6144/8192，视频缺 3072/6144/8192，raw 图像长桶未验。
- 官方 raw 自动转换媒体只验短桶（≤512 行）；GGUF/MLX 配套媒体只覆盖图像/音频短用例，未验视频/长桶；T53a GGUF 证据为原候选二进制的风险需最终主线二进制复采确认。
- 源量化偏差/诊断低余弦保留：W4A16 对未量化官方诊断 min 0.909289；源量化 GGUF/MLX 对官方高精余弦低只记录，不代替同源反量化门限，也不能外推对官方原模型无损。

退回：低精度长桶/媒体缺口 → #38 T29a、#40 T30a、#42 T31a、#75 T53c；逐桶逐 MRL 与媒体长桶/来源补齐 → #8 T07、#46 T34、#49 T37、#50 T38、#60 T45a、#61 T45b、#80 T54c1、#81 T54c2；T53a 最终主线复采 → #71 T53a。

## 3. WeMM-Embedding-Omni-0.9B

- 模型/来源：tencent/WeMM-Embedding-Omni-0.9B @ 027287f57de3d701f73361bfd35a141c997ebd81；派生 GGUF/MLX 见来源表
- 适用模态：text, image, audio, video
- 声明能力：输出 1024 维；MRL [64, 128, 256, 512, 1024]；上下文/桶：32768；固定 64-token 空间桶 + 64-token 状态分块（不暴露 Gemma 多函数桶）。
- 总体结论：**partial**（不是全系列通过）。

### 3.1 四个目标档位分列

| 目标档位 | 状态 | 实际档位 | 已证范围 | 缺口/说明 | 证据 |
| --- | --- | --- | --- | --- | --- |
| FP16（original/fp16 → ane-fp16+cpu-fp32） | partial | ane-fp16+cpu-fp32 | 文本原始 BF16 与 GGUF/MLX 通过；T24 原始路径覆盖 64/65/512/2048/8192/32768 × 五维全矩阵（min 0.999716493）。媒体原 BF16 四模态与 GGUF 配套（视觉/音频/视频）均有通过记录。 | 媒体 MRL 主要视频/联合/交错首用例及 GGUF 代表用例抽测；独立图像/音频全 MRL 未系统覆盖。 媒体长序列仅有限样例（多数≤872 tokens，长文本+媒体 1304 行）；无 32768 满载媒体。 | [t23-wemm-0.9b-text-service.md](t23-wemm-0.9b-text-service.md)；[t24-wemm-long-context.md](t24-wemm-long-context.md)、[t24-wemm-long-context.json](t24-wemm-long-context.json)、[t24-wemm-long-context.external-verification.md](t24-wemm-long-context.external-verification.md)；[t25b-wemm-dim-signature.md](t25b-wemm-dim-signature.md)；[t26-wemm-gguf-text-pack.md](t26-wemm-gguf-text-pack.md)；[t27-wemm-mlx-text-pack.md](t27-wemm-mlx-text-pack.md)；[t40-wemm-vision.md](t40-wemm-vision.md)；[t41-wemm-audio-omni.md](t41-wemm-audio-omni.md)；[t42-wemm-video-omni.md](t42-wemm-video-omni.md)；[t43a-wemm-video-audio-switch.md](t43a-wemm-video-audio-switch.md)；[t43b-wemm-omni-interleave.md](t43b-wemm-omni-interleave.md)；[t44a-wemm-gguf-vision.md](t44a-wemm-gguf-vision.md)、[t44a-wemm-gguf-vision.json](t44a-wemm-gguf-vision.json)；[t44b-wemm-gguf-audio.md](t44b-wemm-gguf-audio.md)；[t53a-gguf-cross-backend-fidelity.md](t53a-gguf-cross-backend-fidelity.md)、[t53a-gguf-cross-backend-fidelity.mainline-applicability.md](t53a-gguf-cross-backend-fidelity.mainline-applicability.md)；[t53b1-wemm-mxfp-import.md](t53b1-wemm-mxfp-import.md)；[t53b2-wemm-nvfp4-import.md](t53b2-wemm-nvfp4-import.md)；[t53b3-mlx-cross-backend-fidelity.md](t53b3-mlx-cross-backend-fidelity.md)、[t53b3-mlx-cross-backend-fidelity.json](t53b3-mlx-cross-backend-fidelity.json)；[t54a1-interleaved-order-offline-limits.md](t54a1-interleaved-order-offline-limits.md)；[t54a2-cross-model-media-context.md](t54a2-cross-model-media-context.md)；[t54b-wemm-gguf-companion.md](t54b-wemm-gguf-companion.md)；[t54d-modality-tower-reload.md](t54d-modality-tower-reload.md) |
| W8A16 | partial | ane-w8a16+cpu-fp32 | 原始 BF16 safetensors 文本短桶：T53d 3 文本×5 MRL 15/15，min 0.999451447 ≥0.995；p50 35.399 ms，批量 19.040 vectors/s，RSS 2084.8 MB。 | 长序列 512/2048/8192/32768 无质量/性能记录；媒体仅 T29b HTTP smoke（200/有限/归一化，24层192 kernels），未测对官方参考的媒体余弦，不算媒体质量通过。 GGUF/MLX/已量化源无低精度档记录；T53d 范围只覆盖 BF16 safetensors+64 桶。 | [t29b-wemm-w8a16.md](t29b-wemm-w8a16.md)；[t53d-wemm-auto.md](t53d-wemm-auto.md)、[t53d-wemm-auto.json](t53d-wemm-auto.json) |
| W8A8 | partial | ane-w8a8+cpu-fp32 | 原始 BF16 safetensors 文本短桶：T53d 15/15，min 0.998841885 ≥0.995；p50 58.724 ms，批量 12.379 vectors/s，RSS 2207.6 MB。校准 wemm-w8a8-cal-v2（19 条，margin 1.25）。 | 长序列与媒体质量未测（T30b 仅 HTTP smoke）；校准表只匹配 0.9B 布局，其他 WeMM 型号 w8a8 被拒绝。 GGUF/MLX/已量化源无低精度档记录。 | [t30b-wemm-w8a8.md](t30b-wemm-w8a8.md)；[t53d-wemm-auto.md](t53d-wemm-auto.md)、[t53d-wemm-auto.json](t53d-wemm-auto.json) |
| W4A16 | partial | ane-w4a16+cpu-fp32 | 原始 BF16 safetensors 文本短桶：T53d 15/15，对同源 CPU FP32 反量化 min 0.999981452 ≥0.995；p50 34.973 ms，批量 15.646 vectors/s，RSS 2220.0 MB。 | 长序列与媒体质量未测（T31b 仅 HTTP smoke）；GGUF/MLX 无低精度记录。 实现为 per-output-channel int4（96 核，fp16 激活）非分组 block32，不可外推到未验证分组方案。 | [t31b-wemm-w4a16.md](t31b-wemm-w4a16.md)；[t53d-wemm-auto.md](t53d-wemm-auto.md)、[t53d-wemm-auto.json](t53d-wemm-auto.json) |

### 3.2 适用模态、长度桶与 MRL

- **text — pass**：原始路径 original/fp16：T24 覆盖 64、65、512、2048、8192、32768；32768 接受、32769 拒绝并恢复；批量/任务语义/MRL 签名通过。低精度三档只覆盖短桶，见档位表。  
  - 长度桶/边界：6 个长度（近似 64/512/2048/8192/32768 边界）全五维；GGUF/MLX 正式源短桶三输入；T53b3 每源 15 向量。  
  - MRL：原始 T24 6 长度×[64,128,256,512,1024] 全 30 组通过 min 0.999716493；GGUF/MLX 短桶五维。  
  - 缺口：三档量化无长文本；GGUF/MLX 无长序列专项。  
  - 证据：[t23-wemm-0.9b-text-service.md](t23-wemm-0.9b-text-service.md)；[t24-wemm-long-context.md](t24-wemm-long-context.md)、[t24-wemm-long-context.json](t24-wemm-long-context.json)、[t24-wemm-long-context.external-verification.md](t24-wemm-long-context.external-verification.md)；[t25a-wemm-task-semantics.md](t25a-wemm-task-semantics.md)；[t25b-wemm-dim-signature.md](t25b-wemm-dim-signature.md)；[t25c-wemm-batch-isolation.md](t25c-wemm-batch-isolation.md)；[t25d-wemm-batch-retrieval.md](t25d-wemm-batch-retrieval.md)；[t26-wemm-gguf-text-pack.md](t26-wemm-gguf-text-pack.md)；[t27-wemm-mlx-text-pack.md](t27-wemm-mlx-text-pack.md)；[t53a-gguf-cross-backend-fidelity.md](t53a-gguf-cross-backend-fidelity.md)、[t53a-gguf-cross-backend-fidelity.mainline-applicability.md](t53a-gguf-cross-backend-fidelity.mainline-applicability.md)；[t53b3-mlx-cross-backend-fidelity.md](t53b3-mlx-cross-backend-fidelity.md)、[t53b3-mlx-cross-backend-fidelity.json](t53b3-mlx-cross-backend-fidelity.json)
- **image — partial**：原始 BF16 T40 5 用例（含 448 vision tokens/466 rows）；T44a GGUF 文本 Q6_K/BF16 + 视觉 mmproj（官方 f16+f32/Q8_0/Q4_K_M）；T54b GGUF 双配套通过。  
  - 长度桶/边界：短上下文 70–466 rows；无长图/长上下文专项。  
  - MRL：T40 原始图像未系统覆盖 MRL（明确不含 T25b MRL）；T44a GGUF 首用例五维；T54b 交错首用例五维。  
  - 缺口：独立图像五维 MRL 未全用例；长上下文图/MLX 图配套无证据；低精度主干只有 smoke。  
  - 证据：[t40-wemm-vision.md](t40-wemm-vision.md)；[t44a-wemm-gguf-vision.md](t44a-wemm-gguf-vision.md)、[t44a-wemm-gguf-vision.json](t44a-wemm-gguf-vision.json)；[t54b-wemm-gguf-companion.md](t54b-wemm-gguf-companion.md)
- **audio — partial**：T41 原始 BF16 9 用例（含 5.0/5.2/10.2/30.2s 分组/多块）；T44b audio.gguf 9 用例；T54b BF16/Q6_K 双配套。CPU FP32 塔在官方特征上 cos=1.000000；T41 服务最小 0.999418283；T44b Q6_K 最小 0.996214118（≥0.995）。  
  - 长度桶/边界：最多 2 chunks/300 pads/30.2s（扩展边界 66s 在视频联合中）；独立音频最大 30.2s。  
  - MRL：T41/T44b 未系统覆盖 MRL；T54b MRL 抽测交错首用例非独立音频全维。  
  - 缺口：独立音频五维 MRL 未逐用例；MLX 音频配套无证据；低精度主干音频仅 smoke 无质量门禁；更长独立音频未测。  
  - 证据：[t41-wemm-audio-omni.md](t41-wemm-audio-omni.md)；[t44b-wemm-gguf-audio.md](t44b-wemm-gguf-audio.md)；[t54b-wemm-gguf-companion.md](t54b-wemm-gguf-companion.md)
- **video — partial**：T42 原始无音轨 8 用例；T43a 同片有/无音轨 5 用例（含66s 3 chunks/450t）；T43b 交错 8 用例；T54b GGUF 配套视频开关。服务级原始最小余弦 0.999659993；路径/data URI 逐字节一致。  
  - 长度桶/边界：短视频 18–418 tokens；66s 3 chunks/450 audio tokens；图音文交错 226/545/324 tokens。  
  - MRL：T42/T43a/T43b 各只首用例覆盖五维 [64,128,256,512,1024]；其余 native 1024。  
  - 缺口：全部视频/联合/交错用例未全 MRL；MLX 视频无证据；低精度三档无视频质量/性能；无 32768 满载视频。  
  - 证据：[t42-wemm-video-omni.md](t42-wemm-video-omni.md)；[t43a-wemm-video-audio-switch.md](t43a-wemm-video-audio-switch.md)；[t43b-wemm-omni-interleave.md](t43b-wemm-omni-interleave.md)；[t54b-wemm-gguf-companion.md](t54b-wemm-gguf-companion.md)

### 3.3 来源、格式与适用性

| 来源 | 变体/格式 | 档位 | 模态 | 状态与备注 | 证据 |
| --- | --- | --- | --- | --- | --- |
| 官方 BF16 safetensors | 单文件 model.safetensors（文本/视觉/音频同源同文件） | original, fp16, w8a16, w8a8, w4a16 | text, image, audio, video | partial；original/fp16 覆盖文本全长度×MRL与四模态；低精度三档仅文本短桶+可选媒体 smoke。T29b/T30b/T31b/T53d 有真实服务/缓存签名隔离/ANE 归属/性能。 | [t24-wemm-long-context.md](t24-wemm-long-context.md)、[t24-wemm-long-context.json](t24-wemm-long-context.json)、[t24-wemm-long-context.external-verification.md](t24-wemm-long-context.external-verification.md)；[t29b-wemm-w8a16.md](t29b-wemm-w8a16.md)；[t30b-wemm-w8a8.md](t30b-wemm-w8a8.md)；[t31b-wemm-w4a16.md](t31b-wemm-w4a16.md)；[t40-wemm-vision.md](t40-wemm-vision.md)；[t41-wemm-audio-omni.md](t41-wemm-audio-omni.md)；[t42-wemm-video-omni.md](t42-wemm-video-omni.md)；[t43a-wemm-video-audio-switch.md](t43a-wemm-video-audio-switch.md)；[t43b-wemm-omni-interleave.md](t43b-wemm-omni-interleave.md)；[t53d-wemm-auto.md](t53d-wemm-auto.md)、[t53d-wemm-auto.json](t53d-wemm-auto.json) |
| GGUF 文本包 + GGUF 视觉/音频配套 | 官方 Q6_K/Q8_0、generated BF16/F16/Q2_K/Q4_K_M/Q5_K_M；视觉 mmproj 官方 f16+f32、Q8_0、Q4_K_M；音频 audio.gguf f16-gguf | original, fp16 | text, image, audio, video | partial；T26/T53a 文本短桶；T44a/b 单配套；T54b 双配套组合通过（BF16 文本 min 0.999414654；Q6_K min 0.996214118 按≥0.995）。Q4_K_M 视觉对同源反量化通过，对官方基线 0.991–0.994 仅记录源量化偏差。低精度档无记录。 | [t26-wemm-gguf-text-pack.md](t26-wemm-gguf-text-pack.md)；[t44a-wemm-gguf-vision.md](t44a-wemm-gguf-vision.md)、[t44a-wemm-gguf-vision.json](t44a-wemm-gguf-vision.json)；[t44b-wemm-gguf-audio.md](t44b-wemm-gguf-audio.md)；[t53a-gguf-cross-backend-fidelity.md](t53a-gguf-cross-backend-fidelity.md)、[t53a-gguf-cross-backend-fidelity.mainline-applicability.md](t53a-gguf-cross-backend-fidelity.mainline-applicability.md)；[t54b-wemm-gguf-companion.md](t54b-wemm-gguf-companion.md) |
| MLX 文本包 | affine 3/4/5/6/8-bit g64+mixed；MXFP4/8+mixed；NVFP4 plain/global_scale+mixed；T53b3 正式 12 源；affine 2-bit 仅诊断、formal 门禁排除 | original, fp16 | text | partial；文本短桶+五维 MRL 对同源 CPU FP32 反量化 ≥0.995；正式源全 15/15 向量（整体 min 0.999392344；T53b1 min 0.999857313；T53b2 min 0.999850704）。无媒体配套；低精度档无证据。 | [t27-wemm-mlx-text-pack.md](t27-wemm-mlx-text-pack.md)；[t53b1-wemm-mxfp-import.md](t53b1-wemm-mxfp-import.md)；[t53b2-wemm-nvfp4-import.md](t53b2-wemm-nvfp4-import.md)；[t53b3-mlx-cross-backend-fidelity.md](t53b3-mlx-cross-backend-fidelity.md)、[t53b3-mlx-cross-backend-fidelity.json](t53b3-mlx-cross-backend-fidelity.json) |

### 3.4 已产出的质量/性能记录摘要

- **原始 BF16 文本长/短（T24）**（参考：官方 PyTorch CPU FP32）：boundary_32768_wall_ms=289072.619；median_8192_ms=38473.394；median_2048_ms=9570.522；median_512_ms=2047.057；peak_rss_mb_max=1293.3；ane_ioreg=真实进程命中96条。证据：[t24-wemm-long-context.md](t24-wemm-long-context.md)、[t24-wemm-long-context.json](t24-wemm-long-context.json)、[t24-wemm-long-context.external-verification.md](t24-wemm-long-context.external-verification.md)
- **四档文本短桶（T53d 同条件对比）**（参考：fp16 官方≥0.999；W8/W4 同源或官方≥0.995）：fp16_p50_ms=38.271；fp16_batch_vectors_s=17.665；fp16_peak_rss_mb=2079.6；w8a16_p50_ms=35.399；w8a16_batch_vectors_s=19.04；w8a16_peak_rss_mb=2084.8；w8a8_p50_ms=58.724；w8a8_batch_vectors_s=12.379；w8a8_peak_rss_mb=2207.6；w4a16_p50_ms=34.973；w4a16_batch_vectors_s=15.646；w4a16_peak_rss_mb=2220；ane_layers_kernels=fp16 24/96；w8a16 24/96；w8a8 24/192；w4a16 24/96。证据：[t53d-wemm-auto.md](t53d-wemm-auto.md)、[t53d-wemm-auto.json](t53d-wemm-auto.json)；[t53c-coreml-auto-quant.md](t53c-coreml-auto-quant.md)、[t53c-coreml-auto-quant.json](t53c-coreml-auto-quant.json)
- **媒体原始 BF16（T40/T41/T42/T43a/T43b）**（参考：官方 PyTorch CPU FP32）：image_p50_ms=435.1–1087.5；大图3285.0；audio_single_chunk_p50_ms=2697.7–3069.96；audio_30_2s_p50_ms=5583.99；video_short_p50_ms=145.2–369.7；video_64frame_418tok_p50_ms=1861.8；request_peak_rss_mb=2322.8。证据：[t40-wemm-vision.md](t40-wemm-vision.md)；[t41-wemm-audio-omni.md](t41-wemm-audio-omni.md)；[t42-wemm-video-omni.md](t42-wemm-video-omni.md)；[t43a-wemm-video-audio-switch.md](t43a-wemm-video-audio-switch.md)；[t43b-wemm-omni-interleave.md](t43b-wemm-omni-interleave.md)

### 3.5 缺口与退回责任项

- W8A16、W8A8、W4A16 只在原始 BF16 safetensors 文本 64-token 短桶与五维 MRL 有证明；512/2048/8192/32768 与所有媒体对官方参考质量/性能未覆盖，HTTP smoke 不能当质量通过。
- GGUF/MLX/已量化源只有 original/fp16；MLX 只有文本，affine 2-bit 仅诊断不计正式通过。
- 媒体 MRL 抽样：独立图、音无全维系统覆盖；视频、联合、交错只有首用例五维；媒体长上下文与 32768 未测。
- T53a GGUF 全量证据为原候选二进制，如发布要求最终主线哈希需重采。

退回：量化档长序列与媒体缺口 → #39 T29b、#41 T30b、#43 T31b、#76 T53d；媒体 MRL、长上下文、MLX 媒体配套缺口 → #53 T40、#54 T41、#55 T42、#56 T43a、#57 T43b、#36 T27、#72 T53b1、#73 T53b2；T53a 主线复采 → #71 T53a。

## 4. WeMM-Embedding-Omni-3B

- 模型/来源：tencent/WeMM-Embedding-Omni-3B（只读双 shard safetensors；T46/T52a/T54e）
- 适用模态：text, image, audio, video
- 声明能力：输出 2048 维；MRL [64, 128, 256, 512, 1024, 2048]；上下文/桶：32768；固定 64-token 分块至 32768。
- 总体结论：**partial**（不是全系列通过）。

### 4.1 四个目标档位分列

| 目标档位 | 状态 | 实际档位 | 已证范围 | 缺口/说明 | 证据 |
| --- | --- | --- | --- | --- | --- |
| FP16（original/fp16 → ane-fp16+cpu-fp32） | partial | ane-fp16+cpu-fp32 | 真实服务文本、图像/音频/交错、最终视频候选均通过各自官方参考；文本主干 96 私有 ANE kernel，媒体塔诚实 CPU FP32。 | 仅 original/fp16；长桶/媒体仅 native 抽样；32768 只有拒绝测试无接受质量；原始 JPEG 大图失败保留。 | [t46-omni-3b-text.md](t46-omni-3b-text.md)、[t46-omni-3b-text.json](t46-omni-3b-text.json)；[t52a-omni-3b-media.md](t52a-omni-3b-media.md)、[t52a-omni-3b-media.json](t52a-omni-3b-media.json)；[t54e-omni-3b-video.md](t54e-omni-3b-video.md)、[t54e-omni-3b-video.candidate.json](t54e-omni-3b-video.candidate.json)、[t54e-omni-3b-video.candidate.compare.json](t54e-omni-3b-video.candidate.compare.json)；[t54a2-cross-model-media-context.md](t54a2-cross-model-media-context.md) |
| W8A16 | not_evidenced | 未实测 | 未见 3B W8A16 验收记录。 | 不能记为通过；退回私有 ANE 档位实施或型号接入项。 | [t46-omni-3b-text.md](t46-omni-3b-text.md)、[t46-omni-3b-text.json](t46-omni-3b-text.json) |
| W8A8 | not_evidenced | 未实测 | T46 实测 --ane-quant w8a8 exit 1：校准表不匹配（0.9B 1024→8224 不适用 3B 2048→8224），属实现拒绝而非支持。 | 3B 无匹配校准或可执行 W8A8。 | [t46-omni-3b-text.md](t46-omni-3b-text.md)、[t46-omni-3b-text.json](t46-omni-3b-text.json) |
| W4A16 | not_evidenced | 未实测 | 未见 3B W4A16 验收记录。 | 不能记为通过。 | [t46-omni-3b-text.md](t46-omni-3b-text.md)、[t46-omni-3b-text.json](t46-omni-3b-text.json) |

### 4.2 适用模态、长度桶与 MRL

- **text — partial**：T46 11 组通过（短文本3句 + 510/2725/8196 tokens，测试桶 64/512/2048/8192）；超 32768 拒绝 PASS。官方 FP32 最低余弦 0.9997980145；p50 80.55 ms；ANE ioreg与ane_trace。  
  - 长度桶/边界：64/512/2048/8192 native；精确 32768 接受未测（仅 32780 拒绝）。  
  - MRL：short_en_weather 覆盖 64..2048 全 6 维；其余长序列仅 native 2048；T54a2 边界主要 2048。  
  - 缺口：32768 接受及各维质量未测；未逐桶全 6 维；批量有效吞吐未报告。  
  - 证据：[t46-omni-3b-text.md](t46-omni-3b-text.md)、[t46-omni-3b-text.json](t46-omni-3b-text.json)
- **image — partial**：T52a PNG 主门禁 5 用例 + wide PNG 全 6 维 PASS；其余 native 2048。原始 JPEG wide_landscape_640x240.jpg 对官方 FP32 仅 0.99699–0.99883（六维均小于 0.999，保留 FAIL*）。  
  - 长度桶/边界：70–177 tokens 短上下文（PNG）；大图未见。  
  - MRL：wide PNG 全 6 维通过（0.99985426–0.99995808）；其余仅 native 2048。  
  - 缺口：原始 JPEG 格式未过 0.999（ImageIO 与 Pillow 归因；主门禁改同帧无损 PNG，不能算 JPEG 通过）；未全用例乘全 MRL。  
  - 证据：[t52a-omni-3b-media.md](t52a-omni-3b-media.md)、[t52a-omni-3b-media.json](t52a-omni-3b-media.json)
- **audio — partial**：T52a 10 行短音、真实语音、音文追加、显式中间、5.2s 边界与图文音交错，对官方 FP32 全部 PASS（最小 audio-explicit-middle 0.99955917）；音频塔 CPU FP32。  
  - 长度桶/边界：162–231 tokens 短上下文。  
  - MRL：audio-speech-only 全 6 维；其余仅 native 2048。  
  - 缺口：无长音频或 32768；其余音频用例未全 MRL；无其他音频容器系统证据。  
  - 证据：[t52a-omni-3b-media.md](t52a-omni-3b-media.md)、[t52a-omni-3b-media.json](t52a-omni-3b-media.json)
- **video — partial**：T54e 最终候选（stereo 视频音轨修复已合入 #167）：7 纯视频、5 同片联合或仅画面、768 cap 全部真实服务通过，all_passed=true、独立复核失败项为空；原基线 AAC joint 0.99882220 FAIL 保留不覆盖。  
  - 长度桶/边界：7 纯视频 18–418 tokens；5 联合 168–872 tokens（使用 8192 AV 预算）。  
  - MRL：18/18 通过：纯视频、联合、仅画面各 1 个代表乘 6 维；其余 native 2048。  
  - 缺口：全部视频用例乘 6 维未全测；32768 满载视频未测；低精度档无视频证据。  
  - 证据：[t54e-omni-3b-video.md](t54e-omni-3b-video.md)、[t54e-omni-3b-video.candidate.json](t54e-omni-3b-video.candidate.json)、[t54e-omni-3b-video.candidate.compare.json](t54e-omni-3b-video.candidate.compare.json)

### 4.3 来源、格式与适用性

| 来源 | 变体/格式 | 档位 | 模态 | 状态与备注 | 证据 |
| --- | --- | --- | --- | --- | --- |
| 官方 BF16 safetensors | 双 shard model-00001/00002-of-00002.safetensors（文本/视觉/音频），T46/T52a/T54e 只读 | original, fp16 | text, image, audio, video | partial；未见 3B GGUF、MLX 或其他量化源真实服务记录；离线单测的 0.9B GGUF 兼容不等于 3B 来源通过。 | [t46-omni-3b-text.md](t46-omni-3b-text.md)、[t46-omni-3b-text.json](t46-omni-3b-text.json)；[t52a-omni-3b-media.md](t52a-omni-3b-media.md)、[t52a-omni-3b-media.json](t52a-omni-3b-media.json)；[t54e-omni-3b-video.md](t54e-omni-3b-video.md)、[t54e-omni-3b-video.candidate.json](t54e-omni-3b-video.candidate.json)、[t54e-omni-3b-video.candidate.compare.json](t54e-omni-3b-video.candidate.compare.json) |

### 4.4 已产出的质量/性能记录摘要

- **original/fp16 文本（T46）**（参考：官方 CPU FP32）：cold_prepare_ms=19095.5；warm_trace_prepare_ms=13649.3；short_p50_ms=80.55；short_p95_ms=81.48；short_p99_ms=81.67；tok8196_http_ms=34535.01；cold_ready_peak_rss_mb=3347；warm_trace_peak_rss_mb=664.2。证据：[t46-omni-3b-text.md](t46-omni-3b-text.md)、[t46-omni-3b-text.json](t46-omni-3b-text.json)
- **original/fp16 媒体/视频（T52a/T54e）**（参考：官方 CPU FP32）：image_http_ms_range=701.4–1977.1；audio_http_ms_range=6960.6–8608.7；vision_load_ms=895；audio_load_ms=2534.9；media_peak_rss_mb=8172.2；video_candidate_ready_s=10.418；video_candidate_peak_rss_mb=8098.3；video_candidate_joint_max_ms=23115.3。证据：[t52a-omni-3b-media.md](t52a-omni-3b-media.md)、[t52a-omni-3b-media.json](t52a-omni-3b-media.json)；[t54e-omni-3b-video.md](t54e-omni-3b-video.md)、[t54e-omni-3b-video.candidate.json](t54e-omni-3b-video.candidate.json)、[t54e-omni-3b-video.candidate.compare.json](t54e-omni-3b-video.candidate.compare.json)

### 4.5 缺口与退回责任项

- 仅 FP16/original 有实测；W8A16、W8A8、W4A16 无 3B 通过记录（W8A8 明确校准不匹配被拒绝）。
- 文本只有短用例全 MRL，长桶仅 native 2048；32768 接受及质量未测。
- T52a 原始 JPG 大图六维均低于 0.999，主门禁靠无损 PNG；若保留所有格式包含该 JPEG，则此项未通过。
- 仅官方 BF16 safetensors 来源；视频 MRL/长上下文为抽样。

退回：文本、32768、逐桶 MRL → #62 T46；原始 JPEG 失败与图、音全维 MRL → #68 T52a；视频全用例 MRL 与长上下文 → #83 T54e；缺失量化档 → 私有 ANE 档位实施项 #39 T29b、#41 T30b、#43 T31b 与 3B 接入项。

## 5. WeMM-Embedding-Omni-5B

- 模型/来源：tencent/WeMM-Embedding-Omni-5B（只读三 shard safetensors；T47/T52b/T54f）
- 适用模态：text, image, audio, video
- 声明能力：输出 2560 维；MRL [64, 128, 256, 512, 1024, 2560]；上下文/桶：32768；固定 64-token 分块至 32768。
- 总体结论：**partial**（不是全系列通过）。

### 5.1 四个目标档位分列

| 目标档位 | 状态 | 实际档位 | 已证范围 | 缺口/说明 | 证据 |
| --- | --- | --- | --- | --- | --- |
| FP16（original/fp16 → ane-fp16+cpu-fp32） | partial | ane-fp16+cpu-fp32 | 文本 T47 通过；媒体 T52b 图像、音频、交错通过；视频 T54f 仅离线候选，真实服务未运行。 | 视频真实服务、参考、性能、ANE 全部缺失（#84 开放）；32768 仅有限值与范数；逐桶 MRL 与原始 JPEG 缺口同 3B。 | [t47-omni-5b-text.md](t47-omni-5b-text.md)、[t47-omni-5b-text.json](t47-omni-5b-text.json)；[t52b-omni-5b-media.md](t52b-omni-5b-media.md)、[t52b-omni-5b-media.json](t52b-omni-5b-media.json)；[t54f-omni-5b-video.md](t54f-omni-5b-video.md)、[t54f-omni-5b-video.preflight-geometry.json](t54f-omni-5b-video.preflight-geometry.json)、[t54f-omni-5b-video.offline-regression.txt](t54f-omni-5b-video.offline-regression.txt) |
| W8A16 | not_evidenced | 未实测 | 未见 5B W8A16 验收记录。 | 不能记为通过。 | [t47-omni-5b-text.md](t47-omni-5b-text.md)、[t47-omni-5b-text.json](t47-omni-5b-text.json) |
| W8A8 | not_evidenced | 未实测 | T47 --ane-quant w8a8 exit 1：expected 96 calibrated kernels but model layout has 128，明确拒绝。 | 无 5B 可执行 W8A8 或匹配校准。 | [t47-omni-5b-text.md](t47-omni-5b-text.md)、[t47-omni-5b-text.json](t47-omni-5b-text.json) |
| W4A16 | not_evidenced | 未实测 | 未见 5B W4A16 验收记录。 | 不能记为通过。 | [t47-omni-5b-text.md](t47-omni-5b-text.md)、[t47-omni-5b-text.json](t47-omni-5b-text.json) |

### 5.2 适用模态、长度桶与 MRL

- **text — partial**：T47 11 行通过（对应 64/512/2048/8192）；32768 独立热启请求仅验证 HTTP 200、有限值、L2=1.000123，无官方参考余弦、非逐维。官方 FP32 最低原生余弦 0.9995256435（8192）；p50 211.6 ms；ANE ioreg与ane_trace。  
  - 长度桶/边界：64/512/2048/8192 native 全测；32768 接受仅有限、范数、维数；超 32768 拒绝 PASS。  
  - MRL：short_en_weather 全 6 维；长序列仅 native 2560；32768 仅 native 有限与范数。  
  - 缺口：32768 无余弦或逐维质量；其余长桶未全 MRL；批量有效吞吐未报告。  
  - 证据：[t47-omni-5b-text.md](t47-omni-5b-text.md)、[t47-omni-5b-text.json](t47-omni-5b-text.json)
- **image — partial**：T52b 主门禁 PNG 5 图/图文及大图 448 tokens（454 rows）；额外 6 维 MRL 在 wide PNG。PNG 全部 PASS。原始 JPG wide_landscape_640x240.jpg 余弦 0.99639549 小于 0.999，保留 FAIL*；原始 WebP 通过。  
  - 长度桶/边界：70–454 tokens 短上下文。  
  - MRL：wide PNG 覆盖 64/128/256/512/1024/2560 全 6 维（0.99979474–0.99991235）；其余 native 2560。  
  - 缺口：原始 JPEG 未通过 0.999；全用例乘全 MRL 未覆盖。  
  - 证据：[t52b-omni-5b-media.md](t52b-omni-5b-media.md)、[t52b-omni-5b-media.json](t52b-omni-5b-media.json)
- **audio — partial**：T52b 音频 11 行含短音、真实语音、多块 30.2s（600 audio tokens/653 prompt tokens）与 5.2s 分组边界；均短上下文。官方 FP32 全部 PASS，最小约 0.99947884；音频塔 CPU FP32。  
  - 长度桶/边界：最多 2 chunks/600 audio tokens/30.2s。  
  - MRL：audio-speech-only 全 6 维；其余仅 native 2560。  
  - 缺口：无长音频或 32768 媒体；其余音频用例未全 MRL；低精度主干音频质量无记录。  
  - 证据：[t52b-omni-5b-media.md](t52b-omni-5b-media.md)、[t52b-omni-5b-media.json](t52b-omni-5b-media.json)
- **video — offline_only**：T54f 仅离线：修复 5B joint video-audio 预算（0.1 s/300 tokens per chunk）与分组，7 纯视频与 5 联合 processor-only preflight、12/12 原生模板/token/MRoPE 对拍、单测与真实解码回归通过。PARTIAL：未运行完整 5B 官方 CPU FP32 参考，未启动真实 ghost-ane-embed，未采 ANE、性能、内存；报告明确不得据此关闭 #84。  
  - 长度桶/边界：预检 7 纯视频与 5 联合预算/分组，无真实输出。  
  - MRL：无真实输出，故无 MRL 实测（声明 6 维）。  
  - 缺口：真实视频向量质量、单向量输出、MRL 6 维、拒绝与恢复、延迟、内存、ANE 归属全部待补。  
  - 证据：[t54f-omni-5b-video.md](t54f-omni-5b-video.md)、[t54f-omni-5b-video.preflight-geometry.json](t54f-omni-5b-video.preflight-geometry.json)、[t54f-omni-5b-video.offline-regression.txt](t54f-omni-5b-video.offline-regression.txt)

### 5.3 来源、格式与适用性

| 来源 | 变体/格式 | 档位 | 模态 | 状态与备注 | 证据 |
| --- | --- | --- | --- | --- | --- |
| 官方 BF16 safetensors | 三 shard model-00001..00003-of-00003.safetensors；T54f 只读静态核对 | original, fp16 | text, image, audio, video | partial；仅原始/显式 fp16 有真实服务证据；未见 5B GGUF、MLX 或其他源验收记录。 | [t47-omni-5b-text.md](t47-omni-5b-text.md)、[t47-omni-5b-text.json](t47-omni-5b-text.json)；[t52b-omni-5b-media.md](t52b-omni-5b-media.md)、[t52b-omni-5b-media.json](t52b-omni-5b-media.json)；[t54f-omni-5b-video.md](t54f-omni-5b-video.md)、[t54f-omni-5b-video.preflight-geometry.json](t54f-omni-5b-video.preflight-geometry.json)、[t54f-omni-5b-video.offline-regression.txt](t54f-omni-5b-video.offline-regression.txt) |

### 5.4 已产出的质量/性能记录摘要

- **original/fp16 文本（T47）**（参考：官方 CPU FP32）：ready_cold_s=25.354；ready_warm_s=18.202；short_p50_ms=211.6；short_p95_ms=227.02；short_p99_ms=227.23；tok8196_http_ms=86629.84；boundary32768_http_ms=627370.82；prepare_peak_rss_mb_cold=9026.2；prepare_peak_rss_mb_warm=2179.1；peak_rss_mb_8196_request=10083.7；boundary32768_peak_rss_mb=4879.8。证据：[t47-omni-5b-text.md](t47-omni-5b-text.md)、[t47-omni-5b-text.json](t47-omni-5b-text.json)
- **original/fp16 媒体（T52b）**（参考：官方 CPU FP32）：ready_warm_s=30.71；image_http_p50_ms=3038.8；image_http_p95_ms=8521；image_max_ms=12676.1；audio_http_p50_ms=10249.1；audio_long_30_2s_ms=21671.2；interleave_ms=10815.6；peak_rss_mb=7396.3。证据：[t52b-omni-5b-media.md](t52b-omni-5b-media.md)、[t52b-omni-5b-media.json](t52b-omni-5b-media.json)

### 5.5 缺口与退回责任项

- 视频联验 #84 仍开放：只有离线候选、处理器预检、单测，无官方 FP32 参考向量，无真实服务，无 MRL、拒绝、恢复、性能、ANE 证据。
- W8A16、W8A8、W4A16 无 5B 通过记录（W8A8 明确因校准不匹配被拒绝）；仅 original/fp16。
- 文本 32768 只验边界有限值与范数，未验余弦或 MRL；长文本仅 native 2560；原始 JPEG 大图 FAIL*；媒体 MRL 只抽测部分用例。
- 仅官方 BF16 safetensors 来源。

退回：视频缺口 → #84 T54f（需大内存/ANE 窗口完成官方参考与真实服务）；文本 32768 逐维质量 → #63 T47；原始 JPEG 失败、其余媒体 MRL → #69 T52b；缺失量化档 → 私有 ANE 档位实施项 #39、#41、#43 与 5B 接入或媒体项。

## 6. WeMM-Embedding-Omni-9B

- 模型/来源：tencent/WeMM-Embedding-Omni-9B（只读四 shard safetensors；T48/T52c/T54g；与无音频 WeMM-Embedding-9B 不同款）
- 适用模态：text, image, audio, video
- 声明能力：输出 4096 维；MRL [64, 128, 256, 512, 1024, 2048, 4096]；上下文/桶：32768；固定 64-token 分块至 32768。
- 总体结论：**partial**（不是全系列通过）。

### 6.1 四个目标档位分列

| 目标档位 | 状态 | 实际档位 | 已证范围 | 缺口/说明 | 证据 |
| --- | --- | --- | --- | --- | --- |
| FP16（original/fp16 → ane-fp16+cpu-fp32） | partial | ane-fp16+cpu-fp32 | 文本主干按官方 FP32 参考 6 个 native 4096 向量通过（最低 0.9991283121）；图像、音频、交错真实服务功能与几何通过，但对官方 BF16 诊断参考 10/24 行低于 0.999，最终 FP32 门禁未跑，all_pass=false；视频无真实服务。 | 媒体最终官方 CPU FP32 参考缺失（#70 开放）；视频真实联验缺失（#85 开放）；文本低维仅 BF16 参考通过，未对 FP32 复测；32768 无余弦。 | [t48-omni-9b-text.md](t48-omni-9b-text.md)、[t48-omni-9b-text.json](t48-omni-9b-text.json)、[t48-omni-9b-text.first-run-tokenizer-failure.md](t48-omni-9b-text.first-run-tokenizer-failure.md)；[t52c-omni-9b-media.md](t52c-omni-9b-media.md)、[t52c-omni-9b-media.json](t52c-omni-9b-media.json)；[t54g-omni-9b-video.md](t54g-omni-9b-video.md)、[t54g-omni-9b-video.preflight-geometry.json](t54g-omni-9b-video.preflight-geometry.json)、[t54g-omni-9b-video.offline-regression.txt](t54g-omni-9b-video.offline-regression.txt)；[t54a2-cross-model-media-context.md](t54a2-cross-model-media-context.md) |
| W8A16 | not_evidenced | 未实测 | 未见 9B W8A16 验收记录。 | 不能记为通过。 | [t48-omni-9b-text.md](t48-omni-9b-text.md)、[t48-omni-9b-text.json](t48-omni-9b-text.json)、[t48-omni-9b-text.first-run-tokenizer-failure.md](t48-omni-9b-text.first-run-tokenizer-failure.md) |
| W8A8 | not_evidenced | 未实测 | T48 --ane-quant w8a8 exit 1，96 vs 128 校准表布局不匹配明确拒绝。 | 无 9B 可执行 W8A8 或匹配校准。 | [t48-omni-9b-text.md](t48-omni-9b-text.md)、[t48-omni-9b-text.json](t48-omni-9b-text.json)、[t48-omni-9b-text.first-run-tokenizer-failure.md](t48-omni-9b-text.first-run-tokenizer-failure.md) |
| W4A16 | not_evidenced | 未实测 | 未见 9B W4A16 验收记录。 | 不能记为通过。 | [t48-omni-9b-text.md](t48-omni-9b-text.md)、[t48-omni-9b-text.json](t48-omni-9b-text.json)、[t48-omni-9b-text.first-run-tokenizer-failure.md](t48-omni-9b-text.first-run-tokenizer-failure.md) |

### 6.2 适用模态、长度桶与 MRL

- **text — partial**：T48 12 组向量：short_en 7 个 MRL 与其余 5 用例 native 4096（512/2048/8192 测试桶）；精确 32768 接受（HTTP 200 有限与范数）与 32769 拒绝恢复通过，但 32768 未做官方参考余弦。首轮 tokenizer 失配已修复并保留失败记录。BF16 参考 11/12 PASS，1 FAIL（len_512_en=0.9988392227）；最终对官方 CPU FP32 六例 PASS（min 0.9991283121），BF16 失败原样保留归因为参考精度差。  
  - 长度桶/边界：64/512/2048/8192 native 全测；32768 接受仅有限与范数；32769 拒绝恢复。  
  - MRL：7 维 [64,128,256,512,1024,2048,4096] 对官方 BF16 short_en 全通过；对应官方 FP32 参考已采集但引擎低维未复测（lead 内存约束），只有 native 4096 六例对 FP32 通过。其余长序列仅 native 4096。  
  - 缺口：MRL 低维缺 engine 对 FP32 实测（只有 BF16 参考，FP32 参考已备未跑）；32768 无余弦或逐维；长桶未全维。  
  - 证据：[t48-omni-9b-text.md](t48-omni-9b-text.md)、[t48-omni-9b-text.json](t48-omni-9b-text.json)、[t48-omni-9b-text.first-run-tokenizer-failure.md](t48-omni-9b-text.first-run-tokenizer-failure.md)
- **image — not_accepted**：T52c 5 PNG 主门禁与 3 原始 JPG/WebP 补充，真实服务 HTTP 200、几何、懒加载、拒绝恢复通过；4096 维。对官方 CPU BF16 诊断参考 14/24 行通过（跨全部媒体），10/24 低于 0.999；图像部分含 wide 1024/2048/4096、asymmetric、large-wide 失败；原始 JPG/WebP 补充也有失败。完整 FP32 参考未跑。  
  - 长度桶/边界：73/179/105/90/457 tokens 等短上下文。  
  - MRL：仅 wide image-text 7 维（诊断 BF16）与部分用例；其余 native 4096。  
  - 缺口：最终官方 CPU FP32 参考未运行，不能判定通过；#70 开放。  
  - 证据：[t52c-omni-9b-media.md](t52c-omni-9b-media.md)、[t52c-omni-9b-media.json](t52c-omni-9b-media.json)
- **audio — not_accepted**：T52c 6 音频与音频交错用例，真实服务 HTTP 200、有限、几何、分组通过；2 chunks/30.2s 有覆盖。BF16 诊断下 tone、audio-text、audio-explicit-middle、boundary-5.2s 等 4096 维低于 0.999；两例 30.2s 与 speech 低维通过。最终 FP32 未跑。  
  - 长度桶/边界：315/320/321/656 tokens；最多 2 chunks/30.2s。  
  - MRL：audio-speech-only 7 维诊断 BF16；其余 native 4096。  
  - 缺口：最终官方 FP32 质量门禁未完成；其余低精度或长音频组合未测。  
  - 证据：[t52c-omni-9b-media.md](t52c-omni-9b-media.md)、[t52c-omni-9b-media.json](t52c-omni-9b-media.json)
- **video — offline_only**：T54g PARTIAL 离线：7 纯视频与 5 同片音视频官方 AutoProcessor preflight 通过；原生 ids/MRoPE/NFC 12/12 对拍；真实 CPU 解码与规划 37 checks 通过。未生成完整 9B PyTorch FP32 参考（约 38GB 权重），未启动真实 ghost-ane-embed 或 ane_trace，无延迟、RSS、余弦、单向量门禁。  
  - 长度桶/边界：预检 12 用例与 7 维 MRL 声明，无真实输出。  
  - MRL：无真实向量；只有 7 维配置声明与预检预期。  
  - 缺口：视频质量、MRL 7 维、拒绝恢复、性能、ANE 全部未实测；#85 开放。  
  - 证据：[t54g-omni-9b-video.md](t54g-omni-9b-video.md)、[t54g-omni-9b-video.preflight-geometry.json](t54g-omni-9b-video.preflight-geometry.json)、[t54g-omni-9b-video.offline-regression.txt](t54g-omni-9b-video.offline-regression.txt)

### 6.3 来源、格式与适用性

| 来源 | 变体/格式 | 档位 | 模态 | 状态与备注 | 证据 |
| --- | --- | --- | --- | --- | --- |
| 官方 BF16 safetensors | 四 shard model-00001..00004-of-00004.safetensors；T48/T52c 实机只读；T54g 预检 | original, fp16 | text, image, audio, video | partial；仅 original/fp16 有实机记录；本文不将其与无音频 WeMM-Embedding-9B 复用。 | [t48-omni-9b-text.md](t48-omni-9b-text.md)、[t48-omni-9b-text.json](t48-omni-9b-text.json)、[t48-omni-9b-text.first-run-tokenizer-failure.md](t48-omni-9b-text.first-run-tokenizer-failure.md)；[t52c-omni-9b-media.md](t52c-omni-9b-media.md)、[t52c-omni-9b-media.json](t52c-omni-9b-media.json)；[t54g-omni-9b-video.md](t54g-omni-9b-video.md)、[t54g-omni-9b-video.preflight-geometry.json](t54g-omni-9b-video.preflight-geometry.json)、[t54g-omni-9b-video.offline-regression.txt](t54g-omni-9b-video.offline-regression.txt) |

### 6.4 已产出的质量/性能记录摘要

- **original/fp16 文本（T48）**（参考：官方 CPU FP32；低维仅 BF16）：first_miss_ready_s=112.43；warm_ready_s=36.3；short_p50_ms=377.03；short_p95_ms=456.35；short_p99_ms=472.68；tok8198_http_ms=136564.15；boundary32768_http_ms=786685.96；first_prepare_peak_rss_mb=9151.2；warm_prepare_peak_rss_mb=4073.3；cached_weight_bytes=12629049344。证据：[t48-omni-9b-text.md](t48-omni-9b-text.md)、[t48-omni-9b-text.json](t48-omni-9b-text.json)、[t48-omni-9b-text.first-run-tokenizer-failure.md](t48-omni-9b-text.first-run-tokenizer-failure.md)
- **original/fp16 媒体诊断（T52c）**（参考：官方 CPU BF16 诊断（非最终门禁））：ready_warm_s=33.34；image_http_p50_ms=3121.2；image_max_http_ms=10773.7；audio_http_p50_ms=10434.1；audio_max_http_ms=22645.5；interleave_ms=14880.8；service_peak_rss_mb_max=7555.9；vision_load_ms=1322.7；audio_load_ms=4599.7。证据：[t52c-omni-9b-media.md](t52c-omni-9b-media.md)、[t52c-omni-9b-media.json](t52c-omni-9b-media.json)

### 6.5 缺口与退回责任项

- T52c 10/24 行对官方 BF16 诊断参考低于 0.999，真实服务 all_pass=false、脚本 exit 1；官方 CPU FP32 全模型参考尚未采集，最终 0.999 门禁未完成；#70 开放。媒体功能与几何通过不等于质量通过。
- T54g 视频仅离线候选，未跑完整参考与真实服务；#85 开放。
- 文本低维 MRL 缺 engine 对 FP32 数据；32768 无余弦；原始 JPG/WebP 补充低于门限保留；三档量化无 9B 证据（W8A8 明确拒绝）。
- 仅官方 BF16 safetensors 来源；不得复用无音频 WeMM-Embedding-9B 或 T48 文本结论覆盖 9B 其他部分。

退回：媒体最终 FP32 门禁与失败行 → #70 T52c（需释放内存后重采官方 FP32 并复验）；视频真实联验 → #85 T54g（需约 38GB 参考与独占 ANE 窗口）；文本低维 FP32 复测与 32768 质量 → #64 T48；缺失量化档 → 私有 ANE 档位实施项 #39、#41、#43 与 9B 接入项。

## 7. WeMM-Embedding-2B（无音频 VL 版）

- 模型/来源：tencent/WeMM-Embedding-2B（无音频 VL；单 shard BF16 safetensors；T49/T54h）
- 适用模态：text, image, video
- 不适用（audio）：模型无 audio_config、0 个 model.audio.* 张量；T49/T54h 6 类音频请求与 use_audio_in_video=true 均显式 501，属设计不适用。
- 声明能力：输出 2048 维；MRL [64, 128, 256, 512, 1024, 2048]；上下文/桶：32768；固定 64-token 分块至 32768。
- 总体结论：**partial**（不是全系列通过）。

### 7.1 四个目标档位分列

| 目标档位 | 状态 | 实际档位 | 已证范围 | 缺口/说明 | 证据 |
| --- | --- | --- | --- | --- | --- |
| FP16（original/fp16 → ane-fp16+cpu-fp32） | partial | ane-fp16+cpu-fp32 | 文本 T49 全 4 长度桶乘 6 MRL 共 36 行 PASS；图像 9 行 PASS；视频 T54h 8 用例与 MRL、拒绝、恢复、ANE 全部通过。 | 32768 仅接受、有限、范数，无官方余弦或 MRL；媒体全用例未逐维 MRL；低精度三档无记录。 | [t49-wemm-2b.md](t49-wemm-2b.md)、[t49-wemm-2b.json](t49-wemm-2b.json)；[t54h-wemm-2b-video.md](t54h-wemm-2b-video.md)、[t54h-wemm-2b-video.json](t54h-wemm-2b-video.json)、[t54h-wemm-2b-video.compare.json](t54h-wemm-2b-video.compare.json)；[t54a2-cross-model-media-context.md](t54a2-cross-model-media-context.md) |
| W8A16 | not_evidenced | 未实测 | 未见 2B W8A16 验收记录。 | 不能记为通过。 | [t49-wemm-2b.md](t49-wemm-2b.md)、[t49-wemm-2b.json](t49-wemm-2b.json) |
| W8A8 | not_evidenced | 未实测 | T49/T54h 未记录 2B 的 W8A8 实测（0.9B 校准不适用于其他布局；需实测确认拒绝或支持）。 | 不能记为通过。 | [t49-wemm-2b.md](t49-wemm-2b.md)、[t49-wemm-2b.json](t49-wemm-2b.json)；[t54h-wemm-2b-video.md](t54h-wemm-2b-video.md)、[t54h-wemm-2b-video.json](t54h-wemm-2b-video.json)、[t54h-wemm-2b-video.compare.json](t54h-wemm-2b-video.compare.json) |
| W4A16 | not_evidenced | 未实测 | 未见 2B W4A16 验收记录。 | 不能记为通过。 | [t49-wemm-2b.md](t49-wemm-2b.md)、[t49-wemm-2b.json](t49-wemm-2b.json) |

### 7.2 适用模态、长度桶与 MRL

- **text — partial**：T49 4 个测试长度桶 64/512/2048/8192 全通过（对应 468/1960/8070 tokens）；精确 32768 接受、32769 拒绝恢复通过，但只验有限、L2、维数，无官方参考余弦。真实进程 p50 90.25 ms；批量 4 条有效吞吐 9.92 vectors/s；ANE 96 核。  
  - 长度桶/边界：测试桶 64/512/2048/8192 native；32768 接受仅有限、范数、维数。  
  - MRL：4 桶乘 6 维 [64,128,256,512,1024,2048] 共 36/36 行 PASS，全部不低于 0.999；8192 桶的 d=2048 有 engine 对 FP32 实参考，其余维度按报告口径均通过。  
  - 缺口：32768 无官方向量质量或 MRL；长桶其余维度参考口径见原表。  
  - 证据：[t49-wemm-2b.md](t49-wemm-2b.md)、[t49-wemm-2b.json](t49-wemm-2b.json)
- **image — partial**：T49 无损 PNG 9 行（仅图、图文追加、前置、显式中间），70/177/102/88 tokens 短上下文；对官方 CPU FP32 全部 PASS，视觉塔诚实 CPU FP32，文本主干 ANE。  
  - 长度桶/边界：70–177 tokens 短上下文。  
  - MRL：wide-text-appended 全 6 维；其余仅 native 2048。  
  - 缺口：未覆盖全图像用例乘全 MRL；长上下文图像或原始 JPEG 解码差异不在主门禁；未见 2B 其他来源图像。  
  - 证据：[t49-wemm-2b.md](t49-wemm-2b.md)、[t49-wemm-2b.json](t49-wemm-2b.json)
- **audio — not_applicable**：不适用：无音频塔；6 类音频或带音轨视频请求均 501，拒绝后文本与图像恢复一致。  
  - 长度桶/边界：不适用  
  - MRL：不适用  
  - 缺口：无需补齐音频能力；按适用范围排除。  
  - 证据：[t49-wemm-2b.md](t49-wemm-2b.md)、[t49-wemm-2b.json](t49-wemm-2b.json)；[t54h-wemm-2b-video.md](t54h-wemm-2b-video.md)、[t54h-wemm-2b-video.json](t54h-wemm-2b-video.json)、[t54h-wemm-2b-video.compare.json](t54h-wemm-2b-video.compare.json)
- **video — partial**：T54h 8 真实视频用例通过（310/316/315/317/302/158/1832 tokens；800 帧采样 cap=768 逐项一致），26/26 拒绝恢复通过；带 AAC 音轨的视觉路径与无音轨一致。官方 CPU FP32 最低 cosine 0.999602658；真实服务、性能、ANE 归属齐全。  
  - 长度桶/边界：8 视频 158–1832 tokens + 768 cap 采样；无音频联合。  
  - MRL：首用例 video-mp4-only 全 6 维 MRL 通过；其余视频 native 2048。  
  - 缺口：其余视频用例未全 MRL；未测 32768 满载视频；低精度档无视频证据。  
  - 证据：[t54h-wemm-2b-video.md](t54h-wemm-2b-video.md)、[t54h-wemm-2b-video.json](t54h-wemm-2b-video.json)、[t54h-wemm-2b-video.compare.json](t54h-wemm-2b-video.compare.json)

### 7.3 来源、格式与适用性

| 来源 | 变体/格式 | 档位 | 模态 | 状态与备注 | 证据 |
| --- | --- | --- | --- | --- | --- |
| 官方 BF16 safetensors | 单 shard model.safetensors（618 BF16 张量，0 音频张量），T49/T54h 只读 | original, fp16 | text, image, video | partial；未见 2B GGUF、MLX 或其他来源真实服务证据；低精度档无记录。 | [t49-wemm-2b.md](t49-wemm-2b.md)、[t49-wemm-2b.json](t49-wemm-2b.json)；[t54h-wemm-2b-video.md](t54h-wemm-2b-video.md)、[t54h-wemm-2b-video.json](t54h-wemm-2b-video.json)、[t54h-wemm-2b-video.compare.json](t54h-wemm-2b-video.compare.json) |

### 7.4 已产出的质量/性能记录摘要

- **original/fp16 文本与图像（T49）**（参考：官方 CPU FP32）：cold_total_prepare_ms=15121.4；warm_total_prepare_ms=10655.4；cold_prepare_peak_rss_mb=3233.1；warm_prepare_peak_rss_mb=533.9；short_p50_ms=90.25；short_p95_ms=104.39；batch4_wall_ms=403.21；batch4_effective_vectors_per_s=9.92；service_peak_rss_mib=2584.8；ane_ioreg=真实进程命中96条。证据：[t49-wemm-2b.md](t49-wemm-2b.md)、[t49-wemm-2b.json](t49-wemm-2b.json)
- **original/fp16 视频（T54h）**（参考：官方 CPU FP32）：ready_cold_ms=12723.1；ready_warm_ms=9488.9；short_video_p50_ms=1386.2–2798.6；video_24frame_1832tok_ms=17165.7；peak_rss_mb=5321.7；cold_exit_code=0；warm_exit_code=0。证据：[t54h-wemm-2b-video.md](t54h-wemm-2b-video.md)、[t54h-wemm-2b-video.json](t54h-wemm-2b-video.json)、[t54h-wemm-2b-video.compare.json](t54h-wemm-2b-video.compare.json)

### 7.5 缺口与退回责任项

- W8A16、W8A8、W4A16 无 2B 记录；仅 BF16 safetensors original/fp16。
- 32768 只有边界接受、有限、L2，无官方余弦或 MRL；媒体主要 native 2048，仅代表用例全 MRL。
- 无 GGUF、MLX 等来源记录；视频长满载未测。

退回：文本 32768 质量与逐桶 MRL → #65 T49；视频其余用例 MRL 与长上下文 → #86 T54h；缺失量化档与来源 → 私有 ANE 档位实施项 #39、#41、#43 与 2B 接入项。

## 8. WeMM-Embedding-4B（无音频 VL 版）

- 模型/来源：tencent/WeMM-Embedding-4B（无音频 VL；单 shard BF16 safetensors；T50/T54i）
- 适用模态：text, image, video
- 不适用（audio）：无 audio_config、0 个 model.audio.* 张量；T50/T54i 音频与 use_audio_in_video=true 均显式 501，属设计不适用。
- 声明能力：输出 2560 维；MRL [64, 128, 256, 512, 1024, 2560]；上下文/桶：32768；固定 64-token 分块至 32768。
- 总体结论：**partial**（不是全系列通过）。

### 8.1 四个目标档位分列

| 目标档位 | 状态 | 实际档位 | 已证范围 | 缺口/说明 | 证据 |
| --- | --- | --- | --- | --- | --- |
| FP16（original/fp16 → ane-fp16+cpu-fp32） | partial | ane-fp16+cpu-fp32 | 文本 T50 36/36 行（4 长度桶乘 6 MRL）通过；图像 T50 9/9、T54i 4 图文复验；视频 T54i 8 用例与 26 拒绝恢复真实服务全部通过。 | 32768 仅接受、有限、范数，无官方余弦或 MRL；图像与视频 MRL 主要首用例抽测；低精度无记录。 | [t50-wemm-4b.md](t50-wemm-4b.md)、[t50-wemm-4b.json](t50-wemm-4b.json)、[t50-wemm-4b.placeholder-audit.json](t50-wemm-4b.placeholder-audit.json)；[t54i-wemm-4b-video.md](t54i-wemm-4b-video.md)、[t54i-wemm-4b-video.json](t54i-wemm-4b-video.json)、[t54i-wemm-4b-video.compare.json](t54i-wemm-4b-video.compare.json)；[t54a2-cross-model-media-context.md](t54a2-cross-model-media-context.md) |
| W8A16 | not_evidenced | 未实测 | 未见 4B W8A16 验收记录。 | 不能记为通过。 | [t50-wemm-4b.md](t50-wemm-4b.md)、[t50-wemm-4b.json](t50-wemm-4b.json)、[t50-wemm-4b.placeholder-audit.json](t50-wemm-4b.placeholder-audit.json) |
| W8A8 | not_evidenced | 未实测 | T50 --ane-quant w8a8 exit 1：embedded calibration mismatch，expected 96 calibrated projections but 128。 | 无 4B 可执行 W8A8 或匹配校准。 | [t50-wemm-4b.md](t50-wemm-4b.md)、[t50-wemm-4b.json](t50-wemm-4b.json)、[t50-wemm-4b.placeholder-audit.json](t50-wemm-4b.placeholder-audit.json) |
| W4A16 | not_evidenced | 未实测 | 未见 4B W4A16 验收记录。 | 不能记为通过。 | [t50-wemm-4b.md](t50-wemm-4b.md)、[t50-wemm-4b.json](t50-wemm-4b.json)、[t50-wemm-4b.placeholder-audit.json](t50-wemm-4b.placeholder-audit.json) |

### 8.2 适用模态、长度桶与 MRL

- **text — partial**：T50 4 个测试桶 64/512/2048/8192 全通过；精确 32768 接受、32769 拒绝恢复通过，但只验有限、范数、维数，无官方余弦。真实进程 p50 223.19 ms，Batch-4 4.22 vectors/s，ANE 116 核加 CPU mlp_down 12 层。  
  - 长度桶/边界：64/512/2048/8192 native 全测；32768 接受仅有限、范数、维数。  
  - MRL：4 桶乘 6 维 [64,128,256,512,1024,2560] 全 36/36 PASS；对官方 FP32 与 bf16_prefix 两种参考均不低于 0.999；最低 0.9993357887（8192 原生）。  
  - 缺口：32768 无官方参考余弦或 MRL；批量吞吐仅 4 条短句代表负载。  
  - 证据：[t50-wemm-4b.md](t50-wemm-4b.md)、[t50-wemm-4b.json](t50-wemm-4b.json)、[t50-wemm-4b.placeholder-audit.json](t50-wemm-4b.placeholder-audit.json)
- **image — partial**：T50 9/9 无损 PNG 通过（70/177/102/88 tokens，含显式中间 88 tokens 修正审计）；T54i 4 图文用例对官方 CPU FP32 复验通过；官方参考最低 0.9998601334；视觉塔 CPU FP32（非 ANE）。  
  - 长度桶/边界：70–177 tokens 短上下文。  
  - MRL：wide-text 全 6 维；其余 native 2560。  
  - 缺口：全图像用例未全 MRL；原始 JPG/WebP 编码器差异未作为 4B 主门禁（主门禁 PNG）；无 4B 其他来源。  
  - 证据：[t50-wemm-4b.md](t50-wemm-4b.md)、[t50-wemm-4b.json](t50-wemm-4b.json)、[t50-wemm-4b.placeholder-audit.json](t50-wemm-4b.placeholder-audit.json)；[t54i-wemm-4b-video.md](t54i-wemm-4b-video.md)、[t54i-wemm-4b-video.json](t54i-wemm-4b-video.json)、[t54i-wemm-4b-video.compare.json](t54i-wemm-4b-video.compare.json)
- **audio — not_applicable**：不适用：无音频塔；音频或带音轨开关请求 501 且恢复一致。  
  - 长度桶/边界：不适用  
  - MRL：不适用  
  - 缺口：无需补齐音频；按适用范围排除。  
  - 证据：[t50-wemm-4b.md](t50-wemm-4b.md)、[t50-wemm-4b.json](t50-wemm-4b.json)、[t50-wemm-4b.placeholder-audit.json](t50-wemm-4b.placeholder-audit.json)；[t54i-wemm-4b-video.md](t54i-wemm-4b-video.md)、[t54i-wemm-4b-video.json](t54i-wemm-4b-video.json)、[t54i-wemm-4b-video.compare.json](t54i-wemm-4b-video.compare.json)
- **video — partial**：T54i 真实服务 8 视频用例（310/316/315/317/310/302/158/1832 tokens）与 768 帧采样 cap 全部通过；26/26 拒绝恢复通过；带 AAC 音轨仅视觉与无音轨一致。官方 CPU FP32 最低余弦 0.999578590（ProRes）；视觉塔 CPU FP32，文本主干 ANE 116 核；真实服务、性能、ANE 归属齐全。  
  - 长度桶/边界：8 视频 158–1832 tokens 加 768 cap 采样；无音频联合。  
  - MRL：首视频 video-mp4-only 全 6 维 MRL 通过；其余 native 2560。  
  - 缺口：其余视频用例未全 MRL；未测 32768 满载视频；低精度档无视频证据。  
  - 证据：[t54i-wemm-4b-video.md](t54i-wemm-4b-video.md)、[t54i-wemm-4b-video.json](t54i-wemm-4b-video.json)、[t54i-wemm-4b-video.compare.json](t54i-wemm-4b-video.compare.json)

### 8.3 来源、格式与适用性

| 来源 | 变体/格式 | 档位 | 模态 | 状态与备注 | 证据 |
| --- | --- | --- | --- | --- | --- |
| 官方 BF16 safetensors | 单 shard model.safetensors（724 张量，297 视觉 BF16 张量，0 音频），T50/T54i 只读 | original, fp16 | text, image, video | partial；未见 4B GGUF、MLX 或其他来源真实服务证据；低精度档无记录。 | [t50-wemm-4b.md](t50-wemm-4b.md)、[t50-wemm-4b.json](t50-wemm-4b.json)、[t50-wemm-4b.placeholder-audit.json](t50-wemm-4b.placeholder-audit.json)；[t54i-wemm-4b-video.md](t54i-wemm-4b-video.md)、[t54i-wemm-4b-video.json](t54i-wemm-4b-video.json)、[t54i-wemm-4b-video.compare.json](t54i-wemm-4b-video.compare.json) |

### 8.4 已产出的质量/性能记录摘要

- **original/fp16 文本与图像（T50）**（参考：官方 CPU FP32）：ready_cold_s=26.412；ready_warm_s=23.438；cold_peak_rss_bytes=10321552998；warm_peak_rss_bytes=2694001459；short_p50_ms=223.19；short_p95_ms=237.18；short_p99_ms=238.32；batch4_wall_ms=947.32；batch4_effective_vectors_per_s=4.22；ane_ioreg_matches=116；boundary32768_http_ms=574303.66。证据：[t50-wemm-4b.md](t50-wemm-4b.md)、[t50-wemm-4b.json](t50-wemm-4b.json)、[t50-wemm-4b.placeholder-audit.json](t50-wemm-4b.placeholder-audit.json)
- **original/fp16 视频（T54i）**（参考：官方 CPU FP32）：ready_cold_s=31.859；ready_warm_s=20.808；short_video_p50_ms=2452.3–5547.8；video_24frame_1832tok_ms=34136.5；cold_vision_ready_peak_rss_mb=8922.4；exit_code=0。证据：[t54i-wemm-4b-video.md](t54i-wemm-4b-video.md)、[t54i-wemm-4b-video.json](t54i-wemm-4b-video.json)、[t54i-wemm-4b-video.compare.json](t54i-wemm-4b-video.compare.json)

### 8.5 缺口与退回责任项

- W8A16、W8A8、W4A16 无 4B 记录；仅 BF16 safetensors original/fp16。
- 32768 只有边界接受、有限、L2，无官方余弦或 MRL；图像与视频主要 native 2560，仅代表用例全 MRL。
- 无 GGUF、MLX 等来源记录；原始 JPEG/WebP 非 4B 主门禁；视频长满载未测。

退回：文本 32768 质量与逐桶 MRL → #66 T50；视频其余用例 MRL 与长上下文 → #87 T54i；缺失量化档与来源 → 私有 ANE 档位实施项 #39、#41、#43 与 4B 接入项。

## 9. WeMM-Embedding-9B（无音频 VL 版）

- 模型/来源：tencent/WeMM-Embedding-9B（无音频 VL；T51 #67 未关闭；仅 T54j 离线准备；非 Omni-9B）
- 适用模态：text, image, video
- 不适用（audio）：T54j 静态确认无音频 VL 声明，离线前端锁定拒绝音频；未经真实服务验收，音频能力按配置不适用。
- 声明能力：输出 4096 维；MRL [64, 128, 256, 512, 1024, 2048, 4096]；上下文/桶：32768；配置声明固定 64-token 分块至 32768；未经真实服务验收。
- 总体结论：**not_accepted**（不是全系列通过）。

### 9.1 四个目标档位分列

| 目标档位 | 状态 | 实际档位 | 已证范围 | 缺口/说明 | 证据 |
| --- | --- | --- | --- | --- | --- |
| FP16（original/fp16 → 预期 ane-fp16+cpu-fp32） | not_evidenced | 未实测 | 无真实引擎进程、无官方参考向量、无 ANE 归属或性能记录；T54j 仅静态配置、AutoProcessor-only 预检与原生前端离线测试。 | T51 独立文本与图文验收缺失；T54j 真实视频服务与参考缺失，不能记为通过。 | [t54j-wemm-9b-video.md](t54j-wemm-9b-video.md)、[t54j-wemm-9b-video.processor-probe.txt](t54j-wemm-9b-video.processor-probe.txt)、[t54j-wemm-9b-video.offline-frontend.txt](t54j-wemm-9b-video.offline-frontend.txt)、[t54j-wemm-9b-video.offline-config-unit.txt](t54j-wemm-9b-video.offline-config-unit.txt)、[t54j-wemm-9b-video.offline-video-unit.txt](t54j-wemm-9b-video.offline-video-unit.txt) |
| W8A16 | not_evidenced | 未实测 | 未见任何 9B 无音频版 W8A16 记录。 | 不能记为通过。 | [t54j-wemm-9b-video.md](t54j-wemm-9b-video.md)、[t54j-wemm-9b-video.processor-probe.txt](t54j-wemm-9b-video.processor-probe.txt)、[t54j-wemm-9b-video.offline-frontend.txt](t54j-wemm-9b-video.offline-frontend.txt)、[t54j-wemm-9b-video.offline-config-unit.txt](t54j-wemm-9b-video.offline-config-unit.txt)、[t54j-wemm-9b-video.offline-video-unit.txt](t54j-wemm-9b-video.offline-video-unit.txt) |
| W8A8 | not_evidenced | 未实测 | 未见任何 9B 无音频版 W8A8 记录（同系列其他型号因校准不匹配被拒绝；本型号未实测）。 | 不能记为通过。 | [t54j-wemm-9b-video.md](t54j-wemm-9b-video.md)、[t54j-wemm-9b-video.processor-probe.txt](t54j-wemm-9b-video.processor-probe.txt)、[t54j-wemm-9b-video.offline-frontend.txt](t54j-wemm-9b-video.offline-frontend.txt)、[t54j-wemm-9b-video.offline-config-unit.txt](t54j-wemm-9b-video.offline-config-unit.txt)、[t54j-wemm-9b-video.offline-video-unit.txt](t54j-wemm-9b-video.offline-video-unit.txt) |
| W4A16 | not_evidenced | 未实测 | 未见任何 9B 无音频版 W4A16 记录。 | 不能记为通过。 | [t54j-wemm-9b-video.md](t54j-wemm-9b-video.md)、[t54j-wemm-9b-video.processor-probe.txt](t54j-wemm-9b-video.processor-probe.txt)、[t54j-wemm-9b-video.offline-frontend.txt](t54j-wemm-9b-video.offline-frontend.txt)、[t54j-wemm-9b-video.offline-config-unit.txt](t54j-wemm-9b-video.offline-config-unit.txt)、[t54j-wemm-9b-video.offline-video-unit.txt](t54j-wemm-9b-video.offline-video-unit.txt) |

### 9.2 适用模态、长度桶与 MRL

- **text — not_evidenced**：T51 #67 要求运行无音频 9B 文本和图文样本，目前无任何真实服务记录。T54j 仅离线配置与前端核对（配置驱动 H4096/32层、MRL 七档、Identity/Signature 单测）。  
  - 长度桶/边界：无实测；仅配置与处理器前端核对。  
  - MRL：无实测；声明 [64,128,256,512,1024,2048,4096] 与单测锁定。  
  - 缺口：独立签名、维度、设备、官方参考、真实 HTTP、性能、ANE 全缺；#67 开放。  
  - 证据：[t54j-wemm-9b-video.md](t54j-wemm-9b-video.md)、[t54j-wemm-9b-video.processor-probe.txt](t54j-wemm-9b-video.processor-probe.txt)、[t54j-wemm-9b-video.offline-frontend.txt](t54j-wemm-9b-video.offline-frontend.txt)、[t54j-wemm-9b-video.offline-config-unit.txt](t54j-wemm-9b-video.offline-config-unit.txt)、[t54j-wemm-9b-video.offline-video-unit.txt](t54j-wemm-9b-video.offline-video-unit.txt)
- **image — not_evidenced**：T51 #67 的无音频 9B 图文独立验收未执行。T54j 仅用官方 9B AutoProcessor 对 4 个图文夹具产出 token/manifest 预期，原生引擎实际仍待授权窗口。  
  - 长度桶/边界：官方处理器预检 4 例（70/177/102/88 tokens），非真实服务。  
  - MRL：无实测；仅处理器输入与配置声明。  
  - 缺口：图像与图文向量质量、视觉塔前向、设备、拒绝恢复均未测。  
  - 证据：[t54j-wemm-9b-video.md](t54j-wemm-9b-video.md)、[t54j-wemm-9b-video.processor-probe.txt](t54j-wemm-9b-video.processor-probe.txt)、[t54j-wemm-9b-video.offline-frontend.txt](t54j-wemm-9b-video.offline-frontend.txt)、[t54j-wemm-9b-video.offline-config-unit.txt](t54j-wemm-9b-video.offline-config-unit.txt)、[t54j-wemm-9b-video.offline-video-unit.txt](t54j-wemm-9b-video.offline-video-unit.txt)
- **audio — not_applicable**：不适用：T54j 配置与处理器规则锁定无音频、拒绝音频；非 Omni-9B。  
  - 长度桶/边界：不适用  
  - MRL：不适用  
  - 缺口：无需音频能力；不得与 Omni-9B 混淆。  
  - 证据：[t54j-wemm-9b-video.md](t54j-wemm-9b-video.md)、[t54j-wemm-9b-video.processor-probe.txt](t54j-wemm-9b-video.processor-probe.txt)、[t54j-wemm-9b-video.offline-frontend.txt](t54j-wemm-9b-video.offline-frontend.txt)、[t54j-wemm-9b-video.offline-config-unit.txt](t54j-wemm-9b-video.offline-config-unit.txt)、[t54j-wemm-9b-video.offline-video-unit.txt](t54j-wemm-9b-video.offline-video-unit.txt)
- **video — offline_only**：T54j PARTIAL 仅轻量离线准备：官方 AutoProcessor-only 探针 exit 0（8 视频用例加 768 cap、4 图文）；原生离线前端 63 checks/0 failures（上采样、帧序、时间戳、token 逐项一致）；配置与视频单测通过。未生成完整官方 CPU FP32 参考（约 36GB FP32 权重），未启动真实 ghost-ane-embed，无 MRL、拒绝、恢复、性能、ANE。  
  - 长度桶/边界：处理器采样 9 视频用例（prompt tokens 158–1832）与 768 cap；无真实向量。  
  - MRL：无真实输出，7 维 MRL 未验。  
  - 缺口：像素值对官方参考与视觉塔前向、MRoPE position_ids、最终向量与 MRL、真实拒绝恢复、延迟、内存、ANE 全部待补；#88 开放。  
  - 证据：[t54j-wemm-9b-video.md](t54j-wemm-9b-video.md)、[t54j-wemm-9b-video.processor-probe.txt](t54j-wemm-9b-video.processor-probe.txt)、[t54j-wemm-9b-video.offline-frontend.txt](t54j-wemm-9b-video.offline-frontend.txt)、[t54j-wemm-9b-video.offline-config-unit.txt](t54j-wemm-9b-video.offline-config-unit.txt)、[t54j-wemm-9b-video.offline-video-unit.txt](t54j-wemm-9b-video.offline-video-unit.txt)

### 9.3 来源、格式与适用性

| 来源 | 变体/格式 | 档位 | 模态 | 状态与备注 | 证据 |
| --- | --- | --- | --- | --- | --- |
| 官方 BF16 safetensors（tencent/WeMM-Embedding-9B） | 只读单文件 model.safetensors（约18.8GB，T54j 登记 SHA-256）；T54j 只加载 AutoProcessor 或前端，未加载权重 | original, fp16 | text, image, video | not_evidenced；仅有只读哈希、处理器、前端离线证据；真实服务零记录。未见 GGUF/MLX 来源。 | [t54j-wemm-9b-video.md](t54j-wemm-9b-video.md)、[t54j-wemm-9b-video.processor-probe.txt](t54j-wemm-9b-video.processor-probe.txt)、[t54j-wemm-9b-video.offline-frontend.txt](t54j-wemm-9b-video.offline-frontend.txt)、[t54j-wemm-9b-video.offline-config-unit.txt](t54j-wemm-9b-video.offline-config-unit.txt)、[t54j-wemm-9b-video.offline-video-unit.txt](t54j-wemm-9b-video.offline-video-unit.txt) |

### 9.4 已产出的质量/性能记录摘要

- 无真实性能记录；仅有离线处理器/前端/单测日志，不作为服务性能证据。证据：[t54j-wemm-9b-video.md](t54j-wemm-9b-video.md)、[t54j-wemm-9b-video.processor-probe.txt](t54j-wemm-9b-video.processor-probe.txt)、[t54j-wemm-9b-video.offline-frontend.txt](t54j-wemm-9b-video.offline-frontend.txt)、[t54j-wemm-9b-video.offline-config-unit.txt](t54j-wemm-9b-video.offline-config-unit.txt)、[t54j-wemm-9b-video.offline-video-unit.txt](t54j-wemm-9b-video.offline-video-unit.txt)

### 9.5 缺口与退回责任项

- 整款 WeMM-Embedding-9B 无任何真实服务验收通过记录；T51 (#67) 文本与图文独立验收未完成，T54j (#88) 视频仅离线前端与处理器准备。
- MRL 七档、维度 4096、max_tokens 32768、text/image/video 模态在真实服务中的质量、性能、内存、ANE 归属均无证据。
- 四个目标档位（含 FP16）均不能记通过；不能复用 WeMM-Embedding-Omni-9B 的文本或媒体结论。
- 没有官方 CPU BF16/FP32 参考向量；未验证独立签名、设备、音频拒绝与恢复；离线 processor-only 与单测不等于验收。

退回：无音频 9B 文本与图文独立验收 → #67 T51；无音频 9B 视频真实联验 → #88 T54j（需约 36GB FP32 参考与独占 ANE 窗口）；四档量化均未验证 → 对应档位实施项 #39、#41、#43 与 9B 接入项。

## 10. 开放工单及原因（#67 / #70 / #84 / #85 / #88）

审计时这些工单仍为 OPEN；#89 本身也不关闭它们。#89 不代替逐款实测。

| 工单 | 标题 | 模型 | 仍开放原因 | 仍缺证据 | 现有证据 |
| --- | --- | --- | --- | --- | --- |
| #67 T51 | WeMM 9B 独立验收 | wemm-embedding-9b | 缺真实服务文本与图文验收、独立签名/维度/设备、视觉结果和独立参考向量；T54j 仅离线预处理/前端准备，不能复用 Omni-9B 结论。 | 真实 CLI/HTTP 服务与冷/热缓存；官方 CPU 参考向量（文本/图文）；MRL、拒绝/恢复、性能/内存、ANE 归属；T54j 视频真实联验（另 #88） | [t54j-wemm-9b-video.md](t54j-wemm-9b-video.md)、[t54j-wemm-9b-video.processor-probe.txt](t54j-wemm-9b-video.processor-probe.txt)、[t54j-wemm-9b-video.offline-frontend.txt](t54j-wemm-9b-video.offline-frontend.txt)、[t54j-wemm-9b-video.offline-config-unit.txt](t54j-wemm-9b-video.offline-config-unit.txt)、[t54j-wemm-9b-video.offline-video-unit.txt](t54j-wemm-9b-video.offline-video-unit.txt) |
| #70 T52c | Omni 9B 媒体适配 | wemm-embedding-omni-9b | 离线配置/预处理与真实服务功能、几何、懒加载、拒绝恢复、ioreg 通过；但质量只对官方 CPU BF16 诊断参考 14/24 行≥0.999、10/24 行<0.999，all_pass=false、脚本 exit 1。最终 0.999 门禁须官方 CPU FP32 全模型参考复验。 | 完整官方 CPU FP32 全模型参考；最终 FP32 门禁下图像/音频/交错逐项质量与 MRL 复验；失败行回归（wide image 低维/4096、asymmetric、large-wide、audio tone/text/middle/boundary、interleave） | [t52c-omni-9b-media.md](t52c-omni-9b-media.md)、[t52c-omni-9b-media.json](t52c-omni-9b-media.json) |
| #84 T54f | Omni 5B 视频联验 | wemm-embedding-omni-5b | 仅离线候选：已修复 5B joint video-audio 预算/分组并完成 processor-only preflight、原生模板/token/MRoPE 对拍、单测；未运行完整官方 5B CPU FP32 参考，未启动真实 ghost-ane-embed，未采 MRL/拒绝/恢复/延迟/内存/ANE。 | 官方 5B FP32 参考（7纯视频+5联合）；真实服务与性能/内存/ANE/ioreg；同片有/无音轨单向量与预算门禁 | [t54f-omni-5b-video.md](t54f-omni-5b-video.md)、[t54f-omni-5b-video.preflight-geometry.json](t54f-omni-5b-video.preflight-geometry.json)、[t54f-omni-5b-video.offline-regression.txt](t54f-omni-5b-video.offline-regression.txt) |
| #85 T54g | Omni 9B 视频联验 | wemm-embedding-omni-9b | 仅离线候选：processor-only preflight、native ids/MRoPE/NFC 对拍、CPU 解码与规划单测通过；未生成约38GB官方 CPU FP32 参考，未启动真实服务或 ane_trace，无余弦/单向量/性能证据。 | 完整 9B 官方 FP32 参考（7纯视频+5联合）；真实服务、MRL 7维、拒绝/恢复；性能/内存/ANE | [t54g-omni-9b-video.md](t54g-omni-9b-video.md)、[t54g-omni-9b-video.preflight-geometry.json](t54g-omni-9b-video.preflight-geometry.json)、[t54g-omni-9b-video.offline-regression.txt](t54g-omni-9b-video.offline-regression.txt) |
| #88 T54j | WeMM 9B 无音频视频 | wemm-embedding-9b | 仅轻量离线准备：AutoProcessor-only 探针、原生前端 63 checks、配置/视频单测；未运行完整官方 CPU FP32 参考（约36GB FP32 权重），未启动真实服务，无 MRL/拒绝/恢复/性能/ANE。 | 官方 9B 无音频版 CPU FP32 参考（8视频+4图文）；真实服务与无音频拒绝/恢复；MRL 7维与 ANE/性能记录 | [t54j-wemm-9b-video.md](t54j-wemm-9b-video.md)、[t54j-wemm-9b-video.processor-probe.txt](t54j-wemm-9b-video.processor-probe.txt)、[t54j-wemm-9b-video.offline-frontend.txt](t54j-wemm-9b-video.offline-frontend.txt)、[t54j-wemm-9b-video.offline-config-unit.txt](t54j-wemm-9b-video.offline-config-unit.txt)、[t54j-wemm-9b-video.offline-video-unit.txt](t54j-wemm-9b-video.offline-video-unit.txt) |

## 11. 未通过与失败记录（保留，不隐藏）

- **T48-bf16-diagnostic**（wemm-embedding-omni-9b）：官方 CPU BF16 参考下 12 组中 11 PASS、1 FAIL：len_512_en=0.9988392227 <0.999；后续官方 CPU FP32 参考下该例=0.9991283121、6 个 native 4096 向量全部≥0.999。 **处置：**BF16 原始失败证据保留；规格最终按 FP32 参考判定文本主干通过。仅 6 个 native 4096 维对 FP32 实测，低维仅 BF16 参考。 证据：[t48-omni-9b-text.md](t48-omni-9b-text.md)、[t48-omni-9b-text.json](t48-omni-9b-text.json)、[t48-omni-9b-text.first-run-tokenizer-failure.md](t48-omni-9b-text.first-run-tokenizer-failure.md)
- **T52c-bf16-diagnostic**（wemm-embedding-omni-9b）：官方 CPU BF16 诊断参考下 24 行中 14 行≥0.999、10 行<0.999，最小 0.99703682；all_pass=false，run_acceptance 与独立复核 exit 1。 **处置：**不能记为通过；保留未通过结论；工单 #70 开放，待官方 CPU FP32 全模型参考与最终门禁复验。 证据：[t52c-omni-9b-media.md](t52c-omni-9b-media.md)、[t52c-omni-9b-media.json](t52c-omni-9b-media.json)
- **T54e-baseline-aac**（wemm-embedding-omni-3b）：修复前基线原 AAC 44.1k stereo joint va-chord-gradient-mp4-text=0.99882220 <0.999，all_passed=false/exit 1；PCM 定位对照 0.99927232 PASS。 **处置：**基线失败记录保留；stereo 视频音轨修复已合入 #167，候选最终真实复验原 AAC joint=0.99922174、整组 7纯+5联合+18MRL 全 PASS，独立复核 exit 0。 证据：[t54e-omni-3b-video.md](t54e-omni-3b-video.md)、[t54e-omni-3b-video.candidate.json](t54e-omni-3b-video.candidate.json)、[t54e-omni-3b-video.candidate.compare.json](t54e-omni-3b-video.candidate.compare.json)
- **T52a-raw-jpg**（wemm-embedding-omni-3b）：原始 JPEG wide_landscape_640x240.jpg 对官方 CPU FP32 六个 MRL 维余弦 0.99699361–0.99882619，均<0.999；同帧 Pillow 无损 PNG 六维 0.99985426–0.99995808 PASS。 **处置：**原始 JPEG 失败保留；归因为 ImageIO 与 Pillow libjpeg 色度上采样/IDCT 差异；主门禁改用 PNG，但不得把 JPEG 格式记为通过。 证据：[t52a-omni-3b-media.md](t52a-omni-3b-media.md)、[t52a-omni-3b-media.json](t52a-omni-3b-media.json)
- **T52b-raw-jpg**（wemm-embedding-omni-5b）：原始 JPEG wide_landscape_640x240.jpg 余弦 0.99639549 <0.999；同帧无损 PNG 六维 0.99979474–0.99991235 PASS；原始 WebP 通过。 **处置：**原始 JPEG 失败保留；主门禁用 PNG，不得把原始 JPEG 记为通过。 证据：[t52b-omni-5b-media.md](t52b-omni-5b-media.md)、[t52b-omni-5b-media.json](t52b-omni-5b-media.json)
- **T52c-raw-jpg-webp**（wemm-embedding-omni-9b）：BF16 诊断补充原始夹具：raw-jpg-wide-text-appended 0.99839474 <0.999；raw-webp-asymmetric-explicit-middle 0.99828818 <0.999；raw-webp-portrait 0.99951734 PASS。 **处置：**补充失败原样保留；非最终 FP32 门禁但显示原始编码器路径差异。 证据：[t52c-omni-9b-media.md](t52c-omni-9b-media.md)、[t52c-omni-9b-media.json](t52c-omni-9b-media.json)
- **T31a-w4-official-diagnostic**（embeddinggemma-2）：W4A16 对未量化官方 PyTorch 参考诊断为最低 0.909289，对同源 CPU FP32 反量化参考最小 0.999984291969。 **处置：**共同口径 W4A16 门限为同源反量化≥0.995，因此通过共同门禁；但对官方未量化原模型不保真这一量化损失记录必须保留，不能宣称对官方原模型高保真。 证据：[t31a-coreml-w4a16.md](t31a-coreml-w4a16.md)、[t31a-coreml-w4a16.json](t31a-coreml-w4a16.json)
- **T53b3-wemm-2bit-diagnostic**（wemm-embedding-omni-0.9b）：WeMM MLX affine uniform-2bit-g64 为 diagnostic-only，decoder/layout 验证但被正式 FP16 精度门禁排除；官方高精参考最低余弦记录含低值（如0.589）属于已量化源自身偏差。 **处置：**不计为正式通过；WeMM 0.9B MLX formal 为 3/4/5/6/8-bit+mixed 等 12 源。 证据：[t53b3-mlx-cross-backend-fidelity.md](t53b3-mlx-cross-backend-fidelity.md)、[t53b3-mlx-cross-backend-fidelity.json](t53b3-mlx-cross-backend-fidelity.json)
- **T44a-q4k-vs-official**（wemm-embedding-omni-0.9b）：GGUF Q4_K_M 视觉 mmproj 对官方高精基线 0.991–0.994，低于0.999；对同源 CPU FP32 反量化参考通过≥0.995。 **处置：**按已量化源共同口径对同源反量化通过；对官方高精偏差作为源量化损失记录保留。 证据：[t44a-wemm-gguf-vision.md](t44a-wemm-gguf-vision.md)、[t44a-wemm-gguf-vision.json](t44a-wemm-gguf-vision.json)
- **T54f-T54g-T54j-partial**（wemm-embedding-omni-5b / wemm-embedding-omni-9b / wemm-embedding-9b）：三份视频报告明确 PARTIAL/partial；无真实服务、无官方参考向量、无性能/ANE数据。 **处置：**不构成验收通过；对应 #84/#85/#88 保持 OPEN。 证据：[t54f-omni-5b-video.md](t54f-omni-5b-video.md)、[t54f-omni-5b-video.preflight-geometry.json](t54f-omni-5b-video.preflight-geometry.json)、[t54f-omni-5b-video.offline-regression.txt](t54f-omni-5b-video.offline-regression.txt)；[t54g-omni-9b-video.md](t54g-omni-9b-video.md)、[t54g-omni-9b-video.preflight-geometry.json](t54g-omni-9b-video.preflight-geometry.json)、[t54g-omni-9b-video.offline-regression.txt](t54g-omni-9b-video.offline-regression.txt)；[t54j-wemm-9b-video.md](t54j-wemm-9b-video.md)、[t54j-wemm-9b-video.processor-probe.txt](t54j-wemm-9b-video.processor-probe.txt)、[t54j-wemm-9b-video.offline-frontend.txt](t54j-wemm-9b-video.offline-frontend.txt)、[t54j-wemm-9b-video.offline-config-unit.txt](t54j-wemm-9b-video.offline-config-unit.txt)、[t54j-wemm-9b-video.offline-video-unit.txt](t54j-wemm-9b-video.offline-video-unit.txt)

### 历史上已定位/修复或已说明的失败（原记录仍保留）

- **T48-first-run-tokenizer**：首轮 9B tokenizer 误用旧换行剥离，tokens 少2、余弦 0.976–0.990；已修 normalizer 并回归/逐 token 对拍，失败原样保留于 first-run-tokenizer-failure 文档。 证据：[t48-omni-9b-text.md](t48-omni-9b-text.md)、[t48-omni-9b-text.json](t48-omni-9b-text.json)、[t48-omni-9b-text.first-run-tokenizer-failure.md](t48-omni-9b-text.first-run-tokenizer-failure.md)
- **T52b-baseline-harness-bug**：首轮验收脚本把显式占位符写成字面 <image>/<audio> 导致错位，非引擎缺陷；修正后主门禁全通过，旧失败记录保留。 证据：[t52b-omni-5b-media.md](t52b-omni-5b-media.md)、[t52b-omni-5b-media.json](t52b-omni-5b-media.json)
- **T53a-candidate-provenance**：GGUF 跨后端真实证据采自原候选二进制 614e290…（基线92a0740+修复），非主线最终二进制；主线性等价性见 mainline-applicability，如发布要求最终哈希需独占AN窗口重采。 证据：[t53a-gguf-cross-backend-fidelity.md](t53a-gguf-cross-backend-fidelity.md)、[t53a-gguf-cross-backend-fidelity.mainline-applicability.md](t53a-gguf-cross-backend-fidelity.mainline-applicability.md)

## 12. 未覆盖组合与退回责任项汇总

| 未覆盖/未通过组合 | 涉及模型 | 退回责任工单 |
| --- | --- | --- |
| Gemma 低精度 W8A16/W8A8/W4A16 仅官方 safetensors 文本 64-token 短桶 + MRL 四维；更长桶与媒体缺失 | embeddinggemma-2 | #38 T29a、#40 T30a、#42 T31a、#75 T53c |
| Gemma 13 桶仅 fp16 native 768 全测；逐桶×全 MRL 与各媒体未覆盖的长桶/组合 | embeddinggemma-2 | #8 T07、#46 T34、#49 T37、#50 T38、#60 T45a、#61 T45b、#80 T54c1、#81 T54c2 |
| WeMM Omni 0.9B 三档量化仅原始 BF16 文本短桶+五维；长序列与媒体对官方质量未验 | wemm-embedding-omni-0.9b | #39 T29b、#41 T30b、#43 T31b、#76 T53d |
| WeMM Omni 0.9B GGUF/MLX 只 original/fp16；MLX 仅文本、2bit仅诊断；媒体 MRL 抽样 | wemm-embedding-omni-0.9b | #53 T40、#54 T41、#55 T42、#56 T43a、#57 T43b、#36 T27、#72 T53b1、#73 T53b2、#71 T53a |
| Omni 3B/5B/9B、WeMM 2B/4B/9B：W8A16/W8A8/W4A16 无通过记录；其中3B/4B/5B/9B Omni的W8A8因校准布局不匹配明确拒绝 | wemm-embedding-omni-3b, wemm-embedding-omni-5b, wemm-embedding-omni-9b, wemm-embedding-2b, wemm-embedding-4b, wemm-embedding-9b | #39 T29b、#41 T30b、#43 T31b、各型号接入/验收项 #62/#63/#64/#65/#66/#67 |
| 仅 WeMM Omni 0.9B 有 GGUF/MLX 派生源记录；其余六款 WeMM 仅官方 BF16 safetensors original/fp16 | wemm-embedding-omni-3b, wemm-embedding-omni-5b, wemm-embedding-omni-9b, wemm-embedding-2b, wemm-embedding-4b, wemm-embedding-9b | 对应来源导入项 #17–#27 / #53b1–#53b3 及型号接入项 |
| Omni 3B/5B: 32768仅边界接受/范数，无官方余弦或全MRL；长桶仅native；原始 JPEG 大图未过0.999 | wemm-embedding-omni-3b, wemm-embedding-omni-5b | #62 T46、#68 T52a、#63 T47、#69 T52b |
| Omni 9B 媒体最终FP32门禁未完成(10/24行BF16诊断<0.999)；文本低维缺FP32复测 | wemm-embedding-omni-9b | #70 T52c、#64 T48 |
| Omni 5B视频仅离线；Omni 9B视频仅离线；WeMM 9B(无音频)文本/图文/视频全无真实验收 | wemm-embedding-omni-5b, wemm-embedding-omni-9b, wemm-embedding-9b | #84 T54f、#85 T54g、#67 T51、#88 T54j |
| WeMM 2B/4B：32768 只有边界接受/有限/范数，无官方余弦或 MRL；图像/视频只抽测首用例子集 MRL；长桶未全媒体覆盖 | wemm-embedding-2b, wemm-embedding-4b | #65 T49、#66 T50、#86 T54h、#87 T54i |
| T53a GGUF跨后端真实证据为原候选二进制而非最终主线；发布若要求最终哈希需重采 | embeddinggemma-2, wemm-embedding-omni-0.9b | #71 T53a |

## 13. 核验、边界与复现

- 证据索引：共 68 组、109 个文件，审计时静态存在性检查缺失 0、坏引用 0。详见 JSON 的 evidence_index 与 verification。
- 模型分列：8 款；每款档位行数 [4, 4, 4, 4, 4, 4, 4, 4]，模态行数 [4, 4, 4, 4, 4, 4, 4, 4]；两款 9B 分别以 wemm-embedding-omni-9b / wemm-embedding-9b 独立标识。
- 审计仅做静态文档/JSON/小脚本核验；没有启动任何引擎、ane_trace、权重加载或 >10GB 作业，没有补开发。
- 审计不替代逐款实测；若修复工单或最终二进制更新，需按各自工单原口径重新采证后再更新本汇总。
- 复现核验建议：以 JSON 的 evidence_index 为清单逐个检查文件存在；对 Markdown 相对链接和各条 guarded 结论回看原始 ticket 证据。

