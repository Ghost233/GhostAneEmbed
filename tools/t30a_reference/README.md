# T30a Core ML · W8A8 外部校准与验收工具

本目录脚本只在外部参考/验收环境运行；原生引擎 ghost-ane-embed 运行时严格零 Python 依赖。

## 文件

- calibrate_w8a8.py：官方只读 EmbeddingGemma 2（PyTorch FP32，参考 venv）对固定 57 条 raw-text 校准 corpus 做 FP32 forward，逐输入通道记录所有 weight-int8 linear 输入的 max-abs，生成 src/gemma_w8a8_calibration.h（fp16 symmetric int8 有效 scale）与 reference_calibration.json（校准审计记录；模型 SHA-256 校验）。
- collect_evidence.py：以真实 ghost-ane-embed CLI/HTTP 为入口采集 W8A8 正例、拒绝/恢复、官方参考向量、MRL、体积、准备分项、延迟/批量/内存、IOKit ANE 归属与同源 fp16/w8a16 对照；输出 docs/evidence/t30a-coreml-w8a8.{md,json,responses.json} 及 help/pack-only/service/ioreg 原始文件。
- reference_calibration.json：最终校准来源、corpus SHA-256、参考环境、逐 tensor max-abs 与 fp16 scale bits SHA-256（最终 margin default=1.0 / pooled=1.25）。

## 最终校准与 ANE 兼容分解

- 最终校准口径：官方 PyTorch FP32 forward over BF16 checkpoint weights；raw text token ids [bos]+tokenize(text)+[eos]，无 padding（native 64-token bucket padding 行为零且被 mask）。scale = fp16_up(max_abs * margin / 127)，default margin=1.0，pooled margin=1.25。首次 margin=1.25/pooled=2.0 实机最小余弦 0.993678 未过，收紧到 1.0/1.25 后实机最小 0.996606。
- 激活范围：全部 241 个 int8 权重 linear 输入（每层 q,k,v 共享 h；o；gate,up 共享 h2；down；PLE model projection 共享 x0；PLE gate；PLE projection；最终 embedding projection）。att 按 o_proj 输入宽度 1024（sliding）/2048（full 层 5/11/17/23）。attention QK^T/softmax*V、norm、elementwise、残差与最终 L2 保持 fp16/fp32。
- 实机 ANE 支持边界（实测）：完整图上 vector per-channel scale 的 quantize/dequantize 使 Core ML 整图回落到 CPU；scalar per-tensor 激活 quantize/dequantize 则被 ANE 接管（neural_engine ops=4906 weight=1.000000）。因此最终实现用 ANE 友好的标量算子精确还原逐通道 int8 格点：
  - 每输入通道校准有效 scale sc_j（fp16）。
  - s0 = fp16(sqrt(min_j sc_j * max_j sc_j))（每 tensor 一个标量，实测 s0∈[0.001887,0.7832]）。
  - fp16 逐通道 pre-mul p_j = fp16(s0 / sc_j)（≤34.82）→ 原生标量 quantize(output_dtype=int8, scale=s0, zero_point=0) → 标量 dequantize(scale=s0) → fp16 逐通道 post-mul r_j = fp16(sc_j / s0)（∈[0.02872,34.80]）。round(x*p_j/s0) == round(x/sc_j)，非零量化级/乘积均为 fp16 normal；权重保持不变。
  - 图规模：146 对 scalar quantize/dequantize + 146 pre-mul + 146 post-mul（额外 584 个 ANE ops；总神经引擎 ops 4906 = 原 4322 + 584）；不要使用 vector scale 版本（已在 docs/evidence 记录失败与根因）。
- 权重：218 个官方 BF16 线性/投影源张量（136,708,096 元素）按输出通道对称 int8（fp16 scale=max_abs/127，zero_point=0，round-to-nearest-even，[-127,127]），241 个 constexpr_affine_dequantize MIL 算子（同 T29a 解码）。
- 报告：/props、/v1/models、/v1/embeddings、conversion_report.json 分开报告 weight_precision=int8-per-output-channel-affine、activation_precision=int8-per-input-channel-affine、weight_quantization=constexpr_affine_dequantize-int8-symmetric-per-output-channel、activation_quantization=quantize-dequantize-int8-symmetric-per-input-channel、effective_profile=w8a8；附加 activation_scope、activation_calibration、activation_scale_decomposition。缓存键/签名与 original/fp16/w8a16/auto 隔离。

## 复现

1) 重新生成最终校准表（仅外部参考环境）

    /Volumes/外挂/cache/gemma-ref-venv/bin/python tools/t30a_reference/calibrate_w8a8.py --model-dir /Volumes/外挂/cache/gemma-official/google-embeddinggemma-2 --header-out src/gemma_w8a8_calibration.h --json-out tools/t30a_reference/reference_calibration.json

2) 构建原生目标

    cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo
    cmake --build build --target ghost-ane-embed coreml_w8a8_tests ane_quant_tests -j8

3) 真实引擎采集（先独占 ANE 窗口；新 cache 根）

    HOME=/tmp/ghostane-t30a-home CFFIXED_USER_HOME=/tmp/ghostane-t30a-home TMPDIR=/tmp/ghostane-t30a-tmp \
      /Volumes/外挂/cache/gemma-ref-venv/bin/python tools/t30a_reference/collect_evidence.py \
      --exe ./build/ghost-ane-embed \
      --model-dir /Volumes/外挂/cache/gemma-official/google-embeddinggemma-2 \
      --reference-dir tools/gemma_embedding_reference/references/google-embeddinggemma-2 \
      --cache-root /Volumes/外挂/cache/ghostane-t30a-cache/evidence-run-final \
      --incompatible-package /Volumes/外挂/cache/gemma-coreml/junmo-k-embeddinggemma-2-ane \
      --wemm-dir /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official \
      --already-quantized-source /Volumes/外挂/cache/gemma-gguf/embeddinggemma-2-Q8_0.gguf \
      --out-dir docs/evidence --prefix t30a-coreml-w8a8 --rounds 10 --batch-size 8 --batch-repeats 5

采集器只按自己启动的精确子进程 PID 终止进程；不按进程名宽泛清理。最终 tight-margin 证据说明：fix-probe-tight 的 warm pack-only 命中与 collector 子目录冷编译服务（conversion≈1474ms/compile≈395ms/load≈11424ms）分别记录在证据 JSON 的 warm_pack_only_reuse 与 observed_cold_service_preparation；fp16/w8a16 对照来自前一轮未改动的同源缓存/模型。
