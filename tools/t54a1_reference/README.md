# T54a1 交错输入顺序与离线限制参考 / 采集工具

本目录只服务外部验收与可复现证据，不参与引擎运行时；`ghost-ane-embed` 与其原生测试零 Python/ffmpeg 子进程依赖，不访问网络下载媒体。

## 外部官方参考

- `generate_reference.py`：使用只读官方 `google/embeddinggemma-2` @ `f9972ac22e696a105c482202646979e33e4b5a1e`，在 CPU 上以 FP32 运行官方 AutoProcessor + AutoModel，生成与既有 text-before-media 参考同文本、同媒体的 media-before-text 换序参考：
  - `image-before-text`：`<|image|> a yellow circle and a blue rectangle`，对应既有 `vision_cases.json` 的 `image-text-png-circle`。
  - `audio-before-text`：`<|audio|> a steady pure tone of one kilohertz`，对应既有 `audio_cases.json` 的 `audio-tone1k-text`。
- 生成命令（外部验收 venv + torchvision overlay；引擎运行不调用）：

```bash
PYTHONPATH=<torchvision-overlay> <gemma-ref-venv>/bin/python -B tools/t54a1_reference/generate_reference.py \
  --model-dir <read-only-official-safetensors-dir> \
  --processor-dir <read-only-processor-config-overlay> \
  --out-dir tools/t54a1_reference/references/google-embeddinggemma-2
```

- 输出：`references/google-embeddinggemma-2/order_cases.json`（2 条换序官方 768 维向量、prompt、token_count、fixture SHA-256、与对应既有参考的余弦）与 `order_manifest.json`。
- WeMM 复用既有 `tools/wemm_interleave_reference/references/WeMM-Embedding-Omni-0.9B-interleave` 官方参考（含图音互换、仅换图、仅换音、双图、双音、纯文本）。

## 真实进程黑盒与证据采集

`tests/interleaved_order_offline_limits_blackbox_tests.cpp` 只通过公开 CLI/HTTP 驱动真实 `ghost-ane-embed` 进程：Gemma 模式在私有临时目录以硬链接/复制组合视觉与音频只读源并私下克隆暖缓存；WeMM 模式私下克隆 prepared 缓存。两种模式均记录逐项 `input/expected/actual/pass`，写入 `GHOSTANE_T54A1_REPORT_JSON`；服务日志写入 `GHOSTANE_T54A1_SERVICE_LOG`。只有真实 ANE 独占窗口内才运行该二进制。

`collect_evidence.py` 仅用标准库顺序调用两种模式、保存黑盒 stdout 与合并报告；不参与引擎运行：

```bash
./collect_evidence.py --test-binary <build>/interleaved_order_offline_limits_blackbox_tests \
  --engine <build>/ghost-ane-embed --work-root <private-cache-volume-work-dir> \
  --gemma-vision-model-dir <read-only-vision-source> --gemma-audio-model-dir <read-only-audio-source> \
  --gemma-warm-cache <read-only-warm-text-vision-cache> --gemma-audio-cache <read-only-warm-audio-cache> \
  --wemm-model-dir <read-only-official-wemm> --wemm-warm-cache <read-only-warm-wemm-cache> \
  --capture-ioreg \
  --out-dir docs/evidence --prefix t54a1-interleaved-order-offline-limits
```

`--capture-ioreg` 仅由外部采集脚本在真实服务存活期间采样 `ioreg -l -w0 -r -c H1xANELoadBalancer`（按测试二进制精确子 PID 过滤）与静态 `H11ANEIn`；不参与引擎进程。
