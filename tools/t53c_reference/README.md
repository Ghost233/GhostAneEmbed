# T53c Core ML 自动选档联验：参考与重放

本单不需要新增 Python 参考实现：复用两份只读外部参考与既有实测回放记录，所有运行时通过原生 `ghost-ane-embed` CLI/HTTP 验证，运行时零 Python/ffmpeg 依赖。

## 只读输入

- 官方 EmbeddingGemma 2 safetensors 目录：`/Volumes/外挂/cache/gemma-official/google-embeddinggemma-2`（源目录只读；黑盒前后核对文件清单/大小/mtime 不变）
- 官方 PyTorch FP32 参考：`tools/gemma_embedding_reference/references/google-embeddinggemma-2/{cases.json,mrl_cases.json}`
- W4A16 同源 CPU FP32 反量化参考：`tools/t31a_reference/references/w4a16-cpu-fp32-dequantized/cases.json`（外部 PyTorch/numpy 生成，含 768 与 MRL 128/256/512/768）
- 预构建 Core ML 目录（prebuilt honest-range 检查）：`/Volumes/外挂/cache/gemma-coreml/junmo-k-embeddinggemma-2-ane`
- 可重放记录 fixture：`docs/evidence/t53c-records/`（实测回放与明确标注的合成拒绝探针，说明见该目录 README）

## 独立隔离环境

```bash
export HOME=/tmp/ghostane-t53c-home
export CFFIXED_USER_HOME=/tmp/ghostane-t53c-home
export TMPDIR=/tmp/ghostane-t53c-tmp
CACHE=/Volumes/外挂/cache/ghostane-t53c-cache/evidence
```

独立缓存中已克隆既有同源编译产物以便显式/auto-fp16 热命中；`auto` + 真实低精度档位（w8a16/w8a8/w4a16）的新缓存键会首次冷准备并在同一黑盒套件内复跑热命中。

## 纯 C++ 单测（无 ANE 进程）

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DGHOSTANE_GEMMA_COREML_DIR=/Volumes/外挂/cache/gemma-coreml/junmo-k-embeddinggemma-2-ane \
  -DGHOSTANE_GEMMA_SAFETENSORS_DIR=/Volumes/外挂/cache/gemma-official/google-embeddinggemma-2 \
  -DGHOSTANE_T53C_PREBUILT_COREML_DIR=/Volumes/外挂/cache/gemma-coreml/junmo-k-embeddinggemma-2-ane \
  -DGHOSTANE_T53C_TEST_CACHE_DIR=/Volumes/外挂/cache/ghostane-t53c-cache/evidence
cmake --build build --target ane_quant_coreml_auto_tests ane_quant_auto_tests ane_quant_tests -j18
./build/ane_quant_coreml_auto_tests
./build/ane_quant_auto_tests
./build/ane_quant_tests
```

## 真实进程黑盒（需独占 ANE 窗口）

```bash
./build/ane_quant_coreml_auto_blackbox_tests \
  ./build/ghost-ane-embed \
  /Volumes/外挂/cache/gemma-official/google-embeddinggemma-2 \
  tools/gemma_embedding_reference/references/google-embeddinggemma-2 \
  tools/t31a_reference/references/w4a16-cpu-fp32-dequantized \
  /Volumes/外挂/cache/gemma-coreml/junmo-k-embeddinggemma-2-ane \
  /Volumes/外挂/cache/ghostane-t53c-cache/evidence
```

黑盒逐案输入/预期/实际见 `docs/evidence/t53c-coreml-auto-quant.md` 与原始输出 `docs/evidence/t53c-coreml-auto-quant.blackbox-tests.txt`。
