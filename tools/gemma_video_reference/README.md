# Gemma 视频参考与 T37 可复现证据

本目录保存 T37「Gemma 视频」的外部官方参考、只读本地视频夹具、参考向量与证据采集脚本。
运行时 `ghost-ane-embed` 为原生 C++20 / Objective-C++ 程序，对 Python 与外部 ffmpeg 均零依赖；
Python 仅用于外部官方参考采集与独立证据脚本。

## 官方参考口径

- 模型：`google/embeddinggemma-2` @ `f9972ac22e696a105c482202646979e33e4b5a1e`（Apache-2.0）。
- 外部官方输入：`generate_reference.py` 逐项校验 `model.safetensors`、`tokenizer.json`、`config.json`、
  `tokenizer_config.json`、`modules.json`、`1_Pooling/config.json`、`2_Normalize/config.json`、
  `preprocessor_config.json`、`processor_config.json` 的字节数与 SHA-256；模型目录只读。
- 外部验收 venv（仅参考采集）：`torch==2.14.1`、`transformers==5.22.2`、`tokenizers==0.23.3`、`Pillow==13.0.0`、
  `av`（PyAV）；`Gemma4ImageProcessor` 需要 `torchvision==0.29.2` overlay。本机示例：
  `PYTHONPATH=/Volumes/外挂/cache/ghostane-t34-pydeps /Volumes/外挂/cache/gemma-ref-venv/bin/python ...`。
  该 overlay 仅含 torchvision 符号链接，避免覆盖 gemma venv 自身 transformers。模型路径只通过参数传入，不写入仓库默认值。
- 官方视频规则（`processor_config.json` → `video_processor`）：`fps=1`、`max_frames=32`、
  `overflow_strategy="uniform"`、`max_soft_tokens=140`、`add_timestamps=false`、`patch_size=16`、
  `pooling_kernel_size=3`。脚本加载后再次断言 `EmbeddingGemma2VideoProcessor` 的实际属性与上述 7 项完全一致。
- 解码与元数据：PyAV `container.decode(video=0)` → `frame.to_ndarray(format="rgb24")`，与官方
  `transformers.video_utils.read_video_pyav` 路径相同；`total_num_frames=stream.frames`、
  `fps=float(stream.average_rate)`、`duration=total_num_frames/fps`。脚本校验解码帧数等于 `stream.frames`。
- 采样：`step=source_fps/target_fps`、`num_sampled=max(1,int(duration*target_fps))`、
  `indices[i]=min(total_frames-1,int(i*step))`；若长度超过 `max_frames=32`，按
  `np.linspace(0,len(indices)-1,32,dtype=int)` 均匀重采。脚本用独立的整数公式复核官方 `sample_frames` 输出，并要求逐元素相等。
- 预处理与序列：官方 `AutoProcessor`（`EmbeddingGemma2Processor` + `EmbeddingGemma2VideoProcessor`）按帧做
  `get_aspect_ratio_preserving_size` bicubic 等比缩放到 48px 倍数、最多 `9*140=1260` patches；/255、16×16 patch、
  `PAD_TO_MAX_PATCHES` 到 1260、位置坐标 XY 网格；`max_soft_tokens=140`；每帧真实 soft token 数为 `valid_patches/9`（随宽高比变化）。
  文本中的单个 `<|video|>` 被替换为按帧串联的 `[<|image> + n×<|video|> + <image|>]`；无文本时官方自动构造裸 `<|video|>` 提示；
  文本缺少占位符时本服务的 HTTP 层在文本后追加 ` <|video|>`（参考脚本采用同一 canonical 提示）。帧 token id 为 258884，
  BOI=255999，EOI=258882。
- 参考计算：`AutoModel.from_pretrained(..., dtype=torch.float32)` CPU FP32（`eval()`、`torch.no_grad()`），
  `last_hidden_state[0][attention_mask].mean(dim=0)` 池化；对 d ∈ {128,256,512,768} 取前 d 维后重新 L2 归一化。
  每条用例保存最终 `token_ids`、`token_count`、`frame_indices`、`sampled_frames`、`soft_tokens_per_frame`、`valid_patches_per_frame`、
  `patch_grid` 与四个 MRL 向量。
- 门限：兼容包为 FP16 ML Program（vision_140 + 文本桶），按共同口径相对官方 FP32 参考余弦 ≥ `0.999`。
  合成夹具跨解码器（PyAV/swscale vs AVFoundation/VideoToolbox）存在少量 RGB 舍入差；夹具采用 H.264 High 4:4:4 或 ProRes 4444，
  不使用 4:2:0 色度子采样；服务仍完全使用 AVFoundation 原生解码。

## 文件与夹具来源

- `videos/`：只读本地夹具（用于真实服务与官方参考；运行时绝不调用 ffmpeg）。
  - `video_motion_short_160x96.mov`：ProRes 4444，160×96，30 fps，2.4 s（72 帧）→ 官方采样 [0,30]（2 帧），每帧 135 soft tokens，276 行。
  - `video_motion_medium_320x180.mp4`：H.264 High 4:4:4，320×180，30 fps，4.2 s（126 帧）→ [0,30,60,90]（4 帧），120 soft tokens/帧；配长文本后 521 行（embed_768）。
  - `video_motion_8f_64x64.mp4`：H.264 High 4:4:4，64×64，5 fps，8.2 s（41 帧）→ 8 帧 [0,5,…,35]，121 soft tokens/帧，986 行（embed_1024）。
  - `video_motion_10f_64x64.mp4`：同编码，10.2 s（51 帧）→ 10 帧，1232 行（embed_1280）。
  - `video_motion_11f_64x64.mp4`：同编码，11.2 s（56 帧）→ 11 帧，1355 行（winp1536_b512）。
  - `video_motion_15f_64x64.mp4`：同编码，15.2 s（76 帧）→ 15 帧，1847 行（winp2048_b512）。
  - `video_motion_long_64x64.mp4`：同编码，33.0 s（165 帧），5 fps → 1 fps 初采 33 帧 [0,5,…,160]，uniform 溢出为 32 帧 [0,5,…,150,160]（跳过 155）；3938 行（winl4096_b512）。
  生成仅用于制作夹具（外部工具，不在运行时或测试中调用）：

      # MOV ProRes 4444
      ffmpeg -y -f lavfi -i "testsrc2=size=160x96:rate=30:duration=2.4" -pix_fmt yuva444p10le -c:v prores_ks -profile:v 4 -vendor apl0 -movflags +faststart video_motion_short_160x96.mov
      # MP4 H.264 High 4:4:4（多组尺寸/时长/帧率）
      ffmpeg -y -f lavfi -i "testsrc2=size=<W>x<H>:rate=<FPS>:duration=<D>" -pix_fmt yuv444p -c:v libx264 -preset veryfast -qp 0 -profile:v high444 -movflags +faststart video_motion_<name>.mp4

- `generate_reference.py`：校验官方输入并用官方 AutoProcessor+AutoModel 采集 8 条用例（短/中/长、桶边界、视频+文本、显式占位符）与 128/256/512/768 MRL 向量，输出 `references/google-embeddinggemma-2/video_cases.json` 与 `video_manifest.json`。
- `collect_evidence.py`：仅标准库驱动真实 `ghost-ane-embed` 进程，采集冷缓存启动/首次视频请求/懒加载日志/ANE 运行观测、8 条官方参考余弦、桶选择日志、MRL、MOV data URI 等价、拒绝与恢复、同进程热延迟、峰值 RSS、热缓存重启与缺失视觉资源 501，输出 `docs/evidence/t37-gemma-video.{md,json}` 及 `.service-*.log`、`.ane-ioreg-*.txt`。
- `references/google-embeddinggemma-2/`：官方参考向量与清单（输入/夹具哈希、采样索引与参考耗时）。

## 重生成官方参考（外部验收环境）

PYTHONPATH=/path/to/torchvision-overlay /path/to/gemma-ref-venv/bin/python -B \
  tools/gemma_video_reference/generate_reference.py \
    --model-dir /path/to/read-only-google-embeddinggemma-2-with-processor-configs \
    --videos-dir tools/gemma_video_reference/videos \
    --out-dir tools/gemma_video_reference/references/google-embeddinggemma-2

预期 exit 0（8 cases）；本次实际 exit 0（8 cases，video_cases.json SHA-256 650097392a45a432411b3c54c9d86a4f506aa3784b1f6929eb4bbdf6c0a03ac1）。

## 重新采集真实服务证据

先按仓库根 README 构建 `build/ghost-ane-embed`。`--model-dir` 指向含 `EmbeddingGemma2Text.mlpackage`、`EmbeddingGemma2Vision.mlpackage`、`embeddings.bf16`、`tokenizer.json`、`position_embeddings.f16` 的只读兼容包目录（本机 `/Volumes/外挂/cache/gemma-coreml/junmo-k-embeddinggemma-2-ane`）；`--cold-cache-dir` 使用全新可写缓存目录以采集 cold miss/compile，`--work-dir`、`--home-dir` 使用仓库外可写路径。

HOME=/tmp/ghostane-t37-home CFFIXED_USER_HOME=/tmp/ghostane-t37-home TMPDIR=/tmp/ghostane-t37-home/tmp \
python3 -B tools/gemma_video_reference/collect_evidence.py \
  --binary build/ghost-ane-embed \
  --model-dir /path/to/junmo-k-embeddinggemma-2-ane \
  --reference-dir tools/gemma_video_reference/references/google-embeddinggemma-2 \
  --videos-dir tools/gemma_video_reference/videos \
  --work-dir /path/to/outside/ghostane-t37-work --home-dir /tmp/ghostane-t37-home \
  --cold-cache-dir /path/to/outside/ghostane-t37-cold-cache --out-dir docs/evidence --prefix t37-gemma-video \
  --baseline <commit>

预期 exit 0 且 summary.all_passed=true。本次实际 exit 0（61/61 checks，8 用例最小余弦 0.999286009958753；峰值 RSS 1480.62 MiB；证据见 docs/evidence/t37-gemma-video.md）。采集脚本不写只读模型目录；服务子进程按 SIGTERM 精确回收。

## CTest 自动复核（无 Python 运行时依赖）

cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo -DGHOSTANE_GEMMA_COREML_DIR=/path/to/junmo-k-embeddinggemma-2-ane
cmake --build build -j
ctest --test-dir build --output-on-failure -R gemma_video

- `gemma_video_tests`：无需模型目录的纯单元测试（视频源/URI/损坏诊断、官方采样索引、`vision_140` 目标尺寸/预处理/预算、扁平视频 HTTP 契约）。
- `gemma_video_blackbox_tests <exe> <model-dir> <reference-dir> <videos-dir>`：真实进程黑盒验收；模型目录含完整视觉资源时运行，否则 SKIP 77。可选 `GHOSTANE_TEST_CACHE_DIR` 复用编译缓存、`GHOSTANE_TEST_HOME` 指定可写 HOME。

## 范围边界

T37 覆盖 Gemma 视频视觉轨：本地 MP4/MOV/M4V 与 data URI、AVFoundation 原生离线解码与采样、`vision_140` 懒加载、单视频单向量、MRL、长度桶至 8192、无视觉 501、远程/损坏 400 与恢复。音视频联合（`use_audio_in_video=true`）与音图混合留给 T38；互媒体交错（T35）、messages 批次（T33）、空闲卸载/预加载（T39）、长文本输入桶（T07 独立工单）不在本单。
