# T42 WeMM-Embedding-Omni-0.9B video reference and evidence tools

External acceptance tooling only. Nothing here is imported, linked or executed
by `ghost-ane-embed` at runtime; the native engine has zero Python and zero
ffmpeg dependency. The official reference is collected separately in an
external acceptance venv with torch + transformers==5.11.0 + Pillow + numpy +
av (see the T19/T23/T40/T41 reference READMEs).

## Files

- `make_videos.py` — regenerates the deterministic audio-less video fixtures in
  `videos/` using external Pillow/ffmpeg (never called at runtime):
  - `video_gradient_41f_64x64.mp4`: H.264 High 4:4:4 qp0, 64x64, 5 fps, 41
    frames (8.2 s), no audio track -> official indices `[0,5,...,40]` (9 frames),
    grid `[5,4,4]`, 80 patches, 20 video tokens, 66 tokens video-only.
  - `video_resize_3f_96x64.mov`: ProRes 4444, 96x64, 30 fps, 63 frames (2.1 s),
    no audio track -> official indices `[0,30,60]` (3 odd frames padded with
    repeated last), factor-64 path resize `96x64 -> 128x64`, grid `[2,4,8]`, 64
    patches, 16 video tokens, 38 tokens video-only.
  - `video_short_2f_64x64.mp4`: H.264 High 4:4:4 qp0, 64x64, 24 fps, 48 frames
    (2.0 s), no audio track -> indices `[0,24]` (2 frames), grid `[1,4,4]`, 16
    patches, 4 video tokens, 18 tokens video-only (single temporal pair).
  - `video_overflow_64f_64x64.mp4`: H.264 High 4:4:4 qp0, 64x64, 2 fps, 150
    frames (75 s), no audio track -> 75 initial 1 fps samples overflow to
    `max_frames=64` uniform indices, even 64 frames -> grid `[32,4,4]`, 512
    patches, 128 video tokens, 418 tokens video-only.
  - `audio_only_2s.m4a`: AAC-only container with no video track, used only for
    explicit no-video-resource rejection.
  All video fixtures contain exactly one video stream and no audio stream.
  High-contrast moving markers plus smooth moving colour gradients make frame
  order visually unambiguous while keeping H.264 High 4:4:4 / ProRes 4444
  cross-decoder RGB rounding small.
- `generate_reference.py` — external official PyTorch FP32 CPU reference. Loads
  the read-only official checkpoint with its own `WeMMEmbeddingOmniProcessor`,
  prepares each sample through two official paths and stores:
  1. **path video**: `media=[{type:video,path}]` with official
     `media_loader.load_video_frames`/PyAV `pyav_video` sampling (fps=1,
     `max_frames` from config = 64), official path-video resize
     (`qwen_vl_utils.fetch_image` via the checkpoint override: factor-64
     `smart_resize(height,width,64,min_pixels=4096,max_pixels=262144)` then
     Pillow 13 BICUBIC uint8 resize), temporal padding and Qwen3VL patch layout;
  2. **explicit multi-frame input**: the same PyAV-decoded sampled RGB frames
     passed as `media=[{type:video,frames:[T,H,W,3],sample_fps:1.0,
     frame_timestamps:[...]}]`, which official `_sampled_video` turns into
     `_DecodedVideo` (factor-64 then factor-32 resize, identical for these
     fixtures). The generator asserts both official preparations produce
     byte-identical `pixel_values_videos`, `input_ids`, `video_grid_thw` and
     `position_ids`, runs the official FP32 CPU model forward for both, and
     saves both final vectors plus `video_embeds` and `pixel_values_videos`
     into `references/WeMM-Embedding-Omni-0.9B-video/`.
  The generator records source hashes/versions, frame indices/timestamps, grid,
  patches, merged video tokens, total token usage, input ids, positions and the
  exact timestamp token values. It reproduces the checkpoint's sequential
  `_replace_first_media_placeholder` timestamp finalization, including the
  observable timestamp-string collision in the 64-frame uniform-overflow case
  (official PyTorch output is matched token for token, not normalized).
- `collect_evidence.py` — starts the real native binary through its CLI and
  drives only `/health`, `/props`, `/v1/models` and `POST /v1/embeddings`: cold
  (new cache) + warm (same cache hit) startups, 8 reference cases over local
  path and `data:video/...;base64` URI, MRL dimensions 64/128/256/512/1024 on
  the first video case, 20 explicit 400 rejections, `use_audio_in_video=false`
  visual-only boundary, recovery and text-only invariance, latency samples and
  service log fields.
- `compare_vectors.py` — independent numpy-only re-check of saved HTTP
  responses against both official path-video and multi-frame reference vectors
  (finite, 1024-d, L2 norm, cosine >= 0.999 for the ANE FP16 service, token
  usage, path/data-URI byte identity).
- `service_trace_workload.py` — real video service workload for external
  `build/ane_trace` IOReport sampling (MP4 path, MOV path, ordered
  video-first array + text, then one text request).

## Reproduce

External venv paths are machine-local and never hardcoded in CMake or engine
source. Example:

```bash
PY=/path/to/wemm-ref-venv/bin/python
MODEL=/path/to/read-only/WeMM-Embedding-Omni-0.9B
$PY -B tools/wemm_video_reference/make_videos.py
HF_HOME=/path/to/writable/hf-home $PY -B tools/wemm_video_reference/generate_reference.py \
  --model-dir "$MODEL" \
  --out-dir tools/wemm_video_reference/references/WeMM-Embedding-Omni-0.9B-video

$PY -B tools/wemm_video_reference/collect_evidence.py \
  --binary ./build/ghost-ane-embed --model-dir "$MODEL" \
  --reference-dir tools/wemm_video_reference/references/WeMM-Embedding-Omni-0.9B-video \
  --videos-dir tools/wemm_video_reference/videos \
  --work-dir /path/to/writable/evidence-work --out-dir docs/evidence \
  --prefix t42-wemm-video-omni --samples 5 --long-samples 3

$PY -B tools/wemm_video_reference/compare_vectors.py \
  --responses docs/evidence/t42-wemm-video-omni.responses.json \
  --reference-dir tools/wemm_video_reference/references/WeMM-Embedding-Omni-0.9B-video \
  --report docs/evidence/t42-wemm-video-omni.compare.json
```

CTest integration (no Python runtime dependency; reads only the read-only
official checkpoint, checked-in references and fixtures; skips with code 77
when model dir is empty):

```bash
cmake -S . -B build -DWEMM_MODEL_DIR="$MODEL" \
  -DWEMM_VIDEO_TEST_CACHE_DIR=/path/to/writable/prepared-cache
cmake --build build -j
./build/wemm_video_tests
./build/wemm_video_blackbox_tests ./build/ghost-ane-embed "$MODEL" \
  tools/wemm_video_reference/references/WeMM-Embedding-Omni-0.9B-video \
  tools/wemm_video_reference/videos /path/to/writable/prepared-cache
```

`wemm_video_blackbox_tests` Part A (`GHOSTANE_WEMM_VIDEO_OFFLINE_ONLY=1`) never
starts the engine or touches private ANE: it checks native AVFoundation decode
metadata/frame indices, preprocessing, prompt token ids, 3-D positions, the
CPU FP32 vision tower against the official references, and isolates the CPU
compute segment by feeding official `pixel_values_videos` through the native
tower. Part B spawns the real `ghost-ane-embed` process (private ANE serial
window required).

## Notes and T42 scope boundaries

- Runtime engine path: native C++/Objective-C++ only (`src/video_decode.mm`,
  `src/wemm_video.cpp`, `src/wemm_vision.cpp`, `src/wemm_embedding.cpp`,
  `src/wemm_ane_model.cpp`); no Python, ffmpeg subprocess, network access or
  private AppleNeuralEngine.framework link.
- The video front end runs on CPU FP32 (Accelerate cblas_sgemm + scalar FP32);
  the 24-layer text trunk executes on the private ANE (ane-fp16+cpu-fp32, 64-token
  stateful chunks). No CPU/GPU vision execution is reported as ANE.
- T42 covers audio-less video (no audio track): local MP4/MOV/M4V and
  `data:video/...;base64` inputs, official fps=1/max_frames=64 sampling,
  temporal-patch/spatial-merge layout, source-frame timestamp averaging,
  video-block 3-D MRoPE and vision-tower encoding in the WeMM trunk. The video
  audio-track toggle (`use_audio_in_video=true`, joint audio+video) is T43a and
  is explicitly rejected with HTTP 400 in this build; `use_audio_in_video=false`
  and omitted behave as visual-only.
- H.264 High 4:4:4 and ProRes 4444 still show a few uint8 RGB rounding levels
  between FFmpeg/PyAV and AVFoundation/VideoToolbox; the offline test therefore
  reports cross-decoder pixel/tower cosines separately from the exact CPU
  compute-segment check on official `pixel_values_videos` (cosine 1.000000).
