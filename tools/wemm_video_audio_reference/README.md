# T43a WeMM-Embedding-Omni-0.9B joint video-audio reference and evidence tools

External acceptance tooling only. Nothing here is imported, linked or executed
by `ghost-ane-embed` at runtime; the native engine has zero Python and zero
ffmpeg dependency. The official reference is collected separately in an
external acceptance venv with torch + transformers==5.11.0 + Pillow + numpy +
qwen_vl_utils + av (see the T19/T23/T40/T41/T42 reference READMEs).

## Files

- `make_videos.py` — regenerates the deterministic audio+video fixtures in
  `videos/` using external Pillow-less numpy + ffmpeg (never called at runtime):
  - `video_motion_tone_2s.mov`: H.264 High 4:4:4 qp0, 64x64, 5 fps, 10 frames
    (2 s) + PCM s16le mono 16 kHz 2 s synthetic moving tone. Official joint path:
    fps=1, 2 sampled frames -> grid `[1,4,4]`, 4 video tokens, 1 audio chunk
    /150 audio tokens all in that block; 168 prompt tokens.
  - `video_chord_gradient_4s.mp4`: H.264 High 4:4:4 qp0, 64x64, 8 fps, 32
    frames (4 s) + AAC 44.1 kHz stereo 4 s synthetic chord/gradient. Official
    joint path: 4 frames -> grid `[2,4,4]`, 8 video tokens; 150 audio tokens
    split `[10,140]` across the two blocks; 188 prompt tokens. Exercises native
    AudioToolbox AAC decode, stereo downmix and 44.1->16 kHz conversion.
  - `video_resize_odd_3s.mov`: ProRes 4444, 96x64, 30 fps, 90 frames (3 s) +
    PCM s16le mono 16 kHz 3 s chirp/chord. Official joint path samples 3 frames
    (odd -> padded to 4 with repeated last), resizes 96x64 -> 128x64, grid
    `[2,4,8]`, 16 video tokens, split `[10,140]`; 195 prompt tokens.
  - `video_long_66f_64x64.mp4`: H.264 High 4:4:4 qp0, 64x64, 1 fps, 66 frames
    (66 s) + AAC 16 kHz mono 66 s. Official joint path: fps=64/66=0.969697,
    max_frames=64 on grid start+i/fps with nearest source PTS, grid
    `[32,4,4]`, 128 video tokens; 66 s audio -> 3 chunks /450 tokens split
    by official float32 `split_into_groups_3vl` across 32 blocks; 872 prompt
    tokens. Covers maximum frame sampling, multi-chunk audio and odd/periodic
    group allocation.
  - `video_no_audio_2s.mp4`: identical visual sequence without an audio track,
    used for explicit 400 rejection when `use_audio_in_video=true`.
  - `audio_only_2s.m4a`: AAC-only container with no video track, used for
    explicit no-video rejection.
- `generate_reference.py` — external official PyTorch FP32 CPU reference. For
  each case it runs the checkpoint's own `WeMMEmbeddingOmniProcessor.prepare`
  twice:
  1. **joint video_audio**: `media=[{"type":"video_audio","path":...}]`;
     official `ReadVideoAudio`/PyAV common-window decode, `fps=min(1,64/duration)`
     frame grid (<=64 frames), official `_DecodedVideo` factor-32/64 resizes +
     temporal padding, Whisper 16 kHz mono/30 s chunk feature extraction,
     `audio_pad` grouping/timestamps inside each video block and MRoPE;
  2. **visual-only video**: `media=[{"type":"video","path":...}]` for the same
     clip and no audio flag, official fps=1/max_frames=64 path-video rule.
  Both final 1024-d vectors are saved per case together with
  `video_embeds`, `audio_embeds`, `pixel_values_videos`, `audio_feature`,
  `input_ids`, `position_ids`, trace metadata and source/input SHA-256 in
  `references/WeMM-Embedding-Omni-0.9B-video-audio/`.
- `collect_evidence.py` — starts the real native binary through CLI and drives
  only `/health`, `/props`, `/v1/models` and `POST /v1/embeddings`: cold +
  warm cache startups, each joint case over local path and
  `data:video/...;base64` URI, the corresponding visual-only request,
  explicit `use_audio_in_video=false` byte identity, MRL 64/128/256/512/1024,
  real mixed string/object batch, 16 explicit 400 rejections, recovery,
  text-only invariance, latency samples and server device/log fields.
- `compare_vectors.py` — independent numpy-only re-check of saved joint and
  visual HTTP responses against both official vectors (finite, 1024-d, L2 norm,
  cosine >= 0.999 for the ANE FP16 service, token usage, path/data-URI byte
  identity, joint/visual distinctness, warm-cache identity).
- `service_trace_workload.py` — real joint workload for external
  `build/ane_trace` IOReport sampling (MOV PCM, MP4 AAC stereo+text, ordered
  odd-frame ProRes joint, long 66 s/3-chunk joint, then one text request).
- `ioreg_workload.py` — independent warm-cache service process for runtime
  `H1xANELoadBalancer` / `H11ANEIn` IORegistry snapshots after three real
  joint requests; SIGTERMs only its exact child PID.

## Reproduce

External venv paths are machine-local and never hardcoded in CMake or engine
source. Example:

```bash
PY=/path/to/wemm-ref-venv/bin/python
MODEL=/path/to/read-only/WeMM-Embedding-Omni-0.9B
$PY -B tools/wemm_video_audio_reference/make_videos.py
HF_HOME=/path/to/writable/hf-home $PY -B tools/wemm_video_audio_reference/generate_reference.py \
  --model-dir "$MODEL" \
  --out-dir tools/wemm_video_audio_reference/references/WeMM-Embedding-Omni-0.9B-video-audio

$PY -B tools/wemm_video_audio_reference/collect_evidence.py \
  --binary ./build/ghost-ane-embed --model-dir "$MODEL" \
  --reference-dir tools/wemm_video_audio_reference/references/WeMM-Embedding-Omni-0.9B-video-audio \
  --videos-dir tools/wemm_video_audio_reference/videos \
  --work-dir /path/to/writable/evidence-work --out-dir docs/evidence \
  --prefix t43a-wemm-video-audio-switch --samples 5 --long-samples 3

$PY -B tools/wemm_video_audio_reference/compare_vectors.py \
  --responses docs/evidence/t43a-wemm-video-audio-switch.responses.json \
  --reference-dir tools/wemm_video_audio_reference/references/WeMM-Embedding-Omni-0.9B-video-audio \
  --report docs/evidence/t43a-wemm-video-audio-switch.compare.json \
  --collected-report docs/evidence/t43a-wemm-video-audio-switch.json

# Private-ANE exclusive window only: IOReport workload and runtime IORegistry.
./build/ane_trace --interval 50 --idle-ms 300 \
  --output docs/evidence/t43a-wemm-video-audio-switch.trace-workload.json -- \
  $PY -B tools/wemm_video_audio_reference/service_trace_workload.py \
  --exe ./build/ghost-ane-embed --model-dir "$MODEL" --cache-dir /path/to/prepared-cache \
  --videos-dir tools/wemm_video_audio_reference/videos \
  --log docs/evidence/t43a-wemm-video-audio-switch.trace-workload.log \
  --requests 8 --ready-idle-ms 1000
$PY -B tools/wemm_video_audio_reference/ioreg_workload.py \
  --exe ./build/ghost-ane-embed --model-dir "$MODEL" --cache-dir /path/to/prepared-cache \
  --videos-dir tools/wemm_video_audio_reference/videos --out-dir docs/evidence \
  --prefix t43a-wemm-video-audio-switch --home /path/to/writable/ioreg-home
```

CTest integration (no Python runtime dependency; reads only the read-only
official checkpoint, checked-in references and fixtures; skips with code 77
when model dir/reference is absent):

```bash
cmake -S . -B build -DWEMM_MODEL_DIR="$MODEL" \
  -DWEMM_VIDEO_AUDIO_TEST_CACHE_DIR=/path/to/writable/prepared-cache
cmake --build build -j
./build/wemm_video_audio_tests
GHOSTANE_WEMM_VIDEO_AUDIO_OFFLINE_ONLY=1 ./build/wemm_video_audio_blackbox_tests \
  ./build/ghost-ane-embed "$MODEL" \
  tools/wemm_video_audio_reference/references/WeMM-Embedding-Omni-0.9B-video-audio \
  tools/wemm_video_audio_reference/videos /path/to/writable/prepared-cache
./build/wemm_video_audio_blackbox_tests ./build/ghost-ane-embed "$MODEL" \
  tools/wemm_video_audio_reference/references/WeMM-Embedding-Omni-0.9B-video-audio \
  tools/wemm_video_audio_reference/videos /path/to/writable/prepared-cache
```

`wemm_video_audio_blackbox_tests` Part A (`GHOSTANE_WEMM_VIDEO_AUDIO_OFFLINE_ONLY=1`)
never starts the engine or touches private ANE: it checks native
AVFoundation+AudioToolbox joint decode metadata/PTS/audio samples, official
joint preprocessing/pixels, Whisper log-mel features, rendered joint token ids,
audio_pad allocation, 3-D MRoPE positions and CPU FP32 vision/audio towers
against the official joint references, plus data-URI decode byte identity. Part
B spawns the real `ghost-ane-embed` process (private ANE serial window required).

## Scope boundaries

- Runtime path is native C++/Objective-C++ only (`src/video_decode.mm`,
  `src/audio_decode.mm`, `src/wemm_video.cpp`, `src/wemm_audio.cpp`,
  `src/wemm_embedding.cpp`, `src/embedding_http.cpp`, `src/wemm_ane_model.cpp`);
  no Python/ffmpeg subprocess, no network, no private AppleNeuralEngine.framework
  link.
- `use_audio_in_video=true` requires one adjacent canonical
  `<|video|> <|audio|>` pair (auto-appended in that order by the shared HTTP
  layer, or explicit in the same order) and a muxed file with one video and one
  audio track; `use_audio_in_video=false`/omitted keeps the T42 pure visual path
  untouched. Non-adjacent/reversed explicit markers, separate `audio` with a
  video, missing audio tracks, corrupt media and remote URLs fail explicitly
  with HTTP 400 without partial vectors.
- Audio/vision front-end towers execute honestly on CPU FP32; the 24-layer
  text trunk (96 persistent kernels) executes on the private ANE with
  `ane-fp16+cpu-fp32`, receiving both `video_pad` and `audio_pad` projected
  embeddings through masked scatter.
