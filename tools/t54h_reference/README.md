# T54h WeMM-Embedding-2B audio-less video reference and evidence tooling

External acceptance tooling only. Nothing here is imported, linked or executed
by `ghost-ane-embed` at runtime; the native engine has zero Python and zero
ffmpeg dependency. Official references are collected separately in the external
venv (`/Volumes/外挂/cache/wemm-ref-venv`: torch 2.14.1, transformers 5.11.0,
qwen-vl-utils 0.0.14, torchvision 0.29.2, PyAV 19.1.0, numpy) from the
read-only official checkpoint `/Volumes/外挂/cache/wemm-embedding-2B-official`.

## Files

- `make_videos.py` — regenerates deterministic fixtures in `videos/` with
  external Pillow/numpy + ffmpeg (never called at runtime).
- `generate_reference.py` — independent official PyTorch CPU FP32 video
  reference. Registers an external PyAV decode backend (`pyav-external`) in
  `qwen_vl_utils.vision_process` because this venv has no decord and
  `torchvision.io.read_video` is unavailable. The backend mirrors
  `_read_video_torchvision` (independent PyAV RGB decode, actual frame count,
  stream average fps); all official `smart_nframes` / `torch.linspace` /
  antialiased bicubic frame resize / total-pixel budget,
  `Qwen3VLProcessor` template expansion and timestamp tokenization,
  `Qwen3VLVideoProcessor` patch layout, `model.model.get_rope_index` and FP32
  model forward are the unmodified official code paths. The generator also
  records a sampling-only trace for the 768-frame cap fixture without running
  the vision/text forward.
- `collect_evidence.py` — starts the real native binary through its CLI and
  drives only `/health`, `/props`, `/v1/models`, `POST /v1/embeddings`.
  Records cold (new cache) + warm (same cache hit) startups, all 8 video cases
  over local path and `data:video/...;base64` URI, token/grid/frame-order log
  checks, MRL 64/128/256/512/1024/2048, no-audio rejections (flat/array/
  interleaved/messages audio, `use_audio_in_video=true` on muxed and silent
  video), generic video protocol rejections, `use_audio_in_video=false` visual
  boundary, recovery/text invariance and latency samples.
- `compare_vectors.py` — independent numpy-only re-check of saved responses
  against the official final/mrl reference vectors (finite, 2048-d or MRL d,
  L2 norm, cosine >= 0.999, token usage, path/data-URI byte identity).
- `service_trace_workload.py` — real 2B video workload (MP4 H.264 4:4:4, MOV
  ProRes 4:4:4, tiny MP4, audio-track MP4 visual path) plus one text request
  for external `build/ane_trace` IOReport sampling.
- `videos/` — checked-in read-only synthetic fixtures.
- `references/WeMM-Embedding-2B-video/` — official FP32 manifest, per-case
  vector npz files and tower references (`pixel_values_videos`, `video_embeds`)
  for the first short MP4, MOV and tiny cases.

## WeMM-Embedding-2B video rules exercised (official model card pipeline)

- `qwen_vl_utils 0.0.14` fetch_video defaults with `image_patch_size=16`
  (`image_factor=32`): target `fps=2.0`, `min_frames=4`, `max_frames=768`,
  `FRAME_FACTOR=2`; `smart_nframes` clamps to `[min_frames, max_frames,total]`
  and floors to even frames (must be 2..total); indices are
  `torch.linspace(0,total-1,nframes).round().long()`.
- First resize stage (qwen_vl_utils): factor 32, `min_pixels=128*32^2=131072`,
  `max_pixels=max(min(768*32^2, total_pixels/nframes*2), int(131072*1.05))`
  with `total_pixels=128000*32^2*0.9=117964800`; uint8 frames resized with
  torchvision BICUBIC `antialias=True` (Keys a=-0.5, float32 accumulation,
  round-to-even) then converted to float32.
- Second stage (checkpoint `processor_config.json` `video_processor.size`):
  factor 32, `shortest_edge=4096`, `longest_edge=234881024`; identity for
  these fixtures and implemented for the general near-budget boundary.
- Normalization `(v-127.5)/127.5`; Qwen3VL temporal/spatial patch flatten
  (`grid_t=temporal pairs`, `grid_h=resized_h/16`, `grid_w=resized_w/16`,
  merged video tokens = `grid_t*grid_h*grid_w/4`).
- Stock `Qwen3VLProcessor` prompt:
  `<|im_start|>user\n` + trimmed before-text + outer `<|vision_start|>` +
  per temporal pair `<{avg source frame index/source fps:.1f} seconds>` +
  `<|vision_start|>` + `video_pad` * merged tokens + `<|vision_end|>` +
  outer `<|vision_end|>` + trimmed after-text + `<|im_end|>\n` + trailing
  `<embedding>`(248077). T/H/W MRoPE positions keep each video block as a
  `1 x grid_h/2 x grid_w/2` grid; timestamps/markers are text tokens.
- No audio tower: `config.json`/weights have no audio tensors;
  `modalities=[text,image,video]`, `audio={available:false,state:unavailable}`.
- Decoder precision note: the official reference decodes RGB with PyAV/FFmpeg.
  For 8-bit H.264 4:4:4 limited-range BT.601 input, native AVFoundation 444v
  YUV planes are bit-identical to FFmpeg `yuv444p`; the engine converts them
  with the matching fixed-point BT.601 matrix (76312/104600/132200/25672/53280,
  +32768 rounding), making native pixels match official to <=1 LSB on 29 of
  1,769,472 values. Other codecs/chroma layouts (ProRes MOV, 4:2:0, etc.) keep
  the existing AVFoundation BGRA path; ProRes 4444 cross-decoder RGB rounding
  is a few +/-1 LSB values.
  Eligibility is deliberately conservative: the exact YUV path is used only
  when the track is H.264 (`avc1`) with `Depth=24` (8-bit), `FullRangeVideo=0`
  (or absent), YCbCr matrix absent or explicitly `ITU_R_601_4`, and the avcC
  SPS reports `chroma_format_idc=3` (4:4:4) with
  `separate_colour_plane_flag=0`. Sources with an explicit non-BT.601 matrix,
  full-range metadata, 4:2:0/4:2:2 chroma or any other codec (including ProRes
  MOV) keep the existing VideoToolbox BGRA decode path unchanged. The fitted
  BT.601 matrix must not be applied to non-BT.601/full-range sources; those
  continue to follow AVFoundation's own color management and therefore retain
  the cross-decoder RGB rounding noted below.
  Cross-decoder scope: on the 96x64 ProRes fixture the BGRA path differs from
  the official PyAV/FFmpeg RGB by at most 2 uint8 levels on 16,711 of
  1,720,320 values (pixel cosine 0.999999); because the 24-block 2B tower is
  sensitive to sparse 1-LSB input changes, its cross-decoder tower cosine is
  0.997199 (token min 0.896021) although the official final embedding computed
  from those native pixels stays at cosine 0.999612 vs the official reference.
  H.264 4:4:4 fixtures using the exact YUV path reach tower cosine 0.999998 /
  0.999999 and the isolated CPU FP32 compute segment is 1.000000 for all cases.

## Fixture matrix (`videos/`)

| Fixture | Source | Official sampling | Resized | grid | video tokens | prompt tokens |
| --- | --- | --- | --- | --- | ---: | ---: |
| video_gradient_12f_64x64.mp4 | H.264 4:4:4, 64x64, 6 fps, 12f, no audio | 4 frames [0,4,7,11], ts [0.3,1.5] s | 384x384 | 2x24x24 | 288 | 310 |
| video_audio_track_12f_64x64.mp4 | same visuals + 2 s AAC track | 4 frames [0,4,7,11] (visual path only) | 384x384 | 2x24x24 | 288 | 310 |
| video_resize_10f_96x64.mov | ProRes 4444, 96x64, 5 fps, 10f, no audio | 4 frames [0,3,6,9], ts [0.3,1.5] s | 320x448 | 2x20x28 | 280 | 302 |
| video_tiny_3f_64x64.mp4 | H.264 4:4:4, 64x64, 24 fps, 3f | total<min_frames -> max floor 2: [0,2], ts [0.0] s | 384x384 | 1x24x24 | 144 | 158 |
| video_24f_96source_64x64.mp4 | H.264 4:4:4, 64x64, 8 fps, 96f | 24 frames (fps=2), ts 0.2..11.6 s | 384x384 | 12x24x24 | 1728 | 1832 |
| video_sampling_768cap_800f_64x64.mp4 | H.264 4:4:4, 64x64, 1 fps, 800f | requested 1600 -> even cap 768, indices 0..799 | n/a (sampling-only) | n/a | n/a | n/a |
| audio_only_2s.m4a | AAC-only, no video stream | rejection fixture | n/a | n/a | n/a | n/a |

Order/text placement cases reuse the 64x64 gradient MP4: video-only (310),
flat text-then-video (316), ordered array video-then-text (315), explicit
`<video>` placeholder middle (317).

## Reproduce

```bash
PY=/Volumes/外挂/cache/wemm-ref-venv/bin/python
MODEL=/Volumes/外挂/cache/wemm-embedding-2B-official
$PY -B tools/t54h_reference/make_videos.py
HF_HOME=/tmp/ghostane-t54h-home $PY -B tools/t54h_reference/generate_reference.py \
  --model-dir "$MODEL" --out-dir tools/t54h_reference/references/WeMM-Embedding-2B-video

# Offline native checks (pure CPU, no ANE):
./build/wemm_video_tests
HOME=/tmp/ghostane-t54h-home CFFIXED_USER_HOME=/tmp/ghostane-t54h-home TMPDIR=/tmp \
  ./build/wemm_video_2b_offline_tests "$MODEL" \
  tools/t54h_reference/references/WeMM-Embedding-2B-video tools/t54h_reference/videos

# Real engine evidence (requires the exclusive ANE window):
$PY -B tools/t54h_reference/collect_evidence.py --binary ./build/ghost-ane-embed \
  --model-dir "$MODEL" --reference-dir tools/t54h_reference/references/WeMM-Embedding-2B-video \
  --videos-dir tools/t54h_reference/videos \
  --work-dir /Volumes/外挂/cache/ghostane-t54h-evidence-work --out-dir docs/evidence \
  --prefix t54h-wemm-2b-video --samples 3 --long-samples 1
$PY -B tools/t54h_reference/compare_vectors.py \
  --responses docs/evidence/t54h-wemm-2b-video.responses.json \
  --reference-dir tools/t54h_reference/references/WeMM-Embedding-2B-video \
  --report docs/evidence/t54h-wemm-2b-video.compare.json
```

CTest integration (skips with code 77 when the read-only 2B model dir is absent):

```bash
cmake -S . -B build -DGHOSTANE_WEMM_2B_MODEL_DIR="$MODEL"
cmake --build build --target ghost-ane-embed wemm_video_tests wemm_video_2b_offline_tests -j
ctest --test-dir build -R '^(wemm_video|wemm_video_2b_offline)$' --output-on-failure
```

## Scope notes

- Runtime engine path is native C++/Objective-C++ only; no Python, ffmpeg
  subprocess, network or private AppleNeuralEngine.framework link. The 24-layer
  text trunk runs on private ANE (`ane-fp16+cpu-fp32`, 64-token stateful
  chunks); the 24-block CPU FP32 vision tower is honestly reported as
  `device=cpu profile=cpu-fp32`.
- Video-only or video+text flat requests are supported (ordered object arrays
  and explicit placeholder); multiple videos, video+image, video+separate
  audio, remote URLs and `use_audio_in_video=true` are rejected explicitly.
- The 2B official video pipeline forces at least 4 sampled frames at
  `min_pixels=131072`, so the smallest fixture is 144 video tokens (tiny
  2-frame case) / 288 tokens (4-frame cases); video evidence covers the
  512/1024/2048-token regions while the model-wide 64/512/2048/8192/32768
  bucket and MRL matrix remains covered by T49 text/image evidence.
