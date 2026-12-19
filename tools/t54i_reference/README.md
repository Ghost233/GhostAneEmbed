# T54i WeMM-Embedding-4B audio-less video reference and evidence tooling

External acceptance tooling only. Nothing here is imported, linked or executed
by `ghost-ane-embed` at runtime; the native engine has zero Python and zero
ffmpeg dependency. Official references are collected separately in the external
venv (`/Volumes/外挂/cache/wemm-ref-venv`: torch 2.14.1, transformers 5.11.0,
qwen-vl-utils 0.0.14, torchvision 0.29.2, PyAV 19.1.0, numpy) from the
read-only official checkpoint `/Volumes/外挂/cache/wemm-embedding-4B-official`.

## Files

- `cases.py` — shared video (reused checked-in T54h clips), sampling-only and
  ordered image-text (reused checked-in T50 PNGs) inputs; canonical prompt helper.
- `official_helpers.py` — external PyAV RGB reader registration, metadata,
  read-only directory snapshot, npz writer and processor-rule record.
- `probe_processor.py` — lightweight official probe: loads ONLY `AutoProcessor`
  (no AutoModel weights, no forward, no ANE). Records official qwen_vl_utils
  sampling indices, resized geometries/grids, temporal-pair timestamps, token
  ids and rendered templates. Its output is committed as
  `references/WeMM-Embedding-4B-video/processor_manifest.json`, enabling native
  front-end comparison before the full-model memory window.
- `generate_reference.py` — independent official PyTorch CPU FP32 reference for
  this 4B checkpoint. Registers the external PyAV decode backend in
  `qwen_vl_utils.vision_process` (venv has no decord/torchvision video reader),
  then runs unmodified official `smart_nframes`/`torch.linspace`/antialiased
  bicubic resize/total-pixel budget, `Qwen3VLProcessor`, `get_rope_index`,
  `model.model(**inputs)` and merger hook. Emits per-case final/fp32/MRL
  vectors, input ids, T/H/W positions, and tower references for the first MP4,
  ProRes MOV and tiny cases. Also re-collects the four T50 4B image-text cases
  so order/image references belong to this checkpoint.
- `collect_evidence.py` — drives the real native binary through CLI + HTTP only:
  cold/warm cache, `/props` identity/audio-unavailable checks, 8 video cases,
  4 image-text cases, path/data-URI byte identity, MRL 64..2560, 26 no-audio/
  protocol rejections, recovery/text invariance, latency, external ioreg samples.
- `compare_vectors.py` — independent numpy-only check of saved responses against
  official 4B vectors (finite, 2560-d/MRL dimensions, L2, cosine >= 0.999,
  token usage, path/data-URI identity, warm byte identity).
- `service_trace_workload.py` — real 4B video workload (MP4 H.264 4:4:4, MOV
  ProRes 4:4:4, tiny MP4, audio-track MP4 visual path) plus one text request for
  external `build/ane_trace` IOReport sampling.
- `references/WeMM-Embedding-4B-video/` — committed external references. The
  `processor_manifest.json` is the lightweight AutoProcessor probe output. The
  full official 4B CPU FP32 `manifest.json`, 12 per-case vector npz files
  (8 video + 4 image-text; the sampling-only case records metadata only) and
  3 tower npz files were collected in the lead-authorized
  exclusive memory window (peak RSS 16,044,785,664 bytes).
- Reused read-only media: `tools/t54h_reference/videos/` and
  `tools/t50_reference/images/` (no duplicated fixtures in this directory).

## 2B vs 4B video-rule audit

- `config.json` diff between `wemm-embedding-2B-official` and
  `wemm-embedding-4B-official` is limited to text geometry and vision
  `out_hidden_size`: 4B is 32 layers, hidden=2560, 24 GDN + 8 full attention,
  output/MRL `[64,128,256,512,1024,2560]`, vision 24 blocks hidden=1024
  out_hidden=2560, 297 BF16 tensors = 1,334,056,960 bytes after FP32 widening.
- `processor_config.json` is byte-identical between the two official
  checkpoints. Both declare video_processor: patch16, merge2, temporal2,
  resample=BICUBIC(3), mean/std 0.5, rescale 1/255, size shortest_edge=4096,
  longest_edge=234881024, fps=2,min_frames=4,max_frames=768. qwen_vl_utils
  0.0.14 `process_vision_info` performs fetch_video sampling with its own
  fps=2/min_frames=4/max_frames=768 defaults and passes
  `do_sample_frames=False`; the checkpoint video_processor second stage uses
  its size/patch/merge/temporal/normalization fields.
- Native `WemmVideoRules::wemm_vl_qwen3vl()` already selects the matching VL
  pipeline; `load_wemm_config` reads `video_processor.patch_size*merge_size`
  and `size.shortest_edge/longest_edge` from each checkpoint. 4B and 2B share
  identical video rules, while 4B text/vision geometry and tokenizer embedding
  id are config-driven. No concrete 4B failure required a runtime change in
  this task; if the authorized full window exposes one, record it explicitly.
- Attested processor attributes in the committed manifest:
  factor=32, min_pixels=4096, max_pixels=234881024, resample=3, patch_size=16,
  merge_size=2, temporal_patch_size=2. The 4B image-text fixture token counts
  are 70 / 177 / 102 / 88, identical to T50; video frames/grids/timestamps and
  310/316/315/317/310/302/158/1832 tokens match T54h front-end behavior.

## Fixture matrix

| Fixture | Source | Official sampling | Resized | grid | video tokens | prompt tokens |
| --- | --- | --- | --- | --- | ---: | ---: |
| video_gradient_12f_64x64.mp4 | H.264 4:4:4, 64x64, 6 fps, 12f, no audio | 4 frames [0,4,7,11], ts [0.3,1.5] s | 384x384 | 2x24x24 | 288 | 310 |
| video_audio_track_12f_64x64.mp4 | same visuals + 2 s AAC track | 4 frames [0,4,7,11] (visual path only) | 384x384 | 2x24x24 | 288 | 310 |
| video_resize_10f_96x64.mov | ProRes 4444, 96x64, 5 fps, 10f, no audio | 4 frames [0,3,6,9], ts [0.3,1.5] s | 448x320 | 2x20x28 | 280 | 302 |
| video_tiny_3f_64x64.mp4 | H.264 4:4:4, 64x64, 24 fps, 3f | total<min_frames -> max floor 2: [0,2], ts [0.0] s | 384x384 | 1x24x24 | 144 | 158 |
| video_24f_96source_64x64.mp4 | H.264 4:4:4, 64x64, 8 fps, 96f | 24 frames (fps=2), ts 0.2..11.6 s | 384x384 | 12x24x24 | 1728 | 1832 |
| video_sampling_768cap_800f_64x64.mp4 | H.264 4:4:4, 64x64, 1 fps, 800f | requested 1600 -> even cap 768, indices 0..799 | n/a (sampling-only) | n/a | n/a | n/a |
| audio_only_2s.m4a | AAC-only, no video stream | rejection fixture | n/a | n/a | n/a | n/a |

Order/text placement cases reuse the 64x64 gradient MP4: video-only (310),
flat text-then-video (316), ordered array video-then-text (315), explicit
`<video>` placeholder middle (317).

Image-text cases reuse T50 PNGs: square image-only (70), flat wide image+text
(177), ordered array portrait image-then-text (102), asymmetric explicit middle
placeholder (88).

## Reproduce

```bash
PY=/Volumes/外挂/cache/wemm-ref-venv/bin/python
MODEL=/Volumes/外挂/cache/wemm-embedding-4B-official
CACHE=/Volumes/外挂/cache/ghostane-t54i-wemm-4b-video-cache

# Lightweight official AutoProcessor-only probe (no model weights):
HOME="$CACHE/home" CFFIXED_USER_HOME="$CACHE/home" TMPDIR="$CACHE/tmp" HF_HOME="$CACHE/hf-home" \
  $PY -B tools/t54i_reference/probe_processor.py --model-dir "$MODEL" \
  --out tools/t54i_reference/references/WeMM-Embedding-4B-video/processor_manifest.json

# Full official CPU FP32 reference (REQUIRES exclusive lead memory window; ~17.6 GiB RSS):
HOME="$CACHE/home" CFFIXED_USER_HOME="$CACHE/home" TMPDIR="$CACHE/tmp" HF_HOME="$CACHE/hf-home" \
  $PY -B tools/t54i_reference/generate_reference.py --model-dir "$MODEL" \
  --out-dir tools/t54i_reference/references/WeMM-Embedding-4B-video

# Offline native front-end vs AutoProcessor probe (no vision weights, lightweight):
./build/wemm_video_4b_offline_tests "$MODEL" \
  tools/t54i_reference/references/WeMM-Embedding-4B-video \
  tools/t54h_reference/videos tools/t50_reference/images --frontend-only

# Full offline native checks (CPU FP32 vision tower only, no ANE):
./build/wemm_video_4b_offline_tests "$MODEL" \
  tools/t54i_reference/references/WeMM-Embedding-4B-video \
  tools/t54h_reference/videos tools/t50_reference/images

# Real engine evidence (REQUIRES exclusive lead ANE window):
HOME="$CACHE/home" CFFIXED_USER_HOME="$CACHE/home" TMPDIR="$CACHE/tmp" \
  $PY -B tools/t54i_reference/collect_evidence.py --binary ./build/ghost-ane-embed \
  --model-dir "$MODEL" \
  --reference-dir tools/t54i_reference/references/WeMM-Embedding-4B-video \
  --videos-dir tools/t54h_reference/videos --images-dir tools/t50_reference/images \
  --work-dir "$CACHE/evidence-work" --out-dir docs/evidence \
  --prefix t54i-wemm-4b-video --samples 3 --long-samples 1

$PY -B tools/t54i_reference/compare_vectors.py \
  --responses docs/evidence/t54i-wemm-4b-video.responses.json \
  --reference-dir tools/t54i_reference/references/WeMM-Embedding-4B-video \
  --report docs/evidence/t54i-wemm-4b-video.compare.json
```

CTest integration (skips with code 77 when the read-only 4B model dir or full
reference manifest is absent):

```bash
cmake -S . -B build -DGHOSTANE_WEMM_4B_MODEL_DIR="$MODEL"
cmake --build build --target wemm_video_4b_offline_tests -j
ctest --test-dir build -R '^wemm_video_4b_offline$' --output-on-failure
```

## Scope notes

- Runtime engine path is native C++/Objective-C++ only; no Python, ffmpeg
  subprocess, network or private AppleNeuralEngine.framework link. The 4B
  32-layer text trunk runs on private ANE (`ane-fp16+cpu-fp32`, 64-token
  stateful chunks); the 24-block CPU FP32 vision tower is honestly reported as
  `device=cpu profile=cpu-fp32`, out_hidden=2560.
- No audio tower: `config.json`/weights have no audio tensors; `/props` must
  declare `modalities=[text,image,video]` and
  `audio={available:false,state:unavailable}`. Any audio-only, separate audio,
  messages audio, or `use_audio_in_video=true` request must reject with no
  partial embedding. Visual-only path on a muxed or silent video remains valid.
- Video-only or video+text flat requests are supported (ordered object arrays
  and explicit placeholder); mixed image+video, multiple videos, video+separate
  audio, remote URLs are rejected explicitly. The 4B official model card accepts
  mixed image+video sequences but that is outside this audio-less video ticket
  and existing engine capability boundary; it is recorded as an explicit
  rejection rather than a silent partial encode.
- All real engine, ane_trace and full FP32 reference runs require the exclusive
  resource window granted by lead; no evidence claims are made before those
  runs complete.
