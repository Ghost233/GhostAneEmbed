# T54j WeMM-Embedding-9B audio-less video reference and evidence tooling

External acceptance tooling only. Nothing here is imported, linked or executed
by `ghost-ane-embed` at runtime; the native engine has zero Python and zero
ffmpeg dependency. Official references are collected separately in the external
venv (`/Volumes/外挂/cache/wemm-ref-venv`: torch 2.14.1, transformers 5.11.0,
qwen-vl-utils 0.0.14, torchvision 0.29.2, PyAV 19.1.0, numpy) from the
read-only official checkpoint `/Volumes/外挂/cache/wemm-embedding-9B-official`.

## Files

- `cases.py` — shared video (reused checked-in T54h clips), sampling-only and
  ordered image-text (reused checked-in T50 PNGs) inputs; 9B identity, 4096-d
  output and MRL `[64,128,256,512,1024,2048,4096]`; canonical prompt helper.
- `official_helpers.py` — external PyAV RGB reader registration, metadata,
  read-only directory snapshot, npz writer and processor-rule record.
- `probe_processor.py` — lightweight official probe: loads ONLY `AutoProcessor`
  (no AutoModel weights, no forward, no ANE). Records official qwen_vl_utils
  sampling indices, resized geometries/grids, temporal-pair timestamps, token
  ids, rendered templates, tokenizer normalizer and vision/video token ids. Its
  output is committed as
  `references/WeMM-Embedding-9B-video/processor_manifest.json`, enabling native
  front-end comparison before the full-model memory window.
- `generate_reference.py` — independent official PyTorch CPU FP32 reference for
  this 9B checkpoint. Registers the external PyAV decode backend in
  `qwen_vl_utils.vision_process` (venv has no decord/torchvision video reader),
  then runs unmodified official `smart_nframes`/`torch.linspace`/antialiased
  bicubic resize/total-pixel budget, `Qwen3VLProcessor`, `get_rope_index`,
  `model.model(**inputs)` and merger hook. Asserts 9B output dim 4096, seven
  MRL dims and vision geometry (27, 1152, 16, 4304, 4096). Emits per-case
  final/fp32/MRL vectors, input ids, T/H/W positions, and tower references for
  the first MP4, ProRes MOV and tiny cases. Also re-collects the four T50
  image-text cases so order/image references belong to this checkpoint.
- `collect_evidence.py` — drives the real native binary through CLI + HTTP only:
  cold/warm cache, `/props` identity/audio-unavailable checks, 8 video cases,
  4 image-text cases, path/data-URI byte identity, MRL 64..4096, 26 no-audio/
  protocol rejections, recovery/text invariance, latency, external ioreg samples.
- `compare_vectors.py` — independent numpy-only check of saved responses against
  official 9B vectors (finite, 4096-d/MRL dimensions, L2, cosine >= 0.999,
  token usage, path/data-URI identity, warm byte identity).
- `service_trace_workload.py` — real 9B video workload (MP4 H.264 4:4:4, MOV
  ProRes 4:4:4, tiny MP4, audio-track MP4 visual path) plus one text request for
  external `build/ane_trace` IOReport sampling.
- `references/WeMM-Embedding-9B-video/` — external references. Currently holds
  only the committed lightweight `processor_manifest.json` from the
  AutoProcessor-only probe. The full official 9B CPU FP32 `manifest.json`, 12
  per-case vector npz files (8 video + 4 image-text; the sampling-only case
  records metadata only) and 3 tower npz files require a lead-authorized
  exclusive memory window (~36 GB FP32 weights) and are not collected yet.
- Reused read-only media: `tools/t54h_reference/videos/` and
  `tools/t50_reference/images/` (no duplicated fixtures in this directory).

## 4B vs 9B video-rule audit

- `config.json` diff against the official 4B checkpoint is limited to model
  geometry and MRL: text hidden 2560→4096, intermediate 9216→12288, MRL adds
  2048 and ends at 4096; vision depth 24→27, hidden 1024→1152, intermediate
  4096→4304, out_hidden 2560→4096. Text remains 32 layers (24 GDN + 8 full
  attention), 16 Q / 4 KV heads, head_dim 256, vocab 248078, context capped at
  32768 by the native VL config path.
- 9B vision weights are 333 BF16 tensors widened to 456,010,480 FP32 values =
  1,824,041,920 bytes (3 patch/position tensors + 27×12 block tensors + 6 merger
  tensors); out_hidden=4096 matches text hidden 4096. The shared config-driven
  tower/parser already supports this geometry (asserted by unit tests).
- `processor_config.json` diff is only
  `video_processor.size.longest_edge: 234881024 → 25165824`; shortest_edge stays
  4096, patch16×merge2=32, temporal2, BICUBIC(3), mean/std 0.5, rescale 1/255,
  declared fps=2/min_frames=4/max_frames=768. qwen_vl_utils 0.0.14
  `process_vision_info` samples with its own fps=2/min_frames=4/max_frames=768
  and passes `do_sample_frames=False`; the checkpoint video_processor second
  stage uses its config-driven size/patch/merge/temporal/normalization fields.
- Native `WemmVideoRules::wemm_vl_qwen3vl()` selects the matching non-audio VL
  pipeline and `load_wemm_config` reads `patch_size*merge_size` and
  `shortest_edge/longest_edge` from each checkpoint. 9B does not need a
  production rule change: the existing 2B/4B behavior is unchanged and 9B
  loads `processor_max_pixels=25165824`.
- Tokenizer declaration: official 9B `tokenizer.json` is byte-identical to 2B/4B
  (SHA-256 `40e444c744512f423da4c8443c47c21e22ff76056ba4e9796a81c04c13a9daf0`),
  with normalizer `Sequence[Replace(Regex("\\n$"), ""), NFC]` — legacy newline
  stripping, not the NFC-only synthetic Omni-9B declaration. AutoProcessor and
  native tokenization confirm video-only prompt ids start `[248045,846,...]`
  (no leading 198) and end `[...,248046,248077]` (no trailing 198). Native
  `WemmTokenizer` already reads this declaration; 8/8 video prompt token streams
  match official 9B input_ids exactly.
- Attested AutoProcessor attributes: `video_token_id=248057`,
  `embedding_token_id=248077`, factor=32, min_pixels=4096,
  max_pixels=25165824, resample=3, patch_size=16, merge_size=2,
  temporal_patch_size=2. The 9B image-text token counts are 70 / 177 / 102 / 88;
  video prompt counts are 310/316/315/317/310/302/158/1832.

## Source versions

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| config.json | 3068 | 34abd67be4bab3d749ba7b3ad2daa5fc0a09ab12064a64f053fa244fa26c6004 |
| processor_config.json | 1191 | d89ef49ce9cd37fbf510158e13c1ef063d9286411c1ec9049932dbe0487143b1 |
| tokenizer.json | 19990378 | 40e444c744512f423da4c8443c47c21e22ff76056ba4e9796a81c04c13a9daf0 |
| tokenizer_config.json | 1148 | bef247a6b4d35e878d074738ae63532fb230d31d2fe362c326b6a729a5c7a7bb |
| chat_template.jinja | 7755 | 273d8e0e683b885071fb17e08d71e5f2a5ddfb5309756181681de4f5a1822d80 |
| model.safetensors | 18815757458 | b6d5dff9e632973991f1d0cbfcfd26c42ffd66fbb8ebd6f852aece08e9794fa4 |

Exact sizes and SHA-256 for all official files are recorded in the generated
`processor_manifest.json` / full `manifest.json`; source directory snapshots are
checked unchanged by both external collectors.

## Fixture matrix

| Fixture | Source | Official sampling | Resized | grid | video tokens | prompt tokens |
| --- | --- | --- | --- | --- | ---: | ---: |
| video_gradient_12f_64x64.mp4 | H.264 4:4:4, 64x64, 6 fps, 12f, no audio | 4 frames [0,4,7,11], ts [0.3333,1.5] s → `<0.3 seconds>`,`<1.5 seconds>` | 384x384 | 2x24x24 | 288 | 310 |
| video_audio_track_12f_64x64.mp4 | same visuals + 2 s AAC track | 4 frames [0,4,7,11] (visual path only) | 384x384 | 2x24x24 | 288 | 310 |
| video_resize_10f_96x64.mov | ProRes 4444, 96x64, 5 fps, 10f, no audio | 4 frames [0,3,6,9], ts [0.3,1.5] s | 448x320 | 2x20x28 | 280 | 302 |
| video_tiny_3f_64x64.mp4 | H.264 4:4:4, 64x64, 24 fps, 3f | total<min_frames → max floor 2: [0,2], ts [0.041667] s → `<0.0 seconds>` | 384x384 | 1x24x24 | 144 | 158 |
| video_24f_96source_64x64.mp4 | H.264 4:4:4, 64x64, 8 fps, 96f | 24 frames (fps=2), ts 0.25..11.625 s | 384x384 | 12x24x24 | 1728 | 1832 |
| video_sampling_768cap_800f_64x64.mp4 | H.264 4:4:4, 64x64, 1 fps, 800f | requested 1600 → even cap 768, indices 0..799 | n/a (sampling-only) | n/a | n/a | n/a |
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
MODEL=/Volumes/外挂/cache/wemm-embedding-9B-official
CACHE=/Volumes/外挂/cache/ghostane-t54j-wemm-9b-video-cache

# Lightweight official AutoProcessor-only probe (no model weights; already run):
HOME="$CACHE/home" CFFIXED_USER_HOME="$CACHE/home" TMPDIR="$CACHE/tmp" HF_HOME="$CACHE/hf-home" \
  $PY -B tools/t54j_reference/probe_processor.py --model-dir "$MODEL" \
  --out tools/t54j_reference/references/WeMM-Embedding-9B-video/processor_manifest.json

# Full official CPU FP32 reference (REQUIRES exclusive lead memory window; ~36 GB FP32 weights):
HOME="$CACHE/home" CFFIXED_USER_HOME="$CACHE/home" TMPDIR="$CACHE/tmp" HF_HOME="$CACHE/hf-home" \
  $PY -B tools/t54j_reference/generate_reference.py --model-dir "$MODEL" \
  --out-dir tools/t54j_reference/references/WeMM-Embedding-9B-video

# Offline native front-end vs AutoProcessor probe (no vision weights, lightweight):
./build/wemm_video_9b_offline_tests "$MODEL" \
  tools/t54j_reference/references/WeMM-Embedding-9B-video \
  tools/t54h_reference/videos tools/t50_reference/images --frontend-only

# Full offline native checks (CPU FP32 vision tower only, no ANE):
./build/wemm_video_9b_offline_tests "$MODEL" \
  tools/t54j_reference/references/WeMM-Embedding-9B-video \
  tools/t54h_reference/videos tools/t50_reference/images

# Real engine evidence (REQUIRES exclusive lead ANE window):
HOME="$CACHE/home" CFFIXED_USER_HOME="$CACHE/home" TMPDIR="$CACHE/tmp" \
  $PY -B tools/t54j_reference/collect_evidence.py --binary ./build/ghost-ane-embed \
  --model-dir "$MODEL" \
  --reference-dir tools/t54j_reference/references/WeMM-Embedding-9B-video \
  --videos-dir tools/t54h_reference/videos --images-dir tools/t50_reference/images \
  --work-dir "$CACHE/evidence-work" --out-dir docs/evidence \
  --prefix t54j-wemm-9b-video --samples 3 --long-samples 1

$PY -B tools/t54j_reference/compare_vectors.py \
  --responses docs/evidence/t54j-wemm-9b-video.responses.json \
  --reference-dir tools/t54j_reference/references/WeMM-Embedding-9B-video \
  --report docs/evidence/t54j-wemm-9b-video.compare.json
```

CTest integration (skips with code 77 when the read-only 9B model dir or full
reference manifest is absent):

```bash
cmake -S . -B build -DGHOSTANE_WEMM_9B_MODEL_DIR="$MODEL"
cmake --build build --target wemm_video_9b_offline_tests -j
ctest --test-dir build -R '^wemm_video_9b_offline$' --output-on-failure
```

## Scope notes

- Runtime engine path is native C++/Objective-C++ only; no Python, ffmpeg
  subprocess, network or private AppleNeuralEngine.framework link. The 9B
  32-layer text trunk is intended to run on private ANE (`ane-fp16+cpu-fp32`,
  64-token stateful chunks); the 27-block CPU FP32 vision tower is honestly
  reported as `device=cpu profile=cpu-fp32`, hidden=1152, out_hidden=4096.
  Actual engine distribution must be recorded from the real process in the
  authorized ANE window.
- No audio tower or `audio_config`: `/props` must declare
  `modalities=[text,image,video]` and `audio={available:false,state:unavailable}`.
  Any audio-only, separate audio, messages audio, or
  `use_audio_in_video=true` request must reject with no partial embedding.
  Visual-only path on a muxed or silent video remains valid.
- Video-only or video+text flat requests are supported (ordered object arrays
  and explicit placeholder); mixed image+video, multiple videos, video+separate
  audio, remote URLs are rejected explicitly. The 9B official model card accepts
  mixed image+video sequences but that is outside this audio-less video ticket
  and existing engine capability boundary; it is recorded as an explicit
  rejection rather than a silent partial encode.
- All real engine, ane_trace and full FP32 reference runs require the exclusive
  resource window granted by lead; no engine or full-reference evidence claims
  are made before those runs complete.
