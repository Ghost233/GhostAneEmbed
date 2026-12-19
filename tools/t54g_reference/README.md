# T54g Omni-9B video / video-audio external acceptance tools

External acceptance tooling only. Nothing here is imported, linked or executed by `ghost-ane-embed` at runtime; the native engine has zero Python/ffmpeg dependency. The official reference is collected separately in the external acceptance venv (`/Volumes/外挂/cache/wemm-ref-venv/bin/python`: torch 2.14.1, transformers 5.11.0, Pillow, numpy, av, qwen_vl_utils). Derived from the T54f Omni-5B tools (`tools/t54f_reference/`) and T54e Omni-3B tools (`tools/t54e_reference/`, both left untouched for their original evidence); geometry and MRL dimensions are read from the checkpoint config / generated manifest, and the Omni-9B NFC-only 7-token template boundaries are asserted explicitly.

## Files

- `preflight_geometry.py` — processor-only 9B geometry/budget preflight (NO model weights and NO ANE). Loads only `AutoProcessor` and runs `prepare` on the 7 pure-video and 5 same-clip video/audio fixtures, checking official token counts, NFC 7-token boundary ids, frame order/PTS, rendered timestamps, 300 tokens/chunk, 8192 AV budget, audio group allocation, same-clip joint vs visual-only frame order and explicit multi-frame pixel identity. Small-memory offline check; does not produce reference vectors.
- `native_prompt_probe.cpp` — external offline CPU probe (no model weights, no ANE, no engine process) that renders the native video/joint templates, runs the native tokenizer and builds native 3-D MRoPE positions for all 12 preflight cases, comparing `input_ids`/`position_ids` token-for-token with the official processor output in `preflight-geometry.json`. Build/run command is in the file header.
- `collect_official.py` — official `tencent/WeMM-Embedding-Omni-9B` CPU FP32 reference collector. Collects 7 pure-video cases (`tools/wemm_video_reference/videos/`: path-video + explicit multi-frame equivalence, MRL seven dims `[64,128,256,512,1024,2048,4096]` on the text-appended case) and 5 same-clip joint-vs-visual cases (`tools/wemm_video_audio_reference/videos/`: 128-mel, 0.1 s/window = 300 audio tokens/chunk, 1c/300t and 66 s 3c/900t, float32 audio groups, 8192 budget, MRL seven dims on `va-motion-tone-only`). Optional `--pcm-control-video PATH --only va` localization control still works; control MOV generation is shared with `tools/t54e_reference/make_pcm_control.py`. Output includes read-only source snapshot, all shard hashes, model/processor versions and geometry.
- `run_acceptance.py` — starts the real `ghost-ane-embed` CLI process once and drives `/health`, `/props`, `/v1/models`, `POST /v1/embeddings`: 7 pure-video cases (path + data URI), MRL seven dims x 3 groups, 5 same-clip joint/visual cases with `use_audio_in_video=false` vs omitted, mixed batch, 10 HTTP 400 rejections (invalid MRL high dim = `output_dimension+1=4097`), recovery/text invariance, `ioreg -r -l -c H1xANELoadBalancer` during/after, raw response capture (`<prefix>.responses.json`), per-case latencies/peak RSS and a `performance_summary`/`service_log_summary` in `<prefix>.json`. `all_passed=false` / exit 1 when any strict 0.999 check fails. Terminates only its exact child PID (SIGTERM, then SIGKILL fallback).
- `verify_responses.py` — independent numpy-only re-check of saved raw responses vs official `.npz` references: finite, dimension, L2 norm error ≤0.005, cosine ≥0.999, token counts, single-vector output (one `data` item per request), path/data-URI and false/omitted vector identity, 8192 AV budget sum, `audio_tokens == chunks * tokens_per_audio_chunk`.
- `render_evidence.py` — renders `docs/evidence/t54g-omni-9b-video.md` from the raw report/compare/reference manifest/preflight JSON so every table quotes measured fields rather than hand-copied numbers.

## 9B geometry (from read-only config)

- `embedding_dimension=4096`, `mrl_dimensions=[64,128,256,512,1024,2048,4096]`, `max_frames=64`, `max_tokens=32768`, `max_audio_seconds=360`.
- `audio_config.second_per_window=second_stride=0.1`, `num_mel_bins=128`, `max_source_positions=1500` → `tokens_per_chunk=300`; official `VideoAudioPolicy.tokens_per_audio_chunk = 30 * round(1/0.1) = 300`.
- Joint AV budget: `audio_tokens=chunks*300`, `visual_tokens=8192-audio_tokens`, `groups=(frames+1)//2`, `max_pixels=min(512*32*32, visual_tokens*1024//groups)`. Audio group split uses `second_per_grid_t = 2/fps`, `second = second_per_grid_t / 0.1` in float32 before floor.
- **Omni-9B NFC-only template boundary (7 protected tokens)**: `tokenizer.json` is NFC-only and preserves the rendered prompt's leading/trailing newline token 198. Official `input_ids` for every video and joint prompt start with `[198, 248045, 846, 198]` and end with `[248046, 198, 248077]` (4-token prefix + 3-token suffix). The native renderer already emits the leading/trailing newline, `plan_wemm_media_run` detects this 7-token layout, and the native probe asserts token-for-token equality including these boundaries.
- Vision tower 27×1152 (16 heads, head_dim 72, ffn 4304) → merger 4608→4608→4096, 333 tensors; audio tower Whisper 32×1280 + 2-layer Q-Former (hidden 4104, ffn 12288, out 4096) → 4096, 544 tensors. Both media towers run CPU FP32 on the real service; the 32-layer text trunk uses private ANE (`ane-fp16+cpu-fp32`), while the 24 GDN + 8 attention CPU FP32 auxiliary path remains as recorded by T52c.
- The 64-frame overflow fixtures have an official timestamp-finalization quirk: visual-only pure prompts resolve duplicate template timestamps sequentially and can reorder later blocks, while the joint prompt keeps the sequential resolved order. Preflight records `same_clip_rendered_timestamps_equal` and the native probe matches each official stream token-for-token.

## Reproduce (external venv; full reference + real service need exclusive memory/ANE window)

```bash
PY=/Volumes/外挂/cache/wemm-ref-venv/bin/python
MODEL=/Volumes/外挂/cache/wemm-embedding-omni-9B-official
OUT=/Volumes/外挂/cache/ghostane-t54g-omni-9b-video-cache
export HOME=$OUT/home CFFIXED_USER_HOME=$OUT/home TMPDIR=$OUT/tmp HF_HOME=$OUT/hf-home HF_MODULES_CACHE=$OUT/hf-modules PYTHONDONTWRITEBYTECODE=1
mkdir -p $HOME $TMPDIR $HF_HOME $HF_MODULES_CACHE

# 0) Processor-only preflight (no weights, no ANE, small memory)
$PY -B tools/t54g_reference/preflight_geometry.py --model-dir $MODEL --out $OUT/preflight-9b-geometry.json
# 0b) Native prompt/token/position parity against that preflight
/usr/bin/c++ -std=c++20 -O2 -I src tools/t54g_reference/native_prompt_probe.cpp -o /tmp/t54g_native_prompt_probe build/libghostane_core.a \
  -framework Accelerate -framework AudioToolbox -framework AVFoundation -framework CoreMedia -framework CoreVideo \
  -framework CoreFoundation -framework CoreGraphics -framework CoreML -framework Foundation -framework ImageIO \
  -framework IOSurface /Library/Developer/CommandLineTools/SDKs/MacOSX.sdk/usr/lib/libicucore.tbd \
  /Library/Developer/CommandLineTools/SDKs/MacOSX.sdk/usr/lib/libz.tbd
/tmp/t54g_native_prompt_probe --preflight $OUT/preflight-9b-geometry.json --tokenizer $MODEL/tokenizer.json

# 1) Official CPU FP32 reference (full 9B weights in RAM; dedicated memory window)
$PY -B tools/t54g_reference/collect_official.py --model-dir $MODEL --out-dir $OUT/references-9b-video

# 2) Real service acceptance (exclusive ANE window)
$PY -B tools/t54g_reference/run_acceptance.py --binary ./build/ghost-ane-embed --model-dir $MODEL \
  --reference-dir $OUT/references-9b-video --pure-videos-dir tools/wemm_video_reference/videos \
  --va-videos-dir tools/wemm_video_audio_reference/videos --cache-dir $OUT/ane-cache \
  --home-dir $OUT/home --tmp-dir $OUT/tmp --out-dir docs/evidence --prefix t54g-omni-9b-video

# 3) Independent numpy re-check
$PY -B tools/t54g_reference/verify_responses.py --responses docs/evidence/t54g-omni-9b-video.responses.json \
  --reference-dir $OUT/references-9b-video --report docs/evidence/t54g-omni-9b-video.compare.json

# 4) Render evidence markdown from the raw artifacts
$PY -B tools/t54g_reference/render_evidence.py --manifest docs/evidence/t54g-omni-9b-video.reference-manifest.json \
  --report docs/evidence/t54g-omni-9b-video.json --compare docs/evidence/t54g-omni-9b-video.compare.json \
  --preflight docs/evidence/t54g-omni-9b-video.preflight-geometry.json --out docs/evidence/t54g-omni-9b-video.md
```

Full input/expected/actual evidence is recorded in `docs/evidence/t54g-omni-9b-video.md` and its companion JSON files.
