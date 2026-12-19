# T54e Omni-3B video / video-audio external acceptance tools

External acceptance tooling only. Nothing here is imported, linked or executed by `ghost-ane-embed` at runtime; the native engine has zero Python/ffmpeg dependency. The official reference is collected separately in the external acceptance venv (`/Volumes/外挂/cache/wemm-ref-venv/bin/python`: torch 2.14.1, transformers 5.11.0, Pillow, numpy, av, qwen_vl_utils).

## Files

- `collect_official.py` — official `tencent/WeMM-Embedding-Omni-3B` CPU FP32 reference collector. Collects 7 pure-video cases (`tools/wemm_video_reference/videos/`: path-video + explicit multi-frame equivalence, MRL 6 dims on the text-appended case) and 5 same-clip joint-vs-visual cases (`tools/wemm_video_audio_reference/videos/`: 128-mel, 1c/150t and 66s 3c/450t, float32 audio groups, 8192 budget, MRL 6 dims on `va-motion-tone-only`). Optional `--only va --pcm-control-video PATH` also collects the 16 kHz mono PCM localization control; output goes to a separate `--out-dir`.
- `run_acceptance.py` — starts the real `ghost-ane-embed` CLI process once and drives `/health`, `/props`, `/v1/models`, `POST /v1/embeddings`: 7 pure-video cases (path + data URI), MRL 6 dims x 3 groups, 5 same-clip joint/visual cases with `use_audio_in_video=false` vs omitted, optional PCM localization control (`--pcm-reference-dir`, `--pcm-control-video`), mixed batch, 10 HTTP 400 rejections, recovery/text invariance, `ioreg -r -l -c H1xANELoadBalancer` during/after, raw response capture (`<prefix>.responses.json`) and exact-child-PID SIGTERM cleanup. `all_passed=false` / exit 1 when any strict 0.999 check fails (original AAC chord-gradient joint 0.99882220 is retained as FAIL).
- `verify_responses.py` — independent numpy-only re-check of saved raw responses vs official `.npz` references (finite, dimension, L2 norm error ≤0.005, cosine ≥0.999, token counts, path/data-URI and false/omitted vector identity, AV budget sum, optional PCM control).
- `make_pcm_control.py` — builds `chord_pcm16k_mono_control.mov` from the original AAC chord-gradient MP4: exact H.264 stream copy + official PyAV-resampled 16 kHz mono waveform quantized to `pcm_s16le`. PCM control is ONLY for localizing the original AAC sample; it does not replace the original format acceptance result.
- `offline_chord_probe.cpp` — external offline CPU probe (no ANE): decodes one joint fixture, dumps native audio samples/features/pixels and measures isolated CPU FP32 audio/vision tower outputs on official vs native frontend tensors. Build command is in the file header.
- `analyze_chord_official.py` — offline official Omni-3B CPU FP32 model attribution: runs the official model on official inputs, native audio only, native pixels only, and both native frontend inputs; saves cosines, vectors npz and timings.

## Reproduce (external venv; private ANE exclusive window only for `run_acceptance.py`)

```bash
PY=/Volumes/外挂/cache/wemm-ref-venv/bin/python
MODEL=/Volumes/外挂/cache/wemm-embedding-omni-3B-official
OUT=/Volumes/外挂/cache/ghostane-t54e-cache
export HOME=/tmp/ghostane-t54e-home CFFIXED_USER_HOME=/tmp/ghostane-t54e-home TMPDIR=/tmp/ghostane-t54e-tmp

$PY -B tools/t54e_reference/collect_official.py --model-dir $MODEL --out-dir $OUT/references-3b-video
$PY -B tools/t54e_reference/make_pcm_control.py --source-video tools/wemm_video_audio_reference/videos/video_chord_gradient_4s.mp4 --out-video $OUT/videos/chord_pcm16k_mono_control.mov --out-meta $OUT/videos/chord_pcm16k_mono_control.meta.json
$PY -B tools/t54e_reference/collect_official.py --model-dir $MODEL --out-dir $OUT/references-3b-video-pcm-control --only va --pcm-control-video $OUT/videos/chord_pcm16k_mono_control.mov

# Exclusive ANE window only:
$PY -B tools/t54e_reference/run_acceptance.py --binary ./build/ghost-ane-embed --model-dir $MODEL \
  --reference-dir $OUT/references-3b-video --pure-videos-dir tools/wemm_video_reference/videos \
  --va-videos-dir tools/wemm_video_audio_reference/videos --cache-dir $OUT/ane-cache \
  --home-dir /tmp/ghostane-t54e-home --tmp-dir /tmp/ghostane-t54e-tmp --out-dir docs/evidence --prefix t54e-omni-3b-video \
  --pcm-reference-dir $OUT/references-3b-video-pcm-control --pcm-control-video $OUT/videos/chord_pcm16k_mono_control.mov
$PY -B tools/t54e_reference/verify_responses.py --responses docs/evidence/t54e-omni-3b-video.responses.json \
  --reference-dir $OUT/references-3b-video --pcm-reference-dir $OUT/references-3b-video-pcm-control \
  --report docs/evidence/t54e-omni-3b-video.compare.json
```

Full input/expected/actual evidence and three-way attribution (pixel / AAC resampling / ANE trunk execution) are in `docs/evidence/t54e-omni-3b-video.md` and its companion JSON files.

## T54e candidate decode regression (video-track stereo only)

- `tests/wemm_video_audio_decode_tests.cpp` / CTest `wemm_video_audio_decode` is the offline CPU regression for `decode_video_audio_source` and `decode_wemm_video_audio_source` (no model, no ANE).
- `golden/` holds the committed float32 16 kHz mono reference waveforms and SHA-256 manifest; `fixtures/` holds the 6-channel 16 kHz fallback, 16 kHz stereo and 48 kHz stereo PCM MOV fixtures.
- The candidate is scoped to stereo video-container tracks in `src/audio_decode.mm::decode_video_audio_source`: native-rate stereo float PCM -> explicit equal-power `1/sqrt(2)*(L+R)` mono downmix -> AudioToolbox mono `AudioConverter` to 16 kHz (Mastering complexity, quality 127 best-effort), streamed in 4096-frame chunks. Standalone audio, 16 kHz mono, mono non-16k and >2-channel video tracks keep the existing `read_ext_audio_pcm` behavior.
- Candidate offline evidence (pre-fix baseline evidence remains untouched): `docs/evidence/t54e-omni-3b-video.candidate-{offline-chord.json,attribution-aac.json,regression.txt,ctest.txt}`. Real-service rerun and independent numpy verification passed: original AAC joint cosine 0.99922174, 7/7 pure video, 5/5 video-audio and 18/18 MRL; original failure records remain unchanged.
