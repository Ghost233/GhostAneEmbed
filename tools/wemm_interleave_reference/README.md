# T43b WeMM-Embedding-Omni-0.9B interleaved image/audio/text evidence tooling

External acceptance tooling only. The native engine (`ghost-ane-embed`) never
imports or launches Python, ffmpeg or any network client; these scripts
generate official CPU FP32 references, collect evidence from the real native
binary over its CLI/HTTP surface, independently re-check vectors with numpy,
and drive a real interleaved workload for external IOReport sampling.

- `generate_reference.py`: loads the read-only official checkpoint with its own
  `WeMMEmbeddingOmniProcessor` and a pure FP32 CPU PyTorch model. Each case is
  one conversation value with `<image>`/`<audio>` markers in final order and
  the ordered media list. Mixed image+audio samples use the official mixed
  processor path (`enable_audio_timestamps=False`, audio blocks without
  timestamp tokens); all-audio samples use the official standalone audio path
  (`enable_audio_timestamps=True`, per-source 5-second grouping from 0.0).
  Saves per-case `final` [1024] and concatenated `audio_features` in `.npz`,
  plus manifest `input_ids`, `position_ids[3,1,L]`, image grids, audio token
  lengths, block order and source/fixture hashes in
  `references/WeMM-Embedding-Omni-0.9B-interleave/`.
- `collect_evidence.py`: starts the real native binary via CLI and records
  cold/warm cache startup, /props//v1/models, all cases × local path/data URI,
  official cosine, MRL 64..1024, messages single groups (native parts and
  OpenAI `input_audio`/`image_url`), nested message batches (one vector per
  group), explicit rejections, recovery, latency samples, per-request device
  and timing logs, and hashes.
- `compare_vectors.py`: independent numpy re-check of saved HTTP responses
  against official references (finite, 1024-d, L2 norm, cosine ≥ 0.999, usage,
  path==data-URI byte equality, MRL direction cosine, messages equality and
  nested-batch per-group index/vector/usage).
- `service_trace_workload.py`: real native interleaved image/audio/text
  workload (alternating positive/negative media order) for external `ane_trace`
  IOReport sampling.
- `ioreg_probe.py`: starts a warm real native service, sends three interleaved
  requests (image-text-audio, audio-text-image, two-image) while the process is
  alive, captures external `ioreg -l -w0 -r -c H1xANELoadBalancer` /
  `H11ANEIn` snapshots and SIGTERMs the exact recorded PID.

Optional missing-modality probes: `collect_evidence.py` accepts
`--without-audio-model-dir` and `--without-vision-model-dir`. Pass external CoW
clones of the read-only official checkpoint whose `model.safetensors` JSON
header tensor-name prefixes `"model.audio.` / `"model.visual.` have been
renamed in place at equal byte length (source directory untouched). The probes
verify honest `/props` modality lists, explicit HTTP 501 for a mixed
image+audio request with no partial data, and recovery of the remaining
modality (image-only or audio+text).

Fixtures are reused from the repository's existing base-format assets:
`tools/wemm_vision_reference/images/{square_gradient_96x96.png,wide_landscape_640x240.jpg}`
and `tools/wemm_audio_reference/audio/{tone440_0.8s.wav,chord_1.6s.wav}`.

Example commands (external venv paths are machine-local and never compiled
into the engine):

```bash
HF_HOME=/path/to/writable/hf-home /path/to/wemm-ref-venv/bin/python -B \
  tools/wemm_interleave_reference/generate_reference.py \
  --model-dir /path/to/WeMM-Embedding-Omni-0.9B-official \
  --out-dir tools/wemm_interleave_reference/references/WeMM-Embedding-Omni-0.9B-interleave

/path/to/wemm-ref-venv/bin/python -B \
  tools/wemm_interleave_reference/collect_evidence.py --binary ./build/ghost-ane-embed \
  --model-dir /path/to/WeMM-Embedding-Omni-0.9B-official \
  --reference-dir tools/wemm_interleave_reference/references/WeMM-Embedding-Omni-0.9B-interleave \
  --images-dir tools/wemm_vision_reference/images \
  --audio-dir tools/wemm_audio_reference/audio \
  --work-dir /path/to/writable/ghostane-t43b-evidence-work \
  --out-dir docs/evidence --prefix t43b-wemm-omni-interleave --samples 5 --long-samples 2

/path/to/wemm-ref-venv/bin/python -B tools/wemm_interleave_reference/compare_vectors.py \
  --responses docs/evidence/t43b-wemm-omni-interleave.responses.json \
  --reference-dir tools/wemm_interleave_reference/references/WeMM-Embedding-Omni-0.9B-interleave \
  --report docs/evidence/t43b-wemm-omni-interleave.compare.json

./build/ane_trace --interval 50 --idle-ms 300 \
  --output docs/evidence/t43b-wemm-omni-interleave.trace-workload.json -- \
  /path/to/wemm-ref-venv/bin/python -B tools/wemm_interleave_reference/service_trace_workload.py \
  --exe ./build/ghost-ane-embed --model-dir /path/to/WeMM-Embedding-Omni-0.9B-official \
  --cache-dir /path/to/writable/cache \
  --reference-dir tools/wemm_interleave_reference/references/WeMM-Embedding-Omni-0.9B-interleave \
  --images-dir tools/wemm_vision_reference/images --audio-dir tools/wemm_audio_reference/audio \
  --log docs/evidence/t43b-wemm-omni-interleave.trace-workload.log --requests 8 --ready-idle-ms 1000
```

CTest integration skips with exit code 77 when the read-only official checkpoint
or checked-in reference artifacts are absent:

```bash
cmake -S . -B build -DWEMM_MODEL_DIR=/path/to/WeMM-Embedding-Omni-0.9B-official \
  -DWEMM_INTERLEAVE_TEST_CACHE_DIR=/path/to/writable/prepared-cache
cmake --build build -j
./build/wemm_interleave_tests
./build/interleaved_media_http_tests
HOME=/tmp/ghostane-t43b-home CFFIXED_USER_HOME=/tmp/ghostane-t43b-home TMPDIR=/tmp/ghostane-t43b-tmp \
  GHOSTANE_WEMM_INTERLEAVE_OFFLINE_ONLY=1 ./build/wemm_interleave_blackbox_tests \
  ./build/ghost-ane-embed /path/to/model-dir \
  tools/wemm_interleave_reference/references/WeMM-Embedding-Omni-0.9B-interleave \
  tools/wemm_vision_reference/images tools/wemm_audio_reference/audio
```
