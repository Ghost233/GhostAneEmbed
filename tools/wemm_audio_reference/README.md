# T41 WeMM-Embedding-Omni-0.9B audio reference tooling

External acceptance tooling only. The native engine (`ghost-ane-embed`) never
imports or launches Python; these scripts generate deterministic fixtures and
official PyTorch FP32 references, collect real-service evidence, and
independently re-check response vectors with numpy.

- `make_audio.py` writes deterministic 16 kHz mono PCM16 synthetic WAVs to
  `audio/`. `audio/speech.wav` is the static real-speech fixture copied from
  the repository's existing T36 fixture `tools/gemma_audio_reference/audio/speech.wav`.
- `generate_reference.py` loads the read-only official checkpoint with the
  checkpoint's own `WeMMEmbeddingOmniProcessor` and an FP32 CPU PyTorch model,
  then stores per-case official `input_ids`, `position_ids`, `audio_feature`
  (`[chunks,80,3000]`), audio-tower/projector output (`audio_embeds`
  `[chunks,150,1024]`) and final 1024-d embedding in
  `references/WeMM-Embedding-Omni-0.9B-audio/`.
- `collect_evidence.py` starts the real native service through its CLI and
  drives `/health`, `/props`, `/v1/models`, `POST /v1/embeddings` (local path,
  data URI, rejections, recovery) for cold and warm cache runs.
- `compare_vectors.py` re-checks response vectors (finite, 1024-d, L2 norm,
  cosine >= 0.9999 vs official FP32, path/data-URI byte equality).
- `service_trace_workload.py` drives repeated real audio requests for external
  `ane_trace` IOReport sampling.

Example commands (external venv paths are machine-local, never compiled into
the engine):

```bash
python3 tools/wemm_audio_reference/make_audio.py
HF_HOME=/Volumes/外挂/cache/hf-home /Volumes/外挂/cache/wemm-ref-venv/bin/python \
  tools/wemm_audio_reference/generate_reference.py \
  --model-dir /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official \
  --out-dir tools/wemm_audio_reference/references/WeMM-Embedding-Omni-0.9B-audio
```
