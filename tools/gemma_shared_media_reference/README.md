# T38 shared media reference

External acceptance-only tools for the official `google/embeddinggemma-2` shared-media
reference vectors. The engine runtime never invokes Python, PyTorch, PyAV or
soundfile.

- `generate_reference.py` drives the official `EmbeddingGemma2Processor` and
  `AutoModel` in FP32 on CPU with image + audio + video + text in one embedding
  sample, plus audio-in-video and explicit media-order cases. It writes
  `references/google-embeddinggemma-2/shared_media_cases.json` (10 cases:
  image+audio+text full/truncated/protected-only, image+audio+video auto and
  explicit order, audio+video, use_audio_in_video, audio-only embed_64, and
  long text routing to winp1536_b512) with paired placeholder counts,
  evaluated row counts and 768/512/256/128-d official reference vectors.
- `videos/video_motion_tone_audio_2s.mov` is a committed 64x64 / 5 fps / 2 s
  synthetic H.264 video with a 16 kHz mono PCM 440 Hz tone audio track generated
  with ffmpeg (external fixture authoring only; no ffmpeg at engine runtime).
