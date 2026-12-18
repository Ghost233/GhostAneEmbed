# T40 WeMM 0.9B vision reference and evidence tools

External acceptance tooling only. Nothing here is imported, linked or executed by
`ghost-ane-embed` at runtime; the native engine has zero Python dependency.
The official reference is collected separately in a Python venv with
torch + transformers==5.11.0 + Pillow + numpy (see the T19/T23 reference README).

## Files

- `make_images.py` — regenerates the five deterministic fixture images in `images/`:
  96x96 square PNG, wide 640x240 JPEG 4:4:4 quality 100 (smooth low-frequency
  content), 180x480 portrait WebP lossless, asymmetric 333x197 WebP lossless,
  and a larger 1024x448 PNG.
- `generate_reference.py` — external official PyTorch FP32 CPU reference. Uses
  the checkpoint AutoProcessor to render the native WeMM template,
  tokenize/preprocess each sample, and run the official model forward. Saves
  per-case `<id>.npz` arrays `final` [1024], `image_embeds` [merged_tokens,1024],
  `pixel_values` [patches,1536], `position_ids` [3,L], plus `manifest.json`
  with input ids, positions, hashes and versions.
- `collect_evidence.py` — launches the real native binary via its CLI and drives
  only its HTTP endpoints. Records cold/warm cache startups, `/props` and
  `/v1/models`, local-path and data-URI responses, per-case reference metrics,
  latency samples, explicit 400 rejections and recovery, and logs.
- `compare_vectors.py` — independent numpy-only comparison of saved real HTTP
  responses against the official reference vectors (finite, 1024-d, norm,
  cosine >= 0.999, path/data-URI byte identity, token usage).
- `service_trace_workload.py` — real multimodal service workload for external
  `build/ane_trace` IOReport tracing.

## Reproduce

Use any paths for the read-only model/reference/venv; nothing is hardcoded in
CMake or engine source. Example (external venv python only for collection):

```bash
PY=/path/to/wemm-ref-venv/bin/python
MODEL=/path/to/WeMM-Embedding-Omni-0.9B
$PY tools/wemm_vision_reference/make_images.py
HF_HOME=/path/to/writable/hf-home $PY tools/wemm_vision_reference/generate_reference.py \
  --model-dir "$MODEL" --out-dir tools/wemm_vision_reference/references/WeMM-Embedding-Omni-0.9B-vision

$PY -B tools/wemm_vision_reference/collect_evidence.py \
  --binary ./build/ghost-ane-embed --model-dir "$MODEL" \
  --reference-dir tools/wemm_vision_reference/references/WeMM-Embedding-Omni-0.9B-vision \
  --images-dir tools/wemm_vision_reference/images \
  --work-dir /path/to/writable/cache-and-evidence-work \
  --out-dir docs/evidence --prefix t40-wemm-vision --samples 11

$PY -B tools/wemm_vision_reference/compare_vectors.py \
  --responses docs/evidence/t40-wemm-vision.responses.json \
  --reference-dir tools/wemm_vision_reference/references/WeMM-Embedding-Omni-0.9B-vision
```

CTest integration (no Python; reads only the read-only official checkpoint and
the checked-in references; skips with code 77 when model dir is empty):

```bash
cmake -S . -B build -DWEMM_MODEL_DIR="$MODEL" \
  -DWEMM_VISION_TEST_CACHE_DIR=/path/to/writable/prepared-cache
cmake --build build -j
./build/wemm_vision_tests
./build/wemm_vision_blackbox_tests ./build/ghost-ane-embed "$MODEL" \
  tools/wemm_vision_reference/references/WeMM-Embedding-Omni-0.9B-vision \
  tools/wemm_vision_reference/images /path/to/writable/prepared-cache
```

## Notes

- Reference forward is official FP32 CPU; official projected image embeddings
  are captured from `model.model.visual.merger` output hooks, final vectors from
  `model(**inputs, dimension=1024)`.
- Lossless PNG/WebP decode bit-exactly on Apple ImageIO and Pillow, so native
  preprocessing pixel values match the official processor exactly. JPEG decoder
  IDCT/chroma rounding differs slightly between Apple ImageIO and libjpeg; the
  smooth high-quality JPEG fixture keeps the final embedding cosine >= 0.999.
- The native vision tower/merger/projector executes on CPU FP32 (Accelerate
  cblas_sgemm + scalar math). The 24-layer text trunk executes on the private
  ANE for every multimodal request (64-token stateful chunks, same 96 kernels).
