# T54a2 Cross-Model Multimodal Context Boundary Reference Collector

External acceptance harness for issue #78 (`[T54a2]`). It drives the compiled
`ghost-ane-embed` binary strictly over its public CLI/HTTP interface using
read-only model sources, isolated `HOME`/`CFFIXED_USER_HOME`/`TMPDIR`, private
cache directories, and exact-PID `SIGTERM` shutdown.

## Usage

```bash
HOME=/tmp/ghostane-t54a2-home CFFIXED_USER_HOME=/tmp/ghostane-t54a2-home TMPDIR=/tmp/ghostane-t54a2-tmp \
  /Volumes/外挂/cache/wemm-ref-venv/bin/python tools/t54a2_reference/collect_evidence.py \
  --exe build/ghost-ane-embed \
  --suite all
```

## Tolerances & Notes

- Cosine vs official PyTorch FP32 reference: `>= 0.999` for both models.
- L2 norm tolerance: `1e-3` for EmbeddingGemma 2 (FP32 L2-normalized) and `1e-2` for WeMM-Embedding-Omni-0.9B (`bf16_prefix` rounding; official reference norms deviate up to ~`3e-3`).
- WeMM media-only / media-first prompts carry a 2-token `<|im_start|>user` prefix (Qwen `added_tokens` `lstrip=true` absorbs newline before `<|vision_start|>`/`<|audio_start|>`); text-leading prompts carry the 3-token `<|im_start|>user\n` prefix.
- `bucket-512-upper` in `tools/gemma_multi_image_reference/references/google-embeddinggemma-2/multi_image_cases.json` stores placeholder `parts`; the collector splits `prompt` on `<|image|>` with `image_files`.
- Verified result: **112/112 PASS** (see `docs/evidence/t54a2-cross-model-media-context.{json,md}`).

## Outputs under `docs/evidence/`

- `t54a2-cross-model-media-context.json`
- `t54a2-cross-model-media-context.md`
- `t54a2-cross-model-media-context-{gemma,wemm}-*.service.log`
- `t54a2-cross-model-media-context-ane-ioreg-{gemma,wemm}-{H1xANELoadBalancer,H11ANEIn}.txt`
