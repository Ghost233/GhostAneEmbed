# T16c reference and evidence harness (external only)

The native engine has zero Python runtime dependency. These scripts are the
offline reference and black-box evidence harness for EmbeddingGemma 2 UD
(Unsloth Dynamic) mixed-precision GGUF import.

## Read-only test sources (outside the repository)

- `/Volumes/外挂/cache/gemma-gguf-ud/embeddinggemma-2-UD-Q4_K_XL.gguf` (Unsloth)
- `/Volumes/外挂/cache/gemma-gguf-ud/embeddinggemma-2-UD-Q5_K_XL.gguf` (Unsloth)
- `/Volumes/外挂/cache/gemma-gguf-ud/embeddinggemma-2-UD-Q6_K_XL.gguf` (Unsloth; includes a BF16 graph tensor)
- `/Volumes/外挂/cache/gemma-gguf-ud/embeddinggemma-2-UD-IQ4_K_XL.gguf` (external llama-quantize Q4_K_M mix with IQ4_NL 48 / IQ4_XS 24 / Q6_K 13 / Q4_K 133 / F16 1 / F32 194 and an imatrix recipe marker)

The first three are downloaded read-only from `unsloth/embeddinggemma-2-GGUF`.
The fourth is generated externally with the local llama-quantize binary:

    Q='/Users/ghost233/Library/Application Support/GhostModelDeck/engines/llama.cpp/v1.1.1/llama-quantize'
    F16=/Volumes/外挂/lmstudio/models/unsloth/embeddinggemma-2-GGUF/embeddinggemma-2-F16.gguf
    "$Q" --tensor-type attn_v=IQ4_XS --tensor-type attn_q=IQ4_NL --tensor-type attn_output=IQ4_NL \
      --override-kv 'quantize.imatrix.entries_count=int:216' \
      --override-kv 'quantize.imatrix.chunks_count=int:230' \
      "$F16" /Volumes/外挂/cache/gemma-gguf-ud/embeddinggemma-2-UD-IQ4_K_XL.gguf Q4_K_M 4
    chmod a-w /Volumes/外挂/cache/gemma-gguf-ud/*.gguf

Never write to these sources; the harness and tests only open them read-only.

## Same-source CPU FP32 references

`generate_ud_reference.py` independently parses the GGUF container with NumPy,
dequantizes every tensor per its actual type (F32/F16/BF16/Q8_0/Q2_K..Q6_K and
IQ4_NL/IQ4_XS), loads the official `google/embeddinggemma-2` text model in FP32
on CPU, and records 9 native + MRL 128/256/512/768 vectors plus comparison with
the pinned official high-precision reference (recorded only, gate is same-source
CPU FP32 cosine >= 0.995).

    /Volumes/外挂/cache/gemma-ref-venv/bin/python -B tools/t16c_reference/generate_ud_reference.py \
      --gguf /Volumes/外挂/cache/gemma-gguf-ud/embeddinggemma-2-UD-Q4_K_XL.gguf \
      --model-dir /Volumes/外挂/cache/gemma-official/google-embeddinggemma-2 \
      --out-dir tools/t16c_reference/references/ud_q4_k_xl --label UD-Q4_K_XL

The same command is used for `ud_q5_k_xl`, `ud_q6_k_xl`, and `ud_iq4_k_xl`.

## IQ4 golden vectors

`tests/t16c_iq4_golden.h` is produced independently by the llama.cpp libggml
reference quantizers/dequantizers (`quantize_row_iq4_nl_ref` /
`quantize_row_iq4_xs_ref` and `dequantize_row_iq4_nl` /
`dequantize_row_iq4_xs`), not by the native decoder:

    /Volumes/外挂/cache/gemma-ref-venv/bin/python -B tools/t16c_reference/generate_iq4_golden.py \
      --libggml '/Users/ghost233/Library/Application Support/GhostModelDeck/engines/llama.cpp/v1.1.1/libggml-base.dylib'

## Real-process black-box and evidence collection (ANE window only)

Only run after the lead grants an exclusive ANE window with `【ZERO_ANE_PROCS GO】`.
The collector drives one real `ghost-ane-embed` process at a time, cold and warm
per source, captures /props, cache manifest, conversion report, same-source and
official vectors, tokenizer endpoints, a 60-request workload, IOKit attribution,
and derived-copy rejection diagnostics.

    mkdir -p /tmp/ghostane-t16c-home /tmp/ghostane-t16c-tmp
    HOME=/tmp/ghostane-t16c-home CFFIXED_USER_HOME=/tmp/ghostane-t16c-home TMPDIR=/tmp/ghostane-t16c-tmp \
      /Volumes/外挂/cache/gemma-ref-venv/bin/python -B tools/t16c_reference/collect_evidence.py \
      --exe build/ghost-ane-embed \
      --source UD-Q4_K_XL ud_q4_k_xl /Volumes/外挂/cache/gemma-gguf-ud/embeddinggemma-2-UD-Q4_K_XL.gguf tools/t16c_reference/references/ud_q4_k_xl \
      --source UD-Q5_K_XL ud_q5_k_xl /Volumes/外挂/cache/gemma-gguf-ud/embeddinggemma-2-UD-Q5_K_XL.gguf tools/t16c_reference/references/ud_q5_k_xl \
      --source UD-Q6_K_XL ud_q6_k_xl /Volumes/外挂/cache/gemma-gguf-ud/embeddinggemma-2-UD-Q6_K_XL.gguf tools/t16c_reference/references/ud_q6_k_xl \
      --source UD-IQ4_K_XL ud_iq4_k_xl /Volumes/外挂/cache/gemma-gguf-ud/embeddinggemma-2-UD-IQ4_K_XL.gguf tools/t16c_reference/references/ud_iq4_k_xl \
      --cache-root /Volumes/外挂/cache/ghostane-t16c-cache --out-dir docs/evidence
    /Volumes/外挂/cache/gemma-ref-venv/bin/python -B tools/t16c_reference/render_report.py

The automated real-process regression is the `gemma_ud_mixed_blackbox` CTest
entry (same four sources and reference directories; run only inside the granted
ANE window).
