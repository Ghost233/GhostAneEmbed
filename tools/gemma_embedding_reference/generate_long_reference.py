#!/usr/bin/env python3
"""Generate official BF16/FP32 PyTorch reference vectors for T07 length buckets.

External acceptance-side tooling only: the compiled engine never depends on Python.
Every case uses raw text made of repeated " cat" tokens plus the official
<bos>/<eos> post-processor so the evaluated token count hits an exact bucket
lower or upper boundary (2 + content tokens).
"""

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

from generate_reference import EXPECTED_FILES, EXPECTED_MODEL_ID, EXPECTED_REVISION, sha256_file, verify_sources

BUCKETS = [
    ("embed_64", 64),
    ("embed_128", 128),
    ("embed_256", 256),
    ("embed_512", 512),
    ("embed_768", 768),
    ("embed_1024", 1024),
    ("embed_1280", 1280),
    ("winp1536_b512", 1536),
    ("winp2048_b512", 2048),
    ("winl3072_b512", 3072),
    ("winl4096_b512", 4096),
    ("winl6144_b512", 6144),
    ("winl8192_b512", 8192),
]
OVERFLOW_TOKENS = 8302  # 2 special tokens + 8300 repeated " cat" content tokens


def boundary_cases():
    cases = []
    previous = 1
    for function, tokens in BUCKETS:
        lower = previous + 1
        for label, count in (("lower", lower), ("upper", tokens)):
            if function == "embed_64" and label == "lower":
                # A tokenizer with add_special=true always emits bos+eos, so the
                # smallest feasible real input for this bucket is 2 tokens.
                count = 2
            cases.append({
                "id": f"{function}-{label}-{count}",
                "bucket_function": function,
                "bucket_tokens": tokens,
                "boundary": label,
                "target_token_count": count,
            })
        previous = tokens
    return cases


def text_for_content_tokens(content_tokens: int) -> str:
    return " cat" * content_tokens


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, help="Read-only official google/embeddinggemma-2 directory")
    parser.add_argument("--out-dir", default=str(Path(__file__).resolve().parent / "references" / "google-embeddinggemma-2"))
    args = parser.parse_args()
    model_dir = Path(args.model_dir).resolve()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    source = verify_sources(model_dir)

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    import torch
    import transformers
    from transformers import AutoModel, AutoTokenizer

    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    if config.get("model_type") != "embedding_gemma2" or config.get("architectures") != ["EmbeddingGemma2Model"]:
        raise SystemExit(f"unexpected official config: {config.get('model_type')} {config.get('architectures')}")
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    bos_id, eos_id = tokenizer.bos_token_id, tokenizer.eos_token_id
    if (bos_id, eos_id) != (2, 1):
        raise SystemExit(f"unexpected special token ids: bos={bos_id} eos={eos_id}")

    torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
    model = AutoModel.from_pretrained(str(model_dir), dtype=torch.float32, local_files_only=True)
    model.eval()

    def embed_for_ids(token_ids):
        if len(token_ids) > 8192:
            raise SystemExit(f"official reference cannot evaluate {len(token_ids)} tokens (max 8192)")
        with torch.no_grad():
            input_ids = torch.tensor([token_ids], dtype=torch.long)
            hidden = model(input_ids=input_ids).last_hidden_state.float()
            pooled = hidden[0].mean(dim=0)
            norm = torch.linalg.vector_norm(pooled)
            embedding = (pooled / norm).tolist()
        if len(embedding) != 768 or not all(isinstance(v, float) and abs(v) < 1e6 for v in embedding):
            raise SystemExit("invalid reference embedding")
        return embedding

    cases = []
    timings = {}
    for spec in boundary_cases():
        target = spec["target_token_count"]
        text = text_for_content_tokens(target - 2)
        content_ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        token_ids = [bos_id] + content_ids + [eos_id]
        if len(token_ids) != target:
            raise SystemExit(f"case {spec['id']} tokenized to {len(token_ids)} tokens, expected {target}")
        if content_ids != [5866] * (target - 2):
            raise SystemExit(f"case {spec['id']} content ids are not repeated token 5866")
        started = time.perf_counter()
        embedding = embed_for_ids(token_ids)
        timings[spec["id"]] = round((time.perf_counter() - started) * 1000.0, 2)
        case = dict(spec)
        case.update({
            "input": text,
            "input_type": "raw",
            "token_count": len(token_ids),
            "token_ids_pattern": "2, [5866] * (token_count - 2), 1",
            "embedding": embedding,
        })
        cases.append(case)
        print(f"  {case['id']}: tokens={case['token_count']} ref_ms={timings[spec['id']]}", flush=True)

    overflow_text = text_for_content_tokens(OVERFLOW_TOKENS - 2)
    overflow_content = tokenizer(overflow_text, add_special_tokens=False)["input_ids"]
    overflow_ids = [bos_id] + overflow_content + [eos_id]
    if len(overflow_ids) != OVERFLOW_TOKENS:
        raise SystemExit(f"overflow tokenized to {len(overflow_ids)} tokens")
    # Explicit service truncation policy for limit=8192: keep bos + first 8190
    # content tokens + eos. The resulting ids equal the embed_64..winl8192 upper
    # 8192-token boundary case, verified against a fresh official computation.
    trunc_limit = 8192
    truncated_ids = overflow_ids[: trunc_limit - 1] + [eos_id]
    if len(truncated_ids) != trunc_limit or truncated_ids[0] != bos_id or truncated_ids[-1] != eos_id:
        raise SystemExit("truncation policy produced an unexpected token sequence")
    started = time.perf_counter()
    truncated_embedding = embed_for_ids(truncated_ids)
    trunc_ref_ms = round((time.perf_counter() - started) * 1000.0, 2)
    upper_8192 = next(c for c in cases if c["bucket_function"] == "winl8192_b512" and c["boundary"] == "upper")
    max_diff = max(abs(a - b) for a, b in zip(truncated_embedding, upper_8192["embedding"]))
    if max_diff != 0.0:
        raise SystemExit(f"truncated reference differs from 8192 upper boundary reference: max_diff={max_diff}")
    print(f"  truncation-8192: original_tokens={len(overflow_ids)} evaluated={len(truncated_ids)} ref_ms={trunc_ref_ms}", flush=True)

    reference = {
        "format": "gemma-embedding-long-reference/1",
        "model": {"id": EXPECTED_MODEL_ID, "revision": EXPECTED_REVISION, "license": "Apache-2.0"},
        "input_hashes": source,
        "reference": {
            "profile": "official-pytorch-fp32-cpu",
            "precision": "FP32 compute over the official BF16 checkpoint weights",
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "device": "cpu",
            "tokenization": "[<bos>] + tokenizer.encode(text, add_special_tokens=False) + [<eos>]",
            "pooling": "mean over all real input tokens (attention mask all ones)",
            "normalization": "L2",
            "cosine_min": 0.999,
            "boundary_rule": "each bucket covers previous_bucket_tokens+1 .. bucket_tokens; embed_64 feasible minimum is 2 (bos+eos)",
        },
        "buckets": [{"function": fn, "tokens": t} for fn, t in BUCKETS],
        "cases": cases,
        "overflow": {
            "input": overflow_text,
            "token_count": len(overflow_ids),
            "expected_status_default": 400,
            "expected_behavior": "explicit rejection naming the real token count 8302 and context limit; no silent truncation",
            "truncation": {
                "limit": trunc_limit,
                "policy": "keep <bos> and <eos>; keep leading prefix content tokens; evaluated tokens == limit",
                "evaluated_token_count": len(truncated_ids),
                "truncated_token_ids_pattern": "2, [5866] * 8190, 1",
                "expected_status_with_allow_truncate": 200,
                "expected_usage_prompt_tokens": len(truncated_ids),
                "expected_usage_total_tokens": len(truncated_ids),
                "expected_original_tokens": len(overflow_ids),
                "expected_bucket_function": "winl8192_b512",
                "embedding": truncated_embedding,
            },
        },
    }
    cases_path = out_dir / "long_cases.json"
    cases_path.write_text(json.dumps(reference, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    manifest = {
        "format": "gemma-embedding-long-reference-manifest/1",
        "generator": "tools/gemma_embedding_reference/generate_long_reference.py",
        "model": reference["model"],
        "input_hashes": source,
        "reference": reference["reference"],
        "buckets": reference["buckets"],
        "cases": [{"id": c["id"], "bucket_function": c["bucket_function"], "boundary": c["boundary"],
                   "token_count": c["token_count"], "text_sha256": hashlib.sha256(c["input"].encode()).hexdigest()}
                  for c in cases],
        "overflow": {"token_count": len(overflow_ids), "input_sha256": hashlib.sha256(overflow_text.encode()).hexdigest(),
                     "truncated_embedding_max_abs_diff_vs_8192_upper": max_diff},
        "cases_json": {"sha256": sha256_file(cases_path), "size": cases_path.stat().st_size},
        "timings_ms": timings,
        "truncation_reference_ms": trunc_ref_ms,
        "host": {"platform": platform.platform(), "machine": platform.machine(), "python": platform.python_version()},
    }
    (out_dir / "long_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {cases_path} ({len(cases)} cases, sha256 {manifest['cases_json']['sha256']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
