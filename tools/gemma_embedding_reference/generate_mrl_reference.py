#!/usr/bin/env python3
"""Generate official PyTorch FP32 MRL reference vectors (128/256/512/768) for T06."""

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from generate_reference import (  # noqa: E402
    CASES,
    EXPECTED_MODEL_ID,
    EXPECTED_REVISION,
    sha256_file,
    verify_sources,
)

DIMENSIONS = [128, 256, 512, 768]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, help="Read-only official google/embeddinggemma-2 directory")
    parser.add_argument("--out-dir", default=str(HERE / "references" / "google-embeddinggemma-2"))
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

    existing_cases_path = out_dir / "cases.json"
    existing_cases = {}
    if existing_cases_path.is_file():
        existing_payload = json.loads(existing_cases_path.read_text(encoding="utf-8"))
        existing_cases = {case["id"]: case for case in existing_payload.get("cases", [])}

    torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
    model = AutoModel.from_pretrained(str(model_dir), dtype=torch.float32, local_files_only=True)
    model.eval()

    cases = []
    timings = {}
    full_diff = {}
    for case_id, text in CASES:
        content_ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        token_ids = [bos_id] + content_ids + [eos_id]
        if len(token_ids) > 64:
            raise SystemExit(f"case {case_id} is {len(token_ids)} tokens; T06 reference must fit the 64-token bucket")
        started = time.perf_counter()
        with torch.no_grad():
            input_ids = torch.tensor([token_ids], dtype=torch.long)
            hidden = model(input_ids=input_ids).last_hidden_state.float()
            pooled = hidden[0].mean(dim=0)
            mrl = {}
            for dim in DIMENSIONS:
                leading = pooled[:dim]
                norm = torch.linalg.vector_norm(leading)
                vector = (leading / norm).tolist()
                if len(vector) != dim or not all(isinstance(v, float) and abs(v) < 1e6 for v in vector):
                    raise SystemExit(f"invalid MRL reference embedding for {case_id} dim={dim}")
                mrl[str(dim)] = vector
        timings[case_id] = round((time.perf_counter() - started) * 1000.0, 2)
        existing = existing_cases.get(case_id)
        if existing is not None:
            if existing.get("token_ids") != token_ids:
                raise SystemExit(f"token ids differ from T03 cases.json for {case_id}")
            diff = max(abs(a - b) for a, b in zip(mrl["768"], existing["embedding"]))
            full_diff[case_id] = diff
            if diff > 1e-6:
                raise SystemExit(f"768-dim official MRL vector differs from cases.json for {case_id}: {diff}")
        cases.append({
            "id": case_id,
            "input": text,
            "input_type": "raw",
            "token_ids": token_ids,
            "token_count": len(token_ids),
            "mrl_embeddings": mrl,
        })

    payload = {
        "format": "gemma-embedding-mrl-reference/1",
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
            "mrl_rule": "keep the leading d dimensions of the projected pooled vector, then L2-normalize again",
            "normalization": "L2",
            "dimensions": DIMENSIONS,
            "cosine_min": 0.999,
            "t03_cases_json": {
                "sha256": sha256_file(existing_cases_path) if existing_cases_path.is_file() else None,
                "max_abs_diff_768": max(full_diff.values()) if full_diff else None,
            },
        },
        "cases": cases,
    }
    output_path = out_dir / "mrl_cases.json"
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "format": "gemma-embedding-mrl-reference-manifest/1",
        "generator": "tools/gemma_embedding_reference/generate_mrl_reference.py",
        "model": payload["model"],
        "input_hashes": source,
        "reference": payload["reference"],
        "dimensions": DIMENSIONS,
        "cases": [{"id": c["id"], "token_count": c["token_count"], "text_sha256": hashlib.sha256(c["input"].encode()).hexdigest()} for c in cases],
        "cases_json": {"sha256": sha256_file(output_path), "size": output_path.stat().st_size},
        "timings_ms": timings,
        "host": {"platform": platform.platform(), "machine": platform.machine(), "python": platform.python_version()},
    }
    manifest_path = out_dir / "mrl_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {output_path} ({len(cases)} cases x {len(DIMENSIONS)} dimensions, sha256 {manifest['cases_json']['sha256']})")
    for c in cases:
        print(f"  {c['id']}: tokens={c['token_count']} dims={DIMENSIONS} ref_ms={timings[c['id']]}")
    if full_diff:
        print(f"  768-dim max abs diff vs T03 cases.json: {max(full_diff.values()):.3e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
