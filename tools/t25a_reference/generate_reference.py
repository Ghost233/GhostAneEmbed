#!/usr/bin/env python3
"""Generate independent official PyTorch FP32 vectors for T25a configured prompts.

This is an offline acceptance tool, never imported by the native engine. The
official checkpoint declares config_sentence_transformers.json prompts={}; the
configured-prompt cases below deliberately exercise a temporary test prompt
catalog only. They are not provider-official prefixes. Each vector is produced
by the checkpoint's official processor.prepare({'text','instruction'}) and
AutoModel FP32 forward (same official code path SentenceTransformer uses for a
configured prompt; export profile joins instruction + newline + text).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
import transformers


TEST_PROMPTS = {
    "query": "Retrieve relevant passages that answer the query.",
    "document": "Represent this document for retrieval.",
    "Classification": "Classify the following text.",
}
CASES = [
    {"id": "query-hello-configured", "input": "hello world", "input_type": "query", "prompt_name": "",
     "instruction": TEST_PROMPTS["query"]},
    {"id": "document-hello-configured", "input": "hello world", "input_type": "document", "prompt_name": "",
     "instruction": TEST_PROMPTS["document"]},
    {"id": "classification-hello-configured", "input": "hello world", "input_type": "raw",
     "prompt_name": "Classification", "instruction": TEST_PROMPTS["Classification"]},
]
BOUNDARY_INPUT = " ".join(["hello world"] * 26)
TOKEN_CASES = [
    {"id": "raw-boundary-57", "input": BOUNDARY_INPUT, "input_type": "raw", "prompt_name": "", "instruction": ""},
    {"id": "query-boundary-66", "input": BOUNDARY_INPUT, "input_type": "query", "prompt_name": "",
     "instruction": TEST_PROMPTS["query"]},
    {"id": "classification-boundary-64", "input": BOUNDARY_INPUT, "input_type": "raw",
     "prompt_name": "Classification", "instruction": TEST_PROMPTS["Classification"]},
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model-id", default="tencent/WeMM-Embedding-Omni-0.9B")
    parser.add_argument("--revision", default="027287f57de3d701f73361bfd35a141c997ebd81")
    args = parser.parse_args()
    model_dir = args.model_dir.resolve()
    if args.out.exists():
        raise SystemExit(f"refusing to overwrite existing reference output: {args.out}")
    config_text = json.loads((model_dir / "config_sentence_transformers.json").read_text(encoding="utf-8"))
    if config_text.get("prompts") != {}:
        raise SystemExit("this official-reference generator expects the official empty prompts={} catalog")
    from transformers import AutoModel, AutoProcessor
    torch.set_num_threads(4)
    processor = AutoProcessor.from_pretrained(model_dir, trust_remote_code=True, local_files_only=True)
    model = AutoModel.from_pretrained(model_dir, trust_remote_code=True, local_files_only=True,
                                      dtype=torch.float32, attn_implementation="sdpa").eval()
    results = []
    for case in CASES:
        inputs = processor.prepare({"text": case["input"], "instruction": case["instruction"]})
        tensors = {key: value for key, value in inputs.items() if isinstance(value, torch.Tensor)}
        input_ids = tensors["input_ids"][0].tolist()
        with torch.inference_mode():
            output = model(**tensors)
        vector = output.embeddings[0].float().cpu().numpy()
        if vector.shape != (1024,):
            raise RuntimeError(f"{case['id']}: unexpected embedding shape {vector.shape}")
        if not bool(torch.isfinite(output.embeddings).all()):
            raise RuntimeError(f"{case['id']}: non-finite reference embedding")
        results.append({**case, "input_ids": input_ids, "embedding": vector.tolist(),
                        "finite": True, "dimension": int(vector.shape[-1])})
    token_results = []
    for case in TOKEN_CASES:
        sample = {"text": case["input"]}
        if case["instruction"]:
            sample["instruction"] = case["instruction"]
        inputs = processor.prepare(sample)
        token_results.append({**{k: v for k, v in case.items() if k != "instruction"},
                              "instruction": case["instruction"],
                              "input_ids": inputs["input_ids"][0].tolist()})
    files = {}
    for name in ("config.json", "tokenizer.json", "model.safetensors", "modeling_wemm_embedding.py",
                 "modeling_qwen3_5.py", "processing_wemm_embedding.py", "embedding_output.py",
                 "configuration_qwen3_5.py"):
        path = model_dir / name
        files[name] = {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
    args.out.mkdir(parents=True, exist_ok=False)
    manifest = {
        "tool": "t25a-reference-generator", "model_id": args.model_id, "revision": args.revision,
        "requested": {"device": "cpu", "dtype": "float32"}, "runtime": {
            "python": ".".join(map(str, __import__("sys").version_info[:3])),
            "torch": torch.__version__, "transformers": transformers.__version__},
        "official_config_sentence_transformers": config_text,
        "note": "Configured-prompt cases use a temporary project test prompts catalog, not provider-official prompts.",
        "test_prompts": TEST_PROMPTS, "source_files": files, "cases": results,
        "token_budget_cases": token_results,
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (args.out / "vectors.json").write_text(json.dumps({c["id"]: c["embedding"] for c in results}, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.out), "cases": [c["id"] for c in results],
                      "tokens": [len(c["input_ids"]) for c in results]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
