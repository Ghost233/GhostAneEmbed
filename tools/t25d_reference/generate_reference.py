#!/usr/bin/env python3
"""Generate independent official PyTorch FP32 vectors for T25d batch retrieval.

This is an offline acceptance tool, never imported by the native engine. It runs
the official WeMM-Embedding-Omni-0.9B checkpoint on CPU in float32 through the
checkpoint's own processor.prepare() and AutoModel forward(dimension=d), once
for each task/text/MRL-dimension case. The official checkpoint declares
config_sentence_transformers.json prompts={}; the configured query/document/
Classification instruction cases below deliberately exercise a temporary
project test prompt catalog only and are not provider-official prefixes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch
import transformers


DIMS = [64, 128, 256, 512, 1024]
TEST_PROMPTS = {
    "query": "Retrieve relevant passages that answer the query.",
    "document": "Represent this document for retrieval.",
    "Classification": "Classify the following text.",
}
DOCUMENTS = [
    ("d_ane", "Apple Neural Engine accelerates embedding matrix multiplication using persistent FP16 kernels on device."),
    ("d_gdn", "WeMM uses a gated delta network with eighteen linear attention layers for efficient sequence encoding."),
    ("d_gpu", "Metal GPU shaders perform parallel matrix multiplication across unified memory."),
    ("d_zh_multimodal", "微信多模态嵌入模型把文本、图像、音频和视频编码为统一向量空间中的表示。"),
    ("d_short_bucket", "短文本桶把每条输入限制为六十四个词元，超长请求会返回明确的错误。"),
    ("d_index", "A vector retrieval index ranks documents by cosine similarity between normalized query and document embeddings."),
    ("d_sentiment", "Sentiment classification labels short movie reviews as positive or negative opinions."),
    ("d_eiffel", "The Eiffel Tower in Paris attracts millions of tourists who admire its iron lattice architecture."),
    ("d_bread", "A rustic sourdough bread recipe combines flour, water, salt and a fermented starter before baking."),
    ("d_quants", "Per-channel int8 weight quantization reduces memory bandwidth while preserving embedding accuracy on Neural Engine."),
]
QUERIES = [
    ("q_ane", "How does the Apple Neural Engine accelerate embedding matrix multiplication?"),
    ("q_gdn", "Which embedding model uses gated delta networks and linear attention layers?"),
    ("q_index", "How does a vector retrieval index rank documents using cosine similarity?"),
    ("q_eiffel", "Why does the Eiffel Tower in Paris attract so many visitors?"),
    ("q_zh", "微信多模态嵌入模型如何编码文本、图像和音频？"),
]
CLASSIFICATION_DOC_IDS = ["d_ane", "d_sentiment", "d_eiffel", "d_bread"]
# Curated retrieval index: official FP32 Top-3/4 reference score gap is large
# (>=0.086 across every MRL dimension and both task modes), avoiding near-ties.
RETRIEVAL_DOC_IDS = ["d_ane", "d_gdn", "d_zh_multimodal", "d_eiffel", "d_bread"]
RETRIEVAL_QUERY_IDS = ["q_ane", "q_gdn", "q_zh"]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_cases():
    """Return ordered case dicts covering raw/query/document/Classification tasks."""
    cases = []
    for task, instruction, items in [
        ("raw", "", [(i, "document", t) for i, t in DOCUMENTS] + [(i, "query", t) for i, t in QUERIES]),
        ("query", TEST_PROMPTS["query"], [(i, "query", t) for i, t in QUERIES]),
        ("document", TEST_PROMPTS["document"], [(i, "document", t) for i, t in DOCUMENTS]),
        ("classification", TEST_PROMPTS["Classification"],
         [(i, "document", t) for i, t in DOCUMENTS if i in CLASSIFICATION_DOC_IDS]),
    ]:
        for item_id, kind, text in items:
            cases.append({"id": task + ":" + item_id, "task": task, "item_id": item_id, "kind": kind,
                          "text": text, "instruction": instruction})
    return cases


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
    cases = []
    vectors = {}
    for case in build_cases():
        sample = {"text": case["text"]}
        if case["instruction"]:
            sample["instruction"] = case["instruction"]
        inputs = processor.prepare(sample)
        tensors = {key: value for key, value in inputs.items() if isinstance(value, torch.Tensor)}
        input_ids = tensors["input_ids"][0].tolist()
        if len(input_ids) > 64:
            raise RuntimeError(f"{case['id']}: {len(input_ids)} tokens exceed the 64-token short bucket")
        case["input_ids"] = input_ids
        case["token_count"] = len(input_ids)
        case["vectors"] = {}
        for dim in DIMS:
            with torch.inference_mode():
                output = model(**tensors, dimension=dim)
            vector = output.embeddings[0].float().cpu().numpy()
            if vector.shape != (dim,):
                raise RuntimeError(f"{case['id']} dim={dim}: unexpected shape {vector.shape}")
            if not bool(torch.isfinite(output.embeddings).all()):
                raise RuntimeError(f"{case['id']} dim={dim}: non-finite reference embedding")
            case["vectors"][str(dim)] = vector.tolist()
        cases.append(case)
        vectors[case["id"]] = {str(d): v for d, v in case["vectors"].items()}
        print(json.dumps({"case": case["id"], "tokens": case["token_count"], "dims": DIMS}), flush=True)
    files = {}
    for name in ("config.json", "tokenizer.json", "model.safetensors", "modeling_wemm_embedding.py",
                 "modeling_qwen3_5.py", "processing_wemm_embedding.py", "embedding_output.py",
                 "configuration_qwen3_5.py"):
        path = model_dir / name
        files[name] = {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
    args.out.mkdir(parents=True, exist_ok=False)
    manifest = {
        "tool": "t25d-reference-generator", "model_id": args.model_id, "revision": args.revision,
        "requested": {"device": "cpu", "dtype": "float32"},
        "runtime": {"python": ".".join(map(str, sys.version_info[:3])), "torch": torch.__version__,
                    "transformers": transformers.__version__},
        "official_config_sentence_transformers": config_text,
        "official_config_note": "The official checkpoint declares prompts={}; raw/query/document use only the native user turn and <embedding> marker.",
        "note": "Configured query/document/Classification cases use a temporary project test prompts catalog, not provider-official prompts.",
        "test_prompts": TEST_PROMPTS, "dimensions": DIMS, "pooling_normalization": "bf16_prefix",
        "corpus": {"documents": [{"id": i, "text": t} for i, t in DOCUMENTS],
                   "queries": [{"id": i, "text": t} for i, t in QUERIES]},
        "retrieval": {"metric": "cosine", "top_k": 3, "rank_documents": RETRIEVAL_DOC_IDS,
                      "rank_queries": RETRIEVAL_QUERY_IDS,
                      "official_map": {"query_task": "raw", "document_task": "raw"},
                      "configured_map": {"query_task": "query", "document_task": "document"},
                      "note": "Curated 5-document retrieval index with 3 queries; official FP32 Top-3/Top-4 reference score gap is >=0.086 across every MRL dimension and both official/configured task modes."},
        "classification_document_ids": CLASSIFICATION_DOC_IDS,
        "source_files": files, "cases": cases,
    }
    for case in manifest["cases"]:
        case.pop("vectors", None)
    (args.out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (args.out / "vectors.json").write_text(json.dumps(vectors, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.out), "cases": len(cases), "vectors": len(cases) * len(DIMS)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
