#!/usr/bin/env python3
"""Generate official BF16/FP32 PyTorch reference vectors for T03."""

import argparse
import hashlib
import json
import os
import platform
import time
from pathlib import Path

EXPECTED_REVISION = "f9972ac22e696a105c482202646979e33e4b5a1e"
EXPECTED_MODEL_ID = "google/embeddinggemma-2"
EXPECTED_FILES = {
    "model.safetensors": (1488915288, "197a32965d4b1105faf060417baa899e193fb73cd401f42ec9295234d5553d79"),
    "tokenizer.json": (32170510, "4d777ef5bdc1aa36227abdfb77c3e49e7b9c892d16e1b6bda41c393504828be4"),
    "config.json": (4455, "b8f1e9931b57fbc054acdb445c41765d55b0074c58d145fa82839941ad1b5bb3"),
    "tokenizer_config.json": (1599, "17bd5d6e9364ca49a534e1502076593317c298d4a663623091ed45388f004874"),
    "modules.json": (413, "3d02572a0455b832de67fb8e63a54981bc7e8b46e337c95e917bd8122a533bfd"),
    "1_Pooling/config.json": (90, "8759bdf7c77efc7df7723f64856a593c8943b71ee38baf2a88771fbaf78438f9"),
    "2_Normalize/config.json": (97, "cdb09dfca347a56aa2d691744e38d5ad3c7cbc2834e7181272b9a15328b82524"),
}

# Raw inputs; no task prefix is added by the service or by this reference.
CASES = [
    ("text-en-short", "hello world"),
    ("text-en-sentence", "The quick brown fox jumps over the lazy dog."),
    ("text-zh-basic", "北京今天的天气怎么样？"),
    ("text-code", "def add(a, b):\n    return a + b\n"),
    ("text-multilingual", "GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。"),
    ("text-raw-literal", "task: search result | query: What is the capital of France?"),
    ("text-punctuation-whitespace", "  Leading and trailing spaces, commas, semicolons; tabs\tok!  "),
    ("text-near-bucket", "A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable."),
    ("text-at-bucket-64", "EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds"),
]
OVERFLOW_INPUT = "a" * 600


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_sources(model_dir: Path) -> dict:
    source = {}
    for name, (expected_size, expected_sha) in EXPECTED_FILES.items():
        path = model_dir / name
        if not path.is_file():
            raise SystemExit(f"missing official input file: {path}")
        actual_size = path.stat().st_size
        actual_sha = sha256_file(path)
        if actual_size != expected_size or actual_sha != expected_sha:
            raise SystemExit(f"input hash/size mismatch for {name}: size={actual_size} sha256={actual_sha}")
        source[name] = {"size": actual_size, "sha256": actual_sha}
    return source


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

    cases = []
    timings = {}
    for case_id, text in CASES:
        content_ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        token_ids = [bos_id] + content_ids + [eos_id]
        if len(token_ids) > 64:
            raise SystemExit(f"case {case_id} is {len(token_ids)} tokens; T03 reference must fit the 64-token bucket")
        started = time.perf_counter()
        with torch.no_grad():
            input_ids = torch.tensor([token_ids], dtype=torch.long)
            hidden = model(input_ids=input_ids).last_hidden_state.float()
            pooled = hidden[0].mean(dim=0)
            norm = torch.linalg.vector_norm(pooled)
            embedding = (pooled / norm).tolist()
        timings[case_id] = round((time.perf_counter() - started) * 1000.0, 2)
        if len(embedding) != 768 or not all(isinstance(v, float) and abs(v) < 1e6 for v in embedding):
            raise SystemExit(f"invalid reference embedding for {case_id}")
        cases.append({
            "id": case_id,
            "input": text,
            "input_type": "raw",
            "token_ids": token_ids,
            "token_count": len(token_ids),
            "embedding": embedding,
        })

    overflow_ids = [bos_id] + tokenizer(OVERFLOW_INPUT, add_special_tokens=False)["input_ids"] + [eos_id]
    if len(overflow_ids) <= 64:
        raise SystemExit("overflow input unexpectedly fits the 64-token bucket")

    reference = {
        "format": "gemma-embedding-reference/1",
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
        },
        "cases": cases,
        "overflow": {
            "input": OVERFLOW_INPUT,
            "token_ids": overflow_ids,
            "token_count": len(overflow_ids),
            "expected_status": 400,
            "expected_behavior": "explicit rejection; no silent truncation",
        },
    }
    cases_path = out_dir / "cases.json"
    cases_path.write_text(json.dumps(reference, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    manifest = {
        "format": "gemma-embedding-reference-manifest/1",
        "generator": "tools/gemma_embedding_reference/generate_reference.py",
        "model": reference["model"],
        "input_hashes": source,
        "reference": reference["reference"],
        "cases": [{"id": c["id"], "token_count": c["token_count"], "text_sha256": hashlib.sha256(c["input"].encode()).hexdigest()} for c in cases],
        "overflow": {"token_count": len(overflow_ids), "input_sha256": hashlib.sha256(OVERFLOW_INPUT.encode()).hexdigest()},
        "cases_json": {"sha256": sha256_file(cases_path), "size": cases_path.stat().st_size},
        "timings_ms": timings,
        "host": {"platform": platform.platform(), "machine": platform.machine(), "python": platform.python_version()},
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {cases_path} ({len(cases)} cases, sha256 {manifest['cases_json']['sha256']})")
    for c in cases:
        print(f"  {c['id']}: tokens={c['token_count']} embedding_dim={len(c['embedding'])} ref_ms={timings[c['id']]}")
    print(f"  overflow: tokens={len(overflow_ids)} expected_status=400")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())