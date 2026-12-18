#!/usr/bin/env python3
"""Generate official BF16/FP32 PyTorch reference vectors for T05a Gemma task prompts."""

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
    "config_sentence_transformers.json": (1565, "031e56a498d33c349ab489a21885bcfe25b4fcba841149dc99e1e90d4a7c28f5"),
    "1_Pooling/config.json": (90, "8759bdf7c77efc7df7723f64856a593c8943b71ee38baf2a88771fbaf78438f9"),
    "2_Normalize/config.json": (97, "cdb09dfca347a56aa2d691744e38d5ad3c7cbc2834e7181272b9a15328b82524"),
}

# Expected prompt table pinned from config_sentence_transformers.json of the
# official google/embeddinggemma-2 revision above.
EXPECTED_OFFICIAL_PROMPTS = {
    "BitextMining": "task: search result | query: ",
    "Classification": "task: classification | query: ",
    "Clustering": "task: clustering | query: ",
    "CodeRetrieval": "task: code retrieval | query: ",
    "Document": "title: none | text: ",
    "FactChecking": "task: fact checking | query: ",
    "InstructionRetrieval": "task: code retrieval | query: ",
    "MultilabelClassification": "task: classification | query: ",
    "PairClassification": "task: sentence similarity | query: ",
    "QuestionAnswering": "task: question answering | query: ",
    "Reranking": "task: search result | query: ",
    "Retrieval": "task: search result | query: ",
    "Retrieval-document": "title: none | text: ",
    "Retrieval-query": "task: search result | query: ",
    "STS": "task: sentence similarity | query: ",
    "SearchQuery": "task: search result | query: ",
    "SentenceSimilarity": "task: sentence similarity | query: ",
    "Summarization": "task: sentence similarity | query: ",
    "document": "title: none | text: ",
    "query": "task: search result | query: ",
}

# The expected prompt_text and routing booleans are written out literally from
# the spec and official templates; the generator does not reuse engine logic.
CASES = [
    {
        "id": "raw-omitted-en",
        "input": "What causes the northern lights?",
        "request": {},
        "expected_prompt_text": "What causes the northern lights?",
        "requested_prompt_key": None,
        "template_added": False,
        "preserved_existing_template": False,
    },
    {
        "id": "raw-explicit-en",
        "input": "What causes the northern lights?",
        "request": {"input_type": "raw"},
        "expected_prompt_text": "What causes the northern lights?",
        "requested_prompt_key": None,
        "template_added": False,
        "preserved_existing_template": False,
    },
    {
        "id": "raw-literal-prefixed",
        "input": "task: search result | query: What causes the northern lights?",
        "request": {},
        "expected_prompt_text": "task: search result | query: What causes the northern lights?",
        "requested_prompt_key": None,
        "template_added": False,
        "preserved_existing_template": False,
    },
    {
        "id": "raw-special-markers",
        "input": "keep <bos> and <eos> markers",
        "request": {},
        "expected_prompt_text": "keep <bos> and <eos> markers",
        "requested_prompt_key": None,
        "template_added": False,
        "preserved_existing_template": False,
    },
    {
        "id": "query-search-en",
        "input": "What causes the northern lights?",
        "request": {"input_type": "query"},
        "expected_prompt_text": "task: search result | query: What causes the northern lights?",
        "requested_prompt_key": "query",
        "template_added": True,
        "preserved_existing_template": False,
    },
    {
        "id": "query-already-prefixed",
        "input": "task: search result | query: What causes the northern lights?",
        "request": {"input_type": "query"},
        "expected_prompt_text": "task: search result | query: What causes the northern lights?",
        "requested_prompt_key": "query",
        "template_added": False,
        "preserved_existing_template": True,
    },
    {
        "id": "query-zh",
        "input": "北京今天的天气怎么样？",
        "request": {"input_type": "query"},
        "expected_prompt_text": "task: search result | query: 北京今天的天气怎么样？",
        "requested_prompt_key": "query",
        "template_added": True,
        "preserved_existing_template": False,
    },
    {
        "id": "query-existing-classification",
        "input": "task: classification | query: What causes the northern lights?",
        "request": {"input_type": "query"},
        "expected_prompt_text": "task: classification | query: What causes the northern lights?",
        "requested_prompt_key": "query",
        "existing_prompt_key": "Classification",
        "template_added": False,
        "preserved_existing_template": True,
    },
    {
        "id": "document-untitled-en",
        "input": "The northern lights are caused by charged particles from the sun.",
        "request": {"input_type": "document"},
        "expected_prompt_text": "title: none | text: The northern lights are caused by charged particles from the sun.",
        "requested_prompt_key": "document",
        "template_added": True,
        "preserved_existing_template": False,
    },
    {
        "id": "document-already-untitled",
        "input": "title: none | text: The northern lights are caused by charged particles from the sun.",
        "request": {"input_type": "document"},
        "expected_prompt_text": "title: none | text: The northern lights are caused by charged particles from the sun.",
        "requested_prompt_key": "document",
        "template_added": False,
        "preserved_existing_template": True,
    },
    {
        "id": "document-titled",
        "input": "title: Northern Lights | text: Charged particles from the sun cause the northern lights.",
        "request": {"input_type": "document"},
        "expected_prompt_text": "title: Northern Lights | text: Charged particles from the sun cause the northern lights.",
        "requested_prompt_key": "document",
        "template_added": False,
        "preserved_existing_template": True,
    },
    {
        "id": "document-zh",
        "input": "引力波是时空的涟漪，由加速的质量产生。",
        "request": {"input_type": "document"},
        "expected_prompt_text": "title: none | text: 引力波是时空的涟漪，由加速的质量产生。",
        "requested_prompt_key": "document",
        "template_added": True,
        "preserved_existing_template": False,
    },
    {
        "id": "prompt-classification",
        "input": "cat",
        "request": {"prompt_name": "Classification"},
        "expected_prompt_text": "task: classification | query: cat",
        "requested_prompt_key": "Classification",
        "template_added": True,
        "preserved_existing_template": False,
    },
    {
        "id": "prompt-clustering",
        "input": "cat",
        "request": {"prompt_name": "Clustering"},
        "expected_prompt_text": "task: clustering | query: cat",
        "requested_prompt_key": "Clustering",
        "template_added": True,
        "preserved_existing_template": False,
    },
    {
        "id": "prompt-sts",
        "input": "cat",
        "request": {"prompt_name": "STS"},
        "expected_prompt_text": "task: sentence similarity | query: cat",
        "requested_prompt_key": "STS",
        "template_added": True,
        "preserved_existing_template": False,
    },
    {
        "id": "prompt-search-query-alias",
        "input": "What causes the northern lights?",
        "request": {"prompt_name": "search_query"},
        "expected_prompt_text": "task: search result | query: What causes the northern lights?",
        "requested_prompt_key": "SearchQuery",
        "template_added": True,
        "preserved_existing_template": False,
    },
    {
        "id": "prompt-search-document-alias",
        "input": "The northern lights are caused by charged particles from the sun.",
        "request": {"prompt_name": "search_document"},
        "expected_prompt_text": "title: none | text: The northern lights are caused by charged particles from the sun.",
        "requested_prompt_key": "Document",
        "template_added": True,
        "preserved_existing_template": False,
    },
]

# Raw input already at the 64-token bucket edge: raw must be accepted while the
# same text with the query template exceeds the bucket (template tokens count).
OVERFLOW_INPUT = "EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds"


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


def encode_ids(tokenizer, bos_id: int, eos_id: int, text: str) -> list:
    return [bos_id] + tokenizer(text, add_special_tokens=False)["input_ids"] + [eos_id]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, help="Read-only official google/embeddinggemma-2 directory")
    parser.add_argument("--out-dir", default=str(Path(__file__).resolve().parent / "references" / "google-embeddinggemma-2"))
    args = parser.parse_args()
    model_dir = Path(args.model_dir).resolve()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    source = verify_sources(model_dir)

    official_prompts = json.loads((model_dir / "config_sentence_transformers.json").read_text(encoding="utf-8"))["prompts"]
    if official_prompts != EXPECTED_OFFICIAL_PROMPTS:
        raise SystemExit("official config_sentence_transformers.json prompts do not match the pinned T05a prompt table")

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

    for case in CASES:
        key = case["requested_prompt_key"]
        if key is None:
            if case["expected_prompt_text"] != case["input"]:
                raise SystemExit(f"raw case {case['id']} must keep input unchanged")
            continue
        prefix = official_prompts[key]
        if case["template_added"]:
            if case["expected_prompt_text"] != prefix + case["input"]:
                raise SystemExit(f"case {case['id']} expected prompt does not equal official prefix + input")
        elif case["preserved_existing_template"]:
            existing_key = case.get("existing_prompt_key", key)
            existing_prefix = official_prompts[existing_key]
            document_family = existing_prefix.startswith("title:")
            titled_document = ("title:" in case["input"] and " | text:" in case["input"])
            if case["expected_prompt_text"] != case["input"]:
                raise SystemExit(f"case {case['id']} must preserve input unchanged")
            if not case["input"].startswith(existing_prefix) and not (document_family and titled_document):
                raise SystemExit(f"case {case['id']} must preserve an existing official prefix")
        else:
            raise SystemExit(f"case {case['id']} has no routing flag")

    torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
    model = AutoModel.from_pretrained(str(model_dir), dtype=torch.float32, local_files_only=True)
    model.eval()

    cases = []
    timings = {}
    for case in CASES:
        prompt_text = case["expected_prompt_text"]
        token_ids = encode_ids(tokenizer, bos_id, eos_id, prompt_text)
        if len(token_ids) > 64:
            raise SystemExit(f"case {case['id']} is {len(token_ids)} tokens; T05a reference must fit the 64-token bucket")
        started = time.perf_counter()
        with torch.no_grad():
            input_ids = torch.tensor([token_ids], dtype=torch.long)
            hidden = model(input_ids=input_ids).last_hidden_state.float()
            pooled = hidden[0].mean(dim=0)
            norm = torch.linalg.vector_norm(pooled)
            embedding = (pooled / norm).tolist()
        timings[case["id"]] = round((time.perf_counter() - started) * 1000.0, 2)
        if len(embedding) != 768 or not all(isinstance(v, float) and abs(v) < 1e6 for v in embedding):
            raise SystemExit(f"invalid reference embedding for {case['id']}")
        cases.append({
            "id": case["id"],
            "input": case["input"],
            "request": case["request"],
            "expected": {
                "prompt_text": prompt_text,
                "requested_prompt_key": case["requested_prompt_key"],
                "template_added": case["template_added"],
                "preserved_existing_template": case["preserved_existing_template"],
            },
            "token_ids": token_ids,
            "token_count": len(token_ids),
            "embedding": embedding,
        })

    raw_overflow_ids = encode_ids(tokenizer, bos_id, eos_id, OVERFLOW_INPUT)
    query_overflow_text = official_prompts["query"] + OVERFLOW_INPUT
    query_overflow_ids = encode_ids(tokenizer, bos_id, eos_id, query_overflow_text)
    document_overflow_text = official_prompts["document"] + OVERFLOW_INPUT
    document_overflow_ids = encode_ids(tokenizer, bos_id, eos_id, document_overflow_text)
    if len(raw_overflow_ids) > 64:
        raise SystemExit(f"overflow input must fit raw bucket, got {len(raw_overflow_ids)} tokens")
    if len(query_overflow_ids) <= 64 or len(document_overflow_ids) <= 64:
        raise SystemExit("overflow input with query/document template must exceed the 64-token bucket")

    reference = {
        "format": "gemma-task-prompt-reference/1",
        "model": {"id": EXPECTED_MODEL_ID, "revision": EXPECTED_REVISION, "license": "Apache-2.0"},
        "input_hashes": source,
        "prompt_config": {
            "file": "config_sentence_transformers.json",
            "size": source["config_sentence_transformers.json"]["size"],
            "sha256": source["config_sentence_transformers.json"]["sha256"],
            "prompts": official_prompts,
        },
        "reference": {
            "profile": "official-pytorch-fp32-cpu",
            "precision": "FP32 compute over the official BF16 checkpoint weights",
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "device": "cpu",
            "prompt_routing": "config_sentence_transformers.json prompts; query=input_type query template, document=input_type document template",
            "tokenization": "[<bos>] + tokenizer.encode(effective_prompt_text, add_special_tokens=False) + [<eos>]",
            "pooling": "mean over all real input tokens (attention mask all ones)",
            "normalization": "L2",
            "cosine_min": 0.999,
        },
        "cases": cases,
        "overflow": {
            "input": OVERFLOW_INPUT,
            "raw_token_count": len(raw_overflow_ids),
            "query_template_key": "query",
            "query_token_ids": query_overflow_ids,
            "query_token_count": len(query_overflow_ids),
            "document_template_key": "document",
            "document_token_ids": document_overflow_ids,
            "document_token_count": len(document_overflow_ids),
            "expected": "raw HTTP 200; query and document HTTP 400 with prefix-inclusive real token counts (no silent truncation)",
        },
    }
    cases_path = out_dir / "task_prompt_cases.json"
    cases_path.write_text(json.dumps(reference, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    manifest = {
        "format": "gemma-task-prompt-reference-manifest/1",
        "generator": "tools/gemma_embedding_reference/generate_task_prompt_reference.py",
        "model": reference["model"],
        "input_hashes": source,
        "prompt_config": {"file": "config_sentence_transformers.json", "size": 1565,
                          "sha256": source["config_sentence_transformers.json"]["sha256"],
                          "prompt_count": len(official_prompts)},
        "reference": reference["reference"],
        "cases": [{"id": c["id"], "token_count": c["token_count"],
                   "prompt_sha256": hashlib.sha256(c["expected"]["prompt_text"].encode()).hexdigest(),
                   "input_sha256": hashlib.sha256(c["input"].encode()).hexdigest()} for c in cases],
        "overflow": {"raw_token_count": len(raw_overflow_ids), "query_token_count": len(query_overflow_ids),
                     "document_token_count": len(document_overflow_ids),
                     "input_sha256": hashlib.sha256(OVERFLOW_INPUT.encode()).hexdigest()},
        "cases_json": {"sha256": sha256_file(cases_path), "size": cases_path.stat().st_size},
        "timings_ms": timings,
        "host": {"platform": platform.platform(), "machine": platform.machine(), "python": platform.python_version()},
    }
    manifest_path = out_dir / "task_prompt_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {cases_path} ({len(cases)} cases, sha256 {manifest['cases_json']['sha256']})")
    for c in cases:
        print(f"  {c['id']}: tokens={c['token_count']} prompt={c['expected']['prompt_text']!r} ref_ms={timings[c['id']]}")
    print(f"  overflow: raw={len(raw_overflow_ids)} query={len(query_overflow_ids)} document={len(document_overflow_ids)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
