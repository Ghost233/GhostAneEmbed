#!/usr/bin/env python3
"""Collect external official PyTorch long raw-text reference vectors for T24.

External acceptance tooling only: the native engine never imports Python.
The official WeMM text tower runs on CPU in FP32 (high-precision BF16 source
widened losslessly) as one full unpadded sequence for each evaluated token
sequence. The trailing <embedding> hidden is pooled independently with the
official bf16_prefix protocol for dimensions 64/128/256/512/1024.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import platform
import resource
import sys
import time
from pathlib import Path

import numpy as np

from wemm_reference.mrl import check_vector, norm_tolerance, pool

EMBEDDING_ID = 248077
PREFIX = 3
SUFFIX = 2


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def raw_input_ids(processor, text):
    rendered = "\n<|im_start|>user\n" + text + "<|im_end|>\n"
    return processor.tokenizer(rendered, add_special_tokens=False)["input_ids"] + [EMBEDDING_ID]


def truncate_ids(ids, limit):
    if len(ids) <= limit:
        return list(ids)
    return ids[:PREFIX] + ids[PREFIX:limit - SUFFIX] + ids[-SUFFIX:]


def ids_sha256(ids):
    return hashlib.sha256(",".join(str(int(v)) for v in ids).encode("ascii")).hexdigest()


def runtime():
    import torch
    import transformers
    return {"python": sys.version.split()[0], "torch": torch.__version__,
            "transformers": transformers.__version__, "numpy": np.__version__,
            "platform": platform.platform(), "machine": platform.machine()}


def peak_rss_bytes():
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform == "darwin" else value * 1024)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--cases", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--model-id", default="tencent/WeMM-Embedding-Omni-0.9B")
    parser.add_argument("--revision", default="027287f57de3d701f73361bfd35a141c997ebd81")
    args = parser.parse_args(argv)
    os.environ.setdefault("HF_HOME", "/Volumes/外挂/cache/hf-home")
    import torch
    from transformers import AutoModel, AutoProcessor

    model_dir = Path(args.model_dir).resolve()
    cases_path = Path(args.cases).resolve()
    payload = json.loads(cases_path.read_text(encoding="utf-8"))
    cases = payload["cases"]
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        print(f"BLOCKED: output directory is not empty: {out}", file=sys.stderr)
        return 2
    out.mkdir(parents=True, exist_ok=True)

    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    text_config = config.get("text_config", config)
    output_dimension = int(config.get("embedding_dimension", text_config["hidden_size"]))
    mrl_dimensions = sorted({int(d) for d in config.get("matryoshka_dimensions", [])} | {output_dimension})
    normalization = config["embedding_inference"]["pooling_normalization"]
    embedding_token_id = int(config["embedding_token_id"])
    hidden_size = int(text_config["hidden_size"])
    max_tokens = int(config["embedding_inference"]["max_tokens"])
    dtype = torch.float32 if args.dtype == "float32" else torch.bfloat16
    device = torch.device(args.device)

    started = time.perf_counter()
    processor = AutoProcessor.from_pretrained(str(model_dir), trust_remote_code=True, local_files_only=True)
    model = AutoModel.from_pretrained(str(model_dir), trust_remote_code=True, local_files_only=True,
                                      dtype=dtype, attn_implementation="sdpa").eval().to(device)
    text_model = model.model.language_model
    load_s = time.perf_counter() - started
    print(f"official model loaded in {load_s:.2f}s (dtype={dtype}, device={device})", flush=True)

    vector_arrays, vectors_index = {}, {}
    input_arrays = {}
    records = []
    by_evaluated_hash = {}
    report = [f"# T24 WeMM long raw-text official reference ({args.dtype}, {args.device})", "",
              f"- Model: `{args.model_id}` @ `{args.revision}`",
              f"- Model directory: `{model_dir}`",
              f"- Cases: `{cases_path}` sha256 `{sha256_file(cases_path)}`",
              f"- Runtime: {runtime()}",
              f"- Native dimension: {output_dimension}; MRL: {mrl_dimensions}; pooling: {normalization}",
              "- Forward: official full unpadded sequence, SDPA, use_cache=False, CPU FP32",
              "", "| case | original tokens | evaluated tokens | truncated | forward s | vector alias |",
              "| --- | ---: | ---: | --- | ---: | --- |"]
    for case in cases:
        case_id = case["id"]
        text = case["text"]
        ids = raw_input_ids(processor, text)
        if ids[-1] != embedding_token_id:
            print(f"BLOCKED: {case_id} does not end in <embedding>", file=sys.stderr)
            return 2
        if len(ids) != int(case["expected_tokens"]):
            print(f"BLOCKED: {case_id} tokenized to {len(ids)}, expected {case['expected_tokens']}", file=sys.stderr)
            return 2
        official_tokenizer_checked = False
        if len(ids) <= max_tokens:
            official_ids = processor.prepare({"text": text})["input_ids"][0].tolist()
            if official_ids != ids:
                print(f"BLOCKED: {case_id} official processor tokenization differs from raw template", file=sys.stderr)
                return 2
            official_tokenizer_checked = True
        limit = case.get("truncate_to")
        truncated = limit is not None and len(ids) > int(limit)
        evaluated_ids = truncate_ids(ids, int(limit)) if truncated else list(ids)
        if len(evaluated_ids) > max_tokens or len(evaluated_ids) != int(case.get("expected_evaluated_tokens", case["expected_tokens"])):
            print(f"BLOCKED: {case_id} evaluated length {len(evaluated_ids)} invalid", file=sys.stderr)
            return 2
        if evaluated_ids[-1] != embedding_token_id or evaluated_ids[-2] != 248046:
            print(f"BLOCKED: {case_id} truncation lost the native suffix", file=sys.stderr)
            return 2
        ev_hash = ids_sha256(evaluated_ids)
        alias = by_evaluated_hash.get(ev_hash)
        forward_s = 0.0
        if alias is None:
            input_ids_tensor = torch.tensor([evaluated_ids], dtype=torch.long, device=device)
            t0 = time.perf_counter()
            with torch.inference_mode():
                output = text_model(input_ids=input_ids_tensor, use_cache=False)
                hidden = output.last_hidden_state[0].float().cpu().numpy()
            forward_s = time.perf_counter() - t0
            del output, input_ids_tensor
            gc.collect()
            if hidden.shape != (len(evaluated_ids), hidden_size):
                print(f"BLOCKED: unexpected hidden shape {hidden.shape}", file=sys.stderr)
                return 2
            if not np.isfinite(hidden).all():
                print(f"BLOCKED: non-finite hidden for {case_id}", file=sys.stderr)
                return 2
            last_hidden = hidden[-1]
            for dimension in mrl_dimensions:
                vector = pool(last_hidden, dimension, output_dimension=output_dimension,
                              normalization=normalization).astype(np.float32)
                problems = check_vector(vector, atol=norm_tolerance(normalization))
                if problems:
                    print(f"BLOCKED: {case_id} dim {dimension}: {';'.join(problems)}", file=sys.stderr)
                    return 2
                key = f"{case_id}__{dimension}"
                vector_arrays[key] = vector
                vectors_index.setdefault(case_id, {})[str(dimension)] = key
            input_arrays[f"{case_id}__input_ids"] = np.asarray(evaluated_ids, dtype=np.int32)
            by_evaluated_hash[ev_hash] = case_id
            del hidden, last_hidden
            gc.collect()
        else:
            for dimension, key in vectors_index[alias].items():
                new_key = f"{case_id}__{dimension}"
                vector_arrays[new_key] = vector_arrays[key]
                vectors_index.setdefault(case_id, {})[dimension] = new_key
        peak_mib = peak_rss_bytes() / (1024.0 * 1024.0)
        record = {"id": case_id, "text_sha256": sha256_bytes(text.encode("utf-8")),
                  "text_chars": len(text), "original_tokens": len(ids),
                  "evaluated_tokens": len(evaluated_ids), "truncated": truncated,
                  "truncate_to": int(limit) if limit is not None else None,
                  "default_rejected": bool(case.get("default_rejected", False)),
                  "evaluated_ids_sha256": ev_hash, "final_token_id": int(evaluated_ids[-1]),
                  "official_processor_tokenization_checked": official_tokenizer_checked,
                  "vector_alias_of": alias, "official_forward_s": forward_s,
                  "official_forward_ms": forward_s * 1000.0, "peak_rss_mib": peak_mib}
        records.append(record)
        report.append(f"| {case_id} | {len(ids)} | {len(evaluated_ids)} | {truncated} | {forward_s:.3f} | {alias or '-'} |")
        print(f"case {case_id}: original {len(ids)}, evaluated {len(evaluated_ids)}, truncated={truncated}, "
              f"forward {forward_s:.2f}s, alias={alias}, peak RSS {peak_mib:.1f} MiB", flush=True)

    np.savez_compressed(out / "vectors.npz", **vector_arrays)
    (out / "vectors.json").write_text(json.dumps(vectors_index, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    np.savez_compressed(out / "evaluated_inputs.npz", **input_arrays)
    hashed = {}
    for name in ("config.json", "tokenizer.json", "model.safetensors"):
        p = model_dir / name
        if p.is_file():
            hashed[name] = {"sha256": sha256_file(p), "bytes": p.stat().st_size}
    manifest = {
        "tool": {"name": "t24-reference-long-text", "version": "1.0.0"},
        "model": {"id": args.model_id, "revision": args.revision, "directory": str(model_dir),
                  "files": hashed, "architectures": config.get("architectures")},
        "profile": {"hidden_size": hidden_size, "output_dimension": output_dimension,
                    "mrl_dimensions": mrl_dimensions, "pooling_normalization": normalization,
                    "embedding_token_id": embedding_token_id,
                    "num_layers": int(text_config["num_hidden_layers"]),
                    "layer_types": list(text_config["layer_types"]), "max_tokens": max_tokens},
        "runtime": runtime(), "requested": {"dtype": args.dtype, "device": args.device},
        "inputs_file": str(cases_path), "inputs_sha256": sha256_file(cases_path),
        "cases": records, "model_load_s": load_s, "total_s": time.perf_counter() - started,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    report += ["", "All pooled vectors passed independent finite + bf16_prefix unit-norm checks.",
               f"Total wall time: {manifest['total_s']:.2f}s (model load {load_s:.2f}s)."]
    (out / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"wrote {out} ({len(cases)} cases, {len(vector_arrays)} vectors)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
