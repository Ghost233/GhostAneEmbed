#!/usr/bin/env python3
"""Collect independent official PyTorch CPU FP32/BF16 references for WeMM-Embedding-Omni-3B (T46).

External acceptance tooling only; the native ghost-ane-embed binary has zero Python dependency.
Keeps the model directory strictly read-only.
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


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot_dir(root: Path) -> list[dict]:
    entries = []
    for p in sorted(root.iterdir()):
        if p.is_file():
            st = p.stat()
            entries.append({"name": p.name, "bytes": int(st.st_size), "mtime_ns": int(st.st_mtime_ns)})
    return entries


def build_cases() -> list[dict]:
    # Deterministic diverse prompts covering short <=64, 512, 2048 buckets.
    short_cases = [
        {"id": "short_en_weather", "bucket": "64", "text": "What is the weather in Tokyo tomorrow?"},
        {"id": "short_zh_ai", "bucket": "64", "text": "苹果芯片上的神经网络引擎如何加速多模态向量检索？"},
        {"id": "short_code_math", "bucket": "64", "text": "Compute L2 normalization of a bfloat16 prefix vector x[:d] before cosine similarity."},
    ]
    para_en = (
        "Distributed retrieval systems index dense normalized vectors produced by hybrid state-space "
        "and attention backbones. Exact prefix truncation under Matryoshka representation learning "
        "lets storage tiers trade dimensionality for recall without re-encoding documents. "
    )
    para_zh = (
        "在本地离线部署场景下，向量引擎需要对长文本保持分块递推状态一致，"
        "并在不同长度桶和输出维度上满足有限值、单位范数和余弦相似度门限。"
    )
    return short_cases + [
        {"id": "len_512_en", "bucket": "512", "text": (para_en * 12).strip()},
        {"id": "len_2048_mixed", "bucket": "2048", "text": ((para_en + para_zh) * 32).strip()},
    ]


def bf16_prefix_pool(hidden_np: np.ndarray, output_dim: int, dim: int | None):
    import torch
    import torch.nn.functional as F

    x = torch.as_tensor(hidden_np, dtype=torch.float32)[:output_dim].to(torch.bfloat16)
    if dim is not None:
        x = x[:dim]
    y = F.normalize(x, p=2, dim=-1).float().numpy()
    return y


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32")
    parser.add_argument("--model-id", default="tencent/WeMM-Embedding-Omni-3B")
    parser.add_argument("--max-cases", type=int, default=0, help="0 = all cases")
    parser.add_argument("--include-long-8192", action="store_true")
    args = parser.parse_args()

    os.environ.setdefault("HF_HOME", "/Volumes/外挂/cache/hf-home")
    import torch
    import transformers
    from transformers import AutoModel, AutoTokenizer

    model_dir = Path(args.model_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    before_snap = snapshot_dir(model_dir)
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    emb_id = int(config["embedding_token_id"])
    output_dim = int(config["embedding_dimension"])
    mrl_dims = sorted(set(int(d) for d in config.get("matryoshka_dimensions", []) if 1 <= int(d) <= output_dim) | {output_dim})
    pooling_norm = str(config["embedding_inference"]["pooling_normalization"])

    source_hashes = {}
    for name in ("config.json", "tokenizer.json", "model.safetensors.index.json"):
        p = model_dir / name
        if p.is_file():
            source_hashes[name] = sha256_file(p)
    if (model_dir / "model.safetensors.index.json").is_file():
        idx = json.loads((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
        for shard in sorted(set(idx["weight_map"].values())):
            source_hashes[shard] = sha256_file(model_dir / shard)
    elif (model_dir / "model.safetensors").is_file():
        source_hashes["model.safetensors"] = sha256_file(model_dir / "model.safetensors")

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True, local_files_only=True)
    torch_dtype = torch.float32 if args.dtype == "float32" else torch.bfloat16

    t_load = time.perf_counter()
    model = AutoModel.from_pretrained(
        str(model_dir),
        trust_remote_code=True,
        local_files_only=True,
        dtype=torch_dtype,
        attn_implementation="sdpa",
    ).to("cpu").eval()
    load_s = time.perf_counter() - t_load

    cases = build_cases()
    if args.include_long_8192:
        para_en = (
            "Distributed retrieval systems index dense normalized vectors produced by hybrid state-space "
            "and attention backbones. Exact prefix truncation under Matryoshka representation learning "
            "lets storage tiers trade dimensionality for recall without re-encoding documents. "
        )
        cases.append({"id": "len_8192_en", "bucket": "8192", "text": (para_en * 195).strip()})
    if args.max_cases > 0:
        cases = cases[:args.max_cases]

    arrays = {}
    case_records = []
    with torch.inference_mode():
        for c in cases:
            rendered = "\n<|im_start|>user\n" + c["text"] + "<|im_end|>\n"
            ids = list(tokenizer(rendered, add_special_tokens=False)["input_ids"]) + [emb_id]
            inp = torch.tensor([ids], dtype=torch.long)
            mask = torch.ones_like(inp)
            t0 = time.perf_counter()
            if hasattr(model, "model") and hasattr(model.model, "language_model"):
                out = model.model.language_model(input_ids=inp, attention_mask=mask, use_cache=False)
                hidden = out.last_hidden_state[0, -1].detach().to(torch.float32).cpu().numpy()
            elif hasattr(model, "language_model"):
                out = model.language_model(input_ids=inp, attention_mask=mask, use_cache=False)
                hidden = out.last_hidden_state[0, -1].detach().to(torch.float32).cpu().numpy()
            else:
                out = model(input_ids=inp, attention_mask=mask)
                hs = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
                hidden = hs[0, -1].detach().to(torch.float32).cpu().numpy()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            arrays[f"{c['id']}__input_ids"] = np.asarray(ids, dtype=np.int64)
            arrays[f"{c['id']}__last_hidden"] = hidden.astype(np.float32)
            norms = {}
            for d in mrl_dims:
                vec = bf16_prefix_pool(hidden, output_dim, d)
                arrays[f"{c['id']}__{d}"] = vec.astype(np.float32)
                norms[str(d)] = float(np.linalg.norm(vec.astype(np.float64)))
            case_records.append({
                "id": c["id"],
                "bucket": c["bucket"],
                "text": c["text"],
                "text_sha256": hashlib.sha256(c["text"].encode("utf-8")).hexdigest(),
                "token_count": len(ids),
                "ids_sha256": hashlib.sha256(",".join(str(v) for v in ids).encode("ascii")).hexdigest(),
                "forward_ms": round(elapsed_ms, 2),
                "norms": norms,
                "finite": bool(np.isfinite(hidden).all()),
            })
            print(f"collected {c['id']}: tokens={len(ids)} forward_ms={elapsed_ms:.1f} finite={case_records[-1]['finite']}", flush=True)
            gc.collect()

    after_snap = snapshot_dir(model_dir)
    np.savez(out_dir / "vectors.npz", **arrays)
    peak_rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    manifest = {
        "model_id": args.model_id,
        "model_dir": str(model_dir),
        "dtype": args.dtype,
        "device": "cpu",
        "runtime": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "numpy": np.__version__,
            "platform": platform.platform(),
            "machine": platform.machine(),
        },
        "config_summary": {
            "architectures": config.get("architectures"),
            "model_type": config.get("model_type"),
            "hidden_size": config["text_config"]["hidden_size"],
            "num_hidden_layers": config["text_config"]["num_hidden_layers"],
            "num_attention_heads": config["text_config"]["num_attention_heads"],
            "num_key_value_heads": config["text_config"]["num_key_value_heads"],
            "head_dim": config["text_config"]["head_dim"],
            "intermediate_size": config["text_config"]["intermediate_size"],
            "linear_num_key_heads": config["text_config"]["linear_num_key_heads"],
            "linear_num_value_heads": config["text_config"]["linear_num_value_heads"],
            "linear_key_head_dim": config["text_config"]["linear_key_head_dim"],
            "linear_value_head_dim": config["text_config"]["linear_value_head_dim"],
            "vocab_size": config["text_config"]["vocab_size"],
            "embedding_token_id": emb_id,
            "embedding_dimension": output_dim,
            "matryoshka_dimensions": mrl_dims,
            "pooling_type": config.get("pooling_type"),
            "pooling_normalization": pooling_norm,
            "max_tokens": config["embedding_inference"].get("max_tokens"),
        },
        "source_hashes": source_hashes,
        "source_readonly_unchanged": before_snap == after_snap,
        "load_seconds": round(load_s, 3),
        "peak_rss_bytes": peak_rss,
        "cases": case_records,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {out_dir / 'manifest.json'} and vectors.npz (unchanged={manifest['source_readonly_unchanged']})")
    return 0 if manifest["source_readonly_unchanged"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
