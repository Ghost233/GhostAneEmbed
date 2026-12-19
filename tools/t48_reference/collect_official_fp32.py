#!/usr/bin/env python3
"""Collect independent official PyTorch CPU FP32 references for all T48 Omni-9B cases.

Uses a text-only, memory-frugal loader: meta-initialized WeMMEmbeddingOmniModel, materializes
only the 426 model.language_model.* tensors as float32 (read-only BF16 -> FP32 on copy), never
allocates visual/audio weights, and keeps only one source tensor alive during loading.
Keeps model dir read-only and writes only to --out-dir.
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
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot_dir(root: Path) -> list[dict]:
    entries = []
    for p in sorted(root.iterdir()):
        if p.is_file():
            st = p.stat()
            entries.append({"name": p.name, "bytes": int(st.st_size), "mtime_ns": int(st.st_mtime_ns)})
    return entries


def build_cases(include_long_8192: bool) -> list[dict]:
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
    cases = short_cases + [
        {"id": "len_512_en", "bucket": "512", "text": (para_en * 12).strip()},
        {"id": "len_2048_mixed", "bucket": "2048", "text": ((para_en + para_zh) * 32).strip()},
    ]
    if include_long_8192:
        cases.append({"id": "len_8192_en", "bucket": "8192", "text": (para_en * 195).strip()})
    return cases


def render_prompt(text: str) -> str:
    return "\n<" + "|im_start|>user\n" + text + "<" + "|im_end|>\n"


def bf16_prefix_pool(hidden_np: np.ndarray, output_dim: int, dim: int | None) -> np.ndarray:
    import torch
    import torch.nn.functional as F

    x = torch.as_tensor(hidden_np, dtype=torch.float32)[:output_dim].to(torch.bfloat16)
    if dim is not None:
        x = x[:dim]
    return F.normalize(x, p=2, dim=-1).float().numpy()


def rss_gb() -> float:
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1e9


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--model-id", default="tencent/WeMM-Embedding-Omni-9B")
    parser.add_argument("--include-long-8192", action="store_true")
    parser.add_argument("--max-cases", type=int, default=0, help="0 = all cases")
    args = parser.parse_args()

    os.environ.setdefault("HF_HOME", "/Volumes/外挂/cache/hf-home")
    import torch
    import transformers
    from safetensors import safe_open
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    model_dir = Path(args.model_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    before_snap = snapshot_dir(model_dir)
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    emb_id = int(config["embedding_token_id"])
    output_dim = int(config["embedding_dimension"])
    mrl_dims = sorted(
        set(int(d) for d in config.get("matryoshka_dimensions", []) if 1 <= int(d) <= output_dim) | {output_dim}
    )
    pooling_norm = str(config["embedding_inference"]["pooling_normalization"])

    source_hashes = {}
    t_hash = time.perf_counter()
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
    hash_s = time.perf_counter() - t_hash
    print(f"source hashes done in {hash_s:.2f}s", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True, local_files_only=True)

    t_load = time.perf_counter()
    cfg = AutoConfig.from_pretrained(str(model_dir), trust_remote_code=True, local_files_only=True)
    with torch.device("meta"):
        full_model = AutoModel.from_config(cfg, trust_remote_code=True, dtype=torch.float32, attn_implementation="sdpa")
    lm = full_model.model.language_model
    del full_model
    gc.collect()
    lm = lm.to_empty(device="cpu")
    rot = lm.rotary_emb
    inv_freq, attn_scale = rot.compute_default_rope_parameters(rot.config, torch.device("cpu"))
    with torch.no_grad():
        rot.inv_freq.copy_(inv_freq.to(torch.float32))
        rot.original_inv_freq.copy_(inv_freq.to(torch.float32))
    rot.attention_scaling = float(attn_scale)

    params = dict(lm.named_parameters())
    weight_map = json.loads((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    text_keys = {k for k in weight_map if k.startswith("model.language_model.")}
    if len(params) != 426 or len(text_keys) != 426 or text_keys != {"model.language_model." + k for k in params}:
        raise RuntimeError(f"unexpected text-only parameter inventory: params={len(params)} text_keys={len(text_keys)}")
    shards = sorted({weight_map[k] for k in text_keys})
    loaded = 0
    for shard in shards:
        with safe_open(str(model_dir / shard), framework="pt", device="cpu") as f:
            for key in f.keys():
                if not key.startswith("model.language_model."):
                    continue
                local = key[len("model.language_model."):]
                target = params[local]
                with torch.no_grad():
                    target.copy_(f.get_tensor(key))
                loaded += 1
        gc.collect()
        print(f"loaded shard {shard}: total={loaded}/426 peak_rss_gb={rss_gb():.2f} elapsed_s={time.perf_counter()-t_load:.1f}", flush=True)
    if loaded != 426:
        raise RuntimeError(f"loaded {loaded} text tensors, expected 426")
    lm.eval()
    load_s = time.perf_counter() - t_load
    print(f"loaded text-only float32 language_model in {load_s:.2f}s peak_rss_gb={rss_gb():.2f}", flush=True)

    cases = build_cases(args.include_long_8192)
    if args.max_cases > 0:
        cases = cases[:args.max_cases]
    arrays = {}
    case_records = []
    failures = []
    with torch.inference_mode():
        for c in cases:
            try:
                rendered = render_prompt(c["text"])
                ids = list(tokenizer(rendered, add_special_tokens=False)["input_ids"]) + [emb_id]
                inp = torch.tensor([ids], dtype=torch.long)
                mask = torch.ones_like(inp)
                t0 = time.perf_counter()
                out = lm(input_ids=inp, attention_mask=mask, use_cache=False)
                hidden = out.last_hidden_state[0, -1].detach().to(torch.float32).cpu().numpy()
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                arrays[f"{c['id']}__input_ids"] = np.asarray(ids, dtype=np.int64)
                arrays[f"{c['id']}__last_hidden"] = hidden.astype(np.float32)
                norms = {}
                for d in mrl_dims:
                    vec = bf16_prefix_pool(hidden, output_dim, d)
                    arrays[f"{c['id']}__{d}"] = vec.astype(np.float32)
                    norms[str(d)] = float(np.linalg.norm(vec.astype(np.float64)))
                rec = {
                    "id": c["id"],
                    "bucket": c["bucket"],
                    "text": c["text"],
                    "text_sha256": hashlib.sha256(c["text"].encode("utf-8")).hexdigest(),
                    "token_count": len(ids),
                    "ids_sha256": hashlib.sha256(",".join(str(v) for v in ids).encode("ascii")).hexdigest(),
                    "forward_ms": round(elapsed_ms, 2),
                    "norms": norms,
                    "finite": bool(np.isfinite(hidden).all()),
                }
                case_records.append(rec)
                print(f"collected {c['id']}: tokens={len(ids)} forward_ms={elapsed_ms:.1f} finite={rec['finite']} peak_rss_gb={rss_gb():.2f}", flush=True)
                del out, inp, mask
                gc.collect()
            except Exception as e:
                failures.append({"id": c["id"], "error": str(e)})
                print(f"FAILED {c['id']}: {e}", flush=True)
                gc.collect()

    after_snap = snapshot_dir(model_dir)
    np.savez(out_dir / "vectors.npz", **arrays)
    peak_rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    manifest = {
        "model_id": args.model_id,
        "model_dir": str(model_dir),
        "dtype": "float32",
        "device": "cpu",
        "reference_note": "Official WeMMEmbeddingOmniModel language_model forward in torch.float32 on CPU; text-only weights (426 model.language_model.* tensors) materialized from read-only BF16 shards; visual/audio never allocated.",
        "weights_loading": "meta-initialized AutoModel.from_config; lm.to_empty(cpu); 426 text tensors copied one at a time BF16->FP32; rotary buffers reinitialized from official config",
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
        "hash_seconds": round(hash_s, 3),
        "load_seconds": round(load_s, 3),
        "peak_rss_bytes": peak_rss,
        "peak_rss_gb": round(peak_rss / 1e9, 3),
        "failures": failures,
        "cases": case_records,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {out_dir / 'manifest.json'} and vectors.npz (unchanged={manifest['source_readonly_unchanged']}, peak_rss_gb={peak_rss/1e9:.2f}, failures={len(failures)})", flush=True)
    ok = manifest["source_readonly_unchanged"] and not failures and all(r["finite"] for r in case_records) and len(case_records) == len(cases)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
