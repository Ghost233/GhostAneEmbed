#!/usr/bin/env python3
"""Collect independent official PyTorch CPU BF16/FP32 references for WeMM-Embedding-Omni-9B (T48).

External acceptance tooling only; the native ghost-ane-embed binary has zero Python dependency.
Keeps the model directory strictly read-only. Drops visual/audio towers immediately after load
to keep peak memory comfortable on 64 GiB hosts.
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


def bf16_prefix_pool(hidden_np: np.ndarray, output_dim: int, dim: int | None):
    import torch
    import torch.nn.functional as F

    x = torch.as_tensor(hidden_np, dtype=torch.float32)[:output_dim].to(torch.bfloat16)
    if dim is not None:
        x = x[:dim]
    y = F.normalize(x, p=2, dim=-1).float().numpy()
    return y


def render_prompt(text: str) -> str:
    return "\n<" + "|im_start|>user\n" + text + "<" + "|im_end|>\n"


def build_exact_boundary(tokenizer, target_tokens: int, emb_id: int) -> tuple[str, dict]:
    def count_tokens(text: str) -> int:
        rendered = render_prompt(text)
        return len(tokenizer(rendered, add_special_tokens=False)["input_ids"]) + 1

    overhead = count_tokens("")
    payload_n = max(1, target_tokens - overhead)
    text = ("a " * payload_n).rstrip()
    n = count_tokens(text)
    while n < target_tokens:
        text += " a"
        n = count_tokens(text)
    while n > target_tokens and text.endswith(" a"):
        text = text[:-2]
        n = count_tokens(text)
    while n > target_tokens and text:
        text = text[:-1]
        n = count_tokens(text)
    rendered = render_prompt(text)
    ids = list(tokenizer(rendered, add_special_tokens=False)["input_ids"]) + [emb_id]
    if len(ids) != target_tokens:
        raise RuntimeError(f"boundary construction produced {len(ids)} tokens, expected {target_tokens}")
    return text, {
        "overhead_tokens": overhead,
        "unit_text": "a ",
        "token_count": len(ids),
        "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "ids_sha256": hashlib.sha256(",".join(str(v) for v in ids).encode("ascii")).hexdigest(),
        "rendered_sha256": hashlib.sha256(rendered.encode("utf-8")).hexdigest(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    parser.add_argument("--model-id", default="tencent/WeMM-Embedding-Omni-9B")
    parser.add_argument("--max-cases", type=int, default=0, help="0 = all cases")
    parser.add_argument("--include-long-8192", action="store_true")
    parser.add_argument("--verify-exact-32768-text", action="store_true",
                        help="Construct exact max_tokens (32768) and max_tokens+1 (32769) boundary texts with the official tokenizer.")
    parser.add_argument("--boundary-only", action="store_true",
                        help="Only construct boundary texts/metadata with the official tokenizer, then exit without loading model weights.")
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
    mrl_dims = sorted(
        set(int(d) for d in config.get("matryoshka_dimensions", []) if 1 <= int(d) <= output_dim) | {output_dim}
    )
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

    boundary_meta = None
    if args.verify_exact_32768_text:
        max_tokens = int(config["embedding_inference"]["max_tokens"])
        boundaries = {}
        for target in (max_tokens, max_tokens + 1):
            text_b, info_b = build_exact_boundary(tokenizer, target, emb_id)
            fname = f"boundary_{target}.txt"
            (out_dir / fname).write_text(text_b, encoding="utf-8")
            info_b["file"] = fname
            info_b["chars"] = len(text_b)
            boundaries[str(target)] = info_b
            print(f"prepared {fname} tokens={info_b['token_count']} overhead={info_b['overhead_tokens']} sha256={info_b['text_sha256']}", flush=True)
        boundary_meta = {
            "model_dir": str(model_dir),
            "max_tokens": max_tokens,
            "tokenizer": "official AutoTokenizer local_files_only",
            "boundaries": boundaries,
        }
        (out_dir / "boundary_meta.json").write_text(json.dumps(boundary_meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        if args.boundary_only:
            after_snap = snapshot_dir(model_dir)
            print(f"boundary-only done unchanged={before_snap == after_snap}", flush=True)
            return 0 if before_snap == after_snap else 1

    t_load = time.perf_counter()
    model = AutoModel.from_pretrained(
        str(model_dir),
        trust_remote_code=True,
        local_files_only=True,
        dtype=torch_dtype,
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
    ).eval()

    # Keep only the official language_model backbone to reduce CPU RAM footprint for 9B.
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        lm = model.model.language_model
        for attr in ("visual", "audio"):
            if hasattr(model.model, attr):
                setattr(model.model, attr, None)
        del model
    elif hasattr(model, "language_model"):
        lm = model.language_model
        for attr in ("visual", "audio"):
            if hasattr(model, attr):
                setattr(model, attr, None)
        del model
    else:
        lm = model
    gc.collect()
    lm = lm.to("cpu").eval()
    load_s = time.perf_counter() - t_load
    print(f"loaded language_model dtype={args.dtype} in {load_s:.2f}s", flush=True)

    cases = build_cases(args.include_long_8192)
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
            del out, inp, mask
            gc.collect()

    after_snap = snapshot_dir(model_dir)
    np.savez(out_dir / "vectors.npz", **arrays)
    peak_rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    manifest = {
        "model_id": args.model_id,
        "model_dir": str(model_dir),
        "dtype": args.dtype,
        "device": "cpu",
        "reference_note": f"Official AutoModel language_model forward in torch.{args.dtype} on CPU (visual/audio dropped after load for RAM headroom).",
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
    if boundary_meta is not None:
        manifest["boundary_meta"] = boundary_meta
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {out_dir / 'manifest.json'} and vectors.npz (unchanged={manifest['source_readonly_unchanged']}, peak_rss_gb={peak_rss/1e9:.2f})")
    return 0 if manifest["source_readonly_unchanged"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
