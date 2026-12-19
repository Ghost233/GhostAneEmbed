#!/usr/bin/env python3
"""Collect independent official PyTorch CPU references for WeMM-Embedding-4B (T50).

External acceptance tooling only; the native ghost-ane-embed binary has zero Python
dependency. The model directory is opened strictly read-only and snapshotted before
and after the run.

The 4B HF packaging declares no WeMM embedding_inference block, so the collector
derives the profile from the checkpoint metadata it does declare (matryoshka_dimensions,
text_config.hidden_size, the shared <embedding> token) and records two reference
protocols for every vector:
  * official_*: the model-card semantics (last hidden -> F.normalize; MRL prefix ->
    F.normalize), and
  * bf16_prefix_*: the engine family protocol (bf16 cast -> prefix -> normalize),
so a later acceptance report can attribute differences instead of conflating them.

Image fixtures are lossless PNGs (see IMAGE_CASES); each case renders the official
processor chat template and runs the official multimodal forward on CPU.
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

IMAGE_CASES = [
    {
        "id": "image-square-only",
        "image": "square_gradient_96x96.png",
        "http_input": {"image": "square_gradient_96x96.png"},
        "mode": "image-only",
        "mrl": False,
    },
    {
        "id": "image-wide-text-appended",
        "image": "wide_landscape_640x240.png",
        "http_input": {
            "image": "wide_landscape_640x240.png",
            "text": "a wide mountain lake at sunrise with warm orange sky",
        },
        "mode": "joint-text-then-image",
        "mrl": True,
    },
    {
        "id": "image-portrait-array-first",
        "image": "portrait_shapes_180x480.png",
        "http_input": [
            {"image": "portrait_shapes_180x480.png"},
            {"text": "a tall portrait of geometric shapes"},
        ],
        "mode": "joint-image-then-text",
        "mrl": False,
    },
    {
        "id": "image-asymmetric-explicit-middle",
        "image": "asymmetric_333x197.png",
        "http_input": {
            "text": "left side <|image|> right side",
            "image": "asymmetric_333x197.png",
        },
        "mode": "joint-explicit-middle",
        "mrl": False,
    },
]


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


def text_cases() -> list[dict]:
    para_en = (
        "Distributed retrieval systems index dense normalized vectors produced by hybrid state-space "
        "and attention backbones. Exact prefix truncation under Matryoshka representation learning "
        "lets storage tiers trade dimensionality for recall without re-encoding documents. "
    )
    para_zh = (
        "在本地离线部署场景下，向量引擎需要对长文本保持分块递推状态一致，"
        "并在不同长度桶和输出维度上满足有限值、单位范数和余弦相似度门限。"
    )
    return [
        {"id": "short_en_weather", "bucket": "64", "text": "What is the weather in Tokyo tomorrow?"},
        {"id": "short_zh_ai", "bucket": "64", "text": "苹果芯片上的神经网络引擎如何加速多模态向量检索？"},
        {"id": "short_code_math", "bucket": "64", "text": "Compute L2 normalization of a bfloat16 prefix vector x[:d] before cosine similarity."},
        {"id": "len_512_en", "bucket": "512", "text": (para_en * 12).strip()},
        {"id": "len_2048_mixed", "bucket": "2048", "text": ((para_en + para_zh) * 32).strip()},
        {"id": "len_8192_en", "bucket": "8192", "text": (para_en * 195).strip()},
    ]


def pool_official(hidden: np.ndarray, dim: int | None):
    import torch
    import torch.nn.functional as F

    x = torch.as_tensor(hidden, dtype=torch.float32)
    if dim is not None:
        x = x[:dim]
    return F.normalize(x, p=2, dim=-1).numpy()


def pool_bf16_prefix(hidden: np.ndarray, output_dim: int, dim: int | None):
    import torch
    import torch.nn.functional as F

    x = torch.as_tensor(hidden, dtype=torch.float32)[:output_dim].to(torch.bfloat16)
    if dim is not None:
        x = x[:dim]
    return F.normalize(x, p=2, dim=-1).float().numpy()


def profile_from_config(config: dict) -> dict:
    text = config["text_config"]
    hidden = int(text["hidden_size"])
    dimension = int(config.get("embedding_dimension", hidden))
    dims = config.get("matryoshka_dimensions", config.get("mrl_dimensions"))
    if dims is None:
        dims = [d for d in (64, 128, 256, 512, 1024, 2048, 4096) if d <= dimension]
    dims = sorted({int(d) for d in dims if 1 <= int(d) <= dimension} | {dimension})
    return {
        "hidden_size": hidden,
        "embedding_dimension": dimension,
        "matryoshka_dimensions": dims,
        "pooling_type": config.get("pooling_type", "LAST"),
        "pooling_normalization": config.get("embedding_inference", {}).get("pooling_normalization"),
        "max_tokens": config.get("embedding_inference", {}).get("max_tokens"),
        "embedding_token_id": config.get("embedding_token_id"),
    }


def build_messages_for_image(http_input):
    content = []
    if isinstance(http_input, list):
        for part in http_input:
            if "image" in part:
                content.append({"type": "image", "image": part["image"]})
            if "text" in part:
                content.append({"type": "text", "text": part["text"]})
        return [{"role": "user", "content": content}]
    text = http_input.get("text", "")
    if "<|image|>" in text:
        before, after = text.split("<|image|>", 1)
        if before.strip():
            content.append({"type": "text", "text": before.strip()})
        content.append({"type": "image", "image": http_input["image"]})
        if after.strip():
            content.append({"type": "text", "text": after.strip()})
    else:
        if text.strip():
            content.append({"type": "text", "text": text.strip()})
        content.append({"type": "image", "image": http_input["image"]})
    return [{"role": "user", "content": content}]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32")
    parser.add_argument("--model-id", default="tencent/WeMM-Embedding-4B")
    parser.add_argument("--images-dir", default=str(Path(__file__).resolve().parent / "images"))
    parser.add_argument("--only", choices=("all", "text", "vision"), default="all")
    parser.add_argument("--skip-8192", action="store_true")
    args = parser.parse_args()

    import torch
    import transformers
    from PIL import Image
    from transformers import AutoModel, AutoProcessor

    model_dir = Path(args.model_dir).resolve()
    images_dir = Path(args.images_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    before_snap = snapshot_dir(model_dir)
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    profile = profile_from_config(config)
    output_dim = profile["embedding_dimension"]
    mrl_dims = profile["matryoshka_dimensions"]

    source_hashes = {}
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "modules.json", "model.safetensors.index.json"):
        p = model_dir / name
        if p.is_file():
            source_hashes[name] = sha256_file(p)
    if (model_dir / "model.safetensors.index.json").is_file():
        idx = json.loads((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
        for shard in sorted(set(idx["weight_map"].values())):
            source_hashes[shard] = sha256_file(model_dir / shard)
    elif (model_dir / "model.safetensors").is_file():
        source_hashes["model.safetensors"] = sha256_file(model_dir / "model.safetensors")

    processor = AutoProcessor.from_pretrained(str(model_dir), trust_remote_code=True, local_files_only=True)
    emb_id = int(processor.tokenizer.convert_tokens_to_ids("<embedding>"))
    profile["embedding_token_id"] = emb_id
    torch_dtype = torch.float32 if args.dtype == "float32" else torch.bfloat16

    t_load = time.perf_counter()
    model = AutoModel.from_pretrained(
        str(model_dir),
        trust_remote_code=True,
        local_files_only=True,
        dtype=torch_dtype,
        attn_implementation="sdpa",
    ).to("cpu").eval()
    if args.dtype == "float32":
        model = model.float()
    load_s = time.perf_counter() - t_load
    print(f"Loaded {args.model_id} CPU {args.dtype} in {load_s:.2f}s (out_dim={output_dim}, emb_id={emb_id})", flush=True)

    arrays = {}
    text_records = []
    image_records = []
    with torch.inference_mode():
        if args.only in ("all", "text"):
            cases = text_cases()
            if args.skip_8192:
                cases = [c for c in cases if c["bucket"] != "8192"]
            for c in cases:
                rendered = "<|im_start|>user\n" + c["text"] + "<|im_end|>\n"
                ids = list(processor.tokenizer(rendered, add_special_tokens=False)["input_ids"]) + [emb_id]
                inp = torch.tensor([ids], dtype=torch.long)
                mask = torch.ones_like(inp)
                t0 = time.perf_counter()
                model.model.rope_deltas = None
                out = model.model(input_ids=inp, attention_mask=mask, use_cache=False)
                hidden = out.last_hidden_state[0, -1].detach().to(torch.float32).cpu().numpy()
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                finite = bool(np.isfinite(hidden).all())
                arrays[f"{c['id']}__input_ids"] = np.asarray(ids, dtype=np.int64)
                arrays[f"{c['id']}__last_hidden"] = hidden.astype(np.float32)
                norms = {}
                for d in mrl_dims:
                    prefix = None if d == output_dim else d
                    official = pool_official(hidden, prefix)
                    protocol = pool_bf16_prefix(hidden, output_dim, prefix)
                    arrays[f"{c['id']}__official_{d}"] = official.astype(np.float32)
                    arrays[f"{c['id']}__bf16_prefix_{d}"] = protocol.astype(np.float32)
                    norms[str(d)] = {
                        "official": float(np.linalg.norm(official.astype(np.float64))),
                        "bf16_prefix": float(np.linalg.norm(protocol.astype(np.float64))),
                    }
                text_records.append({
                    "id": c["id"],
                    "bucket": c["bucket"],
                    "text": c["text"],
                    "text_sha256": hashlib.sha256(c["text"].encode("utf-8")).hexdigest(),
                    "token_count": len(ids),
                    "ids_sha256": hashlib.sha256(",".join(str(v) for v in ids).encode("ascii")).hexdigest(),
                    "finite": finite,
                    "forward_ms": round(elapsed_ms, 2),
                    "norms": norms,
                })
                print(f"[text] {c['id']}: tokens={len(ids)} forward_ms={elapsed_ms:.1f} finite={finite}", flush=True)
                gc.collect()

        if args.only in ("all", "vision"):
            for case in IMAGE_CASES:
                img_path = images_dir / case["image"]
                pil_img = Image.open(img_path).convert("RGB")
                messages = build_messages_for_image(case["http_input"])
                rendered = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
                inputs = processor(text=rendered, images=[pil_img], return_tensors="pt")
                ids = inputs["input_ids"][0].tolist()
                if not ids or ids[-1] != emb_id:
                    raise RuntimeError(f"{case['id']}: official processor did not append <embedding> id {emb_id}")
                t0 = time.perf_counter()
                model.model.rope_deltas = None
                out = model.model(**inputs, use_cache=False)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                hidden = out.last_hidden_state[0, -1].detach().to(torch.float32).cpu().numpy()
                finite = bool(np.isfinite(hidden).all())
                case_dims = mrl_dims if case["mrl"] else [output_dim]
                arrays[f"{case['id']}__input_ids"] = np.asarray(ids, dtype=np.int64)
                arrays[f"{case['id']}__last_hidden"] = hidden.astype(np.float32)
                for d in case_dims:
                    prefix = None if d == output_dim else d
                    arrays[f"{case['id']}__official_{d}"] = pool_official(hidden, prefix).astype(np.float32)
                    arrays[f"{case['id']}__bf16_prefix_{d}"] = pool_bf16_prefix(hidden, output_dim, prefix).astype(np.float32)
                record = {
                    "id": case["id"],
                    "image": case["image"],
                    "image_sha256": sha256_file(img_path),
                    "mode": case["mode"],
                    "http_input": case["http_input"],
                    "rendered_template": rendered,
                    "token_count": len(ids),
                    "ids_sha256": hashlib.sha256(",".join(str(v) for v in ids).encode("ascii")).hexdigest(),
                    "image_grid_thw": inputs["image_grid_thw"][0].tolist(),
                    "pixel_values_shape": list(inputs["pixel_values"].shape),
                    "mrl_dims": case_dims,
                    "finite": finite,
                    "forward_ms": round(elapsed_ms, 2),
                }
                if case["mrl"]:
                    record["norms"] = {
                        str(d): {
                            "official": float(np.linalg.norm(arrays[f"{case['id']}__official_{d}"].astype(np.float64))),
                            "bf16_prefix": float(np.linalg.norm(arrays[f"{case['id']}__bf16_prefix_{d}"].astype(np.float64))),
                        }
                        for d in case_dims
                    }
                image_records.append(record)
                print(f"[vision] {case['id']}: tokens={len(ids)} grid={record['image_grid_thw']} forward_ms={elapsed_ms:.1f} finite={finite} dims={case_dims}", flush=True)
                gc.collect()

    after_snap = snapshot_dir(model_dir)
    np.savez(out_dir / "vectors.npz", **arrays)
    peak_rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    manifest = {
        "schema": "ghostane-t50-wemm-4b-reference-v1",
        "tool": "tools/t50_reference/collect_official.py",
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
            "processor_class": type(processor).__name__,
        },
        "config_summary": {
            "architectures": config.get("architectures"),
            "auto_map": config.get("auto_map"),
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
            "max_position_embeddings": config["text_config"].get("max_position_embeddings"),
            "embedding_token_id": emb_id,
            "embedding_dimension": output_dim,
            "matryoshka_dimensions": mrl_dims,
            "pooling_type": profile["pooling_type"],
            "pooling_normalization": profile["pooling_normalization"],
            "max_tokens": profile["max_tokens"],
            "vision_config": config.get("vision_config"),
            "audio_config_present": config.get("audio_config") is not None,
        },
        "source_hashes": source_hashes,
        "source_readonly_unchanged": before_snap == after_snap,
        "load_seconds": round(load_s, 3),
        "peak_rss_bytes": peak_rss,
        "text_cases": text_records,
        "image_cases": image_records,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {out_dir / 'manifest.json'} and vectors.npz (unchanged={manifest['source_readonly_unchanged']})")
    return 0 if manifest["source_readonly_unchanged"] else 1


if __name__ == "__main__":
    raise SystemExit(main())