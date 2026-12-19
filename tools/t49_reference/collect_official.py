#!/usr/bin/env python3
"""Collect independent official PyTorch CPU FP32 references for WeMM-Embedding-2B (T49).

External acceptance tooling only; the native ghost-ane-embed binary has zero Python dependency.
Uses lossless PNG image fixtures to avoid libjpeg vs ImageIO decode differences.
Keeps the official model directory strictly read-only.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import io
import json
import os
import platform
import resource
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

MRL_DIMS = [64, 128, 256, 512, 1024, 2048]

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
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot_dir(root: Path) -> list[dict]:
    entries = []
    for p in sorted(root.iterdir()):
        if p.is_file():
            st = p.stat()
            entries.append({"name": p.name, "bytes": int(st.st_size), "mtime_ns": int(st.st_mtime_ns)})
    return entries


def write_npz(path: Path, arrays: dict) -> None:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as z:
        for name, arr in arrays.items():
            arr = np.ascontiguousarray(arr)
            buf = io.BytesIO()
            np.save(buf, arr, allow_pickle=False)
            z.writestr(name + ".npy", buf.getvalue())


def build_text_cases(tokenizer, emb_id: int) -> list[dict]:
    para_en = (
        "Distributed retrieval systems index dense normalized vectors produced by hybrid state-space "
        "and attention backbones. Exact prefix truncation under Matryoshka representation learning "
        "lets storage tiers trade dimensionality for recall without re-encoding documents. "
    )
    para_zh = (
        "在本地离线部署场景下，向量引擎需要对长文本保持分块递推状态一致，"
        "并在不同长度桶和输出维度上满足有限值、单位范数和余弦相似度门限。"
    )
    def count_toks(text: str) -> int:
        rendered = "<|im_start|>user\n" + text + "<|im_end|>\n"
        return len(tokenizer(rendered, add_special_tokens=False)["input_ids"]) + 1

    # Pick exact repetition counts targeting 512, 2048, and 8192 buckets cleanly.
    n512 = 1
    while count_toks((para_en * (n512 + 1)).strip()) <= 500:
        n512 += 1
    n2048 = n512
    while count_toks(((para_en + para_zh) * (n2048 + 1)).strip()) <= 2000:
        n2048 += 1
    n8192 = n2048
    while count_toks((para_en * (n8192 + 1)).strip()) <= 8100:
        n8192 += 1
    return [
        {"id": "short_en_weather", "bucket": "64", "text": "What is the weather in Tokyo tomorrow?"},
        {"id": "short_zh_ai", "bucket": "64", "text": "苹果芯片上的神经网络引擎如何加速多模态向量检索？"},
        {"id": "short_code_math", "bucket": "64", "text": "Compute L2 normalization of a bfloat16 prefix vector x[:d] before cosine similarity."},
        {"id": "len_512_en", "bucket": "512", "text": (para_en * n512).strip()},
        {"id": "len_2048_mixed", "bucket": "2048", "text": ((para_en + para_zh) * n2048).strip()},
        {"id": "len_8192_en", "bucket": "8192", "text": (para_en * n8192).strip()},
    ]


def bf16_prefix_pool(hidden_np: np.ndarray, output_dim: int, dim: int) -> np.ndarray:
    import torch
    import torch.nn.functional as F

    x = torch.as_tensor(hidden_np, dtype=torch.float32)[:output_dim].to(torch.bfloat16)[:dim]
    return F.normalize(x, p=2, dim=-1).float().numpy().astype(np.float32)


def fp32_prefix_pool(hidden_np: np.ndarray, dim: int) -> np.ndarray:
    x = hidden_np[:dim].astype(np.float64)
    n = np.linalg.norm(x)
    return (x / (n if n > 1e-12 else 1e-12)).astype(np.float32)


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
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--images-dir", default=str(Path(__file__).resolve().parent / "images"))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32")
    ap.add_argument("--model-id", default="tencent/WeMM-Embedding-2B")
    ap.add_argument("--skip-8192", action="store_true")
    ap.add_argument("--only", choices=("all", "text", "vision"), default="all")
    args = ap.parse_args()

    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "0")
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
    tok_cfg = json.loads((model_dir / "tokenizer.json").read_text(encoding="utf-8"))
    emb_id = next(int(t["id"]) for t in tok_cfg["added_tokens"] if t["content"] == "<embedding>")
    output_dim = int(config["text_config"]["hidden_size"])
    mrl_dims = sorted(
        set(int(d) for d in config.get("matryoshka_dimensions", []) if 1 <= int(d) <= output_dim)
        | {output_dim}
    )

    source_hashes = {}
    for name in ("config.json", "tokenizer.json", "model.safetensors"):
        p = model_dir / name
        if p.is_file():
            source_hashes[name] = sha256_file(p)

    processor = AutoProcessor.from_pretrained(str(model_dir), trust_remote_code=True, local_files_only=True)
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

    text_arrays = {}
    text_cases = []
    if args.only in ("all", "text"):
        cases = build_text_cases(processor.tokenizer, emb_id)
        if args.skip_8192:
            cases = [c for c in cases if c["bucket"] != "8192"]
        with torch.inference_mode():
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
                text_arrays[f"{c['id']}__input_ids"] = np.asarray(ids, dtype=np.int64)
                text_arrays[f"{c['id']}__last_hidden"] = hidden.astype(np.float32)
                norms = {}
                for d in mrl_dims:
                    vec = bf16_prefix_pool(hidden, output_dim, d)
                    text_arrays[f"{c['id']}__{d}"] = vec
                    text_arrays[f"{c['id']}__fp32_{d}"] = fp32_prefix_pool(hidden, d)
                    norms[str(d)] = float(np.linalg.norm(vec.astype(np.float64)))
                # Also verify WeMMEmbedding.embedding() matches full dim
                text_cases.append({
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
                print(f"[text] {c['id']} ({c['bucket']}): tokens={len(ids)} fwd_ms={elapsed_ms:.1f} finite={text_cases[-1]['finite']}", flush=True)
                gc.collect()
        write_npz(out_dir / "text_vectors.npz", text_arrays)

    image_cases = []
    if args.only in ("all", "vision"):
        with torch.inference_mode():
            for case in IMAGE_CASES:
                img_path = images_dir / case["image"]
                pil_img = Image.open(img_path).convert("RGB")
                msgs = build_messages_for_image(case["http_input"])
                rendered = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
                inputs = processor(text=rendered, images=[pil_img], return_tensors="pt")
                if "pixel_values" in inputs:
                    inputs["pixel_values"] = inputs["pixel_values"].to(torch_dtype)
                captured = {}

                def merger_hook(_module, _args, output):
                    captured["image_embeds"] = output.detach().to(torch.float32).cpu().numpy()

                hook = model.model.visual.merger.register_forward_hook(merger_hook)
                t0 = time.perf_counter()
                model.model.rope_deltas = None
                out = model.model(**inputs, use_cache=False)
                fwd_s = time.perf_counter() - t0
                hook.remove()

                hidden = out.last_hidden_state[0, -1].detach().to(torch.float32).cpu().numpy()
                image_embeds = captured["image_embeds"].astype(np.float32)
                pixel_values = inputs["pixel_values"].detach().to(torch.float32).cpu().numpy().astype(np.float32)
                grid = inputs["image_grid_thw"][0].tolist()
                input_ids = inputs["input_ids"][0].tolist()
                expected_tokens = int(grid[1] * grid[2] // 4)
                assert image_embeds.shape == (expected_tokens, output_dim), image_embeds.shape
                final = bf16_prefix_pool(hidden, output_dim, output_dim)
                arrays = {
                    "final": final,
                    "final_fp32": fp32_prefix_pool(hidden, output_dim),
                    "last_hidden": hidden.astype(np.float32),
                    "image_embeds": image_embeds,
                    "pixel_values": pixel_values,
                    "input_ids": np.asarray(input_ids, dtype=np.int64),
                }
                mrl_dims_case = MRL_DIMS if case.get("mrl") else [output_dim]
                for d in mrl_dims_case:
                    arrays[f"mrl_{d}"] = bf16_prefix_pool(hidden, output_dim, d)
                    arrays[f"mrl_fp32_{d}"] = fp32_prefix_pool(hidden, d)
                npz_path = out_dir / f"{case['id']}.npz"
                write_npz(npz_path, arrays)
                norm = float(np.linalg.norm(final.astype(np.float64)))
                finite = bool(np.isfinite(final).all() and np.isfinite(image_embeds).all() and np.isfinite(pixel_values).all())
                print(f"[vision] {case['id']}: L={len(input_ids)} grid={grid} tokens={expected_tokens} fwd={fwd_s:.2f}s norm={norm:.6f} finite={finite} mrl={mrl_dims_case}", flush=True)
                image_cases.append({
                    "id": case["id"],
                    "image": case["image"],
                    "image_sha256": sha256_file(img_path),
                    "mode": case["mode"],
                    "http_input": case["http_input"],
                    "rendered_template": rendered,
                    "image_grid_thw": grid,
                    "image_tokens": expected_tokens,
                    "token_count": len(input_ids),
                    "input_ids": input_ids,
                    "mrl_dims": mrl_dims_case,
                    "vector_file": npz_path.name,
                    "vector_sha256": sha256_file(npz_path),
                    "final_norm": norm,
                    "finite": finite,
                    "reference_forward_s": round(fwd_s, 3),
                })
                gc.collect()

    after_snap = snapshot_dir(model_dir)
    peak_rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    manifest = {
        "schema": "ghostane-t49-wemm-2b-reference-v1",
        "tool": "tools/t49_reference/collect_official.py",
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
            "has_audio_config": "audio_config" in config,
            "hidden_size": config["text_config"]["hidden_size"],
            "num_hidden_layers": config["text_config"]["num_hidden_layers"],
            "intermediate_size": config["text_config"]["intermediate_size"],
            "num_attention_heads": config["text_config"]["num_attention_heads"],
            "num_key_value_heads": config["text_config"]["num_key_value_heads"],
            "head_dim": config["text_config"]["head_dim"],
            "linear_num_key_heads": config["text_config"]["linear_num_key_heads"],
            "linear_num_value_heads": config["text_config"]["linear_num_value_heads"],
            "vocab_size": config["text_config"]["vocab_size"],
            "max_position_embeddings": config["text_config"]["max_position_embeddings"],
            "embedding_token_id_from_tokenizer": emb_id,
            "output_dimension": output_dim,
            "matryoshka_dimensions": mrl_dims,
            "vision_config": config["vision_config"],
        },
        "source_hashes": source_hashes,
        "source_readonly_unchanged": before_snap == after_snap,
        "load_seconds": round(load_s, 3),
        "peak_rss_bytes": peak_rss,
        "text_cases": text_cases,
        "image_cases": image_cases,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {out_dir / 'manifest.json'} (unchanged={manifest['source_readonly_unchanged']})", flush=True)
    return 0 if manifest["source_readonly_unchanged"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
