#!/usr/bin/env python3
"""External official PyTorch reference for T40 WeMM 0.9B vision + joint image/text.

Runs only in an external acceptance venv (any Python with
torch + transformers==5.11.0 + Pillow + numpy). The native engine never imports or launches
Python. Every sample is tokenized and preprocessed by the checkpoint's own official
processor; the reference forward is FP32 CPU over the read-only BF16 checkpoint.
"""
from __future__ import annotations
import argparse, hashlib, io, json, os, platform, time, zipfile
from pathlib import Path
import numpy as np

CASES = [
    {"id": "image-square-only", "image": "square_gradient_96x96.png",
     "http_input": {"image": "square_gradient_96x96.png"}, "text": None, "mode": "image-only"},
    {"id": "image-wide-text-appended", "image": "wide_landscape_640x240.jpg",
     "http_input": {"image": "wide_landscape_640x240.jpg", "text": "a wide mountain lake at sunrise with warm orange sky"},
     "text": "a wide mountain lake at sunrise with warm orange sky", "mode": "joint-text-then-image"},
    {"id": "image-portrait-array-first", "image": "portrait_shapes_180x480.webp",
     "http_input": [{"image": "portrait_shapes_180x480.webp"}, {"text": "a tall portrait of geometric shapes"}],
     "text": "a tall portrait of geometric shapes", "mode": "joint-image-then-text"},
    {"id": "image-asymmetric-explicit-middle", "image": "asymmetric_333x197.webp",
     "http_input": {"text": "left side <|image|> right side", "image": "asymmetric_333x197.webp"},
     "text": "left side <|image|> right side", "mode": "joint-explicit-middle"},
    {"id": "image-large-text-appended", "image": "large_wide_1024x448.png",
     "http_input": {"image": "large_wide_1024x448.png", "text": "a large synthetic scene with a blue circle and yellow stripes"},
     "text": "a large synthetic scene with a blue circle and yellow stripes", "mode": "joint-text-then-image"},
]

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""): h.update(chunk)
    return h.hexdigest()

def write_npz(path, arrays):
    # Stored (uncompressed) little-endian float32 .npz readable by numpy and engine wemm_npz.
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as z:
        for name, arr in arrays.items():
            arr = np.ascontiguousarray(arr, dtype="<f4")
            buf = io.BytesIO(); np.save(buf, arr, allow_pickle=False)
            z.writestr(name + ".npy", buf.getvalue())

def canonical_and_official_text(case):
    # Reproduce embedding_http canonical_multimodal_prompt for one flat sample,
    # then map the canonical <|image|> placeholder to the official <image> token.
    inp = case["http_input"]
    if isinstance(inp, dict):
        has_text = "text" in inp and inp.get("text")
        has_image = "image" in inp
        if has_text and "<|image|>" in inp["text"]:
            canonical = inp["text"]
        else:
            pieces = []
            if has_text: pieces.append(inp["text"])
            if has_image: pieces.append("<|image|>")
            canonical = " ".join(pieces)
        return canonical, canonical.replace("<|image|>", "<image>")
    canonical = ""
    for part in inp:
        if "text" in part:
            if canonical and not canonical.endswith(" "): canonical += " "
            canonical += part["text"]
        if "image" in part:
            if canonical and not canonical.endswith(" "): canonical += " "
            canonical += "<|image|>"
    return canonical, canonical.replace("<|image|>", "<image>")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--images-dir", default=str(Path(__file__).resolve().parent / "images"))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--case", action="append", default=[])
    ap.add_argument("--stats-only", action="store_true")
    args = ap.parse_args()
    import torch
    from transformers import AutoProcessor, AutoModel
    import transformers
    model_dir = Path(args.model_dir).resolve()
    images_dir = Path(args.images_dir).resolve()
    out_dir = Path(args.out_dir).resolve(); out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    processor = AutoProcessor.from_pretrained(model_dir, trust_remote_code=True, local_files_only=True)
    model = AutoModel.from_pretrained(model_dir, trust_remote_code=True, local_files_only=True,
                                     dtype=torch.float32, attn_implementation="sdpa").eval()
    load_s = time.time() - t0
    manifest = {
        "schema": "ghostane-wemm-vision-reference-v1",
        "tool": "tools/wemm_vision_reference/generate_reference.py",
        "model_id": "tencent/WeMM-Embedding-Omni-0.9B",
        "model_dir": str(model_dir),
        "reference_device": "cpu", "reference_dtype": "float32",
        "torch": torch.__version__, "transformers": transformers.__version__,
        "python": platform.python_version(), "platform": platform.platform(),
        "processor_class": type(processor).__name__,
        "image_preprocess": {"factor": 32, "min_pixels": 64*32*32, "max_pixels": 8192*32*32,
                              "patch_size": 16, "temporal_patch_size": 2, "merge_size": 2,
                              "resample": "bicubic-antialias", "mean": [0.5,0.5,0.5], "std": [0.5,0.5,0.5]},
        "pooling_normalization": "bf16_prefix",
        "load_s": load_s,
        "source_files": {name: {"bytes": (model_dir/name).stat().st_size, "sha256": sha256_file(model_dir/name)}
                         for name in ["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
                                      "preprocessor_config.json", "processor_config.json", "processing_wemm_embedding.py",
                                      "modeling_qwen3_5.py", "embedding_output.py"] if (model_dir/name).is_file()},
        "cases": [],
    }
    sel = set(args.case)
    for case in CASES:
        if sel and case["id"] not in sel: continue
        image_path = images_dir / case["image"]
        canonical_text, official_text = canonical_and_official_text(case)
        media = [{"type": "image", "path": str(image_path)}]
        sample = {"conversations": [{"from": "human", "value": official_text}], "media": media}
        inputs, _trace = processor.prepare(sample, return_trace=True)
        moved = {k: v for k, v in inputs.items() if isinstance(v, torch.Tensor)}
        captured = {}
        def merger_hook(module, args, output): captured["image_embeds"] = output.detach().float().cpu().numpy()
        h = model.model.visual.merger.register_forward_hook(merger_hook)
        with torch.inference_mode():
            start = time.time()
            out = model(**moved, dimension=1024)
            fwd_s = time.time() - start
        h.remove()
        final = out.embeddings[0].detach().float().cpu().numpy().astype(np.float32)
        image_embeds = captured["image_embeds"].astype(np.float32)
        pixel_values = inputs["pixel_values"].detach().float().cpu().numpy().astype(np.float32)
        grid = inputs["image_grid_thw"][0].tolist()
        input_ids = inputs["input_ids"][0].tolist()
        position_ids = inputs["position_ids"][:, 0, :].tolist()
        expected_tokens = int(grid[1] * grid[2] // 4)
        assert image_embeds.shape[0] == expected_tokens, (image_embeds.shape, expected_tokens)
        assert pixel_values.shape[0] == grid[1] * grid[2], (pixel_values.shape, grid)
        stats = {"finite": bool(np.isfinite(final).all() and np.isfinite(image_embeds).all() and np.isfinite(pixel_values).all()),
                 "final_norm": float(np.linalg.norm(final.astype(np.float64))),
                 "image_embed_norms_min": float(np.linalg.norm(image_embeds.astype(np.float64), axis=1).min()),
                 "image_embed_norms_max": float(np.linalg.norm(image_embeds.astype(np.float64), axis=1).max()),
                 "pixel_min": float(pixel_values.min()), "pixel_max": float(pixel_values.max())}
        print(f"{case['id']}: L={len(input_ids)} grid={grid} image_tokens={expected_tokens} fwd={fwd_s:.2f}s final_norm={stats['final_norm']:.8f} finite={stats['finite']}", flush=True)
        entry = {"id": case["id"], "image": case["image"], "image_bytes": image_path.stat().st_size,
                 "image_sha256": sha256_file(image_path), "mode": case["mode"],
                 "http_input": case["http_input"], "canonical_text": canonical_text, "official_text": official_text,
                 "image_grid_thw": grid, "image_tokens": expected_tokens, "token_count": len(input_ids),
                 "input_ids": input_ids, "position_ids": position_ids,
                 "vector_file": case["id"] + ".npz", "stats": stats,
                 "reference_forward_s": fwd_s}
        if not args.stats_only:
            arrays = {"final": final, "image_embeds": image_embeds, "pixel_values": pixel_values,
                      "position_ids": np.asarray(position_ids, dtype=np.float32)}
            npz_path = out_dir / entry["vector_file"]
            write_npz(npz_path, arrays)
            entry["vector_bytes"] = npz_path.stat().st_size
            entry["vector_sha256"] = sha256_file(npz_path)
        manifest["cases"].append(entry)
    if not args.stats_only:
        (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print("load_s", load_s, "manifest cases", len(manifest["cases"]))

if __name__ == "__main__": main()
