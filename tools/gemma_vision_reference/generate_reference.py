#!/usr/bin/env python3
"""Generate official FP32 PyTorch multimodal reference vectors for T34.

The engine runtime has no Python dependency. This script belongs to the
external acceptance environment: it verifies the read-only official inputs,
runs google/embeddinggemma-2 in FP32 on CPU through the official
AutoProcessor + AutoModel path and saves deterministic reference vectors for
single-image, image+text and MRL requests.
"""

import argparse
import hashlib
import json
import os
import platform
import time
from pathlib import Path

EXPECTED_MODEL_ID = "google/embeddinggemma-2"
EXPECTED_REVISION = "f9972ac22e696a105c482202646979e33e4b5a1e"
EXPECTED_FILES = {
    "model.safetensors": (1488915288, "197a32965d4b1105faf060417baa899e193fb73cd401f42ec9295234d5553d79"),
    "tokenizer.json": (32170510, "4d777ef5bdc1aa36227abdfb77c3e49e7b9c892d16e1b6bda41c393504828be4"),
    "config.json": (4455, "b8f1e9931b57fbc054acdb445c41765d55b0074c58d145fa82839941ad1b5bb3"),
    "tokenizer_config.json": (1599, "17bd5d6e9364ca49a534e1502076593317c298d4a663623091ed45388f004874"),
    "modules.json": (413, "3d02572a0455b832de67fb8e63a54981bc7e8b46e337c95e917bd8122a533bfd"),
    "1_Pooling/config.json": (90, "8759bdf7c77efc7df7723f64856a593c8943b71ee38baf2a88771fbaf78438f9"),
    "2_Normalize/config.json": (97, "cdb09dfca347a56aa2d691744e38d5ad3c7cbc2834e7181272b9a15328b82524"),
    "preprocessor_config.json": (511, "ea2ae257e901064abdd98dceb19f2b0da06af600bed15e0f99f5c85c37ee9d78"),
    "processor_config.json": (1788, "168f6a08522f3ce5dea596d94d003af2fd691742d4f41fe1f9d8cce76bfbf69c"),
}
DIMENSIONS = [128, 256, 512, 768]
IMAGE_PLACEHOLDER = "<|image|>"

# (case id, image file relative to images dir, text or None)
# None text means an image-only request; its prompt is the bare placeholder.
# Explicit placeholder text keeps the placeholder position; otherwise the
# image placeholder is appended after the text ("<text> <|image|>").
CASES = [
    ("image-png-gradient-only", "vision_gradient_96x96.png", None),
    ("image-jpeg-landscape-only", "vision_landscape_320x180.jpg", None),
    ("image-webp-shapes-only", "vision_shapes_160x120.webp", None),
    ("image-text-png-circle", "vision_gradient_96x96.png", "a yellow circle and a blue rectangle"),
    ("image-text-jpeg-landscape", "vision_landscape_320x180.jpg", "snowy mountains under a bright sun in a blue sky"),
    ("image-text-webp-shapes", "vision_shapes_160x120.webp", "a red square, a green circle and a blue triangle"),
    ("image-text-jpeg-explicit-placeholder", "vision_landscape_320x180.jpg",
     "waterproof running shoes. <|image|> featuring a breathable mesh upper."),
]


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


def prompt_for(text):
    if text is None or text.strip() == "":
        return IMAGE_PLACEHOLDER
    if IMAGE_PLACEHOLDER in text:
        if text.count(IMAGE_PLACEHOLDER) != 1:
            raise SystemExit(f"unsupported multi-image prompt: {text!r}")
        return text
    return text + " " + IMAGE_PLACEHOLDER


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True,
                        help="Read-only official google/embeddinggemma-2 directory with processor configs")
    parser.add_argument("--images-dir", default=str(Path(__file__).resolve().parent / "images"))
    parser.add_argument("--out-dir", default=str(Path(__file__).resolve().parent / "references" / "google-embeddinggemma-2"))
    args = parser.parse_args()
    model_dir = Path(args.model_dir).resolve()
    images_dir = Path(args.images_dir).resolve()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    source = verify_sources(model_dir)

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    import torch
    import transformers
    from PIL import Image
    from transformers import AutoModel, AutoProcessor

    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    if config.get("model_type") != "embedding_gemma2" or config.get("architectures") != ["EmbeddingGemma2Model"]:
        raise SystemExit(f"unexpected official config: {config.get('model_type')} {config.get('architectures')}")
    if config.get("vision_config") is None:
        raise SystemExit("official config has no vision_config")

    torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
    processor = AutoProcessor.from_pretrained(str(model_dir), local_files_only=True)
    if type(processor).__name__ != "EmbeddingGemma2Processor":
        raise SystemExit(f"unexpected processor: {type(processor).__name__}")
    model = AutoModel.from_pretrained(str(model_dir), dtype=torch.float32, local_files_only=True)
    model.eval()

    cases = []
    timings = {}
    for case_id, image_rel, text in CASES:
        image_path = images_dir / image_rel
        if not image_path.is_file():
            raise SystemExit(f"missing image fixture: {image_path}")
        image = Image.open(image_path).convert("RGB")
        prompt = prompt_for(text)
        inputs = processor(text=prompt, images=[image], return_tensors="pt")
        token_ids = inputs["input_ids"][0].tolist()
        positions = inputs["image_position_ids"][0]
        valid_patches = int((positions != -1).all(dim=-1).sum().item())
        max_x = int(positions[valid_patches - 1, 0].item())
        max_y = int(positions[valid_patches - 1, 1].item())
        patch_cols = max_x + 1
        patch_rows = max_y + 1
        if patch_cols * patch_rows != valid_patches:
            raise SystemExit(f"unexpected patch grid for {case_id}: {patch_cols}x{patch_rows} vs {valid_patches}")
        soft_tokens = valid_patches // 9
        started = time.perf_counter()
        with torch.no_grad():
            output = model(**inputs)
            hidden = output.last_hidden_state.float()
            mask = inputs["attention_mask"][0].bool()
            if int(mask.sum().item()) != len(token_ids):
                raise SystemExit(f"attention mask mismatch for {case_id}")
            pooled = hidden[0][mask].mean(dim=0)
            mrl = {}
            for dim in DIMENSIONS:
                leading = pooled[:dim]
                norm = torch.linalg.vector_norm(leading)
                vector = (leading / norm).tolist()
                if len(vector) != dim or not all(isinstance(v, float) and abs(v) < 1e6 for v in vector):
                    raise SystemExit(f"invalid MRL reference embedding for {case_id} dim={dim}")
                mrl[str(dim)] = vector
        timings[case_id] = round((time.perf_counter() - started) * 1000.0, 2)
        cases.append({
            "id": case_id,
            "image_file": image_rel,
            "image_sha256": sha256_file(image_path),
            "text": text,
            "prompt": prompt,
            "token_ids": token_ids,
            "token_count": len(token_ids),
            "soft_tokens": soft_tokens,
            "valid_patches": valid_patches,
            "patch_grid": {"cols": patch_cols, "rows": patch_rows},
            "mrl_embeddings": mrl,
        })

    reference = {
        "format": "gemma-vision-reference/1",
        "model": {"id": EXPECTED_MODEL_ID, "revision": EXPECTED_REVISION, "license": "Apache-2.0"},
        "input_hashes": source,
        "reference": {
            "profile": "official-pytorch-fp32-cpu",
            "precision": "FP32 compute over the official BF16 checkpoint weights",
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "device": "cpu",
            "image_preprocessing": "AutoProcessor (Gemma4ImageProcessor): RGB, aspect-preserving bicubic resize to multiples of 48 px within 9*280 patches, /255, 16x16 patches padded to 2520",
            "sequence": "processor expands <|image|> to <|image> + 256/253/... image placeholder tokens + <image|>; auto bos/eos",
            "pooling": "mean over all real evaluated rows (text, special and image soft tokens) of last_hidden_state",
            "mrl_rule": "keep the leading d dimensions of the projected pooled vector, then L2-normalize again",
            "normalization": "L2",
            "dimensions": DIMENSIONS,
            "cosine_min": 0.999,
            "default_vision_budget": 280,
        },
        "cases": cases,
    }
    output_path = out_dir / "vision_cases.json"
    output_path.write_text(json.dumps(reference, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "format": "gemma-vision-reference-manifest/1",
        "generator": "tools/gemma_vision_reference/generate_reference.py",
        "model": reference["model"],
        "input_hashes": source,
        "reference": reference["reference"],
        "dimensions": DIMENSIONS,
        "cases": [{
            "id": c["id"], "image_file": c["image_file"], "image_sha256": c["image_sha256"],
            "token_count": c["token_count"], "soft_tokens": c["soft_tokens"],
            "patch_grid": c["patch_grid"],
        } for c in cases],
        "cases_json": {"sha256": sha256_file(output_path), "size": output_path.stat().st_size},
        "timings_ms": timings,
        "host": {"platform": platform.platform(), "machine": platform.machine(), "python": platform.python_version()},
    }
    manifest_path = out_dir / "vision_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {output_path} ({len(cases)} cases, sha256 {manifest['cases_json']['sha256']})")
    for c in cases:
        print(f"  {c['id']}: tokens={c['token_count']} soft_tokens={c['soft_tokens']} grid={c['patch_grid']} ref_ms={timings[c['id']]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
