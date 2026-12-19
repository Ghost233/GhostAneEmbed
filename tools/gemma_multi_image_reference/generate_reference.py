#!/usr/bin/env python3
"""Generate official FP32 PyTorch references for T35 interleaved multi-image documents.

External acceptance-side tooling only: the compiled engine never depends on Python.
The official AutoProcessor tokenizes each canonical prompt (one <|image|>
placeholder per ordered image), expands every placeholder in order to
<|image> + that image's native soft-token count + <image|>, and the official
AutoModel evaluates the resulting sequence in CPU FP32. Each case records the
exact prompt, ordered image files/hashes, final token layout, expected text
bucket, and 128/256/512/768-dimension MRL vectors.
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
BOI_TOKEN_ID = 255999
SOFT_TOKEN_ID = 258880
EOI_TOKEN_ID = 258882

# Core interleaved-document cases. parts describe the equivalent flat input array
# (ordered text/image objects); prompt is the canonical HTTP prompt sent to the
# official processor. Image lists follow exact input/content order.
CORE_CASES = [
    {
        "id": "flat-two-image-interleaved",
        "kind": "flat-ordered-parts",
        "prompt": "before <|image|> middle <|image|> after",
        "image_files": ["vision_gradient_96x96.png", "vision_landscape_320x180.jpg"],
        "parts": [{"text": "before"}, {"image": "vision_gradient_96x96.png"}, {"text": "middle"},
                  {"image": "vision_landscape_320x180.jpg"}, {"text": "after"}],
    },
    {
        "id": "flat-two-image-swapped",
        "kind": "flat-ordered-parts",
        "prompt": "before <|image|> middle <|image|> after",
        "image_files": ["vision_landscape_320x180.jpg", "vision_gradient_96x96.png"],
        "parts": [{"text": "before"}, {"image": "vision_landscape_320x180.jpg"}, {"text": "middle"},
                  {"image": "vision_gradient_96x96.png"}, {"text": "after"}],
    },
    {
        "id": "flat-two-image-only",
        "kind": "flat-ordered-parts",
        "prompt": "<|image|> <|image|>",
        "image_files": ["vision_gradient_96x96.png", "vision_shapes_160x120.webp"],
        "parts": [{"image": "vision_gradient_96x96.png"}, {"image": "vision_shapes_160x120.webp"}],
    },
    {
        "id": "flat-two-image-explicit-placeholders",
        "kind": "flat-explicit-placeholders",
        "prompt": "prefix <|image|> middle <|image|> suffix",
        "image_files": ["vision_landscape_320x180.jpg", "vision_shapes_160x120.webp"],
        "parts": [{"text": "prefix <|image|> middle <|image|> suffix"},
                  {"image": "vision_landscape_320x180.jpg"}, {"image": "vision_shapes_160x120.webp"}],
    },
    {
        "id": "flat-three-image-interleaved",
        "kind": "flat-ordered-parts",
        "prompt": "first <|image|> second <|image|> third <|image|> last",
        "image_files": ["vision_gradient_96x96.png", "vision_landscape_320x180.jpg",
                        "vision_shapes_160x120.webp"],
        "parts": [{"text": "first"}, {"image": "vision_gradient_96x96.png"}, {"text": "second"},
                  {"image": "vision_landscape_320x180.jpg"}, {"text": "third"},
                  {"image": "vision_shapes_160x120.webp"}, {"text": "last"}],
    },
    {
        "id": "flat-two-wide-short",
        "kind": "flat-ordered-parts",
        "prompt": "two wide strips <|image|> and <|image|> side by side",
        "image_files": ["wide_gradient_3840x48.png", "wide_blocks_3840x48.png"],
        "parts": [{"text": "two wide strips"}, {"image": "wide_gradient_3840x48.png"},
                  {"text": "and"}, {"image": "wide_blocks_3840x48.png"}, {"text": "side by side"}],
    },
    {
        "id": "single-image-regression",
        "kind": "flat-single-image-regression",
        "prompt": "regression caption <|image|>",
        "image_files": ["vision_landscape_320x180.jpg"],
        "parts": [{"text": "regression caption"}, {"image": "vision_landscape_320x180.jpg"}],
    },
    {
        "id": "text-plain-group",
        "kind": "text-only-group",
        "prompt": "a plain text group",
        "image_files": [],
        "parts": [{"text": "a plain text group"}],
    },
]

BUCKET_TARGETS = [512, 768, 1024, 1280, 1536, 2048, 3072, 4096, 6144, 8192]
BUCKET_IMAGES_LONG = ["vision_gradient_96x96.png", "vision_landscape_320x180.jpg"]
BUCKET_IMAGES_512 = ["wide_gradient_3840x48.png", "wide_blocks_3840x48.png"]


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


def bucket_for(total_rows: int, has_images: bool) -> tuple:
    if total_rows <= 64:
        fn, tokens = "embed_64", 64
    elif total_rows <= 128:
        fn, tokens = "embed_128", 128
    elif total_rows <= 256:
        fn, tokens = "embed_256", 256
    elif total_rows <= 512:
        fn, tokens = "embed_512", 512
    elif total_rows <= 768:
        fn, tokens = "embed_768", 768
    elif total_rows <= 1024:
        fn, tokens = "embed_1024", 1024
    elif total_rows <= 1280:
        fn, tokens = "embed_1280", 1280
    elif total_rows <= 1536:
        fn, tokens = "winp1536_b512", 1536
    elif total_rows <= 2048:
        fn, tokens = "winp2048_b512", 2048
    elif total_rows <= 3072:
        fn, tokens = "winl3072_b512", 3072
    elif total_rows <= 4096:
        fn, tokens = "winl4096_b512", 4096
    elif total_rows <= 6144:
        fn, tokens = "winl6144_b512", 6144
    elif total_rows <= 8192:
        fn, tokens = "winl8192_b512", 8192
    else:
        fn, tokens = "overflow", 8192
    if has_images and tokens < 512:
        fn, tokens = "embed_512", 512
    return fn, tokens


def parse_expansion(token_ids, expected_images: int):
    blocks = []
    i = 0
    placeholder_index = 0
    while i < len(token_ids):
        if token_ids[i] == BOI_TOKEN_ID:
            j = i + 1
            soft = 0
            while j < len(token_ids) and token_ids[j] == SOFT_TOKEN_ID:
                soft += 1
                j += 1
            if j >= len(token_ids) or token_ids[j] != EOI_TOKEN_ID or soft <= 0:
                raise SystemExit(f"malformed image expansion at row {i}: soft={soft}")
            blocks.append({"image_index": len(blocks), "placeholder_index": placeholder_index,
                           "boi_row": i, "soft_start_row": i + 1, "soft_tokens": soft, "eoi_row": j})
            placeholder_index += 1
            i = j + 1
            continue
        if token_ids[i] == SOFT_TOKEN_ID or token_ids[i] == EOI_TOKEN_ID:
            raise SystemExit(f"stray image expansion token at row {i}")
        i += 1
    if len(blocks) != expected_images:
        raise SystemExit(f"expected {expected_images} image expansions, found {len(blocks)}")
    return blocks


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
    tokenizer = processor.tokenizer
    model = AutoModel.from_pretrained(str(model_dir), dtype=torch.float32, local_files_only=True)
    model.eval()

    image_cache = {}

    def load_image(rel: str):
        if rel not in image_cache:
            path = images_dir / rel
            if not path.is_file():
                raise SystemExit(f"missing image fixture: {path}")
            image_cache[rel] = Image.open(path).convert("RGB")
        return image_cache[rel]

    def raw_token_ids(prompt: str):
        return tokenizer(prompt, add_special_tokens=True)["input_ids"]

    def soft_tokens_for(prompt: str, image_files):
        images = [load_image(rel) for rel in image_files]
        if images:
            inputs = processor(text=prompt, images=images, return_tensors="pt")
        else:
            inputs = processor(text=prompt, return_tensors="pt")
        token_ids = inputs["input_ids"][0].tolist()
        blocks = parse_expansion(token_ids, len(images))
        if len(token_ids) != len(raw_token_ids(prompt)) - len(images) + sum(b["soft_tokens"] + 2 for b in blocks):
            raise SystemExit(f"expansion accounting mismatch for prompt {prompt!r}")
        return blocks, token_ids, inputs, images

    # Discover per-image native soft-token counts with a two-placeholder probe.
    probe_blocks, _, _, _ = soft_tokens_for("<|image|> <|image|>",
                                            ["vision_gradient_96x96.png", "vision_landscape_320x180.jpg"])
    per_image_soft = {"vision_gradient_96x96.png": probe_blocks[0]["soft_tokens"],
                      "vision_landscape_320x180.jpg": probe_blocks[1]["soft_tokens"]}
    probe2_blocks, _, _, _ = soft_tokens_for("<|image|> <|image|>",
                                             ["vision_shapes_160x120.webp", "wide_gradient_3840x48.png"])
    per_image_soft["vision_shapes_160x120.webp"] = probe2_blocks[0]["soft_tokens"]
    per_image_soft["wide_gradient_3840x48.png"] = probe2_blocks[1]["soft_tokens"]
    probe3_blocks, _, _, _ = soft_tokens_for("<|image|> <|image|>",
                                             ["wide_blocks_3840x48.png", "vision_gradient_96x96.png"])
    per_image_soft["wide_blocks_3840x48.png"] = probe3_blocks[0]["soft_tokens"]
    if per_image_soft["wide_blocks_3840x48.png"] != per_image_soft["wide_gradient_3840x48.png"]:
        raise SystemExit(f"wide fixture soft-token mismatch: {per_image_soft}")

    def build_bucket_prompt(target_rows: int, image_files):
        overhead = sum(per_image_soft[rel] + 1 for rel in image_files)
        needed_raw = target_rows - overhead
        def template(n):
            return "<|image|> " + " cat" * n + " <|image|>"
        def raw_len(n):
            return len(raw_token_ids(template(n)))
        lo, hi = 0, max(0, needed_raw)
        while lo <= hi:
            mid = (lo + hi) // 2
            current = raw_len(mid)
            if current == needed_raw:
                return template(mid)
            if current < needed_raw:
                lo = mid + 1
            else:
                hi = mid - 1
        raise SystemExit(f"no prompt reaches exact target {target_rows} with overhead {overhead}")

    specs = []
    for core in CORE_CASES:
        specs.append(dict(core))
    for target in BUCKET_TARGETS:
        image_files = BUCKET_IMAGES_512 if target == 512 else BUCKET_IMAGES_LONG
        prompt = build_bucket_prompt(target, image_files)
        specs.append({
            "id": f"bucket-{target}-upper",
            "kind": "flat-ordered-parts-long-bucket",
            "prompt": prompt,
            "image_files": image_files,
            "bucket_target_rows": target,
        })

    overflow_images = BUCKET_IMAGES_LONG
    overflow_target = 8302
    overflow_prompt = build_bucket_prompt(overflow_target, overflow_images)
    overflow_blocks, overflow_ids, _, _ = soft_tokens_for(overflow_prompt, overflow_images)
    if len(overflow_ids) != overflow_target:
        raise SystemExit(f"overflow probe rows {len(overflow_ids)} != {overflow_target}")

    cases = []
    timings = {}
    for spec in specs:
        prompt = spec["prompt"]
        image_files = spec["image_files"]
        blocks, token_ids, inputs, images = soft_tokens_for(prompt, image_files)
        expected_blocks = [per_image_soft[rel] for rel in image_files]
        actual_blocks = [b["soft_tokens"] for b in blocks]
        if actual_blocks != expected_blocks:
            raise SystemExit(f"case {spec['id']}: soft token order mismatch {actual_blocks} vs {expected_blocks}")
        raw = raw_token_ids(prompt)
        if raw.count(SOFT_TOKEN_ID) != len(image_files):
            raise SystemExit(f"case {spec['id']}: raw placeholders {raw.count(SOFT_TOKEN_ID)} != images {len(image_files)}")
        expected_total = len(raw) + sum(soft + 1 for soft in expected_blocks)
        if len(token_ids) != expected_total:
            raise SystemExit(f"case {spec['id']}: total rows {len(token_ids)} != expected {expected_total}")
        if spec.get("bucket_target_rows") is not None and len(token_ids) != spec["bucket_target_rows"]:
            raise SystemExit(f"case {spec['id']}: target rows {spec['bucket_target_rows']} != actual {len(token_ids)}")
        expected_function, expected_bucket_tokens = bucket_for(len(token_ids), bool(image_files))
        if len(token_ids) > 8192:
            raise SystemExit(f"case {spec['id']}: official reference cannot evaluate >8192 rows")
        grid_info = []
        if image_files:
            positions = inputs["image_position_ids"]
            if positions.dim() != 3 or positions.shape[0] != len(image_files) or positions.shape[1] != 2520:
                raise SystemExit(f"case {spec['id']}: unexpected image_position_ids shape {tuple(positions.shape)}")
            for idx in range(len(image_files)):
                pos = positions[idx]
                valid = int((pos != -1).all(dim=-1).sum().item())
                max_x = int(pos[valid - 1, 0].item())
                max_y = int(pos[valid - 1, 1].item())
                cols, rows = max_x + 1, max_y + 1
                if cols * rows != valid or valid // 9 != expected_blocks[idx]:
                    raise SystemExit(f"case {spec['id']}: image {idx} grid {cols}x{rows} valid {valid} soft {expected_blocks[idx]}")
                grid_info.append({"image_index": idx, "image_file": image_files[idx], "soft_tokens": expected_blocks[idx],
                                  "valid_patches": valid, "patch_grid": {"cols": cols, "rows": rows}})
        started = time.perf_counter()
        with torch.no_grad():
            output = model(**inputs)
            hidden = output.last_hidden_state.float()
            mask = inputs["attention_mask"][0].bool()
            if int(mask.sum().item()) != len(token_ids):
                raise SystemExit(f"attention mask mismatch for {spec['id']}")
            pooled = hidden[0][mask].mean(dim=0)
            mrl = {}
            for dim in DIMENSIONS:
                leading = pooled[:dim]
                norm = torch.linalg.vector_norm(leading)
                vector = (leading / norm).tolist()
                if len(vector) != dim or not all(isinstance(v, float) and abs(v) < 1e6 for v in vector):
                    raise SystemExit(f"invalid MRL reference embedding for {spec['id']} dim={dim}")
                mrl[str(dim)] = vector
        elapsed = round((time.perf_counter() - started) * 1000.0, 2)
        timings[spec["id"]] = elapsed
        case = {
            "id": spec["id"],
            "kind": spec["kind"],
            "prompt": prompt,
            "image_files": image_files,
            "image_sha256": [sha256_file(images_dir / rel) for rel in image_files],
            "parts": spec.get("parts", [{"text": "see prompt / ordered images"}]),
            "raw_token_count": len(raw),
            "token_count": len(token_ids),
            "soft_tokens": actual_blocks,
            "valid_patches": [g["valid_patches"] for g in grid_info],
            "patch_grids": [g["patch_grid"] for g in grid_info],
            "image_tokens": blocks,
            "expected_bucket_function": expected_function,
            "expected_bucket_tokens": expected_bucket_tokens,
            "mrl_embeddings": mrl,
            "official_eval_ms": elapsed,
        }
        if len(token_ids) <= 1200:
            case["token_ids"] = token_ids
        else:
            case["token_ids_sha256"] = hashlib.sha256(
                ",".join(str(i) for i in token_ids).encode("ascii")).hexdigest()
        cases.append(case)
        print(f"  {spec['id']}: rows={len(token_ids)} soft={actual_blocks} bucket={expected_function} "
              f"({expected_bucket_tokens}) ref_ms={elapsed}")

    reference = {
        "format": "gemma-multi-image-reference/1",
        "model": {"id": EXPECTED_MODEL_ID, "revision": EXPECTED_REVISION, "license": "Apache-2.0"},
        "input_hashes": source,
        "reference": {
            "profile": "official-pytorch-fp32-cpu",
            "precision": "FP32 compute over the official BF16 checkpoint weights",
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "device": "cpu",
            "image_preprocessing": "AutoProcessor (Gemma4ImageProcessor): RGB, aspect-preserving bicubic resize to multiples of 48 px within 9*280 patches, /255, 16x16 patches padded to 2520",
            "prompt": "canonical prompt has exactly one <|image|> placeholder per ordered image at its flat-part/content position; explicit placeholders keep their text positions",
            "sequence": "processor expands every <|image|> placeholder in order to <|image> + that image's native soft-token count (valid patches / 9) + <image|>; auto bos/eos",
            "pooling": "mean over all real evaluated rows (text, special and image soft tokens) of last_hidden_state",
            "mrl_rule": "keep the leading d dimensions of the projected pooled vector, then L2-normalize again",
            "normalization": "L2",
            "dimensions": DIMENSIONS,
            "cosine_min": 0.999,
            "default_vision_budget": 280,
        },
        "overflow": {
            "id": "overflow-8302",
            "prompt": overflow_prompt,
            "image_files": overflow_images,
            "image_sha256": [sha256_file(images_dir / rel) for rel in overflow_images],
            "token_count": len(overflow_ids),
            "soft_tokens": [b["soft_tokens"] for b in overflow_blocks],
            "expected_http_status": 400,
            "expected_bucket_function": "overflow",
            "expected_bucket_tokens": 8192,
        },
        "cases": cases,
    }
    output_path = out_dir / "multi_image_cases.json"
    output_path.write_text(json.dumps(reference, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "format": "gemma-multi-image-reference-manifest/1",
        "generator": "tools/gemma_multi_image_reference/generate_reference.py",
        "model": reference["model"],
        "input_hashes": source,
        "reference": reference["reference"],
        "dimensions": DIMENSIONS,
        "cases": [{
            "id": c["id"], "kind": c["kind"], "image_files": c["image_files"], "image_sha256": c["image_sha256"],
            "token_count": c["token_count"], "soft_tokens": c["soft_tokens"],
            "expected_bucket_function": c["expected_bucket_function"],
            "expected_bucket_tokens": c["expected_bucket_tokens"],
        } for c in cases],
        "overflow": reference["overflow"],
        "cases_json": {"sha256": sha256_file(output_path), "size": output_path.stat().st_size},
        "timings_ms": timings,
        "host": {"platform": platform.platform(), "machine": platform.machine(), "python": platform.python_version(),
                 "images": {rel: {"sha256": sha256_file(images_dir / rel),
                                  "size": (images_dir / rel).stat().st_size} for rel in sorted(per_image_soft)}},
    }
    manifest_path = out_dir / "multi_image_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {output_path} ({len(cases)} cases, sha256 {manifest['cases_json']['sha256']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
