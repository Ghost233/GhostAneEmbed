#!/usr/bin/env python3
"""Generate official FP32 PyTorch swapped-order references for T54a1.

External acceptance-only helper. The native engine and its tests never invoke
Python. It verifies the read-only official google/embeddinggemma-2 inputs,
runs the official AutoProcessor + AutoModel on CPU in FP32, and records
media-before-text vectors that pair with existing text-before-media official
cases (vision_cases.json image-text-png-circle and audio_cases.json
audio-tone1k-text).
"""
import argparse
import hashlib
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import soundfile as sf

EXPECTED_MODEL = {
    "model.safetensors": (1488915288, "197a32965d4b1105faf060417baa899e193fb73cd401f42ec9295234d5553d79"),
    "tokenizer.json": (32170510, "4d777ef5bdc1aa36227abdfb77c3e49e7b9c892d16e1b6bda41c393504828be4"),
    "config.json": (4455, "b8f1e9931b57fbc054acdb445c41765d55b0074c58d145fa82839941ad1b5bb3"),
    "tokenizer_config.json": (1599, "17bd5d6e9364ca49a534e1502076593317c298d4a663623091ed45388f004874"),
}
EXPECTED_PROCESSOR = {
    "modules.json": (413, "3d02572a0455b832de67fb8e63a54981bc7e8b46e337c95e917bd8122a533bfd"),
    "1_Pooling/config.json": (90, "8759bdf7c77efc7df7723f64856a593c8943b71ee38baf2a88771fbaf78438f9"),
    "2_Normalize/config.json": (97, "cdb09dfca347a56aa2d691744e38d5ad3c7cbc2834e7181272b9a15328b82524"),
    "preprocessor_config.json": (511, "ea2ae257e901064abdd98dceb19f2b0da06af600bed15e0f99f5c85c37ee9d78"),
    "processor_config.json": (1788, "168f6a08522f3ce5dea596d94d003af2fd691742d4f41fe1f9d8cce76bfbf69c"),
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_file(path: Path, size: int, sha: str, label: str) -> None:
    if not path.is_file():
        raise SystemExit(f"missing {label}: {path}")
    actual_size, actual_sha = path.stat().st_size, sha256_file(path)
    if actual_size != size or actual_sha != sha:
        raise SystemExit(f"{label} hash/size mismatch: {path} size={actual_size} sha256={actual_sha}")


def verify_inputs(model_dir: Path, processor_dir: Path) -> tuple[dict, dict]:
    model_hashes = {}
    for name, (size, sha) in EXPECTED_MODEL.items():
        path = model_dir / name
        verify_file(path, size, sha, f"official model file {name}")
        model_hashes[name] = {"size": size, "sha256": sha}
    processor_hashes = {}
    for name, (size, sha) in EXPECTED_PROCESSOR.items():
        path = processor_dir / name
        if not path.is_file():
            path = model_dir / name
        verify_file(path, size, sha, f"official processor config {name}")
        processor_hashes[name] = {"size": size, "sha256": sha}
    return model_hashes, processor_hashes


def load_case(cases_path: Path, case_id: str) -> dict:
    doc = json.loads(cases_path.read_text(encoding="utf-8"))
    for case in doc["cases"]:
        if case["id"] == case_id:
            return case
    raise SystemExit(f"missing counterpart case {case_id} in {cases_path}")


def main() -> int:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, help="Read-only official google/embeddinggemma-2 weights dir")
    parser.add_argument("--processor-dir", required=True, help="Read-only dir with official processor config JSONs")
    parser.add_argument("--images-dir", default=str(here.parent / "gemma_vision_reference" / "images"))
    parser.add_argument("--audio-dir", default=str(here.parent / "gemma_audio_reference" / "audio"))
    parser.add_argument("--vision-reference", default=str(here.parent / "gemma_vision_reference" / "references" / "google-embeddinggemma-2" / "vision_cases.json"))
    parser.add_argument("--audio-reference", default=str(here.parent / "gemma_audio_reference" / "references" / "google-embeddinggemma-2" / "audio_cases.json"))
    parser.add_argument("--out-dir", default=str(here / "references" / "google-embeddinggemma-2"))
    args = parser.parse_args()
    model_dir = Path(args.model_dir).resolve()
    processor_dir = Path(args.processor_dir).resolve()
    images_dir = Path(args.images_dir).resolve()
    audio_dir = Path(args.audio_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    model_hashes, processor_hashes = verify_inputs(model_dir, processor_dir)

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    import torch
    import transformers
    from PIL import Image
    from transformers import AutoModel, AutoProcessor

    torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
    processor = AutoProcessor.from_pretrained(str(processor_dir), local_files_only=True)
    model = AutoModel.from_pretrained(str(model_dir), dtype=torch.float32, local_files_only=True)
    model.eval()

    vision_counterpart = load_case(Path(args.vision_reference), "image-text-png-circle")
    audio_counterpart = load_case(Path(args.audio_reference), "audio-tone1k-text")
    cases = []

    def run_case(case_id: str, counterpart: dict, prompt: str, image_dir=None, audio_file=None) -> None:
        if image_dir is not None:
            image_path = images_dir / image_dir
            image = Image.open(image_path).convert("RGB")
            inputs = processor(text=prompt, images=[image], return_tensors="pt")
            fixture = {"image_file": image_dir, "image_sha256": sha256_file(image_path)}
            if fixture["image_sha256"] != counterpart["image_sha256"]:
                raise SystemExit(f"image fixture hash differs from counterpart for {case_id}")
        else:
            audio_path = audio_dir / audio_file
            wave, sr = sf.read(str(audio_path), dtype="float32")
            if sr != 16000 or wave.ndim != 1:
                raise SystemExit(f"audio fixture must be mono 16 kHz: {audio_path}")
            inputs = processor(text=prompt, audio=wave, sampling_rate=sr, return_tensors="pt")
            fixture = {"audio_file": audio_file, "audio_sha256": sha256_file(audio_path), "audio_samples": int(len(wave))}
            if fixture["audio_sha256"] != counterpart["audio_sha256"]:
                raise SystemExit(f"audio fixture hash differs from counterpart for {case_id}")
        token_ids = inputs["input_ids"][0].tolist()
        started = time.perf_counter()
        with torch.no_grad():
            output = model(**inputs)
            hidden = output.last_hidden_state.float()
            mask = inputs["attention_mask"][0].bool()
            if int(mask.sum().item()) != len(token_ids):
                raise SystemExit(f"attention mask mismatch for {case_id}")
            pooled = hidden[0][mask].mean(dim=0)
            embedding = (pooled / torch.linalg.vector_norm(pooled)).detach().cpu().numpy().astype(np.float32)
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        counterpart_vector = counterpart["embedding"] if "embedding" in counterpart else counterpart["mrl_embeddings"]["768"]
        counterpart_embedding = np.asarray(counterpart_vector, dtype=np.float64)
        new_embedding = np.asarray(embedding, dtype=np.float64)
        cosine_to_counterpart = float(np.dot(new_embedding, counterpart_embedding) /
                                      (np.linalg.norm(new_embedding) * np.linalg.norm(counterpart_embedding)))
        if not np.all(np.isfinite(embedding)) or abs(float(np.linalg.norm(embedding)) - 1.0) > 1e-5:
            raise SystemExit(f"invalid official embedding for {case_id}")
        record = {
            "id": case_id,
            "counterpart_id": counterpart["id"],
            "text": counterpart["text"],
            "prompt": prompt,
            "token_ids": token_ids,
            "token_count": len(token_ids),
            "embedding": [float(v) for v in embedding],
            "embedding_norm": float(np.linalg.norm(embedding)),
            "counterpart_token_count": counterpart["token_count"],
            "cosine_to_counterpart": cosine_to_counterpart,
            "reference_ms": elapsed_ms,
        }
        record.update(fixture)
        cases.append(record)
        print(f"{case_id}: prompt={prompt!r} tokens={len(token_ids)} norm={record['embedding_norm']:.9f} cosine_to_counterpart={cosine_to_counterpart:.9f}")

    run_case("image-before-text", vision_counterpart, "<|image|> a yellow circle and a blue rectangle", image_dir="vision_gradient_96x96.png")
    run_case("audio-before-text", audio_counterpart, "<|audio|> a steady pure tone of one kilohertz", audio_file="tone1k_1.6s.wav")

    fixture_hashes = {
        "vision_gradient_96x96.png": sha256_file(images_dir / "vision_gradient_96x96.png"),
        "tone1k_1.6s.wav": sha256_file(audio_dir / "tone1k_1.6s.wav"),
    }
    doc = {
        "format": "gemma-t54a1-swapped-order-reference/1",
        "model": {"id": "google/embeddinggemma-2", "revision": "f9972ac22e696a105c482202646979e33e4b5a1e", "license": "Apache-2.0"},
        "reference": {
            "profile": "official-pytorch-fp32-cpu",
            "precision": "FP32 compute over official BF16 checkpoint weights",
            "torch": torch.__version__, "transformers": transformers.__version__, "device": "cpu",
            "pooling": "mean over all real evaluated rows of last_hidden_state",
            "normalization": "L2", "dimensions": 768, "cosine_min": 0.999,
            "purpose": "Same text and media as existing text-before-media official cases, with media placeholder before text to verify order sensitivity.",
        },
        "model_inputs": model_hashes,
        "processor_inputs": processor_hashes,
        "fixture_inputs": fixture_hashes,
        "cases": cases,
    }
    cases_path = out_dir / "order_cases.json"
    cases_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "format": "gemma-t54a1-swapped-order-manifest/1",
        "generator": "tools/t54a1_reference/generate_reference.py",
        "model": doc["model"],
        "reference": doc["reference"],
        "counterparts": {
            "image-text-png-circle": str(Path(args.vision_reference).resolve()),
            "audio-tone1k-text": str(Path(args.audio_reference).resolve()),
        },
        "cases": [{k: c[k] for k in ("id", "counterpart_id", "prompt", "token_count", "counterpart_token_count", "cosine_to_counterpart")} for c in cases],
        "cases_json": {"sha256": sha256_file(cases_path), "size": cases_path.stat().st_size},
        "host": {"platform": platform.platform(), "machine": platform.machine(), "python": platform.python_version()},
    }
    (out_dir / "order_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {cases_path} ({len(cases)} cases, sha256 {manifest['cases_json']['sha256']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
