#!/usr/bin/env python3
"""Offline attribution: run official Omni-3B CPU FP32 model with native frontend inputs.

External acceptance venv only. No ANE is touched.
Usage:
  python -B tools/t54e_reference/analyze_chord_official.py \
    --model-dir M --video V --ref-npz N --native-feature-bin F --native-pixels-bin P --out-json O
"""
from __future__ import annotations
import argparse, json, os, time
from pathlib import Path
import numpy as np

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"

def cosine(a, b):
    a64 = np.asarray(a, dtype=np.float64).ravel()
    b64 = np.asarray(b, dtype=np.float64).ravel()
    return float(np.dot(a64, b64) / (np.linalg.norm(a64) * np.linalg.norm(b64)))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--ref-npz", required=True)
    ap.add_argument("--native-feature-bin", required=True)
    ap.add_argument("--native-pixels-bin", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-npz", default=None)
    args = ap.parse_args()

    import torch
    from transformers import AutoModel, AutoProcessor
    model_dir = Path(args.model_dir).resolve()
    video_path = Path(args.video).resolve()
    npz = np.load(args.ref_npz)
    official_final = npz["final"]
    official_feature = npz["audio_feature"]
    official_pixels = npz["pixel_values_videos"]
    native_feature = np.fromfile(args.native_feature_bin, dtype=np.float32).reshape(official_feature.shape)
    native_pixels = np.fromfile(args.native_pixels_bin, dtype=np.float32).reshape(official_pixels.shape)

    processor = AutoProcessor.from_pretrained(model_dir, trust_remote_code=True, local_files_only=True)
    sample = {
        "conversations": [{"from": "human", "value": "a synthetic chord over a colour gradient<video_audio>"}],
        "media": [{"type": "video_audio", "path": str(video_path)}],
    }
    inputs, trace = processor.prepare(sample, return_trace=True)
    assert np.array_equal(inputs["audio_feature"].float().numpy(), official_feature)
    assert np.array_equal(inputs["pixel_values_videos"].float().numpy(), official_pixels)
    model = AutoModel.from_pretrained(model_dir, trust_remote_code=True, local_files_only=True,
                                     dtype=torch.float32, attn_implementation="sdpa").eval().float()

    def run(moved):
        with torch.inference_mode():
            t0 = time.perf_counter()
            out = model(**moved, dimension=2048)
            dt = time.perf_counter() - t0
        return out.embeddings[0].detach().float().cpu().numpy().astype(np.float32), dt

    moved = {k: v for k, v in inputs.items() if isinstance(v, torch.Tensor)}
    f_off, dt_off = run(moved)
    moved_both = dict(moved); moved_both["audio_feature"] = torch.from_numpy(native_feature); moved_both["pixel_values_videos"] = torch.from_numpy(native_pixels)
    f_both, dt_both = run(moved_both)
    moved_a = dict(moved); moved_a["audio_feature"] = torch.from_numpy(native_feature)
    f_a, dt_a = run(moved_a)
    moved_v = dict(moved); moved_v["pixel_values_videos"] = torch.from_numpy(native_pixels)
    f_v, dt_v = run(moved_v)
    result = {
        "schema": "ghostane-t54e-official-model-with-native-frontend-v1",
        "model_dir": str(model_dir),
        "video": str(video_path),
        "reference_npz": str(Path(args.ref_npz).resolve()),
        "official_forward_cosine_vs_saved_npz_final": cosine(f_off, official_final),
        "official_model_with_both_native_frontends_cosine_vs_official": cosine(f_both, official_final),
        "official_model_with_native_audio_only_cosine_vs_official": cosine(f_a, official_final),
        "official_model_with_native_video_only_cosine_vs_official": cosine(f_v, official_final),
        "forward_seconds": {"official": dt_off, "both_native": dt_both, "native_audio_only": dt_a, "native_video_only": dt_v},
    }
    if args.out_npz:
        np.savez(
            args.out_npz,
            official_final=official_final.astype(np.float32),
            f_official=f_off.astype(np.float32),
            f_both_native=f_both.astype(np.float32),
            f_native_audio_only=f_a.astype(np.float32),
            f_native_video_only=f_v.astype(np.float32),
        )
        result["vectors_npz"] = str(Path(args.out_npz).resolve())
    out = Path(args.out_json)
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
