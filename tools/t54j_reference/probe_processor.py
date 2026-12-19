#!/usr/bin/env python3
"""Lightweight official-processor probe for T54j WeMM-Embedding-9B.

Loads ONLY AutoProcessor (no model weights, no forward, no ANE). Runs the
unmodified qwen_vl_utils 0.0.14 fetch_video/sampling/resize and
Qwen3VLProcessor template/tokenization/patch preprocessing for the T54j video
and image fixtures, recording expected sampled indices, grids, timestamps,
and token ids for native front-end comparison before the full FP32 window.
"""
from __future__ import annotations
import argparse, hashlib, json, os, platform, sys, time
from pathlib import Path
import numpy as np

from cases import IMAGE_CASES, MODEL_ID, SAMPLING_CASES, VIDEO_CASES, build_messages_for_image, canonical_video_prompt
from official_helpers import (extract_decoded_timestamps, install_external_pyav_backend,
                             pyav_metadata, sha256_file, snapshot_dir, video_rules_record)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--videos-dir", default=str(Path(__file__).resolve().parents[1] / "t54h_reference" / "videos"))
    ap.add_argument("--images-dir", default=str(Path(__file__).resolve().parents[1] / "t50_reference" / "images"))
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "references" / "WeMM-Embedding-9B-video" / "processor_manifest.json"))
    args = ap.parse_args()
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "0")
    import torch, transformers, torchvision, av
    from PIL import Image
    from transformers import AutoProcessor
    model_dir = Path(args.model_dir).resolve()
    videos_dir = Path(args.videos_dir).resolve()
    images_dir = Path(args.images_dir).resolve()
    out = Path(args.out).resolve()
    before = snapshot_dir(model_dir)
    t0 = time.time()
    processor = AutoProcessor.from_pretrained(str(model_dir), trust_remote_code=True, local_files_only=True)
    load_s = time.time() - t0
    vp = install_external_pyav_backend()
    manifest = {
        "schema": "ghostane-t54j-wemm-9b-processor-reference-v1",
        "tool": "tools/t54j_reference/probe_processor.py",
        "model_id": MODEL_ID, "engine_model_id": "wemm-embedding-9b",
        "model_dir": str(model_dir),
        "video_token_id": int(processor.tokenizer.convert_tokens_to_ids("<|video_pad|>")),
        "embedding_token_id": int(processor.tokenizer.convert_tokens_to_ids("<embedding>")),
        "tokenizer_normalizer": json.loads((model_dir / "tokenizer.json").read_text(encoding="utf-8")).get("normalizer"),
        "reference_device": "cpu", "reference_dtype": "float32",
        "model_weights_loaded": False, "peak_rss_note": "AutoProcessor only; no AutoModel weights",
        "torch": torch.__version__, "transformers": transformers.__version__,
        "torchvision": torchvision.__version__, "av": av.__version__,
        "qwen_vl_utils_version": "0.0.14",
        "python": platform.python_version(), "platform": platform.platform(),
        "processor_class": type(processor).__name__,
        "video_processor_class": type(processor.video_processor).__name__,
        "decode_backend": "external pyav-external reader in qwen_vl_utils; official smart_nframes/torch.linspace/bicubic resize and Qwen3VLProcessor unchanged",
        "video_rules": video_rules_record(processor),
        "load_processor_s": round(load_s, 3),
        "source_files": {name: {"bytes": (model_dir / name).stat().st_size,
                                "sha256": sha256_file(model_dir / name)}
                         for name in ("config.json", "processor_config.json", "tokenizer.json",
                                      "tokenizer_config.json", "chat_template.jinja")
                         if (model_dir / name).is_file()},
        "source_readonly_unchanged": True,
        "cases": [], "sampling_only_cases": [], "image_cases": [],
    }
    for case in VIDEO_CASES:
        video_path = videos_dir / case["video"]
        content = []
        for part in case["content"]:
            if part["type"] == "video":
                content.append({"type": "video", "video": str(video_path)})
            else:
                content.append({"type": "text", "text": part["text"]})
        messages = [{"role": "user", "content": content}]
        raw_template = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        _, video_inputs, video_kwargs = vp.process_vision_info(
            messages, image_patch_size=16, return_video_kwargs=True, return_video_metadata=True)
        assert video_inputs is not None and len(video_inputs) == 1
        videos, metas = zip(*video_inputs)
        fetched_shape = list(videos[0].shape)
        frames_indices = [int(x) for x in metas[0]["frames_indices"].tolist()]
        fps = float(metas[0]["fps"])
        total_frames = int(metas[0]["total_num_frames"])
        timestamps = [((frames_indices[i] / fps) + (frames_indices[i + 1] / fps)) / 2.0
                      for i in range(0, len(frames_indices), 2)]
        inputs = processor(text=raw_template, videos=list(videos), video_metadata=list(metas),
                           return_tensors="pt", **video_kwargs)
        grid = [int(x) for x in inputs["video_grid_thw"][0].tolist()]
        input_ids = [int(x) for x in inputs["input_ids"][0].tolist()]
        assert input_ids and input_ids[-1] == 248077, (case["id"], input_ids[-5:])
        decoded = processor.tokenizer.decode(input_ids, skip_special_tokens=False)
        decoded_timestamps = extract_decoded_timestamps(decoded)
        assert decoded_timestamps == [round(t, 1) for t in timestamps], (case["id"], decoded_timestamps, timestamps)
        video_tokens = grid[0] * grid[1] * grid[2] // 4
        pixel_values = inputs["pixel_values_videos"].detach().float().cpu().numpy().astype(np.float32)
        assert pixel_values.shape == (grid[0] * grid[1] * grid[2], 1536), pixel_values.shape
        manifest["cases"].append({
            "id": case["id"], "video": case["video"], "video_sha256": sha256_file(video_path),
            "mode": case["mode"], "http_input": case["http_input"],
            "canonical_text": canonical_video_prompt(case["http_input"]), "raw_chat_template": raw_template,
            "fetched_video_tensor_shape": fetched_shape,
            "source_fps": fps, "source_total_frames": total_frames,
            "frame_indices": frames_indices, "frame_count": len(frames_indices),
            "token_timestamps": timestamps, "decoded_timestamps": decoded_timestamps,
            "video_grid_thw": grid, "resized_height": grid[1] * 16, "resized_width": grid[2] * 16,
            "patches": grid[0] * grid[1] * grid[2], "video_tokens": video_tokens,
            "token_count": len(input_ids), "input_ids": input_ids,
            "tower_file": None, "pixel_values_sha256": hashlib.sha256(pixel_values.tobytes()).hexdigest(),
            "official_pixel_values_shape": list(pixel_values.shape),
        })
        print(f"{case['id']}: L={len(input_ids)} grid={grid} video_tokens={video_tokens} frames={frames_indices}", flush=True)
    for case in SAMPLING_CASES:
        video_path = videos_dir / case["video"]
        meta = pyav_metadata(video_path)
        nframes = vp.smart_nframes({}, total_frames=meta["total_frames"], video_fps=meta["fps"])
        idx = torch.linspace(0, meta["total_frames"] - 1, nframes).round().long().tolist()
        manifest["sampling_only_cases"].append({
            "id": case["id"], "video": case["video"], "video_sha256": sha256_file(video_path),
            "mode": case["mode"], "decoded_media_metadata": meta,
            "source_fps": meta["fps"], "source_total_frames": meta["total_frames"],
            "sampled_frames": nframes, "frame_indices": [int(x) for x in idx],
        })
        print(f"{case['id']}: sampled={nframes} total={meta['total_frames']}", flush=True)
    for case in IMAGE_CASES:
        image_path = images_dir / case["image"]
        pil_img = Image.open(image_path).convert("RGB")
        messages = build_messages_for_image(case["http_input"])
        rendered = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        inputs = processor(text=rendered, images=[pil_img], return_tensors="pt")
        input_ids = [int(x) for x in inputs["input_ids"][0].tolist()]
        grid = [int(x) for x in inputs["image_grid_thw"][0].tolist()]
        assert input_ids and input_ids[-1] == 248077, (case["id"], input_ids[-5:])
        manifest["image_cases"].append({
            "id": case["id"], "image": case["image"], "image_sha256": sha256_file(image_path),
            "mode": case["mode"], "http_input": case["http_input"], "rendered_template": rendered,
            "token_count": len(input_ids), "input_ids": input_ids, "image_grid_thw": grid,
            "pixel_values_shape": list(inputs["pixel_values"].shape),
        })
        print(f"{case['id']}: L={len(input_ids)} grid={grid}", flush=True)
    manifest["source_readonly_unchanged"] = before == snapshot_dir(model_dir)
    manifest["peak_rss_bytes"] = int(__import__("resource").getrusage(__import__("resource").RUSAGE_SELF).ru_maxrss)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {out} unchanged={manifest['source_readonly_unchanged']}", flush=True)
    return 0 if manifest["source_readonly_unchanged"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
