#!/usr/bin/env python3
"""External official PyTorch FP32 reference for T42 WeMM 0.9B video.

Runs only in the external acceptance venv (torch + transformers==5.11.0 +
Pillow + numpy + av). The native engine never imports or launches Python.
Every case is preprocessed by the checkpoint's own official WeMM processor:
  * path video: conversation value with <video>, media item type=video path,
    official load_video_frames/PyAV sampling (fps=1, max_frames=64);
  * explicit multi-frame input: the same sampled RGB frames passed through
    media item type=video with frames[frames,T,H,W,C], sample_fps=1 and the
    source frame_timestamps (official _DecodedVideo path).
Both are compared for identical pixel_values, input_ids and position_ids;
the official FP32 CPU model forward is run for both and saved as reference.
"""
from __future__ import annotations
import argparse, hashlib, io, json, math, platform, re, time, zipfile
from pathlib import Path
import numpy as np

CASES = [
    {"id": "video-mp4-only", "video": "video_gradient_41f_64x64.mp4",
     "http_input": {"video": "video_gradient_41f_64x64.mp4"},
     "mode": "video-only-mp4-h264-no-audio"},
    {"id": "video-mp4-text-appended", "video": "video_gradient_41f_64x64.mp4",
     "http_input": {"video": "video_gradient_41f_64x64.mp4",
                    "text": "a moving synthetic color gradient"},
     "mode": "video-plus-text-appended"},
    {"id": "video-mp4-array-video-first", "video": "video_gradient_41f_64x64.mp4",
     "http_input": [{"video": "video_gradient_41f_64x64.mp4"},
                    {"text": "a moving synthetic color gradient"}],
     "mode": "ordered-array-video-first-then-text"},
    {"id": "video-mp4-explicit-middle", "video": "video_gradient_41f_64x64.mp4",
     "http_input": {"text": "before the clip <|video|> after the clip",
                    "video": "video_gradient_41f_64x64.mp4"},
     "mode": "explicit-placeholder-middle"},
    {"id": "video-mov-resize-odd-frames", "video": "video_resize_3f_96x64.mov",
     "http_input": {"video": "video_resize_3f_96x64.mov"},
     "mode": "mov-prores-resize-odd-frame-padding"},
    {"id": "video-mp4-two-frames-grid-t1", "video": "video_short_2f_64x64.mp4",
     "http_input": {"video": "video_short_2f_64x64.mp4"},
     "mode": "mp4-24fps-2-frames-single-temporal-pair"},
    {"id": "video-mp4-uniform-overflow-64", "video": "video_overflow_64f_64x64.mp4",
     "http_input": {"video": "video_overflow_64f_64x64.mp4"},
     "mode": "mp4-2fps-150frames-max-frames-64-uniform-overflow"},
    {"id": "video-mov-resize-text-appended", "video": "video_resize_3f_96x64.mov",
     "http_input": {"video": "video_resize_3f_96x64.mov",
                    "text": "a resized moving synthetic scene"},
     "mode": "mov-prores-resize-plus-text-appended"},
]

SOURCE_FILES = ["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
                "preprocessor_config.json", "processor_config.json", "video_preprocessor_config.json",
                "processing_wemm_embedding.py", "media_loader.py", "modeling_qwen3_5.py",
                "modeling_wemm_embedding.py", "embedding_output.py", "inference.py",
                "requirements-inference.txt"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_npz(path: Path, arrays: dict) -> None:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as z:
        for name, arr in arrays.items():
            arr = np.ascontiguousarray(arr, dtype="<f4")
            buf = io.BytesIO(); np.save(buf, arr, allow_pickle=False)
            z.writestr(name + ".npy", buf.getvalue())


def canonical_video_prompt(parts: list[dict]) -> str:
    """Reproduce embedding_http canonical_multimodal_prompt(<|video|>)."""
    def append_piece(prompt: str, piece: str) -> str:
        if not piece:
            return prompt
        if prompt and prompt[-1] != " ":
            prompt += " "
        return prompt + piece
    explicit = any("text" in p and "<|video|>" in p.get("text", "") for p in parts)
    prompt = ""
    if explicit:
        for p in parts:
            if "text" in p:
                prompt = append_piece(prompt, p["text"])
        return prompt
    for p in parts:
        if "text" in p:
            prompt = append_piece(prompt, p["text"])
        if "video" in p:
            prompt = append_piece(prompt, "<|video|>")
    return prompt


def pyav_sampled_frames(path: Path, max_frames: int = 64, fps: int = 1):
    """Independent copy of official media_loader.pyav_video frame sampling."""
    import av
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 1
        total = int(stream.frames or 0)
        source_fps = float(stream.average_rate or 0)
        if not total or not (np.isfinite(source_fps) and source_fps > 0):
            raise ValueError(f"fixture needs stable stream.frames/average_rate: {path}")
    indices = list(range(0, total, max(1, round(source_fps / fps))))
    if len(indices) > max_frames or False:
        indices = [round(i / max(1, max_frames - 1) * (total - 1)) for i in range(max_frames)]
    wanted = set(indices)
    pictures, actual = {}, 0
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 1
        for index, frame in enumerate(container.decode(stream)):
            actual += 1
            if index in wanted:
                pictures[index] = frame.to_ndarray(format="rgb24")
    if actual != total or len(pictures) != len(indices):
        raise ValueError(f"decoded frame count mismatch for {path}: actual={actual} total={total}")
    frames = np.stack([pictures[i] for i in indices], axis=0)
    timestamps = [index / source_fps for index in indices]
    return frames, indices, timestamps, total, source_fps


def encode_official(model, inputs):
    import torch
    moved = {k: v for k, v in inputs.items() if isinstance(v, torch.Tensor)}
    captured = {}
    def merger_hook(module, args, output):
        captured["video_embeds"] = output.detach().float().cpu().numpy()
    h = model.model.visual.merger.register_forward_hook(merger_hook)
    with torch.inference_mode():
        start = time.perf_counter()
        out = model(**moved, dimension=1024)
        fwd_s = time.perf_counter() - start
    h.remove()
    final = out.embeddings[0].detach().float().cpu().numpy().astype(np.float32)
    return final, captured["video_embeds"].astype(np.float32), fwd_s


def finite(x: np.ndarray) -> bool:
    return bool(np.isfinite(x).all())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--videos-dir", default=str(Path(__file__).resolve().parent / "videos"))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--case", action="append", default=[])
    args = ap.parse_args()
    import torch
    import transformers
    from transformers import AutoProcessor, AutoModel
    model_dir = Path(args.model_dir).resolve()
    videos_dir = Path(args.videos_dir).resolve()
    out_dir = Path(args.out_dir).resolve(); out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    processor = AutoProcessor.from_pretrained(model_dir, trust_remote_code=True, local_files_only=True)
    model = AutoModel.from_pretrained(model_dir, trust_remote_code=True, local_files_only=True,
                                     dtype=torch.float32, attn_implementation="sdpa").eval()
    load_s = time.time() - t0
    manifest = {
        "schema": "ghostane-wemm-video-reference-v1",
        "tool": "tools/wemm_video_reference/generate_reference.py",
        "model_id": "tencent/WeMM-Embedding-Omni-0.9B",
        "model_dir": str(model_dir),
        "reference_device": "cpu", "reference_dtype": "float32",
        "torch": torch.__version__, "transformers": transformers.__version__,
        "python": platform.python_version(), "platform": platform.platform(),
        "processor_class": type(processor).__name__,
        "video_rules": {
            "sample_fps": 1.0, "max_frames": 64, "temporal_patch_size": 2,
            "spatial_merge_size": 2, "patch_size": 16,
            "resize_factor": 64, "min_pixels": 4 * 32 * 32, "max_pixels": 256 * 32 * 32,
            "resample": "Pillow 13.0.0 BICUBIC uint8 antialias",
            "normalization": "(v-127.5)/127.5",
            "timestamp_policy": "pure video source frame index/source fps; temporal pair average formatted <.1f seconds>",
            "pooling_normalization": "bf16_prefix",
        },
        "load_s": load_s,
        "source_files": {name: {"bytes": (model_dir / name).stat().st_size,
                                "sha256": sha256_file(model_dir / name)}
                         for name in SOURCE_FILES if (model_dir / name).is_file()},
        "cases": [],
    }
    sel = set(args.case)
    for case in CASES:
        if sel and case["id"] not in sel:
            continue
        video_path = videos_dir / case["video"]
        http_input = case["http_input"]
        parts = [http_input] if isinstance(http_input, dict) else http_input
        canonical = canonical_video_prompt(parts)
        official_text = canonical.replace("<|video|>", "<video>")
        sample = {"conversations": [{"from": "human", "value": official_text}],
                  "media": [{"type": "video", "path": str(video_path)}]}
        inputs, trace = processor.prepare(sample, return_trace=True)
        trace_entry = trace[0]
        frames, indices, timestamps, total, source_fps = pyav_sampled_frames(video_path)
        assert trace_entry["frame_timestamps"] == timestamps, (case["id"], trace_entry, timestamps)
        assert abs(trace_entry["source_fps"] - source_fps) < 1e-9 and trace_entry["decoder"] == "PyAV"
        final_path, video_embeds_path, fwd_path = encode_official(model, inputs)
        # Explicit multi-frame official input using the same PyAV-decoded frames.
        spec = {"type": "video", "frames": frames, "sample_fps": 1.0,
                "frame_timestamps": timestamps}
        sample2 = {"conversations": [{"from": "human", "value": official_text}], "media": [spec]}
        inputs2 = processor.prepare(sample2)
        pixel_path = inputs["pixel_values_videos"].detach().float().cpu()
        pixel_multi = inputs2["pixel_values_videos"].detach().float().cpu()
        assert torch.equal(pixel_path, pixel_multi), case["id"]
        assert torch.equal(inputs["input_ids"], inputs2["input_ids"]), case["id"]
        assert torch.equal(inputs["position_ids"], inputs2["position_ids"]), case["id"]
        assert torch.equal(inputs["video_grid_thw"], inputs2["video_grid_thw"]), case["id"]
        final_multi, video_embeds_multi, fwd_multi = encode_official(model, inputs2)
        input_ids = inputs["input_ids"][0].tolist()
        position_ids = inputs["position_ids"][:, 0, :].tolist()
        grid = inputs["video_grid_thw"][0].tolist()
        pixels = pixel_path.numpy().astype(np.float32)
        token_count = len(input_ids)
        video_tokens = int(video_embeds_path.shape[0])
        assert video_tokens == grid[0] * grid[1] * grid[2] // 4, (grid, video_tokens)
        assert pixels.shape[0] == grid[0] * grid[1] * grid[2] and pixels.shape[1] == 1536
        decoded = processor.tokenizer.decode(input_ids, skip_special_tokens=False)
        video_timestamps = [float(x) for x in re.findall(r"<(\d+\.\d) seconds>", decoded)]
        assert len(video_timestamps) == grid[0], (case["id"], video_timestamps, grid)
        cos_multi = float(np.dot(final_path.astype(np.float64), final_multi.astype(np.float64)) /
                          (np.linalg.norm(final_path.astype(np.float64)) * np.linalg.norm(final_multi.astype(np.float64))))
        stats = {
            "finite": bool(finite(final_path) and finite(video_embeds_path) and finite(pixels)),
            "final_norm": float(np.linalg.norm(final_path.astype(np.float64))),
            "video_embeds_shape": list(video_embeds_path.shape),
            "video_embed_norm_min": float(np.linalg.norm(video_embeds_path.astype(np.float64), axis=1).min()),
            "video_embed_norm_max": float(np.linalg.norm(video_embeds_path.astype(np.float64), axis=1).max()),
            "pixel_min": float(pixels.min()), "pixel_max": float(pixels.max()),
        }
        print(f"{case['id']}: L={token_count} grid={grid} video_tokens={video_tokens} "
              f"frames={len(indices)} fwd={fwd_path:.2f}s multi_fwd={fwd_multi:.2f}s "
              f"ts={video_timestamps} cos_multi={cos_multi:.9f}", flush=True)
        entry = {
            "id": case["id"], "mode": case["mode"], "video": case["video"],
            "video_bytes": video_path.stat().st_size, "video_sha256": sha256_file(video_path),
            "http_input": http_input, "canonical_text": canonical, "official_text": official_text,
            "source_frames": total, "source_fps": source_fps,
            "duration_seconds": float(trace_entry["duration_seconds"]),
            "decoder": trace_entry["decoder"], "frame_indices": indices,
            "frame_timestamps": timestamps, "sampled_frames": len(indices),
            "video_timestamps": video_timestamps,
            "video_grid_thw": grid, "patches": int(pixels.shape[0]), "video_tokens": video_tokens,
            "token_count": token_count, "input_ids": input_ids, "position_ids": position_ids,
            "vector_file": case["id"] + ".npz", "stats": stats,
            "reference_forward_s": fwd_path,
            "multiframe": {
                "frames": int(frames.shape[0]), "frame_shape": list(frames.shape[1:]),
                "pixel_values_identical": True, "pixel_values_max_abs": 0.0,
                "input_ids_identical": True, "position_ids_identical": True,
                "token_count": len(inputs2["input_ids"][0]),
                "video_grid_thw": inputs2["video_grid_thw"][0].tolist(),
                "final_cosine_vs_path": cos_multi, "final_norm": float(np.linalg.norm(final_multi.astype(np.float64))),
                "finite": finite(final_multi), "reference_forward_s": fwd_multi,
            },
        }
        arrays = {"final": final_path, "video_embeds": video_embeds_path,
                  "pixel_values_videos": pixels, "position_ids": np.asarray(position_ids, dtype=np.float32),
                  "multiframe_final": final_multi, "multiframe_video_embeds": video_embeds_multi}
        npz_path = out_dir / entry["vector_file"]
        write_npz(npz_path, arrays)
        entry["vector_bytes"] = npz_path.stat().st_size
        entry["vector_sha256"] = sha256_file(npz_path)
        manifest["cases"].append(entry)
    if not args.case:
        (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    else:
        # Merge partial updates into existing manifest for development convenience.
        mf = out_dir / "manifest.json"
        if mf.is_file():
            old = json.loads(mf.read_text())
            by_id = {c["id"]: c for c in old.get("cases", [])}
            for c in manifest["cases"]:
                by_id[c["id"]] = c
            manifest["cases"] = [by_id[c["id"]] for c in CASES if c["id"] in by_id]
            manifest["load_s"] = old.get("load_s", manifest["load_s"])
        mf.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print("load_s", load_s, "manifest cases", len(manifest["cases"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
