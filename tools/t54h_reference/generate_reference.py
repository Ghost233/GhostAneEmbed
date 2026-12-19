#!/usr/bin/env python3
"""Independent official PyTorch CPU FP32 video reference for T54h WeMM-Embedding-2B.

External acceptance tooling only. The native engine never imports or launches
Python. Runs in the external reference venv (torch 2.14.1 / transformers
5.11.0 / qwen-vl-utils 0.0.14 / torchvision 0.29.2 / PyAV / numpy) against the
read-only official checkpoint.

The venv has no decord and torchvision.io.read_video is unavailable, so the
reference registers an external PyAV decode backend in qwen_vl_utils.vision_process
that mirrors _read_video_torchvision (full decoded frame count and stream fps,
then qwen_vl_utils smart_nframes + torch.linspace). All official sampling,
antialiased bicubic frame resize, total-pixel budget, Qwen3VLProcessor template
expansion/timestamp formatting, Qwen3VLVideoProcessor patch layout and the
Qwen3.5 FP32 model forward are the unmodified official code paths.
"""
from __future__ import annotations
import argparse, hashlib, io, json, os, platform, re, sys, time, zipfile
from pathlib import Path
import numpy as np

VIDEO_MARK = "<" + chr(0x7c) + "video" + chr(0x7c) + ">"
IM_START = "<" + chr(0x7c) + "im_start" + chr(0x7c) + ">"
IM_END = "<" + chr(0x7c) + "im_end" + chr(0x7c) + ">"

CASES = [
    {"id": "video-mp4-only", "video": "video_gradient_12f_64x64.mp4",
     "content": [{"type": "video"}], "http_input": {"video": "video_gradient_12f_64x64.mp4"},
     "mode": "video-only-mp4-h264-12source-4sampled", "mrl": True, "tower_ref": True},
    {"id": "video-mp4-text-leading", "video": "video_gradient_12f_64x64.mp4",
     "content": [{"type": "text", "text": "a moving synthetic color gradient"}, {"type": "video"}],
     "http_input": {"video": "video_gradient_12f_64x64.mp4", "text": "a moving synthetic color gradient"},
     "mode": "flat-object-text-then-video"},
    {"id": "video-mp4-array-video-then-text", "video": "video_gradient_12f_64x64.mp4",
     "content": [{"type": "video"}, {"type": "text", "text": "a moving synthetic color gradient"}],
     "http_input": [{"video": "video_gradient_12f_64x64.mp4"}, {"text": "a moving synthetic color gradient"}],
     "mode": "ordered-array-video-first-then-text"},
    {"id": "video-mp4-explicit-middle", "video": "video_gradient_12f_64x64.mp4",
     "content": [{"type": "text", "text": "before the clip"}, {"type": "video"}, {"type": "text", "text": "after the clip"}],
     "http_input": {"text": "before the clip " + VIDEO_MARK + " after the clip", "video": "video_gradient_12f_64x64.mp4"},
     "mode": "explicit-placeholder-middle"},
    {"id": "video-audio-track-visual-only", "video": "video_audio_track_12f_64x64.mp4",
     "content": [{"type": "video"}], "http_input": {"video": "video_audio_track_12f_64x64.mp4"},
     "mode": "muxed-aac-audio-track-visual-path-only"},
    {"id": "video-mov-prores-resize", "video": "video_resize_10f_96x64.mov",
     "content": [{"type": "video"}], "http_input": {"video": "video_resize_10f_96x64.mov"},
     "mode": "mov-prores-96x64-upscale-320x448", "tower_ref": True},
    {"id": "video-tiny-two-frames", "video": "video_tiny_3f_64x64.mp4",
     "content": [{"type": "video"}], "http_input": {"video": "video_tiny_3f_64x64.mp4"},
     "mode": "3-source-frames-clamped-to-2-sampled-grid-t1", "tower_ref": True},
    {"id": "video-24frames-2048-bracket", "video": "video_24f_96source_64x64.mp4",
     "content": [{"type": "video"}], "http_input": {"video": "video_24f_96source_64x64.mp4"},
     "mode": "96-source-frames-8fps-24-sampled-2048-token-bracket"},
]
SAMPLING_CASES = [
    {"id": "video-sampling-768cap", "video": "video_sampling_768cap_800f_64x64.mp4",
     "mode": "800-source-frames-1fps-requested-1600-capped-768"},
]
SOURCE_FILES = ["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
                "processor_config.json", "chat_template.jinja", "embedding_chat_template.jinja",
                "modeling_wemm_embedding.py", "modeling_st_wemm.py", "modules.json",
                "sentence_bert_config.json", "config_sentence_transformers.json", "README.md",
                "patch_sglang_video.py"]
MRL_DIMS = [64, 128, 256, 512, 1024, 2048]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_npz(path: Path, arrays: dict, compressed: bool = False) -> None:
    compression = zipfile.ZIP_DEFLATED if compressed else zipfile.ZIP_STORED
    with zipfile.ZipFile(path, "w", compression=compression) as z:
        for name, arr in arrays.items():
            arr = np.ascontiguousarray(arr)
            buf = io.BytesIO()
            np.save(buf, arr, allow_pickle=False)
            z.writestr(name + ".npy", buf.getvalue())


def snapshot_dir(root: Path) -> list[dict]:
    entries = []
    for p in sorted(root.iterdir()):
        if p.is_file():
            st = p.stat()
            entries.append({"name": p.name, "bytes": int(st.st_size), "mtime_ns": int(st.st_mtime_ns)})
    return entries


def bf16_prefix_pool(hidden_np: np.ndarray, output_dim: int, dim: int) -> np.ndarray:
    import torch
    import torch.nn.functional as F
    x = torch.as_tensor(hidden_np, dtype=torch.float32)[:output_dim].to(torch.bfloat16)[:dim]
    return F.normalize(x, p=2, dim=-1).float().numpy().astype(np.float32)


def fp32_prefix_pool(hidden_np: np.ndarray, dim: int) -> np.ndarray:
    x = hidden_np[:dim].astype(np.float64)
    n = np.linalg.norm(x)
    return (x / (n if n > 1e-12 else 1e-12)).astype(np.float32)


def canonical_video_prompt(http_input) -> str:
    """Reproduce embedding_http canonical_shared_media_prompt for one video sample."""
    parts = [http_input] if isinstance(http_input, dict) else list(http_input)
    explicit = any("text" in p and VIDEO_MARK in p.get("text", "") for p in parts)
    prompt = ""
    def append_piece(piece: str) -> None:
        nonlocal prompt
        if not piece:
            return
        if prompt and prompt[-1] != " ":
            prompt += " "
        prompt += piece
    for p in parts:
        if "text" in p:
            append_piece(p["text"])
        if "video" in p and not explicit:
            append_piece(VIDEO_MARK)
    return prompt


def install_external_pyav_backend():
    """Register an independent PyAV decode backend mirroring _read_video_torchvision."""
    import av, torch
    import qwen_vl_utils.vision_process as vp

    def pyav_read_video(ele):
        path = ele["video"]
        with av.open(str(path)) as container:
            if len(container.streams.video) == 0:
                raise ValueError(f"no video stream: {path}")
            stream = container.streams.video[0]
            stream.codec_context.thread_count = 1
            fps = float(stream.average_rate or 0)
            frames = [frame.to_ndarray(format="rgb24") for frame in container.decode(stream)]
        if not frames or not (np.isfinite(fps) and fps > 0):
            raise ValueError(f"invalid decode metadata: {path}")
        total = len(frames)
        video = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).contiguous()  # T,C,H,W uint8
        nframes = vp.smart_nframes(ele, total_frames=total, video_fps=fps)
        idx = torch.linspace(0, total - 1, nframes).round().long()
        sample_fps = nframes / max(total, 1e-6) * fps
        metadata = dict(fps=fps, frames_indices=idx, total_num_frames=total, video_backend="pyav-external")
        return video[idx], metadata, sample_fps

    vp.VIDEO_READER_BACKENDS["pyav_external"] = pyav_read_video
    vp.FORCE_QWENVL_VIDEO_READER = "pyav_external"
    return vp


def pyav_metadata(path: Path):
    import av
    with av.open(str(path)) as container:
        video_streams = container.streams.video
        audio_streams = container.streams.audio
        if not video_streams:
            return {"audio_only": True, "video_streams": 0, "audio_streams": len(audio_streams)}
        stream = video_streams[0]
        stream.codec_context.thread_count = 1
        count = sum(1 for _ in container.decode(stream))
        return {"video_streams": len(video_streams), "audio_streams": len(audio_streams),
                "total_frames": count, "fps": float(stream.average_rate or 0),
                "codec": stream.codec_context.name,
                "width": int(stream.codec_context.width), "height": int(stream.codec_context.height)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--videos-dir", default=str(Path(__file__).resolve().parent / "videos"))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--case", action="append", default=[])
    args = ap.parse_args()
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "0")
    import torch, transformers, torchvision, av
    from transformers import AutoProcessor, AutoModel
    model_dir = Path(args.model_dir).resolve()
    videos_dir = Path(args.videos_dir).resolve()
    out_dir = Path(args.out_dir).resolve(); out_dir.mkdir(parents=True, exist_ok=True)
    vp = install_external_pyav_backend()
    before_snap = snapshot_dir(model_dir)
    t0 = time.time()
    processor = AutoProcessor.from_pretrained(str(model_dir), trust_remote_code=True, local_files_only=True)
    model = AutoModel.from_pretrained(str(model_dir), trust_remote_code=True, local_files_only=True,
                                     dtype=torch.float32, attn_implementation="sdpa").eval()
    model = model.float()
    load_s = time.time() - t0
    output_dim = int(model.config.text_config.hidden_size)
    manifest_path = out_dir / "manifest.json"
    manifest = {}
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            manifest = {}
    manifest.update({
        "schema": "ghostane-t54h-wemm-2b-video-reference-v1",
        "tool": "tools/t54h_reference/generate_reference.py",
        "model_id": "tencent/WeMM-Embedding-2B",
        "model_dir": str(model_dir),
        "reference_device": "cpu", "reference_dtype": "float32",
        "torch": torch.__version__, "transformers": transformers.__version__,
        "torchvision": torchvision.__version__, "av": av.__version__,
        "qwen_vl_utils_version": "0.0.14",
        "python": platform.python_version(), "platform": platform.platform(),
        "processor_class": type(processor).__name__,
        "video_processor_class": type(processor.video_processor).__name__,
        "decode_backend": "external pyav-external reader in qwen_vl_utils (torchvision.io.read_video unavailable in venv); official qwen_vl_utils smart_nframes/torch.linspace/bicubic resize and Qwen3VLProcessor unchanged",
        "video_rules": {
            "sample_fps": 2.0, "min_frames": 4, "max_frames": 768, "frame_factor": 2,
            "model_seq_len": 128000, "image_patch_size": 16, "resize_factor": 32,
            "video_min_token_num": 128, "video_max_token_num": 768,
            "frame_min_pixels": 128 * 32 * 32, "frame_max_pixels": 768 * 32 * 32,
            "total_pixels": 128000 * 32 * 32 * 0.9, "max_pixels_floor": int(128 * 32 * 32 * 1.05),
            "frame_resample": "torchvision.transforms.functional.resize BICUBIC antialias=True (Keys a=-0.5, float32 accumulation, uint8 round-to-even)",
            "processor_stage": {"factor": 32, "min_pixels": processor.video_processor.size.shortest_edge,
                                "max_pixels": processor.video_processor.size.longest_edge,
                                "resample": int(processor.video_processor.resample)},
            "temporal_patch_size": 2, "spatial_merge_size": 2, "patch_size": 16,
            "normalization": "(v-127.5)/127.5",
            "timestamp_policy": "source frame index/source fps; temporal pair average formatted <.1f seconds>",
            "prompt_template": "Qwen3VLProcessor stock video template with outer vision_start/vision_end, one timestamped block per temporal pair and in-place timestamp tokenization",
            "pooling_normalization": "bf16_prefix",
        },
        "load_s": load_s,
        "source_files": {name: {"bytes": (model_dir / name).stat().st_size,
                                "sha256": sha256_file(model_dir / name)}
                         for name in SOURCE_FILES if (model_dir / name).is_file()},
        "source_readonly_unchanged": before_snap == snapshot_dir(model_dir),
    })
    manifest.setdefault("cases", [])
    manifest.setdefault("sampling_only_cases", [])
    sel = set(args.case)

    def replace_case(bucket, entry):
        manifest[bucket] = [c for c in manifest[bucket] if c["id"] != entry["id"]] + [entry]

    for case in CASES:
        if sel and case["id"] not in sel:
            continue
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
        grid = inputs["video_grid_thw"][0].tolist()
        input_ids = inputs["input_ids"][0].tolist()
        position_ids, rope_deltas = model.model.get_rope_index(
            inputs["input_ids"], inputs["mm_token_type_ids"],
            video_grid_thw=inputs["video_grid_thw"], attention_mask=inputs["attention_mask"])
        positions_np = position_ids[:, 0, :].detach().cpu().numpy().astype(np.int64)
        decoded = processor.tokenizer.decode(input_ids, skip_special_tokens=False)
        decoded_timestamps = [float(x) for x in re.findall(r"<(\d+\.\d) seconds>", decoded)]
        assert decoded_timestamps == [round(t, 1) for t in timestamps], (case["id"], decoded_timestamps, timestamps)
        captured = {}
        def merger_hook(_module, _args, output):
            captured["video_embeds"] = output.detach().float().cpu().numpy()
        hook = model.model.visual.merger.register_forward_hook(merger_hook)
        with torch.inference_mode():
            model.model.rope_deltas = None
            fwd_start = time.perf_counter()
            out = model.model(**inputs, use_cache=False)
            fwd_s = time.perf_counter() - fwd_start
        hook.remove()
        hidden = out.last_hidden_state[0, -1].detach().float().cpu().numpy()
        video_embeds = captured["video_embeds"].astype(np.float32)
        pixel_values = inputs["pixel_values_videos"].detach().float().cpu().numpy().astype(np.float32)
        video_tokens = int(video_embeds.shape[0])
        assert video_tokens == grid[0] * grid[1] * grid[2] // 4, (grid, video_tokens)
        assert pixel_values.shape == (grid[0] * grid[1] * grid[2], 1536), pixel_values.shape
        assert positions_np.shape == (3, len(input_ids))
        final = bf16_prefix_pool(hidden, output_dim, output_dim)
        arrays = {
            "final": final,
            "final_fp32": fp32_prefix_pool(hidden, output_dim),
            "last_hidden": hidden.astype(np.float32),
            "input_ids": np.asarray(input_ids, dtype=np.int64),
            "position_ids": positions_np,
        }
        if case.get("mrl"):
            for d in MRL_DIMS:
                arrays[f"mrl_{d}"] = bf16_prefix_pool(hidden, output_dim, d)
                arrays[f"mrl_fp32_{d}"] = fp32_prefix_pool(hidden, d)
        npz_path = out_dir / f"{case['id']}.npz"
        write_npz(npz_path, arrays, compressed=True)
        tower_file = None
        if case.get("tower_ref"):
            tower_file = f"{case['id']}.tower.npz"
            write_npz(out_dir / tower_file, {
                "pixel_values_videos": pixel_values,
                "video_embeds": video_embeds,
            }, compressed=True)
        meta = pyav_metadata(video_path)
        norm = float(np.linalg.norm(final.astype(np.float64)))
        finite = bool(np.isfinite(final).all() and np.isfinite(video_embeds).all() and np.isfinite(pixel_values).all())
        print(f"{case['id']}: L={len(input_ids)} grid={grid} video_tokens={video_tokens} "
              f"frames={len(frames_indices)} fetched={fetched_shape} fwd={fwd_s:.2f}s norm={norm:.6f} "
              f"finite={finite} ts={decoded_timestamps}", flush=True)
        entry = {
            "id": case["id"], "video": case["video"], "video_sha256": sha256_file(video_path),
            "mode": case["mode"], "http_input": case["http_input"],
            "canonical_text": canonical_video_prompt(case["http_input"]),
            "decoded_media_metadata": meta,
            "raw_chat_template": raw_template,
            "fetched_video_tensor_shape": fetched_shape,
            "source_fps": fps, "source_total_frames": total_frames,
            "frame_indices": frames_indices, "frame_count": len(frames_indices),
            "token_timestamps": timestamps,
            "decoded_timestamps": decoded_timestamps,
            "video_grid_thw": grid,
            "resized_height": grid[1] * 16, "resized_width": grid[2] * 16,
            "patches": grid[0] * grid[1] * grid[2],
            "video_tokens": video_tokens, "token_count": len(input_ids),
            "input_ids": input_ids,
            "position_ids": positions_np.tolist(),
            "mrl_dims": MRL_DIMS if case.get("mrl") else [output_dim],
            "vector_file": npz_path.name, "vector_sha256": sha256_file(npz_path),
            "tower_file": tower_file,
            "final_norm": norm, "finite": finite,
            "video_embeds_sha256": hashlib.sha256(video_embeds.tobytes()).hexdigest(),
            "pixel_values_sha256": hashlib.sha256(pixel_values.tobytes()).hexdigest(),
            "reference_forward_s": round(fwd_s, 3),
        }
        replace_case("cases", entry)
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    for case in SAMPLING_CASES:
        if sel and case["id"] not in sel:
            continue
        video_path = videos_dir / case["video"]
        meta = pyav_metadata(video_path)
        nframes = vp.smart_nframes({}, total_frames=meta["total_frames"], video_fps=meta["fps"])
        idx = torch.linspace(0, meta["total_frames"] - 1, nframes).round().long().tolist()
        entry = {
            "id": case["id"], "video": case["video"], "video_sha256": sha256_file(video_path),
            "mode": case["mode"], "decoded_media_metadata": meta,
            "source_fps": meta["fps"], "source_total_frames": meta["total_frames"],
            "sampled_frames": nframes, "frame_indices": [int(x) for x in idx],
            "note": "sampling-only reference via qwen_vl_utils.smart_nframes + torch.linspace; no vision/text forward",
        }
        print(f"{case['id']}: total={meta['total_frames']} fps={meta['fps']} sampled={nframes} first={idx[:8]} last={idx[-4:]}", flush=True)
        replace_case("sampling_only_cases", entry)
        manifest["source_readonly_unchanged"] = before_snap == snapshot_dir(model_dir)
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    manifest["source_readonly_unchanged"] = before_snap == snapshot_dir(model_dir)
    manifest["peak_rss_bytes"] = int(__import__("resource").getrusage(__import__("resource").RUSAGE_SELF).ru_maxrss)
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {manifest_path} unchanged={manifest['source_readonly_unchanged']}", flush=True)
    return 0 if manifest["source_readonly_unchanged"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
