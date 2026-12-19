#!/usr/bin/env python3
"""External official PyTorch FP32 reference for T43a WeMM joint video-audio.

Runs only in the external acceptance venv (torch + transformers==5.11.0 +
numpy + Pillow + qwen_vl_utils + av). The native engine never imports or
launches Python. Every case runs the checkpoint's own official processor twice:
  * joint video_audio: media item type=video_audio path, official ReadVideoAudio
    (AudioToolbox-equivalent windowing, <=1 fps / max_frames=64, PyAV audio
    decode/resample) and the official video_audio timestamp/audio_pad template;
  * visual-only video: media item type=video path, official load_video_frames
    (fps=1 / max_frames=64) and the ordinary video template.
CPU FP32 model forward saves each final vector, plus vision merger output,
audio tower output, audio feature, pixel values, input ids and positions.
"""
from __future__ import annotations
import argparse, hashlib, io, json, platform, re, time, zipfile
from pathlib import Path
import numpy as np

CASES = [
    {"id": "video-motion-tone-joint-only", "video": "video_motion_tone_2s.mov",
     "http_input": {"video": "video_motion_tone_2s.mov", "use_audio_in_video": True},
     "visual_input": {"video": "video_motion_tone_2s.mov"},
     "mode": "joint-pcm-auto-only-single-block"},
    {"id": "video-motion-tone-joint-array-text-first", "video": "video_motion_tone_2s.mov",
     "http_input": [{"text": "a moving tone and colour fields"},
                    {"video": "video_motion_tone_2s.mov", "use_audio_in_video": True}],
     "visual_input": [{"text": "a moving tone and colour fields"},
                      {"video": "video_motion_tone_2s.mov"}],
     "mode": "joint-pcm-ordered-array-text-first"},
    {"id": "video-chord-gradient-joint-text-mp4", "video": "video_chord_gradient_4s.mp4",
     "http_input": {"text": "a synthetic chord over a colour gradient",
                    "video": "video_chord_gradient_4s.mp4", "use_audio_in_video": True},
     "visual_input": {"text": "a synthetic chord over a colour gradient",
                      "video": "video_chord_gradient_4s.mp4"},
     "mode": "joint-aac-stereo-44k-resample-two-blocks-text-appended"},
    {"id": "video-resize-odd-joint-explicit-middle", "video": "video_resize_odd_3s.mov",
     "http_input": {"text": "before the clip <|video|> <|audio|> after the clip",
                    "video": "video_resize_odd_3s.mov", "use_audio_in_video": True},
     "visual_input": {"text": "before the clip <|video|> after the clip",
                      "video": "video_resize_odd_3s.mov"},
     "mode": "joint-pcm-resize-odd-frame-explicit-pair"},
    {"id": "video-long-overflow-joint-array", "video": "video_long_66f_64x64.mp4",
     "http_input": [{"video": "video_long_66f_64x64.mp4", "use_audio_in_video": True},
                    {"text": "a long synthetic audiovisual sequence"}],
     "visual_input": [{"video": "video_long_66f_64x64.mp4"},
                      {"text": "a long synthetic audiovisual sequence"}],
     "mode": "joint-aac-long-66s-three-chunks-max64-frames-uniform-grid"},
]

SOURCE_FILES = ["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
                "preprocessor_config.json", "processor_config.json", "video_preprocessor_config.json",
                "processing_wemm_embedding.py", "media_loader.py", "decode_worker.py",
                "modeling_qwen3_5.py", "modeling_wemm_embedding.py", "embedding_output.py",
                "inference.py", "requirements-inference.txt"]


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


def append_piece(prompt: str, piece: str) -> str:
    if not piece:
        return prompt
    if prompt and prompt[-1] != " ":
        prompt += " "
    return prompt + piece


def shared_prompt(http_input, joint: bool) -> str:
    parts = [http_input] if isinstance(http_input, dict) else http_input
    explicit_audio = any("text" in p and "<|audio|>" in p.get("text", "") for p in parts)
    explicit_video = any("text" in p and "<|video|>" in p.get("text", "") for p in parts)
    prompt = ""
    for p in parts:
        if "text" in p:
            prompt = append_piece(prompt, p["text"])
        if "video" in p and not (joint and p.get("use_audio_in_video")):
            # Visual counterpart is requested without the audio flag.
            if not explicit_video:
                prompt = append_piece(prompt, "<|video|>")
            continue
        if "video" in p and joint and p.get("use_audio_in_video"):
            if not explicit_video:
                prompt = append_piece(prompt, "<|video|>")
            if not explicit_audio:
                prompt = append_piece(prompt, "<|audio|>")
    return prompt


def joint_official_text(canonical: str) -> str:
    pair = "<|video|> <|audio|>"
    if canonical.count(pair) != 1:
        raise SystemExit(f"joint canonical prompt needs one adjacent pair {pair!r}: {canonical!r}")
    return canonical.replace(pair, "<video_audio>")


def visual_official_text(canonical: str) -> str:
    if canonical.count("<|video|>") != 1 or "<|audio|>" in canonical:
        raise SystemExit(f"visual canonical prompt needs one <|video|> and no audio marker: {canonical!r}")
    return canonical.replace("<|video|>", "<video>")


def parse_joint_blocks(decoded: str):
    pattern = re.compile(r"<(\d+\.\d) seconds><\|vision_start\|>((?:<\|video_pad\|>)*)((?:<\|audio_pad\|>)*)<\|vision_end\|>")
    blocks = []
    for m in pattern.finditer(decoded):
        blocks.append({"timestamp": float(m.group(1)),
                       "video_pads": m.group(2).count("<|video_pad|>"),
                       "audio_pads": m.group(3).count("<|audio_pad|>")})
    return blocks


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
    model = model.float()
    load_s = time.time() - t0
    captured = {}
    def merger_hook(module, args_h, output):
        captured["video_embeds"] = output.detach().float().cpu().numpy().astype(np.float32)
    def audio_hook(module, args_h, output):
        captured["audio_embeds"] = output.detach().float().cpu().numpy().astype(np.float32)
    h_video = model.model.visual.merger.register_forward_hook(merger_hook)
    h_audio = model.model.audio.register_forward_hook(audio_hook)
    manifest = {
        "schema": "ghostane-wemm-video-audio-reference-v1",
        "tool": "tools/wemm_video_audio_reference/generate_reference.py",
        "model_id": "tencent/WeMM-Embedding-Omni-0.9B",
        "model_dir": str(model_dir),
        "reference_device": "cpu", "reference_dtype": "float32",
        "torch": torch.__version__, "transformers": transformers.__version__,
        "python": platform.python_version(), "platform": platform.platform(),
        "processor_class": type(processor).__name__,
        "joint_rules": {
            "toggle": "use_audio_in_video=true -> official media type video_audio path; false/omitted -> ordinary video path",
            "audio_sampling_rate": 16000, "audio_chunk_seconds": 30, "audio_tokens_per_chunk": 150,
            "audio_tokens_per_group": 25, "second_per_window": 0.2, "max_audio_seconds": 360,
            "max_frames": 64, "sample_fps_cap": 1.0,
            "joint_frame_rule": "duration=min(audio_end,start+360)-start where start=max(video_start,audio_start); video_end=min(video_end,end); fps=min(1,max_frames/duration); frames=min(max_frames,max(1,ceil(duration*fps-1e-7)))); frame grid start+i/fps, nearest source PTS",
            "audio_pad_split": "official split_into_groups_3vl([chunks*150],[grid_t],[2/fps/0.2]); audio_pad runs sit after each block's video_pad tokens inside <|vision_start|>...<|vision_end|>",
            "timestamp_policy": "source sampled PTS minus common start, temporal pairs averaged and formatted <.1f seconds>",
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
        # ----- joint video_audio path -----
        joint_canonical = shared_prompt(case["http_input"], True)
        joint_text = joint_official_text(joint_canonical)
        joint_sample = {"conversations": [{"from": "human", "value": joint_text}],
                        "media": [{"type": "video_audio", "path": str(video_path)}]}
        joint_inputs, joint_trace = processor.prepare(joint_sample, return_trace=True)
        jt = joint_trace[0]
        captured.clear()
        moved = {k: v for k, v in joint_inputs.items() if isinstance(v, torch.Tensor)}
        with torch.inference_mode():
            start = time.perf_counter()
            out = model(**moved, dimension=1024)
            joint_fwd_s = time.perf_counter() - start
        joint_final = out.embeddings[0].detach().float().cpu().numpy().astype(np.float32)
        assert "video_embeds" in captured and "audio_embeds" in captured
        video_embeds = captured["video_embeds"].copy()
        audio_embeds = captured["audio_embeds"].copy()
        joint_ids = joint_inputs["input_ids"][0].tolist()
        joint_positions = joint_inputs["position_ids"][:, 0, :].tolist()
        joint_decoded = processor.tokenizer.decode(joint_ids, skip_special_tokens=False)
        blocks = parse_joint_blocks(joint_decoded)
        grid = joint_inputs["video_grid_thw"][0].tolist()
        audio_features = joint_inputs["audio_feature"].detach().float().cpu().numpy().astype(np.float32)
        pixel_joint = joint_inputs["pixel_values_videos"].detach().float().cpu().numpy().astype(np.float32)
        audio_lengths = joint_inputs["audio_lengths"].tolist()
        audio_tokens = int(sum(b["audio_pads"] for b in blocks))
        video_pads = int(sum(b["video_pads"] for b in blocks))
        assert audio_tokens == audio_lengths[0] == int(audio_features.shape[0]) * 150
        assert len(blocks) == grid[0]
        assert video_pads == grid[0] * grid[1] * grid[2] // 4
        assert blocks[0]["video_pads"] == grid[1] * grid[2] // 4
        assert video_embeds.shape[0] == video_pads and video_embeds.shape[1] == 1024
        assert audio_embeds.size == audio_tokens * 1024
        frame_times = [float(t) - float(jt["start"]) for t in jt["frame_pts"]]
        # ----- visual-only video path for the same source -----
        visual_canonical = shared_prompt(case["visual_input"], False)
        visual_text = visual_official_text(visual_canonical)
        visual_sample = {"conversations": [{"from": "human", "value": visual_text}],
                         "media": [{"type": "video", "path": str(video_path)}]}
        visual_inputs, visual_trace = processor.prepare(visual_sample, return_trace=True)
        vt = visual_trace[0]
        captured.clear()
        moved_v = {k: v for k, v in visual_inputs.items() if isinstance(v, torch.Tensor)}
        with torch.inference_mode():
            start = time.perf_counter()
            out_v = model(**moved_v, dimension=1024)
            visual_fwd_s = time.perf_counter() - start
        visual_final = out_v.embeddings[0].detach().float().cpu().numpy().astype(np.float32)
        visual_embeds = captured["video_embeds"].copy()
        visual_ids = visual_inputs["input_ids"][0].tolist()
        visual_positions = visual_inputs["position_ids"][:, 0, :].tolist()
        visual_grid = visual_inputs["video_grid_thw"][0].tolist()
        visual_decoded = processor.tokenizer.decode(visual_ids, skip_special_tokens=False)
        cos_joint_visual = float(np.dot(joint_final.astype(np.float64), visual_final.astype(np.float64)) /
                                 (np.linalg.norm(joint_final.astype(np.float64)) *
                                  np.linalg.norm(visual_final.astype(np.float64))))
        print(f"{case['id']}: joint L={len(joint_ids)} grid={grid} blocks={[b['audio_pads'] for b in blocks]} "
              f"audio_tokens={audio_tokens} fwd={joint_fwd_s:.2f}s visual L={len(visual_ids)} grid={visual_grid} "
              f"cos_joint_vis={cos_joint_visual:.6f}", flush=True)
        entry = {
            "id": case["id"], "mode": case["mode"], "video": case["video"],
            "video_bytes": video_path.stat().st_size, "video_sha256": sha256_file(video_path),
            "http_input": case["http_input"], "visual_http_input": case["visual_input"],
            "canonical_text": joint_canonical, "official_text": joint_text,
            "visual_canonical_text": visual_canonical, "visual_official_text": visual_text,
            "joint_trace": jt, "visual_trace": vt,
            "source_fps": float(vt["source_fps"]),
            "source_duration_seconds": float(vt["duration_seconds"]),
            "visual_frame_timestamps": vt["frame_timestamps"],
            "sampled_frames": int(jt["frames"]), "frame_timestamps": frame_times,
            "fps": float(jt["fps"]), "start_seconds": float(jt["start"]), "end_seconds": float(jt["end"]),
            "audio_samples": int(jt["audio_samples"]), "audio_chunks": int(audio_features.shape[0]),
            "audio_lengths": audio_lengths, "audio_tokens": audio_tokens,
            "audio_group_tokens": [b["audio_pads"] for b in blocks],
            "video_timestamps": [b["timestamp"] for b in blocks],
            "video_grid_thw": grid, "sampled_video_blocks": [b["video_pads"] for b in blocks],
            "patches": int(pixel_joint.shape[0]), "video_tokens": int(video_pads),
            "token_count": len(joint_ids), "input_ids": joint_ids, "position_ids": joint_positions,
            "decoded_contains_pair_blocks": bool(blocks),
            "stats": {"finite": bool(np.isfinite(joint_final).all() and np.isfinite(visual_final).all()
                                     and np.isfinite(video_embeds).all() and np.isfinite(audio_embeds).all()
                                     and np.isfinite(audio_features).all()),
                      "final_norm": float(np.linalg.norm(joint_final.astype(np.float64))),
                      "visual_final_norm": float(np.linalg.norm(visual_final.astype(np.float64))),
                      "cosine_joint_vs_visual": cos_joint_visual,
                      "video_embed_norm_min": float(np.linalg.norm(video_embeds.astype(np.float64), axis=1).min()),
                      "video_embed_norm_max": float(np.linalg.norm(video_embeds.astype(np.float64), axis=1).max()),
                      "audio_embed_norm_min": float(np.linalg.norm(audio_embeds.astype(np.float64), axis=-1).min()),
                      "audio_embed_norm_max": float(np.linalg.norm(audio_embeds.astype(np.float64), axis=-1).max())},
            "reference_forward_s": joint_fwd_s,
            "visual": {"visual_http_input": case["visual_input"], "visual_canonical_text": visual_canonical,
                       "visual_official_text": visual_text, "trace": vt,
                       "sampled_frames": len(vt["frame_timestamps"]), "fps": 1.0,
                       "video_grid_thw": visual_grid, "patches": int(visual_inputs["pixel_values_videos"].shape[0]),
                       "video_tokens": int(visual_grid[0] * visual_grid[1] * visual_grid[2] // 4),
                       "token_count": len(visual_ids), "input_ids": visual_ids,
                       "position_ids": visual_positions, "video_timestamps":
                           [float(x) for x in re.findall(r"<(\d+\.\d) seconds>", visual_decoded)],
                       "visual_final_norm": float(np.linalg.norm(visual_final.astype(np.float64))),
                       "reference_forward_s": visual_fwd_s,
                       "final_cosine_vs_joint": cos_joint_visual,
                       "pixel_values_identical_to_joint": bool(pixel_joint.shape == visual_inputs["pixel_values_videos"].shape and
                           np.array_equal(pixel_joint, visual_inputs["pixel_values_videos"].detach().float().cpu().numpy()))},
            "vector_file": case["id"] + ".npz",
        }
        arrays = {"final": joint_final, "visual_final": visual_final,
                  "video_embeds": video_embeds, "visual_video_embeds": visual_embeds,
                  "audio_embeds": audio_embeds, "pixel_values_videos": pixel_joint,
                  "audio_feature": audio_features,
                  "position_ids": np.asarray(joint_positions, dtype=np.float32),
                  "visual_position_ids": np.asarray(visual_positions, dtype=np.float32)}
        npz_path = out_dir / entry["vector_file"]
        write_npz(npz_path, arrays)
        entry["vector_bytes"] = npz_path.stat().st_size
        entry["vector_sha256"] = sha256_file(npz_path)
        manifest["cases"].append(entry)
    h_video.remove(); h_audio.remove()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print("load_s", load_s, "manifest cases", len(manifest["cases"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
