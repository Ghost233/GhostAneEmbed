#!/usr/bin/env python3
"""External official PyTorch CPU FP32 reference collector for T54e Omni-3B video.

Runs ONLY in the external acceptance venv (torch + transformers==5.11.0 +
Pillow + numpy + av + qwen_vl_utils). The native ghost-ane-embed binary never
invokes or depends on Python or ffmpeg.

Collects:
  1. Pure-video cases from tools/wemm_video_reference/videos/ (path-video AND
     explicit multi-frame equivalence, timestamp collision on 64-frame overflow,
     odd-frame padding, factor-64 resize, MRL [64..2048]).
  2. Same-clip with vs without audio cases from
     tools/wemm_video_audio_reference/videos/ (joint video_audio + visual-only
     video on the exact same media file, budget metadata, audio group tokens,
     128-mel features, 2048-d outputs, MRL [64..2048]).
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import platform
import re
import time
import zipfile
from pathlib import Path

import numpy as np

MRL_DIMS = [64, 128, 256, 512, 1024, 2048]

PURE_VIDEO_CASES = [
    {
        "id": "pv-mp4-only",
        "video": "video_gradient_41f_64x64.mp4",
        "http_input": {"video": "video_gradient_41f_64x64.mp4"},
        "mode": "pure-video-mp4-h264-no-audio",
    },
    {
        "id": "pv-mp4-text-appended",
        "video": "video_gradient_41f_64x64.mp4",
        "http_input": {
            "video": "video_gradient_41f_64x64.mp4",
            "text": "a moving synthetic color gradient",
        },
        "mode": "pure-video-plus-text-appended",
        "mrl": True,
    },
    {
        "id": "pv-mp4-array-video-first",
        "video": "video_gradient_41f_64x64.mp4",
        "http_input": [
            {"video": "video_gradient_41f_64x64.mp4"},
            {"text": "a moving synthetic color gradient"},
        ],
        "mode": "pure-video-ordered-array-video-first",
    },
    {
        "id": "pv-mp4-explicit-middle",
        "video": "video_gradient_41f_64x64.mp4",
        "http_input": {
            "text": "before the clip <|video|> after the clip",
            "video": "video_gradient_41f_64x64.mp4",
        },
        "mode": "pure-video-explicit-middle-placeholder",
    },
    {
        "id": "pv-mov-resize-odd-frames",
        "video": "video_resize_3f_96x64.mov",
        "http_input": {"video": "video_resize_3f_96x64.mov"},
        "mode": "pure-video-mov-prores-resize-odd-frame-pad",
    },
    {
        "id": "pv-mp4-two-frames-grid-t1",
        "video": "video_short_2f_64x64.mp4",
        "http_input": {"video": "video_short_2f_64x64.mp4"},
        "mode": "pure-video-mp4-24fps-2-frames-grid-t1",
    },
    {
        "id": "pv-mp4-uniform-overflow-64",
        "video": "video_overflow_64f_64x64.mp4",
        "http_input": {"video": "video_overflow_64f_64x64.mp4"},
        "mode": "pure-video-mp4-2fps-150f-max64-uniform-overflow",
    },
]

VIDEO_AUDIO_CASES = [
    {
        "id": "va-motion-tone-only",
        "video": "video_motion_tone_2s.mov",
        "http_input": {"video": "video_motion_tone_2s.mov", "use_audio_in_video": True},
        "visual_input": {"video": "video_motion_tone_2s.mov"},
        "mode": "joint-pcm-single-block-150",
        "mrl": True,
    },
    {
        "id": "va-motion-tone-array-text-first",
        "video": "video_motion_tone_2s.mov",
        "http_input": [
            {"text": "a moving tone and colour fields"},
            {"video": "video_motion_tone_2s.mov", "use_audio_in_video": True},
        ],
        "visual_input": [
            {"text": "a moving tone and colour fields"},
            {"video": "video_motion_tone_2s.mov"},
        ],
        "mode": "joint-pcm-ordered-array-text-first",
    },
    {
        "id": "va-chord-gradient-mp4-text",
        "video": "video_chord_gradient_4s.mp4",
        "http_input": {
            "text": "a synthetic chord over a colour gradient",
            "video": "video_chord_gradient_4s.mp4",
            "use_audio_in_video": True,
        },
        "visual_input": {
            "text": "a synthetic chord over a colour gradient",
            "video": "video_chord_gradient_4s.mp4",
        },
        "mode": "joint-aac-stereo-44k-resample-two-blocks",
    },
    {
        "id": "va-resize-odd-explicit-middle",
        "video": "video_resize_odd_3s.mov",
        "http_input": {
            "text": "before the clip <|video|> <|audio|> after the clip",
            "video": "video_resize_odd_3s.mov",
            "use_audio_in_video": True,
        },
        "visual_input": {
            "text": "before the clip <|video|> after the clip",
            "video": "video_resize_odd_3s.mov",
        },
        "mode": "joint-pcm-resize-odd-frame-explicit-pair",
    },
    {
        "id": "va-long-overflow-66s",
        "video": "video_long_66f_64x64.mp4",
        "http_input": [
            {"video": "video_long_66f_64x64.mp4", "use_audio_in_video": True},
            {"text": "a long synthetic audiovisual sequence"},
        ],
        "visual_input": [
            {"video": "video_long_66f_64x64.mp4"},
            {"text": "a long synthetic audiovisual sequence"},
        ],
        "mode": "joint-aac-long-66s-3chunks-max64-frames",
    },
]

SOURCE_FILES = [
    "config.json",
    "model.safetensors.index.json",
    "model-00001-of-00002.safetensors",
    "model-00002-of-00002.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "preprocessor_config.json",
    "processor_config.json",
    "video_preprocessor_config.json",
    "processing_wemm_embedding.py",
    "media_loader.py",
    "decode_worker.py",
    "modeling_qwen3_5.py",
    "modeling_wemm_embedding.py",
    "embedding_output.py",
    "inference.py",
    "requirements-inference.txt",
]


def snapshot_dir(root: Path) -> dict:
    return {
        p.name: {"bytes": p.stat().st_size, "mtime_ns": p.stat().st_mtime_ns}
        for p in sorted(root.iterdir())
        if p.is_file()
    }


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
            buf = io.BytesIO()
            np.save(buf, arr, allow_pickle=False)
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
    if not joint and explicit_video:
        for p in parts:
            if "text" in p:
                prompt = append_piece(prompt, p["text"])
        return prompt
    for p in parts:
        if "text" in p:
            prompt = append_piece(prompt, p["text"])
        if "video" in p and not (joint and p.get("use_audio_in_video")):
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
    pattern = re.compile(
        r"<(\d+\.\d) seconds><\|vision_start\|>((?:<\|video_pad\|>)*)((?:<\|audio_pad\|>)*)<\|vision_end\|>"
    )
    blocks = []
    for m in pattern.finditer(decoded):
        blocks.append(
            {
                "timestamp": float(m.group(1)),
                "video_pads": m.group(2).count("<|video_pad|>"),
                "audio_pads": m.group(3).count("<|audio_pad|>"),
            }
        )
    return blocks


def pyav_sampled_frames(path: Path, max_frames: int = 64, fps: int = 1):
    import av

    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 1
        total = int(stream.frames or 0)
        source_fps = float(stream.average_rate or 0)
        if not total or not (np.isfinite(source_fps) and source_fps > 0):
            raise ValueError(f"fixture needs stable stream.frames/average_rate: {path}")
    indices = list(range(0, total, max(1, round(source_fps / fps))))
    if len(indices) > max_frames:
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


def bf16_prefix_mrl(raw_vec_fp32, dim: int):
    import torch
    import torch.nn.functional as F

    v = raw_vec_fp32[..., :dim].to(torch.bfloat16)
    v = F.normalize(v, p=2, dim=-1).float()
    return v[0].detach().cpu().numpy().astype(np.float32)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    a64 = np.asarray(a, dtype=np.float64)
    b64 = np.asarray(b, dtype=np.float64)
    return float(np.dot(a64, b64) / (np.linalg.norm(a64) * np.linalg.norm(b64)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument(
        "--pure-videos-dir",
        default=str(Path(__file__).resolve().parent.parent / "wemm_video_reference" / "videos"),
    )
    ap.add_argument(
        "--va-videos-dir",
        default=str(Path(__file__).resolve().parent.parent / "wemm_video_audio_reference" / "videos"),
    )
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--only", choices=["all", "pure", "va"], default="all")
    ap.add_argument(
        "--pcm-control-video",
        default=None,
        help="optional 16 kHz mono PCM control MOV to collect alongside/instead of the standard VA cases (use --only va with this flag)",
    )
    args = ap.parse_args()

    os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"
    import torch
    import transformers
    from transformers import AutoModel, AutoProcessor

    model_dir = Path(args.model_dir).resolve()
    pure_videos_dir = Path(args.pure_videos_dir).resolve()
    va_videos_dir = Path(args.va_videos_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    before_snap = snapshot_dir(model_dir)
    cfg = json.loads((model_dir / "config.json").read_text())
    out_dim = int(cfg["embedding_dimension"])
    mel_bins = int(cfg["audio_config"]["num_mel_bins"])
    second_per_window = float(cfg["audio_config"]["second_per_window"])
    max_source_pos = int(cfg["audio_config"]["max_source_positions"])
    win_frames = round(max_source_pos * second_per_window / 30.0)
    tokens_per_chunk = (max_source_pos - win_frames) // win_frames + 1

    t0 = time.time()
    processor = AutoProcessor.from_pretrained(model_dir, trust_remote_code=True, local_files_only=True)
    model = AutoModel.from_pretrained(
        model_dir,
        trust_remote_code=True,
        local_files_only=True,
        dtype=torch.float32,
        attn_implementation="sdpa",
    ).eval()
    model = model.float()
    load_s = time.time() - t0
    print(
        f"Loaded Omni-3B CPU FP32 in {load_s:.2f}s (out_dim={out_dim}, mel_bins={mel_bins}, "
        f"spw={second_per_window}, tokens_per_chunk={tokens_per_chunk})",
        flush=True,
    )

    captured = {}

    def merger_hook(_module, _args, output):
        captured["video_embeds"] = output.detach().float().cpu().numpy().astype(np.float32)

    def audio_hook(_module, _args, output):
        captured["audio_embeds"] = output.detach().float().cpu().numpy().astype(np.float32)

    def run_forward(moved: dict, want_mrl: bool):
        last_hidden_ref = {}

        def text_hook(_module, _args, output):
            hs = output.last_hidden_state if hasattr(output, "last_hidden_state") else output[0]
            last_hidden_ref["h"] = hs[:, -1, :].detach().float().cpu()

        th = model.model.language_model.register_forward_hook(text_hook)
        with torch.inference_mode():
            start = time.perf_counter()
            out = model(**moved, dimension=out_dim)
            fwd_s = time.perf_counter() - start
        th.remove()
        final = out.embeddings[0].detach().float().cpu().numpy().astype(np.float32)
        mrl = {}
        if want_mrl:
            raw_last = last_hidden_ref["h"]
            for d in MRL_DIMS:
                mrl[d] = bf16_prefix_mrl(raw_last, d)
            cos_check = cosine(mrl[out_dim], final)
            assert cos_check > 0.999999, f"MRL hook mismatch: {cos_check}"
        return final, mrl, fwd_s

    h_video = model.model.visual.merger.register_forward_hook(merger_hook)
    h_audio = model.model.audio.register_forward_hook(audio_hook)

    manifest = {
        "schema": "ghostane-t54e-omni-3b-video-reference-v1",
        "tool": "tools/t54e_reference/collect_official.py",
        "model_id": "tencent/WeMM-Embedding-Omni-3B",
        "model_dir": str(model_dir),
        "reference_device": "cpu",
        "reference_dtype": "float32",
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor_class": type(processor).__name__,
        "output_dimension": out_dim,
        "mrl_dimensions": MRL_DIMS,
        "embedding_inference": cfg.get("embedding_inference", {}),
        "audio_config": {
            k: cfg["audio_config"][k]
            for k in [
                "encoder_layers", "d_model", "encoder_attention_heads", "encoder_ffn_dim",
                "num_mel_bins", "max_source_positions", "second_per_window", "second_stride",
            ]
        },
        "qformer_config": {
            k: cfg["audio_config"]["qformer_config"][k]
            for k in [
                "hidden_size", "intermediate_size", "num_attention_heads",
                "num_hidden_layers", "encoder_width", "out_hidden_size",
                "query_length", "cross_attention_freq", "hidden_act", "layer_norm_eps",
            ]
        },
        "vision_config": {
            k: cfg["vision_config"][k]
            for k in [
                "depth", "hidden_size", "out_hidden_size", "num_heads",
                "intermediate_size", "patch_size", "spatial_merge_size",
                "temporal_patch_size", "num_position_embeddings", "in_channels", "hidden_act",
            ]
        },
        "tokens_per_audio_chunk": tokens_per_chunk,
        "load_s": load_s,
        "source_files": {
            name: {"bytes": (model_dir / name).stat().st_size, "sha256": sha256_file(model_dir / name)}
            for name in SOURCE_FILES
            if (model_dir / name).is_file()
        },
        "pure_video_cases": [],
        "video_audio_cases": [],
    }

    if args.only in ("all", "pure"):
        for case in PURE_VIDEO_CASES:
            video_path = pure_videos_dir / case["video"]
            canonical = shared_prompt(case["http_input"], False)
            official_text = visual_official_text(canonical)
            sample = {
                "conversations": [{"from": "human", "value": official_text}],
                "media": [{"type": "video", "path": str(video_path)}],
            }
            inputs, trace = processor.prepare(sample, return_trace=True)
            tr = trace[0]
            frames, indices, timestamps, total, source_fps = pyav_sampled_frames(video_path)
            assert tr["frame_timestamps"] == timestamps, (case["id"], tr, timestamps)
            assert abs(tr["source_fps"] - source_fps) < 1e-9 and tr["decoder"] == "PyAV"

            captured.clear()
            moved = {k: v for k, v in inputs.items() if isinstance(v, torch.Tensor)}
            final_path, mrl, fwd_path = run_forward(moved, bool(case.get("mrl")))
            video_embeds_path = captured["video_embeds"].copy()

            # Multi-frame equivalence check
            spec = {
                "type": "video",
                "frames": frames,
                "sample_fps": 1.0,
                "frame_timestamps": timestamps,
            }
            inputs2 = processor.prepare(
                {"conversations": [{"from": "human", "value": official_text}], "media": [spec]}
            )
            assert torch.equal(inputs["pixel_values_videos"], inputs2["pixel_values_videos"]), case["id"]
            assert torch.equal(inputs["input_ids"], inputs2["input_ids"]), case["id"]
            assert torch.equal(inputs["position_ids"], inputs2["position_ids"]), case["id"]
            assert torch.equal(inputs["video_grid_thw"], inputs2["video_grid_thw"]), case["id"]
            captured.clear()
            moved2 = {k: v for k, v in inputs2.items() if isinstance(v, torch.Tensor)}
            final_multi, _, fwd_multi = run_forward(moved2, False)

            input_ids = inputs["input_ids"][0].tolist()
            position_ids = inputs["position_ids"][:, 0, :].tolist()
            grid = inputs["video_grid_thw"][0].tolist()
            pixels = inputs["pixel_values_videos"].detach().float().cpu().numpy().astype(np.float32)
            video_tokens = int(video_embeds_path.shape[0])
            assert video_embeds_path.shape == (grid[0] * grid[1] * grid[2] // 4, out_dim)
            decoded = processor.tokenizer.decode(input_ids, skip_special_tokens=False)
            video_timestamps = [float(x) for x in re.findall(r"<(\d+\.\d) seconds>", decoded)]
            assert len(video_timestamps) == grid[0], (case["id"], len(video_timestamps), grid)
            cos_multi = cosine(final_path, final_multi)

            arrays = {
                "final": final_path,
                "final_multi": final_multi,
                "video_embeds": video_embeds_path,
                "pixel_values_videos": pixels,
                "position_ids": np.asarray(position_ids, dtype=np.float32),
            }
            for d, vec in mrl.items():
                arrays[f"mrl_{d}"] = vec
            npz_path = out_dir / f"{case['id']}.npz"
            write_npz(npz_path, arrays)
            norm = float(np.linalg.norm(final_path.astype(np.float64)))
            is_finite = bool(
                np.isfinite(final_path).all()
                and np.isfinite(video_embeds_path).all()
                and np.isfinite(pixels).all()
            )
            print(
                f"[pure] {case['id']}: L={len(input_ids)} grid={grid} vtok={video_tokens} "
                f"frames={len(indices)} fwd={fwd_path:.2f}s norm={norm:.6f} "
                f"cos_multi={cos_multi:.9f} mrl={sorted(mrl.keys())}",
                flush=True,
            )
            manifest["pure_video_cases"].append(
                {
                    "id": case["id"],
                    "mode": case["mode"],
                    "video": case["video"],
                    "video_bytes": video_path.stat().st_size,
                    "video_sha256": sha256_file(video_path),
                    "http_input": case["http_input"],
                    "canonical_text": canonical,
                    "official_text": official_text,
                    "source_frames": total,
                    "source_fps": source_fps,
                    "duration_seconds": float(tr["duration_seconds"]),
                    "decoder": tr["decoder"],
                    "frame_indices": indices,
                    "frame_timestamps": timestamps,
                    "sampled_frames": len(indices),
                    "video_timestamps": video_timestamps,
                    "video_grid_thw": grid,
                    "patches": int(pixels.shape[0]),
                    "video_tokens": video_tokens,
                    "token_count": len(input_ids),
                    "input_ids": input_ids,
                    "position_ids": position_ids,
                    "mrl_dimensions": sorted(mrl.keys()),
                    "stats": {
                        "finite": is_finite,
                        "final_norm": norm,
                        "video_embeds_shape": list(video_embeds_path.shape),
                    },
                    "multiframe": {
                        "pixel_values_identical": True,
                        "input_ids_identical": True,
                        "position_ids_identical": True,
                        "final_cosine_vs_path": cos_multi,
                        "reference_forward_s": fwd_multi,
                    },
                    "reference_forward_s": fwd_path,
                    "vector_file": npz_path.name,
                    "vector_bytes": npz_path.stat().st_size,
                    "vector_sha256": sha256_file(npz_path),
                }
            )

    if args.only in ("all", "va"):
        va_cases = list(VIDEO_AUDIO_CASES)
        if args.pcm_control_video:
            ctrl_path = str(Path(args.pcm_control_video).resolve())
            ctrl_name = Path(ctrl_path).name
            va_cases.append(
                {
                    "id": "va-chord-gradient-pcm16k-control",
                    "video": ctrl_name,
                    "_pcm_control_path": ctrl_path,
                    "http_input": {
                        "text": "a synthetic chord over a colour gradient",
                        "video": ctrl_name,
                        "use_audio_in_video": True,
                    },
                    "visual_input": {
                        "text": "a synthetic chord over a colour gradient",
                        "video": ctrl_name,
                    },
                    "mode": "pcm16k-mono-control-same-h264-stream",
                    "mrl": False,
                }
            )
        for case in va_cases:
            video_path = (
                Path(case["_pcm_control_path"])
                if "_pcm_control_path" in case
                else va_videos_dir / case["video"]
            )
            # --- joint video_audio path ---
            joint_canonical = shared_prompt(case["http_input"], True)
            joint_text = joint_official_text(joint_canonical)
            joint_sample = {
                "conversations": [{"from": "human", "value": joint_text}],
                "media": [{"type": "video_audio", "path": str(video_path)}],
            }
            joint_inputs, joint_trace = processor.prepare(joint_sample, return_trace=True)
            jt = joint_trace[0]
            captured.clear()
            moved = {k: v for k, v in joint_inputs.items() if isinstance(v, torch.Tensor)}
            joint_final, joint_mrl, joint_fwd_s = run_forward(moved, bool(case.get("mrl")))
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
            assert audio_tokens == audio_lengths[0] == int(audio_features.shape[0]) * tokens_per_chunk
            assert int(audio_features.shape[1]) == mel_bins, audio_features.shape
            assert len(blocks) == grid[0]
            assert video_pads == grid[0] * grid[1] * grid[2] // 4
            assert video_embeds.shape == (video_pads, out_dim)
            assert audio_embeds.size == audio_tokens * out_dim
            frame_times = [float(t) - float(jt["start"]) for t in jt["frame_pts"]]

            # --- visual-only video path for the EXACT same clip ---
            visual_canonical = shared_prompt(case["visual_input"], False)
            visual_text = visual_official_text(visual_canonical)
            visual_sample = {
                "conversations": [{"from": "human", "value": visual_text}],
                "media": [{"type": "video", "path": str(video_path)}],
            }
            visual_inputs, visual_trace = processor.prepare(visual_sample, return_trace=True)
            vt = visual_trace[0]
            captured.clear()
            moved_v = {k: v for k, v in visual_inputs.items() if isinstance(v, torch.Tensor)}
            visual_final, visual_mrl, visual_fwd_s = run_forward(moved_v, bool(case.get("mrl")))
            visual_embeds = captured["video_embeds"].copy()
            visual_ids = visual_inputs["input_ids"][0].tolist()
            visual_positions = visual_inputs["position_ids"][:, 0, :].tolist()
            visual_grid = visual_inputs["video_grid_thw"][0].tolist()
            visual_pixels = visual_inputs["pixel_values_videos"].detach().float().cpu().numpy().astype(np.float32)
            visual_decoded = processor.tokenizer.decode(visual_ids, skip_special_tokens=False)
            visual_ts = [float(x) for x in re.findall(r"<(\d+\.\d) seconds>", visual_decoded)]
            cos_jv = cosine(joint_final, visual_final)

            # Budget verification from official rule (8192 total AV tokens)
            av_budget_visual_tokens = 8192 - audio_tokens
            groups = grid[0]
            av_budget_max_pixels = min(512 * 32 * 32, (av_budget_visual_tokens * 1024) // groups)

            arrays = {
                "final": joint_final,
                "visual_final": visual_final,
                "video_embeds": video_embeds,
                "visual_video_embeds": visual_embeds,
                "audio_embeds": audio_embeds,
                "pixel_values_videos": pixel_joint,
                "visual_pixel_values_videos": visual_pixels,
                "audio_feature": audio_features,
                "position_ids": np.asarray(joint_positions, dtype=np.float32),
                "visual_position_ids": np.asarray(visual_positions, dtype=np.float32),
            }
            for d, vec in joint_mrl.items():
                arrays[f"mrl_{d}"] = vec
            for d, vec in visual_mrl.items():
                arrays[f"visual_mrl_{d}"] = vec
            npz_path = out_dir / f"{case['id']}.npz"
            write_npz(npz_path, arrays)
            print(
                f"[va] {case['id']}: joint L={len(joint_ids)} grid={grid} "
                f"audio_chunks={audio_features.shape[0]} atok={audio_tokens} "
                f"groups={[b['audio_pads'] for b in blocks]} fwd={joint_fwd_s:.2f}s | "
                f"visual L={len(visual_ids)} grid={visual_grid} fwd={visual_fwd_s:.2f}s | "
                f"cos_jv={cos_jv:.6f} mrl={sorted(joint_mrl.keys())}",
                flush=True,
            )
            manifest["video_audio_cases"].append(
                {
                    "id": case["id"],
                    "mode": case["mode"],
                    "video": case["video"],
                    "video_path": str(video_path),
                    "video_bytes": video_path.stat().st_size,
                    "video_sha256": sha256_file(video_path),
                    "http_input": case["http_input"],
                    "visual_http_input": case["visual_input"],
                    "canonical_text": joint_canonical,
                    "official_text": joint_text,
                    "visual_canonical_text": visual_canonical,
                    "visual_official_text": visual_text,
                    "joint_trace": jt,
                    "visual_trace": vt,
                    "source_fps": float(vt["source_fps"]),
                    "source_duration_seconds": float(vt["duration_seconds"]),
                    "sampled_frames": int(jt["frames"]),
                    "frame_timestamps": frame_times,
                    "fps": float(jt["fps"]),
                    "start_seconds": float(jt["start"]),
                    "end_seconds": float(jt["end"]),
                    "audio_samples": int(jt["audio_samples"]),
                    "audio_chunks": int(audio_features.shape[0]),
                    "audio_mel_bins": int(audio_features.shape[1]),
                    "audio_lengths": audio_lengths,
                    "audio_tokens": audio_tokens,
                    "audio_group_tokens": [b["audio_pads"] for b in blocks],
                    "video_timestamps": [b["timestamp"] for b in blocks],
                    "video_grid_thw": grid,
                    "sampled_video_blocks": [b["video_pads"] for b in blocks],
                    "patches": int(pixel_joint.shape[0]),
                    "video_tokens": int(video_pads),
                    "av_budget": {
                        "total_token_budget": 8192,
                        "audio_tokens": audio_tokens,
                        "visual_tokens_budget": av_budget_visual_tokens,
                        "groups": groups,
                        "max_pixels": av_budget_max_pixels,
                    },
                    "token_count": len(joint_ids),
                    "input_ids": joint_ids,
                    "position_ids": joint_positions,
                    "mrl_dimensions": sorted(joint_mrl.keys()),
                    "stats": {
                        "finite": bool(
                            np.isfinite(joint_final).all()
                            and np.isfinite(visual_final).all()
                            and np.isfinite(video_embeds).all()
                            and np.isfinite(audio_embeds).all()
                            and np.isfinite(audio_features).all()
                        ),
                        "final_norm": float(np.linalg.norm(joint_final.astype(np.float64))),
                        "visual_final_norm": float(np.linalg.norm(visual_final.astype(np.float64))),
                        "cosine_joint_vs_visual": cos_jv,
                    },
                    "reference_forward_s": joint_fwd_s,
                    "visual": {
                        "visual_http_input": case["visual_input"],
                        "visual_canonical_text": visual_canonical,
                        "visual_official_text": visual_text,
                        "sampled_frames": len(vt["frame_timestamps"]),
                        "fps": 1.0,
                        "video_grid_thw": visual_grid,
                        "patches": int(visual_pixels.shape[0]),
                        "video_tokens": int(visual_grid[0] * visual_grid[1] * visual_grid[2] // 4),
                        "token_count": len(visual_ids),
                        "input_ids": visual_ids,
                        "position_ids": visual_positions,
                        "video_timestamps": visual_ts,
                        "mrl_dimensions": sorted(visual_mrl.keys()),
                        "visual_final_norm": float(np.linalg.norm(visual_final.astype(np.float64))),
                        "reference_forward_s": visual_fwd_s,
                        "final_cosine_vs_joint": cos_jv,
                    },
                    "vector_file": npz_path.name,
                    "vector_bytes": npz_path.stat().st_size,
                    "vector_sha256": sha256_file(npz_path),
                }
            )

    h_video.remove()
    h_audio.remove()

    after_snap = snapshot_dir(model_dir)
    manifest["source_readonly_unchanged"] = before_snap == after_snap
    assert manifest["source_readonly_unchanged"], "read-only model dir changed!"

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(
        f"Saved {manifest_path} (pure={len(manifest['pure_video_cases'])}, "
        f"va={len(manifest['video_audio_cases'])}, readonly={manifest['source_readonly_unchanged']})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
