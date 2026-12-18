#!/usr/bin/env python3
"""Generate official FP32 PyTorch video reference vectors for T37.

The engine runtime has no Python dependency. This script belongs to the
external acceptance environment: it verifies the read-only official inputs,
decodes the committed local video fixtures with PyAV (the decoder used by
transformers' read_video_pyav), drives the official EmbeddingGemma2Processor
and AutoModel in FP32 on CPU, and saves deterministic reference vectors for
video-only, video+text and explicit-placeholder requests.
"""

import argparse
import hashlib
import json
import math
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
VIDEO_PLACEHOLDER = "<|video|>"
VIDEO_TOKEN_ID = 258884
BOI_TOKEN_ID = 255999
EOI_TOKEN_ID = 258882
MODEL_RULES = {
    "fps": 1,
    "max_frames": 32,
    "max_soft_tokens": 140,
    "overflow_strategy": "uniform",
    "add_timestamps": False,
    "patch_size": 16,
    "pooling_kernel_size": 3,
}

# (case id, video file relative to videos dir, text or None)
CASES = [
    ("video-short-only", "video_motion_short_160x96.mov", None),
    ("video-bucket1024-8f", "video_motion_8f_64x64.mp4", None),
    ("video-bucket1280-10f", "video_motion_10f_64x64.mp4", None),
    ("video-window1536-11f", "video_motion_11f_64x64.mp4", None),
    ("video-window2048-15f", "video_motion_15f_64x64.mp4", None),
    ("video-short-text-appended", "video_motion_short_160x96.mov", "a moving color test pattern"),
    ("video-medium-text-explicit", "video_motion_medium_320x180.mp4",
     "before <|video|> after, bright colors and moving geometric shapes sweep across the screen while the camera "
     "remains completely still and the background changes smoothly from left to right every second"),
    ("video-long-uniform-overflow", "video_motion_long_64x64.mp4", None),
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
        return VIDEO_PLACEHOLDER
    if VIDEO_PLACEHOLDER in text:
        if text.count(VIDEO_PLACEHOLDER) != 1:
            raise SystemExit(f"unsupported multi-video prompt: {text!r}")
        return text
    return text + " " + VIDEO_PLACEHOLDER


def expected_indices(total_frames: int, fps: float, duration: float) -> list:
    """Independent copy of EmbeddingGemma2VideoProcessor.sample_frames defaults."""
    step = fps / MODEL_RULES["fps"]
    num_sampled = max(1, int(duration * MODEL_RULES["fps"]))
    indices = [min(total_frames - 1, int(i * step)) for i in range(num_sampled)]
    if len(indices) > MODEL_RULES["max_frames"]:
        count = MODEL_RULES["max_frames"]
        indices = [indices[(i * (len(indices) - 1)) // (count - 1)] for i in range(count)]
    return indices


def decode_video(path: Path):
    """Same metadata and RGB conversion as transformers read_video_pyav."""
    import av
    import numpy as np

    container = av.open(str(path))
    try:
        stream = container.streams.video[0]
        total_num_frames = stream.frames
        video_fps = float(stream.average_rate)
        duration = total_num_frames / video_fps if video_fps else 0
        if total_num_frames <= 0 or video_fps <= 0 or duration <= 0:
            raise SystemExit(f"video fixture has unusable stream metadata: {path}")
        frames = []
        for frame in container.decode(video=0):
            frames.append(frame.to_ndarray(format="rgb24"))
        if len(frames) != total_num_frames:
            raise SystemExit(f"decoded frame count {len(frames)} != stream.frames {total_num_frames} for {path}")
        video = np.stack(frames)
        metadata = {
            "total_num_frames": int(total_num_frames),
            "fps": float(video_fps),
            "duration": float(duration),
            "frames_indices": list(range(total_num_frames)),
            "height": int(stream.height),
            "width": int(stream.width),
        }
        return video, metadata
    finally:
        container.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True,
                        help="Read-only official google/embeddinggemma-2 directory with processor configs")
    parser.add_argument("--videos-dir", default=str(Path(__file__).resolve().parent / "videos"))
    parser.add_argument("--out-dir", default=str(Path(__file__).resolve().parent / "references" / "google-embeddinggemma-2"))
    args = parser.parse_args()
    model_dir = Path(args.model_dir).resolve()
    videos_dir = Path(args.videos_dir).resolve()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    source = verify_sources(model_dir)

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    import av
    import torch
    import transformers
    from transformers import AutoModel, AutoProcessor
    from transformers.video_utils import VideoMetadata

    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    if config.get("model_type") != "embedding_gemma2" or config.get("architectures") != ["EmbeddingGemma2Model"]:
        raise SystemExit(f"unexpected official config: {config.get('model_type')} {config.get('architectures')}")
    if config.get("video_token_id") != VIDEO_TOKEN_ID or config.get("vision_config") is None:
        raise SystemExit("official config has unexpected video_token_id or missing vision_config")

    torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
    processor = AutoProcessor.from_pretrained(str(model_dir), local_files_only=True)
    if type(processor).__name__ != "EmbeddingGemma2Processor":
        raise SystemExit(f"unexpected processor: {type(processor).__name__}")
    vp = processor.video_processor
    actual_rules = {key: getattr(vp, key) for key in MODEL_RULES}
    if actual_rules != MODEL_RULES:
        raise SystemExit(f"official video_processor rules changed: {actual_rules}")
    model = AutoModel.from_pretrained(str(model_dir), dtype=torch.float32, local_files_only=True)
    model.eval()

    video_cache = {}
    cases = []
    timings = {}
    for case_id, video_rel, text in CASES:
        video_path = videos_dir / video_rel
        if not video_path.is_file():
            raise SystemExit(f"missing video fixture: {video_path}")
        if video_rel not in video_cache:
            video_cache[video_rel] = decode_video(video_path)
        video_array, metadata_dict = video_cache[video_rel]
        metadata = VideoMetadata(**metadata_dict)
        indices = vp.sample_frames(metadata=metadata, fps=MODEL_RULES["fps"],
                                   max_frames=MODEL_RULES["max_frames"],
                                   overflow_strategy=MODEL_RULES["overflow_strategy"])
        independent = expected_indices(metadata_dict["total_num_frames"], metadata_dict["fps"],
                                       metadata_dict["duration"])
        if indices.tolist() != independent:
            raise SystemExit(f"sample indices mismatch for {case_id}: official {indices.tolist()} vs {independent}")
        prompt = prompt_for(text)
        inputs = processor(text=prompt, videos=video_array, video_metadata=[metadata], return_tensors="pt")
        token_ids = inputs["input_ids"][0].tolist()
        positions = inputs["video_position_ids"]
        frame_count = int(inputs["num_frames_per_video"][0].item())
        if frame_count != len(indices):
            raise SystemExit(f"processor sampled {frame_count} frames, expected {len(indices)} for {case_id}")
        per_frame_valid = int((positions[0] != -1).all(dim=-1).sum().item())
        if per_frame_valid % 9 != 0 or positions.shape[0] != frame_count:
            raise SystemExit(f"unexpected video position grid for {case_id}")
        soft_per_frame = per_frame_valid // 9
        valid_positions = positions[0][(positions[0] != -1).all(dim=-1)]
        cols = int(valid_positions[:, 0].max().item()) + 1
        rows = int(valid_positions[:, 1].max().item()) + 1
        if cols * rows != per_frame_valid:
            raise SystemExit(f"unexpected patch grid for {case_id}: {cols}x{rows} != {per_frame_valid}")
        expected_tokens = 2 + len(indices) * (1 + soft_per_frame + 1)
        if prompt == VIDEO_PLACEHOLDER:
            if len(token_ids) != expected_tokens:
                raise SystemExit(f"video-only token count mismatch for {case_id}")
        counts = {VIDEO_TOKEN_ID: token_ids.count(VIDEO_TOKEN_ID), BOI_TOKEN_ID: token_ids.count(BOI_TOKEN_ID),
                  EOI_TOKEN_ID: token_ids.count(EOI_TOKEN_ID)}
        if counts != {VIDEO_TOKEN_ID: len(indices) * soft_per_frame, BOI_TOKEN_ID: len(indices),
                      EOI_TOKEN_ID: len(indices)}:
            raise SystemExit(f"unexpected video placeholder token counts for {case_id}: {counts}")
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
                if len(vector) != dim or not all(isinstance(v, float) and math.isfinite(v) for v in vector):
                    raise SystemExit(f"invalid MRL reference embedding for {case_id} dim={dim}")
                mrl[str(dim)] = vector
        timings[case_id] = round((time.perf_counter() - started) * 1000.0, 2)
        cases.append({
            "id": case_id,
            "video_file": video_rel,
            "video_sha256": sha256_file(video_path),
            "text": text,
            "prompt": prompt,
            "frame_indices": indices.tolist(),
            "sampled_frames": len(indices),
            "soft_tokens_per_frame": soft_per_frame,
            "valid_patches_per_frame": per_frame_valid,
            "patch_grid": {"cols": cols, "rows": rows},
            "token_ids": token_ids,
            "token_count": len(token_ids),
            "mrl_embeddings": mrl,
        })

    reference = {
        "format": "gemma-video-reference/1",
        "model": {"id": EXPECTED_MODEL_ID, "revision": EXPECTED_REVISION, "license": "Apache-2.0"},
        "input_hashes": source,
        "reference": {
            "profile": "official-pytorch-fp32-cpu",
            "precision": "FP32 compute over the official BF16 checkpoint weights",
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "av": av.__version__,
            "device": "cpu",
            "video_decoding": "PyAV container.decode -> frame.to_ndarray(format='rgb24'), matching transformers read_video_pyav; metadata total_num_frames=stream.frames, fps=float(stream.average_rate), duration=total_num_frames/fps",
            "video_processor": MODEL_RULES,
            "frame_sampling": "if fps and duration: step=source_fps/target_fps; num=max(1,int(duration*target_fps)); indices[i]=min(total-1,int(i*step)); if len>max_frames: linspace(0,len-1,max_frames,dtype=int)",
            "frame_preprocessing": "Gemma4/EmbeddingGemma2 video processor: RGB, aspect-preserving bicubic resize to multiples of 48 px within 9*140 patches, /255, 16x16 patches padded to 1260",
            "sequence": "BOS + text tokens with <|video|> expanded as per-frame [<|image> + n*<|video|> + <image|>] + remaining text + EOS; n = valid_patches/9 per frame (<=140), independent of text",
            "pooling": "mean over all real evaluated rows (text, special and video soft tokens) of last_hidden_state",
            "mrl_rule": "keep the leading d dimensions of the projected pooled vector, then L2-normalize again",
            "normalization": "L2",
            "dimensions": DIMENSIONS,
            "cosine_min": 0.999,
        },
        "cases": cases,
    }
    output_path = out_dir / "video_cases.json"
    output_path.write_text(json.dumps(reference, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "format": "gemma-video-reference-manifest/1",
        "generator": "tools/gemma_video_reference/generate_reference.py",
        "model": reference["model"],
        "input_hashes": source,
        "reference": reference["reference"],
        "dimensions": DIMENSIONS,
        "cases": [{
            "id": c["id"], "video_file": c["video_file"], "video_sha256": c["video_sha256"],
            "frame_indices": c["frame_indices"], "sampled_frames": c["sampled_frames"],
            "soft_tokens_per_frame": c["soft_tokens_per_frame"], "patch_grid": c["patch_grid"],
            "token_count": c["token_count"],
        } for c in cases],
        "cases_json": {"sha256": sha256_file(output_path), "size": output_path.stat().st_size},
        "timings_ms": timings,
        "host": {"platform": platform.platform(), "machine": platform.machine(), "python": platform.python_version()},
    }
    manifest_path = out_dir / "video_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {output_path} ({len(cases)} cases, sha256 {manifest['cases_json']['sha256']})")
    for c, vid in zip(cases, manifest["cases"]):
        print(f"  {c['id']}: frames={c['sampled_frames']} indices={c['frame_indices']} soft/frame={c['soft_tokens_per_frame']} tokens={c['token_count']} ref_ms={timings[c['id']]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
