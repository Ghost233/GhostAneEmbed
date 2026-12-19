#!/usr/bin/env python3
"""Generate official FP32 PyTorch shared-media reference vectors for T38.

The engine runtime is native C++/Objective-C++ with zero Python dependency.
This external acceptance script runs google/embeddinggemma-2 FP32 on CPU via
the official AutoProcessor + AutoModel path with several modalities in one
embedding sample (image + audio + video + text, audio-in-video), verifies that
the official processor expands every placeholder into paired markers plus
soft tokens, and records deterministic 768-d vectors with MRL leading-d
renormalized references (128/256/512/768).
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
IDEAL = {"bos": 2, "eos": 1, "image": 258880, "audio": 258881, "video": 258884,
         "boi": 255999, "eoi": 258882, "boa": 256000, "eoa": 258883}

# Long-text mixed case: 170 repetitions of six single-token color words; the
# canonical image+audio prompt routes to winp1536_b512 (1,304 evaluated rows).
LONG_TEXT = " ".join(["red green blue yellow black white"] * 170)

# input: text + optional image/audio/video fixture names + use_audio_in_video.
CASES = [
    {"id": "image-audio-text-full", "text": "describe both one two three four",
     "image": "vision_gradient_96x96.png", "audio": "tone440_0.8s.wav"},
    {"id": "image-audio-text-truncated-3", "text": "describe both one",
     "image": "vision_gradient_96x96.png", "audio": "tone440_0.8s.wav"},
    {"id": "image-audio-text-truncated-2", "text": "describe both one two",
     "image": "vision_gradient_96x96.png", "audio": "tone440_0.8s.wav"},
    {"id": "image-audio-protected-only", "text": None,
     "image": "vision_gradient_96x96.png", "audio": "tone440_0.8s.wav"},
    {"id": "image-audio-video-text", "text": "describe both",
     "image": "vision_gradient_96x96.png", "audio": "tone440_0.8s.wav",
     "video": "video_motion_tone_audio_2s.mov"},
    {"id": "image-audio-video-explicit-order", "text": "before <|video|> middle <|audio|> after <|image|>",
     "image": "vision_gradient_96x96.png", "audio": "tone440_0.8s.wav",
     "video": "video_motion_tone_audio_2s.mov"},
    {"id": "audio-video-text", "text": "moving bars with a steady tone",
     "audio": "tone1k_1.6s.wav", "video": "video_motion_tone_audio_2s.mov"},
    {"id": "use-audio-in-video-text", "text": "watch and listen",
     "video": "video_motion_tone_audio_2s.mov", "use_audio_in_video": True},
    {"id": "audio-only-tone440", "text": None, "audio": "tone440_0.8s.wav"},
    {"id": "image-audio-long-text", "text": LONG_TEXT,
     "image": "vision_gradient_96x96.png", "audio": "tone440_0.8s.wav"},
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_sources(processor_dir: Path, model_dir: Path) -> dict:
    source = {}
    for name, (expected_size, expected_sha) in EXPECTED_FILES.items():
        # Processor configs may live in a symlink overlay; weights in model_dir.
        path = processor_dir / name
        if not path.is_file():
            path = model_dir / name
        if not path.is_file():
            raise SystemExit(f"missing official input file: {path}")
        actual_size = path.stat().st_size
        actual_sha = sha256_file(path)
        if actual_size != expected_size or actual_sha != expected_sha:
            raise SystemExit(f"input hash/size mismatch for {name}: size={actual_size} sha256={actual_sha}")
        source[name] = {"size": actual_size, "sha256": actual_sha}
    return source


def prompt_for(text, image, audio, video, use_audio_in_video):
    if use_audio_in_video:
        if audio is not None:
            raise SystemExit("use_audio_in_video cannot be combined with a separate audio input")
    placeholders = []
    if image is not None:
        placeholders.append("<|image|>")
    if audio is not None:
        placeholders.append("<|audio|>")
    if video is not None:
        placeholders.append("<|video|>")
    if use_audio_in_video:
        # Canonical T38 order: the video's own <|video|> block is immediately
        # followed by the <|audio|> block of its audio track.
        placeholders.append("<|audio|>")
    if not text:
        return " ".join(placeholders)
    explicit = any(marker in text for marker in ("<|image|>", "<|audio|>", "<|video|>"))
    if explicit:
        return text
    return text + " " + " ".join(placeholders)


def decode_video(path: Path):
    import av
    import numpy as np
    container = av.open(str(path))
    try:
        stream = container.streams.video[0]
        total_num_frames = stream.frames
        video_fps = float(stream.average_rate)
        duration = total_num_frames / video_fps if video_fps else 0
        frames = []
        for frame in container.decode(video=0):
            frames.append(frame.to_ndarray(format="rgb24"))
        if len(frames) != total_num_frames:
            raise SystemExit(f"decoded frame count {len(frames)} != stream.frames {total_num_frames} for {path}")
        video = np.stack(frames)
        metadata = {
            "total_num_frames": int(total_num_frames), "fps": float(video_fps), "duration": float(duration),
            "frames_indices": list(range(total_num_frames)), "height": int(stream.height), "width": int(stream.width),
        }
        return video, metadata
    finally:
        container.close()


def decode_video_audio(path: Path):
    import av
    import numpy as np
    container = av.open(str(path))
    try:
        if not container.streams.audio:
            raise SystemExit(f"video fixture has no audio stream: {path}")
        stream = container.streams.audio[0]
        chunks = []
        for frame in container.decode(audio=0):
            arr = frame.to_ndarray()
            if arr.ndim > 1:
                arr = arr.reshape(-1)
            chunks.append(arr)
        raw = np.concatenate(chunks)
        if stream.codec_context.name == "pcm_s16le":
            wave = raw.astype(np.float32) / 32768.0
        else:
            wave = raw.astype(np.float32)
        return wave
    finally:
        container.close()


def token_geometry(input_ids, image_soft, audio_soft, video_frames, video_soft_per_frame):
    counts = {token: input_ids.count(value) for token, value in IDEAL.items()}
    expected_image = image_soft if image_soft is not None else 0
    expected_audio = audio_soft if audio_soft is not None else 0
    expected_video = (video_frames * video_soft_per_frame
                      if video_frames is not None and video_soft_per_frame is not None else 0)
    expected_boi = (1 if image_soft is not None else 0) + (video_frames if video_frames is not None else 0)
    expected_boa = 1 if audio_soft is not None else 0
    if (counts["image"] != expected_image or counts["audio"] != expected_audio or
            counts["video"] != expected_video or counts["boi"] != expected_boi or
            counts["eoi"] != expected_boi or counts["boa"] != expected_boa or
            counts["eoa"] != expected_boa or counts["bos"] != 1 or counts["eos"] != 1):
        raise SystemExit(f"expanded marker/soft-token pairing mismatch: {counts} vs image_soft={expected_image} "
                         f"audio_soft={expected_audio} video_soft={expected_video} boi/eoi={expected_boi} boa/eoa={expected_boa}")
    # Official input_ids already contain the expanded rows: total rows equal
    # bos + eos + ordinary text tokens + all paired media blocks.
    total = len(input_ids)
    markers_and_media = expected_image + expected_audio + expected_video + expected_boi * 2 + expected_boa * 2
    ordinary = total - markers_and_media
    if ordinary < 2 or total <= 2:
        raise SystemExit(f"row accounting mismatch: total={total} ordinary_with_bos_eos={ordinary}")
    return total, counts, 2


def main() -> int:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, help="Read-only official google/embeddinggemma-2 weights dir")
    parser.add_argument("--processor-dir", required=True, help="Read-only dir with official processor/preprocessor config JSONs")
    parser.add_argument("--images-dir", default=str(here.parent / "gemma_vision_reference" / "images"))
    parser.add_argument("--audio-dir", default=str(here.parent / "gemma_audio_reference" / "audio"))
    parser.add_argument("--videos-dir", default=str(here / "videos"))
    parser.add_argument("--out-dir", default=str(here / "references" / "google-embeddinggemma-2"))
    args = parser.parse_args()
    model_dir = Path(args.model_dir).resolve()
    processor_dir = Path(args.processor_dir).resolve()
    images_dir = Path(args.images_dir).resolve()
    audio_dir = Path(args.audio_dir).resolve()
    videos_dir = Path(args.videos_dir).resolve()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    source = verify_sources(processor_dir, model_dir)

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    import av
    import numpy as np
    import soundfile as sf
    import torch
    import transformers
    from PIL import Image
    from transformers import AutoModel, AutoProcessor
    from transformers.video_utils import VideoMetadata

    torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
    processor = AutoProcessor.from_pretrained(str(processor_dir), local_files_only=True)
    if type(processor).__name__ != "EmbeddingGemma2Processor":
        raise SystemExit(f"unexpected processor: {type(processor).__name__}")
    model = AutoModel.from_pretrained(str(model_dir), dtype=torch.float32, local_files_only=True)
    model.eval()
    vp = processor.video_processor

    image_cache = {}
    audio_cache = {}
    video_cache = {}
    audio_in_video_cache = {}
    cases = []
    timings = {}
    for spec in CASES:
        case_id = spec["id"]
        text = spec.get("text")
        image_rel = spec.get("image")
        audio_rel = spec.get("audio")
        video_rel = spec.get("video")
        use_audio_in_video = bool(spec.get("use_audio_in_video", False))
        prompt = prompt_for(text, image_rel, audio_rel, video_rel, use_audio_in_video)
        kwargs = {"text": prompt, "return_tensors": "pt"}
        record = {"id": case_id, "text": text, "prompt": prompt,
                  "image_file": image_rel, "audio_file": audio_rel, "video_file": video_rel,
                  "use_audio_in_video": use_audio_in_video}
        image_soft = None
        audio_soft = None
        video_frames = None
        video_soft_per_frame = None
        if image_rel is not None:
            if image_rel not in image_cache:
                image_cache[image_rel] = Image.open(images_dir / image_rel).convert("RGB")
            kwargs["images"] = [image_cache[image_rel]]
            record["image_sha256"] = sha256_file(images_dir / image_rel)
        if audio_rel is not None:
            if audio_rel not in audio_cache:
                wave, sr = sf.read(str(audio_dir / audio_rel), dtype="float32")
                if sr != 16000 or wave.ndim != 1:
                    raise SystemExit(f"audio fixture must be mono 16 kHz: {audio_rel}")
                audio_cache[audio_rel] = wave
            kwargs["audio"] = audio_cache[audio_rel]
            kwargs["sampling_rate"] = 16000
            record["audio_sha256"] = sha256_file(audio_dir / audio_rel)
            record["audio_samples"] = int(len(audio_cache[audio_rel]))
        if video_rel is not None:
            if video_rel not in video_cache:
                video_cache[video_rel] = decode_video(videos_dir / video_rel)
            video_array, metadata_dict = video_cache[video_rel]
            metadata = VideoMetadata(**metadata_dict)
            indices = vp.sample_frames(metadata=metadata, fps=vp.fps, max_frames=vp.max_frames,
                                       overflow_strategy=vp.overflow_strategy)
            kwargs["videos"] = video_array
            kwargs["video_metadata"] = [metadata]
            record["video_sha256"] = sha256_file(videos_dir / video_rel)
            record["frame_indices"] = indices.tolist()
            record["sampled_frames"] = len(indices)
        if use_audio_in_video:
            if video_rel not in audio_in_video_cache:
                audio_in_video_cache[video_rel] = decode_video_audio(videos_dir / video_rel)
            kwargs["audio"] = audio_in_video_cache[video_rel]
            kwargs["sampling_rate"] = 16000
            record["audio_from_video_samples"] = int(len(audio_in_video_cache[video_rel]))
        inputs = processor(**kwargs)
        input_ids = inputs["input_ids"][0].tolist()
        if "image_position_ids" in inputs:
            image_positions = inputs["image_position_ids"][0] if inputs["image_position_ids"].ndim == 3 else inputs["image_position_ids"].reshape(-1, 3)
            valid = image_positions[(image_positions != -1).all(dim=-1)]
            image_soft = int(len(valid) // 9)
        if "video_position_ids" in inputs:
            positions = inputs["video_position_ids"]
            video_frames = int(inputs["num_frames_per_video"][0].item())
            per_frame_valid = int((positions[0] != -1).all(dim=-1).sum().item())
            video_soft_per_frame = per_frame_valid // 9
            if video_frames != record["sampled_frames"]:
                raise SystemExit(f"processor sampled {video_frames} frames != {record['sampled_frames']} for {case_id}")
        if "input_features_mask" in inputs and kwargs.get("audio") is not None:
            mask = inputs["input_features_mask"]
            audio_soft = 0
            for index in range(mask.shape[0]):
                m = mask[index]
                for _ in range(2):
                    t_out = (len(m) + 2 - 3) // 2 + 1
                    m = m[::2][:t_out]
                audio_soft += int(m.sum().item())
        total_rows, counts, bos_eos = token_geometry(input_ids, image_soft, audio_soft, video_frames,
                                                     video_soft_per_frame)
        expected_input_ids = inputs["input_ids"][0].tolist()
        record.update({
            "input_ids": input_ids,
            "token_ids": input_ids,
            "token_count": total_rows,
            "sequence_rows_before_model": total_rows,
            "placeholder_counts": counts,
            "image_soft_tokens": image_soft,
            "audio_soft_tokens": audio_soft,
            "video_frames": video_frames,
            "video_soft_tokens_per_frame": video_soft_per_frame,
        })
        started = time.perf_counter()
        with torch.no_grad():
            output = model(**inputs)
            hidden = output.last_hidden_state.float()
            mask = inputs["attention_mask"][0].bool()
            if int(mask.sum().item()) != len(expected_input_ids):
                raise SystemExit(f"attention mask mismatch for {case_id}")
            pooled = hidden[0][mask].mean(dim=0)
            mrl = {}
            for dim in DIMENSIONS:
                leading = pooled[:dim]
                norm = torch.linalg.vector_norm(leading)
                vector = (leading / norm).tolist()
                if len(vector) != dim or not all(isinstance(v, float) and math.isfinite(v) and abs(v) < 1e6 for v in vector):
                    raise SystemExit(f"invalid MRL reference embedding for {case_id} dim={dim}")
                mrl[str(dim)] = vector
        timings[case_id] = round((time.perf_counter() - started) * 1000.0, 2)
        record["mrl_embeddings"] = mrl
        cases.append(record)
        print(f"{case_id}: rows={total_rows} image_soft={image_soft} audio_soft={audio_soft} video_frames={video_frames} "
              f"video_soft/frame={video_soft_per_frame} ref_ms={timings[case_id]}")

    reference = {
        "format": "gemma-shared-media-reference/1",
        "model": {"id": EXPECTED_MODEL_ID, "revision": EXPECTED_REVISION, "license": "Apache-2.0"},
        "input_hashes": source,
        "reference": {
            "profile": "official-pytorch-fp32-cpu",
            "precision": "FP32 compute over the official BF16 checkpoint weights",
            "torch": torch.__version__, "transformers": transformers.__version__, "av": av.__version__, "device": "cpu",
            "sequence": "official EmbeddingGemma2Processor expands <|image|> to <|image> + image soft tokens + <image|>, <|audio|> to <|audio> + valid audio soft tokens + <audio|>, and <|video|> to per-frame [<|image> + video soft tokens + <image|>] in one shared BOS..EOS context with text tokens",
            "audio_in_video": "use_audio_in_video=true decodes the audio track of the same video fixture (PyAV -> mono 16 kHz float32) and pairs <|video|> with <|audio|>; official processor receives videos and the extracted waveform together",
            "pooling": "mean over all real evaluated rows (text, special markers and media soft tokens) of last_hidden_state",
            "mrl_rule": "keep the leading d dimensions of the projected pooled vector, then L2-normalize again",
            "normalization": "L2", "dimensions": DIMENSIONS, "cosine_min": 0.999,
        },
        "cases": cases,
    }
    output_path = out_dir / "shared_media_cases.json"
    output_path.write_text(json.dumps(reference, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "format": "gemma-shared-media-reference-manifest/1",
        "generator": "tools/gemma_shared_media_reference/generate_reference.py",
        "model": reference["model"], "input_hashes": source, "reference": reference["reference"],
        "dimensions": DIMENSIONS,
        "cases": [{k: c[k] for k in ("id", "text", "prompt", "image_file", "audio_file", "video_file",
                                      "use_audio_in_video", "token_count", "placeholder_counts",
                                      "image_soft_tokens", "audio_soft_tokens", "video_frames",
                                      "video_soft_tokens_per_frame", "frame_indices", "sampled_frames",
                                      "image_sha256", "audio_sha256", "video_sha256") if k in c}
                  for c in cases],
        "cases_json": {"sha256": sha256_file(output_path), "size": output_path.stat().st_size},
        "timings_ms": timings,
        "host": {"platform": platform.platform(), "machine": platform.machine(), "python": platform.python_version()},
    }
    manifest_path = out_dir / "shared_media_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {output_path} ({len(cases)} cases, sha256 {manifest['cases_json']['sha256']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
