#!/usr/bin/env python3
"""External official-runtime helpers shared only by T54i reference tooling."""
from __future__ import annotations
import hashlib, io, zipfile
from pathlib import Path
import numpy as np


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot_dir(root: Path) -> list[dict]:
    entries = []
    for p in sorted(root.iterdir()):
        if p.is_file():
            st = p.stat()
            entries.append({"name": p.name, "bytes": int(st.st_size), "mtime_ns": int(st.st_mtime_ns)})
    return entries


def write_npz(path: Path, arrays: dict, compressed: bool = False) -> None:
    compression = zipfile.ZIP_DEFLATED if compressed else zipfile.ZIP_STORED
    with zipfile.ZipFile(path, "w", compression=compression) as z:
        for name, arr in arrays.items():
            arr = np.ascontiguousarray(arr)
            buf = io.BytesIO()
            np.save(buf, arr, allow_pickle=False)
            z.writestr(name + ".npy", buf.getvalue())


def install_external_pyav_backend():
    """Register an independent PyAV RGB reader in qwen_vl_utils (mirrors torchvision reader)."""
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
        video = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).contiguous()
        nframes = vp.smart_nframes(ele, total_frames=total, video_fps=fps)
        idx = torch.linspace(0, total - 1, nframes).round().long()
        sample_fps = nframes / max(total, 1e-6) * fps
        metadata = dict(fps=fps, frames_indices=idx, total_num_frames=total, video_backend="pyav-external")
        return video[idx], metadata, sample_fps

    vp.VIDEO_READER_BACKENDS["pyav_external"] = pyav_read_video
    vp.FORCE_QWENVL_VIDEO_READER = "pyav_external"
    return vp


def pyav_metadata(path: Path) -> dict:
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


def video_rules_record(processor) -> dict:
    vp = processor.video_processor
    return {
        "sample_fps": 2.0, "min_frames": 4, "max_frames": 768, "frame_factor": 2,
        "model_seq_len": 128000, "image_patch_size": 16, "resize_factor": 32,
        "video_min_token_num": 128, "video_max_token_num": 768,
        "frame_min_pixels": 128 * 32 * 32, "frame_max_pixels": 768 * 32 * 32,
        "total_pixels": 128000 * 32 * 32 * 0.9, "max_pixels_floor": int(128 * 32 * 32 * 1.05),
        "frame_resample": "torchvision.transforms.functional.resize BICUBIC antialias=True (Keys a=-0.5, float32 accumulation, uint8 round-to-even)",
        "processor_stage": {"factor": int(vp.patch_size) * int(vp.merge_size),
                            "min_pixels": int(vp.size.shortest_edge),
                            "max_pixels": int(vp.size.longest_edge),
                            "resample": int(vp.resample),
                            "patch_size": int(vp.patch_size), "merge_size": int(vp.merge_size),
                            "temporal_patch_size": int(vp.temporal_patch_size)},
        "processor_config_declared_sampling_not_used_by_process_vision_info": {
            "fps": getattr(vp, "fps", None), "min_frames": getattr(vp, "min_frames", None),
            "max_frames": getattr(vp, "max_frames", None),
            "note": "process_vision_info returns do_sample_frames=False after qwen_vl_utils fetch_video sampled with fps=2/min_frames=4/max_frames=768"},
        "temporal_patch_size": 2, "spatial_merge_size": 2, "patch_size": 16,
        "normalization": "(v-127.5)/127.5",
        "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5], "rescale_factor": 1.0 / 255.0,
        "timestamp_policy": "source frame index/source fps; temporal pair average formatted <.1f seconds>",
        "prompt_template": "Qwen3VLProcessor stock video template with outer vision_start/vision_end, one timestamped block per temporal pair and in-place timestamp tokenization",
        "pooling_normalization": "bf16_prefix",
    }


def extract_decoded_timestamps(decoded: str) -> list[float]:
    import re
    return [float(x) for x in re.findall(r"<(\d+\.\d) seconds>", decoded)]
