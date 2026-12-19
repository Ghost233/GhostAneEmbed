#!/usr/bin/env python3
"""Shared read-only media inputs for T54j WeMM-Embedding-9B external acceptance."""
from __future__ import annotations

MODEL_ID = "tencent/WeMM-Embedding-9B"
ENGINE_MODEL_ID = "wemm-embedding-9b"
OUTPUT_DIM = 4096
MRL_DIMS = [64, 128, 256, 512, 1024, 2048, 4096]
VIDEO_MARK = "<" + chr(0x7c) + "video" + chr(0x7c) + ">"

# Video fixtures are the checked-in read-only synthetic clips from T54h.
# Each has a unique moving frame marker so order changes are observable.
VIDEO_CASES = [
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

# Existing T50 image-text inputs reused read-only on 9B: image-only, flat
# image+text, ordered array image-then-text, explicit middle placeholder.
IMAGE_CASES = [
    {"id": "image-square-only", "image": "square_gradient_96x96.png",
     "http_input": {"image": "square_gradient_96x96.png"}, "mode": "image-only"},
    {"id": "image-wide-text-appended", "image": "wide_landscape_640x240.png",
     "http_input": {"image": "wide_landscape_640x240.png",
                    "text": "a wide mountain lake at sunrise with warm orange sky"},
     "mode": "joint-text-then-image", "mrl": True},
    {"id": "image-portrait-array-first", "image": "portrait_shapes_180x480.png",
     "http_input": [{"image": "portrait_shapes_180x480.png"},
                    {"text": "a tall portrait of geometric shapes"}],
     "mode": "joint-image-then-text"},
    {"id": "image-asymmetric-explicit-middle", "image": "asymmetric_333x197.png",
     "http_input": {"text": "left side <" + chr(0x7c) + "image" + chr(0x7c) + "> right side",
                    "image": "asymmetric_333x197.png"},
     "mode": "joint-explicit-middle"},
]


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


def build_messages_for_image(http_input):
    content = []
    if isinstance(http_input, list):
        for part in http_input:
            if "image" in part:
                content.append({"type": "image", "image": part["image"]})
            if "text" in part:
                content.append({"type": "text", "text": part["text"]})
        return [{"role": "user", "content": content}]
    text = http_input.get("text", "")
    image_mark = "<" + chr(0x7c) + "image" + chr(0x7c) + ">"
    if image_mark in text:
        before, after = text.split(image_mark, 1)
        if before.strip():
            content.append({"type": "text", "text": before.strip()})
        content.append({"type": "image", "image": http_input["image"]})
        if after.strip():
            content.append({"type": "text", "text": after.strip()})
    else:
        if text.strip():
            content.append({"type": "text", "text": text.strip()})
        content.append({"type": "image", "image": http_input["image"]})
    return [{"role": "user", "content": content}]
