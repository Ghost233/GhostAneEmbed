#!/usr/bin/env python3
"""Independent official PyTorch CPU FP32 media reference for T54j WeMM-Embedding-9B.

External acceptance tooling only; the native engine never imports or launches
Python. Runs in the external reference venv against the read-only official
9B checkpoint. Covers 8 video cases + 1 sampling-only 768-frame cap case +
4 existing T50 image-text cases so model identity, ordered multimodal prompt
tokens, 4096-d/MRL vectors and vision tower outputs are all this model own.
"""
from __future__ import annotations
import argparse, hashlib, json, os, platform, resource, sys, time
from pathlib import Path
import numpy as np

from cases import (IMAGE_CASES, MODEL_ID, MRL_DIMS, SAMPLING_CASES, VIDEO_CASES,
                   build_messages_for_image, canonical_video_prompt)
from official_helpers import (extract_decoded_timestamps, install_external_pyav_backend,
                             pyav_metadata, sha256_file, snapshot_dir, video_rules_record, write_npz)


def bf16_prefix_pool(hidden_np: np.ndarray, output_dim: int, dim: int) -> np.ndarray:
    import torch
    import torch.nn.functional as F
    x = torch.as_tensor(hidden_np, dtype=torch.float32)[:output_dim].to(torch.bfloat16)[:dim]
    return F.normalize(x, p=2, dim=-1).float().numpy().astype(np.float32)


def fp32_prefix_pool(hidden_np: np.ndarray, dim: int) -> np.ndarray:
    x = hidden_np[:dim].astype(np.float64)
    n = np.linalg.norm(x)
    return (x / (n if n > 1e-12 else 1e-12)).astype(np.float32)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--videos-dir", default=str(Path(__file__).resolve().parents[1] / "t54h_reference" / "videos"))
    ap.add_argument("--images-dir", default=str(Path(__file__).resolve().parents[1] / "t50_reference" / "images"))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--case", action="append", default=[])
    args = ap.parse_args()
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "0")
    import torch, transformers, torchvision, av
    from PIL import Image
    from transformers import AutoModel, AutoProcessor
    model_dir = Path(args.model_dir).resolve()
    videos_dir = Path(args.videos_dir).resolve()
    images_dir = Path(args.images_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    before = snapshot_dir(model_dir)
    t0 = time.time()
    processor = AutoProcessor.from_pretrained(str(model_dir), trust_remote_code=True, local_files_only=True)
    model = AutoModel.from_pretrained(str(model_dir), trust_remote_code=True, local_files_only=True,
                                     dtype=torch.float32, attn_implementation="sdpa").eval()
    model = model.float()
    load_s = time.time() - t0
    vp = install_external_pyav_backend()
    output_dim = int(model.config.text_config.hidden_size)
    assert output_dim == 4096, f"unexpected 9B output_dim {output_dim}"
    mrl_dims = sorted({int(x) for x in model.config.matryoshka_dimensions})
    assert mrl_dims == MRL_DIMS, f"unexpected 9B MRL dims {mrl_dims}"
    vision = model.config.vision_config
    assert (int(vision.depth), int(vision.hidden_size), int(vision.num_heads),
            int(vision.intermediate_size), int(vision.out_hidden_size)) == (27, 1152, 16, 4304, 4096), \
        "unexpected 9B vision geometry"
    manifest_path = out_dir / "manifest.json"
    manifest = {}
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            manifest = {}
    manifest.update({
        "schema": "ghostane-t54j-wemm-9b-media-reference-v1",
        "tool": "tools/t54j_reference/generate_reference.py",
        "model_id": MODEL_ID, "engine_model_id": "wemm-embedding-9b",
        "model_dir": str(model_dir), "output_dimension": output_dim,
        "mrl_dims": mrl_dims, "max_tokens": 32768,
        "reference_device": "cpu", "reference_dtype": "float32",
        "torch": torch.__version__, "transformers": transformers.__version__,
        "torchvision": torchvision.__version__, "av": av.__version__,
        "qwen_vl_utils_version": "0.0.14",
        "python": platform.python_version(), "platform": platform.platform(),
        "processor_class": type(processor).__name__,
        "video_processor_class": type(processor.video_processor).__name__,
        "decode_backend": "external pyav-external RGB reader in qwen_vl_utils (torchvision.io.read_video unavailable in venv); official smart_nframes/torch.linspace/torchvision antialias bicubic resize and Qwen3VLProcessor unchanged",
        "video_rules": video_rules_record(processor),
        "load_s": round(load_s, 3),
        "source_files": {p.name: {"bytes": p.stat().st_size, "sha256": sha256_file(p)}
                         for p in sorted(model_dir.iterdir()) if p.is_file()},
        "source_readonly_unchanged": before == snapshot_dir(model_dir),
    })
    manifest.setdefault("cases", [])
    manifest.setdefault("sampling_only_cases", [])
    manifest.setdefault("image_cases", [])
    sel = set(args.case)

    def replace_case(bucket, entry):
        manifest[bucket] = [c for c in manifest[bucket] if c["id"] != entry["id"]] + [entry]

    def save_manifest():
        manifest["source_readonly_unchanged"] = before == snapshot_dir(model_dir)
        manifest["peak_rss_bytes"] = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    for case in VIDEO_CASES:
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
        grid = [int(x) for x in inputs["video_grid_thw"][0].tolist()]
        input_ids = [int(x) for x in inputs["input_ids"][0].tolist()]
        position_ids, _ = model.model.get_rope_index(
            inputs["input_ids"], inputs["mm_token_type_ids"],
            video_grid_thw=inputs["video_grid_thw"], attention_mask=inputs["attention_mask"])
        positions_np = position_ids[:, 0, :].detach().cpu().numpy().astype(np.int64)
        decoded = processor.tokenizer.decode(input_ids, skip_special_tokens=False)
        decoded_timestamps = extract_decoded_timestamps(decoded)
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
        assert "video_embeds" in captured, f"{case['id']}: merger hook did not capture video_embeds"
        video_embeds = captured["video_embeds"].astype(np.float32)
        pixel_values = inputs["pixel_values_videos"].detach().float().cpu().numpy().astype(np.float32)
        video_tokens = int(video_embeds.shape[0])
        assert video_tokens == grid[0] * grid[1] * grid[2] // 4, (grid, video_tokens)
        assert pixel_values.shape == (grid[0] * grid[1] * grid[2], 1536), pixel_values.shape
        assert positions_np.shape == (3, len(input_ids)), positions_np.shape
        assert video_embeds.shape == (video_tokens, output_dim), video_embeds.shape
        final = bf16_prefix_pool(hidden, output_dim, output_dim)
        arrays = {
            "final": final, "final_fp32": fp32_prefix_pool(hidden, output_dim),
            "last_hidden": hidden.astype(np.float32),
            "input_ids": np.asarray(input_ids, dtype=np.int64),
            "position_ids": positions_np,
        }
        if case.get("mrl"):
            for d in mrl_dims:
                arrays[f"mrl_{d}"] = bf16_prefix_pool(hidden, output_dim, d)
                arrays[f"mrl_fp32_{d}"] = fp32_prefix_pool(hidden, d)
        npz_path = out_dir / f"{case['id']}.npz"
        write_npz(npz_path, arrays, compressed=True)
        tower_file = None
        if case.get("tower_ref"):
            tower_file = f"{case['id']}.tower.npz"
            write_npz(out_dir / tower_file, {
                "pixel_values_videos": pixel_values, "video_embeds": video_embeds,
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
            "decoded_media_metadata": meta, "raw_chat_template": raw_template,
            "fetched_video_tensor_shape": fetched_shape,
            "source_fps": fps, "source_total_frames": total_frames,
            "frame_indices": frames_indices, "frame_count": len(frames_indices),
            "token_timestamps": timestamps, "decoded_timestamps": decoded_timestamps,
            "video_grid_thw": grid,
            "resized_height": grid[1] * 16, "resized_width": grid[2] * 16,
            "patches": grid[0] * grid[1] * grid[2],
            "video_tokens": video_tokens, "token_count": len(input_ids),
            "input_ids": input_ids, "position_ids": positions_np.tolist(),
            "mrl_dims": mrl_dims if case.get("mrl") else [output_dim],
            "vector_file": npz_path.name, "vector_sha256": sha256_file(npz_path),
            "tower_file": tower_file,
            "final_norm": norm, "finite": finite,
            "video_embeds_sha256": hashlib.sha256(video_embeds.tobytes()).hexdigest(),
            "pixel_values_sha256": hashlib.sha256(pixel_values.tobytes()).hexdigest(),
            "reference_forward_s": round(fwd_s, 3),
        }
        replace_case("cases", entry)
        save_manifest()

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
        save_manifest()

    for case in IMAGE_CASES:
        if sel and case["id"] not in sel:
            continue
        image_path = images_dir / case["image"]
        pil_img = Image.open(image_path).convert("RGB")
        messages = build_messages_for_image(case["http_input"])
        rendered = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        inputs = processor(text=rendered, images=[pil_img], return_tensors="pt")
        input_ids = [int(x) for x in inputs["input_ids"][0].tolist()]
        if not input_ids or input_ids[-1] != 248077:
            raise RuntimeError(f"{case['id']}: official processor did not append <embedding> id 248077")
        grid = [int(x) for x in inputs["image_grid_thw"][0].tolist()]
        with torch.inference_mode():
            model.model.rope_deltas = None
            fwd_start = time.perf_counter()
            out = model.model(**inputs, use_cache=False)
            fwd_s = time.perf_counter() - fwd_start
        hidden = out.last_hidden_state[0, -1].detach().float().cpu().numpy()
        finite = bool(np.isfinite(hidden).all())
        final = bf16_prefix_pool(hidden, output_dim, output_dim)
        arrays = {
            "final": final, "final_fp32": fp32_prefix_pool(hidden, output_dim),
            "last_hidden": hidden.astype(np.float32),
            "input_ids": np.asarray(input_ids, dtype=np.int64),
        }
        for d in mrl_dims:
            arrays[f"mrl_{d}"] = bf16_prefix_pool(hidden, output_dim, d)
            arrays[f"mrl_fp32_{d}"] = fp32_prefix_pool(hidden, d)
        npz_path = out_dir / f"{case['id']}.npz"
        write_npz(npz_path, arrays, compressed=True)
        norm = float(np.linalg.norm(final.astype(np.float64)))
        print(f"{case['id']}: L={len(input_ids)} grid={grid} fwd={fwd_s:.2f}s norm={norm:.6f} finite={finite}", flush=True)
        entry = {
            "id": case["id"], "image": case["image"], "image_sha256": sha256_file(image_path),
            "mode": case["mode"], "http_input": case["http_input"],
            "rendered_template": rendered, "token_count": len(input_ids), "input_ids": input_ids,
            "image_grid_thw": grid, "pixel_values_shape": list(inputs["pixel_values"].shape),
            "mrl_dims": mrl_dims,
            "vector_file": npz_path.name, "vector_sha256": sha256_file(npz_path),
            "final_norm": norm, "finite": finite, "reference_forward_s": round(fwd_s, 3),
        }
        replace_case("image_cases", entry)
        save_manifest()

    save_manifest()
    print(f"wrote {manifest_path} unchanged={manifest['source_readonly_unchanged']} "
          f"peak_rss_bytes={manifest['peak_rss_bytes']}", flush=True)
    return 0 if manifest["source_readonly_unchanged"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
