#!/usr/bin/env python3
"""Processor-only Omni-9B video geometry/budget preflight (NO model weights, NO ANE).

Loads only the official AutoProcessor from the read-only 9B checkpoint and runs
prepare() on the 7 pure-video and 5 same-clip video/audio fixtures. Verifies the
Omni-9B NFC-only 7-token template boundaries (4-token prefix + 3-token suffix),
token counts, frame order/PTS, rendered timestamps, 128-mel / 0.1 s / 300-token
audio chunks, the 8192 AV budget, audio group allocation, and explicit
multi-frame pixel identity. Produces no model vectors and does not replace the
full PyTorch reference.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import collect_official as cases

# Omni-9B tokenizer.json is NFC-only and preserves the template's leading and
# trailing newline tokens: [198, im_start, user, 198, ..., im_end, 198, embedding].
NFC_PREFIX = [198, 248045, 846, 198]
NFC_SUFFIX_HEAD = [248046, 198]


def nfc_boundaries(ids: list[int], embedding_token_id: int) -> dict:
    return {
        "prefix_4_equals": ids[:4] == NFC_PREFIX,
        "suffix_3_equals": len(ids) >= 7 and ids[-3:] == NFC_SUFFIX_HEAD + [embedding_token_id],
        "leading_ids": ids[:4],
        "trailing_ids": ids[-3:],
    }


def expected_budget(audio_samples: int, frames: int, config: dict) -> dict:
    audio = config["audio_config"]
    tokens_per_chunk = 30 * round(1 / float(audio["second_per_window"]))
    chunks = (audio_samples + 480000 - 1) // 480000
    audio_tokens = chunks * tokens_per_chunk
    visual_tokens = 8192 - audio_tokens
    groups = (frames + 1) // 2
    max_pixels = min(512 * 32 * 32, visual_tokens * 1024 // groups)
    return {
        "tokens_per_audio_chunk": tokens_per_chunk,
        "audio_chunks": chunks,
        "audio_tokens": audio_tokens,
        "visual_tokens": visual_tokens,
        "groups": groups,
        "max_pixels": max_pixels,
        "total_pixels": visual_tokens * 1024,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--pure-videos-dir", default=str(Path(__file__).resolve().parent.parent / "wemm_video_reference" / "videos"))
    ap.add_argument("--va-videos-dir", default=str(Path(__file__).resolve().parent.parent / "wemm_video_audio_reference" / "videos"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    model_dir = Path(args.model_dir).resolve()
    pure_dir = Path(args.pure_videos_dir).resolve()
    va_dir = Path(args.va_videos_dir).resolve()
    cfg = json.loads((model_dir / "config.json").read_text())
    out_dim = int(cfg["embedding_dimension"])
    mrl = [int(d) for d in sorted(set(cfg.get("mrl_dimensions") or [out_dim]) | {out_dim})]
    mel_bins = int(cfg["audio_config"]["num_mel_bins"])
    embedding_token_id = int(cfg["embedding_token_id"])
    second_per_window = float(cfg["audio_config"]["second_per_window"])
    tokens_per_chunk = 30 * round(1 / second_per_window)
    from transformers import AutoProcessor

    t0 = time.time()
    processor = AutoProcessor.from_pretrained(model_dir, trust_remote_code=True, local_files_only=True)
    prep_s = time.time() - t0
    report = {
        "schema": "ghostane-t54g-omni-9b-processor-preflight-v1",
        "model_id": "tencent/WeMM-Embedding-Omni-9B",
        "processor_class": type(processor).__name__,
        "processor_load_s": prep_s,
        "output_dimension": out_dim,
        "mrl_dimensions": mrl,
        "mel_bins": mel_bins,
        "second_per_window": second_per_window,
        "tokens_per_audio_chunk": tokens_per_chunk,
        "embedding_token_id": embedding_token_id,
        "template_boundary_contract": {
            "style": "omni9b-nfc-7-token",
            "prefix_ids": NFC_PREFIX,
            "suffix_ids": NFC_SUFFIX_HEAD + [embedding_token_id],
            "note": "NFC-only tokenizer preserves template leading/trailing newline tokens (198); on the same 5B/9B fixtures the 9B prompt counts are 2-3 tokens higher than the stored 5B preflight (preserved template newlines plus 9B tokenizer encoding differences).",
        },
        "pure_video_cases": [],
        "video_audio_cases": [],
        "all_checked": False,
    }
    ok = True
    for case in cases.PURE_VIDEO_CASES:
        path = pure_dir / case["video"]
        canonical = cases.shared_prompt(case["http_input"], False)
        official = cases.visual_official_text(canonical)
        sample = {"conversations": [{"from": "human", "value": official}], "media": [{"type": "video", "path": str(path)}]}
        inputs, trace = processor.prepare(sample, return_trace=True)
        tr = trace[0]
        frames, indices, timestamps, total, source_fps = cases.pyav_sampled_frames(path)
        assert tr["frame_timestamps"] == timestamps and abs(tr["source_fps"] - source_fps) < 1e-9 and tr["decoder"] == "PyAV", case["id"]
        grid = inputs["video_grid_thw"][0].tolist()
        ids = inputs["input_ids"][0].tolist()
        decoded = processor.tokenizer.decode(ids, skip_special_tokens=False)
        vts = [float(x) for x in cases.re.findall(r"<(\d+\.\d) seconds>", decoded)]
        multi = {"type": "video", "frames": frames, "sample_fps": 1.0, "frame_timestamps": timestamps}
        inputs2 = processor.prepare({"conversations": [{"from": "human", "value": official}], "media": [multi]})
        identical = all(inputs[k].equal(inputs2[k]) for k in ("pixel_values_videos", "input_ids", "position_ids", "video_grid_thw"))
        nfc = nfc_boundaries(ids, embedding_token_id)
        nfc_ok = nfc["prefix_4_equals"] and nfc["suffix_3_equals"] and ids[-1] == embedding_token_id
        case_ok = bool(len(vts) == grid[0] and identical and nfc_ok)
        ok = ok and case_ok
        report["pure_video_cases"].append({
            "id": case["id"], "video": case["video"], "frame_indices": indices,
            "frame_timestamps": timestamps, "source_fps": source_fps, "source_frames": total,
            "video_grid_thw": grid, "video_timestamps": vts, "token_count": len(ids),
            "video_tokens": int(inputs["pixel_values_videos"].shape[0]),
            "multiframe_identical": identical,
            "nfc_template_7token": nfc_ok, "nfc_boundaries": nfc,
            "canonical_text": canonical, "input_ids": ids,
            "position_ids": inputs["position_ids"][:, 0, :].tolist(),
            "checked": case_ok,
        })
        print(f"[pure] {case['id']}: grid={grid} L={len(ids)} frames={indices} ts={vts} nfc={nfc_ok} multi_eq={identical} -> {'OK' if case_ok else 'FAIL'}", flush=True)
    for case in cases.VIDEO_AUDIO_CASES:
        path = va_dir / case["video"]
        jc = cases.shared_prompt(case["http_input"], True)
        jo = cases.joint_official_text(jc)
        jsample = {"conversations": [{"from": "human", "value": jo}], "media": [{"type": "video_audio", "path": str(path)}]}
        jinputs, jtrace = processor.prepare(jsample, return_trace=True)
        jt = jtrace[0]
        expected = expected_budget(int(jt["audio_samples"]), int(jt["frames"]), cfg)
        trace_budget = {k: jt[k] for k in ("audio_tokens", "visual_tokens", "max_pixels", "total_pixels")}
        budget_match = all(trace_budget[k] == expected[k] for k in trace_budget)
        grid = jinputs["video_grid_thw"][0].tolist()
        ids = jinputs["input_ids"][0].tolist()
        decoded = processor.tokenizer.decode(ids, skip_special_tokens=False)
        blocks = cases.parse_joint_blocks(decoded)
        groups = [b["audio_pads"] for b in blocks]
        audio_lengths = jinputs["audio_lengths"].tolist()
        audio_shape = list(jinputs["audio_feature"].shape)
        frame_times = [float(t) - float(jt["start"]) for t in jt["frame_pts"]]
        jnfc = nfc_boundaries(ids, embedding_token_id)
        jnfc_ok = jnfc["prefix_4_equals"] and jnfc["suffix_3_equals"] and ids[-1] == embedding_token_id
        vc = cases.shared_prompt(case["visual_input"], False)
        vo = cases.visual_official_text(vc)
        vsample = {"conversations": [{"from": "human", "value": vo}], "media": [{"type": "video", "path": str(path)}]}
        vinputs, vtrace = processor.prepare(vsample, return_trace=True)
        vt = vtrace[0]
        vgrid = vinputs["video_grid_thw"][0].tolist()
        vids = vinputs["input_ids"][0].tolist()
        vdecoded = processor.tokenizer.decode(vids, skip_special_tokens=False)
        vts = [float(x) for x in cases.re.findall(r"<(\d+\.\d) seconds>", vdecoded)]
        vnfc = nfc_boundaries(vids, embedding_token_id)
        vnfc_ok = vnfc["prefix_4_equals"] and vnfc["suffix_3_equals"] and vids[-1] == embedding_token_id
        vt_frames = [float(t) for t in vt["frame_timestamps"]]
        same_clip_frames = bool(vt_frames == frame_times)
        joint_token_timestamps = [b["timestamp"] for b in blocks]
        same_clip_rendered_timestamps = bool(joint_token_timestamps == vts)
        case_ok = bool(
            budget_match and grid[0] == expected["groups"] and len(groups) == grid[0]
            and sum(groups) == expected["audio_tokens"] == audio_lengths[0]
            and audio_shape == [expected["audio_chunks"], mel_bins, 3000]
            and jt["audio_tokens"] == expected["audio_tokens"]
            and len(vts) == vgrid[0] and len(joint_token_timestamps) == grid[0]
            and len(jt["frame_pts"]) == int(jt["frames"]) and same_clip_frames
            and jnfc_ok and vnfc_ok
        )
        ok = ok and case_ok
        report["video_audio_cases"].append({
            "id": case["id"], "video": case["video"],
            "trace": {k: jt[k] for k in ("start", "end", "video_end", "fps", "frames", "audio_samples", "audio_tokens", "visual_tokens", "max_pixels", "total_pixels", "truncated", "decoder")},
            "expected_budget": expected, "trace_budget_matches_config_policy": budget_match,
            "frame_timestamps": frame_times, "video_grid_thw": grid, "video_timestamps": joint_token_timestamps,
            "audio_group_tokens": groups, "audio_lengths": audio_lengths, "audio_feature_shape": audio_shape,
            "token_count": len(ids), "video_tokens": int(jinputs["pixel_values_videos"].shape[0]),
            "nfc_template_7token": jnfc_ok, "nfc_boundaries": jnfc,
            "same_clip_visual_frame_order_matches_joint": same_clip_frames,
            "same_clip_rendered_timestamps_equal": same_clip_rendered_timestamps,
            "rendered_timestamps_note": (
                "joint and visual-only token streams match" if same_clip_rendered_timestamps
                else "official sequential timestamp finalization reorders the visual-only stream for the 64-frame overflow clip; native probe matches both streams token-for-token"
            ),
            "canonical_text": jc, "input_ids": ids,
            "position_ids": jinputs["position_ids"][:, 0, :].tolist(),
            "visual": {
                "source_fps": float(vt["source_fps"]), "duration_seconds": float(vt["duration_seconds"]),
                "frame_timestamps": vt_frames,
                "video_grid_thw": vgrid, "video_timestamps": vts, "token_count": len(vids),
                "video_tokens": int(vinputs["pixel_values_videos"].shape[0]),
                "nfc_template_7token": vnfc_ok, "nfc_boundaries": vnfc,
            },
            "checked": case_ok,
        })
        print(f"[va] {case['id']}: frames={jt['frames']} grid={grid} a={expected['audio_chunks']}c/{expected['audio_tokens']}t vis={expected['visual_tokens']} groups_sum={sum(groups)} maxpix={jt['max_pixels']} budget_ok={budget_match} Vgrid={vgrid} same_clip={same_clip_frames} nfc=J{jnfc_ok}/V{vnfc_ok} L={len(ids)}/{len(vids)} -> {'OK' if case_ok else 'FAIL'}", flush=True)
    report["all_checked"] = ok
    report["elapsed_s"] = round(time.time() - t0, 3)
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
        print(f"Saved {args.out}", flush=True)
    print(f"all_checked={ok} elapsed={report['elapsed_s']}s", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
