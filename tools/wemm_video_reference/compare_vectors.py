#!/usr/bin/env python3
"""Independent external vector check for T42 WeMM video evidence (numpy only)."""
import argparse, json, sys
from pathlib import Path
import numpy as np


def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--responses", required=True)
    ap.add_argument("--reference-dir", required=True)
    ap.add_argument("--report", default="")
    args = ap.parse_args()
    responses = json.loads(Path(args.responses).read_text())
    manifest = json.loads((Path(args.reference_dir) / "manifest.json").read_text())
    rows, ok = [], True
    for c in manifest["cases"]:
        cid = c["id"]
        saved = responses["cold"]["cases"][cid]
        ref = np.load(Path(args.reference_dir) / c["vector_file"])
        final_path = ref["final"].astype(np.float64)
        final_multi = ref["multiframe_final"].astype(np.float64)
        local, data_uri = saved["local_response"], saved["data_uri_response"]
        d = json.loads(local)
        v = np.asarray(d["data"][0]["embedding"], dtype=np.float64)
        cos_path = cosine(v, final_path)
        cos_multi = cosine(v, final_multi)
        norm = float(np.linalg.norm(v))
        finite = bool(np.isfinite(v).all())
        max_abs_path = float(np.max(np.abs(v - final_path)))
        max_abs_multi = float(np.max(np.abs(v - final_multi)))
        same = local == data_uri
        usage_ok = (d.get("usage", {}).get("prompt_tokens") == c["token_count"]
                    and d["usage"].get("total_tokens") == c["token_count"]
                    and c["multiframe"]["token_count"] == c["token_count"])
        # Final embeddings pass through the ANE FP16 text trunk (effective
        # profile ane-fp16+cpu-fp32), so the service-level bound is >= 0.999
        # vs official PyTorch FP32; the CPU FP32 vision compute segment itself
        # is checked at >= 0.99999 / token >= 0.9999 in wemm_video_blackbox_tests.
        passed = bool(finite and len(v) == 1024 and cos_path >= 0.999 and cos_multi >= 0.999
                      and abs(norm - 1.0) <= 0.005 and same and usage_ok)
        ok = ok and passed
        row = {"case": cid, "mode": c["mode"], "video": c["video"],
               "source_frames": c["source_frames"], "source_fps": c["source_fps"],
               "frame_indices": c["frame_indices"], "sampled_frames": c["sampled_frames"],
               "video_grid_thw": c["video_grid_thw"], "patches": c["patches"],
               "video_tokens": c["video_tokens"], "expected_tokens": c["token_count"],
               "multiframe_frames": c["multiframe"]["frames"],
               "multiframe_token_count": c["multiframe"]["token_count"],
               "multiframe_final_cosine_vs_path": c["multiframe"]["final_cosine_vs_path"],
               "usage": d.get("usage"), "dimensions": len(v), "finite": finite, "l2_norm": norm,
               "cosine_vs_official_path_fp32": cos_path, "cosine_vs_official_multiframe_fp32": cos_multi,
               "max_abs_vs_official_path": max_abs_path, "max_abs_vs_official_multiframe": max_abs_multi,
               "path_and_data_uri_byte_identical": same, "threshold": 0.999, "passed": passed}
        rows.append(row)
        print(f"{cid}: tokens={d['usage']['prompt_tokens']} grid={c['video_grid_thw']} "
              f"frames={c['sampled_frames']} video_tokens={c['video_tokens']} dim={len(v)} "
              f"finite={finite} norm={norm:.8f} cos_path={cos_path:.9f} cos_multi={cos_multi:.9f} "
              f"max_abs={max_abs_path:.6f} path==data:{same} {'PASS' if passed else 'FAIL'}")
    if args.report:
        Path(args.report).write_text(json.dumps({"ok": ok, "cases": rows}, indent=2) + "\n")
    print("ALL_PASSED=" + str(ok))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
