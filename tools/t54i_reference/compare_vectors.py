#!/usr/bin/env python3
"""Independent external numpy-only check for T54i WeMM-Embedding-4B evidence."""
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
    ref_dir = Path(args.reference_dir)
    manifest = json.loads((ref_dir / "manifest.json").read_text())
    out_dim = int(manifest["output_dimension"])
    mrl_dims = [int(d) for d in manifest["mrl_dims"]]
    rows, img_rows, ok = [], [], True
    for c in manifest["cases"]:
        cid = c["id"]
        saved = responses["cold"]["cases"][cid]
        ref = np.load(ref_dir / c["vector_file"])
        final = ref["final"].astype(np.float64)
        final_fp32 = ref["final_fp32"].astype(np.float64)
        local, data_uri = saved["local_response"], saved["data_uri_response"]
        d = json.loads(local)
        v = np.asarray(d["data"][0]["embedding"], dtype=np.float64)
        cos_final = cosine(v, final)
        cos_fp32 = cosine(v, final_fp32)
        norm = float(np.linalg.norm(v))
        finite = bool(np.isfinite(v).all())
        max_abs = float(np.max(np.abs(v - final)))
        same = local == data_uri
        usage = d.get("usage", {})
        usage_ok = (usage.get("prompt_tokens") == c["token_count"]
                    and usage.get("total_tokens") == c["token_count"]
                    and c["video_tokens"] == c["video_grid_thw"][0] * c["video_grid_thw"][1] * c["video_grid_thw"][2] // 4)
        passed = bool(finite and len(v) == out_dim and cos_final >= 0.999
                      and abs(norm - 1.0) <= 0.005 and same and usage_ok)
        ok = ok and passed
        rows.append({"case": cid, "mode": c["mode"], "video": c["video"],
                     "source_total_frames": c["source_total_frames"], "source_fps": c["source_fps"],
                     "frame_indices": c["frame_indices"], "sampled_frames": c["frame_count"],
                     "video_grid_thw": c["video_grid_thw"], "patches": c["patches"],
                     "video_tokens": c["video_tokens"], "expected_tokens": c["token_count"],
                     "decoded_timestamps": c["decoded_timestamps"], "usage": usage,
                     "dimensions": len(v), "finite": finite, "l2_norm": norm,
                     "cosine_vs_official_final_bf16_prefix": cos_final,
                     "cosine_vs_official_final_fp32": cos_fp32,
                     "max_abs_vs_official_final": max_abs,
                     "path_and_data_uri_byte_identical": same, "threshold": 0.999, "passed": passed})
        print(f"{cid}: tokens={usage.get('prompt_tokens')} grid={c['video_grid_thw']} "
              f"frames={c['frame_count']} video_tokens={c['video_tokens']} dim={len(v)} "
              f"finite={finite} norm={norm:.8f} cos_final={cos_final:.9f} cos_fp32={cos_fp32:.9f} "
              f"max_abs={max_abs:.6f} path==data:{same} {'PASS' if passed else 'FAIL'}")
    for c in manifest.get("image_cases", []):
        cid = c["id"]
        saved = responses["cold"]["image_cases"][cid]
        ref = np.load(ref_dir / c["vector_file"])
        final = ref["final"].astype(np.float64)
        final_fp32 = ref["final_fp32"].astype(np.float64)
        local, data_uri = saved["local_response"], saved["data_uri_response"]
        d = json.loads(local)
        v = np.asarray(d["data"][0]["embedding"], dtype=np.float64)
        cos_final = cosine(v, final); cos_fp32 = cosine(v, final_fp32)
        norm = float(np.linalg.norm(v)); finite = bool(np.isfinite(v).all())
        max_abs = float(np.max(np.abs(v - final))); same = local == data_uri
        usage = d.get("usage", {})
        usage_ok = usage.get("prompt_tokens") == c["token_count"] and usage.get("total_tokens") == c["token_count"]
        passed = bool(finite and len(v) == out_dim and cos_final >= 0.999
                      and abs(norm - 1.0) <= 0.005 and same and usage_ok)
        ok = ok and passed
        img_rows.append({"case": cid, "mode": c["mode"], "image": c["image"],
                         "image_grid_thw": c["image_grid_thw"], "expected_tokens": c["token_count"],
                         "usage": usage, "dimensions": len(v), "finite": finite, "l2_norm": norm,
                         "cosine_vs_official_final_bf16_prefix": cos_final,
                         "cosine_vs_official_final_fp32": cos_fp32,
                         "max_abs_vs_official_final": max_abs,
                         "path_and_data_uri_byte_identical": same, "threshold": 0.999, "passed": passed})
        print(f"{cid}: tokens={usage.get('prompt_tokens')} grid={c['image_grid_thw']} dim={len(v)} "
              f"finite={finite} norm={norm:.8f} cos_final={cos_final:.9f} cos_fp32={cos_fp32:.9f} "
              f"path==data:{same} {'PASS' if passed else 'FAIL'}")
    mrl_rows, mrl_ok = [], True
    first = manifest["cases"][0]
    ref = np.load(ref_dir / first["vector_file"])
    saved_dims = {int(s["dimensions"]): s for s in responses["cold"].get("mrl", [])}
    for dim in mrl_dims:
        saved = saved_dims.get(dim)
        if saved is None:
            mrl_ok = False; continue
        d = json.loads(saved["response"])
        v = np.asarray(d["data"][0]["embedding"], dtype=np.float64)
        ref_d = ref[f"mrl_{dim}"].astype(np.float64)
        cos_d = cosine(v, ref_d); norm = float(np.linalg.norm(v))
        passed = bool(len(v) == dim and np.isfinite(v).all() and cos_d >= 0.999 and abs(norm - 1.0) <= 0.005
                      and d["usage"]["prompt_tokens"] == first["token_count"])
        mrl_ok = mrl_ok and passed
        mrl_rows.append({"case": first["id"], "dimensions": dim, "response_dimensions": len(v),
                         "cosine_vs_official_mrl_vector": cos_d, "l2_norm": norm,
                         "usage": d["usage"], "threshold": 0.999, "passed": passed})
        print(f"MRL {first['id']} d={dim}: dim={len(v)} norm={norm:.8f} cos={cos_d:.9f} {'PASS' if passed else 'FAIL'}")
    warm = responses.get("warm", {})
    warm_same = ("first_response" in warm and warm.get("first_request") is not None
                 and bool(responses["cold"]["cases"])
                 and warm["first_response"] == next(iter(responses["cold"]["cases"].values()))["local_response"])
    ok = ok and mrl_ok and (warm_same if warm else True)
    result = {"ok": bool(ok), "dimensions": out_dim, "mrl_dims": mrl_dims,
              "cases": rows, "image_cases": img_rows, "mrl": mrl_rows,
              "warm_first_response_byte_identical_to_cold": warm_same if warm else None}
    if args.report:
        Path(args.report).write_text(json.dumps(result, indent=2) + "\n")
    print("ALL_PASSED=" + str(bool(ok)))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
