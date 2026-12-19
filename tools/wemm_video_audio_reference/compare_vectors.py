#!/usr/bin/env python3
"""Independent external vector check for T43a joint video-audio evidence (numpy only)."""
import argparse, json, sys
from pathlib import Path
import numpy as np


def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def embedding(body):
    d = json.loads(body)
    return d, np.asarray(d["data"][0]["embedding"], dtype=np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--responses", required=True)
    ap.add_argument("--reference-dir", required=True)
    ap.add_argument("--report", default="")
    ap.add_argument("--collected-report", default="")
    args = ap.parse_args()
    responses = json.loads(Path(args.responses).read_text())
    manifest = json.loads((Path(args.reference_dir) / "manifest.json").read_text())
    collected = json.loads(Path(args.collected_report).read_text()) if args.collected_report else None
    rows, ok = [], True
    for c in manifest["cases"]:
        cid = c["id"]
        saved = responses["cold"]["cases"][cid]
        ref = np.load(Path(args.reference_dir) / c["vector_file"])
        ref_joint = ref["final"].astype(np.float64)
        ref_visual = ref["visual_final"].astype(np.float64)
        local_body = saved["local_response"]
        data_body = saved["data_uri_response"]
        visual_body = saved["visual_response"]
        d, v = embedding(local_body)
        vd, vv = embedding(visual_body)
        cos_joint = cosine(v, ref_joint)
        cos_visual = cosine(vv, ref_visual)
        joint_vs_visual = cosine(v, vv)
        norm = float(np.linalg.norm(v)); vnorm = float(np.linalg.norm(vv))
        finite = bool(np.isfinite(v).all()); vfinite = bool(np.isfinite(vv).all())
        max_abs_joint = float(np.max(np.abs(v - ref_joint)))
        max_abs_visual = float(np.max(np.abs(vv - ref_visual)))
        same = local_body == data_body
        usage_ok = (d.get("usage", {}).get("prompt_tokens") == c["token_count"] and
                    d["usage"].get("total_tokens") == c["token_count"])
        visual_usage_ok = (vd.get("usage", {}).get("prompt_tokens") == c["visual"]["token_count"] and
                           vd["usage"].get("total_tokens") == c["visual"]["token_count"])
        # ANE FP16 text trunk service-level bound is >= 0.999 against official
        # PyTorch FP32; CPU FP32 tower compute segments are checked separately.
        passed = bool(finite and vfinite and len(v) == 1024 and len(vv) == 1024 and
                      cos_joint >= 0.999 and cos_visual >= 0.999 and
                      abs(norm - 1.0) <= 0.005 and abs(vnorm - 1.0) <= 0.005 and
                      same and usage_ok and visual_usage_ok and joint_vs_visual < 0.95 and
                      local_body != visual_body)
        ok = ok and passed
        row = {"case": cid, "mode": c["mode"], "video": c["video"],
               "sampled_frames": c["sampled_frames"], "video_grid_thw": c["video_grid_thw"],
               "patches": c["patches"], "video_tokens": c["video_tokens"],
               "audio_tokens": c["audio_tokens"], "audio_group_tokens": c["audio_group_tokens"],
               "expected_tokens": c["token_count"], "visual_expected_tokens": c["visual"]["token_count"],
               "usage": d.get("usage"), "visual_usage": vd.get("usage"), "dimensions": len(v),
               "finite": finite, "visual_finite": vfinite,
               "l2_norm": norm, "visual_l2_norm": vnorm,
               "cosine_vs_official_joint_fp32": cos_joint,
               "cosine_vs_official_visual_fp32": cos_visual,
               "joint_vs_visual_cosine": joint_vs_visual,
               "max_abs_vs_official_joint": max_abs_joint,
               "max_abs_vs_official_visual": max_abs_visual,
               "path_and_data_uri_byte_identical": same,
               "joint_and_visual_response_distinct": local_body != visual_body,
               "threshold": 0.999, "passed": passed}
        rows.append(row)
        print("%s: joint_tokens=%s joint_cos=%.9f visual_tokens=%s visual_cos=%.9f joint_vs_visual=%.6f "
              "norm=%.8f path==data:%s %s" % (cid, d["usage"]["prompt_tokens"], cos_joint,
              vd["usage"]["prompt_tokens"], cos_visual, joint_vs_visual, norm, same, "PASS" if passed else "FAIL"))
    warm_ok = False
    if responses.get("warm") and "first_response" in responses["warm"]:
        first_case = manifest["cases"][0]
        warm_ok = responses["warm"]["first_response"] == responses["cold"]["cases"][first_case["id"]]["local_response"]
        ok = ok and warm_ok
        print("warm first joint response byte-identical to cold: %s" % warm_ok)
    collected_summary = None
    if collected is not None:
        collected_summary = {
            "mrl_passed": bool(collected.get("mrl", {}).get("passed")),
            "rejections_passed": bool(all(r.get("passed") for r in collected.get("rejections", []))),
            "recovery_passed": bool(collected.get("recovery", {}).get("passed")),
            "false_visual_passed": bool(collected.get("use_audio_in_video_false_visual_only", {}).get("passed")),
            "mixed_batch_passed": bool(collected.get("mixed_batch_joint", {}).get("passed")),
            "cold_exit_code": collected.get("cold_start", {}).get("exit_code"),
            "warm_exit_code": collected.get("warm_start", {}).get("exit_code"),
            "warm_cache_hit": collected.get("warm_start", {}).get("cache_hit_field"),
        }
        cok = (collected_summary["mrl_passed"] and collected_summary["rejections_passed"] and
               collected_summary["recovery_passed"] and collected_summary["false_visual_passed"] and
               collected_summary["mixed_batch_passed"] and collected_summary["cold_exit_code"] == 0 and
               collected_summary["warm_exit_code"] == 0 and collected_summary["warm_cache_hit"])
        ok = ok and cok
        print("collected summary checks: %s (cold_exit=%s warm_exit=%s warm_cache_hit=%s)" %
              (cok, collected_summary["cold_exit_code"], collected_summary["warm_exit_code"], collected_summary["warm_cache_hit"]))
    if args.report:
        Path(args.report).write_text(json.dumps({"ok": ok, "cases": rows, "warm_first_byte_identical": warm_ok,
                                                 "collected_summary": collected_summary}, indent=2) + "\n")
    print("ALL_PASSED=" + str(ok))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
