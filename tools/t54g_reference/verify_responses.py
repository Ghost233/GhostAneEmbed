#!/usr/bin/env python3
"""Independent numpy-only verifier for T54g Omni-9B video/video-audio responses.

Reads saved raw HTTP response bodies (responses.json), the independent external
PyTorch CPU FP32 reference directory (manifest.json + .npz), and recomputes:
  * finite values, dimension and L2 norm for every vector
  * cosine against official joint / visual-only / MRL references
  * prompt token usage against official token counts
  * path vs data-URI and use_audio_in_video=false vs omitted vector identity
  * AV budget sums (audio tokens + visual budget == 8192)
  * single-vector output (exactly one data item per request)
Writes compare JSON and exits non-zero if any strict threshold check fails.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

MIN_COSINE = 0.999
MAX_NORM_ERR = 0.005


def vec(body):
    return np.asarray(body["data"][0]["embedding"], dtype=np.float64)


def check(a, ref, expected_dim):
    a = np.asarray(a, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    is_finite = bool(np.isfinite(a).all())
    dim_ok = a.shape == (expected_dim,) and ref.shape == (expected_dim,)
    norm = float(np.linalg.norm(a)) if is_finite else float("nan")
    norm_err = abs(norm - 1.0) if is_finite else float("nan")
    if dim_ok and is_finite and norm > 0 and float(np.linalg.norm(ref)) > 0:
        cos = float(np.dot(a, ref) / (np.linalg.norm(a) * np.linalg.norm(ref)))
        max_abs = float(np.max(np.abs(a - ref)))
    else:
        cos = 0.0
        max_abs = float("inf")
    ok = bool(is_finite and dim_ok and norm_err <= MAX_NORM_ERR and cos >= MIN_COSINE)
    return {
        "ok": ok,
        "finite": is_finite,
        "dim": int(a.shape[0]) if a.ndim == 1 else -1,
        "norm": norm,
        "norm_err": norm_err,
        "cosine": cos,
        "max_abs": max_abs,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--responses", required=True)
    ap.add_argument("--reference-dir", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--pcm-reference-dir", default=None)
    args = ap.parse_args()

    responses = json.loads(Path(args.responses).read_text())
    ref_dir = Path(args.reference_dir)
    manifest = json.loads((ref_dir / "manifest.json").read_text())
    out_dim = int(manifest["output_dimension"])

    report = {
        "schema": "ghostane-t54g-omni-9b-video-independent-compare-v1",
        "responses": str(args.responses),
        "reference_dir": str(ref_dir),
        "model_id": manifest.get("model_id"),
        "tokens_per_audio_chunk": manifest.get("tokens_per_audio_chunk"),
        "threshold_cosine": MIN_COSINE,
        "threshold_norm_err": MAX_NORM_ERR,
        "pure": [],
        "va": [],
        "mrl": [],
        "batch": None,
        "pcm_control": None,
        "all_passed": False,
    }

    for case in manifest["pure_video_cases"]:
        npz = np.load(ref_dir / case["vector_file"])
        entry = responses["pure"][case["id"]]
        bp, bu = entry["body_path"], entry["body_uri"]
        vp, vu = vec(bp), vec(bu)
        m = check(vp, npz["final"], out_dim)
        mm = check(vp, npz["final_multi"], out_dim)
        tok_ok = bp.get("usage", {}).get("prompt_tokens") == case["token_count"]
        uri_vec_eq = bool(np.array_equal(vp, vu) and bp.get("usage") == bu.get("usage"))
        single_vector = len(bp.get("data", [])) == 1 and len(bu.get("data", [])) == 1
        ok = bool(m["ok"] and mm["cosine"] >= MIN_COSINE and tok_ok and uri_vec_eq and single_vector)
        report["pure"].append({
            "id": case["id"], "check": m, "cosine_vs_multiframe": mm["cosine"],
            "tokens": bp.get("usage", {}).get("prompt_tokens"), "expected_tokens": case["token_count"],
            "path_uri_vector_identical": uri_vec_eq, "single_vector": single_vector, "passed": ok,
        })

    for case in manifest["video_audio_cases"]:
        npz = np.load(ref_dir / case["vector_file"])
        entry = responses["va"][case["id"]]
        bj, bju = entry["joint_path"]["body"], entry["joint_uri"]["body"]
        bv, bvf = entry["visual_omit"]["body"], entry["visual_false"]["body"]
        vj, vju, vv, vvf = vec(bj), vec(bju), vec(bv), vec(bvf)
        mj = check(vj, npz["final"], out_dim)
        mv = check(vv, npz["visual_final"], out_dim)
        tokj_ok = bj.get("usage", {}).get("prompt_tokens") == case["token_count"]
        tokv_ok = bv.get("usage", {}).get("prompt_tokens") == case["visual"]["token_count"]
        joint_uri_eq = bool(np.array_equal(vj, vju) and bj.get("usage") == bju.get("usage"))
        visual_false_eq = bool(np.array_equal(vv, vvf) and bv.get("usage") == bvf.get("usage"))
        jv_actual = float(np.dot(vj, vv) / (np.linalg.norm(vj) * np.linalg.norm(vv)))
        jv_ref = case["stats"]["cosine_joint_vs_visual"]
        budget_ok = case["av_budget"]["audio_tokens"] + case["av_budget"]["visual_tokens_budget"] == 8192
        tokens_per_chunk = int(manifest.get("tokens_per_audio_chunk", 0))
        chunk_budget_ok = bool(tokens_per_chunk > 0 and case["audio_tokens"] == case["audio_chunks"] * tokens_per_chunk)
        single_vector = all(len(b.get("data", [])) == 1 for b in (bj, bju, bv, bvf))
        ok = bool(mj["ok"] and mv["ok"] and tokj_ok and tokv_ok and joint_uri_eq and visual_false_eq
                  and budget_ok and chunk_budget_ok and single_vector)
        report["va"].append({
            "id": case["id"], "joint": mj, "visual": mv,
            "joint_tokens": bj.get("usage", {}).get("prompt_tokens"), "expected_joint_tokens": case["token_count"],
            "visual_tokens": bv.get("usage", {}).get("prompt_tokens"), "expected_visual_tokens": case["visual"]["token_count"],
            "joint_path_uri_identical": joint_uri_eq, "visual_false_equals_omit": visual_false_eq,
            "cosine_joint_vs_visual_actual": jv_actual, "cosine_joint_vs_visual_ref": jv_ref,
            "budget_ok": budget_ok, "chunk_budget_ok": chunk_budget_ok,
            "single_vector": single_vector, "passed": ok,
        })

    # MRL vectors
    for item in responses["mrl"]:
        scope = item["scope"]
        case_id = item["id"]
        d = int(item["dimension"])
        npz = np.load(ref_dir / f"{case_id}.npz")
        if scope == "pure-video":
            ref = npz[f"mrl_{d}"]
        elif scope == "joint":
            ref = npz[f"mrl_{d}"]
        else:
            ref = npz[f"visual_mrl_{d}"]
        m = check(vec(item["body"]), ref, d)
        single_vector = len(item["body"].get("data", [])) == 1
        report["mrl"].append({"scope": scope, "id": case_id, "dimension": d, "check": m,
                              "single_vector": single_vector, "passed": bool(m["ok"] and single_vector)})

    # Batch mixed check against single text and first VA visual/joint references
    if responses.get("batch"):
        b_body = responses["batch"]["body"]
        text_vec = vec(responses["text_single"]["body"])
        first_va = manifest["video_audio_cases"][0]
        npz0 = np.load(ref_dir / first_va["vector_file"])
        expected = [("text", text_vec), ("visual", npz0["visual_final"]), ("joint", npz0["final"])]
        b_items = []
        b_ok = len(b_body.get("data", [])) == len(expected)
        if b_ok:
            for idx, (kind, ref) in enumerate(expected):
                m = check(vec({"data": [b_body["data"][idx]]}), ref, out_dim)
                b_items.append({"index": idx, "kind": kind, "check": m})
                b_ok = b_ok and m["ok"]
        report["batch"] = {"count": len(b_body.get("data", [])), "items": b_items, "passed": b_ok}

    if responses.get("pcm_control") and args.pcm_reference_dir:
        pdir = Path(args.pcm_reference_dir)
        pm = json.loads((pdir / "manifest.json").read_text())
        pc = next(c for c in pm["video_audio_cases"] if c["id"] == "va-chord-gradient-pcm16k-control")
        pnpz = np.load(pdir / pc["vector_file"])
        pj = vec(responses["pcm_control"]["joint"]["body"])
        pv = vec(responses["pcm_control"]["visual"]["body"])
        pmj = check(pj, pnpz["final"], out_dim)
        pmv = check(pv, pnpz["visual_final"], out_dim)
        ptokj = responses["pcm_control"]["joint"]["body"].get("usage", {}).get("prompt_tokens")
        ptokv = responses["pcm_control"]["visual"]["body"].get("usage", {}).get("prompt_tokens")
        report["pcm_control"] = {
            "id": pc["id"], "joint": pmj, "visual": pmv,
            "joint_tokens": ptokj, "expected_joint_tokens": pc["token_count"],
            "visual_tokens": ptokv, "expected_visual_tokens": pc["visual"]["token_count"],
            "passed": bool(pmj["ok"] and pmv["ok"] and ptokj == pc["token_count"] and ptokv == pc["visual"]["token_count"]),
        }

    strict_miss = []
    for grp in ("pure", "va"):
        for r in report[grp]:
            if not r["passed"]:
                strict_miss.append(f"{grp}:{r['id']}")
    for r in report["mrl"]:
        if not r["passed"]:
            strict_miss.append(f"mrl:{r['scope']}:{r['id']}:{r['dimension']}")
    if report["batch"] and not report["batch"]["passed"]:
        strict_miss.append("batch")
    report["failed_items"] = strict_miss
    report["all_passed"] = len(strict_miss) == 0

    out = Path(args.report)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(f"Independent numpy verify: pure={len(report['pure'])} va={len(report['va'])} mrl={len(report['mrl'])} failed={strict_miss} all_passed={report['all_passed']}")
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
