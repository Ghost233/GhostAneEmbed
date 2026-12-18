#!/usr/bin/env python3
"""Independent external vector check for T41 WeMM audio evidence (numpy only)."""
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
    rows = []
    ok = True
    for c in manifest["cases"]:
        cid = c["id"]
        saved = responses["cold"]["cases"][cid]
        ref = np.load(Path(args.reference_dir) / c["vector_file"])
        final = ref["final"].astype(np.float64)
        local = saved["local_response"]
        data_uri = saved["data_uri_response"]
        d = json.loads(local)
        v = np.asarray(d["data"][0]["embedding"], dtype=np.float64)
        cos = cosine(v, final)
        norm = float(np.linalg.norm(v))
        finite = bool(np.isfinite(v).all())
        max_abs = float(np.max(np.abs(v - final)))
        same = local == data_uri
        usage_ok = (d.get("usage", {}).get("prompt_tokens") == c["token_count"]
                    and d["usage"].get("total_tokens") == c["token_count"])
        # Final embeddings pass through the ANE FP16 text trunk (effective
        # profile ane-fp16+cpu-fp32), so the service-level acceptance bound is
        # >= 0.999 vs official PyTorch FP32; the CPU FP32 audio tower itself
        # is checked at >= 0.99999 in wemm_audio_blackbox_tests.
        passed = bool(finite and len(v) == 1024 and cos >= 0.999
                      and abs(norm - 1.0) <= 0.005 and same and usage_ok)
        ok = ok and passed
        row = {"case": cid, "mode": c["mode"], "audio": c["audio"], "audio_chunks": c["audio_chunks"],
               "audio_tokens": c["audio_tokens"], "audio_group_tokens": c["audio_group_tokens"],
               "audio_group_timestamps": c["audio_group_timestamps"], "expected_tokens": c["token_count"],
               "usage": d.get("usage"), "dimensions": len(v), "finite": finite, "l2_norm": norm,
               "cosine_vs_official_fp32": cos, "max_abs_vs_official": max_abs,
               "path_and_data_uri_byte_identical": same, "threshold": 0.999, "passed": passed}
        rows.append(row)
        print(f"{cid}: tokens={d['usage']['prompt_tokens']} dim={len(v)} finite={finite} norm={norm:.8f} "
              f"cos={cos:.9f} max_abs={max_abs:.6f} path==data:{same} {'PASS' if passed else 'FAIL'}")
    if args.report:
        Path(args.report).write_text(json.dumps({"ok": ok, "cases": rows}, indent=2) + "\n")
    print("ALL_PASSED=" + str(ok))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
