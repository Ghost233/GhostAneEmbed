#!/usr/bin/env python3
"""Independent external verification of saved T23 service responses.

Reads the HTTP response archive produced by collect_evidence.py and compares
each 1024-d vector with the T19 official PyTorch FP32 reference NPZ and the
T20 CPU FP32 self-check JSON report. It never imports or calls engine code; only
the acceptance Python/numpy environment is required.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def cosine(left, right):
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    if left.shape != right.shape or left.size == 0:
        raise ValueError(f"shape mismatch: {left.shape} != {right.shape}")
    return float((left * right).sum() / (np.linalg.norm(left) * np.linalg.norm(right)))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--responses", required=True)
    parser.add_argument("--reference-dir", required=True)
    parser.add_argument("--cpu-report", default=None, help="T20 self-check JSON report (optional)")
    parser.add_argument("--profile", default="fp16", choices=("fp16", "fp32"))
    parser.add_argument("--norm-atol", type=float, default=0.005)
    args = parser.parse_args()
    threshold = 0.999 if args.profile == "fp16" else 0.9999
    responses = json.loads(Path(args.responses).read_text(encoding="utf-8"))
    reference_dir = Path(args.reference_dir)
    official = np.load(reference_dir / "vectors.npz")
    manifest = json.loads((reference_dir / "manifest.json").read_text(encoding="utf-8"))
    cases = {entry["id"]: entry for entry in manifest["cases"]}
    cpu_vectors = {}
    if args.cpu_report:
        report = json.loads(Path(args.cpu_report).read_text(encoding="utf-8"))
        for entry in report.get("results", []):
            if entry.get("dimension") == 1024 and entry.get("case") not in cpu_vectors:
                values = entry.get("embedding")
                if isinstance(values, list):
                    cpu_vectors[entry["case"]] = np.asarray(values, dtype=np.float64)
        print(f"T20 CPU report: profile={report.get('profile')} device={report.get('device')} "
              f"ane_used={report.get('ane_used')} status={report.get('status')} "
              f"vectors_1024={sorted(cpu_vectors)}")

    print(f"precision profile: {args.profile} threshold cosine >= {threshold}; norm |L2-1| <= {args.norm_atol}")
    failures = 0
    min_official = 1.0
    min_cpu = 1.0
    for case in responses.get("cases", []):
        case_id = case["id"]
        response = case.get("response") or {}
        data = response.get("data") if isinstance(response, dict) else None
        embedding = data[0].get("embedding") if isinstance(data, list) and data and isinstance(data[0], dict) else None
        usage = response.get("usage", {}) if isinstance(response, dict) else {}
        expected_tokens = len(np.load(reference_dir / f"{case_id}.npz")["tokenization/input_ids"].reshape(-1))
        checks = []
        if not isinstance(embedding, list) or len(embedding) != 1024:
            print(f"FAIL {case_id}: response does not contain a 1024-d embedding")
            failures += 1
            continue
        vec = np.asarray(embedding, dtype=np.float64)
        finite = bool(np.isfinite(vec).all())
        norm = float(np.linalg.norm(vec))
        ref = official[f"{case_id}__1024"].astype(np.float64)
        cos_official = cosine(vec, ref)
        max_abs_official = float(np.max(np.abs(vec - ref)))
        min_official = min(min_official, cos_official)
        checks.append(("http", case.get("http") == 200))
        checks.append(("finite", finite))
        checks.append(("dim1024", vec.shape == (1024,)))
        checks.append(("norm", abs(norm - 1.0) <= args.norm_atol))
        checks.append(("usage", usage.get("prompt_tokens") == expected_tokens and usage.get("total_tokens") == expected_tokens))
        checks.append(("official_cos", cos_official >= threshold))
        line = (f"case={case_id} input={cases[case_id]['text']!r} tokens={usage.get('prompt_tokens')}/"
                f"{expected_tokens} finite={finite} norm={norm:.9f} norm_abs_error={abs(norm - 1.0):.3e} "
                f"cosine_official_t19={cos_official:.12f} max_abs_official_t19={max_abs_official:.9f}")
        if case_id in cpu_vectors:
            cos_cpu = cosine(vec, cpu_vectors[case_id])
            max_abs_cpu = float(np.max(np.abs(vec - cpu_vectors[case_id])))
            min_cpu = min(min_cpu, cos_cpu)
            checks.append(("cpu_cos", cos_cpu >= threshold))
            line += f" cosine_t20_cpu={cos_cpu:.12f} max_abs_t20_cpu={max_abs_cpu:.9f}"
        else:
            line += " cosine_t20_cpu=missing"
            if args.cpu_report:
                checks.append(("cpu_present", False))
        passed = all(ok for _, ok in checks)
        if not passed:
            failures += 1
            failed = [name for name, ok in checks if not ok]
            line += f" FAILED_CHECKS={failed}"
        print(line + (" PASS" if passed else " FAIL"))
    print(f"summary cases={len(responses.get('cases', []))} failures={failures} "
          f"min_cosine_official_t19={min_official:.12f} min_cosine_t20_cpu={min_cpu:.12f} threshold={threshold}")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
