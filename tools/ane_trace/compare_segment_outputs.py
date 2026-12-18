#!/usr/bin/env python3
"""External, runtime-separated comparator for T22 ANE segment self-check reports.

Reads results[].values produced by ghost-ane-embed and independently compares them
against the T19 official PyTorch NPZ checkpoints. This helper is used only by the
external acceptance environment; the native engine never imports or runs Python.
"""
import argparse
import json
import os
import sys

import numpy as np


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", required=True)
    parser.add_argument("--reference-dir", required=True)
    args = parser.parse_args()

    report = json.load(open(args.report, encoding="utf-8"))
    threshold = float(report.get("thresholds", {}).get("cosine_min", 0.999))
    results = {item["case"]: item for item in report["results"]}
    all_passed = True
    for case in report["cases"]:
        case_id = case["case"]
        item = results[case_id]
        assert item["layer"] == "recurrence/layer_00.mixer"
        candidate = np.asarray(item["values"], dtype=np.float64).ravel()
        official = np.load(os.path.join(args.reference_dir, case_id + ".npz"))
        reference = np.asarray(official["recurrence/layer_00.mixer"], dtype=np.float64).ravel()
        if candidate.size != reference.size:
            print(f"{case_id}: size mismatch candidate={candidate.size} official={reference.size} pass=False")
            all_passed = False
            continue
        norm_candidate = float(np.linalg.norm(candidate))
        norm_reference = float(np.linalg.norm(reference))
        cosine = float(candidate @ reference / (norm_candidate * norm_reference))
        max_abs = float(np.max(np.abs(candidate - reference)))
        passed = bool(np.isfinite(candidate).all() and np.isfinite(reference).all() and cosine >= threshold)
        all_passed = all_passed and passed
        print(f"{case_id}: elements={candidate.size} cosine={cosine:.12f} max_abs_diff={max_abs:.9g} "
              f"l2_norm_candidate={norm_candidate:.9f} l2_norm_official={norm_reference:.9f} "
              f"threshold={threshold} pass={passed}")
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())

