#!/usr/bin/env python3
"""External acceptance collector for T35 interleaved multi-image evidence.

Drives the real engine only through the public black-box executable (which in
turn uses public CLI/HTTP), with isolated HOME/TMPDIR/cache and exact-PID
cleanup inside the harness. Never modifies the read-only model directory.
The engine runtime has no Python dependency; Python is used only for external
acceptance/report orchestration.
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, help="Path to ghost-ane-embed")
    parser.add_argument("--test-binary", required=True, help="Path to multi_image_blackbox_tests")
    parser.add_argument("--model-dir", required=True, help="Read-only compatible EmbeddingGemma 2 Core ML directory")
    parser.add_argument("--reference-dir", required=True, help="Directory with multi_image_cases.json")
    parser.add_argument("--images-dir", required=True, help="Image fixtures directory")
    parser.add_argument("--work-cache-dir", default="/tmp/ghostane-t35-cache")
    parser.add_argument("--home-dir", default="/tmp/ghostane-t35-home")
    parser.add_argument("--tmp-dir", default="/tmp/ghostane-t35-tmp")
    parser.add_argument("--out-dir", default="docs/evidence")
    parser.add_argument("--prefix", default="t35-multi-image-interleaved")
    parser.add_argument("--unit-tests", default="")
    parser.add_argument("--render-only", action="store_true", help="Skip the live run and regenerate Markdown from existing evidence")
    args = parser.parse_args()

    out = Path(args.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    base = out / args.prefix
    json_path = Path(str(base) + ".json")
    log_path = Path(str(base) + ".service.log")
    stdout_path = Path(str(base) + ".blackbox-tests.txt")
    balancer_path = Path(str(base) + ".ane-ioreg-H1xANELoadBalancer.txt")
    ane_path = Path(str(base) + ".ane-ioreg-H11ANEIn.txt")
    unit_path = Path(args.unit_tests).resolve() if args.unit_tests else None

    if not args.render_only:
        root = Path(__file__).resolve().parent
        for d in (args.home_dir, args.tmp_dir, args.work_cache_dir):
            Path(d).mkdir(parents=True, exist_ok=True)
        env = dict(os.environ)
        env.update({
            "HOME": args.home_dir,
            "CFFIXED_USER_HOME": args.home_dir,
            "TMPDIR": args.tmp_dir,
            "GHOSTANE_TEST_CACHE_DIR": args.work_cache_dir,
            "GHOSTANE_T35_EVIDENCE_JSON": str(json_path),
            "GHOSTANE_T35_SERVICE_LOG": str(log_path),
            "GHOSTANE_T35_IOREG_BALANCER": str(balancer_path),
            "GHOSTANE_T35_IOREG_ANE": str(ane_path),
        })
        cmd = [str(Path(args.test_binary).resolve()), str(Path(args.binary).resolve()), args.model_dir,
               str(Path(args.reference_dir).resolve()), str(Path(args.images_dir).resolve())]
        with stdout_path.open("w", encoding="utf-8") as out_handle:
            proc = subprocess.run(cmd, env=env, stdout=out_handle, stderr=subprocess.STDOUT, cwd=str(root.parent.parent))
        if proc.returncode != 0:
            print(f"blackbox run exited {proc.returncode}; see {stdout_path}", file=sys.stderr)
            return proc.returncode
    if not json_path.is_file():
        print(f"missing evidence JSON: {json_path}", file=sys.stderr)
        return 1
    renderer = Path(__file__).resolve().parent / "render_evidence_md.py"
    prefix_files = [str(json_path), str(log_path), str(stdout_path), str(balancer_path), str(ane_path)]
    if unit_path is not None and unit_path.is_file():
        prefix_files.insert(1, str(unit_path))
    cmd = [sys.executable, "-B", str(renderer), "--json", str(json_path), "--out", str(base) + ".md",
           "--prefix-files", *prefix_files]
    if unit_path is not None and unit_path.is_file():
        cmd += ["--unit-tests", str(unit_path)]
    render = subprocess.run(cmd, cwd=str(Path(__file__).resolve().parent.parent.parent))
    return render.returncode


if __name__ == "__main__":
    raise SystemExit(main())
