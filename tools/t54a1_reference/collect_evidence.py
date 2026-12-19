#!/usr/bin/env python3
"""Collect reproducible T54a1 black-box evidence across both model families.

This external collector only invokes the native test binary and git/uname
read-only; the engine and native tests never invoke Python or download media.
"""
import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_capture(args, cwd=None):
    return subprocess.run(args, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def main() -> int:
    here = Path(__file__).resolve().parent
    repo = here.parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-binary", required=True)
    parser.add_argument("--engine", required=True)
    parser.add_argument("--out-dir", default=str(repo / "docs" / "evidence"))
    parser.add_argument("--prefix", default="t54a1-interleaved-order-offline-limits")
    parser.add_argument("--work-root", required=True, help="Writable work/cache root on the cache volume for private clones")
    parser.add_argument("--modes", default="gemma,wemm")
    parser.add_argument("--capture-ioreg", action="store_true",
                        help="Externally sample IORegistry H1xANELoadBalancer while each real service is alive")
    parser.add_argument("--ioreg-interval", type=float, default=1.5)
    parser.add_argument("--gemma-vision-model-dir", default="")
    parser.add_argument("--gemma-audio-model-dir", default="")
    parser.add_argument("--gemma-warm-cache", default="")
    parser.add_argument("--gemma-audio-cache", default="")
    parser.add_argument("--gemma-order-reference", default=str(repo / "tools" / "t54a1_reference" / "references" / "google-embeddinggemma-2"))
    parser.add_argument("--gemma-vision-reference", default=str(repo / "tools" / "gemma_vision_reference" / "references" / "google-embeddinggemma-2"))
    parser.add_argument("--gemma-audio-reference", default=str(repo / "tools" / "gemma_audio_reference" / "references" / "google-embeddinggemma-2"))
    parser.add_argument("--gemma-shared-reference", default=str(repo / "tools" / "gemma_shared_media_reference" / "references" / "google-embeddinggemma-2"))
    parser.add_argument("--gemma-images-dir", default=str(repo / "tools" / "gemma_vision_reference" / "images"))
    parser.add_argument("--gemma-audio-dir", default=str(repo / "tools" / "gemma_audio_reference" / "audio"))
    parser.add_argument("--wemm-model-dir", default="")
    parser.add_argument("--wemm-reference", default=str(repo / "tools" / "wemm_interleave_reference" / "references" / "WeMM-Embedding-Omni-0.9B-interleave"))
    parser.add_argument("--wemm-images-dir", default=str(repo / "tools" / "wemm_vision_reference" / "images"))
    parser.add_argument("--wemm-audio-dir", default=str(repo / "tools" / "wemm_audio_reference" / "audio"))
    parser.add_argument("--wemm-warm-cache", default="")
    args = parser.parse_args()

    test_binary = Path(args.test_binary).resolve()
    engine = Path(args.engine).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    work_root = Path(args.work_root).resolve()
    work_root.mkdir(parents=True, exist_ok=True)
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]

    mode_results = {}
    mode_logs = {}
    mode_commands = {}
    ioreg_results = {}
    temp_dir = Path(tempfile.mkdtemp(prefix="t54a1-collect-", dir=str(out_dir)))
    try:
        if args.capture_ioreg:
            h11 = subprocess.run(["ioreg", "-l", "-w0", "-r", "-c", "H11ANEIn"],
                                 stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
            if h11.returncode == 0 and h11.stdout:
                h11_path = out_dir / f"{args.prefix}.ane-ioreg-H11ANEIn.txt"
                h11_path.write_text(h11.stdout, encoding="utf-8")
                ioreg_results["H11ANEIn"] = {
                    "external_command": "ioreg -l -w0 -r -c H11ANEIn",
                    "snapshot_path": str(h11_path.relative_to(repo)) if h11_path.is_relative_to(repo) else str(h11_path),
                    "bytes": len(h11.stdout.encode("utf-8")),
                }
        for mode in modes:
            report_path = temp_dir / f"{mode}-report.json"
            service_log_path = out_dir / f"{args.prefix}.service-{mode}.log"
            log_path = out_dir / f"{args.prefix}.{mode}-blackbox-tests.txt"
            env = dict(os.environ)
            env["GHOSTANE_T54A1_REPORT_JSON"] = str(report_path)
            env["GHOSTANE_T54A1_SERVICE_LOG"] = str(service_log_path)
            env["GHOSTANE_T54A1_WORK_ROOT"] = str(work_root)
            if mode == "gemma":
                if not args.gemma_vision_model_dir or not args.gemma_audio_model_dir:
                    raise SystemExit("gemma mode requires --gemma-vision-model-dir and --gemma-audio-model-dir")
                env["GHOSTANE_TEST_CACHE_DIR"] = args.gemma_warm_cache
                env["GHOSTANE_TEST_AUDIO_CACHE_DIR"] = args.gemma_audio_cache
                cmd = [str(test_binary), "gemma", str(engine), args.gemma_vision_model_dir, args.gemma_audio_model_dir,
                       args.gemma_order_reference, args.gemma_vision_reference, args.gemma_audio_reference,
                       args.gemma_shared_reference, args.gemma_images_dir, args.gemma_audio_dir]
            elif mode == "wemm":
                if not args.wemm_model_dir:
                    raise SystemExit("wemm mode requires --wemm-model-dir")
                cmd = [str(test_binary), "wemm", str(engine), args.wemm_model_dir, args.wemm_reference,
                       args.wemm_images_dir, args.wemm_audio_dir, args.wemm_warm_cache]
            else:
                raise SystemExit(f"unsupported mode: {mode}")
            if args.capture_ioreg:
                proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                captured = {}
                while proc.poll() is None:
                    try:
                        by_parent = subprocess.run(["pgrep", "-P", str(proc.pid), "-x", "ghost-ane-embed"],
                                                   stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
                        pids = by_parent.stdout.split()
                    except OSError:
                        pids = []
                    for service_pid in pids:
                        ioreg = subprocess.run(["ioreg", "-l", "-w0", "-r", "-c", "H1xANELoadBalancer"],
                                               stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
                        if f"pid {service_pid}, ghost-ane-embed" in ioreg.stdout or "ghost-ane-embed" in ioreg.stdout:
                            snapshot_path = out_dir / f"{args.prefix}.ane-ioreg-H1xANELoadBalancer-{mode}.txt"
                            snapshot_path.write_text(ioreg.stdout, encoding="utf-8")
                            captured = {
                                "pid": int(service_pid),
                                "external_command": "ioreg -l -w0 -r -c H1xANELoadBalancer",
                                "ghost_creator_matches": ioreg.stdout.count("ghost-ane-embed"),
                                "snapshot_path": str(snapshot_path.relative_to(repo)) if snapshot_path.is_relative_to(repo) else str(snapshot_path),
                            }
                    time.sleep(max(0.2, args.ioreg_interval))
                stdout_text, _ = proc.communicate()
                proc_returncode = proc.returncode
                ioreg_results[mode] = captured if captured else {"captured": False}
            else:
                proc = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                stdout_text = proc.stdout
                proc_returncode = proc.returncode
            log_path.write_text(stdout_text, encoding="utf-8")
            mode_commands[mode] = cmd
            mode_logs[mode] = str(log_path.relative_to(repo)) if log_path.is_relative_to(repo) else str(log_path)
            if proc_returncode not in (0, 77):
                mode_results[mode] = {"returncode": proc_returncode, "all_passed": False, "error": "blackbox test failed"}
                continue
            if proc_returncode == 77:
                mode_results[mode] = {"returncode": 77, "all_passed": False, "skipped": True}
                continue
            if not report_path.is_file():
                mode_results[mode] = {"returncode": proc_returncode, "all_passed": False, "error": "report JSON missing"}
                continue
            report = json.loads(report_path.read_text(encoding="utf-8"))
            report["returncode"] = proc_returncode
            report["log_path"] = mode_logs[mode]
            report["service_log_path"] = str(service_log_path.relative_to(repo)) if service_log_path.is_relative_to(repo) else str(service_log_path)
            mode_results[mode] = report

        def file_info(path_text: str):
            if not path_text:
                return {"path": "", "exists": False}
            path = Path(path_text).resolve()
            info = {"path": str(path), "exists": path.exists()}
            if path.is_file():
                info["bytes"] = path.stat().st_size
                info["sha256"] = sha256_file(path)
            return info

        git_head = run_capture(["git", "rev-parse", "HEAD"], cwd=str(repo)).stdout.strip()
        git_branch = run_capture(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=str(repo)).stdout.strip()
        git_status = run_capture(["git", "status", "--short"], cwd=str(repo)).stdout.splitlines()
        reference_files = {
            "t54a1_order_cases": file_info(args.gemma_order_reference + "/order_cases.json"),
            "gemma_shared_media_cases": file_info(args.gemma_shared_reference + "/shared_media_cases.json"),
            "gemma_vision_cases": file_info(args.gemma_vision_reference + "/vision_cases.json"),
            "gemma_audio_cases": file_info(args.gemma_audio_reference + "/audio_cases.json"),
            "wemm_interleave_manifest": file_info(args.wemm_reference + "/manifest.json"),
        }
        total_checks = sum(int(m.get("checks", 0)) for m in mode_results.values() if isinstance(m, dict))
        total_failures = sum(int(m.get("failures", 0)) for m in mode_results.values() if isinstance(m, dict))
        all_passed = bool(mode_results) and all(m.get("all_passed") is True and m.get("returncode") == 0 for m in mode_results.values())
        merged = {
            "format": "t54a1-interleaved-order-offline-limits-evidence/1",
            "ticket": "GhostAneEmbed#77 [T54a1] 交错输入顺序与离线限制",
            "parent": "Ghost233/Ghost233HomeRepo#13",
            "collected_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "host": {
                "node": platform.node(), "platform": platform.platform(), "machine": platform.machine(),
                "system": platform.system(), "release": platform.release(), "version": platform.version(),
            },
            "git": {"branch": git_branch, "head": git_head, "status_short": git_status},
            "environment": {
                "HOME": os.environ.get("HOME", ""), "CFFIXED_USER_HOME": os.environ.get("CFFIXED_USER_HOME", ""),
                "TMPDIR": os.environ.get("TMPDIR", ""), "work_root": str(work_root),
            },
            "binaries": {"engine": file_info(str(engine)), "blackbox_test": file_info(str(test_binary))},
            "inputs": {
                "gemma_vision_model_dir": args.gemma_vision_model_dir,
                "gemma_audio_model_dir": args.gemma_audio_model_dir,
                "gemma_warm_cache": args.gemma_warm_cache,
                "gemma_audio_cache": args.gemma_audio_cache,
                "gemma_images_dir": args.gemma_images_dir,
                "gemma_audio_dir": args.gemma_audio_dir,
                "wemm_model_dir": args.wemm_model_dir,
                "wemm_reference": args.wemm_reference,
                "wemm_images_dir": args.wemm_images_dir,
                "wemm_audio_dir": args.wemm_audio_dir,
                "wemm_warm_cache": args.wemm_warm_cache,
                "references": reference_files,
            },
            "commands": mode_commands,
            "hardware_ioreg": ioreg_results,
            "totals": {"checks": total_checks, "failures": total_failures},
            "all_passed": all_passed,
            "models": mode_results,
        }
        out_json = out_dir / f"{args.prefix}.json"
        out_json.write_text(json.dumps(merged, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {out_json} ({total_checks} checks, {total_failures} failures, all_passed={all_passed})")
        return 0 if all_passed else 1
    finally:
        for path in temp_dir.glob("*"):
            path.unlink()
        temp_dir.rmdir()


if __name__ == "__main__":
    raise SystemExit(main())
