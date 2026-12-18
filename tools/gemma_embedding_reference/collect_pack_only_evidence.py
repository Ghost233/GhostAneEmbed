#!/usr/bin/env python3
"""Collect reproducible evidence for T13b independent offline pre-packaging.

This is external evidence tooling only: the engine itself has zero Python
runtime dependency. Standard library only; drives the real ghost-ane-embed
process through its public CLI/HTTP interface and compares returned vectors
against the pinned official reference file.
"""

import argparse
import hashlib
import http.client
import json
import math
import os
import platform
import re
import shutil
import signal
import socket
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def snapshot_tree(root: Path):
    result = {}
    if not root.is_dir():
        return result
    for current, dirs, files in os.walk(root):
        dirs.sort()
        files.sort()
        for name in files:
            path = Path(current) / name
            if path.is_symlink() or not path.is_file():
                continue
            st = path.lstat()
            relative = path.relative_to(root).as_posix()
            result[relative] = {
                "bytes": st.st_size,
                "sha256": sha256_file(path),
                "inode": st.st_ino,
                "mtime_ns": st.st_mtime_ns,
            }
    return result


def aggregate_fingerprint(snapshot):
    material = bytearray(b"ghostane-embed-coreml-source-fingerprint/1\n")
    for relative in sorted(snapshot):
        entry = snapshot[relative]
        material.extend(relative.encode("utf-8"))
        material.extend(b"\0")
        material.extend(str(entry["bytes"]).encode("ascii"))
        material.extend(b"\0")
        material.extend(entry["sha256"].encode("ascii"))
        material.extend(b"\n")
    return sha256_bytes(bytes(material))


def write_snapshot_file(path: Path, snapshot):
    lines = [f"{relative}\t{entry['bytes']}\t{entry['sha256']}" for relative, entry in sorted(snapshot.items())]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_env(home: Path, tmpdir: Path, env_cache_dir=None):
    env = dict(os.environ)
    for key in ["HOME", "CFFIXED_USER_HOME", "TMPDIR", "GHOST_ANE_EMBED_CACHE_DIR"]:
        env.pop(key, None)
    env["HOME"] = str(home)
    env["CFFIXED_USER_HOME"] = str(home)
    env["TMPDIR"] = str(tmpdir)
    if env_cache_dir is not None:
        env["GHOST_ANE_EMBED_CACHE_DIR"] = str(env_cache_dir)
    return env


def reserve_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def try_connect(port: int, timeout_s: float = 0.02) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=timeout_s):
            return True
    except OSError:
        return False


def run_pack_only(exe: Path, args, env, timeout_s: float, poll_port=None):
    out_path = Path(os.environ.get("TMPDIR", "/tmp")) / f"ghostane-t13b-pack-out-{os.getpid()}-{time.monotonic_ns()}.txt"
    err_path = out_path.with_suffix(".err.txt")
    started = time.monotonic()
    ever_connected = False
    timed_out = False
    with out_path.open("wb") as out_file, err_path.open("wb") as err_file:
        process = subprocess.Popen([str(exe), *args], stdout=out_file, stderr=err_file, env=env)
        while process.poll() is None:
            if poll_port is not None and try_connect(poll_port):
                ever_connected = True
            if time.monotonic() - started > timeout_s:
                timed_out = True
                process.kill()
                break
            time.sleep(0.02)
        exit_code = process.wait()
    elapsed_ms = (time.monotonic() - started) * 1000.0
    stdout_text = out_path.read_text(encoding="utf-8", errors="replace")
    stderr_text = err_path.read_text(encoding="utf-8", errors="replace")
    out_path.unlink(missing_ok=True)
    err_path.unlink(missing_ok=True)
    report = None
    try:
        report = json.loads(stdout_text)
    except json.JSONDecodeError:
        pass
    return {
        "command": [str(exe), *args],
        "exit_code": exit_code,
        "timed_out": timed_out,
        "ever_connected": ever_connected,
        "polled_port": poll_port,
        "elapsed_ms": elapsed_ms,
        "stdout_text": stdout_text,
        "stderr_text": stderr_text,
        "report": report,
    }


def save_pack_run(out_dir: Path, prefix: str, name: str, run):
    (out_dir / f"{prefix}.{name}.json").write_text(run["stdout_text"], encoding="utf-8")
    (out_dir / f"{prefix}.{name}.log").write_text(run["stderr_text"], encoding="utf-8")
    meta = {key: value for key, value in run.items() if key not in ("stdout_text", "stderr_text")}
    (out_dir / f"{prefix}.{name}.meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def http_request(port: int, method: str, path: str, body=None, timeout=120.0):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        headers = {"Connection": "close"}
        payload = None
        if method == "POST":
            headers["Content-Type"] = "application/json"
            payload = json.dumps(body).encode("utf-8")
        connection.request(method, path, body=payload, headers=headers)
        response = connection.getresponse()
        raw = response.read().decode("utf-8", errors="replace")
        parsed = None
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            pass
        return response.status, raw, parsed
    except OSError:
        return None, None, None
    finally:
        connection.close()


def l2_norm(values):
    return math.sqrt(sum(float(value) * float(value) for value in values))


def cosine(a, b):
    if len(a) != len(b) or not a:
        return -2.0
    dot = sum(float(x) * float(y) for x, y in zip(a, b))
    na = sum(float(x) * float(x) for x in a)
    nb = sum(float(y) * float(y) for y in b)
    if na <= 0.0 or nb <= 0.0:
        return -2.0
    return dot / math.sqrt(na * nb)


def run_warm_service(exe: Path, model_dir: Path, cache_dir: Path, home: Path, tmpdir: Path, env_cache: Path,
                     log_path: Path, reference, timeout_s: float = 300.0):
    port = reserve_free_port()
    args = [str(exe), "-m", str(model_dir), "--host", "127.0.0.1", "--port", str(port),
            "--cache-dir", str(cache_dir)]
    env = build_env(home, tmpdir, env_cache)
    started = time.monotonic()
    saw_loading = False
    ready = False
    ready_ms = None
    with log_path.open("wb") as log_file:
        process = subprocess.Popen(args, stdout=log_file, stderr=log_file, env=env)
        while time.monotonic() - started < timeout_s:
            if process.poll() is not None:
                break
            status, _, _ = http_request(port, "GET", "/health", timeout=3.0)
            if status == 503:
                saw_loading = True
            if status == 200:
                ready = True
                ready_ms = (time.monotonic() - started) * 1000.0
                break
            time.sleep(0.02)
        cases = []
        min_cosine = None
        max_abs_diff = 0.0
        all_finite = True
        all_norm_ok = True
        if ready:
            for case in reference["cases"]:
                status, raw, parsed = http_request(port, "POST", "/v1/embeddings", {"input": case["input"]})
                entry = {
                    "id": case["id"],
                    "input": case["input"],
                    "expected_tokens": case["token_count"],
                    "http_status": status,
                    "passed": False,
                }
                if status == 200 and parsed and isinstance(parsed.get("data"), list) and len(parsed["data"]) == 1:
                    embedding = parsed["data"][0].get("embedding", [])
                    finite = all(isinstance(v, (int, float)) and math.isfinite(float(v)) for v in embedding)
                    finite = finite and isinstance(embedding, list) and len(embedding) == len(case["embedding"])
                    norm = l2_norm(embedding) if finite else float("nan")
                    cos = cosine(embedding, case["embedding"]) if finite else float("nan")
                    abs_diff = max((abs(float(x) - float(y)) for x, y in zip(embedding, case["embedding"])), default=0.0) if finite else float("nan")
                    usage = parsed.get("usage", {}) or {}
                    model_id = parsed.get("model")
                    passed = bool(finite and abs(norm - 1.0) <= 0.005 and cos >= reference["reference"]["cosine_min"]
                                  and model_id == "embeddinggemma-2")
                    if math.isfinite(cos):
                        min_cosine = cos if min_cosine is None else min(min_cosine, cos)
                    if math.isfinite(abs_diff):
                        max_abs_diff = max(max_abs_diff, abs_diff)
                    all_finite = all_finite and finite
                    all_norm_ok = all_norm_ok and math.isfinite(norm) and abs(norm - 1.0) <= 0.005
                    entry.update({
                        "usage_prompt_tokens": usage.get("prompt_tokens"),
                        "usage_total_tokens": usage.get("total_tokens"),
                        "embedding_dimensions": len(embedding),
                        "model": model_id,
                        "finite": finite,
                        "l2_norm": norm,
                        "cosine": cos,
                        "max_abs_diff": abs_diff,
                        "passed": passed,
                    })
                else:
                    entry["response_excerpt"] = (raw or "")[:300]
                cases.append(entry)
        process.send_signal(signal.SIGTERM)
        try:
            exit_code = process.wait(timeout=30.0)
        except subprocess.TimeoutExpired:
            process.kill()
            exit_code = process.wait()
    return {
        "command": args,
        "port": port,
        "ready": ready,
        "saw_loading": saw_loading,
        "ready_ms": ready_ms,
        "exit_code": exit_code,
        "log_path": str(log_path),
        "cases": cases,
        "all_finite": all_finite,
        "all_norm_ok": all_norm_ok,
        "all_passed": bool(cases) and all(case["passed"] for case in cases),
        "min_cosine": min_cosine,
        "max_abs_diff": max_abs_diff,
    }


def count_named(root: Path, test):
    if not root.is_dir():
        return 0
    count = 0
    for current, dirs, files in os.walk(root):
        for name in dirs + files:
            if test(name):
                count += 1
    return count


def make_fixtures(work_dir: Path, model_dir: Path):
    fixtures = work_dir / "fixtures"
    fixtures.mkdir(parents=True, exist_ok=True)
    model = model_dir
    # 1. incomplete source: missing embeddings.bf16
    f1 = fixtures / "incomplete-no-table"
    f1.mkdir(exist_ok=True)
    for link, target in [("EmbeddingGemma2Text.mlpackage", model / "EmbeddingGemma2Text.mlpackage"),
                         ("tokenizer.json", model / "tokenizer.json")]:
        if not (f1 / link).exists():
            os.symlink(target, f1 / link)
    # 2. incomplete Core ML package: missing weights/weight.bin
    f2 = fixtures / "incomplete-no-weight"
    (f2 / "EmbeddingGemma2Text.mlpackage" / "Data" / "com.apple.CoreML" / "weights").mkdir(parents=True, exist_ok=True)
    links2 = [
        (f2 / "EmbeddingGemma2Text.mlpackage" / "Manifest.json", model / "EmbeddingGemma2Text.mlpackage" / "Manifest.json"),
        (f2 / "EmbeddingGemma2Text.mlpackage" / "Data" / "com.apple.CoreML" / "model.mlmodel",
         model / "EmbeddingGemma2Text.mlpackage" / "Data" / "com.apple.CoreML" / "model.mlmodel"),
        (f2 / "embeddings.bf16", model / "embeddings.bf16"),
        (f2 / "tokenizer.json", model / "tokenizer.json"),
    ]
    for link, target in links2:
        if not link.exists():
            os.symlink(target, link)
    # 3. incomplete media pack: vision package present without position table
    f3 = None
    if (model / "EmbeddingGemma2Vision.mlpackage").exists():
        f3 = fixtures / "incomplete-media"
        f3.mkdir(exist_ok=True)
        for link, target in [("EmbeddingGemma2Text.mlpackage", model / "EmbeddingGemma2Text.mlpackage"),
                             ("EmbeddingGemma2Vision.mlpackage", model / "EmbeddingGemma2Vision.mlpackage"),
                             ("embeddings.bf16", model / "embeddings.bf16"),
                             ("tokenizer.json", model / "tokenizer.json")]:
            if not (f3 / link).exists():
                os.symlink(target, f3 / link)
    # 4. structurally present but uncompilable Core ML package
    f4 = fixtures / "uncompilable-package"
    pkg = f4 / "EmbeddingGemma2Text.mlpackage" / "Data" / "com.apple.CoreML"
    (pkg / "weights").mkdir(parents=True, exist_ok=True)
    shutil.copy2(model / "EmbeddingGemma2Text.mlpackage" / "Manifest.json",
                 f4 / "EmbeddingGemma2Text.mlpackage" / "Manifest.json")
    (pkg / "model.mlmodel").write_text("not a real Core ML program", encoding="utf-8")
    (pkg / "weights" / "weight.bin").write_text("not real weights", encoding="utf-8")
    # Real regular files (not symlinks): the engine's read-only source scanner
    # hashes regular files only, so the fixture must pass validation and
    # fingerprinting to reach the actual Core ML compilation failure.
    for name in ("embeddings.bf16", "tokenizer.json"):
        if not (f4 / name).exists():
            shutil.copy2(model / name, f4 / name)
    return [
        ("neg-incomplete-no-table", f1, "embeddings.bf16 missing from source package"),
        ("neg-incomplete-no-weight", f2, "Core ML package weights/weight.bin missing"),
        ("neg-incomplete-media", f3, "vision package present without position_embeddings.f16"),
        ("neg-uncompilable-package", f4, "Core ML package files present but compilation fails"),
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--reference-dir", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--work-dir", required=True, type=Path)
    parser.add_argument("--home", default=Path("/tmp/ghostane-t13b-home"), type=Path)
    parser.add_argument("--tmpdir", default=Path("/tmp/ghostane-t13b-tmp"), type=Path)
    parser.add_argument("--prefix", default="t13b-offline-prepack")
    args = parser.parse_args()
    binary = args.binary.resolve()
    model_dir = args.model_dir.resolve()
    reference_dir = args.reference_dir.resolve()
    out_dir = args.out_dir.resolve()
    work_dir = args.work_dir.resolve()
    home = args.home
    tmpdir = args.tmpdir
    prefix = args.prefix
    if work_dir.exists() and any(work_dir.iterdir()):
        raise SystemExit(f"refusing to reuse non-empty work dir {work_dir}; pass a fresh evidence work dir")
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    home.mkdir(parents=True, exist_ok=True)
    (home / "Library" / "Caches").mkdir(parents=True, exist_ok=True)
    tmpdir.mkdir(parents=True, exist_ok=True)
    reference_path = reference_dir / "cases.json"
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    cases_sha = sha256_file(reference_path)
    # Help output
    help_run = subprocess.run([str(binary), "--help"], capture_output=True, text=True, timeout=20)
    (out_dir / f"{prefix}.help.txt").write_text(help_run.stdout + help_run.stderr, encoding="utf-8")
    # Source snapshot before
    source_before = snapshot_tree(model_dir)
    source_before_fp = aggregate_fingerprint(source_before)
    write_snapshot_file(out_dir / f"{prefix}.source-sha256-before.txt", source_before)
    env = build_env(home, tmpdir, work_dir / "cache-env-fresh")
    cold_cache = work_dir / "cache-cold"
    port = reserve_free_port()
    cold_args = ["--pack-only", "-m", str(model_dir), "--cache-dir", str(cold_cache),
                 "--host", "127.0.0.1", "--port", str(port)]
    cold = run_pack_only(binary, cold_args, env, timeout_s=600.0, poll_port=port)
    save_pack_run(out_dir, prefix, "cold", cold)
    if not cold["report"] or cold["report"].get("status") != "ok":
        print(json.dumps({"stage": "cold", "meta": {k: v for k, v in cold.items() if k not in ("stdout_text", "stderr_text")}}, indent=2))
        return 1
    report = cold["report"]
    key = report["cache_key"]
    entry_dir = Path(report["cache_entry_dir"])
    manifest_path = Path(report["manifest_path"])
    manifest_copy = out_dir / f"{prefix}.cold.manifest.json"
    shutil.copy2(manifest_path, manifest_copy)
    entry_after_cold = snapshot_tree(entry_dir)
    (out_dir / f"{prefix}.entry-after-cold.json").write_text(json.dumps(entry_after_cold, indent=2) + "\n", encoding="utf-8")
    # Reuse pack-only (same cache, same environment)
    reuse_port = reserve_free_port()
    reuse_args = ["--pack-only", "-m", str(model_dir), "--cache-dir", str(cold_cache),
                  "--host", "127.0.0.1", "--port", str(reuse_port)]
    reuse = run_pack_only(binary, reuse_args, env, timeout_s=300.0, poll_port=reuse_port)
    save_pack_run(out_dir, prefix, "reuse", reuse)
    entry_after_reuse = snapshot_tree(entry_dir)
    (out_dir / f"{prefix}.entry-after-reuse.json").write_text(json.dumps(entry_after_reuse, indent=2) + "\n", encoding="utf-8")
    # Warm service reuse + reference vectors
    warm = run_warm_service(binary, model_dir, cold_cache, home, tmpdir, work_dir / "cache-env-fresh",
                            out_dir / f"{prefix}.warm.log", reference)
    (out_dir / f"{prefix}.warm.cases.json").write_text(json.dumps(warm["cases"], indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    entry_after_warm = snapshot_tree(entry_dir)
    (out_dir / f"{prefix}.entry-after-warm-serving.json").write_text(json.dumps(entry_after_warm, indent=2) + "\n", encoding="utf-8")
    # Negative cases: incomplete/uncompilable sources must fail without valid manifest
    expected_errors = {
        "neg-incomplete-no-table": "embeddings.bf16 is missing or has the wrong size",
        "neg-incomplete-no-weight": "weights/weight.bin",
        "neg-incomplete-media": "incomplete vision resources",
        "neg-uncompilable-package": "compilation failed",
    }
    negatives = []
    for name, fixture, description in make_fixtures(work_dir, model_dir):
        neg_cache = work_dir / f"cache-{name}"
        neg = run_pack_only(binary, ["--pack-only", "-m", str(fixture), "--cache-dir", str(neg_cache)],
                            build_env(home, tmpdir), timeout_s=240.0)
        save_pack_run(out_dir, prefix, name, neg)
        manifest_count = count_named(neg_cache, lambda value: value == "manifest.json")
        staging_count = count_named(neg_cache, lambda value: value.startswith(".staging-"))
        report_value = neg["report"] or {}
        negatives.append({
            "name": name,
            "description": description,
            "command": neg["command"],
            "exit_code": neg["exit_code"],
            "timed_out": neg["timed_out"],
            "elapsed_ms": neg["elapsed_ms"],
            "stdout_json": f"{prefix}.{name}.json",
            "stderr_log": f"{prefix}.{name}.log",
            "meta_json": f"{prefix}.{name}.meta.json",
            "report": report_value,
            "manifest_count_in_cache": manifest_count,
            "staging_count_in_cache": staging_count,
            "error": report_value.get("error"),
            "passed": bool(neg["exit_code"] != 0 and not neg["timed_out"] and report_value.get("status") == "error"
                            and report_value.get("valid") is False and report_value.get("pack_complete") is False
                            and manifest_count == 0 and staging_count == 0
                            and expected_errors.get(name, "") in str(report_value.get("error", ""))),
        })
    source_after = snapshot_tree(model_dir)
    source_after_fp = aggregate_fingerprint(source_after)
    write_snapshot_file(out_dir / f"{prefix}.source-sha256-after.txt", source_after)
    env_cache_fresh = work_dir / "cache-env-fresh"
    summary = {
        "format": "ghostane-t13b-offline-prepack-evidence/1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "host": platform.platform(),
        "machine": platform.machine(),
        "binary": str(binary),
        "binary_sha256": sha256_file(binary),
        "model_dir": str(model_dir),
        "reference_file": str(reference_path),
        "reference_sha256": cases_sha,
        "reference_model": reference["model"],
        "reference_profile": reference["reference"],
        "isolated_home": str(home),
        "isolated_tmpdir": str(tmpdir),
        "work_dir": str(work_dir),
        "out_dir": str(out_dir),
        "source_before": {
            "files": len(source_before),
            "bytes": sum(entry["bytes"] for entry in source_before.values()),
            "aggregate_sha256": source_before_fp,
        },
        "source_after": {
            "files": len(source_after),
            "bytes": sum(entry["bytes"] for entry in source_after.values()),
            "aggregate_sha256": source_after_fp,
            "state_identical": source_before == source_after,
        },
        "help": {"exit_code": help_run.returncode, "mentions_pack_only": "--pack-only" in help_run.stdout,
                 "mentions_no_listener": "without binding or listening" in help_run.stdout},
        "cold_pack_only": {
            "meta": {k: v for k, v in cold.items() if k not in ("stdout_text", "stderr_text")},
            "report": report,
            "stderr_mentions_listening": "listening on http" in cold["stderr_text"],
            "env_cache_dir_untouched": not env_cache_fresh.exists(),
            "entry_files": len(entry_after_cold),
            "entry_bytes": sum(entry["bytes"] for entry in entry_after_cold.values()),
            "manifest_copy": manifest_copy.name,
        },
        "reuse_pack_only": {
            "meta": {k: v for k, v in reuse.items() if k not in ("stdout_text", "stderr_text")},
            "report": reuse["report"],
            "entry_state_unchanged": entry_after_cold == entry_after_reuse,
        },
        "warm_service": {
            "command": warm["command"],
            "ready": warm["ready"],
            "saw_loading": warm["saw_loading"],
            "ready_ms": warm["ready_ms"],
            "exit_code": warm["exit_code"],
            "log": f"{prefix}.warm.log",
            "cases_file": f"{prefix}.warm.cases.json",
            "case_count": len(warm["cases"]),
            "all_passed": warm["all_passed"],
            "all_finite": warm["all_finite"],
            "all_norm_ok": warm["all_norm_ok"],
            "min_cosine": warm["min_cosine"],
            "max_abs_diff": warm["max_abs_diff"],
            "cases": warm["cases"],
            "entry_state_unchanged": entry_after_cold == entry_after_warm,
        },
        "negatives": negatives,
    }
    (out_dir / f"{prefix}.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "summary": str(out_dir / f"{prefix}.json"),
        "binary_sha256": summary["binary_sha256"],
        "cold_exit": cold["exit_code"],
        "cold_elapsed_ms": cold["elapsed_ms"],
        "cold_ever_connected": cold["ever_connected"],
        "cold_key": key,
        "cold_source_fingerprint": report.get("source_fingerprint"),
        "reuse_exit": reuse["exit_code"],
        "reuse_decision": (reuse["report"] or {}).get("cache_decision"),
        "reuse_compile_calls": (reuse["report"] or {}).get("compile_calls"),
        "reuse_entry_unchanged": summary["reuse_pack_only"]["entry_state_unchanged"],
        "warm_ready": warm["ready"],
        "warm_ready_ms": warm["ready_ms"],
        "warm_exit": warm["exit_code"],
        "warm_all_passed": warm["all_passed"],
        "warm_min_cosine": warm["min_cosine"],
        "warm_entry_unchanged": summary["warm_service"]["entry_state_unchanged"],
        "negatives_passed": all(item["passed"] for item in negatives),
        "source_state_identical": source_before == source_after,
        "source_before_fp": source_before_fp,
        "source_after_fp": source_after_fp,
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
