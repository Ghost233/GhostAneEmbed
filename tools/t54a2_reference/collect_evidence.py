#!/usr/bin/env python3
"""External acceptance collector for T54a2 cross-model multimodal context boundaries.

Drives the real ghost-ane-embed CLI/HTTP server only (never links private ANE
frameworks, never modifies read-only model dirs, never calls Python/ffmpeg inside
the engine runtime). Python is used strictly for external acceptance orchestration,
reference cosine checks, IORegistry snapshots, and Markdown/JSON evidence output.
"""

from __future__ import annotations

import argparse
import http.client
import json
import math
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def reserve_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def http_request(port: int, method: str, path: str, body: dict[str, Any] | None = None,
                 timeout: float = 600.0) -> tuple[int, str, float]:
    payload = None if body is None else json.dumps(body).encode("utf-8")
    headers = {} if payload is None else {
        "Content-Type": "application/json",
        "Content-Length": str(len(payload)),
    }
    t0 = time.perf_counter()
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request(method, path, body=payload, headers=headers)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        return resp.status, raw, (time.perf_counter() - t0) * 1000.0
    finally:
        conn.close()


def vector_stats(vec: list[float] | np.ndarray) -> tuple[bool, float]:
    arr = np.asarray(vec, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0 or not np.all(np.isfinite(arr)):
        return False, float("nan")
    return True, float(np.linalg.norm(arr))


def cosine_sim(a: list[float] | np.ndarray, b: list[float] | np.ndarray) -> float:
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    if va.shape != vb.shape or va.size == 0:
        return float("nan")
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na == 0.0 or nb == 0.0 or not math.isfinite(na) or not math.isfinite(nb):
        return float("nan")
    return float(np.dot(va, vb) / (na * nb))


def max_abs_diff(a: list[float] | np.ndarray, b: list[float] | np.ndarray) -> float:
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    if va.shape != vb.shape or va.size == 0:
        return float("nan")
    return float(np.max(np.abs(va - vb)))


def capture_ioreg(cls_name: str, out_path: Path) -> dict[str, Any]:
    proc = subprocess.run(
        ["ioreg", "-l", "-w0", "-r", "-c", cls_name],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    out_path.write_text(proc.stdout, encoding="utf-8")
    return {
        "class": cls_name,
        "exit_code": proc.returncode,
        "bytes": len(proc.stdout.encode("utf-8")),
        "path": str(out_path.relative_to(REPO_ROOT)) if out_path.is_relative_to(REPO_ROOT) else str(out_path),
    }


def link_or_copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def link_or_copy_entry(src: Path, dst: Path) -> None:
    if src.is_dir():
        dst.mkdir(parents=True, exist_ok=True)
        for item in src.rglob("*"):
            rel = item.relative_to(src)
            target = dst / rel
            if item.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            elif item.is_file():
                link_or_copy_file(item, target)
    else:
        link_or_copy_file(src, dst)


def materialize_gemma_model_both(vision_dir: Path, audio_dir: Path, dst_dir: Path) -> Path:
    dst_dir.mkdir(parents=True, exist_ok=True)
    for name in (
        "EmbeddingGemma2Text.mlpackage",
        "embeddings.bf16",
        "tokenizer.json",
        "EmbeddingGemma2Vision.mlpackage",
        "position_embeddings.f16",
    ):
        link_or_copy_entry(vision_dir / name, dst_dir / name)
    link_or_copy_entry(audio_dir / "EmbeddingGemma2Audio.mlpackage", dst_dir / "EmbeddingGemma2Audio.mlpackage")
    return dst_dir


class ManagedServer:
    def __init__(self, exe: Path, model_dir: Path, cache_dir: Path, home_dir: Path, tmp_dir: Path,
                 extra_args: list[str], log_path: Path, ready_timeout: float = 600.0):
        self.exe = exe
        self.model_dir = model_dir
        self.cache_dir = cache_dir
        self.home_dir = home_dir
        self.tmp_dir = tmp_dir
        self.extra_args = extra_args
        self.log_path = log_path
        self.ready_timeout = ready_timeout
        self.port = reserve_port()
        self.proc: subprocess.Popen[bytes] | None = None
        self.log_file: Any = None
        self.stdout_path = log_path.with_suffix(".stdout")
        self.stdout_file: Any = None
        self.ready_ms: float = 0.0
        self.exit_code: int | None = None

    def __enter__(self) -> "ManagedServer":
        self.home_dir.mkdir(parents=True, exist_ok=True)
        (self.home_dir / "Library" / "Caches").mkdir(parents=True, exist_ok=True)
        self.tmp_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ)
        env.update({
            "HOME": str(self.home_dir),
            "CFFIXED_USER_HOME": str(self.home_dir),
            "TMPDIR": str(self.tmp_dir),
        })
        env.pop("GHOSTANE_ANE_LIBRARY_PATH", None)
        cmd = [
            str(self.exe),
            "-m", str(self.model_dir),
            "--host", "127.0.0.1",
            "--port", str(self.port),
            "--cache-dir", str(self.cache_dir),
            *self.extra_args,
        ]
        for attempt in range(2):
            self.port = reserve_port()
            cmd[cmd.index("--port") + 1] = str(self.port)
            self.log_file = open(self.log_path, "wb")
            self.stdout_file = open(self.stdout_path, "wb")
            t0 = time.perf_counter()
            self.proc = subprocess.Popen(cmd, stdout=self.stdout_file, stderr=self.log_file, env=env)
            deadline = t0 + self.ready_timeout
            early_rc = None
            while time.perf_counter() < deadline:
                if self.proc.poll() is not None:
                    early_rc = self.proc.returncode
                    break
                try:
                    st, body, _ = http_request(self.port, "GET", "/health", timeout=5.0)
                    if st == 200 and "ok" in body:
                        self.ready_ms = (time.perf_counter() - t0) * 1000.0
                        return self
                except OSError:
                    pass
                time.sleep(0.1)
            if early_rc is not None:
                self.log_file.close(); self.log_file = None
                self.stdout_file.close(); self.stdout_file = None
                txt = self.log_text()
                if attempt == 0 and "Failed to construct compute plan" in txt:
                    time.sleep(3.0)
                    continue
                raise RuntimeError(f"server exited early rc={early_rc} log={self.log_path}")
            raise RuntimeError(f"server readiness timeout after {self.ready_timeout}s log={self.log_path}")
        raise RuntimeError(f"server failed after retry log={self.log_path}")

    def __exit__(self, exc_type, exc, tb) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.send_signal(signal.SIGTERM)
            try:
                self.exit_code = self.proc.wait(timeout=20.0)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.exit_code = self.proc.wait(timeout=10.0)
        elif self.proc is not None:
            self.exit_code = self.proc.returncode
        if self.log_file is not None:
            self.log_file.close()
        if self.stdout_file is not None:
            self.stdout_file.close()
        # Give macOS ANE/CoreML daemon a brief settle before the next server starts.
        time.sleep(1.5)

    def log_text(self) -> str:
        return self.log_path.read_text(encoding="utf-8", errors="replace") if self.log_path.exists() else ""

    def get_props(self) -> tuple[int, dict[str, Any]]:
        st, raw, _ = http_request(self.port, "GET", "/props", timeout=15.0)
        return st, (json.loads(raw) if st == 200 else {"raw": raw})

    def embed(self, payload: dict[str, Any], timeout: float = 600.0) -> tuple[int, dict[str, Any], str, float]:
        st, raw, ms = http_request(self.port, "POST", "/v1/embeddings", payload, timeout=timeout)
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            obj = {}
        return st, obj, raw, ms


class Recorder:
    def __init__(self) -> None:
        self.checks: list[dict[str, Any]] = []

    def record(self, check_id: str, model: str, scenario: str, inp: str, expected: str,
               actual: str, passed: bool, details: dict[str, Any] | None = None) -> bool:
        entry: dict[str, Any] = {
            "id": check_id,
            "model": model,
            "scenario": scenario,
            "input": inp,
            "expected": expected,
            "actual": actual,
            "status": "PASS" if passed else "FAIL",
        }
        if details:
            entry["details"] = details
        self.checks.append(entry)
        tag = "PASS" if passed else "FAIL"
        print(f"[{tag}] {check_id}: {actual}")
        return passed

    def summary(self) -> dict[str, int]:
        passed = sum(1 for c in self.checks if c["status"] == "PASS")
        failed = len(self.checks) - passed
        return {"total": len(self.checks), "passed": passed, "failed": failed}


def extract_embed(obj: dict[str, Any]) -> tuple[list[float], dict[str, Any]]:
    data = obj.get("data") or []
    item = data[0] if data else {}
    vec = item.get("embedding") or []
    usage = obj.get("usage") or {}
    meta = {
        "prompt_tokens": usage.get("prompt_tokens"),
        "total_tokens": usage.get("total_tokens"),
        "function": obj.get("function"),
        "bucket_tokens": obj.get("bucket_tokens"),
        "truncated": obj.get("truncated") if "truncated" in obj else item.get("truncated"),
        "original_tokens": obj.get("original_tokens") if "original_tokens" in obj else item.get("original_tokens"),
        "evaluated_tokens": item.get("evaluated_tokens"),
        "chunks": item.get("chunks"),
        "dim": len(vec),
    }
    return vec, meta


def check_ok_ref(rec: Recorder, check_id: str, model: str, scenario: str, inp: str,
                 server: ManagedServer, payload: dict[str, Any], expected_dim: int,
                 expected_prompt_tokens: int, expected_original_tokens: int,
                 expected_truncated: bool, ref_vec: list[float] | np.ndarray | None = None,
                 min_cos: float = 0.999, expected_function: str | None = None,
                 expected_bucket_tokens: int | None = None, expected_chunks: int | None = None,
                 timeout: float = 600.0) -> tuple[bool, list[float], dict[str, Any]]:
    st, obj, raw, ms = server.embed(payload, timeout=timeout)
    if st != 200:
        rec.record(check_id, model, scenario, inp,
                   f"HTTP 200; prompt={expected_prompt_tokens} orig={expected_original_tokens} trunc={expected_truncated}",
                   f"HTTP {st} body={raw[:260]}", False, {"latency_ms": round(ms, 2)})
        return False, [], {}
    vec, meta = extract_embed(obj)
    ok_vec, norm = vector_stats(vec)
    cos = cosine_sim(vec, ref_vec) if (ok_vec and ref_vec is not None) else None
    # WeMM uses bf16_prefix rounding after L2 norm (official ref norms vary up to ~3e-3);
    # Gemma emits FP32 L2-normalized vectors.
    norm_tol = 1e-2 if expected_chunks is not None else 1e-3
    checks = [
        ok_vec,
        meta["dim"] == expected_dim,
        ok_vec and abs(norm - 1.0) <= norm_tol,
        meta["prompt_tokens"] == expected_prompt_tokens,
        meta["total_tokens"] == expected_prompt_tokens,
        meta["original_tokens"] == expected_original_tokens,
        meta["truncated"] is expected_truncated,
    ]
    if expected_function is not None:
        checks.append(meta["function"] == expected_function)
    if expected_bucket_tokens is not None:
        checks.append(meta["bucket_tokens"] == expected_bucket_tokens)
    if expected_chunks is not None:
        checks.append(meta["chunks"] == expected_chunks)
    if ref_vec is not None:
        checks.append(cos is not None and math.isfinite(cos) and cos >= min_cos)
    passed = all(checks)
    exp_parts = [f"HTTP 200; dim={expected_dim}; usage={expected_prompt_tokens}; orig={expected_original_tokens}; trunc={expected_truncated}"]
    if expected_function is not None:
        exp_parts.append(f"fn={expected_function}({expected_bucket_tokens})")
    if expected_chunks is not None:
        exp_parts.append(f"chunks={expected_chunks}")
    if ref_vec is not None:
        exp_parts.append(f"cos>={min_cos}")
    act_parts = [f"HTTP 200; dim={meta['dim']}; norm={norm:.6f}; usage={meta['prompt_tokens']}; orig={meta['original_tokens']}; trunc={meta['truncated']}"] 
    if meta["function"] is not None:
        act_parts.append(f"fn={meta['function']}({meta['bucket_tokens']})")
    if meta["chunks"] is not None:
        act_parts.append(f"chunks={meta['chunks']}")
    if cos is not None:
        act_parts.append(f"cos={cos:.8f}")
    act_parts.append(f"ms={ms:.1f}")
    details = {**meta, "norm": round(norm, 7), "latency_ms": round(ms, 2)}
    if cos is not None:
        details["cosine_vs_ref"] = round(cos, 8)
    rec.record(check_id, model, scenario, inp, "; ".join(exp_parts), "; ".join(act_parts), passed, details)
    return passed, vec, meta


def check_400_and_recover(rec: Recorder, check_id: str, model: str, scenario: str, inp: str,
                          server: ManagedServer, bad_payload: dict[str, Any],
                          must_contain: list[str], recovery_payload: dict[str, Any],
                          recovery_ref_vec: list[float] | np.ndarray, expected_dim: int,
                          expected_recovery_tokens: int) -> None:
    st, _, raw, ms = server.embed(bad_payload, timeout=120.0)
    missing = [s for s in must_contain if s not in raw]
    has_data = "\"data\"" in raw
    passed_400 = (st == 400 and not missing and not has_data)
    rec.record(
        check_id, model, scenario, inp,
        f"HTTP 400 without data; contains {must_contain}",
        f"HTTP {st}; has_data={has_data}; missing={missing}; body={raw[:260]}",
        passed_400, {"latency_ms": round(ms, 2), "http_status": st, "missing": missing},
    )
    rst, robj, rraw, rms = server.embed(recovery_payload, timeout=600.0)
    rvec, rmeta = extract_embed(robj) if rst == 200 else ([], {})
    rcos = cosine_sim(rvec, recovery_ref_vec) if rst == 200 else float("nan")
    rec_ok = (rst == 200 and len(rvec) == expected_dim and rmeta.get("prompt_tokens") == expected_recovery_tokens
              and math.isfinite(rcos) and rcos >= 0.999999)
    rec.record(
        check_id + "-RECOVER", model, scenario, "replay valid sample immediately after 400",
        f"HTTP 200; usage={expected_recovery_tokens}; cos>=0.999999 vs pre-error vector",
        f"HTTP {rst}; usage={rmeta.get('prompt_tokens')}; cos={rcos:.9f}; ms={rms:.1f}" if rst == 200 else f"HTTP {rst} body={rraw[:200]}",
        rec_ok, {"latency_ms": round(rms, 2), "cosine_vs_prev": round(rcos, 9) if math.isfinite(rcos) else None},
    )


def check_props(rec: Recorder, check_id: str, model: str, scenario: str, server: ManagedServer,
                expected_ctx: int, expected_max: int, expected_allow_truncate: bool) -> None:
    st, props = server.get_props()
    actual_ctx = props.get("context_length")
    actual_max = props.get("max_context_length")
    actual_trunc = props.get("allow_truncate")
    policy = props.get("truncation_policy")
    ok = (st == 200 and actual_ctx == expected_ctx and actual_max == expected_max and actual_trunc is expected_allow_truncate)
    rec.record(
        check_id, model, scenario, "GET /props",
        f"HTTP 200; context_length={expected_ctx}; max_context_length={expected_max}; allow_truncate={expected_allow_truncate}",
        f"HTTP {st}; context_length={actual_ctx}; max_context_length={actual_max}; allow_truncate={actual_trunc}; policy={policy}",
        ok, props if st == 200 else {"raw": str(props)[:200]},
    )


def check_equiv(rec: Recorder, check_id: str, model: str, scenario: str, inp: str,
                trunc_vec: list[float], direct_vec: list[float], tol_abs: float = 1e-5) -> None:
    if not trunc_vec or not direct_vec:
        rec.record(check_id, model, scenario, inp, f"max_abs<={tol_abs}; cos>=0.999999", "missing vector", False)
        return
    cos = cosine_sim(trunc_vec, direct_vec)
    mad = max_abs_diff(trunc_vec, direct_vec)
    ok = math.isfinite(cos) and math.isfinite(mad) and mad <= tol_abs and cos >= 0.999999
    rec.record(
        check_id, model, scenario, inp,
        f"max_abs<={tol_abs}; cos>=0.999999",
        f"max_abs={mad:.3e}; cos={cos:.9f}",
        ok, {"max_abs_diff": mad, "cosine": cos},
    )


def run_gemma_suite(args: argparse.Namespace, rec: Recorder, out_dir: Path, ioreg_info: list[dict[str, Any]],
                    logs_info: list[dict[str, Any]]) -> None:
    model_name = "embeddinggemma-2"
    model_dir = materialize_gemma_model_both(
        Path(args.gemma_vision_dir), Path(args.gemma_audio_dir),
        Path(args.tmp_dir) / "gemma-model-both",
    )
    cache_dir = Path(args.gemma_cache_dir)
    home_dir = Path(args.home_dir)
    tmp_dir = Path(args.tmp_dir)
    exe = Path(args.exe)

    # Load reference manifests
    long_ref = json.loads((REPO_ROOT / "tools/gemma_embedding_reference/references/google-embeddinggemma-2/long_cases.json").read_text())
    long_by_id = {c["id"]: c for c in long_ref["cases"]}
    shared_ref = json.loads((REPO_ROOT / "tools/gemma_shared_media_reference/references/google-embeddinggemma-2/shared_media_cases.json").read_text())
    shared_by_id = {c["id"]: c for c in shared_ref["cases"]}
    video_ref = json.loads((REPO_ROOT / "tools/gemma_video_reference/references/google-embeddinggemma-2/video_cases.json").read_text())
    video_by_id = {c["id"]: c for c in video_ref["cases"]}
    multi_ref = json.loads((REPO_ROOT / "tools/gemma_multi_image_reference/references/google-embeddinggemma-2/multi_image_cases.json").read_text())
    multi_by_id = {c["id"]: c for c in multi_ref["cases"]}

    img_dir = REPO_ROOT / "tools/gemma_multi_image_reference/images"
    aud_dir = REPO_ROOT / "tools/gemma_audio_reference/audio"
    vid_dir = REPO_ROOT / "tools/gemma_video_reference/videos"
    shared_vid_dir = REPO_ROOT / "tools/gemma_shared_media_reference/videos"

    def launch(tag: str, extra: list[str]) -> ManagedServer:
        lp = out_dir / f"{args.prefix}-gemma-{tag}.service.log"
        logs_info.append({"model": model_name, "scenario": tag, "path": str(lp.relative_to(REPO_ROOT)) if lp.is_relative_to(REPO_ROOT) else str(lp)})
        return ManagedServer(exe, model_dir, cache_dir, home_dir, tmp_dir, extra, lp, ready_timeout=600.0)

    # G1: text -c 64 exact-fit + +1 over-limit
    c64 = long_by_id["embed_64-upper-64"]
    c65 = long_by_id["embed_128-lower-65"]
    with launch("text-c64", ["-c", "64"]) as srv:
        check_props(rec, "GEMMA-TEXT-C64-PROPS", model_name, "text-c64", srv, 64, 8192, False)
        _, v64, _ = check_ok_ref(
            rec, "GEMMA-TEXT-64-EXACT", model_name, "text-c64", "embed_64-upper-64 (64 tokens)",
            srv, {"input": c64["input"], "input_type": "raw"}, 768, 64, 64, False,
            ref_vec=c64["embedding"], expected_function="embed_64", expected_bucket_tokens=64,
        )
        check_400_and_recover(
            rec, "GEMMA-TEXT-65-OVER-400", model_name, "text-c64", "embed_128-lower-65 (65 tokens) under -c 64",
            srv, {"input": c65["input"], "input_type": "raw"}, ["too long", "65", "64", "--allow-truncate"],
            {"input": c64["input"], "input_type": "raw"}, v64, 768, 64,
        )

    # G2: text -c 64 --allow-truncate
    with launch("text-c64-trunc", ["-c", "64", "--allow-truncate"]) as srv:
        check_props(rec, "GEMMA-TEXT-C64T-PROPS", model_name, "text-c64-trunc", srv, 64, 8192, True)
        check_ok_ref(
            rec, "GEMMA-TEXT-65-TRUNC-64", model_name, "text-c64-trunc", "embed_128-lower-65 truncated to 64",
            srv, {"input": c65["input"], "input_type": "raw"}, 768, 64, 65, True,
            ref_vec=c64["embedding"], expected_function="embed_64", expected_bucket_tokens=64,
        )

    # G3: shared image+audio+text -c 290 exact-fit + 291 over-limit + video-282 sanity
    ia_full = shared_by_id["image-audio-text-full"]
    ia_full_body = {"input": {"text": ia_full["text"], "image": str(img_dir / ia_full["image_file"]), "audio": str(aud_dir / ia_full["audio_file"])}}
    ia_over_body = {"input": {"text": ia_full["text"] + " five", "image": str(img_dir / ia_full["image_file"]), "audio": str(aud_dir / ia_full["audio_file"])}}
    with launch("shared-c290", ["-c", "290"]) as srv:
        check_props(rec, "GEMMA-SHARED-C290-PROPS", model_name, "shared-c290", srv, 290, 8192, False)
        _, via_full, _ = check_ok_ref(
            rec, "GEMMA-SHARED-290-EXACT", model_name, "shared-c290", "image-audio-text-full (290 rows)",
            srv, ia_full_body, 768, 290, 290, False,
            ref_vec=ia_full["mrl_embeddings"]["768"], expected_function="embed_512", expected_bucket_tokens=512,
        )
        check_400_and_recover(
            rec, "GEMMA-SHARED-291-OVER-400", model_name, "shared-c290", "image-audio-text-full +1 word (291 rows) under -c 290",
            srv, ia_over_body, ["too long", "291", "290", "--allow-truncate", "never truncated"],
            ia_full_body, via_full, 768, 290,
        )
        ioreg_info.append(capture_ioreg("H1xANELoadBalancer", out_dir / f"{args.prefix}-ane-ioreg-gemma-H1xANELoadBalancer.txt"))
        ioreg_info.append(capture_ioreg("H11ANEIn", out_dir / f"{args.prefix}-ane-ioreg-gemma-H11ANEIn.txt"))

    # G4: shared image+audio+text -c 283 --allow-truncate (bare protected + JPEG/speech protected overflow)
    ia_bare = shared_by_id["image-audio-protected-only"]
    ia_bare_body = {"input": {"image": str(img_dir / ia_bare["image_file"]), "audio": str(aud_dir / ia_bare["audio_file"])}}
    ia_heavy_body = {"input": {"image": str(img_dir / "vision_landscape_320x180.jpg"), "audio": str(aud_dir / "speech.wav")}}
    with launch("shared-c283-trunc", ["-c", "283", "--allow-truncate"]) as srv:
        check_props(rec, "GEMMA-SHARED-C283T-PROPS", model_name, "shared-c283-trunc", srv, 283, 8192, True)
        _, v_ia_trunc, _ = check_ok_ref(
            rec, "GEMMA-SHARED-290-TRUNC-283", model_name, "shared-c283-trunc", "image-audio-text-full truncated to 283 protected rows",
            srv, ia_full_body, 768, 283, 290, True,
            ref_vec=ia_bare["mrl_embeddings"]["768"], expected_function="embed_512", expected_bucket_tokens=512,
        )
        _, v_ia_direct, _ = check_ok_ref(
            rec, "GEMMA-SHARED-283-DIRECT", model_name, "shared-c283-trunc", "direct bare image+audio (283 rows)",
            srv, ia_bare_body, 768, 283, 283, False,
            ref_vec=ia_bare["mrl_embeddings"]["768"], expected_function="embed_512", expected_bucket_tokens=512,
        )
        check_equiv(rec, "GEMMA-SHARED-283-EQUIV", model_name, "shared-c283-trunc",
                    "truncated 290->283 vs direct bare 283", v_ia_trunc, v_ia_direct)
        check_400_and_recover(
            rec, "GEMMA-SHARED-PROTECTED-OVER-400", model_name, "shared-c283-trunc",
            "landscape JPEG + speech.wav under -c 283 --allow-truncate (protected media > 283)",
            srv, ia_heavy_body, ["283", "never truncated"],
            ia_bare_body, v_ia_direct, 768, 283,
        )

    # G5: video -c 281 over-limit (282 > 281) and G6: video -c 276 --allow-truncate (282 -> 276 == video-short-only)
    vid_text = video_by_id["video-short-text-appended"]
    vid_only = video_by_id["video-short-only"]
    vid_text_body = {"input": {"text": vid_text["text"], "video": str(vid_dir / vid_text["video_file"])}}
    vid_only_body = {"input": {"video": str(vid_dir / vid_only["video_file"])}}
    with launch("video-c281", ["-c", "281"]) as srv:
        check_props(rec, "GEMMA-VIDEO-C281-PROPS", model_name, "video-c281", srv, 281, 8192, False)
        _, v_vid_only, _ = check_ok_ref(
            rec, "GEMMA-VIDEO-276-WITHIN", model_name, "video-c281", "video-short-only (276 rows) under -c 281",
            srv, vid_only_body, 768, 276, 276, False,
            ref_vec=vid_only["mrl_embeddings"]["768"], expected_function="embed_512", expected_bucket_tokens=512,
        )
        check_400_and_recover(
            rec, "GEMMA-VIDEO-282-OVER-400", model_name, "video-c281", "video-short-text-appended (282 rows) under -c 281",
            srv, vid_text_body, ["too long", "282", "281", "--allow-truncate", "never truncated"],
            vid_only_body, v_vid_only, 768, 276,
        )
    with launch("video-c276-trunc", ["-c", "276", "--allow-truncate"]) as srv:
        _, v_vid_trunc, _ = check_ok_ref(
            rec, "GEMMA-VIDEO-282-TRUNC-276", model_name, "video-c276-trunc", "video-short-text-appended truncated to 276 protected rows",
            srv, vid_text_body, 768, 276, 282, True,
            ref_vec=vid_only["mrl_embeddings"]["768"], expected_function="embed_512", expected_bucket_tokens=512,
        )
        _, v_vid_direct, _ = check_ok_ref(
            rec, "GEMMA-VIDEO-276-DIRECT", model_name, "video-c276-trunc", "direct video-short-only (276 rows)",
            srv, vid_only_body, 768, 276, 276, False,
            ref_vec=vid_only["mrl_embeddings"]["768"], expected_function="embed_512", expected_bucket_tokens=512,
        )
        check_equiv(rec, "GEMMA-VIDEO-276-EQUIV", model_name, "video-c276-trunc",
                    "truncated 282->276 vs direct video-short-only", v_vid_trunc, v_vid_direct)
    with launch("video-c275-trunc", ["-c", "275", "--allow-truncate"]) as srv:
        # video-short-only requires 276 protected rows > 275; text-only recovery stays healthy.
        _, v_txt_ok, _ = check_ok_ref(
            rec, "GEMMA-VIDEO-C275T-TEXT-BASE", model_name, "video-c275-trunc", "embed_64-upper-64 baseline under -c 275",
            srv, {"input": c64["input"], "input_type": "raw"}, 768, 64, 64, False,
            ref_vec=c64["embedding"], expected_function="embed_64", expected_bucket_tokens=64,
        )
        check_400_and_recover(
            rec, "GEMMA-VIDEO-275-PROTECTED-OVER-400", model_name, "video-c275-trunc",
            "video-short-only (276 protected rows) under -c 275 --allow-truncate",
            srv, vid_only_body, ["275", "276", "never truncated"],
            {"input": c64["input"], "input_type": "raw"}, v_txt_ok, 768, 64,
        )

    # G7: Gemma ordered multi-image (exercises our embed_images fix!)
    mi = multi_by_id["flat-two-image-interleaved"]
    mi_body = {"input": [
        {"text": "before"},
        {"image": str(img_dir / mi["image_files"][0])},
        {"text": "middle"},
        {"image": str(img_dir / mi["image_files"][1])},
        {"text": "after"},
    ]}
    mi_no_after_body = {"input": [
        {"text": "before"},
        {"image": str(img_dir / mi["image_files"][0])},
        {"text": "middle"},
        {"image": str(img_dir / mi["image_files"][1])},
    ]}
    mi_bare_body = {"input": [
        {"image": str(img_dir / mi["image_files"][0])},
        {"image": str(img_dir / mi["image_files"][1])},
    ]}
    with launch("multi-c531", ["-c", "531"]) as srv:
        check_props(rec, "GEMMA-MULTI-C531-PROPS", model_name, "multi-c531", srv, 531, 8192, False)
        check_ok_ref(
            rec, "GEMMA-MULTI-531-EXACT", model_name, "multi-c531", "flat-two-image-interleaved (531 rows)",
            srv, mi_body, 768, 531, 531, False,
            ref_vec=mi["mrl_embeddings"]["768"], expected_function="embed_768", expected_bucket_tokens=768,
        )
    with launch("multi-c530", ["-c", "530"]) as srv:
        _, v_mi_no_after, _ = check_ok_ref(
            rec, "GEMMA-MULTI-530-WITHIN", model_name, "multi-c530", "flat-two-image without after (530 rows) under -c 530",
            srv, mi_no_after_body, 768, 530, 530, False, expected_function="embed_768", expected_bucket_tokens=768,
        )
        check_400_and_recover(
            rec, "GEMMA-MULTI-531-OVER-400", model_name, "multi-c530", "flat-two-image-interleaved (531 rows) under -c 530",
            srv, mi_body, ["too long", "531", "530", "--allow-truncate", "never truncated"],
            mi_no_after_body, v_mi_no_after, 768, 530,
        )
    with launch("multi-c530-trunc", ["-c", "530", "--allow-truncate"]) as srv:
        _, v_mi_trunc530, _ = check_ok_ref(
            rec, "GEMMA-MULTI-531-TRUNC-530", model_name, "multi-c530-trunc", "flat-two-image-interleaved truncated to 530 rows",
            srv, mi_body, 768, 530, 531, True, expected_function="embed_768", expected_bucket_tokens=768,
        )
        check_equiv(rec, "GEMMA-MULTI-530-EQUIV", model_name, "multi-c530-trunc",
                    "truncated 531->530 vs direct without after", v_mi_trunc530, v_mi_no_after)
    with launch("multi-c526-trunc", ["-c", "526", "--allow-truncate"]) as srv:
        check_ok_ref(
            rec, "GEMMA-MULTI-531-TRUNC-526", model_name, "multi-c526-trunc", "flat-two-image-interleaved truncated to 526 protected rows",
            srv, mi_body, 768, 526, 531, True, expected_function="embed_768", expected_bucket_tokens=768,
        )
        # Note: bare two-image array renders a space separator between <|image|> markers (527 rows),
        # so under -c 526 --allow-truncate the single unprotected space token is dropped to 526.
        check_ok_ref(
            rec, "GEMMA-MULTI-526-BARE-ARRAY", model_name, "multi-c526-trunc", "bare two-image array (527 rows with separator) under -c 526 --allow-truncate",
            srv, mi_bare_body, 768, 526, 527, True, expected_function="embed_768", expected_bucket_tokens=768,
        )
    with launch("multi-c525-trunc", ["-c", "525", "--allow-truncate"]) as srv:
        _, v_txt_ok2, _ = check_ok_ref(
            rec, "GEMMA-MULTI-C525T-TEXT-BASE", model_name, "multi-c525-trunc", "embed_64-upper-64 baseline under -c 525",
            srv, {"input": c64["input"], "input_type": "raw"}, 768, 64, 64, False,
            ref_vec=c64["embedding"], expected_function="embed_64", expected_bucket_tokens=64,
        )
        check_400_and_recover(
            rec, "GEMMA-MULTI-525-PROTECTED-OVER-400", model_name, "multi-c525-trunc",
            "flat-two-image-interleaved (526 protected rows) under -c 525 --allow-truncate",
            srv, mi_body, ["525", "526", "never truncated"],
            {"input": c64["input"], "input_type": "raw"}, v_txt_ok2, 768, 64,
        )

    # G8: Gemma default -c 0 long sequences + text 8192/8302 overflow
    c8192 = long_by_id["winl8192_b512-upper-8192"]
    ov = long_ref["overflow"]
    ia_long = shared_by_id["image-audio-long-text"]
    vid_long = video_by_id["video-long-uniform-overflow"]
    mi_b512 = multi_by_id["bucket-512-upper"]
    with launch("long-default", ["-c", "0"]) as srv:
        check_props(rec, "GEMMA-LONG-PROPS", model_name, "long-default", srv, 8192, 8192, False)
        b512_segs = mi_b512["prompt"].split("<|image|>")
        b512_input = [
            {"image": str(img_dir / mi_b512["image_files"][0])},
            {"text": b512_segs[1][1:-1]},
            {"image": str(img_dir / mi_b512["image_files"][1])},
        ]
        check_ok_ref(
            rec, "GEMMA-LONG-MULTI-512", model_name, "long-default", "bucket-512-upper (512 rows, 2 wide images)",
            srv, {"input": b512_input},
            768, 512, 512, False, ref_vec=mi_b512["mrl_embeddings"]["768"],
            expected_function="embed_512", expected_bucket_tokens=512,
        )
        check_ok_ref(
            rec, "GEMMA-LONG-SHARED-1304", model_name, "long-default", "image-audio-long-text (1304 rows, winp1536_b512)",
            srv, {"input": {"text": ia_long["text"], "image": str(img_dir / ia_long["image_file"]), "audio": str(aud_dir / ia_long["audio_file"])}},
            768, 1304, 1304, False, ref_vec=ia_long["mrl_embeddings"]["768"],
            expected_function="winp1536_b512", expected_bucket_tokens=1536,
        )
        check_ok_ref(
            rec, "GEMMA-LONG-VIDEO-3938", model_name, "long-default", "video-long-uniform-overflow (3938 rows, 32 frames, winl4096_b512)",
            srv, {"input": {"video": str(vid_dir / vid_long["video_file"])}},
            768, 3938, 3938, False, ref_vec=vid_long["mrl_embeddings"]["768"],
            expected_function="winl4096_b512", expected_bucket_tokens=4096,
        )
        _, v8192, _ = check_ok_ref(
            rec, "GEMMA-LONG-TEXT-8192", model_name, "long-default", "winl8192_b512-upper-8192 (8192 tokens)",
            srv, {"input": c8192["input"], "input_type": "raw"}, 768, 8192, 8192, False,
            ref_vec=c8192["embedding"], expected_function="winl8192_b512", expected_bucket_tokens=8192,
        )
        check_400_and_recover(
            rec, "GEMMA-LONG-TEXT-8302-OVER-400", model_name, "long-default", "overflow 8302 tokens under -c 8192",
            srv, {"input": ov["input"], "input_type": "raw"}, ["too long", "8302", "8192", "--allow-truncate"],
            {"input": c8192["input"], "input_type": "raw"}, v8192, 768, 8192,
        )

    with launch("long-trunc", ["-c", "0", "--allow-truncate"]) as srv:
        check_props(rec, "GEMMA-LONGT-PROPS", model_name, "long-trunc", srv, 8192, 8192, True)
        tr = ov["truncation"]
        check_ok_ref(
            rec, "GEMMA-LONG-TEXT-8302-TRUNC-8192", model_name, "long-trunc", "overflow 8302 truncated to 8192",
            srv, {"input": ov["input"], "input_type": "raw"}, 768, 8192, 8302, True,
            ref_vec=tr["embedding"], expected_function="winl8192_b512", expected_bucket_tokens=8192,
        )


def resolve_wemm_interleave_input(case: dict[str, Any], img_dir: Path, aud_dir: Path) -> list[dict[str, str]]:
    tmpl = case["http_input_template"]
    media = case["media"]
    mi = 0
    out: list[dict[str, str]] = []
    for part in tmpl:
        if "text" in part:
            out.append({"text": part["text"]})
        elif "image" in part:
            out.append({"image": str(img_dir / media[mi]["file"])})
            mi += 1
        elif "audio" in part:
            out.append({"audio": str(aud_dir / media[mi]["file"])})
            mi += 1
    return out


def run_wemm_suite(args: argparse.Namespace, rec: Recorder, out_dir: Path, ioreg_info: list[dict[str, Any]],
                   logs_info: list[dict[str, Any]]) -> None:
    model_name = "WeMM-Embedding-Omni-0.9B"
    model_dir = Path(args.wemm_model_dir)
    cache_dir = Path(args.wemm_cache_dir)
    home_dir = Path(args.home_dir)
    tmp_dir = Path(args.tmp_dir)
    exe = Path(args.exe)

    # References
    t24_cases = {c["id"]: c for c in json.loads((REPO_ROOT / "tools/t24_reference/cases/long-text.json").read_text())["cases"]}
    t24_vecs = np.load(REPO_ROOT / "tools/t24_reference/references/WeMM-Embedding-Omni-0.9B-long-text/vectors.npz")

    vis_root = REPO_ROOT / "tools/wemm_vision_reference"
    vis_cases = {c["id"]: c for c in json.loads((vis_root / "references/WeMM-Embedding-Omni-0.9B-vision/manifest.json").read_text())["cases"]}
    aud_root = REPO_ROOT / "tools/wemm_audio_reference"
    aud_cases = {c["id"]: c for c in json.loads((aud_root / "references/WeMM-Embedding-Omni-0.9B-audio/manifest.json").read_text())["cases"]}
    vid_root = REPO_ROOT / "tools/wemm_video_reference"
    vid_cases = {c["id"]: c for c in json.loads((vid_root / "references/WeMM-Embedding-Omni-0.9B-video/manifest.json").read_text())["cases"]}
    va_root = REPO_ROOT / "tools/wemm_video_audio_reference"
    va_cases = {c["id"]: c for c in json.loads((va_root / "references/WeMM-Embedding-Omni-0.9B-video-audio/manifest.json").read_text())["cases"]}
    il_root = REPO_ROOT / "tools/wemm_interleave_reference"
    il_cases = {c["id"]: c for c in json.loads((il_root / "references/WeMM-Embedding-Omni-0.9B-interleave/manifest.json").read_text())["cases"]}

    def load_npz_final(path: Path) -> np.ndarray:
        return np.load(path)["final"]

    def launch(tag: str, extra: list[str]) -> ManagedServer:
        lp = out_dir / f"{args.prefix}-wemm-{tag}.service.log"
        logs_info.append({"model": model_name, "scenario": tag, "path": str(lp.relative_to(REPO_ROOT)) if lp.is_relative_to(REPO_ROOT) else str(lp)})
        return ManagedServer(exe, model_dir, cache_dir, home_dir, tmp_dir, extra, lp, ready_timeout=420.0)

    # W1: text -c 64 & --allow-truncate
    t64 = t24_cases["text-64"]
    t65 = t24_cases["text-65"]
    t64_ref = t24_vecs["text-64__1024"]
    t65_tr_ref = t24_vecs["text-65-truncated-64__1024"]
    with launch("text-c64", ["-c", "64"]) as srv:
        check_props(rec, "WEMM-TEXT-C64-PROPS", model_name, "text-c64", srv, 64, 32768, False)
        _, v64, _ = check_ok_ref(
            rec, "WEMM-TEXT-64-EXACT", model_name, "text-c64", "text-64 (64 tokens)",
            srv, {"input": t64["text"]}, 1024, 64, 64, False, ref_vec=t64_ref, expected_chunks=1,
        )
        check_400_and_recover(
            rec, "WEMM-TEXT-65-OVER-400", model_name, "text-c64", "text-65 (65 tokens) under -c 64",
            srv, {"input": t65["text"]}, ["too long", "65", "64", "--allow-truncate"],
            {"input": t64["text"]}, v64, 1024, 64,
        )
    with launch("text-c64-trunc", ["-c", "64", "--allow-truncate"]) as srv:
        check_props(rec, "WEMM-TEXT-C64T-PROPS", model_name, "text-c64-trunc", srv, 64, 32768, True)
        check_ok_ref(
            rec, "WEMM-TEXT-65-TRUNC-64", model_name, "text-c64-trunc", "text-65 truncated to 64",
            srv, {"input": t65["text"]}, 1024, 64, 65, True, ref_vec=t65_tr_ref, expected_chunks=1,
        )

    # W2: image-wide-text-appended (177 total, 167 protected)
    im_c = vis_cases["image-wide-text-appended"]
    im_ref = load_npz_final(vis_root / "references/WeMM-Embedding-Omni-0.9B-vision/image-wide-text-appended.npz")
    im_body = {"input": {"image": str(vis_root / "images" / im_c["image"]), "text": im_c["http_input"]["text"]}}
    im_only_body = {"input": {"image": str(vis_root / "images" / im_c["image"])}}
    with launch("image-c177", ["-c", "177"]) as srv:
        check_props(rec, "WEMM-IMG-C177-PROPS", model_name, "image-c177", srv, 177, 32768, False)
        check_ok_ref(
            rec, "WEMM-IMG-177-EXACT", model_name, "image-c177", "image-wide-text-appended (177 tokens)",
            srv, im_body, 1024, 177, 177, False, ref_vec=im_ref, expected_chunks=3,
        )
    with launch("image-c176", ["-c", "176"]) as srv:
        _, v_im_only, _ = check_ok_ref(
            rec, "WEMM-IMG-166-WITHIN", model_name, "image-c176", "image-only (166 tokens, 2-token prefix) under -c 176",
            srv, im_only_body, 1024, 166, 166, False, expected_chunks=3,
        )
        check_400_and_recover(
            rec, "WEMM-IMG-177-OVER-400", model_name, "image-c176", "image-wide-text-appended (177 tokens) under -c 176",
            srv, im_body, ["too long", "177", "176", "--allow-truncate", "never truncated"],
            im_only_body, v_im_only, 1024, 166,
        )
    with launch("image-c167-trunc", ["-c", "167", "--allow-truncate"]) as srv:
        check_ok_ref(
            rec, "WEMM-IMG-177-TRUNC-167", model_name, "image-c167-trunc", "image-wide-text-appended truncated to 167 protected tokens (3-token prefix)",
            srv, im_body, 1024, 167, 177, True, expected_chunks=3,
        )
    with launch("image-c166-trunc", ["-c", "166", "--allow-truncate"]) as srv:
        check_400_and_recover(
            rec, "WEMM-IMG-166-PROTECTED-OVER-400", model_name, "image-c166-trunc",
            "image-wide-text-appended (167 protected tokens) under -c 166 --allow-truncate",
            srv, im_body, ["166", "167", "never truncated"],
            im_only_body, v_im_only, 1024, 166,
        )

    # W3: audio-text-then-appended (168 total, 162 protected)
    au_c = aud_cases["audio-text-then-appended"]
    au_ref = load_npz_final(aud_root / "references/WeMM-Embedding-Omni-0.9B-audio/audio-text-then-appended.npz")
    au_body = {"input": {"audio": str(aud_root / "audio" / au_c["audio"]), "text": au_c["http_input"]["text"]}}
    au_only_body = {"input": {"audio": str(aud_root / "audio" / au_c["audio"])}}
    with launch("audio-c168", ["-c", "168"]) as srv:
        check_ok_ref(
            rec, "WEMM-AUD-168-EXACT", model_name, "audio-c168", "audio-text-then-appended (168 tokens)",
            srv, au_body, 1024, 168, 168, False, ref_vec=au_ref, expected_chunks=3,
        )
    with launch("audio-c167", ["-c", "167"]) as srv:
        _, v_au_only, _ = check_ok_ref(
            rec, "WEMM-AUD-162-WITHIN", model_name, "audio-c167", "audio-only chord (162 tokens) under -c 167",
            srv, au_only_body, 1024, 162, 162, False, expected_chunks=3,
        )
        check_400_and_recover(
            rec, "WEMM-AUD-168-OVER-400", model_name, "audio-c167", "audio-text-then-appended (168 tokens) under -c 167",
            srv, au_body, ["too long", "168", "167", "--allow-truncate", "never truncated"],
            au_only_body, v_au_only, 1024, 162,
        )
    au_sp = aud_cases["audio-speech-only"]
    au_sp_arr = aud_cases["audio-array-first-then-text"]
    au_sp_ref = load_npz_final(aud_root / "references/WeMM-Embedding-Omni-0.9B-audio/audio-speech-only.npz")
    au_sp_body = {"input": {"audio": str(aud_root / "audio" / au_sp["audio"])}}
    au_sp_arr_body = {"input": [{"audio": str(aud_root / "audio" / au_sp_arr["audio"])}, {"text": au_sp_arr["http_input"][1]["text"]}]}
    with launch("audio-c163-trunc", ["-c", "163", "--allow-truncate"]) as srv:
        check_ok_ref(
            rec, "WEMM-AUD-168-TRUNC-163", model_name, "audio-c163-trunc", "audio-text-then-appended truncated to 163 protected tokens (3-token prefix)",
            srv, au_body, 1024, 163, 168, True, expected_chunks=3,
        )
    with launch("audio-c162-trunc", ["-c", "162", "--allow-truncate"]) as srv:
        _, v_au_sp, _ = check_ok_ref(
            rec, "WEMM-AUD-SPEECH-162-DIRECT", model_name, "audio-c162-trunc", "direct audio-speech-only (162 tokens, 2-token prefix)",
            srv, au_sp_body, 1024, 162, 162, False, ref_vec=au_sp_ref, expected_chunks=3,
        )
        _, v_au_sp_tr, _ = check_ok_ref(
            rec, "WEMM-AUD-ARR-166-TRUNC-162", model_name, "audio-c162-trunc", "audio-array-first-then-text (166, 2-token prefix) truncated to 162",
            srv, au_sp_arr_body, 1024, 162, 166, True, ref_vec=au_sp_ref, expected_chunks=3,
        )
        check_equiv(rec, "WEMM-AUD-162-EQUIV", model_name, "audio-c162-trunc",
                    "truncated audio-first 166->162 vs direct audio-speech-only 162", v_au_sp_tr, v_au_sp)
        check_400_and_recover(
            rec, "WEMM-AUD-162-TEXTFIRST-PROTECTED-OVER-400", model_name, "audio-c162-trunc",
            "audio-text-then-appended (163 protected tokens w/ 3-token prefix) under -c 162 --allow-truncate",
            srv, au_body, ["162", "163", "never truncated"],
            au_sp_body, v_au_sp, 1024, 162,
        )
    with launch("audio-c161-trunc", ["-c", "161", "--allow-truncate"]) as srv:
        _, v_w_txt, _ = check_ok_ref(
            rec, "WEMM-AUD-C161T-TEXT-BASE", model_name, "audio-c161-trunc", "text-64 baseline under -c 161",
            srv, {"input": t64["text"]}, 1024, 64, 64, False, ref_vec=t64_ref, expected_chunks=1,
        )
        check_400_and_recover(
            rec, "WEMM-AUD-161-PROTECTED-OVER-400", model_name, "audio-c161-trunc",
            "audio-only chord (162 protected tokens) under -c 161 --allow-truncate",
            srv, au_only_body, ["161", "162", "never truncated"],
            {"input": t64["text"]}, v_w_txt, 1024, 64,
        )

    # W4: video-mp4-text-appended (72 total, 66 protected)
    vd_t = vid_cases["video-mp4-text-appended"]
    vd_o = vid_cases["video-mp4-only"]
    vd_t_ref = load_npz_final(vid_root / "references/WeMM-Embedding-Omni-0.9B-video/video-mp4-text-appended.npz")
    vd_o_ref = load_npz_final(vid_root / "references/WeMM-Embedding-Omni-0.9B-video/video-mp4-only.npz")
    vd_t_body = {"input": {"video": str(vid_root / "videos" / vd_t["video"]), "text": vd_t["http_input"]["text"]}}
    vd_o_body = {"input": {"video": str(vid_root / "videos" / vd_o["video"])}}
    with launch("video-c72", ["-c", "72"]) as srv:
        check_ok_ref(
            rec, "WEMM-VID-72-EXACT", model_name, "video-c72", "video-mp4-text-appended (72 tokens)",
            srv, vd_t_body, 1024, 72, 72, False, ref_vec=vd_t_ref, expected_chunks=2,
        )
    with launch("video-c71", ["-c", "71"]) as srv:
        _, v_vd_o, _ = check_ok_ref(
            rec, "WEMM-VID-66-WITHIN", model_name, "video-c71", "video-mp4-only (66 tokens) under -c 71",
            srv, vd_o_body, 1024, 66, 66, False, ref_vec=vd_o_ref, expected_chunks=2,
        )
        check_400_and_recover(
            rec, "WEMM-VID-72-OVER-400", model_name, "video-c71", "video-mp4-text-appended (72 tokens) under -c 71",
            srv, vd_t_body, ["too long", "72", "71", "--allow-truncate", "never truncated"],
            vd_o_body, v_vd_o, 1024, 66,
        )
    vd_arr = vid_cases["video-mp4-array-video-first"]
    vd_arr_body = {"input": [{"video": str(vid_root / "videos" / vd_arr["video"])}, {"text": vd_arr["http_input"][1]["text"]}]}
    with launch("video-c67-trunc", ["-c", "67", "--allow-truncate"]) as srv:
        check_ok_ref(
            rec, "WEMM-VID-72-TRUNC-67", model_name, "video-c67-trunc", "video-mp4-text-appended truncated to 67 protected tokens (3-token prefix)",
            srv, vd_t_body, 1024, 67, 72, True, expected_chunks=2,
        )
    with launch("video-c66-trunc", ["-c", "66", "--allow-truncate"]) as srv:
        _, v_vd_arr_tr, _ = check_ok_ref(
            rec, "WEMM-VID-ARR-71-TRUNC-66", model_name, "video-c66-trunc", "video-mp4-array-video-first (71, 2-token prefix) truncated to 66",
            srv, vd_arr_body, 1024, 66, 71, True, ref_vec=vd_o_ref, expected_chunks=2,
        )
        check_equiv(rec, "WEMM-VID-66-EQUIV", model_name, "video-c66-trunc",
                    "truncated video-first 71->66 vs direct video-mp4-only 66", v_vd_arr_tr, v_vd_o)
        check_400_and_recover(
            rec, "WEMM-VID-66-TEXTFIRST-PROTECTED-OVER-400", model_name, "video-c66-trunc",
            "video-mp4-text-appended (67 protected tokens w/ 3-token prefix) under -c 66 --allow-truncate",
            srv, vd_t_body, ["66", "67", "never truncated"],
            vd_o_body, v_vd_o, 1024, 66,
        )
    with launch("video-c65-trunc", ["-c", "65", "--allow-truncate"]) as srv:
        _, v_w_txt, _ = check_ok_ref(
            rec, "WEMM-VID-C65T-TEXT-BASE", model_name, "video-c65-trunc", "text-64 baseline under -c 65",
            srv, {"input": t64["text"]}, 1024, 64, 64, False, ref_vec=t64_ref, expected_chunks=1,
        )
        check_400_and_recover(
            rec, "WEMM-VID-65-PROTECTED-OVER-400", model_name, "video-c65-trunc",
            "video-mp4-only (66 protected tokens) under -c 65 --allow-truncate",
            srv, vd_o_body, ["65", "66", "never truncated"],
            {"input": t64["text"]}, v_w_txt, 1024, 64,
        )

    # W5: joint video-audio (175 total, 168 protected)
    va_t = va_cases["video-motion-tone-joint-array-text-first"]
    va_o = va_cases["video-motion-tone-joint-only"]
    va_t_ref = load_npz_final(va_root / "references/WeMM-Embedding-Omni-0.9B-video-audio/video-motion-tone-joint-array-text-first.npz")
    va_o_ref = load_npz_final(va_root / "references/WeMM-Embedding-Omni-0.9B-video-audio/video-motion-tone-joint-only.npz")
    va_t_body = {"input": [
        {"text": va_t["http_input"][0]["text"]},
        {"video": str(va_root / "videos" / va_t["video"]), "use_audio_in_video": True},
    ]}
    va_o_body = {"input": {"video": str(va_root / "videos" / va_o["video"]), "use_audio_in_video": True}}
    with launch("va-c175", ["-c", "175"]) as srv:
        check_ok_ref(
            rec, "WEMM-VA-175-EXACT", model_name, "va-c175", "video-motion-tone-joint-array-text-first (175 tokens)",
            srv, va_t_body, 1024, 175, 175, False, ref_vec=va_t_ref, expected_chunks=3,
        )
    with launch("va-c174", ["-c", "174"]) as srv:
        _, v_va_o, _ = check_ok_ref(
            rec, "WEMM-VA-168-WITHIN", model_name, "va-c174", "video-motion-tone-joint-only (168 tokens) under -c 174",
            srv, va_o_body, 1024, 168, 168, False, ref_vec=va_o_ref, expected_chunks=3,
        )
        check_400_and_recover(
            rec, "WEMM-VA-175-OVER-400", model_name, "va-c174", "joint video-audio text-first (175 tokens) under -c 174",
            srv, va_t_body, ["too long", "175", "174", "--allow-truncate", "never truncated"],
            va_o_body, v_va_o, 1024, 168,
        )
    with launch("va-c169-trunc", ["-c", "169", "--allow-truncate"]) as srv:
        check_ok_ref(
            rec, "WEMM-VA-175-TRUNC-169", model_name, "va-c169-trunc", "joint video-audio truncated to 169 protected tokens (3-token prefix)",
            srv, va_t_body, 1024, 169, 175, True, expected_chunks=3,
        )
    with launch("va-c168-trunc", ["-c", "168", "--allow-truncate"]) as srv:
        check_400_and_recover(
            rec, "WEMM-VA-168-TEXTFIRST-PROTECTED-OVER-400", model_name, "va-c168-trunc",
            "joint video-audio text-first (169 protected tokens w/ 3-token prefix) under -c 168 --allow-truncate",
            srv, va_t_body, ["168", "169", "never truncated"],
            va_o_body, v_va_o, 1024, 168,
        )
    with launch("va-c167-trunc", ["-c", "167", "--allow-truncate"]) as srv:
        _, v_w_txt, _ = check_ok_ref(
            rec, "WEMM-VA-C167T-TEXT-BASE", model_name, "va-c167-trunc", "text-64 baseline under -c 167",
            srv, {"input": t64["text"]}, 1024, 64, 64, False, ref_vec=t64_ref, expected_chunks=1,
        )
        check_400_and_recover(
            rec, "WEMM-VA-167-PROTECTED-OVER-400", model_name, "va-c167-trunc",
            "joint video-audio only (168 protected tokens) under -c 167 --allow-truncate",
            srv, va_o_body, ["167", "168", "never truncated"],
            {"input": t64["text"]}, v_w_txt, 1024, 64,
        )

    # W6: interleaved image+audio+text (226 total, 223 protected)
    il_c = il_cases["interleave-image-text-audio"]
    il_ref = load_npz_final(il_root / "references/WeMM-Embedding-Omni-0.9B-interleave/interleave-image-text-audio.npz")
    il_body = {"input": resolve_wemm_interleave_input(il_c, vis_root / "images", aud_root / "audio")}
    il_bare_body = {"input": [
        {"image": str(vis_root / "images" / il_c["media"][0]["file"])},
        {"audio": str(aud_root / "audio" / il_c["media"][1]["file"])},
    ]}
    with launch("interleave-c226", ["-c", "226"]) as srv:
        check_ok_ref(
            rec, "WEMM-IL-226-EXACT", model_name, "interleave-c226", "interleave-image-text-audio (226 tokens)",
            srv, il_body, 1024, 226, 226, False, ref_vec=il_ref, expected_chunks=4,
        )
    with launch("interleave-c225", ["-c", "225"]) as srv:
        _, v_il_bare, _ = check_ok_ref(
            rec, "WEMM-IL-222-WITHIN", model_name, "interleave-c225", "bare image+audio (222 tokens, 2-token prefix) under -c 225",
            srv, il_bare_body, 1024, 222, 222, False, expected_chunks=4,
        )
        check_400_and_recover(
            rec, "WEMM-IL-226-OVER-400", model_name, "interleave-c225", "interleave-image-text-audio (226 tokens) under -c 225",
            srv, il_body, ["too long", "226", "225", "--allow-truncate", "never truncated"],
            il_bare_body, v_il_bare, 1024, 222,
        )
    with launch("interleave-c223-trunc", ["-c", "223", "--allow-truncate"]) as srv:
        check_ok_ref(
            rec, "WEMM-IL-226-TRUNC-223", model_name, "interleave-c223-trunc", "interleave-image-text-audio truncated to 223 protected tokens (3-token prefix)",
            srv, il_body, 1024, 223, 226, True, expected_chunks=4,
        )
    with launch("interleave-c222-trunc", ["-c", "222", "--allow-truncate"]) as srv:
        check_400_and_recover(
            rec, "WEMM-IL-222-PROTECTED-OVER-400", model_name, "interleave-c222-trunc",
            "interleave-image-text-audio (223 protected tokens w/ 3-token prefix) under -c 222 --allow-truncate",
            srv, il_body, ["222", "223", "never truncated"],
            il_bare_body, v_il_bare, 1024, 222,
        )

    # W7: WeMM long media + long text (default -c 0) + 32769 overflow + ioreg snapshot
    vd_long = vid_cases["video-mp4-uniform-overflow-64"]
    vd_long_ref = load_npz_final(vid_root / "references/WeMM-Embedding-Omni-0.9B-video/video-mp4-uniform-overflow-64.npz")
    va_long = va_cases["video-long-overflow-joint-array"]
    va_long_ref = load_npz_final(va_root / "references/WeMM-Embedding-Omni-0.9B-video-audio/video-long-overflow-joint-array.npz")
    il_long = il_cases["interleave-multi-ab"]
    il_long_ref = load_npz_final(il_root / "references/WeMM-Embedding-Omni-0.9B-interleave/interleave-multi-ab.npz")
    t8192 = t24_cases["text-8192"]
    t32768 = t24_cases["text-32768"]
    t32769 = t24_cases["text-32769-truncated-32768"]
    with launch("long-default", ["-c", "0"]) as srv:
        check_props(rec, "WEMM-LONG-PROPS", model_name, "long-default", srv, 32768, 32768, False)
        check_ok_ref(
            rec, "WEMM-LONG-VIDEO-418", model_name, "long-default", "video-mp4-uniform-overflow-64 (418 tokens, 64 frames)",
            srv, {"input": {"video": str(vid_root / "videos" / vd_long["video"])}},
            1024, 418, 418, False, ref_vec=vd_long_ref, expected_chunks=7,
        )
        check_ok_ref(
            rec, "WEMM-LONG-VA-872", model_name, "long-default", "video-long-overflow-joint-array (872 tokens, 64f+450aud)",
            srv, {"input": [{"video": str(va_root / "videos" / va_long["video"]), "use_audio_in_video": True},
                            {"text": va_long["http_input"][1]["text"]}]},
            1024, 872, 872, False, ref_vec=va_long_ref, expected_chunks=14,
        )
        check_ok_ref(
            rec, "WEMM-LONG-IL-545", model_name, "long-default", "interleave-multi-ab (545 tokens, 2img+2aud)",
            srv, {"input": resolve_wemm_interleave_input(il_long, vis_root / "images", aud_root / "audio")},
            1024, 545, 545, False, ref_vec=il_long_ref, expected_chunks=9,
        )
        ioreg_info.append(capture_ioreg("H1xANELoadBalancer", out_dir / f"{args.prefix}-ane-ioreg-wemm-H1xANELoadBalancer.txt"))
        ioreg_info.append(capture_ioreg("H11ANEIn", out_dir / f"{args.prefix}-ane-ioreg-wemm-H11ANEIn.txt"))
        check_ok_ref(
            rec, "WEMM-LONG-TEXT-8192", model_name, "long-default", "text-8192 (8192 tokens, 128 chunks)",
            srv, {"input": t8192["text"]}, 1024, 8192, 8192, False,
            ref_vec=t24_vecs["text-8192__1024"], expected_chunks=128,
        )
        _, v32k, _ = check_ok_ref(
            rec, "WEMM-LONG-TEXT-32768", model_name, "long-default", "text-32768 (32768 tokens, 512 chunks)",
            srv, {"input": t32768["text"]}, 1024, 32768, 32768, False,
            ref_vec=t24_vecs["text-32768__1024"], expected_chunks=512, timeout=900.0,
        )
        check_400_and_recover(
            rec, "WEMM-LONG-TEXT-32769-OVER-400", model_name, "long-default", "text-32769 under default 32768",
            srv, {"input": t32769["text"]}, ["too long", "32769", "32768", "--allow-truncate"],
            {"input": t32768["text"]}, v32k, 1024, 32768,
        )
    with launch("long-trunc", ["-c", "0", "--allow-truncate"]) as srv:
        check_ok_ref(
            rec, "WEMM-LONG-TEXT-32769-TRUNC-32768", model_name, "long-trunc", "text-32769 truncated to 32768",
            srv, {"input": t32769["text"]}, 1024, 32768, 32769, True,
            ref_vec=t24_vecs["text-32769-truncated-32768__1024"], expected_chunks=512, timeout=900.0,
        )


def render_markdown(payload: dict[str, Any]) -> str:
    s = payload["summary"]
    lines = [
        "# T54a2 Cross-Model Multimodal Context Boundary Evidence",
        "",
        f"- Generated: `{payload['generated_at']}`",
        f"- Engine binary: `{payload['binary']}`",
        f"- Result: **{s['passed']}/{s['total']} PASS** ({s['failed']} FAIL)",
        f"- Models covered: `embeddinggemma-2`, `WeMM-Embedding-Omni-0.9B`",
        f"- Runtime Python/ffmpeg subprocess dependency: none (external acceptance script only)",
        "",
        "## IORegistry ANE Snapshots",
        "",
    ]
    for item in payload.get("ioreg_snapshots", []):
        lines.append(f"- `{item['class']}`: exit `{item['exit_code']}`, `{item['bytes']}` bytes -> `{item['path']}`")
    lines.extend(["", "## Checks", "", "| ID | Model | Status | Input | Expected | Actual |", "| --- | --- | --- | --- | --- | --- |"])
    for c in payload["checks"]:
        def esc(x: str) -> str:
            return x.replace("|", "\\|").replace("\n", " ")
        lines.append(f"| `{c['id']}` | `{c['model']}` | **{c['status']}** | {esc(c['input'])} | {esc(c['expected'])} | {esc(c['actual'])} |")
    lines.extend(["", "## Service Logs", ""])
    for lg in payload.get("service_logs", []):
        lines.append(f"- `{lg['model']}` / `{lg['scenario']}`: `{lg['path']}`")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--exe", default=str(REPO_ROOT / "build/ghost-ane-embed"))
    ap.add_argument("--gemma-vision-dir", default="/Volumes/外挂/cache/gemma-coreml/junmo-k-embeddinggemma-2-ane")
    ap.add_argument("--gemma-audio-dir", default="/Volumes/外挂/cache/t36-test-model")
    ap.add_argument("--gemma-cache-dir", default="/Volumes/外挂/cache/ghostane-t54a2-cache/gemma")
    ap.add_argument("--wemm-model-dir", default="/Volumes/外挂/cache/wemm-embedding-omni-0.9B-official")
    ap.add_argument("--wemm-cache-dir", default="/Volumes/外挂/cache/ghostane-t54a2-cache/wemm")
    ap.add_argument("--home-dir", default="/tmp/ghostane-t54a2-home")
    ap.add_argument("--tmp-dir", default="/tmp/ghostane-t54a2-tmp")
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "docs/evidence"))
    ap.add_argument("--prefix", default="t54a2-cross-model-media-context")
    ap.add_argument("--suite", choices=("all", "gemma", "wemm"), default="all")
    args = ap.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    rec = Recorder()
    ioreg_info: list[dict[str, Any]] = []
    logs_info: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    if args.suite in ("all", "gemma"):
        run_gemma_suite(args, rec, out_dir, ioreg_info, logs_info)
    if args.suite in ("all", "wemm"):
        run_wemm_suite(args, rec, out_dir, ioreg_info, logs_info)
    elapsed_s = time.perf_counter() - t0
    payload = {
        "schema": "ghostane-t54a2-evidence/1",
        "generated_at": now_iso(),
        "binary": args.exe,
        "suite": args.suite,
        "elapsed_seconds": round(elapsed_s, 2),
        "summary": rec.summary(),
        "ioreg_snapshots": ioreg_info,
        "service_logs": logs_info,
        "checks": rec.checks,
    }
    json_path = out_dir / f"{args.prefix}.json"
    md_path = out_dir / f"{args.prefix}.md"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(payload), encoding="utf-8")
    s = payload["summary"]
    print(f"SUMMARY: {s['passed']}/{s['total']} PASS, {s['failed']} FAIL, elapsed={elapsed_s:.1f}s")
    print(f"WROTE: {json_path}")
    print(f"WROTE: {md_path}")
    return 0 if s["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
