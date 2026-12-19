#!/usr/bin/env python3
"""Real-process CLI/HTTP acceptance runner for T49 WeMM-Embedding-2B (non-audio VL).

Assumes the caller holds an exclusive ANE window (ZERO_ANE_PROCS GO).
Uses read-only official WeMM-Embedding-2B checkpoint and isolated HOME/TMPDIR/cache.
Cleans up child processes strictly by exact PID.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import re
import signal
import socket
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def snapshot_dir(root: Path) -> dict:
    return {
        p.name: {"bytes": p.stat().st_size, "mtime_ns": p.stat().st_mtime_ns}
        for p in sorted(root.iterdir())
        if p.is_file()
    }


def data_url(path: Path, mime: str) -> str:
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode('ascii')}"


def replace_media_paths(http_input, images_dir: Path):
    if isinstance(http_input, dict):
        out = {}
        for k, v in http_input.items():
            out[k] = data_url(images_dir / v, "image/png") if k == "image" else v
        return out
    return [replace_media_paths(item, images_dir) for item in http_input]


def http_json(method: str, url: str, payload: dict | None = None, timeout: float = 300.0):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        method=method,
        headers={"Content-Type": "application/json"} if data is not None else {},
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8")), (time.perf_counter() - t0) * 1000.0
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(body)
        except Exception:
            parsed = {"raw": body}
        return e.code, parsed, (time.perf_counter() - t0) * 1000.0


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    a64 = np.asarray(a, dtype=np.float64)
    b64 = np.asarray(b, dtype=np.float64)
    denom = float(np.linalg.norm(a64) * np.linalg.norm(b64))
    return float(np.dot(a64, b64) / denom) if denom > 0.0 else 0.0


def sample_ioreg(cls_name: str) -> str:
    p = subprocess.run(
        ["ioreg", "-r", "-l", "-c", cls_name, "-w0"],
        capture_output=True,
        text=True,
        check=False,
    )
    return p.stdout


def wait_for_ready(base_url: str, proc: subprocess.Popen, timeout_s: float = 360.0):
    t0 = time.time()
    loading_seen = 0
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited early with code {proc.returncode}")
        try:
            code, body, _ = http_json("GET", f"{base_url}/health", timeout=5.0)
            if code == 200 and body.get("status") == "ok":
                return loading_seen, time.time() - t0
            if code == 503:
                loading_seen += 1
        except Exception:
            pass
        time.sleep(0.4)
    raise RuntimeError("timed out waiting for /health == 200")


def stop_proc(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=10)


def peak_rss_from_log(log_path: Path) -> int | None:
    if not log_path.is_file():
        return None
    txt = log_path.read_text(encoding="utf-8", errors="replace")
    ms = re.findall(r"peak_rss_bytes=(\d+)", txt)
    if ms:
        return int(ms[-1])
    mb = re.findall(r"peak_rss_mb=([0-9.]+)", txt)
    return int(float(mb[-1]) * 1024 * 1024) if mb else None


def rss_now(pid: int, fallback_log: Path | None = None) -> int | None:
    try:
        p = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True, check=False)
        s = p.stdout.strip()
        if s.isdigit():
            return int(s) * 1024
    except OSError:
        pass
    return peak_rss_from_log(fallback_log) if fallback_log is not None else None


def run_cli_checks(binary: Path, model_dir: Path, cache_dir: Path, env: dict) -> list[dict]:
    checks = []
    # Reject --pooling mean (must exit 1 naming wemm-embedding-2b)
    p = subprocess.run(
        [str(binary), "-m", str(model_dir), "--cache-dir", str(cache_dir), "--pooling", "mean", "--port", str(free_port())],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    comb = (p.stdout + "\n" + p.stderr).strip()
    checks.append({
        "name": "cli-reject-pooling-mean",
        "exit_code": p.returncode,
        "names_model": "wemm-embedding-2b" in comb,
        "ok": p.returncode == 1 and "wemm-embedding-2b" in comb and "mean" in comb,
        "output": comb[-600:],
    })
    return checks


def start_server(binary: Path, model_dir: Path, cache_dir: Path, port: int, log_path: Path, env: dict, extra_args: list[str] | None = None):
    cmd = [
        str(binary),
        "-m", str(model_dir),
        "--cache-dir", str(cache_dir),
        "--host", "127.0.0.1",
        "--port", str(port),
        "--metrics",
    ]
    if extra_args:
        cmd.extend(extra_args)
    log_f = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env)
    return proc, log_f


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--binary", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--ref-dir", required=True)
    ap.add_argument("--images-dir", default=str(Path(__file__).resolve().parent / "images"))
    ap.add_argument("--audio-wav", default=str(Path(__file__).resolve().parent.parent / "wemm_audio_reference" / "audio" / "tone440_0.8s.wav"))
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--home-dir", required=True)
    ap.add_argument("--tmp-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--threshold", type=float, default=0.999)
    ap.add_argument("--norm-atol", type=float, default=0.005)
    ap.add_argument("--service-log-name", default="t49-wemm-2b.service-cold.log")
    ap.add_argument("--dims-8192", default="", help="Optional comma-separated dims for bucket 8192")
    args = ap.parse_args()

    binary = Path(args.binary).resolve()
    model_dir = Path(args.model_dir).resolve()
    ref_dir = Path(args.ref_dir).resolve()
    images_dir = Path(args.images_dir).resolve()
    audio_wav = Path(args.audio_wav).resolve()
    cache_dir = Path(args.cache_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    Path(args.home_dir).mkdir(parents=True, exist_ok=True)
    Path(args.tmp_dir).mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env.update({
        "HOME": args.home_dir,
        "CFFIXED_USER_HOME": args.home_dir,
        "TMPDIR": args.tmp_dir,
    })

    before_snap = snapshot_dir(model_dir)
    manifest = json.loads((ref_dir / "manifest.json").read_text(encoding="utf-8"))
    text_npz = np.load(ref_dir / "text_vectors.npz")
    mrl_dims = list(manifest["config_summary"]["matryoshka_dimensions"])

    cli_checks = run_cli_checks(binary, model_dir, cache_dir, env)
    for cc in cli_checks:
        print(f"[cli] {cc['name']}: exit={cc['exit_code']} ok={cc['ok']}", flush=True)

    # --- COLD START ---
    cold_port = free_port()
    cold_base = f"http://127.0.0.1:{cold_port}"
    cold_log = out_dir / args.service_log_name
    dims_8192 = {int(x) for x in args.dims_8192.split(",") if x.strip()} if args.dims_8192.strip() else None
    proc, log_f = start_server(binary, model_dir, cache_dir, cold_port, cold_log, env)
    try:
        cold_loading_503, cold_ready_s = wait_for_ready(cold_base, proc, timeout_s=600.0)
        cold_pid = proc.pid
        print(f"[cold] READY in {cold_ready_s:.2f}s (loading_503={cold_loading_503}, pid={cold_pid})", flush=True)

        code_p, props_init, _ = http_json("GET", f"{cold_base}/props")
        code_m, models_resp, _ = http_json("GET", f"{cold_base}/v1/models")
        (out_dir / "t49-wemm-2b.props-initial.json").write_text(json.dumps(props_init, indent=2, ensure_ascii=False) + "\n")
        (out_dir / "t49-wemm-2b.models.json").write_text(json.dumps(models_resp, indent=2, ensure_ascii=False) + "\n")
        assert code_p == 200 and code_m == 200

        # Validate model identity & absence of audio modality
        props_checks = {
            "model_id_is_2b": props_init.get("id") == "wemm-embedding-2b" and props_init.get("model") == "wemm-embedding-2b" and props_init.get("underlying_model") == "wemm-embedding-2b",
            "output_dimensions_2048": props_init.get("output_dimensions") == 2048,
            "mrl_dimensions_match": props_init.get("mrl_dimensions") == mrl_dims,
            "modalities_no_audio": props_init.get("modalities") == ["text", "image", "video"],
            "vision_available_unloaded": props_init.get("modality_towers", {}).get("vision", {}).get("available") is True and props_init.get("modality_towers", {}).get("vision", {}).get("state") == "unloaded",
            "audio_unavailable": props_init.get("modality_towers", {}).get("audio", {}).get("available") is False and props_init.get("modality_towers", {}).get("audio", {}).get("state") == "unavailable",
            "pooling_last_248077": props_init.get("pooling") == "last" and props_init.get("pooling_marker") == "<embedding>" and props_init.get("pooling_marker_token_id") == 248077,
            "max_context_32768": props_init.get("max_context_length") == 32768,
            "index_sig_preimage_2b": "model=wemm-embedding-2b|" in props_init.get("index_signature_preimage", ""),
            "vision_source_24x1024_2048": props_init.get("vision_source", {}).get("blocks") == 24 and props_init.get("vision_source", {}).get("hidden") == 1024 and props_init.get("vision_source", {}).get("out_hidden") == 2048 and props_init.get("vision_source", {}).get("weight_tensors") == 297,
        }
        print(f"[props] {props_checks}", flush=True)

        # --- TEXT ACCURACY (64 / 512 / 2048 / 8192 x full MRL) ---
        text_results = []
        saved_first_text_vec = None
        ioreg_captured = False
        for tc in manifest["text_cases"]:
            tc_dims = [d for d in mrl_dims if dims_8192 is None or tc["bucket"] != "8192" or d in dims_8192]
            for d in tc_dims:
                payload = {
                    "input": tc["text"],
                    "dimensions": d,
                    "encoding_format": "float",
                }
                code, body, ms = http_json("POST", f"{cold_base}/v1/embeddings", payload, timeout=300.0)
                if not ioreg_captured and tc["bucket"] == "512" and d == 2048:
                    (out_dir / "t49-wemm-2b.ane-ioreg-H11ANEIn.txt").write_text(sample_ioreg("H11ANEIn"))
                    (out_dir / "t49-wemm-2b.ane-ioreg-H1xANELoadBalancer.txt").write_text(sample_ioreg("H1xANELoadBalancer"))
                    ioreg_captured = True
                row = {
                    "id": tc["id"],
                    "bucket": tc["bucket"],
                    "dimension": d,
                    "http_status": code,
                    "latency_ms": round(ms, 2),
                    "expected_tokens": tc["token_count"],
                }
                if code == 200:
                    vec = np.asarray(body["data"][0]["embedding"], dtype=np.float32)
                    ref_bf16 = text_npz[f"{tc['id']}__{d}"].astype(np.float32)
                    ref_fp32 = text_npz[f"{tc['id']}__fp32_{d}"].astype(np.float32)
                    norm = float(np.linalg.norm(vec.astype(np.float64)))
                    cos_bf16 = cosine(vec, ref_bf16)
                    cos_fp32 = cosine(vec, ref_fp32)
                    finite = bool(np.isfinite(vec).all())
                    ptoks = body.get("usage", {}).get("prompt_tokens")
                    row.update({
                        "actual_tokens": ptoks,
                        "tokens_match": ptoks == tc["token_count"],
                        "finite": finite,
                        "l2_norm": round(norm, 6),
                        "l2_err": round(abs(norm - 1.0), 6),
                        "cosine_vs_bf16_prefix_ref": round(cos_bf16, 8),
                        "cosine_vs_fp32_ref": round(cos_fp32, 8),
                        "max_abs_diff_bf16_ref": round(float(np.max(np.abs(vec - ref_bf16))), 6),
                        "model": body.get("model"),
                        "index_signature": body.get("index_signature"),
                        "pass": bool(finite and abs(norm - 1.0) <= args.norm_atol and ptoks == tc["token_count"] and cos_bf16 >= args.threshold and len(vec) == d),
                    })
                    if tc["id"] == "short_en_weather" and d == 2048:
                        saved_first_text_vec = vec.copy()
                else:
                    row["error"] = body
                    row["pass"] = False
                text_results.append(row)
                print(f"[text] {tc['id']} b={tc['bucket']} d={d}: http={code} tok={row.get('actual_tokens')}/{tc['token_count']} cos={row.get('cosine_vs_bf16_prefix_ref')} norm={row.get('l2_norm')} ms={ms:.1f} pass={row['pass']}", flush=True)

        # --- VISION & JOINT IMAGE+TEXT (lossless PNGs) ---
        vision_results = []
        saved_first_img_vec = None
        for idx, ic in enumerate(manifest["image_cases"]):
            ic_npz = np.load(ref_dir / ic["vector_file"])
            http_inp = replace_media_paths(ic["http_input"], images_dir)
            dims_to_run = ic["mrl_dims"]
            for d in dims_to_run:
                payload = {"input": http_inp, "dimensions": d, "encoding_format": "float"}
                code, body, ms = http_json("POST", f"{cold_base}/v1/embeddings", payload, timeout=300.0)
                row = {
                    "id": ic["id"],
                    "mode": ic["mode"],
                    "image": ic["image"],
                    "dimension": d,
                    "http_status": code,
                    "latency_ms": round(ms, 2),
                    "expected_tokens": ic["token_count"],
                }
                if code == 200:
                    vec = np.asarray(body["data"][0]["embedding"], dtype=np.float32)
                    ref_bf16 = ic_npz[f"mrl_{d}"].astype(np.float32)
                    ref_fp32 = ic_npz[f"mrl_fp32_{d}"].astype(np.float32)
                    norm = float(np.linalg.norm(vec.astype(np.float64)))
                    cos_bf16 = cosine(vec, ref_bf16)
                    cos_fp32 = cosine(vec, ref_fp32)
                    finite = bool(np.isfinite(vec).all())
                    ptoks = body.get("usage", {}).get("prompt_tokens")
                    row.update({
                        "actual_tokens": ptoks,
                        "tokens_match": ptoks == ic["token_count"],
                        "finite": finite,
                        "l2_norm": round(norm, 6),
                        "l2_err": round(abs(norm - 1.0), 6),
                        "cosine_vs_bf16_prefix_ref": round(cos_bf16, 8),
                        "cosine_vs_fp32_ref": round(cos_fp32, 8),
                        "max_abs_diff_bf16_ref": round(float(np.max(np.abs(vec - ref_bf16))), 6),
                        "pass": bool(finite and abs(norm - 1.0) <= args.norm_atol and ptoks == ic["token_count"] and cos_bf16 >= args.threshold and len(vec) == d),
                    })
                    if idx == 0 and d == 2048:
                        saved_first_img_vec = vec.copy()
                else:
                    row["error"] = body
                    row["pass"] = False
                vision_results.append(row)
                print(f"[vision] {ic['id']} d={d}: http={code} tok={row.get('actual_tokens')}/{ic['token_count']} cos={row.get('cosine_vs_bf16_prefix_ref')} norm={row.get('l2_norm')} ms={ms:.1f} pass={row['pass']}", flush=True)
            if idx == 0:
                _, props_after_img, _ = http_json("GET", f"{cold_base}/props")
                (out_dir / "t49-wemm-2b.props-after-image.json").write_text(json.dumps(props_after_img, indent=2, ensure_ascii=False) + "\n")

        # --- EXPLICIT AUDIO REJECTION ---
        wav_url = data_url(audio_wav, "audio/wav")
        wav_b64 = base64.b64encode(audio_wav.read_bytes()).decode("ascii")
        png_url = data_url(images_dir / "square_gradient_96x96.png", "image/png")
        audio_reject_cases = [
            ("flat-audio-only", {"input": {"audio": wav_url}}, {501}),
            ("array-audio-only", {"input": [{"audio": wav_url}]}, {501}),
            ("flat-audio-plus-text", {"input": {"audio": wav_url, "text": "listen to this tone"}}, {501}),
            ("interleaved-image-audio-text", {"input": [{"image": png_url}, {"audio": wav_url}, {"text": "together"}]}, {501}),
            ("messages-input-audio", {"messages": [{"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": wav_b64, "format": "wav"}}]}]}, {501}),
            ("flat-use-audio-in-video", {"input": {"video": str(audio_wav), "use_audio_in_video": True}}, {400, 501}),
        ]
        audio_reject_results = []
        for name, payload, expected_codes in audio_reject_cases:
            code, body, ms = http_json("POST", f"{cold_base}/v1/embeddings", payload, timeout=60.0)
            ok = code in expected_codes
            audio_reject_results.append({
                "name": name,
                "http_status": code,
                "expected_statuses": sorted(expected_codes),
                "latency_ms": round(ms, 2),
                "error": body.get("error") if isinstance(body, dict) else body,
                "pass": ok,
            })
            print(f"[audio-reject] {name}: http={code} ok={ok} err={str(body.get('error', body))[:100]}", flush=True)

        # Recovery check after rejections: text and image still healthy and bit-consistent
        c_rt, b_rt, ms_rt = http_json("POST", f"{cold_base}/v1/embeddings", {"input": manifest["text_cases"][0]["text"], "dimensions": 2048, "encoding_format": "float"})
        c_ri, b_ri, ms_ri = http_json("POST", f"{cold_base}/v1/embeddings", {"input": replace_media_paths(manifest["image_cases"][0]["http_input"], images_dir), "dimensions": 2048, "encoding_format": "float"})
        recovery = {
            "text_http": c_rt,
            "text_cosine_vs_before": round(cosine(np.asarray(b_rt["data"][0]["embedding"], np.float32), saved_first_text_vec), 8) if c_rt == 200 and saved_first_text_vec is not None else 0.0,
            "image_http": c_ri,
            "image_cosine_vs_before": round(cosine(np.asarray(b_ri["data"][0]["embedding"], np.float32), saved_first_img_vec), 8) if c_ri == 200 and saved_first_img_vec is not None else 0.0,
        }
        print(f"[recovery] {recovery}", flush=True)

        # --- LATENCY PERCENTILES & BATCH THROUGHPUT ---
        lat_ms = []
        sample_text = manifest["text_cases"][0]["text"]
        for _ in range(10):
            c, _, ms = http_json("POST", f"{cold_base}/v1/embeddings", {"input": sample_text, "dimensions": 2048, "encoding_format": "float"})
            assert c == 200
            lat_ms.append(ms)
        batch_inputs = [
            manifest["text_cases"][0]["text"],
            manifest["text_cases"][1]["text"],
            manifest["text_cases"][2]["text"],
            manifest["text_cases"][0]["text"],
        ]
        cb, bb, batch_ms = http_json("POST", f"{cold_base}/v1/embeddings", {"input": batch_inputs, "dimensions": 2048, "encoding_format": "float"})
        assert cb == 200 and len(bb["data"]) == 4
        perf = {
            "single_short_64_runs": len(lat_ms),
            "single_short_64_p50_ms": round(float(np.percentile(lat_ms, 50)), 2),
            "single_short_64_p95_ms": round(float(np.percentile(lat_ms, 95)), 2),
            "single_short_64_max_ms": round(float(np.max(lat_ms)), 2),
            "batch4_total_ms": round(batch_ms, 2),
            "batch4_vectors_per_s": round(4000.0 / batch_ms, 2) if batch_ms > 0 else 0.0,
            "rss_during_serve_bytes": rss_now(cold_pid, cold_log),
        }
        print(f"[perf] {perf}", flush=True)

        # Save Prometheus metrics snapshot
        mp = urllib.request.urlopen(f"{cold_base}/metrics", timeout=10).read().decode("utf-8")
        (out_dir / "t49-wemm-2b.metrics.prom").write_text(mp)
    finally:
        stop_proc(proc)
        log_f.close()

    # --- WARM RESTART ---
    warm_port = free_port()
    warm_base = f"http://127.0.0.1:{warm_port}"
    warm_log = out_dir / "t49-wemm-2b.service-warm.log"
    wproc, wlog_f = start_server(binary, model_dir, cache_dir, warm_port, warm_log, env)
    try:
        warm_loading_503, warm_ready_s = wait_for_ready(warm_base, wproc, timeout_s=180.0)
        cw, bw, ms_w = http_json("POST", f"{warm_base}/v1/embeddings", {"input": manifest["text_cases"][0]["text"], "dimensions": 2048, "encoding_format": "float"})
        assert cw == 200
        warm_cos = cosine(np.asarray(bw["data"][0]["embedding"], np.float32), saved_first_text_vec) if saved_first_text_vec is not None else 0.0
        print(f"[warm] READY in {warm_ready_s:.2f}s (loading_503={warm_loading_503}) cos_vs_cold={warm_cos:.8f}", flush=True)
    finally:
        stop_proc(wproc)
        wlog_f.close()

    after_snap = snapshot_dir(model_dir)
    report = {
        "schema": "ghostane-t49-wemm-2b-acceptance-v1",
        "model_id": "tencent/WeMM-Embedding-2B",
        "model_dir": str(model_dir),
        "source_readonly_unchanged": before_snap == after_snap,
        "cold_start": {
            "ready_s": round(cold_ready_s, 3),
            "loading_503_count": cold_loading_503,
            "peak_rss_bytes": peak_rss_from_log(cold_log),
        },
        "warm_start": {
            "ready_s": round(warm_ready_s, 3),
            "loading_503_count": warm_loading_503,
            "cosine_vs_cold": round(warm_cos, 8),
            "peak_rss_bytes": peak_rss_from_log(warm_log),
        },
        "props_checks": props_checks,
        "cli_checks": cli_checks,
        "text_results": text_results,
        "vision_results": vision_results,
        "audio_reject_results": audio_reject_results,
        "recovery": recovery,
        "perf": perf,
        "all_pass": bool(
            before_snap == after_snap
            and all(props_checks.values())
            and all(c["ok"] for c in cli_checks)
            and all(r["pass"] for r in text_results)
            and all(r["pass"] for r in vision_results)
            and all(r["pass"] for r in audio_reject_results)
            and recovery["text_http"] == 200
            and recovery["image_http"] == 200
            and recovery["text_cosine_vs_before"] >= 0.999999
            and recovery["image_cosine_vs_before"] >= 0.999999
            and warm_cos >= 0.999999
        ),
    }
    (out_dir / "t49-wemm-2b.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {out_dir / 't49-wemm-2b.json'} all_pass={report['all_pass']}", flush=True)
    return 0 if report["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
