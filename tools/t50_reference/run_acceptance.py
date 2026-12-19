#!/usr/bin/env python3
"""Real-process CLI/HTTP acceptance runner for T50 WeMM-Embedding-4B (non-audio VL).

Assumes the caller holds an exclusive ANE window (ZERO_ANE_PROCS GO).
Uses the read-only official WeMM-Embedding-4B checkpoint and isolated HOME/TMPDIR/cache.
Cleans up child processes strictly by exact PID. Never touches the network.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

ENGINE_MODEL_ID = "wemm-embedding-4b"
NATIVE_DIM = 2560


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
        return {k: (data_url(images_dir / v, "image/png") if k == "image" else v) for k, v in http_input.items()}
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


def cosine(a, b) -> float:
    a64 = np.asarray(a, dtype=np.float64)
    b64 = np.asarray(b, dtype=np.float64)
    denom = float(np.linalg.norm(a64) * np.linalg.norm(b64))
    return float(np.dot(a64, b64) / denom) if denom > 0.0 else 0.0


def sample_ioreg(cls_name: str) -> str:
    p = subprocess.run(["ioreg", "-r", "-l", "-c", cls_name, "-w0"], capture_output=True, text=True, check=False)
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
    os.kill(proc.pid, signal.SIGTERM)
    try:
        proc.wait(timeout=20)
    except subprocess.TimeoutExpired:
        os.kill(proc.pid, signal.SIGKILL)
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
    ver = subprocess.run([str(binary), "--version"], env=env, capture_output=True, text=True, timeout=30, check=False)
    checks.append({"name": "cli-version", "exit_code": ver.returncode, "ok": ver.returncode == 0 and "ghost-ane-embed" in ver.stdout, "output": (ver.stdout + ver.stderr).strip()[-400:]})
    p = subprocess.run(
        [str(binary), "-m", str(model_dir), "--cache-dir", str(cache_dir), "--pooling", "mean", "--port", str(free_port())],
        env=env, capture_output=True, text=True, timeout=60, check=False,
    )
    comb = (p.stdout + "\n" + p.stderr).strip()
    checks.append({"name": "cli-reject-pooling-mean", "exit_code": p.returncode, "names_model": ENGINE_MODEL_ID in comb, "ok": p.returncode == 1 and ENGINE_MODEL_ID in comb and "mean" in comb, "output": comb[-600:]})
    q = subprocess.run(
        [str(binary), "-m", str(model_dir), "--cache-dir", str(cache_dir), "--ane-quant", "w8a8", "--port", str(free_port())],
        env=env, capture_output=True, text=True, timeout=180, check=False,
    )
    qcomb = (q.stdout + "\n" + q.stderr).strip()
    checks.append({"name": "cli-reject-w8a8-no-calibration", "exit_code": q.returncode, "ok": q.returncode != 0 and ("calibrat" in qcomb.lower() or "w8a8" in qcomb.lower()), "output": qcomb[-600:]})
    return checks


def start_server(binary: Path, model_dir: Path, cache_dir: Path, port: int, log_path: Path, env: dict, extra_args: list[str] | None = None):
    cmd = [str(binary), "-m", str(model_dir), "--cache-dir", str(cache_dir), "--host", "127.0.0.1", "--port", str(port), "--metrics"]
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
    ap.add_argument("--prefix", default="t50-wemm-4b")
    ap.add_argument("--threshold", type=float, default=0.999)
    ap.add_argument("--norm-atol", type=float, default=0.005)
    ap.add_argument("--dims-8192", default="", help="Optional comma-separated dims for bucket 8192 (default: all MRL dims)")
    ap.add_argument("--ane-trace", default="", help="Optional path to ane_trace binary; captures sleep + workload hardware traces")
    ap.add_argument("--cooldown-s", type=float, default=2.5)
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
    env.update({"HOME": args.home_dir, "CFFIXED_USER_HOME": args.home_dir, "TMPDIR": args.tmp_dir})

    before_snap = snapshot_dir(model_dir)
    manifest = json.loads((ref_dir / "manifest.json").read_text(encoding="utf-8"))
    vectors = np.load(ref_dir / "vectors.npz")
    mrl_dims = list(manifest["config_summary"]["matryoshka_dimensions"])
    native_dim = int(manifest["config_summary"]["embedding_dimension"])
    assert native_dim == NATIVE_DIM, f"unexpected 4B native dimension {native_dim}"

    cli_checks = run_cli_checks(binary, model_dir, cache_dir, env)
    for cc in cli_checks:
        print(f"[cli] {cc['name']}: exit={cc['exit_code']} ok={cc['ok']}", flush=True)

    # --- COLD START ---
    cold_port = free_port()
    cold_base = f"http://127.0.0.1:{cold_port}"
    cold_log = out_dir / f"{args.prefix}.service-cold.log"
    dims_8192 = {int(x) for x in args.dims_8192.split(",") if x.strip()} if args.dims_8192.strip() else None
    proc, log_f = start_server(binary, model_dir, cache_dir, cold_port, cold_log, env)
    cold_pid = proc.pid
    try:
        cold_loading_503, cold_ready_s = wait_for_ready(cold_base, proc, timeout_s=900.0)
        print(f"[cold] READY in {cold_ready_s:.2f}s (loading_503={cold_loading_503}, pid={cold_pid})", flush=True)
        code_p, props_init, _ = http_json("GET", f"{cold_base}/props")
        code_m, models_resp, _ = http_json("GET", f"{cold_base}/v1/models")
        (out_dir / f"{args.prefix}.props-initial.json").write_text(json.dumps(props_init, indent=2, ensure_ascii=False) + "\n")
        (out_dir / f"{args.prefix}.models.json").write_text(json.dumps(models_resp, indent=2, ensure_ascii=False) + "\n")
        assert code_p == 200 and code_m == 200
        vt = props_init.get("modality_towers", {})
        vs = props_init.get("vision_source", {})
        props_checks = {
            "model_id_is_4b": props_init.get("id") == ENGINE_MODEL_ID and props_init.get("model") == ENGINE_MODEL_ID and props_init.get("underlying_model") == ENGINE_MODEL_ID,
            "output_dimensions_2560": props_init.get("output_dimensions") == NATIVE_DIM,
            "mrl_dimensions_match": props_init.get("mrl_dimensions") == mrl_dims,
            "modalities_no_audio": props_init.get("modalities") == ["text", "image", "video"],
            "vision_available_unloaded": vt.get("vision", {}).get("available") is True and vt.get("vision", {}).get("state") == "unloaded",
            "audio_unavailable": vt.get("audio", {}).get("available") is False and vt.get("audio", {}).get("state") == "unavailable",
            "pooling_last_248077_bf16_prefix": props_init.get("pooling") == "last" and props_init.get("pooling_normalization") == "bf16_prefix" and props_init.get("pooling_marker") == "<embedding>" and props_init.get("pooling_marker_token_id") == 248077,
            "max_context_32768": props_init.get("max_context_length") == 32768 and props_init.get("context_length") == 32768,
            "index_sig_preimage_4b": "model=wemm-embedding-4b|dimensions=2560|" in props_init.get("index_signature_preimage", ""),
            "vision_source_24x1024_to_2560": vs.get("blocks") == 24 and vs.get("hidden") == 1024 and vs.get("out_hidden") == 2560 and vs.get("weight_tensors") == 297,
        }
        print(f"[props] {props_checks}", flush=True)

        # --- TEXT ACCURACY (64 / 512 / 2048 / 8192 x full MRL) ---
        text_results = []
        saved_first_text_vec = None
        ioreg_captured = False
        for tc in manifest["text_cases"]:
            tc_dims = [d for d in mrl_dims if dims_8192 is None or tc["bucket"] != "8192" or d in dims_8192]
            for d in tc_dims:
                payload = {"input": tc["text"], "dimensions": d, "encoding_format": "float"}
                code, body, ms = http_json("POST", f"{cold_base}/v1/embeddings", payload, timeout=300.0)
                if not ioreg_captured and tc["bucket"] == "512" and d == native_dim:
                    (out_dir / f"{args.prefix}.ane-ioreg-H11ANEIn.txt").write_text(sample_ioreg("H11ANEIn"))
                    (out_dir / f"{args.prefix}.ane-ioreg-H1xANELoadBalancer.txt").write_text(sample_ioreg("H1xANELoadBalancer"))
                    ioreg_captured = True
                row = {"id": tc["id"], "bucket": tc["bucket"], "dimension": d, "http_status": code, "latency_ms": round(ms, 2), "expected_tokens": tc["token_count"]}
                if code == 200 and body.get("data"):
                    vec = np.asarray(body["data"][0]["embedding"], dtype=np.float32)
                    ref_official = vectors[f"{tc['id']}__official_{d}"].astype(np.float32)
                    ref_protocol = vectors[f"{tc['id']}__bf16_prefix_{d}"].astype(np.float32)
                    norm = float(np.linalg.norm(vec.astype(np.float64)))
                    cos_official = cosine(vec, ref_official)
                    cos_protocol = cosine(vec, ref_protocol)
                    finite = bool(np.isfinite(vec).all())
                    ptoks = body.get("usage", {}).get("prompt_tokens")
                    row.update({
                        "actual_tokens": ptoks, "tokens_match": ptoks == tc["token_count"], "finite": finite,
                        "l2_norm": round(norm, 6), "l2_err": round(abs(norm - 1.0), 6),
                        "cosine_vs_official": round(cos_official, 10), "cosine_vs_bf16_prefix_ref": round(cos_protocol, 10),
                        "max_abs_diff_official": round(float(np.max(np.abs(vec - ref_official))), 6),
                        "model": body.get("model"), "index_signature": body.get("index_signature"),
                        "pass": bool(finite and len(vec) == d and abs(norm - 1.0) <= args.norm_atol and ptoks == tc["token_count"] and cos_official >= args.threshold and cos_protocol >= args.threshold),
                    })
                    if tc["id"] == "short_en_weather" and d == native_dim:
                        saved_first_text_vec = vec.copy()
                else:
                    row["error"] = body
                    row["pass"] = False
                text_results.append(row)
                print(f"[text] {tc['id']} b={tc['bucket']} d={d}: http={code} tok={row.get('actual_tokens')}/{tc['token_count']} cos_off={row.get('cosine_vs_official')} cos_bf={row.get('cosine_vs_bf16_prefix_ref')} norm={row.get('l2_norm')} ms={ms:.1f} pass={row['pass']}", flush=True)

        # --- VISION & JOINT IMAGE+TEXT (lossless PNGs) ---
        image_results = []
        saved_first_img_vec = None
        props_after_image = None
        for idx, ic in enumerate(manifest["image_cases"]):
            http_inp = replace_media_paths(ic["http_input"], images_dir)
            for d in ic["mrl_dims"]:
                payload = {"input": http_inp, "dimensions": d, "encoding_format": "float"}
                code, body, ms = http_json("POST", f"{cold_base}/v1/embeddings", payload, timeout=900.0)
                row = {"id": ic["id"], "mode": ic["mode"], "image": ic["image"], "dimension": d, "http_status": code, "latency_ms": round(ms, 2), "expected_tokens": ic["token_count"]}
                if code == 200 and body.get("data"):
                    vec = np.asarray(body["data"][0]["embedding"], dtype=np.float32)
                    ref_official = vectors[f"{ic['id']}__official_{d}"].astype(np.float32)
                    ref_protocol = vectors[f"{ic['id']}__bf16_prefix_{d}"].astype(np.float32)
                    norm = float(np.linalg.norm(vec.astype(np.float64)))
                    cos_official = cosine(vec, ref_official)
                    cos_protocol = cosine(vec, ref_protocol)
                    finite = bool(np.isfinite(vec).all())
                    ptoks = body.get("usage", {}).get("prompt_tokens")
                    row.update({
                        "actual_tokens": ptoks, "tokens_match": ptoks == ic["token_count"], "finite": finite,
                        "l2_norm": round(norm, 6), "l2_err": round(abs(norm - 1.0), 6),
                        "cosine_vs_official": round(cos_official, 10), "cosine_vs_bf16_prefix_ref": round(cos_protocol, 10),
                        "max_abs_diff_official": round(float(np.max(np.abs(vec - ref_official))), 6),
                        "model": body.get("model"), "index_signature": body.get("index_signature"),
                        "pass": bool(finite and len(vec) == d and abs(norm - 1.0) <= args.norm_atol and ptoks == ic["token_count"] and cos_official >= args.threshold and cos_protocol >= args.threshold),
                    })
                    if idx == 0 and d == native_dim:
                        saved_first_img_vec = vec.copy()
                else:
                    row["error"] = body
                    row["pass"] = False
                image_results.append(row)
                print(f"[vision] {ic['id']} d={d}: http={code} tok={row.get('actual_tokens')}/{ic['token_count']} cos_off={row.get('cosine_vs_official')} cos_bf={row.get('cosine_vs_bf16_prefix_ref')} norm={row.get('l2_norm')} ms={ms:.1f} pass={row['pass']}", flush=True)
            if idx == 0:
                _, props_after_image, _ = http_json("GET", f"{cold_base}/props")
                (out_dir / f"{args.prefix}.props-after-image.json").write_text(json.dumps(props_after_image, indent=2, ensure_ascii=False) + "\n")
        vision_loaded_after_image = bool(isinstance(props_after_image, dict) and props_after_image.get("modality_towers", {}).get("vision", {}).get("state") == "loaded")

        # --- EXPLICIT AUDIO REJECTION (4B has no audio tower) ---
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
            audio_reject_results.append({"name": name, "http_status": code, "expected_statuses": sorted(expected_codes), "latency_ms": round(ms, 2), "error": body.get("error") if isinstance(body, dict) else body, "pass": ok})
            print(f"[audio-reject] {name}: http={code} ok={ok} err={str(body.get('error', body))[:120]}", flush=True)

        # --- OTHER REJECTIONS ---
        short_text = manifest["text_cases"][0]["text"]
        reject_cases = [
            ("bad_dim_2561", {"input": short_text, "dimensions": native_dim + 1}, {400}),
            ("remote_image_url", {"input": {"image": "https://example.com/a.png"}}, {400}),
            ("overlong_gt_32768", {"input": "a " * 32775}, {400}),
            ("input_messages_conflict", {"input": short_text, "messages": [{"role": "user", "content": short_text}]}, {400}),
        ]
        reject_results = []
        for name, payload, expected_codes in reject_cases:
            code, body, ms = http_json("POST", f"{cold_base}/v1/embeddings", payload, timeout=120.0)
            ok = code in expected_codes
            reject_results.append({"name": name, "http_status": code, "expected_statuses": sorted(expected_codes), "latency_ms": round(ms, 2), "error": body.get("error") if isinstance(body, dict) else body, "pass": ok})
            print(f"[reject] {name}: http={code} ok={ok} err={str(body.get('error', body))[:120]}", flush=True)

        # --- RECOVERY AFTER REJECTIONS ---
        c_rt, b_rt, _ = http_json("POST", f"{cold_base}/v1/embeddings", {"input": short_text, "dimensions": native_dim, "encoding_format": "float"})
        c_ri, b_ri, _ = http_json("POST", f"{cold_base}/v1/embeddings", {"input": replace_media_paths(manifest["image_cases"][0]["http_input"], images_dir), "dimensions": native_dim, "encoding_format": "float"}, timeout=900.0)
        recovery = {
            "text_http": c_rt,
            "text_cosine_vs_before": round(cosine(np.asarray(b_rt["data"][0]["embedding"], np.float32), saved_first_text_vec), 10) if c_rt == 200 and b_rt.get("data") and saved_first_text_vec is not None else 0.0,
            "image_http": c_ri,
            "image_cosine_vs_before": round(cosine(np.asarray(b_ri["data"][0]["embedding"], np.float32), saved_first_img_vec), 10) if c_ri == 200 and b_ri.get("data") and saved_first_img_vec is not None else 0.0,
        }
        print(f"[recovery] {recovery}", flush=True)

        # --- LATENCY PERCENTILES & BATCH THROUGHPUT ---
        lat_ms = []
        for _ in range(10):
            c, _, ms = http_json("POST", f"{cold_base}/v1/embeddings", {"input": short_text, "dimensions": native_dim, "encoding_format": "float"})
            assert c == 200
            lat_ms.append(ms)
        batch_inputs = [manifest["text_cases"][0]["text"], manifest["text_cases"][1]["text"], manifest["text_cases"][2]["text"], manifest["text_cases"][0]["text"]]
        cb, bb, batch_ms = http_json("POST", f"{cold_base}/v1/embeddings", {"input": batch_inputs, "dimensions": native_dim, "encoding_format": "float"})
        assert cb == 200 and len(bb["data"]) == 4
        perf = {
            "single_short_64_runs": len(lat_ms),
            "single_short_64_min_ms": round(float(np.min(lat_ms)), 2),
            "single_short_64_p50_ms": round(float(np.percentile(lat_ms, 50)), 2),
            "single_short_64_p95_ms": round(float(np.percentile(lat_ms, 95)), 2),
            "single_short_64_p99_ms": round(float(np.percentile(lat_ms, 99)), 2),
            "single_short_64_max_ms": round(float(np.max(lat_ms)), 2),
            "batch4_total_ms": round(batch_ms, 2),
            "batch4_vectors_per_s": round(4000.0 / batch_ms, 2) if batch_ms > 0 else 0.0,
            "rss_during_serve_bytes": rss_now(cold_pid, cold_log),
        }
        print(f"[perf] {perf}", flush=True)
        mp = urllib.request.urlopen(f"{cold_base}/metrics", timeout=10).read().decode("utf-8")
        (out_dir / f"{args.prefix}.metrics.prom").write_text(mp)
    finally:
        stop_proc(proc)
        log_f.close()

    time.sleep(args.cooldown_s)

    # --- WARM RESTART ---
    warm_port = free_port()
    warm_base = f"http://127.0.0.1:{warm_port}"
    warm_log = out_dir / f"{args.prefix}.service-warm.log"
    wproc, wlog_f = start_server(binary, model_dir, cache_dir, warm_port, warm_log, env)
    warm_cos = 0.0
    try:
        warm_loading_503, warm_ready_s = wait_for_ready(warm_base, wproc, timeout_s=600.0)
        cw, bw, ms_w = http_json("POST", f"{warm_base}/v1/embeddings", {"input": short_text, "dimensions": native_dim, "encoding_format": "float"})
        assert cw == 200
        warm_cos = cosine(np.asarray(bw["data"][0]["embedding"], np.float32), saved_first_text_vec) if saved_first_text_vec is not None else 0.0
        print(f"[warm] READY in {warm_ready_s:.2f}s (loading_503={warm_loading_503}) cos_vs_cold={warm_cos:.10f}", flush=True)
    finally:
        stop_proc(wproc)
        wlog_f.close()
    warm_text_log = warm_log.read_text(encoding="utf-8", errors="replace")
    warm_cache_hit = ("cache_status=hit" in warm_text_log) or ("cache_hit=true" in warm_text_log) or ("cache=hit" in warm_text_log)
    warm_cache_lines = [ln for ln in warm_text_log.splitlines() if "cache" in ln.lower()][:10]

    # --- IOREG AFTER EXIT ---
    lb_after = sample_ioreg("H1xANELoadBalancer")
    (out_dir / f"{args.prefix}.ane-ioreg-after-exit.txt").write_text(lb_after)
    lb_ghost_lines = [ln for ln in lb_after.splitlines() if "ghost-ane-embed" in ln]
    ioreg_clean_after_exit = len(lb_ghost_lines) == 0

    # --- OPTIONAL ANE_TRACE HARDWARE EVIDENCE ---
    trace_info = {"requested": False}
    if args.ane_trace:
        ane_trace = str(Path(args.ane_trace).resolve())
        sleep_trace = out_dir / f"{args.prefix}.trace-sleep.json"
        tr_sleep = subprocess.run([ane_trace, "--interval", "50", "--idle-ms", "300", "--output", str(sleep_trace), "--", "/bin/sleep", "1"], env=env, check=False, timeout=60)
        workload_trace = out_dir / f"{args.prefix}.trace-workload.json"
        workload_log = out_dir / f"{args.prefix}.trace-workload.log"
        workload_py = out_dir / f"{args.prefix}._workload_tmp.py"
        workload_py.write_text(
            "import json, os, signal, socket, subprocess, sys, time, urllib.request\n"
            "exe, mdir, cdir, logp, text = sys.argv[1:6]\n"
            "s = socket.socket(); s.bind(('127.0.0.1', 0)); port = s.getsockname()[1]; s.close()\n"
            "f = open(logp, 'wb')\n"
            "p = subprocess.Popen([exe, '-m', mdir, '--cache-dir', cdir, '--host', '127.0.0.1', '--port', str(port)], stdout=f, stderr=subprocess.STDOUT)\n"
            "try:\n"
            "    deadline = time.monotonic() + 600\n"
            "    while time.monotonic() < deadline:\n"
            "        try:\n"
            "            if urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=5).status == 200: break\n"
            "        except Exception: time.sleep(0.3)\n"
            "    time.sleep(1.0)\n"
            "    body = json.dumps({'input': text, 'input_type': 'raw'}).encode()\n"
            "    for _ in range(10):\n"
            "        req = urllib.request.Request(f'http://127.0.0.1:{port}/v1/embeddings', data=body, headers={'Content-Type': 'application/json'})\n"
            "        urllib.request.urlopen(req, timeout=120).read()\n"
            "finally:\n"
            "    if p.poll() is None:\n"
            "        os.kill(p.pid, signal.SIGTERM)\n"
            "        try: p.wait(timeout=20)\n"
            "        except subprocess.TimeoutExpired: os.kill(p.pid, signal.SIGKILL); p.wait(timeout=10)\n"
            "    f.close()\n",
            encoding="utf-8",
        )
        try:
            tr_work = subprocess.run([ane_trace, "--interval", "50", "--idle-ms", "300", "--output", str(workload_trace), "--", sys.executable, str(workload_py), str(binary), str(model_dir), str(cache_dir), str(workload_log), short_text], env=env, check=False, timeout=1800)
        finally:
            workload_py.unlink(missing_ok=True)
        trace_info = {"requested": True, "sleep_rc": tr_sleep.returncode, "workload_rc": tr_work.returncode, "sleep_trace": sleep_trace.name, "workload_trace": workload_trace.name, "workload_log": workload_log.name}
        print(f"[ane_trace] {trace_info}", flush=True)

    after_snap = snapshot_dir(model_dir)
    all_text_ok = bool(text_results) and all(r["pass"] for r in text_results)
    all_image_ok = bool(image_results) and all(r["pass"] for r in image_results)
    all_audio_reject_ok = bool(audio_reject_results) and all(r["pass"] for r in audio_reject_results)
    all_reject_ok = bool(reject_results) and all(r["pass"] for r in reject_results)
    recovery_ok = (recovery["text_http"] == 200 and recovery["text_cosine_vs_before"] >= 0.999999 and recovery["image_http"] == 200 and recovery["image_cosine_vs_before"] >= 0.999999)
    trace_ok = (not trace_info.get("requested")) or (trace_info.get("sleep_rc") == 0 and trace_info.get("workload_rc") == 0)
    all_pass = bool(
        before_snap == after_snap and all(props_checks.values()) and all(c["ok"] for c in cli_checks)
        and all_text_ok and all_image_ok and all_audio_reject_ok and all_reject_ok and recovery_ok
        and warm_cos >= 0.999999 and warm_cache_hit and ioreg_clean_after_exit and trace_ok
    )
    report = {
        "schema": "ghostane-t50-wemm-4b-acceptance-v1",
        "model_id": "tencent/WeMM-Embedding-4B",
        "engine_model_id": ENGINE_MODEL_ID,
        "model_dir": str(model_dir),
        "binary": str(binary),
        "threshold_cosine_fp16": args.threshold,
        "norm_atol": args.norm_atol,
        "source_readonly_unchanged": before_snap == after_snap,
        "props_checks": props_checks,
        "vision_loaded_after_image": vision_loaded_after_image,
        "cli_checks": cli_checks,
        "cold_start": {"ready_s": round(cold_ready_s, 3), "loading_503_count": cold_loading_503, "pid": cold_pid, "peak_rss_bytes": peak_rss_from_log(cold_log)},
        "warm_start": {"ready_s": round(warm_ready_s, 3), "loading_503_count": warm_loading_503, "cosine_vs_cold": round(warm_cos, 10), "cache_hit": warm_cache_hit, "cache_lines": warm_cache_lines, "peak_rss_bytes": peak_rss_from_log(warm_log)},
        "text_results": text_results,
        "image_results": image_results,
        "audio_reject_results": audio_reject_results,
        "reject_results": reject_results,
        "recovery": recovery,
        "perf": perf,
        "ioreg_clean_after_exit": ioreg_clean_after_exit,
        "anetrace": trace_info,
        "all_pass": all_pass,
    }
    (out_dir / f"{args.prefix}.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {out_dir / (args.prefix + '.json')} all_pass={all_pass}", flush=True)
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())