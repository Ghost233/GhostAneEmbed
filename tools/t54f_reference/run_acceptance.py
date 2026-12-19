#!/usr/bin/env python3
"""Real-process HTTP acceptance runner for T54f Omni-5B video + video_audio.

Assumes the caller holds an exclusive ANE window (ZERO_ANE_PROCS GO).
Uses read-only official Omni-5B checkpoint and isolated HOME/TMPDIR/cache.
Strictly terminates only its exact child PID (never broad pkill).
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import platform
import re
import signal
import socket
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

MIN_COSINE = 0.999
MAX_NORM_ERR = 0.005


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot_dir(root: Path) -> dict:
    return {
        p.name: {"bytes": p.stat().st_size, "mtime_ns": p.stat().st_mtime_ns}
        for p in sorted(root.iterdir())
        if p.is_file()
    }


def data_url(path: Path, mime: str) -> str:
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def video_mime(name: str) -> str:
    ext = Path(name).suffix.lower()
    return {
        ".mp4": "video/mp4",
        ".mov": "video/quicktime",
        ".m4v": "video/x-m4v",
        ".m4a": "audio/mp4",
    }.get(ext, "application/octet-stream")


def rewrite_video_input(http_input, videos_dir: Path, use_data_uri: bool, force_audio_flag=None):
    def map_one(item):
        if isinstance(item, str):
            return item
        out = {}
        for k, v in item.items():
            if k == "video":
                vp = videos_dir / v
                out[k] = data_url(vp, video_mime(v)) if use_data_uri else str(vp)
            elif k == "use_audio_in_video" and force_audio_flag is not None:
                continue
            else:
                out[k] = v
        if "video" in item and force_audio_flag is not None:
            out["use_audio_in_video"] = force_audio_flag
        return out

    if isinstance(http_input, dict):
        return map_one(http_input)
    return [map_one(x) for x in http_input]


def http_json(method: str, url: str, payload: dict | None = None, timeout: float = 600.0):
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
            raw = resp.read().decode("utf-8")
            return resp.status, raw, json.loads(raw), (time.perf_counter() - t0) * 1000.0
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(raw)
        except Exception:
            parsed = {"raw": raw}
        return e.code, raw, parsed, (time.perf_counter() - t0) * 1000.0


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    a64 = np.asarray(a, dtype=np.float64)
    b64 = np.asarray(b, dtype=np.float64)
    na = float(np.linalg.norm(a64))
    nb = float(np.linalg.norm(b64))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a64, b64) / (na * nb))


def check_vec(vec_list, ref_vec: np.ndarray, expected_dim: int):
    vec = np.asarray(vec_list, dtype=np.float32)
    is_finite = bool(np.isfinite(vec).all())
    dim_ok = vec.shape == (expected_dim,)
    norm = float(np.linalg.norm(vec.astype(np.float64)))
    norm_err = abs(norm - 1.0)
    cos = cosine(vec, ref_vec) if (dim_ok and is_finite) else 0.0
    max_abs = float(np.max(np.abs(vec.astype(np.float64) - ref_vec.astype(np.float64)))) if dim_ok else float("inf")
    ok = is_finite and dim_ok and norm_err <= MAX_NORM_ERR and cos >= MIN_COSINE
    return {
        "ok": ok,
        "finite": is_finite,
        "dim": int(vec.shape[0]) if vec.ndim == 1 else -1,
        "norm": norm,
        "norm_err": norm_err,
        "cosine": cos,
        "max_abs": max_abs,
    }


def sample_ioreg(cls_name: str = "H1xANELoadBalancer") -> tuple[str, int]:
    proc = subprocess.run(
        ["ioreg", "-r", "-l", "-c", cls_name, "-w0"],
        capture_output=True,
        text=True,
        check=False,
    )
    txt = proc.stdout
    return txt, txt.count("IOUserClientCreator")


def count_pid_clients(ioreg_txt: str, pid: int) -> int:
    return len(re.findall(rf'"IOUserClientCreator" = "pid {pid}, ghost-ane-embed"', ioreg_txt))


def wait_for_ready(base_url: str, proc: subprocess.Popen, timeout_s: float = 240.0):
    t0 = time.time()
    loading_seen = 0
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited early with code {proc.returncode}")
        try:
            code, _, body, _ = http_json("GET", f"{base_url}/health", timeout=5.0)
            if code == 200 and body.get("status") == "ok":
                return time.time() - t0, loading_seen
            if code == 503:
                loading_seen += 1
        except Exception:
            pass
        time.sleep(0.25)
    raise TimeoutError(f"server not ready after {timeout_s}s")


def parse_new_log_lines(log_path: Path, offset: int) -> tuple[str, int]:
    raw = log_path.read_text(errors="replace")
    return raw[offset:], len(raw)


def extract_field(text: str, key: str) -> str | None:
    m = re.search(rf"\b{re.escape(key)}=(\[[^\]]*\]|[^\s]+)", text)
    return m.group(1) if m else None


def extract_internal(text: str) -> dict:
    keys = ("tokens", "chunks", "dim", "grid", "decode_ms", "preprocess_ms", "features_ms",
            "vision_forward_ms", "audio_forward_ms", "ane_forward_ms", "cpu_aux_ms", "total_ms",
            "ane_kernels", "peak_rss_mb")
    out = {}
    for key in keys:
        value = extract_field(text, key)
        if value is not None:
            out[key] = value
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--reference-dir", required=True)
    ap.add_argument("--pure-videos-dir", required=True)
    ap.add_argument("--va-videos-dir", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--home-dir", required=True)
    ap.add_argument("--tmp-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--prefix", default="t54f-omni-5b-video")
    ap.add_argument("--pcm-reference-dir", default=None, help="optional reference dir for PCM 16k mono localization control")
    ap.add_argument("--pcm-control-video", default=None, help="optional PCM control MOV path")
    args = ap.parse_args()

    binary = Path(args.binary).resolve()
    model_dir = Path(args.model_dir).resolve()
    ref_dir = Path(args.reference_dir).resolve()
    pure_dir = Path(args.pure_videos_dir).resolve()
    va_dir = Path(args.va_videos_dir).resolve()
    pcm_ref_dir = Path(args.pcm_reference_dir).resolve() if args.pcm_reference_dir else None
    pcm_control_path = Path(args.pcm_control_video).resolve() if args.pcm_control_video else None
    cache_dir = Path(args.cache_dir).resolve()
    home_dir = Path(args.home_dir).resolve()
    tmp_dir = Path(args.tmp_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    home_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    before_snap = snapshot_dir(model_dir)
    manifest = json.loads((ref_dir / "manifest.json").read_text())
    out_dim = int(manifest["output_dimension"])

    port = free_port()
    base_url = f"http://127.0.0.1:{port}"
    log_path = out_dir / f"{args.prefix}.service.log"

    env = os.environ.copy()
    env["HOME"] = str(home_dir)
    env["CFFIXED_USER_HOME"] = str(home_dir)
    env["TMPDIR"] = str(tmp_dir)

    cmd = [
        str(binary),
        "-m", str(model_dir),
        "--cache-dir", str(cache_dir),
        "--host", "127.0.0.1",
        "--port", str(port),
    ]

    report = {
        "schema": "ghostane-t54f-omni-5b-video-acceptance-v1",
        "binary": str(binary),
        "binary_sha256": sha256_file(binary),
        "model_dir": str(model_dir),
        "model_id": manifest["model_id"],
        "output_dimension": out_dim,
        "model_geometry": {
            "mrl_dimensions": manifest.get("mrl_dimensions"),
            "tokens_per_audio_chunk": manifest.get("tokens_per_audio_chunk"),
            "audio_config": manifest.get("audio_config"),
        },
        "reference_manifest_sha256": sha256_file(ref_dir / "manifest.json"),
        "cmd": cmd,
        "host": {"system": platform.system(), "release": platform.release(),
                 "mac_ver": platform.mac_ver()[0], "machine": platform.machine()},
        "environment": {"cache_dir": str(cache_dir), "home_dir": str(home_dir), "tmp_dir": str(tmp_dir)},
        "pure_video_results": [],
        "video_audio_results": [],
        "mrl_results": [],
        "batch_result": None,
        "rejection_results": [],
        "recovery_results": {},
        "ioreg": {},
        "pcm_control_result": None,
        "performance_summary": {},
        "service_log_summary": {},
        "all_passed": False,
    }
    raw_responses = {
        "schema": "ghostane-t54f-omni-5b-video-responses-v1",
        "pure": {},
        "va": {},
        "mrl": [],
        "batch": None,
        "text_single": None,
        "pcm_control": None,
    }

    log_file = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT, env=env)
    report["server_pid"] = proc.pid
    log_offset = 0

    try:
        ready_s, loading_503 = wait_for_ready(base_url, proc)
        report["ready_s"] = round(ready_s, 3)
        report["loading_503_count"] = loading_503
        print(f"Server PID {proc.pid} READY in {ready_s:.2f}s (loading_503={loading_503})", flush=True)

        _, _, props_init, _ = http_json("GET", f"{base_url}/props")
        _, _, models_init, _ = http_json("GET", f"{base_url}/v1/models")
        (out_dir / f"{args.prefix}.props-initial.json").write_text(json.dumps(props_init, indent=2) + "\n")
        report["props_initial"] = props_init
        report["models_initial"] = models_init
        _, log_offset = parse_new_log_lines(log_path, 0)

        # Baseline text invariance before media
        text_payload = {"model": props_init.get("model", "wemm-embedding-omni-5b"), "input": "Omni 5B text invariance check."}
        t_code0, t_raw0, t_body0, t_ms0 = http_json("POST", f"{base_url}/v1/embeddings", text_payload)
        assert t_code0 == 200 and len(t_body0["data"]) == 1
        report["text_baseline_before"] = {
            "http_status": t_code0,
            "sha256": hashlib.sha256(t_raw0.encode("utf-8")).hexdigest(),
            "prompt_tokens": t_body0["usage"]["prompt_tokens"],
            "latency_ms": round(t_ms0, 2),
        }

        # 1. Pure-video cases
        initial_pv_raw = None
        props_after_video_saved = False
        for case in manifest["pure_video_cases"]:
            npz = np.load(ref_dir / case["vector_file"])
            ref_final = npz["final"]
            ref_multi = npz["final_multi"]
            path_inp = rewrite_video_input(case["http_input"], pure_dir, use_data_uri=False)
            uri_inp = rewrite_video_input(case["http_input"], pure_dir, use_data_uri=True)

            code_p, raw_p, body_p, ms_p = http_json("POST", f"{base_url}/v1/embeddings", {"input": path_inp})
            new_log, log_offset = parse_new_log_lines(log_path, log_offset)
            code_u, raw_u, body_u, ms_u = http_json("POST", f"{base_url}/v1/embeddings", {"input": uri_inp})
            _, log_offset = parse_new_log_lines(log_path, log_offset)

            if not props_after_video_saved:
                _, _, props_av, _ = http_json("GET", f"{base_url}/props")
                (out_dir / f"{args.prefix}.props-after-pure-video.json").write_text(json.dumps(props_av, indent=2) + "\n")
                report["props_after_pure_video"] = props_av
                props_after_video_saved = True

            if case["id"] == "pv-mp4-only":
                initial_pv_raw = raw_p

            single_vec_ok = (code_p == 200 and len(body_p.get("data", [])) == 1)
            chk = check_vec(body_p["data"][0]["embedding"], ref_final, out_dim) if single_vec_ok else {"ok": False}
            cos_multi = cosine(np.asarray(body_p["data"][0]["embedding"], dtype=np.float32), ref_multi) if single_vec_ok else 0.0
            tok_actual = body_p.get("usage", {}).get("prompt_tokens") if code_p == 200 else None
            tok_ok = tok_actual == case["token_count"]
            uri_eq = (code_u == 200 and raw_p == raw_u)
            logged_indices = extract_field(new_log, "frame_indices")
            logged_ts = extract_field(new_log, "token_timestamps")
            logged_rts = extract_field(new_log, "rendered_timestamps")
            logged_grid = extract_field(new_log, "grid")
            logged_vdev = extract_field(new_log, "vision_device")
            expected_indices = "[" + ",".join(str(x) for x in case["frame_indices"]) + "]"
            expected_rts = "[" + ",".join(f"{x:.1f}" for x in case["video_timestamps"]) + "]"
            expected_grid = "x".join(str(x) for x in case["video_grid_thw"])
            raw_responses["pure"][case["id"]] = {
                "http_status_path": code_p, "http_status_uri": code_u,
                "body_path": body_p, "body_uri": body_u,
            }
            passed = bool(
                single_vec_ok and chk["ok"] and cos_multi >= MIN_COSINE and tok_ok and uri_eq
                and logged_indices == expected_indices and logged_rts == expected_rts and logged_grid == expected_grid
            )
            print(
                f"[pure] {case['id']}: HTTP={code_p} tok={tok_actual}/{case['token_count']} "
                f"cos={chk.get('cosine', 0):.8f} cos_multi={cos_multi:.8f} uri_eq={uri_eq} "
                f"grid={logged_grid} rts={logged_rts} ms={ms_p:.1f} -> {'PASS' if passed else 'FAIL'}",
                flush=True,
            )
            report["pure_video_results"].append({
                "id": case["id"],
                "mode": case["mode"],
                "video": case["video"],
                "http_status": code_p,
                "single_vector": single_vec_ok,
                "prompt_tokens": tok_actual,
                "expected_tokens": case["token_count"],
                "token_match": tok_ok,
                "path_equals_data_uri": uri_eq,
                "metrics": chk,
                "cosine_vs_multiframe_ref": cos_multi,
                "latency_ms_path": round(ms_p, 2),
                "latency_ms_uri": round(ms_u, 2),
                "expected_frame_indices": expected_indices,
                "logged_frame_indices": logged_indices,
                "expected_rendered_timestamps": expected_rts,
                "logged_rendered_timestamps": logged_rts,
                "logged_token_timestamps": logged_ts,
                "expected_grid": expected_grid,
                "logged_grid": logged_grid,
                "vision_device": logged_vdev,
                "peak_rss_mb": extract_field(new_log, "peak_rss_mb"),
                "internal_timing": extract_internal(new_log),
                "passed": passed,
            })

            if case["mrl_dimensions"]:
                for d in case["mrl_dimensions"]:
                    m_code, _, m_body, m_ms = http_json(
                        "POST", f"{base_url}/v1/embeddings", {"input": path_inp, "dimensions": d}
                    )
                    _, log_offset = parse_new_log_lines(log_path, log_offset)
                    m_chk = check_vec(m_body["data"][0]["embedding"], npz[f"mrl_{d}"], d) if (m_code == 200 and len(m_body.get("data", [])) == 1) else {"ok": False}
                    print(f"  [pure-mrl] {case['id']} dim={d}: HTTP={m_code} cos={m_chk.get('cosine',0):.8f} norm_err={m_chk.get('norm_err',0):.2e} -> {'PASS' if m_chk['ok'] else 'FAIL'}", flush=True)
                    report["mrl_results"].append({
                        "scope": "pure-video", "id": case["id"], "dimension": d,
                        "http_status": m_code, "metrics": m_chk, "latency_ms": round(m_ms, 2), "passed": m_chk["ok"],
                    })
                    raw_responses["mrl"].append({
                        "scope": "pure-video", "id": case["id"], "dimension": d,
                        "http_status": m_code, "body": m_body,
                    })

        # 2. Same-clip with vs without audio cases
        initial_va_raw = None
        props_after_va_saved = False
        batch_inputs = ["batch text item"]
        batch_refs = []
        single_text_code, _, single_text_body, _ = http_json("POST", f"{base_url}/v1/embeddings", {"input": "batch text item"})
        assert single_text_code == 200
        batch_refs.append(("text", np.asarray(single_text_body["data"][0]["embedding"], dtype=np.float32), single_text_body["usage"]["prompt_tokens"]))
        _, log_offset = parse_new_log_lines(log_path, log_offset)

        for case in manifest["video_audio_cases"]:
            npz = np.load(ref_dir / case["vector_file"])
            ref_joint = npz["final"]
            ref_visual = npz["visual_final"]

            j_path_inp = rewrite_video_input(case["http_input"], va_dir, use_data_uri=False)
            j_uri_inp = rewrite_video_input(case["http_input"], va_dir, use_data_uri=True)
            v_omit_inp = rewrite_video_input(case["visual_http_input"], va_dir, use_data_uri=False, force_audio_flag=None)
            v_false_inp = rewrite_video_input(case["visual_http_input"], va_dir, use_data_uri=False, force_audio_flag=False)

            cj, raw_j, body_j, ms_j = http_json("POST", f"{base_url}/v1/embeddings", {"input": j_path_inp})
            log_j, log_offset = parse_new_log_lines(log_path, log_offset)

            if not props_after_va_saved:
                _, _, props_va, _ = http_json("GET", f"{base_url}/props")
                (out_dir / f"{args.prefix}.props-after-video-audio.json").write_text(json.dumps(props_va, indent=2) + "\n")
                report["props_after_video_audio"] = props_va
                props_after_va_saved = True

            # Sample ioreg WITH -l during active ANE load!
            if case["id"] == "va-chord-gradient-mp4-text":
                io_txt, io_total = sample_ioreg("H1xANELoadBalancer")
                io_h11, _ = sample_ioreg("H11ANEIn")
                (out_dir / f"{args.prefix}.ane-ioreg-during.txt").write_text(io_txt)
                (out_dir / f"{args.prefix}.ane-ioreg-H11ANEIn.txt").write_text(io_h11)
                report["ioreg"]["during_total_clients"] = io_total
                report["ioreg"]["during_pid_clients"] = count_pid_clients(io_txt, proc.pid)

            cju, raw_ju, _, ms_ju = http_json("POST", f"{base_url}/v1/embeddings", {"input": j_uri_inp})
            _, log_offset = parse_new_log_lines(log_path, log_offset)

            cv, raw_v, body_v, ms_v = http_json("POST", f"{base_url}/v1/embeddings", {"input": v_omit_inp})
            log_v, log_offset = parse_new_log_lines(log_path, log_offset)
            cvf, raw_vf, _, ms_vf = http_json("POST", f"{base_url}/v1/embeddings", {"input": v_false_inp})
            _, log_offset = parse_new_log_lines(log_path, log_offset)

            if case["id"] == "va-motion-tone-only":
                initial_va_raw = raw_j
                batch_inputs.append(v_omit_inp)
                batch_refs.append(("visual", ref_visual, case["visual"]["token_count"]))
                batch_inputs.append(j_path_inp)
                batch_refs.append(("joint", ref_joint, case["token_count"]))

            j_single = (cj == 200 and len(body_j.get("data", [])) == 1)
            v_single = (cv == 200 and len(body_v.get("data", [])) == 1)
            j_chk = check_vec(body_j["data"][0]["embedding"], ref_joint, out_dim) if j_single else {"ok": False}
            v_chk = check_vec(body_v["data"][0]["embedding"], ref_visual, out_dim) if v_single else {"ok": False}
            j_tok = body_j.get("usage", {}).get("prompt_tokens") if cj == 200 else None
            v_tok = body_v.get("usage", {}).get("prompt_tokens") if cv == 200 else None
            j_uri_eq = (cju == 200 and raw_j == raw_ju)
            v_false_eq = (cvf == 200 and raw_v == raw_vf)
            cos_jv_actual = cosine(
                np.asarray(body_j["data"][0]["embedding"], dtype=np.float32),
                np.asarray(body_v["data"][0]["embedding"], dtype=np.float32),
            ) if (j_single and v_single) else 0.0
            cos_jv_ref = case["stats"]["cosine_joint_vs_visual"]

            expected_groups = "[" + ",".join(str(x) for x in case["audio_group_tokens"]) + "]"
            logged_groups = extract_field(log_j, "audio_group_tokens")
            logged_j_grid = extract_field(log_j, "grid")
            expected_j_grid = "x".join(str(x) for x in case["video_grid_thw"])
            logged_j_rts = extract_field(log_j, "rendered_timestamps")
            expected_j_rts = "[" + ",".join(f"{x:.1f}" for x in case["video_timestamps"]) + "]"
            raw_responses["va"][case["id"]] = {
                "joint_path": {"http_status": cj, "body": body_j, "raw": raw_j},
                "joint_uri": {"http_status": cju, "body": body_j},
                "visual_omit": {"http_status": cv, "body": body_v, "raw": raw_v},
                "visual_false": {"http_status": cvf, "body": body_v},
            }
            logged_a_chunks = extract_field(log_j, "audio_chunks")
            logged_a_tokens = extract_field(log_j, "audio_tokens")
            logged_v_grid = extract_field(log_v, "grid")
            expected_v_grid = "x".join(str(x) for x in case["visual"]["video_grid_thw"])
            budget_ok = (
                logged_a_tokens == str(case["audio_tokens"])
                and logged_a_chunks == str(case["audio_chunks"])
                and logged_groups == expected_groups
                and (int(case["audio_tokens"]) + case["av_budget"]["visual_tokens_budget"] == 8192)
            )
            passed = bool(
                j_single and v_single and j_chk["ok"] and v_chk["ok"]
                and j_tok == case["token_count"] and v_tok == case["visual"]["token_count"]
                and j_uri_eq and v_false_eq and budget_ok
                and logged_j_grid == expected_j_grid and logged_j_rts == expected_j_rts
                and logged_v_grid == expected_v_grid
                and abs(cos_jv_actual - cos_jv_ref) < 0.01
            )
            print(
                f"[va] {case['id']}: J(HTTP={cj} tok={j_tok}/{case['token_count']} cos={j_chk.get('cosine',0):.8f} "
                f"grid={logged_j_grid} a={logged_a_chunks}c/{logged_a_tokens}t groups={logged_groups} ms={ms_j:.1f}) | "
                f"V(HTTP={cv} tok={v_tok}/{case['visual']['token_count']} cos={v_chk.get('cosine',0):.8f} "
                f"grid={logged_v_grid} false_eq={v_false_eq} ms={ms_v:.1f}) | "
                f"jv={cos_jv_actual:.4f}/{cos_jv_ref:.4f} -> {'PASS' if passed else 'FAIL'}",
                flush=True,
            )
            report["video_audio_results"].append({
                "id": case["id"],
                "mode": case["mode"],
                "video": case["video"],
                "joint": {
                    "http_status": cj,
                    "single_vector": j_single,
                    "prompt_tokens": j_tok,
                    "expected_tokens": case["token_count"],
                    "path_equals_data_uri": j_uri_eq,
                    "metrics": j_chk,
                    "latency_ms_path": round(ms_j, 2),
                    "latency_ms_uri": round(ms_ju, 2),
                    "expected_grid": expected_j_grid,
                    "logged_grid": logged_j_grid,
                    "expected_rendered_timestamps": expected_j_rts,
                    "logged_rendered_timestamps": logged_j_rts,
                    "expected_audio_group_tokens": expected_groups,
                    "logged_audio_group_tokens": logged_groups,
                    "audio_chunks": logged_a_chunks,
                    "audio_tokens": logged_a_tokens,
                    "av_budget": case["av_budget"],
                    "budget_ok": budget_ok,
                    "peak_rss_mb": extract_field(log_j, "peak_rss_mb"),
                    "internal_timing": extract_internal(log_j),
                },
                "visual": {
                    "http_status": cv,
                    "single_vector": v_single,
                    "prompt_tokens": v_tok,
                    "expected_tokens": case["visual"]["token_count"],
                    "false_equals_omitted": v_false_eq,
                    "metrics": v_chk,
                    "latency_ms_omit": round(ms_v, 2),
                    "latency_ms_false": round(ms_vf, 2),
                    "expected_grid": expected_v_grid,
                    "logged_grid": logged_v_grid,
                    "peak_rss_mb": extract_field(log_v, "peak_rss_mb"),
                    "internal_timing": extract_internal(log_v),
                },
                "cosine_joint_vs_visual_actual": cos_jv_actual,
                "cosine_joint_vs_visual_ref": cos_jv_ref,
                "passed": passed,
            })

            if case["mrl_dimensions"]:
                for d in case["mrl_dimensions"]:
                    mcj, _, mbj, msj = http_json("POST", f"{base_url}/v1/embeddings", {"input": j_path_inp, "dimensions": d})
                    mcv, _, mbv, msv = http_json("POST", f"{base_url}/v1/embeddings", {"input": v_omit_inp, "dimensions": d})
                    _, log_offset = parse_new_log_lines(log_path, log_offset)
                    chkj = check_vec(mbj["data"][0]["embedding"], npz[f"mrl_{d}"], d) if (mcj == 200 and len(mbj.get("data", [])) == 1) else {"ok": False}
                    chkv = check_vec(mbv["data"][0]["embedding"], npz[f"visual_mrl_{d}"], d) if (mcv == 200 and len(mbv.get("data", [])) == 1) else {"ok": False}
                    print(f"  [va-mrl] {case['id']} dim={d}: J_cos={chkj.get('cosine',0):.8f} V_cos={chkv.get('cosine',0):.8f} -> {'PASS' if (chkj['ok'] and chkv['ok']) else 'FAIL'}", flush=True)
                    report["mrl_results"].append({
                        "scope": "joint", "id": case["id"], "dimension": d,
                        "http_status": mcj, "metrics": chkj, "latency_ms": round(msj, 2), "passed": chkj["ok"],
                    })
                    report["mrl_results"].append({
                        "scope": "visual", "id": case["id"], "dimension": d,
                        "http_status": mcv, "metrics": chkv, "latency_ms": round(msv, 2), "passed": chkv["ok"],
                    })
                    raw_responses["mrl"].append({
                        "scope": "joint", "id": case["id"], "dimension": d,
                        "http_status": mcj, "body": mbj,
                    })
                    raw_responses["mrl"].append({
                        "scope": "visual", "id": case["id"], "dimension": d,
                        "http_status": mcv, "body": mbv,
                    })


        # 2b. Optional 16 kHz mono PCM localization control (same H.264 stream, no AAC resampling).
        if pcm_ref_dir is not None:
            pcm_manifest = json.loads((pcm_ref_dir / "manifest.json").read_text())
            pcase = next(
                c for c in pcm_manifest["video_audio_cases"]
                if c["id"] == "va-chord-gradient-pcm16k-control"
            )
            pnpz = np.load(pcm_ref_dir / pcase["vector_file"])
            pdir = pcm_control_path.parent if pcm_control_path is not None else va_dir
            p_joint_inp = rewrite_video_input(pcase["http_input"], pdir, use_data_uri=False)
            p_visual_inp = rewrite_video_input(pcase["visual_http_input"], pdir, use_data_uri=False, force_audio_flag=None)
            pcj, praw_j, pbody_j, pms_j = http_json("POST", f"{base_url}/v1/embeddings", {"input": p_joint_inp})
            plog_j, log_offset = parse_new_log_lines(log_path, log_offset)
            pcv, praw_v, pbody_v, pms_v = http_json("POST", f"{base_url}/v1/embeddings", {"input": p_visual_inp})
            plog_v, log_offset = parse_new_log_lines(log_path, log_offset)
            pj_ok = (pcj == 200 and len(pbody_j.get("data", [])) == 1)
            pv_ok = (pcv == 200 and len(pbody_v.get("data", [])) == 1)
            pj_chk = check_vec(pbody_j["data"][0]["embedding"], pnpz["final"], out_dim) if pj_ok else {"ok": False}
            pv_chk = check_vec(pbody_v["data"][0]["embedding"], pnpz["visual_final"], out_dim) if pv_ok else {"ok": False}
            pj_tok = pbody_j.get("usage", {}).get("prompt_tokens") if pcj == 200 else None
            pv_tok = pbody_v.get("usage", {}).get("prompt_tokens") if pcv == 200 else None
            p_logged_groups = extract_field(plog_j, "audio_group_tokens")
            p_expected_groups = "[" + ",".join(str(x) for x in pcase["audio_group_tokens"]) + "]"
            p_logged_grid = extract_field(plog_j, "grid")
            p_expected_grid = "x".join(str(x) for x in pcase["video_grid_thw"])
            p_logged_rts = extract_field(plog_j, "rendered_timestamps")
            p_expected_rts = "[" + ",".join(f"{x:.1f}" for x in pcase["video_timestamps"]) + "]"
            p_passed = bool(
                pj_ok and pv_ok and pj_chk["ok"] and pv_chk["ok"]
                and pj_tok == pcase["token_count"] and pv_tok == pcase["visual"]["token_count"]
                and p_logged_groups == p_expected_groups and p_logged_grid == p_expected_grid
                and p_logged_rts == p_expected_rts
            )
            print(
                f"[pcm-control] {pcase['id']}: J(HTTP={pcj} tok={pj_tok}/{pcase['token_count']} "
                f"cos={pj_chk.get('cosine',0):.8f} grid={p_logged_grid} groups={p_logged_groups}) | "
                f"V(HTTP={pcv} tok={pv_tok}/{pcase['visual']['token_count']} cos={pv_chk.get('cosine',0):.8f}) "
                f"-> {'PASS' if p_passed else 'FAIL'}",
                flush=True,
            )
            report["pcm_control_result"] = {
                "id": pcase["id"],
                "mode": pcase["mode"],
                "video": str(pcm_control_path or (pdir / pcase["video"])),
                "video_sha256": pcase["video_sha256"],
                "joint": {
                    "http_status": pcj, "single_vector": pj_ok, "prompt_tokens": pj_tok,
                    "expected_tokens": pcase["token_count"], "metrics": pj_chk,
                    "latency_ms": round(pms_j, 2), "logged_grid": p_logged_grid,
                    "logged_rendered_timestamps": p_logged_rts, "logged_audio_group_tokens": p_logged_groups,
                },
                "visual": {
                    "http_status": pcv, "single_vector": pv_ok, "prompt_tokens": pv_tok,
                    "expected_tokens": pcase["visual"]["token_count"], "metrics": pv_chk,
                    "latency_ms": round(pms_v, 2),
                },
                "passed": p_passed,
            }
            raw_responses["pcm_control"] = {
                "joint": {"http_status": pcj, "body": pbody_j, "raw": praw_j},
                "visual": {"http_status": pcv, "body": pbody_v, "raw": praw_v},
            }

        # 3. Mixed batch check: [text, visual-only video, joint video-audio]
        b_code, _, b_body, b_ms = http_json("POST", f"{base_url}/v1/embeddings", {"input": batch_inputs})
        batch_log, log_offset = parse_new_log_lines(log_path, log_offset)
        b_items = []
        b_ok = (b_code == 200 and len(b_body.get("data", [])) == len(batch_refs))
        if b_ok:
            for idx, (label, ref_vec, exp_tok) in enumerate(batch_refs):
                ic = check_vec(b_body["data"][idx]["embedding"], ref_vec, out_dim)
                b_items.append({"index": idx, "kind": label, "metrics": ic})
                b_ok = b_ok and ic["ok"]
        report["batch_result"] = {"http_status": b_code, "count": len(b_body.get("data", [])), "latency_ms": round(b_ms, 2), "items": b_items, "peak_rss_mb": extract_field(batch_log, "peak_rss_mb"), "passed": b_ok}
        raw_responses["batch"] = {"http_status": b_code, "count": len(b_body.get("data", [])), "body": b_body}
        raw_responses["text_single"] = {"http_status": single_text_code, "body": single_text_body}
        print(f"[batch] mixed [text,visual,joint]: HTTP={b_code} count={len(b_body.get('data',[]))} -> {'PASS' if b_ok else 'FAIL'}", flush=True)

        # 4. Explicit HTTP 400 rejections
        invalid_mrl_high = out_dim + 1
        reject_cases = [
            ("video-no-audio-with-flag", {"input": {"video": str(va_dir / "video_no_audio_2s.mp4"), "use_audio_in_video": True}}),
            ("audio-only-container-as-video", {"input": {"video": str(va_dir / "audio_only_2s.m4a"), "use_audio_in_video": False}}),
            ("simultaneous-video-and-separate-audio", {"input": {"video": str(va_dir / "video_motion_tone_2s.mov"), "audio": str(va_dir / "audio_only_2s.m4a"), "use_audio_in_video": True}}),
            ("reversed-audio-video-placeholders", {"input": {"text": "<|audio|> <|video|>", "video": str(va_dir / "video_motion_tone_2s.mov"), "use_audio_in_video": True}}),
            ("separated-video-text-audio-placeholders", {"input": {"text": "<|video|> gap <|audio|>", "video": str(va_dir / "video_motion_tone_2s.mov"), "use_audio_in_video": True}}),
            ("remote-video-url", {"input": {"video": "https://example.com/nonexistent.mp4"}}),
            ("corrupt-video-data-uri", {"input": {"video": "data:video/mp4;base64,AAAA"}}),
            (f"invalid-mrl-dim-{invalid_mrl_high}", {"input": {"video": str(pure_dir / "video_gradient_41f_64x64.mp4")}, "dimensions": invalid_mrl_high}),
            ("invalid-mrl-dim-0", {"input": {"video": str(pure_dir / "video_gradient_41f_64x64.mp4")}, "dimensions": 0}),
            ("duplicate-video-placeholders", {"input": {"text": "<|video|> <|video|>", "video": str(pure_dir / "video_gradient_41f_64x64.mp4")}}),
        ]
        for rname, payload in reject_cases:
            rc, rraw, _, _ = http_json("POST", f"{base_url}/v1/embeddings", payload)
            ok = rc == 400
            print(f"[reject] {rname}: HTTP={rc} -> {'PASS' if ok else 'FAIL'}", flush=True)
            report["rejection_results"].append({"id": rname, "expected": 400, "actual": rc, "body": rraw[:240], "passed": ok})

        # 5. Recovery & invariance checks
        rc_pv, raw_pv2, _, _ = http_json("POST", f"{base_url}/v1/embeddings", {"input": {"video": str(pure_dir / "video_gradient_41f_64x64.mp4")}})
        rc_va, raw_va2, _, _ = http_json("POST", f"{base_url}/v1/embeddings", {"input": {"video": str(va_dir / "video_motion_tone_2s.mov"), "use_audio_in_video": True}})
        rc_tx, raw_tx2, _, _ = http_json("POST", f"{base_url}/v1/embeddings", text_payload)
        pv_rec_ok = (rc_pv == 200 and raw_pv2 == initial_pv_raw)
        va_rec_ok = (rc_va == 200 and raw_va2 == initial_va_raw)
        tx_inv_ok = (rc_tx == 200 and hashlib.sha256(raw_tx2.encode("utf-8")).hexdigest() == report["text_baseline_before"]["sha256"])
        report["recovery_results"] = {
            "pure_video_byte_identical": pv_rec_ok,
            "video_audio_byte_identical": va_rec_ok,
            "text_invariance_byte_identical": tx_inv_ok,
            "passed": pv_rec_ok and va_rec_ok and tx_inv_ok,
        }
        print(f"[recovery] pv={pv_rec_ok} va={va_rec_ok} text={tx_inv_ok}", flush=True)

    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)
        log_file.close()

    # After exit, confirm exact PID ANE client count returned to 0
    time.sleep(0.5)
    io_after, io_after_total = sample_ioreg("H1xANELoadBalancer")
    report["ioreg"]["after_total_clients"] = io_after_total
    report["ioreg"]["after_pid_clients"] = count_pid_clients(io_after, proc.pid)
    report["server_exit_code"] = proc.returncode

    after_snap = snapshot_dir(model_dir)
    report["source_readonly_unchanged"] = before_snap == after_snap

    def summarize_ms(values):
        vals = sorted(float(v) for v in values if v is not None)
        if not vals:
            return None

        def pct(p):
            idx = (len(vals) - 1) * p
            lo = int(idx)
            hi = min(lo + 1, len(vals) - 1)
            return vals[lo] + (vals[hi] - vals[lo]) * (idx - lo)

        return {"n": len(vals), "min": round(vals[0], 2), "p50": round(pct(0.5), 2),
                "p95": round(pct(0.95), 2), "max": round(vals[-1], 2)}

    pure_ms = [r["latency_ms_path"] for r in report["pure_video_results"]]
    joint_ms = [r["joint"]["latency_ms_path"] for r in report["video_audio_results"]]
    visual_ms = [r["visual"]["latency_ms_omit"] for r in report["video_audio_results"]]
    rss_values = []
    for r in report["pure_video_results"]:
        if r.get("peak_rss_mb") is not None:
            rss_values.append(float(r["peak_rss_mb"]))
    for r in report["video_audio_results"]:
        for key in ("joint", "visual"):
            if r[key].get("peak_rss_mb") is not None:
                rss_values.append(float(r[key]["peak_rss_mb"]))
    batch = report.get("batch_result") or {}
    batch_throughput = None
    if batch.get("latency_ms") and batch.get("count"):
        batch_throughput = round(batch["count"] / (batch["latency_ms"] / 1000.0), 4)
    if batch.get("peak_rss_mb") is not None:
        rss_values.append(float(batch["peak_rss_mb"]))
    report["performance_summary"] = {
        "method": "HTTP end-to-end wall latency per request; percentiles linear interpolation over sorted samples",
        "ready_s": report.get("ready_s"),
        "loading_503_count": report.get("loading_503_count"),
        "pure_video_path_ms": summarize_ms(pure_ms),
        "joint_video_audio_path_ms": summarize_ms(joint_ms),
        "visual_only_on_av_clips_ms": summarize_ms(visual_ms),
        "all_primary_media_path_ms": summarize_ms(pure_ms + joint_ms + visual_ms),
        "peak_rss_mb_max": round(max(rss_values), 1) if rss_values else None,
        "batch": {"count": batch.get("count"), "latency_ms": batch.get("latency_ms"),
                  "effective_items_per_s": batch_throughput},
    }

    full_log = log_path.read_text(errors="replace")

    def kv_line(marker):
        line = next((ln for ln in full_log.splitlines() if marker in ln), None)
        if line is None:
            return None
        return {k: v for k, v in re.findall(r"([A-Za-z0-9_]+)=([^\s]+)", line)}

    report["service_log_summary"] = {
        "prepared": kv_line("wemm ANE trunk prepared:"),
        "engine_ready": kv_line("embedding engine ready:"),
        "quant": kv_line("wemm ane quant:"),
        "vision_tower_ready": kv_line("wemm vision tower ready:"),
        "audio_tower_ready": kv_line("wemm audio tower ready:"),
    }

    all_ok = (
        all(r["passed"] for r in report["pure_video_results"])
        and all(r["passed"] for r in report["video_audio_results"])
        and all(r["passed"] for r in report["mrl_results"])
        and bool(report["batch_result"] and report["batch_result"]["passed"])
        and all(r["passed"] for r in report["rejection_results"])
        and bool(report["recovery_results"].get("passed"))
        and report["ioreg"].get("during_pid_clients", 0) > 0
        and report["ioreg"].get("after_pid_clients", -1) == 0
        and report["source_readonly_unchanged"]
    )
    report["all_passed"] = all_ok

    (out_dir / f"{args.prefix}.ane-ioreg-after.txt").write_text(io_after)
    out_responses = out_dir / f"{args.prefix}.responses.json"
    out_responses.write_text(json.dumps(raw_responses, ensure_ascii=False) + "\n")
    report["responses_file"] = out_responses.name
    report["responses_bytes"] = out_responses.stat().st_size
    out_json = out_dir / f"{args.prefix}.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(f"Saved {out_json} all_passed={all_ok} during_ane={report['ioreg'].get('during_pid_clients')} after_ane={report['ioreg'].get('after_pid_clients')}", flush=True)
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
