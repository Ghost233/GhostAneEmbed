#!/usr/bin/env python3
"""Collect reproducible T54h WeMM-Embedding-2B audio-less video evidence from the real engine.

External acceptance tooling only (never imported by ghost-ane-embed). Starts
the real native binary through its public CLI, drives only /health, /props,
/v1/models and POST /v1/embeddings, records cold+warm cache startups, official
PyTorch FP32 video reference comparisons, path/data-URI equality, token
usage/grid/frame order, MRL 64..2048, no-audio rejections with recovery,
latency samples, logs and hashes into --out-dir/--prefix.*.
"""
from __future__ import annotations
import argparse, base64, datetime, hashlib, json, os, platform, re, signal, socket, subprocess, sys, tempfile, time, urllib.error, urllib.request
from pathlib import Path
import numpy as np


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p


def read_tail(path, offset=0):
    with open(path, "rb") as f:
        f.seek(offset); data = f.read(); return data.decode("utf-8", "replace"), offset + len(data)


class Service:
    def __init__(self, args, cache_dir, home, log_path, port):
        self.args = args; self.cache_dir = cache_dir; self.home = home; self.log_path = log_path; self.port = port
        self.proc = None; self.offset = 0

    def start(self):
        os.makedirs(self.home, exist_ok=True)
        env = dict(os.environ); env.update(HOME=self.home, CFFIXED_USER_HOME=self.home, TMPDIR=self.home)
        env.pop("GHOSTANE_ANE_LIBRARY_PATH", None)
        self.out = open(str(self.log_path).replace(".log", ".stdout"), "wb")
        self.err = open(self.log_path, "wb")
        cmd = [self.args.binary, "-m", self.args.model_dir, "--host", "127.0.0.1", "--port", str(self.port), "--cache-dir", self.cache_dir]
        self.command = cmd
        self.proc = subprocess.Popen(cmd, stdout=self.out, stderr=self.err, env=env)
        self.t0 = time.monotonic()

    def request(self, method, path, body=None, timeout=900):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", data=data, method=method,
                                     headers={"Content-Type": "application/json"} if data is not None else {})
        t0 = time.monotonic()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                raw = r.read(); status = r.status
        except urllib.error.HTTPError as e:
            raw = e.read(); status = e.code
        except Exception as e:
            return {"status": 0, "body": "", "error": repr(e), "wall_ms": (time.monotonic() - t0) * 1000}
        return {"status": status, "body": raw.decode("utf-8"), "wall_ms": (time.monotonic() - t0) * 1000}

    def new_log_text(self):
        text, self.offset = read_tail(self.log_path, self.offset); return text

    def stop(self):
        if self.proc is None: return None
        if self.proc.poll() is None:
            self.proc.send_signal(signal.SIGTERM)
            try: self.proc.wait(timeout=60)
            except subprocess.TimeoutExpired: self.proc.kill(); self.proc.wait()
        self.out.close(); self.err.close()
        return self.proc.returncode


def start_ready(args, cache_dir, home_dir, log_path, max_attempts=5, max_ready_seconds=480):
    attempts = []
    for attempt in range(1, max_attempts + 1):
        svc = Service(args, cache_dir, os.path.join(home_dir, f"home-{attempt}"), log_path, free_port())
        svc.start(); loading_samples = 0; ready = False; first_loading = None; loading_reject = None
        while time.monotonic() - svc.t0 < max_ready_seconds:
            if svc.proc.poll() is not None: break
            r = svc.request("GET", "/health", timeout=5)
            if r["status"] == 503:
                loading_samples += 1
                if first_loading is None:
                    first_loading = {"http_status": r["status"], "body": r["body"]}
                    loading_reject = svc.request("POST", "/v1/embeddings", {"input": "hello"}, timeout=30)
            elif r["status"] == 200:
                ready = True; break
            time.sleep(0.025)
        ready_ms = (time.monotonic() - svc.t0) * 1000.0
        if ready:
            return svc, {"attempt": attempt, "ready_ms": ready_ms, "loading_samples": loading_samples,
                         "first_loading": first_loading, "loading_embed_reject": loading_reject}
        rc = svc.stop(); log = Path(log_path).read_text(errors="replace")
        attempts.append({"attempt": attempt, "exit_code": rc, "ready_ms": ready_ms, "reason": log[-800:]})
        if "no ANE resources" not in log and "ANECCompile" not in log: break
        time.sleep(3)
    raise RuntimeError(f"service failed to become ready: {attempts}")


def resolve_input(inp, videos_dir, data_uri=False):
    def one(value):
        if isinstance(value, dict):
            out = {}
            for k, v in value.items():
                if k == "video" and isinstance(v, str):
                    if v.startswith(("data:", "http://", "https://")): out[k] = v
                    elif data_uri:
                        raw = (Path(videos_dir) / v).read_bytes()
                        mime = "video/quicktime" if v.endswith(".mov") else "video/mp4"
                        out[k] = "data:" + mime + ";base64," + base64.b64encode(raw).decode("ascii")
                    else: out[k] = str((Path(videos_dir) / v).resolve())
                else: out[k] = one(v)
            return out
        if isinstance(value, list): return [one(x) for x in value]
        return value
    return one(inp)


def parse_kv(text):
    out = {}
    for m in re.finditer(r'([A-Za-z0-9_]+)=("[^"]*"|\S+)', text):
        value = m.group(2).strip('"')
        try: out[m.group(1)] = float(value) if ("." in value or "e" in value.lower()) else int(value)
        except ValueError: out[m.group(1)] = value
    return out


def extract_log_fields(text):
    out = {}
    def last(pattern):
        found = re.findall(pattern, text)
        return found[-1] if found else None
    trunk = last(r"wemm ANE trunk prepared: (.*)")
    if trunk: out["ane_trunk_prepared"] = parse_kv(trunk)
    gate = last(r"wemm ane quant: (.*)")
    if gate: out["ane_quant"] = parse_kv(gate)
    okline = last(r"wemm video ok: (.*)")
    if okline: out["last_video_ok"] = parse_kv(okline); out["last_video_ok_raw"] = okline
    reqline = last(r"wemm video request ok: (.*)")
    if reqline: out["last_video_request_ok"] = parse_kv(reqline); out["last_video_request_ok_raw"] = reqline
    vision_ready = last(r"wemm vision tower ready: (.*)")
    if vision_ready: out["vision_tower_ready"] = parse_kv(vision_ready)
    return out


def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", required=True); ap.add_argument("--model-dir", required=True)
    ap.add_argument("--reference-dir", required=True); ap.add_argument("--videos-dir", required=True)
    ap.add_argument("--work-dir", required=True); ap.add_argument("--out-dir", required=True)
    ap.add_argument("--prefix", default="t54h-wemm-2b-video")
    ap.add_argument("--samples", type=int, default=3); ap.add_argument("--long-samples", type=int, default=1)
    ap.add_argument("--cache-dir", default=""); ap.add_argument("--max-ready-seconds", type=int, default=480)
    ap.add_argument("--skip-warm", action="store_true")
    args = ap.parse_args()
    now = datetime.datetime.now(datetime.timezone.utc)
    stamp = now.strftime("%Y%m%dT%H%M%SZ")
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = Path(args.work_dir); work_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.cache_dir or str(work_dir / ("cache-" + stamp))
    if not args.cache_dir and os.path.exists(cache_dir): raise RuntimeError(f"cold cache directory already exists: {cache_dir}")
    home_dir = os.path.join(tempfile.gettempdir(), "ghostane-t54h-evidence-home-" + stamp); os.makedirs(home_dir, exist_ok=True)
    manifest = json.loads((Path(args.reference_dir) / "manifest.json").read_text())
    ref_vectors = {c["id"]: np.load(Path(args.reference_dir) / c["vector_file"]) for c in manifest["cases"]}
    report = {
        "task": "GhostAneEmbed #86 [T54h] WeMM 2B 无音频视频", "tree": "tree-612fa460725aa93b", "issue_task": "issue-86",
        "collected_at_utc": now.isoformat(), "host": platform.platform(), "machine": platform.machine(),
        "python_external_only": platform.python_version(), "binary": str(Path(args.binary).resolve()),
        "binary_sha256": sha256_file(Path(args.binary)), "model_dir": args.model_dir, "cache_dir": cache_dir,
        "reference_dir": args.reference_dir,
        "reference_manifest_sha256": sha256_file(Path(args.reference_dir) / "manifest.json"),
        "videos_dir": args.videos_dir, "samples_per_case": args.samples, "long_samples": args.long_samples,
        "reference_summary": {
            "model_id": manifest["model_id"], "reference_dtype": manifest["reference_dtype"],
            "reference_device": manifest["reference_device"], "torch": manifest["torch"],
            "transformers": manifest["transformers"], "torchvision": manifest["torchvision"],
            "qwen_vl_utils_version": manifest["qwen_vl_utils_version"], "cases": len(manifest["cases"]),
            "video_rules": manifest["video_rules"], "source_files": manifest["source_files"],
            "cases": {c["id"]: {k: c[k] for k in ("mode", "video", "video_sha256", "source_total_frames",
                         "source_fps", "frame_count", "frame_indices", "token_timestamps", "decoded_timestamps",
                         "video_grid_thw", "patches", "resized_height", "resized_width", "video_tokens",
                         "token_count", "canonical_text")} for c in manifest["cases"]},
            "sampling_only_cases": {c["id"]: {k: c[k] for k in ("video", "video_sha256", "source_total_frames",
                         "source_fps", "sampled_frames", "frame_indices")} for c in manifest["sampling_only_cases"]},
        },
    }
    responses = {"cold": {"cases": {}, "mrl": []}, "warm": {}}
    # ---- cold run: brand-new cache directory ----
    log_cold = out_dir / (args.prefix + ".service-cold.log")
    svc, cold_info = start_ready(args, cache_dir, home_dir, str(log_cold), max_ready_seconds=args.max_ready_seconds)
    report["cold_start"] = cold_info; report["cold_start"]["command"] = svc.command
    cold_log = log_cold.read_text(errors="replace"); report["cold_start"]["log_fields"] = extract_log_fields(cold_log)
    props = svc.request("GET", "/props"); props_again = svc.request("GET", "/props"); models = svc.request("GET", "/v1/models")
    report["capabilities"] = {"props_status": props["status"], "props": json.loads(props["body"]),
                              "props_repeat_byte_identical": props["body"] == props_again["body"],
                              "models_status": models["status"], "models": json.loads(models["body"])}
    text_before = svc.request("POST", "/v1/embeddings", {"input": "hello"})
    report["text_only_before_video"] = {"status": text_before["status"],
                                         "sha256": hashlib.sha256(text_before["body"].encode()).hexdigest()}
    first_case_body = None; case_bodies = {}
    for case in manifest["cases"]:
        cid = case["id"]
        local_req = {"input": resolve_input(case["http_input"], args.videos_dir, False)}
        local = svc.request("POST", "/v1/embeddings", local_req)
        logs = extract_log_fields(svc.new_log_text())
        if local["status"] != 200: raise RuntimeError(f"{cid} local failed {local['status']} {local['body'][:300]}")
        d = json.loads(local["body"]); v = np.asarray(d["data"][0]["embedding"], dtype=np.float64)
        ref_final = ref_vectors[cid]["final"].astype(np.float64)
        ref_fp32 = ref_vectors[cid]["final_fp32"].astype(np.float64)
        cos_final = cosine(v, ref_final); cos_fp32 = cosine(v, ref_fp32); norm = float(np.linalg.norm(v))
        metrics = {
            "status": local["status"], "dimensions": len(v), "finite": bool(np.isfinite(v).all()),
            "l2_norm": norm, "l2_norm_error": float(abs(norm - 1.0)),
            "cosine_vs_official_final_bf16_prefix": cos_final, "cosine_vs_official_final_fp32": cos_fp32,
            "max_abs_vs_official_final": float(np.max(np.abs(v - ref_final))),
            "cosine_threshold": 0.999,
            "passed": bool(np.isfinite(v).all() and len(v) == 2048 and cos_final >= 0.999 and
                           abs(norm - 1.0) <= 0.005 and
                           d["usage"]["prompt_tokens"] == case["token_count"] and
                           d["usage"]["total_tokens"] == case["token_count"]),
            "usage": d["usage"], "expected_token_count": case["token_count"],
            "expected_video_tokens": case["video_tokens"], "expected_video_grid_thw": case["video_grid_thw"],
            "expected_frame_indices": case["frame_indices"], "expected_frame_timestamps": case["token_timestamps"],
            "expected_decoded_timestamps": case["decoded_timestamps"],
            "wall_ms": local["wall_ms"], "server_log": logs,
        }
        if logs.get("last_video_ok"):
            ok = logs["last_video_ok"]
            metrics["server_devices"] = {
                "vision_device": "cpu", "vision_profile": "cpu-fp32",
                "text_trunk_device": "privateANE+CPU", "text_profile": "ane-fp16+cpu-fp32",
                "vision_forward_fields_present": all(k in ok for k in
                    ("patch_embed_ms", "position_embed_ms", "blocks_ms", "merger_ms")),
            }
            raw_indices = str(ok.get("frame_indices", "")).strip().strip("[]")
            logged_indices = [int(x) for x in raw_indices.split(",") if x] if raw_indices else []
            metrics["sampled_frame_indices_match_expected"] = logged_indices == case["frame_indices"]
            metrics["sampled_frames_match_expected"] = int(ok.get("sampled_frames", -1)) == case["frame_count"]
            metrics["source_frames_match_expected"] = int(ok.get("source_frames", -1)) == case["source_total_frames"]
            metrics["grid_match_expected"] = str(ok.get("grid", "")) == "x".join(str(x) for x in case["video_grid_thw"])
            metrics["video_tokens_match_expected"] = int(ok.get("merged_tokens", -1)) == case["video_tokens"]
            expected_ts = [float(x) for x in case["decoded_timestamps"]]
            raw_ts = str(ok.get("token_timestamps", "")).strip().strip("[]")
            raw_rendered = str(ok.get("rendered_timestamps", "")).strip().strip("[]")
            logged_ts = [float(x) for x in raw_ts.split(",") if x] if raw_ts else []
            logged_rendered = [float(x) for x in raw_rendered.split(",") if x] if raw_rendered else []
            metrics["token_timestamps_match_official"] = logged_ts == expected_ts
            metrics["rendered_timestamps_match_official"] = logged_rendered == expected_ts
            metrics["passed"] = bool(metrics["passed"] and metrics["sampled_frame_indices_match_expected"] and
                                     metrics["sampled_frames_match_expected"] and metrics["source_frames_match_expected"] and
                                     metrics["grid_match_expected"] and metrics["video_tokens_match_expected"] and
                                     metrics["token_timestamps_match_official"] and metrics["rendered_timestamps_match_official"])
        if logs.get("last_video_request_ok"):
            rk = logs["last_video_request_ok"]
            metrics["request_video_tokens_match_expected"] = int(rk.get("video_tokens", -1)) == case["video_tokens"] and int(rk.get("tokens", -1)) == case["token_count"] and int(rk.get("dim", -1)) == 2048
            metrics["text_trunk_device_ane"] = rk.get("text_trunk_device") == "privateANE+CPU"
            metrics["passed"] = bool(metrics["passed"] and metrics["request_video_tokens_match_expected"] and metrics["text_trunk_device_ane"])
        if first_case_body is None: first_case_body = local["body"]
        case_bodies[cid] = local["body"]
        other_req = {"input": resolve_input(case["http_input"], args.videos_dir, True)}
        other = svc.request("POST", "/v1/embeddings", other_req)
        metrics["data_uri_status"] = other["status"]
        metrics["path_and_data_uri_byte_identical"] = other["body"] == local["body"]
        metrics["data_uri_wall_ms"] = other["wall_ms"]
        metrics["passed"] = bool(metrics["passed"] and metrics["path_and_data_uri_byte_identical"] and other["status"] == 200)
        responses["cold"]["cases"][cid] = {"local_request": local_req, "local_response": local["body"],
                                           "data_uri_request": other_req, "data_uri_response": other["body"]}
        count = args.long_samples if case["video_tokens"] > 600 else args.samples
        wall = []
        for _ in range(count):
            r = svc.request("POST", "/v1/embeddings", local_req)
            if r["status"] != 200 or r["body"] != local["body"]: raise RuntimeError(f"{cid} latency sample mismatch status={r['status']}")
            wall.append(r["wall_ms"])
        arr = np.asarray(wall, dtype=np.float64)
        metrics["latency_ms"] = {"samples": len(wall), "min": float(arr.min()),
                                 "p50": float(np.percentile(arr, 50)), "p95": float(np.percentile(arr, 95)),
                                 "p99": float(np.percentile(arr, 99)), "mean": float(arr.mean()),
                                 "max": float(arr.max()),
                                 "single_stream_effective_rps": float(1.0 / (arr.mean() / 1000.0))}
        report.setdefault("cases", []).append({
            "id": cid, "mode": case["mode"], "video": case["video"], "video_sha256": case["video_sha256"],
            "source_total_frames": case["source_total_frames"], "source_fps": case["source_fps"],
            "sampled_frames": case["frame_count"], "frame_indices": case["frame_indices"],
            "video_grid_thw": case["video_grid_thw"], "patches": case["patches"],
            "resized_height": case["resized_height"], "resized_width": case["resized_width"],
            "video_tokens": case["video_tokens"], "expected_tokens": case["token_count"],
            "decoded_timestamps": case["decoded_timestamps"], "canonical_text": case["canonical_text"],
            "metrics": metrics,
        })
    props_after = svc.request("GET", "/props")
    report["capabilities"]["props_after_video"] = json.loads(props_after["body"])
    # MRL dimensions on the first video case: [64,128,256,512,1024,2048]
    first_case = manifest["cases"][0]
    ref_npz = ref_vectors[first_case["id"]]
    ref_final = ref_npz["final"].astype(np.float64)
    mrl_rows = []
    for dim in (64, 128, 256, 512, 1024, 2048):
        req = {"input": resolve_input(first_case["http_input"], args.videos_dir, False), "dimensions": dim}
        r = svc.request("POST", "/v1/embeddings", req)
        d = json.loads(r["body"]); v = np.asarray(d["data"][0]["embedding"], dtype=np.float64)
        ref_d = ref_npz[f"mrl_{dim}"].astype(np.float64) if f"mrl_{dim}" in ref_npz.files else None
        if ref_d is None:
            ref_d = ref_final[:dim]; ref_d = ref_d / np.linalg.norm(ref_d)
        cos_d = cosine(v, ref_d)
        ok = bool(r["status"] == 200 and len(v) == dim and np.isfinite(v).all() and cos_d >= 0.999 and
                  abs(np.linalg.norm(v) - 1.0) <= 0.005 and d["usage"]["prompt_tokens"] == first_case["token_count"])
        mrl_rows.append({"case": first_case["id"], "dimensions": dim, "status": r["status"],
                         "response_dimensions": len(v), "cosine_vs_official_mrl_vector": cos_d,
                         "reference_vector": f"mrl_{dim}" if f"mrl_{dim}" in ref_npz.files else "final_leading_renormalized",
                         "l2_norm": float(np.linalg.norm(v)), "usage": d["usage"], "passed": ok})
        responses["cold"]["mrl"].append({"request": req, "response": r["body"]})
    report["mrl"] = {"rows": mrl_rows, "passed": all(x["passed"] for x in mrl_rows)}
    # ---- rejections: no-audio boundary + generic video protocol ----
    corrupt_path = work_dir / "corrupt_video.mp4"; corrupt_path.write_bytes(b"not a valid video file")
    videos = Path(args.videos_dir).resolve()
    repo_root = Path(__file__).resolve().parents[2]
    wav_path = repo_root / "tools" / "wemm_audio_reference" / "audio" / "tone440_0.8s.wav"
    png_path = repo_root / "tools" / "t49_reference" / "images" / "square_gradient_96x96.png"
    one_video = str(videos / first_case["video"])
    audio_track_video = str(videos / "video_audio_track_12f_64x64.mp4")
    audio_only = str(videos / "audio_only_2s.m4a")
    one_image = str(png_path.resolve())
    wav_url = str(wav_path.resolve())
    wav_b64 = base64.b64encode(wav_path.read_bytes()).decode("ascii")
    rejections = []
    def reject(name, req, statuses, needles):
        r = svc.request("POST", "/v1/embeddings", req)
        body = r["body"]; ok = r["status"] in statuses and all(n in body for n in needles)
        rejections.append({"name": name, "request": req, "expected": {"http_status": sorted(statuses), "body_contains": needles},
                           "actual": {"http_status": r["status"], "body": body}, "passed": ok})
    reject("flat-audio-only", {"input": {"audio": wav_url}}, {501}, ["audio input is not available"])
    reject("array-audio-only", {"input": [{"audio": wav_url}]}, {501}, ["audio input is not available"])
    reject("flat-audio-plus-text", {"input": {"audio": wav_url, "text": "listen to this tone"}}, {501}, ["audio input is not available"])
    reject("interleaved-image-audio-text", {"input": [{"image": one_image}, {"audio": wav_url}, {"text": "together"}]}, {501}, ["audio input is not available"])
    reject("messages-input-audio", {"messages": [{"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": wav_b64, "format": "wav"}}]}]}, {501}, ["audio input is not available"])
    reject("use-audio-in-video-true-audio-track-mp4", {"input": {"video": audio_track_video, "use_audio_in_video": True}}, {501}, ["video audio track input is not available", "no audio tower"])
    reject("use-audio-in-video-true-silent-mp4", {"input": {"video": one_video, "use_audio_in_video": True}}, {501}, ["video audio track input is not available", "no audio tower"])
    reject("use-audio-in-video-nonboolean", {"input": {"video": audio_track_video, "use_audio_in_video": "no"}}, {400}, ["use_audio_in_video"])
    reject("use-audio-in-video-without-video", {"input": {"use_audio_in_video": False}}, {400}, ["input object must contain"])
    reject("remote-http", {"input": {"video": "http://example.com/a.mp4"}}, {400}, ["remote", "never downloads"])
    reject("remote-https", {"input": {"video": "https://example.com/a.mp4"}}, {400}, ["remote", "never downloads"])
    reject("missing-local-file", {"input": {"video": "/definitely/missing/t54h-video.mp4"}}, {400}, ["video file not found"])
    reject("corrupt-local-file", {"input": {"video": str(corrupt_path)}}, {400}, ["video input rejected"])
    reject("corrupt-data-uri", {"input": {"video": "data:video/mp4;base64,bm90IGEgdmlkZW8="}}, {400}, ["video input rejected"])
    reject("unsupported-uri-scheme", {"input": {"video": "file:///tmp/t54h.mp4"}}, {400}, ["scheme"])
    reject("audio-only-container-no-video-track", {"input": {"video": audio_only}}, {400}, ["no decodable video track"])
    reject("invalid-data-uri-base64", {"input": {"video": "data:video/mp4;base64,***"}}, {400}, ["base64"])
    reject("unsupported-data-media-type", {"input": {"video": "data:video/webm;base64,AAAA"}}, {400}, ["video"])
    reject("empty-video-reference", {"input": {"video": ""}}, {400}, ["empty"])
    reject("non-string-video", {"input": {"video": 42}}, {400}, ["video"])
    reject("array-valued-video", {"input": {"video": [one_video, one_video]}}, {400}, ["multiple videos"])
    reject("multiple-videos-array", {"input": [{"video": one_video}, {"video": one_video}]}, {400}, ["multiple videos"])
    reject("image-and-video-object", {"input": {"image": one_image, "video": one_video}}, {400}, ["simultaneous video and image inputs are not supported"])
    reject("audio-and-video-object", {"input": {"audio": wav_url, "video": one_video}}, {400}, ["simultaneous video and separate audio inputs are not supported"])
    reject("non-raw-input-type-video", {"input": {"video": one_video, "input_type": "query"}}, {400}, ["input_type"])
    reject("prompt-name-video", {"input": {"video": one_video}, "prompt_name": "query"}, {400}, ["prompt_name"])
    report["rejections"] = rejections
    # Visual-only boundary on the audio-bearing video: false/omitted encode the same video-only frames.
    with_false = svc.request("POST", "/v1/embeddings", {"input": {"video": audio_track_video, "use_audio_in_video": False}})
    report["use_audio_in_video_false_visual_only"] = {"status": with_false["status"],
        "byte_identical_to_omitted_audio_track_video": with_false["body"] == case_bodies.get("video-audio-track-visual-only"),
        "compared_case": "video-audio-track-visual-only"}
    rec = svc.request("POST", "/v1/embeddings", {"input": resolve_input(first_case["http_input"], args.videos_dir, False)})
    report["recovery"] = {"status": rec["status"], "byte_identical_to_first_cold_video_response": rec["body"] == first_case_body}
    text_after = svc.request("POST", "/v1/embeddings", {"input": "hello"})
    report["text_only_after_video"] = {"status": text_after["status"],
                                       "byte_identical_to_before": text_after["body"] == text_before["body"]}
    cold_rc = svc.stop(); report["cold_start"]["exit_code"] = cold_rc
    report["cold_start"]["log_fields_after_requests"] = extract_log_fields(log_cold.read_text(errors="replace"))
    # ---- warm hit run (same prepared-weight cache) ----
    warm_ok = True; warm_rc = None
    if not args.skip_warm:
        log_warm = out_dir / (args.prefix + ".service-warm.log")
        warm_svc, warm_info = start_ready(args, cache_dir, home_dir, str(log_warm), max_attempts=3,
                                          max_ready_seconds=args.max_ready_seconds)
        report["warm_start"] = warm_info; report["warm_start"]["command"] = warm_svc.command
        warm_log = log_warm.read_text(errors="replace"); report["warm_start"]["log_fields"] = extract_log_fields(warm_log)
        wreq = {"input": resolve_input(first_case["http_input"], args.videos_dir, False)}
        wr = warm_svc.request("POST", "/v1/embeddings", wreq)
        report["warm_start"]["first_video_status"] = wr["status"]
        report["warm_start"]["first_video_wall_ms"] = wr["wall_ms"]
        report["warm_start"]["first_video_byte_identical_to_cold"] = wr["body"] == first_case_body
        report["warm_start"]["cache_hit_field"] = ("cache_hit=true" in warm_log)
        report["warm_start"]["log_fields_after_first_video"] = extract_log_fields(warm_svc.new_log_text() + warm_log)
        warm_rc = warm_svc.stop(); report["warm_start"]["exit_code"] = warm_rc
        responses["warm"] = {"first_request": wreq, "first_response": wr["body"]}
        warm_ok = bool(report["warm_start"]["cache_hit_field"] and
                       report["warm_start"]["first_video_byte_identical_to_cold"] and warm_rc == 0)
    out_json = out_dir / (args.prefix + ".json"); out_resp = out_dir / (args.prefix + ".responses.json")
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    out_resp.write_text(json.dumps(responses, indent=2, ensure_ascii=False) + "\n")
    props_mods = report["capabilities"]["props"].get("modalities", [])
    models_mods = report["capabilities"]["models"]["data"][0].get("modalities", [])
    towers = report["capabilities"]["props"].get("modality_towers", {})
    audio_unavailable = (isinstance(towers, dict) and isinstance(towers.get("audio"), dict) and
                         towers["audio"].get("available") is False and towers["audio"].get("state") == "unavailable")
    summary = {
        "cases": [(c["id"], c["metrics"]["cosine_vs_official_final_bf16_prefix"], c["metrics"]["l2_norm"],
                   c["metrics"]["path_and_data_uri_byte_identical"], c["metrics"]["passed"]) for c in report["cases"]],
        "rejections_passed": all(r["passed"] for r in rejections), "mrl_passed": report["mrl"]["passed"],
        "recovery": report["recovery"], "cold_ready_ms": cold_info["ready_ms"], "cold_exit_code": cold_rc,
        "warm_ready_ms": report.get("warm_start", {}).get("ready_ms"), "warm_cache_hit": report.get("warm_start", {}).get("cache_hit_field"),
        "warm_byte_identical": report.get("warm_start", {}).get("first_video_byte_identical_to_cold"),
        "props_id": report["capabilities"]["props"].get("id"), "props_modalities": props_mods,
        "models_modalities": models_mods, "audio_unavailable": audio_unavailable,
    }
    print(json.dumps(summary, indent=2))
    all_ok = (all(c["metrics"]["passed"] for c in report["cases"])
              and all(r["passed"] for r in rejections) and report["mrl"]["passed"]
              and report["recovery"]["status"] == 200 and report["recovery"]["byte_identical_to_first_cold_video_response"]
              and report["use_audio_in_video_false_visual_only"]["status"] == 200
              and report["use_audio_in_video_false_visual_only"]["byte_identical_to_omitted_audio_track_video"]
              and report["text_only_before_video"]["status"] == 200
              and report["text_only_after_video"]["byte_identical_to_before"]
              and warm_ok
              and report["capabilities"]["props_repeat_byte_identical"]
              and report["capabilities"]["props"].get("id") == "wemm-embedding-2b"
              and props_mods == ["text", "image", "video"] and models_mods == ["text", "image", "video"]
              and audio_unavailable
              and cold_rc == 0 and warm_rc == 0)
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
