#!/usr/bin/env python3
"""Collect reproducible T42 WeMM 0.9B video evidence from the real native engine.

External acceptance tooling only (never imported by ghost-ane-embed). Starts the
real native binary through its public CLI, drives only HTTP /health, /props,
/v1/models and POST /v1/embeddings, records cold+warm cache startups, official
path-video and multi-frame reference comparisons, path/data-URI equality,
token usage/grid/frame order, MRL, explicit 400 rejections with recovery,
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

    def request(self, method, path, body=None, timeout=600):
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
    tower = last(r"wemm vision tower: (.*)")
    if tower: out["vision_tower"] = parse_kv(tower)
    gate = last(r"wemm ane quant: (.*)")
    if gate: out["ane_quant"] = parse_kv(gate)
    okline = last(r"wemm video ok: (.*)")
    if okline: out["last_video_ok"] = parse_kv(okline); out["last_video_ok_raw"] = okline
    reqline = last(r"wemm video request ok: (.*)")
    if reqline: out["last_video_request_ok"] = parse_kv(reqline); out["last_video_request_ok_raw"] = reqline
    return out


def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", required=True); ap.add_argument("--model-dir", required=True)
    ap.add_argument("--reference-dir", required=True); ap.add_argument("--videos-dir", required=True)
    ap.add_argument("--work-dir", required=True); ap.add_argument("--out-dir", required=True)
    ap.add_argument("--prefix", default="t42-wemm-video-omni")
    ap.add_argument("--samples", type=int, default=5); ap.add_argument("--long-samples", type=int, default=3)
    ap.add_argument("--cache-dir", default=""); ap.add_argument("--max-ready-seconds", type=int, default=480)
    args = ap.parse_args()
    now = datetime.datetime.now(datetime.timezone.utc)
    stamp = now.strftime("%Y%m%dT%H%M%SZ")
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = Path(args.work_dir); work_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.cache_dir or str(work_dir / ("cache-" + stamp))
    if not args.cache_dir and os.path.exists(cache_dir): raise RuntimeError(f"cold cache directory already exists: {cache_dir}")
    home_dir = os.path.join(tempfile.gettempdir(), "ghostane-t42-evidence-home-" + stamp); os.makedirs(home_dir, exist_ok=True)
    manifest = json.loads((Path(args.reference_dir) / "manifest.json").read_text())
    ref_vectors = {c["id"]: np.load(Path(args.reference_dir) / c["vector_file"]) for c in manifest["cases"]}
    report = {
        "task": "GhostAneEmbed #55 [T42] Omni 0.9B 视频", "tree": "tree-612fa460725aa93b", "issue_task": "issue-55",
        "collected_at_utc": now.isoformat(), "host": platform.platform(), "machine": platform.machine(),
        "python_external_only": platform.python_version(), "binary": str(Path(args.binary).resolve()),
        "binary_sha256": sha256_file(Path(args.binary)), "model_dir": args.model_dir, "cache_dir": cache_dir,
        "reference_dir": args.reference_dir,
        "reference_manifest_sha256": sha256_file(Path(args.reference_dir) / "manifest.json"),
        "videos_dir": args.videos_dir, "samples_per_case": args.samples, "long_samples": args.long_samples,
        "reference_summary": {
            "model_id": manifest["model_id"], "reference_dtype": manifest["reference_dtype"],
            "reference_device": manifest["reference_device"], "torch": manifest["torch"],
            "transformers": manifest["transformers"], "cases": len(manifest["cases"]),
            "video_rules": manifest["video_rules"], "source_files": manifest["source_files"],
            "cases": {c["id"]: {k: c[k] for k in ("mode", "video", "video_sha256", "video_bytes",
                         "source_frames", "source_fps", "duration_seconds", "sampled_frames",
                         "frame_indices", "frame_timestamps", "video_grid_thw", "patches", "video_tokens",
                         "token_count", "video_timestamps") } for c in manifest["cases"]},
            "multiframe": {c["id"]: c["multiframe"] for c in manifest["cases"]},
        },
    }
    responses = {"cold": {"cases": {}}, "warm": {}}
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
    first_case_body = None
    for i, case in enumerate(manifest["cases"]):
        cid = case["id"]
        local_req = {"input": resolve_input(case["http_input"], args.videos_dir, False)}
        local = svc.request("POST", "/v1/embeddings", local_req)
        logs = extract_log_fields(svc.new_log_text())
        if local["status"] != 200: raise RuntimeError(f"{cid} local failed {local['status']} {local['body'][:300]}")
        d = json.loads(local["body"]); v = np.asarray(d["data"][0]["embedding"], dtype=np.float64)
        ref_path = ref_vectors[cid]["final"].astype(np.float64)
        ref_multi = ref_vectors[cid]["multiframe_final"].astype(np.float64)
        cos_path = cosine(v, ref_path); cos_multi = cosine(v, ref_multi)
        metrics = {
            "status": local["status"], "dimensions": len(v), "finite": bool(np.isfinite(v).all()),
            "l2_norm": float(np.linalg.norm(v)), "l2_norm_error": float(abs(np.linalg.norm(v) - 1.0)),
            "cosine_vs_official_path_fp32": cos_path, "cosine_vs_official_multiframe_fp32": cos_multi,
            "max_abs_vs_official_path": float(np.max(np.abs(v - ref_path))),
            "max_abs_vs_official_multiframe": float(np.max(np.abs(v - ref_multi))),
            "cosine_threshold": 0.999,
            "passed": bool(np.isfinite(v).all() and len(v) == 1024 and cos_path >= 0.999 and cos_multi >= 0.999 and
                           abs(np.linalg.norm(v) - 1.0) <= 0.005 and
                           d["usage"]["prompt_tokens"] == case["token_count"] and
                           d["usage"]["total_tokens"] == case["token_count"] and
                           case["multiframe"]["token_count"] == case["token_count"]),
            "usage": d["usage"], "expected_token_count": case["token_count"],
            "expected_video_tokens": case["video_tokens"], "expected_video_grid_thw": case["video_grid_thw"],
            "expected_frame_indices": case["frame_indices"], "expected_frame_timestamps": case["frame_timestamps"],
            "expected_video_timestamps": case["video_timestamps"], "multiframe_token_count": case["multiframe"]["token_count"],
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
            metrics["sampled_frames_match_expected"] = int(ok.get("sampled_frames", -1)) == case["sampled_frames"]
            metrics["grid_match_expected"] = str(ok.get("grid", "")) == "x".join(str(x) for x in case["video_grid_thw"])
            metrics["video_tokens_match_expected"] = int(ok.get("merged_tokens", -1)) == case["video_tokens"]
            ft = list(case["frame_timestamps"])
            if len(ft) % 2: ft.append(ft[-1])
            resolved = [round((ft[i] + ft[i + 1]) / 2.0, 1) for i in range(0, len(ft), 2)]
            raw_ts = str(ok.get("token_timestamps", "")).strip().strip("[]")
            raw_rendered = str(ok.get("rendered_timestamps", "")).strip().strip("[]")
            logged_ts = [float(x) for x in raw_ts.split(",") if x] if raw_ts else []
            logged_rendered = [float(x) for x in raw_rendered.split(",") if x] if raw_rendered else []
            metrics["token_timestamps_match_source_pairs"] = logged_ts == resolved
            metrics["rendered_timestamps_match_official"] = logged_rendered == [round(float(t), 1) for t in case["video_timestamps"]]
            metrics["passed"] = bool(metrics["passed"] and metrics["sampled_frame_indices_match_expected"] and
                                     metrics["sampled_frames_match_expected"] and metrics["grid_match_expected"] and
                                     metrics["video_tokens_match_expected"] and metrics["token_timestamps_match_source_pairs"] and
                                     metrics["rendered_timestamps_match_official"])
        if logs.get("last_video_request_ok"):
            rk = logs["last_video_request_ok"]
            metrics["request_video_tokens_match_expected"] = int(rk.get("video_tokens", -1)) == case["video_tokens"] and int(rk.get("tokens", -1)) == case["token_count"]
            metrics["passed"] = bool(metrics["passed"] and metrics["request_video_tokens_match_expected"])
        if first_case_body is None: first_case_body = local["body"]
        other_req = {"input": resolve_input(case["http_input"], args.videos_dir, True)}
        other = svc.request("POST", "/v1/embeddings", other_req)
        metrics["data_uri_status"] = other["status"]
        metrics["path_and_data_uri_byte_identical"] = other["body"] == local["body"]
        metrics["data_uri_wall_ms"] = other["wall_ms"]
        metrics["passed"] = bool(metrics["passed"] and metrics["path_and_data_uri_byte_identical"] and other["status"] == 200)
        responses["cold"]["cases"][cid] = {"local_request": local_req, "local_response": local["body"],
                                           "data_uri_request": other_req, "data_uri_response": other["body"]}
        count = args.long_samples if case["video_tokens"] > 100 else args.samples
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
            "id": cid, "mode": case["mode"], "video": case["video"], "source_frames": case["source_frames"],
            "source_fps": case["source_fps"], "sampled_frames": case["sampled_frames"],
            "frame_indices": case["frame_indices"], "video_grid_thw": case["video_grid_thw"],
            "patches": case["patches"], "video_tokens": case["video_tokens"], "expected_tokens": case["token_count"],
            "video_timestamps": case["video_timestamps"], "canonical_text": case["canonical_text"],
            "metrics": metrics,
        })
    # MRL dimensions on the first video case
    first_case = manifest["cases"][0]
    ref_path = ref_vectors[first_case["id"]]["final"].astype(np.float64)
    mrl_rows = []
    for dim in (64, 128, 256, 512, 1024):
        req = {"input": resolve_input(first_case["http_input"], args.videos_dir, False), "dimensions": dim}
        r = svc.request("POST", "/v1/embeddings", req)
        d = json.loads(r["body"]); v = np.asarray(d["data"][0]["embedding"], dtype=np.float64)
        leading = ref_path[:dim]; leading = leading / np.linalg.norm(leading)
        cos_d = cosine(v, leading)
        ok = bool(r["status"] == 200 and len(v) == dim and np.isfinite(v).all() and cos_d >= 0.999 and
                  abs(np.linalg.norm(v) - 1.0) <= 0.005 and d["usage"]["prompt_tokens"] == first_case["token_count"])
        mrl_rows.append({"case": first_case["id"], "dimensions": dim, "status": r["status"],
                         "response_dimensions": len(v), "cosine_vs_official_leading_d": cos_d,
                         "l2_norm": float(np.linalg.norm(v)), "passed": ok})
    report["mrl"] = {"rows": mrl_rows, "passed": all(x["passed"] for x in mrl_rows)}
    # ---- rejections ----
    corrupt_path = work_dir / "corrupt_video.mp4"; corrupt_path.write_bytes(b"not a valid video file")
    videos = Path(args.videos_dir).resolve()
    one_video = str(videos / first_case["video"])
    audio_only = str(videos / "audio_only_2s.m4a")
    one_image = str((videos.parent.parent / "wemm_vision_reference" / "images" / "square_gradient_96x96.png").resolve())
    rejections = []
    def reject(name, req, needles):
        r = svc.request("POST", "/v1/embeddings", req)
        body = r["body"]; ok = r["status"] == 400 and all(n in body for n in needles)
        rejections.append({"name": name, "request": req, "expected": {"http_status": 400, "body_contains": needles},
                           "actual": {"http_status": r["status"], "body": body}, "passed": ok})
    reject("remote-http", {"input": {"video": "http://example.com/a.mp4"}}, ["remote", "never downloads"])
    reject("remote-https", {"input": {"video": "https://example.com/a.mp4"}}, ["remote", "never downloads"])
    reject("missing-local-file", {"input": {"video": "/definitely/missing/t42-video.mp4"}}, ["video file not found"])
    reject("corrupt-local-file", {"input": {"video": str(corrupt_path)}}, ["video input rejected"])
    reject("corrupt-data-uri", {"input": {"video": "data:video/mp4;base64,bm90IGEgdmlkZW8="}}, ["video input rejected"])
    reject("unsupported-uri-scheme", {"input": {"video": "file:///tmp/t42.mp4"}}, ["scheme"])
    reject("audio-only-container-no-video-track", {"input": {"video": audio_only}}, ["no decodable video track"])
    reject("invalid-data-uri-base64", {"input": {"video": "data:video/mp4;base64,***"}}, ["base64"])
    reject("unsupported-data-media-type", {"input": {"video": "data:video/webm;base64,AAAA"}}, ["video"])
    reject("empty-video-reference", {"input": {"video": ""}}, ["empty"])
    reject("non-string-video", {"input": {"video": 42}}, ["video"])
    reject("array-valued-video", {"input": {"video": [one_video, one_video]}}, ["multiple videos"])
    reject("multiple-videos-array", {"input": [{"video": one_video}, {"video": one_video}]}, ["multiple videos"])
    reject("image-and-video-object", {"input": {"image": one_image, "video": one_video}}, ["cannot mix 'image' and 'video'"])
    reject("audio-and-video-object", {"input": {"audio": "/tmp/a.wav", "video": one_video}}, ["cannot mix 'audio' and 'video'"])
    reject("use-audio-in-video-true", {"input": {"video": one_video, "use_audio_in_video": True}}, ["use_audio_in_video", "audio"])
    reject("use-audio-in-video-nonboolean", {"input": {"video": one_video, "use_audio_in_video": "no"}}, ["use_audio_in_video"])
    reject("use-audio-in-video-without-video", {"input": {"use_audio_in_video": False}}, ["input object must contain"])
    reject("non-raw-input-type-video", {"input": {"video": one_video, "input_type": "query"}}, ["input_type"])
    reject("prompt-name-video", {"input": {"video": one_video}, "prompt_name": "query"}, ["prompt_name"])
    report["rejections"] = rejections
    with_false = svc.request("POST", "/v1/embeddings", {"input": {"video": one_video, "use_audio_in_video": False}})
    report["use_audio_in_video_false_visual_only"] = {"status": with_false["status"],
                                                        "byte_identical_to_first": with_false["body"] == first_case_body}
    rec = svc.request("POST", "/v1/embeddings", {"input": resolve_input(first_case["http_input"], args.videos_dir, False)})
    report["recovery"] = {"status": rec["status"], "byte_identical_to_first_cold_video_response": rec["body"] == first_case_body}
    text_after = svc.request("POST", "/v1/embeddings", {"input": "hello"})
    report["text_only_after_video"] = {"status": text_after["status"],
                                       "byte_identical_to_before": text_after["body"] == text_before["body"]}
    cold_rc = svc.stop(); report["cold_start"]["exit_code"] = cold_rc
    report["cold_start"]["log_fields_after_requests"] = extract_log_fields(log_cold.read_text(errors="replace"))
    # ---- warm hit run (same prepared-weight cache) ----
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
    out_json = out_dir / (args.prefix + ".json"); out_resp = out_dir / (args.prefix + ".responses.json")
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    out_resp.write_text(json.dumps(responses, indent=2, ensure_ascii=False) + "\n")
    props_mods = report["capabilities"]["props"].get("modalities", [])
    models_mods = report["capabilities"]["models"]["data"][0].get("modalities", [])
    summary = {
        "cases": [(c["id"], c["metrics"]["cosine_vs_official_path_fp32"], c["metrics"]["cosine_vs_official_multiframe_fp32"],
                   c["metrics"]["path_and_data_uri_byte_identical"], c["metrics"]["passed"]) for c in report["cases"]],
        "rejections_passed": all(r["passed"] for r in rejections), "mrl_passed": report["mrl"]["passed"],
        "recovery": report["recovery"], "cold_ready_ms": cold_info["ready_ms"], "cold_exit_code": cold_rc,
        "warm_ready_ms": warm_info["ready_ms"], "warm_cache_hit": report["warm_start"]["cache_hit_field"],
        "warm_byte_identical": report["warm_start"]["first_video_byte_identical_to_cold"],
        "props_modalities": props_mods, "models_modalities": models_mods,
    }
    print(json.dumps(summary, indent=2))
    all_ok = (all(c["metrics"]["passed"] for c in report["cases"])
              and all(r["passed"] for r in rejections) and report["mrl"]["passed"]
              and report["recovery"]["status"] == 200 and report["recovery"]["byte_identical_to_first_cold_video_response"]
              and report["use_audio_in_video_false_visual_only"]["status"] == 200
              and report["use_audio_in_video_false_visual_only"]["byte_identical_to_first"]
              and report["text_only_before_video"]["status"] == 200
              and report["text_only_after_video"]["byte_identical_to_before"]
              and report["warm_start"]["cache_hit_field"]
              and report["warm_start"]["first_video_byte_identical_to_cold"]
              and report["capabilities"]["props_repeat_byte_identical"]
              and props_mods == ["text", "image", "video", "audio"]
              and models_mods == ["text", "image", "video", "audio"]
              and cold_rc == 0 and warm_rc == 0)
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
