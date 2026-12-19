#!/usr/bin/env python3
"""Collect reproducible T43a WeMM joint video-audio evidence from the real engine.

External acceptance tooling only (never imported by ghost-ane-embed). Starts the
real native binary through its public CLI, drives /health, /props, /v1/models
and POST /v1/embeddings, and records cold+warm cache starts, per-video joint and
visual-only reference comparisons, explicit toggle false/omitted equality,
path/data-URI byte identity, MRL, 400 rejections with recovery, latency samples,
server log fields (CPU towers vs private-ANE trunk), inputs and hashes.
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
        self.proc = None; self.offset = 0; self.command = []

    def start(self):
        os.makedirs(self.home, exist_ok=True)
        env = dict(os.environ); env.update(HOME=self.home, CFFIXED_USER_HOME=self.home, TMPDIR=self.home)
        env.pop("GHOSTANE_ANE_LIBRARY_PATH", None)
        self.out = open(str(self.log_path).replace(".log", ".stdout"), "wb")
        self.err = open(self.log_path, "wb")
        self.command = [self.args.binary, "-m", self.args.model_dir, "--host", "127.0.0.1",
                        "--port", str(self.port), "--cache-dir", self.cache_dir]
        self.proc = subprocess.Popen(self.command, stdout=self.out, stderr=self.err, env=env)
        self.t0 = time.monotonic()

    def request(self, method, path, body=None, timeout=600):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request("http://127.0.0.1:%d%s" % (self.port, path), data=data, method=method,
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
        svc = Service(args, cache_dir, os.path.join(home_dir, "home-%d" % attempt), log_path, free_port())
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
                         "first_loading": first_loading, "loading_embed_reject": loading_reject,
                         "command": svc.command}
        rc = svc.stop(); log = Path(log_path).read_text(errors="replace")
        attempts.append({"attempt": attempt, "exit_code": rc, "ready_ms": ready_ms, "reason": log[-800:]})
        if "no ANE resources" not in log and "ANECCompile" not in log: break
        time.sleep(3)
    raise RuntimeError("service failed to become ready: %s" % attempts)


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
        if m.group(1) in out:
            continue  # vision/audio tower lines repeat profile in trailing text_trunk=...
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
    vision = last(r"wemm vision tower: (.*)")
    if vision: out["vision_tower"] = parse_kv(vision)
    audio = last(r"wemm audio tower: (.*)")
    if audio: out["audio_tower"] = parse_kv(audio)
    gate = last(r"wemm ane quant: (.*)")
    if gate: out["ane_quant"] = parse_kv(gate)
    okline = last(r"wemm video audio ok: (.*)")
    if okline: out["last_video_audio_ok"] = parse_kv(okline); out["last_video_audio_ok_raw"] = okline
    reqline = last(r"wemm video audio request ok: (.*)")
    if reqline: out["last_video_audio_request_ok"] = parse_kv(reqline); out["last_video_audio_request_ok_raw"] = reqline
    vline = last(r"wemm video ok: (.*)")
    if vline: out["last_visual_ok"] = parse_kv(vline); out["last_visual_ok_raw"] = vline
    vreq = last(r"wemm video request ok: (.*)")
    if vreq: out["last_visual_request_ok"] = parse_kv(vreq); out["last_visual_request_ok_raw"] = vreq
    return out


def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def parse_list(value):
    s = str(value).strip().strip("[]")
    return [x for x in s.split(",") if x] if s else []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", required=True); ap.add_argument("--model-dir", required=True)
    ap.add_argument("--reference-dir", required=True); ap.add_argument("--videos-dir", required=True)
    ap.add_argument("--work-dir", required=True); ap.add_argument("--out-dir", required=True)
    ap.add_argument("--prefix", default="t43a-wemm-video-audio-switch")
    ap.add_argument("--samples", type=int, default=5); ap.add_argument("--long-samples", type=int, default=3)
    ap.add_argument("--cache-dir", default=""); ap.add_argument("--max-ready-seconds", type=int, default=480)
    args = ap.parse_args()
    now = datetime.datetime.now(datetime.timezone.utc); stamp = now.strftime("%Y%m%dT%H%M%SZ")
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = Path(args.work_dir); work_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.cache_dir or str(work_dir / ("cache-" + stamp))
    if not args.cache_dir and os.path.exists(cache_dir): raise RuntimeError("cold cache directory already exists: " + cache_dir)
    home_dir = os.path.join(tempfile.gettempdir(), "ghostane-t43a-evidence-home-" + stamp); os.makedirs(home_dir, exist_ok=True)
    ref_dir = Path(args.reference_dir)
    manifest = json.loads((ref_dir / "manifest.json").read_text())
    ref_vectors = {c["id"]: np.load(ref_dir / c["vector_file"]) for c in manifest["cases"]}
    videos = Path(args.videos_dir).resolve()
    report = {
        "task": "GhostAneEmbed #56 [T43a] Omni 0.9B 视频音轨开关", "tree": "tree-612fa460725aa93b", "issue_task": "issue-56",
        "collected_at_utc": now.isoformat(), "host": platform.platform(), "machine": platform.machine(),
        "python_external_only": platform.python_version(), "binary": str(Path(args.binary).resolve()),
        "binary_sha256": sha256_file(Path(args.binary)), "model_dir": args.model_dir, "cache_dir": cache_dir,
        "reference_dir": args.reference_dir, "reference_manifest_sha256": sha256_file(ref_dir / "manifest.json"),
        "videos_dir": args.videos_dir, "samples_per_case": args.samples, "long_samples": args.long_samples,
        "fixtures": {p.name: {"bytes": p.stat().st_size, "sha256": sha256_file(p)} for p in sorted(videos.iterdir()) if p.is_file()},
        "reference_summary": {
            "model_id": manifest["model_id"], "reference_dtype": manifest["reference_dtype"],
            "reference_device": manifest["reference_device"], "torch": manifest["torch"],
            "transformers": manifest["transformers"], "cases": len(manifest["cases"]),
            "joint_rules": manifest["joint_rules"], "source_files": manifest["source_files"],
            "cases": {c["id"]: {k: c[k] for k in ("mode", "video", "video_sha256", "video_bytes", "source_fps",
                         "source_duration_seconds", "sampled_frames", "frame_timestamps", "fps", "start_seconds",
                         "end_seconds", "audio_samples", "audio_chunks", "audio_lengths", "audio_tokens",
                         "audio_group_tokens", "video_grid_thw", "sampled_video_blocks", "patches", "video_tokens",
                         "token_count", "video_timestamps")} | {"visual": {"token_count": c["visual"]["token_count"],
                         "sampled_frames": c["visual"]["sampled_frames"], "video_grid_thw": c["visual"]["video_grid_thw"],
                         "video_tokens": c["visual"]["video_tokens"], "video_timestamps": c["visual"]["video_timestamps"]}}
                         for c in manifest["cases"]},
        },
    }
    responses = {"cold": {"cases": {}}, "warm": {}}
    log_cold = out_dir / (args.prefix + ".service-cold.log")
    svc = None; cold_rc = None
    try:
        svc, cold_info = start_ready(args, cache_dir, home_dir, str(log_cold), max_ready_seconds=args.max_ready_seconds)
        report["cold_start"] = cold_info
        cold_log = log_cold.read_text(errors="replace"); report["cold_start"]["log_fields"] = extract_log_fields(cold_log)
        props = svc.request("GET", "/props"); props_again = svc.request("GET", "/props"); models = svc.request("GET", "/v1/models")
        report["capabilities"] = {"props_status": props["status"], "props": json.loads(props["body"]),
                                  "props_repeat_byte_identical": props["body"] == props_again["body"],
                                  "models_status": models["status"], "models": json.loads(models["body"])}
        text_before = svc.request("POST", "/v1/embeddings", {"input": "hello"})
        report["text_only_before_video"] = {"status": text_before["status"],
                                             "sha256": hashlib.sha256(text_before["body"].encode()).hexdigest()}
        first_joint_body = None; first_joint_request = None; first_visual_body = None
        for i, case in enumerate(manifest["cases"]):
            cid = case["id"]
            local_req = {"input": resolve_input(case["http_input"], args.videos_dir, False)}
            local = svc.request("POST", "/v1/embeddings", local_req)
            logs = extract_log_fields(svc.new_log_text())
            if local["status"] != 200: raise RuntimeError("%s local joint failed %s %s" % (cid, local["status"], local["body"][:300]))
            d = json.loads(local["body"]); v = np.asarray(d["data"][0]["embedding"], dtype=np.float64)
            ref = ref_vectors[cid]
            ref_joint = ref["final"].astype(np.float64); ref_visual = ref["visual_final"].astype(np.float64)
            cos_joint = cosine(v, ref_joint)
            metrics = {
                "status": local["status"], "dimensions": len(v), "finite": bool(np.isfinite(v).all()),
                "l2_norm": float(np.linalg.norm(v)), "l2_norm_error": float(abs(np.linalg.norm(v) - 1.0)),
                "cosine_vs_official_joint_fp32": cos_joint, "cosine_joint_vs_official_visual": cosine(v, ref_visual),
                "max_abs_vs_official_joint": float(np.max(np.abs(v - ref_joint))),
                "cosine_threshold": 0.999,
                "passed": bool(np.isfinite(v).all() and len(v) == 1024 and cos_joint >= 0.999 and
                               abs(np.linalg.norm(v) - 1.0) <= 0.005 and
                               d["usage"]["prompt_tokens"] == case["token_count"] and
                               d["usage"]["total_tokens"] == case["token_count"]),
                "usage": d["usage"], "expected_token_count": case["token_count"],
                "expected_video_tokens": case["video_tokens"], "expected_audio_tokens": case["audio_tokens"],
                "expected_audio_group_tokens": case["audio_group_tokens"],
                "expected_video_grid_thw": case["video_grid_thw"],
                "expected_frame_timestamps": case["frame_timestamps"],
                "expected_video_timestamps": case["video_timestamps"],
                "expected_audio_samples": case["audio_samples"], "expected_audio_chunks": case["audio_chunks"],
                "wall_ms": local["wall_ms"], "server_log": logs,
            }
            if logs.get("last_video_audio_ok"):
                ok = logs["last_video_audio_ok"]
                metrics["server_devices"] = {
                    "vision_device": "cpu", "vision_profile": "cpu-fp32",
                    "audio_device": "cpu", "audio_profile": "cpu-fp32",
                    "text_trunk_device": "privateANE+CPU", "text_profile": "ane-fp16+cpu-fp32",
                    "toggle": ok.get("toggle"), "vision_blocks": ok.get("vision_blocks"),
                    "audio_whisper_layers": ok.get("audio_whisper_layers"),
                    "audio_qformer_layers": ok.get("audio_qformer_layers"),
                }
                metrics["sampled_frames_match_expected"] = int(ok.get("sampled_frames", -1)) == case["sampled_frames"]
                metrics["padded_frames_match_expected"] = int(ok.get("padded_frames", -1)) == case["video_grid_thw"][0] * 2
                metrics["grid_match_expected"] = str(ok.get("grid", "")) == "x".join(str(x) for x in case["video_grid_thw"])
                metrics["patches_match_expected"] = int(ok.get("patches", -1)) == case["patches"]
                metrics["video_tokens_match_expected"] = int(ok.get("merged_tokens", -1)) == case["video_tokens"]
                metrics["audio_samples_match_expected"] = int(ok.get("audio_samples", -1)) == case["audio_samples"]
                metrics["audio_chunks_match_expected"] = int(ok.get("audio_chunks", -1)) == case["audio_chunks"]
                metrics["audio_tokens_match_expected"] = int(ok.get("audio_tokens", -1)) == case["audio_tokens"]
                logged_groups = [int(x) for x in parse_list(ok.get("audio_group_tokens", ""))]
                metrics["audio_group_tokens_match_expected"] = logged_groups == case["audio_group_tokens"]
                logged_ts = [float(x) for x in parse_list(ok.get("frame_timestamps", ""))]
                metrics["frame_timestamps_match_expected"] = (len(logged_ts) == len(case["frame_timestamps"]) and
                    all(abs(a - b) <= 1e-4 for a, b in zip(logged_ts, case["frame_timestamps"])))
                raw = list(case["frame_timestamps"])
                if len(raw) % 2: raw.append(raw[-1])
                expect_token_ts = [(raw[k] + raw[k + 1]) / 2.0 for k in range(0, len(raw), 2)]
                logged_token_ts = [float(x) for x in parse_list(ok.get("token_timestamps", ""))]
                metrics["token_timestamps_match_source_pairs"] = (len(logged_token_ts) == len(expect_token_ts) and
                    all(abs(a - b) <= 1e-5 for a, b in zip(logged_token_ts, expect_token_ts)))
                logged_rendered = [float(x) for x in parse_list(ok.get("rendered_timestamps", ""))]
                metrics["rendered_timestamps_match_official"] = logged_rendered == [round(float(t), 1) for t in case["video_timestamps"]]
                metrics["window_match_expected"] = (abs(float(ok.get("window_start_s", -1)) - case["start_seconds"]) <= 1e-6 and
                                                    abs(float(ok.get("window_end_s", -1)) - case["end_seconds"]) <= 1e-6 and
                                                    abs(float(ok.get("torch_fps", -1)) - case["fps"]) <= 1e-6)
                metrics["passed"] = bool(metrics["passed"] and metrics["sampled_frames_match_expected"] and
                    metrics["padded_frames_match_expected"] and metrics["grid_match_expected"] and metrics["patches_match_expected"] and
                    metrics["video_tokens_match_expected"] and metrics["audio_samples_match_expected"] and
                    metrics["audio_chunks_match_expected"] and metrics["audio_tokens_match_expected"] and
                    metrics["audio_group_tokens_match_expected"] and
                    metrics["frame_timestamps_match_expected"] and metrics["token_timestamps_match_source_pairs"] and
                    metrics["rendered_timestamps_match_official"] and metrics["window_match_expected"])
            if logs.get("last_video_audio_request_ok"):
                rk = logs["last_video_audio_request_ok"]
                metrics["request_fields"] = rk
                metrics["request_log_match"] = bool(int(rk.get("tokens", -1)) == case["token_count"] and
                    int(rk.get("video_tokens", -1)) == case["video_tokens"] and
                    int(rk.get("audio_tokens", -1)) == case["audio_tokens"] and
                    int(rk.get("audio_groups", -1)) == len(case["audio_group_tokens"]) and
                    int(rk.get("ane_layers", -1)) == 24 and rk.get("text_trunk_device") == "privateANE+CPU" and
                    rk.get("vision_device") == "cpu" and rk.get("audio_device") == "cpu")
                metrics["passed"] = bool(metrics["passed"] and metrics["request_log_match"])
            if first_joint_body is None:
                first_joint_body = local["body"]; first_joint_request = local_req
            other_req = {"input": resolve_input(case["http_input"], args.videos_dir, True)}
            other = svc.request("POST", "/v1/embeddings", other_req)
            metrics["data_uri_status"] = other["status"]
            metrics["path_and_data_uri_byte_identical"] = other["body"] == local["body"]
            metrics["data_uri_wall_ms"] = other["wall_ms"]
            metrics["passed"] = bool(metrics["passed"] and metrics["path_and_data_uri_byte_identical"] and other["status"] == 200)
            # Visual-only counterpart with use_audio_in_video omitted.
            visual_req = {"input": resolve_input(case["visual_http_input"], args.videos_dir, False)}
            visual = svc.request("POST", "/v1/embeddings", visual_req)
            vlogs = extract_log_fields(svc.new_log_text())
            visual_ok = False; cos_visual = -2.0; visual_norm = 0.0; visual_tokens = -1
            if visual["status"] == 200:
                try:
                    vd = json.loads(visual["body"])
                    vv = np.asarray(vd["data"][0]["embedding"], dtype=np.float64)
                    cos_visual = cosine(vv, ref_visual); visual_norm = float(np.linalg.norm(vv))
                    visual_tokens = vd["usage"]["prompt_tokens"]
                    visual_ok = bool(np.isfinite(vv).all() and len(vv) == 1024 and cos_visual >= 0.999 and
                                     abs(visual_norm - 1.0) <= 0.005 and visual_tokens == case["visual"]["token_count"] and
                                     vd["usage"]["total_tokens"] == visual_tokens)
                except Exception as e:
                    print("FAIL parsing visual response", cid, e, file=sys.stderr)
            joint_vs_visual = cosine(v, np.asarray(json.loads(visual["body"])["data"][0]["embedding"], dtype=np.float64)) if visual["status"] == 200 else -2.0
            metrics["visual_only"] = {
                "status": visual["status"], "finite_and_norm": bool(visual_ok), "l2_norm": visual_norm,
                "cosine_vs_official_visual_fp32": cos_visual, "joint_vs_visual_cosine": joint_vs_visual,
                "usage": json.loads(visual["body"]).get("usage") if visual["status"] == 200 else None,
                "expected_visual_token_count": case["visual"]["token_count"],
                "expected_visual_video_tokens": case["visual"]["video_tokens"],
                "visual_log_tokens_match": bool(vlogs.get("last_visual_request_ok", {}).get("tokens") == case["visual"]["token_count"]),
                "visual_log_device_fields": bool(vlogs.get("last_visual_request_ok", {}).get("vision_device") == "cpu" and
                                                vlogs.get("last_visual_request_ok", {}).get("text_trunk_device") == "privateANE+CPU"),
                "response_distinct_from_joint": visual["body"] != local["body"],
                "passed": bool(visual_ok and cos_joint >= 0.999 and joint_vs_visual < 0.95 and visual["body"] != local["body"] and
                               vlogs.get("last_visual_request_ok", {}).get("tokens") == case["visual"]["token_count"]),
            }
            metrics["passed"] = bool(metrics["passed"] and metrics["visual_only"]["passed"])
            if first_visual_body is None: first_visual_body = visual["body"]
            responses["cold"]["cases"][cid] = {"local_request": local_req, "local_response": local["body"],
                "data_uri_request": other_req, "data_uri_response": other["body"],
                "visual_request": visual_req, "visual_response": visual["body"]}
            # Warm-cache latency samples: every repeated response must be byte-identical.
            count = args.long_samples if case["video_tokens"] > 100 else args.samples
            wall = []
            for _ in range(count):
                r = svc.request("POST", "/v1/embeddings", local_req)
                if r["status"] != 200 or r["body"] != local["body"]:
                    raise RuntimeError("%s latency sample mismatch status=%s" % (cid, r["status"]))
                wall.append(r["wall_ms"])
            arr = np.asarray(wall, dtype=np.float64)
            metrics["latency_ms"] = {"samples": len(wall), "min": float(arr.min()), "p50": float(np.percentile(arr, 50)),
                                     "p95": float(np.percentile(arr, 95)), "p99": float(np.percentile(arr, 99)),
                                     "mean": float(arr.mean()), "max": float(arr.max()),
                                     "single_stream_effective_rps": float(1.0 / (arr.mean() / 1000.0))}
            report.setdefault("cases", []).append({
                "id": cid, "mode": case["mode"], "video": case["video"], "source_fps": case["source_fps"],
                "sampled_frames": case["sampled_frames"], "frame_timestamps": case["frame_timestamps"],
                "video_grid_thw": case["video_grid_thw"], "patches": case["patches"],
                "video_tokens": case["video_tokens"], "audio_tokens": case["audio_tokens"],
                "audio_group_tokens": case["audio_group_tokens"], "expected_tokens": case["token_count"],
                "video_timestamps": case["video_timestamps"], "canonical_text": case["canonical_text"],
                "visual_canonical_text": case["visual_canonical_text"], "metrics": metrics,
            })
        # MRL dimensions on the first joint case.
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
        # Mixed string/object batch must carry AudioInVideo for the video sample.
        first_obj = json.loads(json.dumps(first_case["http_input"]))
        if isinstance(first_obj, dict):
            first_obj = {k: (str(videos / v) if k == "video" else v) for k, v in first_obj.items()}
            mix_req = {"input": ["hello", first_obj]}
            mix = svc.request("POST", "/v1/embeddings", mix_req)
            mix_ok = False; mix_cos = -2.0; mix_tokens = None; md = None
            if mix["status"] == 200:
                md = json.loads(mix["body"]); mv = np.asarray(md["data"][1]["embedding"], dtype=np.float64)
                mix_cos = cosine(mv, ref_path); mix_tokens = md["usage"]["prompt_tokens"]
                mix_ok = bool(len(md["data"]) == 2 and len(mv) == 1024 and mix_cos >= 0.999)
            report["mixed_batch_joint"] = {"request": mix_req, "status": mix["status"], "vectors": 2 if mix["status"] == 200 else 0,
                                            "video_vector_cosine_vs_official_joint": mix_cos, "usage": md.get("usage") if md is not None else None,
                                            "passed": mix_ok}
        # Explicit 400 rejections, then recovery.
        corrupt_path = work_dir / "corrupt_video.mp4"; corrupt_path.write_bytes(b"not a valid video file")
        one_video = str(videos / first_case["video"])
        no_audio = str(videos / "video_no_audio_2s.mp4"); audio_only = str(videos / "audio_only_2s.m4a")
        rejections = []
        def reject(name, req, needles):
            r = svc.request("POST", "/v1/embeddings", req)
            body = r["body"]; ok = r["status"] == 400 and all(n in body for n in needles)
            rejections.append({"name": name, "request": req, "expected": {"http_status": 400, "body_contains": needles},
                               "actual": {"http_status": r["status"], "body": body}, "passed": ok})
        reject("no-audio-video-with-use-audio-true", {"input": {"video": no_audio, "use_audio_in_video": True}},
               ["use_audio_in_video", "no decodable audio track"])
        reject("audio-only-container-with-use-audio-true", {"input": {"video": audio_only, "use_audio_in_video": True}},
               ["no decodable video track"])
        reject("corrupt-local-video-with-use-audio-true", {"input": {"video": str(corrupt_path), "use_audio_in_video": True}},
               ["use_audio_in_video"])
        reject("corrupt-data-uri-with-use-audio-true", {"input": {"video": "data:video/mp4;base64,bm90IGEgdmlkZW8=", "use_audio_in_video": True}},
               ["data URI"])
        reject("remote-http-video", {"input": {"video": "http://example.com/a.mp4", "use_audio_in_video": True}},
               ["remote", "never downloads"])
        reject("remote-https-video", {"input": {"video": "https://example.com/a.mp4", "use_audio_in_video": True}},
               ["remote", "never downloads"])
        reject("missing-local-file", {"input": {"video": "/definitely/missing/t43a-video.mp4", "use_audio_in_video": True}},
               ["not found"])
        reject("unsupported-uri-scheme", {"input": {"video": "file:///tmp/t43a.mp4", "use_audio_in_video": True}},
               ["scheme"])
        reject("invalid-base64", {"input": {"video": "data:video/mp4;base64,***", "use_audio_in_video": True}}, ["base64"])
        reject("nonboolean-toggle", {"input": {"video": one_video, "use_audio_in_video": "yes"}}, ["boolean"])
        reject("toggle-without-video", {"input": {"text": "hi", "use_audio_in_video": True}}, ["requires a 'video' field"])
        reject("toggle-true-with-separate-audio", {"input": {"video": one_video, "audio": "/tmp/a.wav", "use_audio_in_video": True}},
               ["use_audio_in_video", "omit"])
        reject("audio-and-video-mixed-fields", {"input": {"audio": "/tmp/a.wav", "video": one_video}},
               ["separate audio", "omit 'audio'"])
        reject("explicit-reversed-audio-video-pair", {"input": {"text": "<|audio|> over <|video|>", "video": one_video, "use_audio_in_video": True}},
               ["adjacent", "<|video|> <|audio|>"])
        reject("explicit-separated-video-audio-pair", {"input": {"text": "<|video|> text <|audio|>", "video": one_video, "use_audio_in_video": True}},
               ["adjacent"])
        reject("explicit-video-only-placeholder-appended-audio",
               {"input": {"text": "video <|video|> only", "video": one_video, "use_audio_in_video": True}}, ["adjacent"])
        report["rejections"] = rejections
        # Explicit false is byte-identical to omitted visual-only for first case.
        vis_input = resolve_input(first_case["visual_http_input"], args.videos_dir, False)
        explicit_false_req = {"input": dict(vis_input, use_audio_in_video=False)}
        with_false = svc.request("POST", "/v1/embeddings", explicit_false_req)
        report["use_audio_in_video_false_visual_only"] = {
            "request": explicit_false_req, "status": with_false["status"],
            "byte_identical_to_omitted_visual": with_false["body"] == first_visual_body,
            "passed": bool(with_false["status"] == 200 and with_false["body"] == first_visual_body)}
        rec = svc.request("POST", "/v1/embeddings", first_joint_request)
        report["recovery"] = {"status": rec["status"], "byte_identical_to_first_cold_joint_response": rec["body"] == first_joint_body,
                              "passed": bool(rec["status"] == 200 and rec["body"] == first_joint_body)}
        text_after = svc.request("POST", "/v1/embeddings", {"input": "hello"})
        report["text_only_after_video"] = {"status": text_after["status"],
                                           "byte_identical_to_before": text_after["body"] == text_before["body"],
                                           "passed": bool(text_after["status"] == 200 and text_after["body"] == text_before["body"])}
        cold_rc = svc.stop(); svc = None
        report["cold_start"]["exit_code"] = cold_rc
        report["cold_start"]["log_fields_after_requests"] = extract_log_fields(log_cold.read_text(errors="replace"))
    finally:
        if svc is not None:
            try: cold_rc = svc.stop()
            except Exception: pass
    # ---- warm cache hit run (same prepared-weight cache) ----
    log_warm = out_dir / (args.prefix + ".service-warm.log")
    warm_svc = None; warm_rc = None
    try:
        warm_svc, warm_info = start_ready(args, cache_dir, home_dir, str(log_warm), max_attempts=3, max_ready_seconds=args.max_ready_seconds)
        report["warm_start"] = warm_info
        warm_log = log_warm.read_text(errors="replace"); report["warm_start"]["log_fields"] = extract_log_fields(warm_log)
        wreq = {"input": resolve_input(first_case["http_input"], args.videos_dir, False)}
        wr = warm_svc.request("POST", "/v1/embeddings", wreq)
        report["warm_start"]["first_video_status"] = wr["status"]
        report["warm_start"]["first_video_wall_ms"] = wr["wall_ms"]
        report["warm_start"]["first_video_byte_identical_to_cold"] = wr["body"] == first_joint_body
        report["warm_start"]["cache_hit_field"] = ("cache_hit=true" in warm_log)
        report["warm_start"]["log_fields_after_first_video"] = extract_log_fields(warm_log + warm_svc.new_log_text())
        warm_rc = warm_svc.stop(); warm_svc = None
        report["warm_start"]["exit_code"] = warm_rc
        responses["warm"] = {"first_request": wreq, "first_response": wr["body"]}
    finally:
        if warm_svc is not None:
            try: warm_rc = warm_svc.stop()
            except Exception: pass
    out_json = out_dir / (args.prefix + ".json"); out_resp = out_dir / (args.prefix + ".responses.json")
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    out_resp.write_text(json.dumps(responses, indent=2, ensure_ascii=False) + "\n")
    props_mods = report["capabilities"]["props"].get("modalities", [])
    summary = {
        "cases": [(c["id"], c["metrics"]["cosine_vs_official_joint_fp32"], c["metrics"]["visual_only"]["cosine_vs_official_visual_fp32"],
                   c["metrics"]["path_and_data_uri_byte_identical"], c["metrics"]["passed"]) for c in report.get("cases", [])],
        "rejections_passed": all(r["passed"] for r in rejections), "mrl_passed": report["mrl"]["passed"],
        "mixed_batch_passed": report.get("mixed_batch_joint", {}).get("passed", False),
        "recovery": report["recovery"], "false_visual_ok": report["use_audio_in_video_false_visual_only"]["passed"],
        "cold_ready_ms": report["cold_start"]["ready_ms"], "cold_exit_code": cold_rc,
        "warm_ready_ms": report["warm_start"]["ready_ms"], "warm_cache_hit": report["warm_start"]["cache_hit_field"],
        "warm_byte_identical": report["warm_start"]["first_video_byte_identical_to_cold"],
        "props_modalities": props_mods,
    }
    print(json.dumps(summary, indent=2))
    all_ok = (all(c["metrics"]["passed"] for c in report.get("cases", [])) and
              all(r["passed"] for r in rejections) and report["mrl"]["passed"] and
              report.get("mixed_batch_joint", {}).get("passed", False) and
              report["recovery"]["passed"] and report["use_audio_in_video_false_visual_only"]["passed"] and
              report["text_only_before_video"]["status"] == 200 and report["text_only_after_video"]["passed"] and
              report["warm_start"]["cache_hit_field"] and report["warm_start"]["first_video_byte_identical_to_cold"] and
              report["capabilities"]["props_repeat_byte_identical"] and
              props_mods == ["text", "image", "video", "audio"] and
              cold_rc == 0 and warm_rc == 0)
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
