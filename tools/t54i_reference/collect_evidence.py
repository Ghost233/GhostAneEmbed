#!/usr/bin/env python3
"""Collect reproducible T54i WeMM-Embedding-4B audio-less video evidence from the real engine.

External acceptance tooling only. Starts the real native binary through its public CLI,
drives only /health, /props, /v1/models and POST /v1/embeddings, records cold+warm
cache startups, 8 video cases + 4 ordered image-text cases against independent
official 4B PyTorch CPU FP32 references, path/data-URI equality, token/grid/order,
MRL 64..2560, 26 no-audio/protocol rejections with recovery, latency samples, logs,
optional external ioreg snapshots and hashes into --out-dir/--prefix.*.
"""
from __future__ import annotations
import argparse, base64, datetime, hashlib, json, os, platform, re, signal, socket, subprocess, sys, tempfile, time, urllib.error, urllib.request
from pathlib import Path
import numpy as np


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def snapshot_dir(root):
    out = []
    for p in sorted(Path(root).iterdir()):
        if p.is_file():
            st = p.stat()
            out.append({"name": p.name, "bytes": int(st.st_size), "mtime_ns": int(st.st_mtime_ns)})
    return out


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
        env = dict(os.environ); env.update(HOME=self.home, CFFIXED_USER_HOME=self.home, TMPDIR=os.environ.get("TMPDIR", self.home))
        env.pop("GHOSTANE_ANE_LIBRARY_PATH", None)
        self.out = open(str(self.log_path).replace(".log", ".stdout"), "wb")
        self.err = open(self.log_path, "wb")
        cmd = [self.args.binary, "-m", self.args.model_dir, "--host", "127.0.0.1", "--port", str(self.port), "--cache-dir", self.cache_dir]
        self.command = cmd
        self.proc = subprocess.Popen(cmd, stdout=self.out, stderr=self.err, env=env)
        self.t0 = time.monotonic()

    def request(self, method, path, body=None, timeout=1800):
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
        svc = Service(args, cache_dir, os.path.join(home_dir, f"home-{attempt}-{int(time.time())}"), log_path, free_port())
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
                         "first_loading": first_loading, "loading_embed_reject": loading_reject, "pid": svc.proc.pid}
        rc = svc.stop(); log = Path(log_path).read_text(errors="replace")
        attempts.append({"attempt": attempt, "exit_code": rc, "ready_ms": ready_ms, "reason": log[-800:]})
        if "no ANE resources" not in log and "ANECCompile" not in log: break
        time.sleep(3)
    raise RuntimeError(f"service failed to become ready: {attempts}")


def resolve_input(inp, media_dirs, data_uri=False):
    videos_dir, images_dir = media_dirs
    def one(value):
        if isinstance(value, dict):
            out = {}
            for k, v in value.items():
                if k in ("video", "image") and isinstance(v, str):
                    base = Path(videos_dir) if k == "video" else Path(images_dir)
                    if v.startswith(("data:", "http://", "https://")): out[k] = v
                    elif data_uri:
                        raw = (base / v).read_bytes()
                        if k == "video":
                            mime = "video/quicktime" if v.endswith(".mov") else "video/mp4"
                        else:
                            mime = "image/png" if v.endswith(".png") else "image/jpeg"
                        out[k] = "data:" + mime + ";base64," + base64.b64encode(raw).decode("ascii")
                    else: out[k] = str((base / v).resolve())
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


def sample_ioreg(cls_name):
    try:
        p = subprocess.run(["ioreg", "-l", "-w0", "-r", "-c", cls_name], capture_output=True, text=True, timeout=45)
        return p.stdout if p.returncode == 0 else ""
    except Exception:
        return ""


def latency_summary(wall):
    arr = np.asarray(wall, dtype=np.float64)
    return {"samples": len(wall), "min": float(arr.min()),
            "p50": float(np.percentile(arr, 50)), "p95": float(np.percentile(arr, 95)),
            "p99": float(np.percentile(arr, 99)), "mean": float(arr.mean()), "max": float(arr.max()),
            "single_stream_effective_rps": float(1.0 / (arr.mean() / 1000.0))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", required=True); ap.add_argument("--model-dir", required=True)
    ap.add_argument("--reference-dir", required=True); ap.add_argument("--videos-dir", required=True)
    ap.add_argument("--images-dir", required=True)
    ap.add_argument("--work-dir", required=True); ap.add_argument("--out-dir", required=True)
    ap.add_argument("--prefix", default="t54i-wemm-4b-video")
    ap.add_argument("--samples", type=int, default=3); ap.add_argument("--long-samples", type=int, default=1)
    ap.add_argument("--cache-dir", default=""); ap.add_argument("--max-ready-seconds", type=int, default=480)
    ap.add_argument("--skip-warm", action="store_true"); ap.add_argument("--skip-ioreg", action="store_true")
    args = ap.parse_args()
    now = datetime.datetime.now(datetime.timezone.utc)
    stamp = now.strftime("%Y%m%dT%H%M%SZ")
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = Path(args.work_dir); work_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.cache_dir or str(work_dir / ("cache-" + stamp))
    if not args.cache_dir and os.path.exists(cache_dir): raise RuntimeError(f"cold cache directory already exists: {cache_dir}")
    home_dir = os.path.join(tempfile.gettempdir(), "ghostane-t54i-evidence-home-" + stamp); os.makedirs(home_dir, exist_ok=True)
    ref_dir = Path(args.reference_dir)
    manifest = json.loads((ref_dir / "manifest.json").read_text())
    out_dim = int(manifest["output_dimension"])
    mrl_dims = [int(d) for d in manifest["mrl_dims"]]
    ref_vectors = {c["id"]: np.load(ref_dir / c["vector_file"]) for c in manifest["cases"]}
    image_refs = {c["id"]: np.load(ref_dir / c["vector_file"]) for c in manifest.get("image_cases", [])}
    media_dirs = (args.videos_dir, args.images_dir)
    before_model = snapshot_dir(args.model_dir)
    report = {
        "task": "GhostAneEmbed #87 [T54i] WeMM 4B 无音频视频", "tree": "tree-612fa460725aa93b", "issue_task": "issue-87",
        "collected_at_utc": now.isoformat(), "host": platform.platform(), "machine": platform.machine(),
        "python_external_only": platform.python_version(), "binary": str(Path(args.binary).resolve()),
        "binary_sha256": sha256_file(Path(args.binary)), "model_dir": args.model_dir, "cache_dir": cache_dir,
        "reference_dir": args.reference_dir, "reference_manifest_sha256": sha256_file(ref_dir / "manifest.json"),
        "videos_dir": args.videos_dir, "images_dir": args.images_dir,
        "samples_per_case": args.samples, "long_samples": args.long_samples,
        "output_dimension": out_dim, "mrl_dims": mrl_dims,
        "reference_summary": {
            "model_id": manifest["model_id"], "reference_dtype": manifest["reference_dtype"],
            "reference_device": manifest["reference_device"], "torch": manifest["torch"],
            "transformers": manifest["transformers"], "torchvision": manifest["torchvision"],
            "qwen_vl_utils_version": manifest["qwen_vl_utils_version"], "cases": len(manifest["cases"]),
            "image_cases": len(manifest.get("image_cases", [])),
            "video_rules": manifest["video_rules"], "source_files": manifest["source_files"],
            "cases": {c["id"]: {k: c[k] for k in ("mode", "video", "video_sha256", "source_total_frames",
                         "source_fps", "frame_count", "frame_indices", "token_timestamps", "decoded_timestamps",
                         "video_grid_thw", "patches", "resized_height", "resized_width", "video_tokens",
                         "token_count", "canonical_text")} for c in manifest["cases"]},
            "image_cases": {c["id"]: {k: c[k] for k in ("mode", "image", "image_sha256", "image_grid_thw", "token_count")} for c in manifest.get("image_cases", [])},
            "sampling_only_cases": {c["id"]: {k: c[k] for k in ("video", "video_sha256", "source_total_frames",
                         "source_fps", "sampled_frames", "frame_indices")} for c in manifest["sampling_only_cases"]},
        },
    }
    responses = {"cold": {"cases": {}, "image_cases": {}, "mrl": []}, "warm": {}}
    svc = None; cold_rc = None; warm_rc = None; cold_info = {}
    ioreg_during = {}; ioreg_after = {}
    try:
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
            local_req = {"input": resolve_input(case["http_input"], media_dirs, False)}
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
                "passed": bool(np.isfinite(v).all() and len(v) == out_dim and cos_final >= 0.999 and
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
                metrics["request_video_tokens_match_expected"] = int(rk.get("video_tokens", -1)) == case["video_tokens"] and int(rk.get("tokens", -1)) == case["token_count"] and int(rk.get("dim", -1)) == out_dim
                metrics["text_trunk_device_ane"] = rk.get("text_trunk_device") == "privateANE+CPU"
                metrics["vision_profile_cpu_fp32"] = rk.get("vision_device") == "cpu" and rk.get("vision_profile") == "cpu-fp32"
                metrics["passed"] = bool(metrics["passed"] and metrics["request_video_tokens_match_expected"] and metrics["text_trunk_device_ane"] and metrics["vision_profile_cpu_fp32"])
            if first_case_body is None: first_case_body = local["body"]
            case_bodies[cid] = local["body"]
            other_req = {"input": resolve_input(case["http_input"], media_dirs, True)}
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
            metrics["latency_ms"] = latency_summary(wall)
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
        for case in manifest.get("image_cases", []):
            cid = case["id"]
            local_req = {"input": resolve_input(case["http_input"], media_dirs, False)}
            local = svc.request("POST", "/v1/embeddings", local_req)
            if local["status"] != 200: raise RuntimeError(f"{cid} image local failed {local['status']} {local['body'][:300]}")
            d = json.loads(local["body"]); v = np.asarray(d["data"][0]["embedding"], dtype=np.float64)
            ref_final = image_refs[cid]["final"].astype(np.float64)
            ref_fp32 = image_refs[cid]["final_fp32"].astype(np.float64)
            cos_final = cosine(v, ref_final); cos_fp32 = cosine(v, ref_fp32); norm = float(np.linalg.norm(v))
            metrics = {
                "status": local["status"], "dimensions": len(v), "finite": bool(np.isfinite(v).all()),
                "l2_norm": norm, "l2_norm_error": float(abs(norm - 1.0)),
                "cosine_vs_official_final_bf16_prefix": cos_final, "cosine_vs_official_final_fp32": cos_fp32,
                "max_abs_vs_official_final": float(np.max(np.abs(v - ref_final))),
                "cosine_threshold": 0.999,
                "usage": d["usage"], "expected_token_count": case["token_count"],
                "wall_ms": local["wall_ms"],
                "passed": bool(np.isfinite(v).all() and len(v) == out_dim and cos_final >= 0.999 and
                               abs(norm - 1.0) <= 0.005 and d["usage"]["prompt_tokens"] == case["token_count"] and
                               d["usage"]["total_tokens"] == case["token_count"]),
            }
            other_req = {"input": resolve_input(case["http_input"], media_dirs, True)}
            other = svc.request("POST", "/v1/embeddings", other_req)
            metrics["data_uri_status"] = other["status"]
            metrics["path_and_data_uri_byte_identical"] = other["body"] == local["body"]
            metrics["data_uri_wall_ms"] = other["wall_ms"]
            metrics["passed"] = bool(metrics["passed"] and other["status"] == 200 and metrics["path_and_data_uri_byte_identical"])
            responses["cold"]["image_cases"][cid] = {"local_request": local_req, "local_response": local["body"],
                                                     "data_uri_request": other_req, "data_uri_response": other["body"]}
            wall = []
            for _ in range(args.samples):
                r = svc.request("POST", "/v1/embeddings", local_req)
                if r["status"] != 200 or r["body"] != local["body"]: raise RuntimeError(f"{cid} image latency sample mismatch status={r['status']}")
                wall.append(r["wall_ms"])
            metrics["latency_ms"] = latency_summary(wall)
            report.setdefault("image_cases", []).append({
                "id": cid, "mode": case["mode"], "image": case["image"], "image_sha256": case["image_sha256"],
                "image_grid_thw": case["image_grid_thw"], "expected_tokens": case["token_count"], "metrics": metrics,
            })
        props_after = svc.request("GET", "/props")
        report["capabilities"]["props_after_video"] = json.loads(props_after["body"])
        if not args.skip_ioreg:
            pid = svc.proc.pid
            lb = sample_ioreg("H1xANELoadBalancer"); h11 = sample_ioreg("H11ANEIn")
            (out_dir / (args.prefix + ".ane-ioreg-during.txt")).write_text(lb)
            (out_dir / (args.prefix + ".ane-ioreg-H11ANEIn.txt")).write_text(h11)
            ioreg_during = {"pid": pid, "service_client_lines": lb.count(f"pid {pid}, ghost-ane-embed"),
                            "loadbalancer_bytes": len(lb.encode()), "h11anein_bytes": len(h11.encode())}
            report["ioreg_during"] = ioreg_during
        first_case = manifest["cases"][0]
        ref_npz = ref_vectors[first_case["id"]]
        mrl_rows = []
        for dim in mrl_dims:
            req = {"input": resolve_input(first_case["http_input"], media_dirs, False), "dimensions": dim}
            r = svc.request("POST", "/v1/embeddings", req)
            d = json.loads(r["body"]); v = np.asarray(d["data"][0]["embedding"], dtype=np.float64)
            ref_d = ref_npz[f"mrl_{dim}"].astype(np.float64)
            cos_d = cosine(v, ref_d)
            ok = bool(r["status"] == 200 and len(v) == dim and np.isfinite(v).all() and cos_d >= 0.999 and
                      abs(np.linalg.norm(v) - 1.0) <= 0.005 and d["usage"]["prompt_tokens"] == first_case["token_count"])
            mrl_rows.append({"case": first_case["id"], "dimensions": dim, "status": r["status"],
                             "response_dimensions": len(v), "cosine_vs_official_mrl_vector": cos_d,
                             "reference_vector": f"mrl_{dim}", "l2_norm": float(np.linalg.norm(v)),
                             "usage": d["usage"], "passed": ok})
            responses["cold"]["mrl"].append({"dimensions": dim, "request": req, "response": r["body"]})
        report["mrl"] = {"rows": mrl_rows, "passed": all(x["passed"] for x in mrl_rows)}
        corrupt_path = work_dir / "corrupt_video.mp4"; corrupt_path.write_bytes(b"not a valid video file")
        videos = Path(args.videos_dir).resolve()
        images = Path(args.images_dir).resolve()
        repo_root = Path(__file__).resolve().parents[2]
        wav_path = repo_root / "tools" / "wemm_audio_reference" / "audio" / "tone440_0.8s.wav"
        one_video = str(videos / first_case["video"])
        audio_track_video = str(videos / "video_audio_track_12f_64x64.mp4")
        audio_only = str(videos / "audio_only_2s.m4a")
        one_image = str((images / manifest["image_cases"][0]["image"]).resolve())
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
        reject("missing-local-file", {"input": {"video": "/definitely/missing/t54i-video.mp4"}}, {400}, ["video file not found"])
        reject("corrupt-local-file", {"input": {"video": str(corrupt_path)}}, {400}, ["video input rejected"])
        reject("corrupt-data-uri", {"input": {"video": "data:video/mp4;base64,bm90IGEgdmlkZW8="}}, {400}, ["video input rejected"])
        reject("unsupported-uri-scheme", {"input": {"video": "file:///tmp/t54i.mp4"}}, {400}, ["scheme"])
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
        with_false = svc.request("POST", "/v1/embeddings", {"input": {"video": audio_track_video, "use_audio_in_video": False}})
        report["use_audio_in_video_false_visual_only"] = {"status": with_false["status"],
            "byte_identical_to_omitted_audio_track_video": with_false["body"] == case_bodies.get("video-audio-track-visual-only"),
            "compared_case": "video-audio-track-visual-only"}
        rec = svc.request("POST", "/v1/embeddings", {"input": resolve_input(first_case["http_input"], media_dirs, False)})
        report["recovery"] = {"status": rec["status"], "byte_identical_to_first_cold_video_response": rec["body"] == first_case_body}
        text_after = svc.request("POST", "/v1/embeddings", {"input": "hello"})
        report["text_only_after_video"] = {"status": text_after["status"],
                                           "byte_identical_to_before": text_after["body"] == text_before["body"]}
        cold_pid = svc.proc.pid
        cold_rc = svc.stop(); report["cold_start"]["exit_code"] = cold_rc; svc = None
        if not args.skip_ioreg:
            lb_after = sample_ioreg("H1xANELoadBalancer")
            (out_dir / (args.prefix + ".ane-ioreg-after-exit.txt")).write_text(lb_after)
            ioreg_after = {"pid": cold_pid, "service_client_lines": lb_after.count(f"pid {cold_pid}, ghost-ane-embed")}
            report["ioreg_after_exit"] = ioreg_after
        report["cold_start"]["log_fields_after_requests"] = extract_log_fields(log_cold.read_text(errors="replace"))
        warm_ok = True
        if not args.skip_warm:
            log_warm = out_dir / (args.prefix + ".service-warm.log")
            warm_svc = None
            try:
                warm_svc, warm_info = start_ready(args, cache_dir, home_dir, str(log_warm), max_attempts=3,
                                                  max_ready_seconds=args.max_ready_seconds)
                report["warm_start"] = warm_info; report["warm_start"]["command"] = warm_svc.command
                warm_log = log_warm.read_text(errors="replace"); report["warm_start"]["log_fields"] = extract_log_fields(warm_log)
                wreq = {"input": resolve_input(first_case["http_input"], media_dirs, False)}
                wr = warm_svc.request("POST", "/v1/embeddings", wreq)
                report["warm_start"]["first_video_status"] = wr["status"]
                report["warm_start"]["first_video_wall_ms"] = wr["wall_ms"]
                report["warm_start"]["first_video_byte_identical_to_cold"] = wr["body"] == first_case_body
                report["warm_start"]["cache_hit_field"] = ("cache_hit=true" in warm_log)
                report["warm_start"]["log_fields_after_first_video"] = extract_log_fields(warm_svc.new_log_text() + warm_log)
                warm_rc = warm_svc.stop(); warm_svc = None; report["warm_start"]["exit_code"] = warm_rc
                responses["warm"] = {"first_request": wreq, "first_response": wr["body"]}
                warm_ok = bool(report["warm_start"]["cache_hit_field"] and
                               report["warm_start"]["first_video_byte_identical_to_cold"] and warm_rc == 0)
            finally:
                if warm_svc is not None: warm_rc = warm_svc.stop()
    finally:
        if svc is not None:
            cold_rc = svc.stop()
            if "cold_start" in report: report["cold_start"]["exit_code"] = cold_rc
    after_model = snapshot_dir(args.model_dir)
    source_unchanged = before_model == after_model
    report["source_readonly_unchanged"] = source_unchanged
    out_json = out_dir / (args.prefix + ".json"); out_resp = out_dir / (args.prefix + ".responses.json")
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    out_resp.write_text(json.dumps(responses, indent=2, ensure_ascii=False) + "\n")
    props_full = report["capabilities"]["props"]
    props_mods = props_full.get("modalities", [])
    models_mods = report["capabilities"]["models"]["data"][0].get("modalities", [])
    towers = props_full.get("modality_towers", {})
    audio_unavailable = (isinstance(towers, dict) and isinstance(towers.get("audio"), dict) and
                         towers["audio"].get("available") is False and towers["audio"].get("state") == "unavailable")
    initial_vision_unloaded = isinstance(towers.get("vision"), dict) and towers["vision"].get("state") == "unloaded"
    after_towers = report["capabilities"]["props_after_video"].get("modality_towers", {})
    vision_loaded_after_video = isinstance(after_towers.get("vision"), dict) and after_towers["vision"].get("state") == "loaded"
    caps_ok = (props_full.get("id") == "wemm-embedding-4b" and props_full.get("model") == "wemm-embedding-4b" and
               props_full.get("output_dimensions") == out_dim and props_full.get("mrl_dimensions") == mrl_dims and
               props_full.get("context_length") == 32768 and props_full.get("pooling") == "last" and
               props_mods == ["text", "image", "video"] and models_mods == ["text", "image", "video"] and
               audio_unavailable and initial_vision_unloaded and vision_loaded_after_video)
    ioreg_ok = True if args.skip_ioreg else bool(ioreg_during.get("service_client_lines", 0) > 0 and ioreg_after.get("service_client_lines", 1) == 0)
    summary = {
        "cases": [(c["id"], c["metrics"]["cosine_vs_official_final_bf16_prefix"], c["metrics"]["l2_norm"],
                   c["metrics"]["path_and_data_uri_byte_identical"], c["metrics"]["passed"]) for c in report.get("cases", [])],
        "image_cases": [(c["id"], c["metrics"]["cosine_vs_official_final_bf16_prefix"], c["metrics"]["l2_norm"],
                         c["metrics"]["path_and_data_uri_byte_identical"], c["metrics"]["passed"]) for c in report.get("image_cases", [])],
        "rejections_passed": all(r["passed"] for r in rejections), "mrl_passed": report["mrl"]["passed"],
        "recovery": report["recovery"], "cold_ready_ms": cold_info.get("ready_ms"), "cold_exit_code": cold_rc,
        "warm_ready_ms": report.get("warm_start", {}).get("ready_ms"), "warm_cache_hit": report.get("warm_start", {}).get("cache_hit_field"),
        "warm_byte_identical": report.get("warm_start", {}).get("first_video_byte_identical_to_cold"),
        "props_id": props_full.get("id"), "props_modalities": props_mods,
        "models_modalities": models_mods, "audio_unavailable": audio_unavailable, "capabilities_ok": caps_ok,
        "source_unchanged": source_unchanged, "ioreg_ok": ioreg_ok,
    }
    print(json.dumps(summary, indent=2))
    all_ok = (all(c["metrics"]["passed"] for c in report.get("cases", []))
              and all(c["metrics"]["passed"] for c in report.get("image_cases", []))
              and all(r["passed"] for r in rejections) and report["mrl"]["passed"]
              and report["recovery"]["status"] == 200 and report["recovery"]["byte_identical_to_first_cold_video_response"]
              and report["use_audio_in_video_false_visual_only"]["status"] == 200
              and report["use_audio_in_video_false_visual_only"]["byte_identical_to_omitted_audio_track_video"]
              and report["text_only_before_video"]["status"] == 200
              and report["text_only_after_video"]["byte_identical_to_before"]
              and warm_ok and caps_ok and report["capabilities"]["props_repeat_byte_identical"]
              and source_unchanged and ioreg_ok and cold_rc == 0 and (args.skip_warm or warm_rc == 0))
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
