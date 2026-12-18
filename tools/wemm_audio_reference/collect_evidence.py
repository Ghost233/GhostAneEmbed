#!/usr/bin/env python3
"""Collect reproducible T41 WeMM 0.9B audio evidence from the real native engine.

External acceptance tooling only (never imported by ghost-ane-embed). Starts the
real native binary through its public CLI, drives only HTTP /health, /props,
/v1/models and POST /v1/embeddings, records cold+warm cache startups, official
reference comparisons, path/data-URI equality, explicit 400 rejections with
recovery, latency samples, logs and hashes into --out-dir/--prefix.*.
"""
from __future__ import annotations
import argparse, base64, datetime, hashlib, json, os, platform, re, signal, socket, struct, subprocess, sys, tempfile, time, urllib.error, urllib.request, wave
from pathlib import Path
import numpy as np


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p


def read_tail(path, offset=0):
    with open(path, "rb") as f:
        f.seek(offset); data = f.read(); return data.decode("utf-8", "replace"), offset + len(data)


def make_silent_wav(path, seconds):
    n = 16000 * seconds
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1); f.setsampwidth(2); f.setframerate(16000)
        f.writeframes(b"\x00\x00" * n)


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
        if self.proc is None:
            return None
        if self.proc.poll() is None:
            self.proc.send_signal(signal.SIGTERM)
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.proc.kill(); self.proc.wait()
        self.out.close(); self.err.close()
        return self.proc.returncode


def start_ready(args, cache_dir, home_dir, log_path, max_attempts=5, max_ready_seconds=420):
    attempts = []
    for attempt in range(1, max_attempts + 1):
        svc = Service(args, cache_dir, os.path.join(home_dir, f"home-{attempt}"), log_path, free_port())
        svc.start(); loading_samples = 0; ready = False; first_loading = None; loading_reject = None
        while time.monotonic() - svc.t0 < max_ready_seconds:
            if svc.proc.poll() is not None:
                break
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
        # Shared-host ANE contention can surface either as exhausted ANE
        # resources or as a transient compiler-cache failure while another
        # worktree compiles at the same time; both are retried on a fresh
        # process/port and never recorded as a successful run.
        if "no ANE resources" not in log and "ANECCompile" not in log:
            break
        time.sleep(3)
    raise RuntimeError(f"service failed to become ready: {attempts}")


def resolve_input(inp, audio_dir, data_uri=False):
    def one(value):
        if isinstance(value, dict):
            out = {}
            for k, v in value.items():
                if k == "audio" and isinstance(v, str):
                    if v.startswith(("data:", "http://", "https://")):
                        out[k] = v
                    elif data_uri:
                        raw = (Path(audio_dir) / v).read_bytes()
                        mime = "audio/wav" if v.endswith(".wav") else "audio/octet-stream"
                        out[k] = "data:" + mime + ";base64," + base64.b64encode(raw).decode("ascii")
                    else:
                        out[k] = str((Path(audio_dir) / v).resolve())
                else:
                    out[k] = one(v)
            return out
        if isinstance(value, list):
            return [one(x) for x in value]
        return value
    return one(inp)


def parse_kv(text):
    out = {}
    for m in re.finditer(r'([A-Za-z0-9_]+)=("[^"]*"|\S+)', text):
        value = m.group(2).strip('"')
        try:
            out[m.group(1)] = float(value) if ("." in value or "e" in value.lower()) else int(value)
        except ValueError:
            out[m.group(1)] = value
    return out


def extract_log_fields(text):
    out = {}
    def last(pattern):
        found = re.findall(pattern, text)
        return found[-1] if found else None
    trunk = last(r"wemm ANE trunk prepared: (.*)")
    if trunk: out["ane_trunk_prepared"] = parse_kv(trunk)
    tower = last(r"wemm audio tower: (.*)")
    if tower: out["audio_tower"] = parse_kv(tower)
    okline = last(r"wemm audio ok: (.*)")
    if okline:
        out["last_audio_ok"] = parse_kv(okline); out["last_audio_ok_raw"] = okline
    reqline = last(r"wemm audio request ok: (.*)")
    if reqline:
        out["last_audio_request_ok"] = parse_kv(reqline); out["last_audio_request_ok_raw"] = reqline
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", required=True); ap.add_argument("--model-dir", required=True)
    ap.add_argument("--reference-dir", required=True); ap.add_argument("--audio-dir", required=True)
    ap.add_argument("--work-dir", required=True); ap.add_argument("--out-dir", required=True)
    ap.add_argument("--prefix", default="t41-wemm-audio-omni")
    ap.add_argument("--samples", type=int, default=11); ap.add_argument("--long-samples", type=int, default=5)
    ap.add_argument("--cache-dir", default="")
    ap.add_argument("--max-ready-seconds", type=int, default=420)
    args = ap.parse_args()
    now = datetime.datetime.now(datetime.timezone.utc)
    stamp = now.strftime("%Y%m%dT%H%M%SZ")
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = Path(args.work_dir); work_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.cache_dir or str(work_dir / ("cache-" + stamp))
    if not args.cache_dir and os.path.exists(cache_dir):
        raise RuntimeError(f"cold cache directory already exists: {cache_dir}")
    home_dir = os.path.join(tempfile.gettempdir(), "ghostane-t41-evidence-home-" + stamp); os.makedirs(home_dir, exist_ok=True)
    manifest = json.loads((Path(args.reference_dir) / "manifest.json").read_text())
    ref_vectors = {c["id"]: np.load(Path(args.reference_dir) / c["vector_file"]) for c in manifest["cases"]}
    report = {
        "task": "GhostAneEmbed #54 [T41] Omni 0.9B audio", "tree": "tree-612fa460725aa93b", "issue_task": "issue-54",
        "collected_at_utc": now.isoformat(), "host": platform.platform(), "machine": platform.machine(),
        "python_external_only": platform.python_version(), "binary": str(Path(args.binary).resolve()),
        "binary_sha256": sha256_file(args.binary), "model_dir": args.model_dir, "cache_dir": cache_dir,
        "reference_dir": args.reference_dir,
        "reference_manifest_sha256": sha256_file(Path(args.reference_dir) / "manifest.json"),
        "audio_dir": args.audio_dir, "samples_per_case": args.samples, "long_samples": args.long_samples,
        "reference_summary": {
            "model_id": manifest["model_id"], "reference_dtype": manifest["reference_dtype"],
            "reference_device": manifest["reference_device"], "torch": manifest["torch"],
            "transformers": manifest["transformers"], "cases": len(manifest["cases"]),
            "audio_tower_param_dtypes": manifest["audio_tower_param_dtypes"],
            "audio_input": manifest["audio_input"], "source_files": manifest["source_files"],
            "audio": {c["id"]: {"audio": c["audio"], "sha256": c["audio_sha256"], "bytes": c["audio_bytes"],
                                 "samples": c["samples"], "duration_seconds": c["duration_seconds"]}
                      for c in manifest["cases"]},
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
    report["text_only_before_audio"] = {"status": text_before["status"],
                                        "sha256": hashlib.sha256(text_before["body"].encode()).hexdigest()}
    first_case_body = None
    for i, case in enumerate(manifest["cases"]):
        cid = case["id"]
        local_req = {"input": resolve_input(case["http_input"], args.audio_dir, False)}
        local = svc.request("POST", "/v1/embeddings", local_req)
        logs = extract_log_fields(svc.new_log_text())
        if local["status"] != 200:
            raise RuntimeError(f"{cid} local failed {local['status']} {local['body'][:300]}")
        d = json.loads(local["body"]); v = np.asarray(d["data"][0]["embedding"], dtype=np.float64)
        ref = ref_vectors[cid]["final"].astype(np.float64)
        cos = float(np.dot(v, ref) / (np.linalg.norm(v) * np.linalg.norm(ref)))
        metrics = {
            "status": local["status"], "dimensions": len(v), "finite": bool(np.isfinite(v).all()),
            "l2_norm": float(np.linalg.norm(v)), "l2_norm_error": float(abs(np.linalg.norm(v) - 1.0)),
            "cosine_vs_official": cos, "max_abs_vs_official": float(np.max(np.abs(v - ref))),
            "cosine_threshold": 0.999,
            "passed": bool(np.isfinite(v).all() and len(v) == 1024 and cos >= 0.999 and
                           abs(np.linalg.norm(v) - 1.0) <= 0.005 and
                           d["usage"]["prompt_tokens"] == case["token_count"]),
            "usage": d["usage"], "expected_token_count": case["token_count"],
            "expected_audio_chunks": case["audio_chunks"], "expected_audio_tokens": case["audio_tokens"],
            "expected_audio_groups": case["audio_group_tokens"],
            "expected_audio_timestamps": case["audio_group_timestamps"],
            "wall_ms": local["wall_ms"], "server_log": logs,
        }
        if logs.get("last_audio_ok"):
            ok = logs["last_audio_ok"]
            metrics["server_devices"] = {
                "audio_device": "cpu", "audio_profile": "cpu-fp32",
                "text_trunk_device": "privateANE+CPU", "text_profile": "ane-fp16+cpu-fp32",
                "audio_forward_device_fields_present": all(k in ok for k in
                    ("conv_ms", "whisper_ms", "qformer_ms", "project_ms")),
            }
        if first_case_body is None:
            first_case_body = local["body"]
        other_req = {"input": resolve_input(case["http_input"], args.audio_dir, True)}
        other = svc.request("POST", "/v1/embeddings", other_req)
        metrics["data_uri_status"] = other["status"]
        metrics["path_and_data_uri_byte_identical"] = other["body"] == local["body"]
        metrics["data_uri_wall_ms"] = other["wall_ms"]
        metrics["passed"] = bool(metrics["passed"] and metrics["path_and_data_uri_byte_identical"] and other["status"] == 200)
        responses["cold"]["cases"][cid] = {"local_request": local_req, "local_response": local["body"],
                                           "data_uri_request": other_req, "data_uri_response": other["body"]}
        count = args.long_samples if case["audio_chunks"] > 1 else args.samples
        wall = []
        for _ in range(count):
            r = svc.request("POST", "/v1/embeddings", local_req)
            if r["status"] != 200 or r["body"] != local["body"]:
                raise RuntimeError(f"{cid} latency sample response mismatch status={r['status']}")
            wall.append(r["wall_ms"])
        arr = np.asarray(wall, dtype=np.float64)
        metrics["latency_ms"] = {"samples": len(wall), "min": float(arr.min()),
                                 "p50": float(np.percentile(arr, 50)), "p95": float(np.percentile(arr, 95)),
                                 "p99": float(np.percentile(arr, 99)), "mean": float(arr.mean()),
                                 "max": float(arr.max()),
                                 "single_stream_effective_rps": float(1.0 / (arr.mean() / 1000.0))}
        report.setdefault("cases", []).append({
            "id": cid, "mode": case["mode"], "audio": case["audio"], "samples": case["samples"],
            "duration_seconds": case["duration_seconds"], "audio_chunks": case["audio_chunks"],
            "audio_tokens": case["audio_tokens"], "audio_group_tokens": case["audio_group_tokens"],
            "audio_group_timestamps": case["audio_group_timestamps"],
            "expected_tokens": case["token_count"], "canonical_text": case["canonical_text"],
            "metrics": metrics,
        })
    # ---- rejections ----
    corrupt_path = work_dir / "corrupt_audio.wav"; corrupt_path.write_bytes(b"not a valid audio file")
    long_path = work_dir / "too_long_361s.wav"; make_silent_wav(long_path, 361)
    one_audio = str((Path(args.audio_dir) / "tone440_0.8s.wav").resolve())
    one_image = str((Path(args.audio_dir).parent / "wemm_vision_reference" / "images" / "square_gradient_96x96.png").resolve())
    rejections = []
    def reject(name, req, needles):
        r = svc.request("POST", "/v1/embeddings", req); body = r["body"]
        ok = r["status"] == 400 and all(n in body for n in needles)
        rejections.append({"name": name, "request": req,
                           "expected": {"http_status": 400, "body_contains": needles},
                           "actual": {"http_status": r["status"], "body": body}, "passed": ok})
    reject("remote-http", {"input": {"audio": "http://example.com/a.wav"}}, ["remote", "never downloads"])
    reject("remote-https", {"input": {"audio": "https://example.com/a.wav"}}, ["remote", "never downloads"])
    reject("missing-local-file", {"input": {"audio": "/definitely/missing/t41-audio.wav"}}, ["not found"])
    reject("corrupt-local-file", {"input": {"audio": str(corrupt_path)}}, ["audio input rejected"])
    reject("corrupt-data-uri", {"input": {"audio": "data:audio/wav;base64,bm90IGFuIGF1ZGlv"}}, ["audio input rejected"])
    reject("unsupported-uri-scheme", {"input": {"audio": "file:///tmp/t41.wav"}}, ["scheme"])
    reject("multiple-audio", {"input": {"audio": [one_audio, one_audio]}}, ["multiple audio"])
    reject("audio-and-image-object", {"input": {"audio": one_audio, "image": one_image}}, ["simultaneous audio and image"])
    reject("audio-and-image-array", {"input": [{"audio": one_audio}, {"image": one_image}]}, ["simultaneous audio and image"])
    reject("video-unsupported", {"input": {"video": "/tmp/t41.mp4"}}, ["'video' input is not supported"])
    reject("too-long-over-360s", {"input": {"audio": str(long_path)}}, ["360"])
    report["rejections"] = rejections
    rec = svc.request("POST", "/v1/embeddings", {"input": resolve_input(manifest["cases"][0]["http_input"], args.audio_dir, False)})
    report["recovery"] = {"status": rec["status"], "byte_identical_to_first_cold_audio_response": rec["body"] == first_case_body}
    text_after = svc.request("POST", "/v1/embeddings", {"input": "hello"})
    report["text_only_after_audio"] = {"status": text_after["status"],
                                       "byte_identical_to_before": text_after["body"] == text_before["body"]}
    cold_rc = svc.stop(); report["cold_start"]["exit_code"] = cold_rc
    report["cold_start"]["log_fields_after_requests"] = extract_log_fields(log_cold.read_text(errors="replace"))
    # ---- warm hit run (same prepared-weight cache) ----
    log_warm = out_dir / (args.prefix + ".service-warm.log")
    warm_svc, warm_info = start_ready(args, cache_dir, home_dir, str(log_warm), max_attempts=3,
                                      max_ready_seconds=args.max_ready_seconds)
    report["warm_start"] = warm_info; report["warm_start"]["command"] = warm_svc.command
    warm_log = log_warm.read_text(errors="replace"); report["warm_start"]["log_fields"] = extract_log_fields(warm_log)
    wreq = {"input": resolve_input(manifest["cases"][0]["http_input"], args.audio_dir, False)}
    wr = warm_svc.request("POST", "/v1/embeddings", wreq)
    report["warm_start"]["first_audio_status"] = wr["status"]
    report["warm_start"]["first_audio_wall_ms"] = wr["wall_ms"]
    report["warm_start"]["first_audio_byte_identical_to_cold"] = wr["body"] == first_case_body
    report["warm_start"]["cache_hit_field"] = ("cache_hit=true" in warm_log)
    report["warm_start"]["log_fields_after_first_audio"] = extract_log_fields(warm_svc.new_log_text() + warm_log)
    warm_rc = warm_svc.stop(); report["warm_start"]["exit_code"] = warm_rc
    responses["warm"] = {"first_request": wreq, "first_response": wr["body"]}
    out_json = out_dir / (args.prefix + ".json"); out_resp = out_dir / (args.prefix + ".responses.json")
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    out_resp.write_text(json.dumps(responses, indent=2, ensure_ascii=False) + "\n")
    props_mods = report["capabilities"]["props"].get("modalities", [])
    models_mods = report["capabilities"]["models"]["data"][0].get("modalities", [])
    summary = {
        "cases": [(c["id"], c["metrics"]["cosine_vs_official"], c["metrics"]["path_and_data_uri_byte_identical"], c["metrics"]["passed"]) for c in report["cases"]],
        "rejections_passed": all(r["passed"] for r in rejections), "recovery": report["recovery"],
        "cold_ready_ms": cold_info["ready_ms"], "cold_exit_code": cold_rc,
        "warm_ready_ms": warm_info["ready_ms"], "warm_cache_hit": report["warm_start"]["cache_hit_field"],
        "warm_byte_identical": report["warm_start"]["first_audio_byte_identical_to_cold"],
        "props_modalities": props_mods, "models_modalities": models_mods,
    }
    print(json.dumps(summary, indent=2))
    all_ok = (all(c["metrics"]["passed"] for c in report["cases"])
              and all(r["passed"] for r in rejections)
              and report["recovery"]["status"] == 200
              and report["recovery"]["byte_identical_to_first_cold_audio_response"]
              and report["text_only_before_audio"]["status"] == 200
              and report["text_only_after_audio"]["byte_identical_to_before"]
              and report["warm_start"]["cache_hit_field"]
              and report["warm_start"]["first_audio_byte_identical_to_cold"]
              and report["capabilities"]["props_repeat_byte_identical"]
              and "audio" in props_mods and "audio" in models_mods
              and cold_rc == 0 and warm_rc == 0)
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
