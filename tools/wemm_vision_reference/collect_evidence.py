#!/usr/bin/env python3
"""Collect reproducible T40 WeMM 0.9B vision evidence from the real native engine.

External acceptance tooling only (never imported by ghost-ane-embed). Starts the
real native binary through its public CLI, drives only HTTP /health, /props,
/v1/models and POST /v1/embeddings, records cold+warm cache startups, official
reference comparisons, path/data-URI equality, explicit 400 rejections with
recovery, latency samples, logs and hashes into --out-dir/--prefix.*.
"""
from __future__ import annotations
import argparse, base64, datetime, hashlib, json, os, platform, re, signal, socket, statistics, subprocess, sys, tempfile, time, urllib.error, urllib.request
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
    def request(self, method, path, body=None, timeout=300):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", data=data, method=method, headers={"Content-Type": "application/json"} if data is not None else {})
        t0 = time.monotonic()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                raw = r.read(); status = r.status
        except urllib.error.HTTPError as e:
            raw = e.read(); status = e.code
        except Exception as e:
            return {"status": 0, "body": "", "error": repr(e), "wall_ms": (time.monotonic()-t0)*1000}
        return {"status": status, "body": raw.decode("utf-8"), "wall_ms": (time.monotonic()-t0)*1000}
    def new_log_text(self):
        text, self.offset = read_tail(self.log_path, self.offset); return text
    def stop(self):
        if self.proc is None: return None
        if self.proc.poll() is None:
            self.proc.send_signal(signal.SIGTERM)
            try: self.proc.wait(timeout=20)
            except subprocess.TimeoutExpired: self.proc.kill(); self.proc.wait()
        self.out.close(); self.err.close()
        return self.proc.returncode

def start_ready(args, cache_dir, home_dir, log_path, max_attempts=5):
    attempts = []
    for attempt in range(1, max_attempts+1):
        svc = Service(args, cache_dir, os.path.join(home_dir, f"home-{attempt}"), log_path, free_port())
        svc.start(); loading_samples = 0; ready = False; first_loading = None; loading_reject = None
        while time.monotonic() - svc.t0 < 240:
            if svc.proc.poll() is not None: break
            r = svc.request("GET", "/health", timeout=5)
            if r["status"] == 503:
                loading_samples += 1
                if first_loading is None:
                    first_loading = {"http_status": r["status"], "body": r["body"]}
                    loading_reject = svc.request("POST", "/v1/embeddings", {"input": "hello"})
            elif r["status"] == 200:
                ready = True; break
            time.sleep(0.025)
        ready_ms = (time.monotonic() - svc.t0) * 1000.0
        if ready:
            return svc, {"attempt": attempt, "ready_ms": ready_ms, "loading_samples": loading_samples, "first_loading": first_loading, "loading_embed_reject": loading_reject}
        rc = svc.stop(); log = Path(log_path).read_text(errors="replace")
        attempts.append({"attempt": attempt, "exit_code": rc, "reason": log[-500:]})
        if "no ANE resources" not in log: break
        time.sleep(3)
    raise RuntimeError(f"service failed to become ready: {attempts}")

def resolve_input(inp, images_dir, data_uri=False):
    def one(value):
        if isinstance(value, dict):
            out = {}
            for k, v in value.items():
                if k == "image" and isinstance(v, str):
                    if v.startswith(("data:", "http://", "https://")): out[k] = v
                    elif data_uri:
                        raw = (Path(images_dir) / v).read_bytes()
                        mime = "image/png" if v.endswith(".png") else "image/webp" if v.endswith(".webp") else "image/jpeg"
                        out[k] = "data:" + mime + ";base64," + base64.b64encode(raw).decode("ascii")
                    else: out[k] = str((Path(images_dir) / v).resolve())
                else: out[k] = one(v)
            return out
        if isinstance(value, list): return [one(x) for x in value]
        return value
    return one(inp)

def extract_log_fields(text):
    out = {}
    m = re.findall(r"wemm ANE trunk prepared: (.*)", text)
    if m: out["ane_trunk_prepared"] = m[-1]
    m = re.findall(r"wemm vision tower: (.*)", text)
    if m: out["vision_tower"] = m[-1]
    m = re.findall(r"wemm vision ok: (.*)", text)
    if m: out["last_vision_ok"] = m[-1]
    m = re.findall(r"wemm multimodal request ok: (.*)", text)
    if m: out["last_multimodal_ok"] = m[-1]
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", required=True); ap.add_argument("--model-dir", required=True)
    ap.add_argument("--reference-dir", required=True); ap.add_argument("--images-dir", required=True)
    ap.add_argument("--work-dir", required=True); ap.add_argument("--out-dir", required=True)
    ap.add_argument("--prefix", default="t40-wemm-vision"); ap.add_argument("--samples", type=int, default=11)
    ap.add_argument("--cache-dir", default="")
    args = ap.parse_args()
    now = datetime.datetime.now(datetime.timezone.utc)
    stamp = now.strftime("%Y%m%dT%H%M%SZ")
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = Path(args.work_dir); work_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.cache_dir or str(work_dir / ("cache-" + stamp))
    home_dir = os.path.join(tempfile.gettempdir(), "ghostane-t40-evidence-home-" + stamp); os.makedirs(home_dir, exist_ok=True)
    manifest = json.loads((Path(args.reference_dir) / "manifest.json").read_text())
    ref_vectors = {c["id"]: np.load(Path(args.reference_dir) / c["vector_file"]) for c in manifest["cases"]}
    report = {
        "task": "GhostAneEmbed #53 [T40] Omni 0.9B vision", "tree": "tree-612fa460725aa93b", "issue_task": "issue-53",
        "collected_at_utc": now.isoformat(), "host": platform.platform(), "machine": platform.machine(),
        "python_external_only": platform.python_version(), "binary": str(Path(args.binary).resolve()),
        "binary_sha256": sha256_file(args.binary), "model_dir": args.model_dir, "cache_dir": cache_dir,
        "reference_dir": args.reference_dir, "reference_manifest_sha256": sha256_file(Path(args.reference_dir) / "manifest.json"),
        "images_dir": args.images_dir, "samples_per_case": args.samples,
        "reference_summary": {"model_id": manifest["model_id"], "reference_dtype": manifest["reference_dtype"], "reference_device": manifest["reference_device"], "torch": manifest["torch"], "transformers": manifest["transformers"], "cases": len(manifest["cases"]), "source_files": manifest["source_files"], "images": {c["id"]: {"image": c["image"], "sha256": c["image_sha256"], "bytes": c["image_bytes"]} for c in manifest["cases"]}},
    }
    responses = {"cold": {"cases": {}}, "warm": {}}
    # ---- cold run ----
    log_cold = out_dir / (args.prefix + ".service-cold.log")
    svc, cold_info = start_ready(args, cache_dir, home_dir, str(log_cold))
    report["cold_start"] = cold_info; report["cold_start"]["command"] = svc.command
    cold_log = log_cold.read_text(errors="replace"); report["cold_start"]["log_fields"] = extract_log_fields(cold_log)
    props = svc.request("GET", "/props"); props_again = svc.request("GET", "/props"); models = svc.request("GET", "/v1/models")
    report["capabilities"] = {"props_status": props["status"], "props": json.loads(props["body"]), "props_repeat_byte_identical": props["body"] == props_again["body"], "models_status": models["status"], "models": json.loads(models["body"])}
    text_before = svc.request("POST", "/v1/embeddings", {"input": "hello"})
    report["text_only_before_images"] = {"status": text_before["status"], "sha256": hashlib.sha256(text_before["body"].encode()).hexdigest()}
    first_case_body = None
    for i, case in enumerate(manifest["cases"]):
        cid = case["id"]
        local_req = {"input": resolve_input(case["http_input"], args.images_dir, False)}
        local = svc.request("POST", "/v1/embeddings", local_req)
        logs = extract_log_fields(svc.new_log_text())
        if local["status"] != 200: raise RuntimeError(f"{cid} local failed {local['status']} {local['body'][:300]}")
        d = json.loads(local["body"]); v = np.asarray(d["data"][0]["embedding"], dtype=np.float64); ref = ref_vectors[cid]["final"].astype(np.float64)
        cos = float(np.dot(v, ref) / (np.linalg.norm(v) * np.linalg.norm(ref)))
        metrics = {"status": local["status"], "dimensions": len(v), "finite": bool(np.isfinite(v).all()), "l2_norm": float(np.linalg.norm(v)), "l2_norm_error": float(abs(np.linalg.norm(v)-1.0)), "cosine_vs_official": cos, "max_abs_vs_official": float(np.max(np.abs(v-ref))), "cosine_threshold": 0.999, "passed": bool(np.isfinite(v).all() and len(v)==1024 and cos>=0.999 and abs(np.linalg.norm(v)-1.0)<=0.005 and d["usage"]["prompt_tokens"]==case["token_count"]), "usage": d["usage"], "expected_token_count": case["token_count"], "wall_ms": local["wall_ms"], "server_log": logs}
        if first_case_body is None: first_case_body = local["body"]
        other_req = {"input": resolve_input(case["http_input"], args.images_dir, True)}
        other = svc.request("POST", "/v1/embeddings", other_req)
        metrics["data_uri_status"] = other["status"]; metrics["path_and_data_uri_byte_identical"] = other["body"] == local["body"]; metrics["data_uri_wall_ms"] = other["wall_ms"]
        metrics["passed"] = bool(metrics["passed"] and metrics["path_and_data_uri_byte_identical"] and other["status"] == 200)
        responses["cold"]["cases"][cid] = {"local_request": local_req, "local_response": local["body"], "data_uri_request": other_req, "data_uri_response": other["body"]}
        # latency samples for path requests (warmup already done by primary request)
        wall = []
        for _ in range(args.samples):
            r = svc.request("POST", "/v1/embeddings", local_req)
            if r["status"] != 200 or r["body"] != local["body"]: raise RuntimeError(f"{cid} latency sample response mismatch")
            wall.append(r["wall_ms"])
        arr = np.asarray(wall, dtype=np.float64)
        metrics["latency_ms"] = {"samples": len(wall), "min": float(arr.min()), "p50": float(np.percentile(arr,50)), "p95": float(np.percentile(arr,95)), "p99": float(np.percentile(arr,99)), "mean": float(arr.mean()), "max": float(arr.max()), "single_stream_effective_rps": float(1.0/(arr.mean()/1000.0))}
        rv = re.search(r"original=(\d+)x(\d+) resized=(\d+)x(\d+) grid=(\d+)x(\d+) patches=(\d+) merged_tokens=(\d+)", logs.get("last_vision_ok", ""))
        resized_entry = None if rv is None else {"original": [int(rv.group(1)), int(rv.group(2))], "resized": [int(rv.group(3)), int(rv.group(4))], "grid": [int(rv.group(5)), int(rv.group(6))], "patches": int(rv.group(7)), "merged_tokens": int(rv.group(8))}
        report.setdefault("cases", []).append({"id": cid, "mode": case["mode"], "image": case["image"], "resized": resized_entry, "grid": case["image_grid_thw"], "expected_image_tokens": case["image_tokens"], "expected_tokens": case["token_count"], "canonical_text": case["canonical_text"], "metrics": metrics})
    # ---- rejections ----
    corrupt_path = work_dir / "corrupt_image.png"; corrupt_path.write_bytes(b"not a valid image file")
    rejections = []
    def reject(name, req, needles):
        r = svc.request("POST", "/v1/embeddings", req); body = r["body"]
        ok = r["status"] == 400 and all(n in body for n in needles)
        rejections.append({"name": name, "request": req, "expected": {"http_status": 400, "body_contains": needles}, "actual": {"http_status": r["status"], "body": body}, "passed": ok})
    reject("remote-http", {"input": {"image": "http://example.com/cat.png"}}, ["remote", "never downloads"])
    reject("remote-https", {"input": {"image": "https://example.com/cat.png"}}, ["remote", "never downloads"])
    reject("missing-local-file", {"input": {"image": "/definitely/missing/t40-image.png"}}, ["not found"])
    reject("corrupt-local-file", {"input": {"image": str(corrupt_path)}}, ["image input rejected", "could not decode"])
    reject("corrupt-data-uri", {"input": {"image": "data:image/png;base64,bm90IGFuIGltYWdl"}}, ["image input rejected", "could not decode"])
    reject("unsupported-uri-scheme", {"input": {"image": "file:///tmp/t40.png"}}, ["scheme"])
    reject("multiple-images", {"input": {"image": [str(Path(args.images_dir)/manifest["cases"][0]["image"]), str(Path(args.images_dir)/manifest["cases"][0]["image"])]}}, ["multiple images"])
    reject("audio-unsupported", {"input": {"audio": "/tmp/a.wav"}}, ["audio"])
    report["rejections"] = rejections
    rec = svc.request("POST", "/v1/embeddings", {"input": resolve_input(manifest["cases"][0]["http_input"], args.images_dir, False)})
    report["recovery"] = {"status": rec["status"], "byte_identical_to_first_cold_image_response": rec["body"] == first_case_body}
    text_after = svc.request("POST", "/v1/embeddings", {"input": "hello"})
    report["text_only_after_images"] = {"status": text_after["status"], "byte_identical_to_before": text_after["body"] == text_before["body"]}
    cold_rc = svc.stop(); report["cold_start"]["exit_code"] = cold_rc
    report["cold_start"]["log_fields_after_requests"] = extract_log_fields(log_cold.read_text(errors="replace"))
    # ---- warm hit run ----
    log_warm = out_dir / (args.prefix + ".service-warm.log")
    warm_svc, warm_info = start_ready(args, cache_dir, home_dir, str(log_warm), max_attempts=3)
    report["warm_start"] = warm_info; report["warm_start"]["command"] = warm_svc.command
    warm_log = log_warm.read_text(errors="replace"); report["warm_start"]["log_fields"] = extract_log_fields(warm_log)
    wreq = {"input": resolve_input(manifest["cases"][0]["http_input"], args.images_dir, False)}
    wr = warm_svc.request("POST", "/v1/embeddings", wreq)
    report["warm_start"]["first_image_status"] = wr["status"]; report["warm_start"]["first_image_wall_ms"] = wr["wall_ms"]
    report["warm_start"]["first_image_byte_identical_to_cold"] = wr["body"] == first_case_body
    report["warm_start"]["cache_hit_field"] = ("cache_hit=true" in warm_log)
    warm_svc.stop()
    responses["warm"] = {"first_request": wreq, "first_response": wr["body"]}
    out_json = out_dir / (args.prefix + ".json"); out_resp = out_dir / (args.prefix + ".responses.json")
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    out_resp.write_text(json.dumps(responses, indent=2, ensure_ascii=False) + "\n")
    summary = {"cases": [(c["id"], c["metrics"]["cosine_vs_official"], c["metrics"]["path_and_data_uri_byte_identical"], c["metrics"]["passed"]) for c in report["cases"]], "rejections_passed": all(r["passed"] for r in rejections), "recovery": report["recovery"], "cold_ready_ms": cold_info["ready_ms"], "warm_ready_ms": warm_info["ready_ms"], "warm_cache_hit": report["warm_start"]["cache_hit_field"], "warm_byte_identical": report["warm_start"]["first_image_byte_identical_to_cold"]}
    print(json.dumps(summary, indent=2))
    all_ok = all(c["metrics"]["passed"] for c in report["cases"]) and all(r["passed"] for r in rejections) and report["recovery"]["status"] == 200 and report["recovery"]["byte_identical_to_first_cold_image_response"] and report["text_only_after_images"]["byte_identical_to_before"] and report["warm_start"]["cache_hit_field"] and report["warm_start"]["first_image_byte_identical_to_cold"] and report["capabilities"]["props_repeat_byte_identical"]
    sys.exit(0 if all_ok else 1)

if __name__ == "__main__": main()
