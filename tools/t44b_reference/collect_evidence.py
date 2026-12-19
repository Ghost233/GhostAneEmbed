#!/usr/bin/env python3
"""Collect reproducible T44b WeMM audio GGUF resource evidence from the real engine.

External acceptance tooling only (never imported by ghost-ane-embed). Drives
only public CLI/HTTP of the real native binary: cold + warm starts of
`-m language.gguf -mm audio.gguf`, /health, /props, /v1/models and
POST /v1/embeddings against the T41 official PyTorch FP32 audio reference
cases, path/data-URI equality, explicit resource/in-use rejections and recovery,
text-only fallback without -mm, --pack-only, source read-only audit, logs and
hashes into --out-dir/--prefix.*.
"""
from __future__ import annotations
import argparse, base64, datetime, hashlib, json, os, platform, re, signal, socket, subprocess, sys, tempfile, time, urllib.error, urllib.request, wave
from pathlib import Path
import numpy as np


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def file_state(p):
    st = os.stat(p)
    return {"path": str(p), "size": st.st_size, "mode": oct(st.st_mode & 0o777), "mtime_ns": st.st_mtime_ns,
            "sha256": sha256_file(p)}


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
    def __init__(self, args, cache_dir, home, log_path, port, mmproj):
        self.args = args; self.cache_dir = cache_dir; self.home = home; self.log_path = log_path
        self.port = port; self.mmproj = mmproj
        self.proc = None; self.offset = 0

    def start(self):
        os.makedirs(self.home, exist_ok=True)
        env = dict(os.environ); env.update(HOME=self.home, CFFIXED_USER_HOME=self.home, TMPDIR=self.home)
        env.pop("GHOSTANE_ANE_LIBRARY_PATH", None)
        self.out = open(str(self.log_path).replace(".log", ".stdout"), "wb")
        self.err = open(self.log_path, "wb")
        cmd = [self.args.binary, "-m", self.args.language_gguf]
        if self.mmproj:
            cmd += ["-mm", self.mmproj]
        cmd += ["--host", "127.0.0.1", "--port", str(self.port), "--cache-dir", self.cache_dir]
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


def start_ready(args, cache_dir, home_dir, log_path, mmproj, max_attempts=5, max_ready_seconds=420):
    attempts = []
    for attempt in range(1, max_attempts + 1):
        svc = Service(args, cache_dir, os.path.join(home_dir, f"home-{attempt}"), log_path, free_port(), mmproj)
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
        attempts.append({"attempt": attempt, "exit_code": rc, "ready_ms": ready_ms, "reason": log[-1200:]})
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
    if tower: out["audio_tower"] = parse_kv(tower); out["audio_tower_raw"] = tower
    vision = last(r"wemm vision tower: (.*)")
    if vision: out["vision_tower"] = parse_kv(vision); out["vision_tower_raw"] = vision
    okline = last(r"wemm audio ok: (.*)")
    if okline:
        out["last_audio_ok"] = parse_kv(okline); out["last_audio_ok_raw"] = okline
    reqline = last(r"wemm audio request ok: (.*)")
    if reqline:
        out["last_audio_request_ok"] = parse_kv(reqline); out["last_audio_request_ok_raw"] = reqline
    return out


def aggregate_weight_source(files):
    preimage = "GhostAneEmbed|weight-source-v1"
    for name, digest in sorted(files.items()):
        preimage += "|" + name + "=" + digest
    return hashlib.sha256(preimage.encode()).hexdigest()


def is_quantized_source(dtype):
    return any(token in (dtype or "") for token in ("q2_", "q3_", "q4_", "q5_", "q6_", "q8_", "iq"))


def check_capabilities(props_body, models_body, expected_audio_sha, language_name, language_sha,
                       expected_language_dtype="q6_k-gguf"):
    props = json.loads(props_body); models = json.loads(models_body)
    item = models["data"][0]
    mods = props.get("modalities", []); mods_m = item.get("modalities", [])
    towers = props.get("modality_towers", {})
    ar = props.get("audio_resource", {})
    checks = []
    def add(name, ok, expected, actual):
        checks.append({"name": name, "passed": bool(ok), "expected": expected, "actual": actual})
    add("modalities", mods == ["text", "audio"], ["text", "audio"], mods)
    add("models_modalities", mods_m == ["text", "audio"], ["text", "audio"], mods_m)
    add("no_vision_modalities", "image" not in mods and "video" not in mods, "no image/video claimed", mods)
    add("text_tower_loaded", towers.get("text") == {"available": True, "loaded": True, "state": "loaded"}, "text loaded",
        towers.get("text"))
    add("vision_tower_unavailable", towers.get("vision") == {"available": False, "loaded": False, "state": "unavailable"},
        "vision unavailable/false/unloaded", towers.get("vision"))
    add("audio_tower_loaded", towers.get("audio") == {"available": True, "loaded": True, "state": "loaded"}, "audio loaded",
        towers.get("audio"))
    add("audio_resource_present", ar.get("available") is True and ar.get("loaded") is True, "available/loaded true", ar)
    for key, exp in [
        ("format", "gguf"), ("architecture", "wemm_audio"), ("protocol", "wemm_embedding_whisper30_qformer_v1"),
        ("source_dtype", "f16-gguf"), ("file", "audio.gguf"), ("sha256", expected_audio_sha),
        ("source_config_sha256", "5964df503a1b487f9e9c184d2e7805da029578095295616f8d29de05de366c93"),
        ("weight_source", "read-only-f16-gguf-decoded-to-cpu-fp32"), ("profile", "cpu-fp32"),
        ("compute_units", "cpu"), ("whisper_layers", 12), ("qformer_layers", 2), ("weight_tensors", 244),
        ("weight_bytes_fp32", 431389696), ("resource_bytes", 216005024),
    ]:
        add("audio_resource." + key, ar.get(key) == exp, exp, ar.get(key))
    add("audio_resource.config_sha256_is_64hex", isinstance(ar.get("config_sha256"), str) and len(ar["config_sha256"]) == 64
        and all(c in "0123456789abcdef" for c in ar["config_sha256"]), "64 lowercase hex", ar.get("config_sha256"))
    wsf = props.get("weight_source_files", {})
    add("weight_source_files_contains_audio", wsf.get("audio.gguf") == expected_audio_sha, expected_audio_sha, wsf.get("audio.gguf"))
    add("weight_source_files_contains_language", wsf.get(language_name) == language_sha, language_sha, wsf.get(language_name))
    agg = aggregate_weight_source(wsf)
    add("weight_source_sha256_recomputed", props.get("weight_source_sha256") == agg, agg, props.get("weight_source_sha256"))
    add("models_mirror_audio_resource", item.get("audio_resource") == ar, ar, item.get("audio_resource"))
    add("source_dtype_text_pack", props.get("source_dtype") == expected_language_dtype,
        expected_language_dtype, props.get("source_dtype"))
    return props, models, checks


def write_derived_sparse(src, dest, replace_from, replace_to):
    # Read only the GGUF header region; rewrite it and keep a sparse full-size tail.
    with open(src, "rb") as f:
        head = bytearray(f.read(65536))
    count = head.count(replace_from)
    if count < 1:
        raise RuntimeError(f"cannot derive {dest.name}: header needle {replace_from!r} absent")
    idx = head.find(replace_from)
    head[idx:idx + len(replace_from)] = replace_to
    full_size = os.path.getsize(src)
    with open(dest, "wb") as f:
        f.write(head)
        f.truncate(full_size)
    return {"path": str(dest), "size": os.path.getsize(dest), "replaced_occurrences_in_header": count,
            "replaced_first_at": idx}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", required=True); ap.add_argument("--language-gguf", required=True)
    ap.add_argument("--audio-gguf", required=True); ap.add_argument("--reference-dir", required=True)
    ap.add_argument("--audio-dir", required=True); ap.add_argument("--work-dir", required=True)
    ap.add_argument("--out-dir", required=True); ap.add_argument("--prefix", default="t44b-wemm-gguf-audio")
    ap.add_argument("--samples", type=int, default=3); ap.add_argument("--long-samples", type=int, default=2)
    ap.add_argument("--cache-dir", default="")
    ap.add_argument("--max-ready-seconds", type=int, default=420)
    ap.add_argument("--skip-pack-only", action="store_true")
    ap.add_argument("--expected-language-source-dtype", default="q6_k-gguf")
    args = ap.parse_args()
    now = datetime.datetime.now(datetime.timezone.utc)
    stamp = now.strftime("%Y%m%dT%H%M%SZ")
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = Path(args.work_dir); work_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.cache_dir or str(work_dir / ("cache-" + stamp))
    if not args.cache_dir and os.path.exists(cache_dir):
        raise RuntimeError(f"cold cache directory already exists: {cache_dir}")
    home_dir = os.path.join(tempfile.gettempdir(), "ghostane-t44b-evidence-home-" + stamp); os.makedirs(home_dir, exist_ok=True)
    manifest = json.loads((Path(args.reference_dir) / "manifest.json").read_text())
    ref_vectors = {c["id"]: np.load(Path(args.reference_dir) / c["vector_file"]) for c in manifest["cases"]}
    language_name = Path(args.language_gguf).name
    audio_name = Path(args.audio_gguf).name
    before_state = {"language_gguf": file_state(args.language_gguf), "audio_gguf": file_state(args.audio_gguf)}
    language_sha = before_state["language_gguf"]["sha256"]; audio_sha = before_state["audio_gguf"]["sha256"]
    report = {
        "task": "GhostAneEmbed #59 [T44b] Omni GGUF audio resource", "tree": "tree-612fa460725aa93b",
        "issue_task": "issue-59", "collected_at_utc": now.isoformat(), "host": platform.platform(),
        "machine": platform.machine(), "python_external_only": platform.python_version(),
        "binary": str(Path(args.binary).resolve()), "binary_sha256": sha256_file(args.binary),
        "language_gguf": before_state["language_gguf"], "audio_gguf": before_state["audio_gguf"],
        "cache_dir": cache_dir, "reference_dir": args.reference_dir,
        "reference_manifest_sha256": sha256_file(Path(args.reference_dir) / "manifest.json"),
        "audio_dir": args.audio_dir, "samples_per_case": args.samples, "long_samples": args.long_samples,
        "source_read_only_before": before_state,
        "reference_summary": {
            "model_id": manifest["model_id"], "reference_dtype": manifest["reference_dtype"],
            "reference_device": manifest["reference_device"], "torch": manifest["torch"],
            "transformers": manifest["transformers"], "cases": len(manifest["cases"]),
            "audio_tower_param_dtypes": manifest["audio_tower_param_dtypes"],
            "audio_input": manifest["audio_input"], "source_files": manifest["source_files"],
            "audio_gguf_official": {
                "repo": "tencent/WeMM-Embedding-Omni-0.9B-GGUF", "file": "audio.gguf",
                "url": "https://huggingface.co/tencent/WeMM-Embedding-Omni-0.9B-GGUF/resolve/main/audio.gguf",
                "bytes": 216005024, "lfs_oid_sha256": "7fc0a6d5a8c1b11d533663dfa969526e0d77e8635e8245930310eb73124f54ab",
                "general_architecture": "wemm_audio", "protocol": "wemm_embedding_whisper30_qformer_v1",
                "tensor_count": 244, "tensor_type_counts": {"F16": 97, "F32": 147},
                "source_config_sha256": "5964df503a1b487f9e9c184d2e7805da029578095295616f8d29de05de366c93",
            },
            "audio": {c["id"]: {"audio": c["audio"], "sha256": c["audio_sha256"], "bytes": c["audio_bytes"],
                                 "samples": c["samples"], "duration_seconds": c["duration_seconds"]}
                      for c in manifest["cases"]},
        },
    }
    # ---- CLI resource rejections (must fail before ANE work / listener) ----
    scratch = work_dir / ("rejections-" + stamp); scratch.mkdir(parents=True, exist_ok=True)
    bad_magic = scratch / "not-gguf.bin"; bad_magic.write_bytes(b"not a gguf audio resource\n")
    trunc = scratch / "truncated-audio.gguf"
    with open(args.audio_gguf, "rb") as f, open(trunc, "wb") as o:
        o.write(f.read(1048576))
    derived = {}
    derived["wrong-arch"] = write_derived_sparse(args.audio_gguf, scratch / "wrong-arch.gguf", b"wemm_audio", b"clip_audio")
    derived["wrong-protocol"] = write_derived_sparse(
        args.audio_gguf, scratch / "wrong-protocol.gguf",
        b"wemm_embedding_whisper30_qformer_v1", b"wemm_embedding_whisper30_qformer_v2")
    derived["extra-tensor"] = write_derived_sparse(
        args.audio_gguf, scratch / "extra-tensor.gguf", b"a.audio_proj.bias", b"a.audio_proj.biax")
    cli_rejections = []
    def run_cli_reject(name, extra, needles):
        cmd = [args.binary, "-m", args.language_gguf] + extra + [
            "--host", "127.0.0.1", "--port", str(free_port()), "--cache-dir", str(scratch / "cache")]
        t0 = time.monotonic()
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=45)
            code = p.returncode; out = p.stdout + p.stderr; timeout = False
        except subprocess.TimeoutExpired as e:
            code = None; out = ((e.stdout or b"") + (e.stderr or b"")).decode("utf-8", "replace") if isinstance(e.stdout, bytes) else str(e); timeout = True
        elapsed = (time.monotonic() - t0) * 1000.0
        ok = code == 1 and not timeout and all(n in out for n in needles)
        cli_rejections.append({"name": name, "command": cmd, "expected": {"exit_code": 1, "stderr_contains": needles},
                               "actual": {"exit_code": code, "timeout": timeout, "elapsed_ms": elapsed,
                                          "output_tail": out[-1200:]}, "passed": ok})
    run_cli_reject("missing-audio-path", ["-mm", str(scratch / "missing-audio.gguf")],
                   ["WeMM audio GGUF resource rejected", "cannot open model file"])
    run_cli_reject("language-pack-as-audio-resource", ["-mm", args.language_gguf],
                   ["unsupported WeMM audio GGUF architecture", "general.architecture='qwen35'", "expected 'wemm_audio'"])
    run_cli_reject("wrong-architecture-audio", ["-mm", derived["wrong-arch"]["path"]],
                   ["unsupported WeMM audio GGUF architecture", "general.architecture='clip_audio'"])
    run_cli_reject("wrong-protocol-audio", ["-mm", derived["wrong-protocol"]["path"]],
                   ["unsupported WeMM audio GGUF protocol", "wemm_embedding_whisper30_qformer_v2"])
    run_cli_reject("extra-tensor-audio", ["-mm", derived["extra-tensor"]["path"]],
                   ["unexpected tensor 'a.audio_proj.biax'"])
    run_cli_reject("truncated-audio", ["-mm", str(trunc)],
                   ["WeMM audio GGUF resource rejected", "exceeds file size"])
    run_cli_reject("non-gguf-magic", ["-mm", str(bad_magic)], ["WeMM audio GGUF resource rejected", "bad magic"])
    report["cli_resource_rejections"] = cli_rejections
    report["derived_rejection_inputs"] = derived
    # ---- cold run: brand-new cache directory ----
    responses = {"cold": {"cases": {}}, "warm": {}}
    log_cold = out_dir / (args.prefix + ".service-cold.log")
    svc, cold_info = start_ready(args, cache_dir, home_dir, str(log_cold), args.audio_gguf,
                                 max_ready_seconds=args.max_ready_seconds)
    report["cold_start"] = cold_info; report["cold_start"]["command"] = svc.command
    cold_log = log_cold.read_text(errors="replace"); report["cold_start"]["log_fields"] = extract_log_fields(cold_log)
    props = svc.request("GET", "/props"); props_again = svc.request("GET", "/props"); models = svc.request("GET", "/v1/models")
    props_obj, models_obj, capability_checks = check_capabilities(
        props["body"], models["body"], audio_sha, language_name, language_sha,
        args.expected_language_source_dtype)
    final_cosine_threshold = 0.995 if is_quantized_source(props_obj.get("source_dtype", "")) else 0.999
    report["capabilities"] = {
        "props_status": props["status"], "models_status": models["status"], "props": props_obj, "models": models_obj,
        "props_repeat_byte_identical": props["body"] == props_again["body"], "checks": capability_checks,
        "all_passed": props["status"] == 200 and models["status"] == 200 and
                      props["body"] == props_again["body"] and all(c["passed"] for c in capability_checks),
    }
    text_before = svc.request("POST", "/v1/embeddings", {"input": "hello"})
    report["text_only_before_audio"] = {"status": text_before["status"],
                                        "sha256": hashlib.sha256(text_before["body"].encode()).hexdigest()}
    first_case_body = None
    for case in manifest["cases"]:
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
            "cosine_threshold": final_cosine_threshold,
            "passed": bool(np.isfinite(v).all() and len(v) == 1024 and cos >= final_cosine_threshold and
                           abs(np.linalg.norm(v) - 1.0) <= 0.005 and
                           d["usage"]["prompt_tokens"] == case["token_count"]),
            "usage": d["usage"], "expected_token_count": case["token_count"],
            "expected_audio_chunks": case["audio_chunks"], "expected_audio_tokens": case["audio_tokens"],
            "expected_audio_groups": case["audio_group_tokens"],
            "expected_audio_timestamps": case["audio_group_timestamps"],
            "wall_ms": local["wall_ms"], "server_log": logs,
        }
        tower = logs.get("audio_tower") or {}
        okline = logs.get("last_audio_ok") or {}
        metrics["audio_resource_log_fields"] = {
            "format": tower.get("format"), "source_dtype": tower.get("source_dtype"),
            "weight_source": tower.get("weight_source"), "resource": tower.get("resource"),
            "resource_bytes": tower.get("resource_bytes"), "weight_tensors": tower.get("weight_tensors"),
            "weight_bytes_fp32": tower.get("weight_bytes_fp32"),
            "modalities": tower.get("modalities"),
            "audio_format": okline.get("audio_format"), "audio_source_dtype": okline.get("audio_source_dtype"),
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
    # ---- protocol rejections / absence-of-vision / recovery ----
    corrupt_path = work_dir / "corrupt_audio.wav"; corrupt_path.write_bytes(b"not a valid audio file")
    long_path = work_dir / "too_long_361s.wav"; make_silent_wav(long_path, 361)
    one_audio = str((Path(args.audio_dir) / "tone440_0.8s.wav").resolve())
    one_image = str((Path(args.audio_dir).parent / "wemm_vision_reference" / "images" / "square_gradient_96x96.png").resolve())
    rejections = []
    def reject(name, req, status, needles):
        r = svc.request("POST", "/v1/embeddings", req); body = r["body"]
        ok = r["status"] == status and all(n in body for n in needles)
        rejections.append({"name": name, "request": req,
                           "expected": {"http_status": status, "body_contains": needles},
                           "actual": {"http_status": r["status"], "body": body}, "passed": ok})
    reject("remote-http", {"input": {"audio": "http://example.com/a.wav"}}, 400, ["remote", "never downloads"])
    reject("remote-https", {"input": {"audio": "https://example.com/a.wav"}}, 400, ["remote", "never downloads"])
    reject("missing-local-file", {"input": {"audio": "/definitely/missing/t44b-audio.wav"}}, 400, ["not found"])
    reject("corrupt-local-file", {"input": {"audio": str(corrupt_path)}}, 400, ["audio input rejected"])
    reject("corrupt-data-uri", {"input": {"audio": "data:audio/wav;base64,bm90IGFuIGF1ZGlv"}}, 400, ["audio input rejected"])
    reject("unsupported-uri-scheme", {"input": {"audio": "file:///tmp/t44b.wav"}}, 400, ["scheme"])
    reject("multiple-audio", {"input": {"audio": [one_audio, one_audio]}}, 400, ["multiple audio"])
    reject("too-long-over-360s", {"input": {"audio": str(long_path)}}, 400, ["360"])
    reject("image-not-claimed-without-vision", {"input": {"image": one_image}}, 501,
           ["image input is not available", "vision"])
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
    warm_svc, warm_info = start_ready(args, cache_dir, home_dir, str(log_warm), args.audio_gguf,
                                      max_attempts=3, max_ready_seconds=args.max_ready_seconds)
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
    # ---- text-only fallback: same language pack without -mm ----
    log_text = out_dir / (args.prefix + ".service-textonly.log")
    text_svc, text_info = start_ready(args, cache_dir, home_dir, str(log_text), "",
                                      max_attempts=3, max_ready_seconds=args.max_ready_seconds)
    report["textonly_without_mmproj"] = {"start": text_info, "command": text_svc.command}
    t_props = text_svc.request("GET", "/props"); t_models = text_svc.request("GET", "/v1/models")
    t_props_obj = json.loads(t_props["body"]); t_models_obj = json.loads(t_models["body"])
    t_towers = t_props_obj.get("modality_towers", {})
    t_text = text_svc.request("POST", "/v1/embeddings", {"input": "hello"})
    t_audio = text_svc.request("POST", "/v1/embeddings", {"input": {"audio": one_audio}})
    def embedding_metrics(body):
        try:
            d = json.loads(body); v = np.asarray(d["data"][0]["embedding"], dtype=np.float64)
            return {"ok": len(v) == 1024 and bool(np.isfinite(v).all()), "values": v,
                    "tokens": d.get("usage", {}).get("prompt_tokens"), "dims": len(v)}
        except Exception:
            return {"ok": False, "values": np.asarray([], dtype=np.float64), "tokens": None, "dims": 0}
    tb = embedding_metrics(text_before["body"]); tf = embedding_metrics(t_text["body"])
    text_fallback_cos = (float(np.dot(tb["values"], tf["values"]) /
                               (np.linalg.norm(tb["values"]) * np.linalg.norm(tf["values"])))
                         if tb["ok"] and tf["ok"] else -2.0)
    text_fallback_ok = (t_text["status"] == 200 and tb["ok"] and tf["ok"] and
                        tb["tokens"] == tf["tokens"] and text_fallback_cos >= 0.9999)
    t_checks = [
        {"name": "textonly_modalities", "passed": t_props_obj.get("modalities") == ["text"], "expected": ["text"],
         "actual": t_props_obj.get("modalities")},
        {"name": "textonly_models_modalities", "passed": t_models_obj["data"][0].get("modalities") == ["text"],
         "expected": ["text"], "actual": t_models_obj["data"][0].get("modalities")},
        {"name": "textonly_vision_unavailable",
         "passed": t_towers.get("vision") == {"available": False, "loaded": False, "state": "unavailable"},
         "expected": "vision unavailable", "actual": t_towers.get("vision")},
        {"name": "textonly_audio_unavailable",
         "passed": t_towers.get("audio") == {"available": False, "loaded": False, "state": "unavailable"},
         "expected": "audio unavailable", "actual": t_towers.get("audio")},
        {"name": "textonly_no_audio_resource", "passed": "audio_resource" not in t_props_obj, "expected": "absent",
         "actual": t_props_obj.get("audio_resource")},
        {"name": "textonly_text_embedding_200", "passed": text_fallback_ok,
         "expected": "HTTP 200, same usage tokens, 1024 finite values, cosine>=0.9999 vs cold text response",
         "actual": {"status": t_text["status"], "dims": tf["dims"], "tokens": tf["tokens"],
                    "cold_tokens": tb["tokens"], "cosine_vs_cold": text_fallback_cos,
                    "byte_identical": t_text["body"] == text_before["body"],
                    "sha256": hashlib.sha256(t_text["body"].encode()).hexdigest()}},
        {"name": "textonly_audio_request_501",
         "passed": t_audio["status"] == 501 and "audio input is not available" in t_audio["body"] and
                   "-mm/--mmproj" in t_audio["body"],
         "expected": {"status": 501, "body_contains": ["audio input is not available", "-mm/--mmproj"]},
         "actual": {"status": t_audio["status"], "body": t_audio["body"]}},
    ]
    text_rc = text_svc.stop()
    report["textonly_without_mmproj"].update({
        "props": t_props_obj, "models": t_models_obj, "checks": t_checks,
        "all_passed": t_props["status"] == 200 and t_models["status"] == 200 and all(c["passed"] for c in t_checks),
        "exit_code": text_rc, "log_fields": extract_log_fields(log_text.read_text(errors="replace")),
    })
    # ---- --pack-only positive with the audio resource (hot cache dir) ----
    if not args.skip_pack_only:
        po_log = out_dir / (args.prefix + ".pack-only.log")
        cmd = [args.binary, "--pack-only", "-m", args.language_gguf, "-mm", args.audio_gguf, "--cache-dir", cache_dir]
        t0 = time.monotonic()
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
            code = p.returncode; stdout = p.stdout; stderr = p.stderr; timeout = False
        except subprocess.TimeoutExpired as e:
            code = None; stdout = ""; stderr = str(e); timeout = True
        po_log.write_text(stderr, encoding="utf-8")
        po_report = None
        try:
            po_report = json.loads(stdout)
        except Exception:
            po_report = None
        po_ok = (code == 0 and not timeout and po_report is not None and po_report.get("status") == "ok" and
                 po_report.get("modalities") == ["text", "audio"] and po_report.get("prepared_towers") == ["text", "audio"] and
                 po_report.get("audio_resource", {}).get("architecture") == "wemm_audio" and
                 po_report.get("audio_resource", {}).get("sha256") == audio_sha and
                 po_report.get("audio_resource", {}).get("source_dtype") == "f16-gguf")
        report["pack_only"] = {"command": cmd, "exit_code": code, "timeout": timeout,
                               "elapsed_ms": (time.monotonic() - t0) * 1000.0,
                               "report": po_report, "log_tail": stderr[-2000:], "passed": bool(po_ok)}
    # ---- source read-only audit after every run ----
    after_state = {"language_gguf": file_state(args.language_gguf), "audio_gguf": file_state(args.audio_gguf)}
    report["source_read_only_after"] = after_state
    report["source_unchanged"] = all(before_state[k] == after_state[k] for k in before_state)
    out_json = out_dir / (args.prefix + ".json"); out_resp = out_dir / (args.prefix + ".responses.json")
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    out_resp.write_text(json.dumps(responses, indent=2, ensure_ascii=False) + "\n")
    summary = {
        "capabilities_all_passed": report["capabilities"]["all_passed"],
        "cases": [(c["id"], c["metrics"]["cosine_vs_official"], c["metrics"]["path_and_data_uri_byte_identical"], c["metrics"]["passed"])
                  for c in report.get("cases", [])],
        "rejections_passed": all(r["passed"] for r in rejections),
        "cli_resource_rejections_passed": all(r["passed"] for r in cli_rejections),
        "recovery": report["recovery"], "textonly_all_passed": report["textonly_without_mmproj"]["all_passed"],
        "pack_only_passed": report.get("pack_only", {}).get("passed"),
        "cold_ready_ms": cold_info["ready_ms"], "cold_exit_code": cold_rc,
        "warm_ready_ms": warm_info["ready_ms"], "warm_cache_hit": report["warm_start"]["cache_hit_field"],
        "warm_byte_identical": report["warm_start"]["first_audio_byte_identical_to_cold"],
        "textonly_exit_code": text_rc, "source_unchanged": report["source_unchanged"],
        "props_modalities": props_obj.get("modalities", []),
    }
    print(json.dumps(summary, indent=2))
    all_ok = (report["capabilities"]["all_passed"] and all(c["metrics"]["passed"] for c in report.get("cases", []))
              and all(r["passed"] for r in rejections) and all(r["passed"] for r in cli_rejections)
              and report["recovery"]["status"] == 200 and report["recovery"]["byte_identical_to_first_cold_audio_response"]
              and report["text_only_before_audio"]["status"] == 200
              and report["text_only_after_audio"]["byte_identical_to_before"]
              and report["warm_start"]["cache_hit_field"] and report["warm_start"]["first_audio_byte_identical_to_cold"]
              and report["textonly_without_mmproj"]["all_passed"]
              and report.get("pack_only", {}).get("passed", True)
              and report["source_unchanged"] and cold_rc == 0 and warm_rc == 0 and text_rc == 0)
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
