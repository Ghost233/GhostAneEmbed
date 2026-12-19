#!/usr/bin/env python3
"""End-to-end T48 Omni 9B text-backbone acceptance runner (external to engine).

Drives real ghost-ane-embed CLI/HTTP processes using isolated HOME/TMPDIR/cache,
kills spawned processes strictly by exact PID, captures ioreg + ane_trace hardware
evidence, and compares embeddings independently in float64 against official PyTorch
CPU BF16 references.

Aligned with current main (ccd9ccf):
- Shared 116-program WeMM ANE layout: 32 layers x 4 projections = 128; tail 12
  layers' mlp_down (layers 20..31) run on CPU Accelerate FP32 while 116 stay on ANE.
- Config-driven media tower probes: current main probes Omni geometry from config;
  media requests are only sent when the corresponding probe reports unavailable
  (expecting honest HTTP 501). When probes report lazy available towers, T48 records
  the probe status and defers media validation to T52c (#70). Text serving is gated
  on text tower + identity + vector accuracy.
"""
from __future__ import annotations

import argparse
import hashlib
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


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def http_req(url: str, payload: dict | None = None, timeout: float = 600.0) -> tuple[int, dict | str]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            try:
                return resp.status, json.loads(raw)
            except Exception:
                return resp.status, raw
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            return e.code, json.loads(raw)
        except Exception:
            return e.code, raw


def cosine(a, b) -> float:
    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    return float(np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y)))


def snapshot_dir(root: Path) -> list[dict]:
    entries = []
    for p in sorted(root.iterdir()):
        if p.is_file():
            st = p.stat()
            entries.append({"name": p.name, "bytes": int(st.st_size), "mtime_ns": int(st.st_mtime_ns)})
    return entries


def make_env(home_dir: Path, tmp_dir: Path) -> dict[str, str]:
    home_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["HOME"] = str(home_dir)
    env["CFFIXED_USER_HOME"] = str(home_dir)
    env["TMPDIR"] = str(tmp_dir)
    return env


def start_server(exe: str, model_dir: str, cache_dir: str, port: int, log_path: Path, env: dict[str, str], extra: list[str] | None = None) -> subprocess.Popen:
    cmd = [exe, "-m", model_dir, "--cache-dir", cache_dir, "--host", "127.0.0.1", "--port", str(port)]
    if extra:
        cmd.extend(extra)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    f = log_path.open("wb")
    return subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)


def wait_ready(port: int, proc: subprocess.Popen, timeout_s: float = 1200.0) -> tuple[bool, list[dict]]:
    url = f"http://127.0.0.1:{port}/health"
    deadline = time.monotonic() + timeout_s
    loading_samples = []
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return False, loading_samples
        try:
            code, body = http_req(url, timeout=5.0)
            if code == 200:
                return True, loading_samples
            if len(loading_samples) < 5:
                loading_samples.append({"http": code, "body": body})
        except Exception:
            pass
        time.sleep(0.5)
    return False, loading_samples


def stop_exact(proc: subprocess.Popen, timeout_s: float = 20.0) -> int | None:
    if proc.poll() is not None:
        return proc.returncode
    pid = proc.pid
    os.kill(pid, signal.SIGTERM)
    try:
        proc.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        os.kill(pid, signal.SIGKILL)
        proc.wait(timeout=5.0)
    return proc.returncode


def parse_ane_layout(cold_text: str) -> dict:
    prepared_line = next((ln for ln in cold_text.splitlines() if "wemm ANE trunk prepared:" in ln), "")
    kernels_line = next((ln for ln in cold_text.splitlines() if "wemm ANE kernels:" in ln), "")
    prep_match = re.search(
        r"layers=(\d+) \(gdn=(\d+) full_attention=(\d+)\) kernels=(\d+) profile=(\S+)", prepared_line
    )
    prep_fields = dict(re.findall(r"(\w+)=([^\s]+)", prepared_line))
    kernels_fields = dict(re.findall(r"(\w+)=([^\s]+)", kernels_line))
    kernel_entries = [ln for ln in cold_text.splitlines() if re.search(r"wemm kernel \d+/\d+", ln)]
    tags = []
    for ln in kernel_entries:
        m = re.search(r"wemm kernel \d+/\d+\s+(\S+)", ln)
        if m:
            tags.append(m.group(1))
    expected_tail_absent = [f"layer{li:02d}.mlp_down" for li in range(20, 32)]
    return {
        "prepared_line": prepared_line,
        "kernels_line": kernels_line,
        "prepared_layers": int(prep_match.group(1)) if prep_match else None,
        "prepared_gdn_layers": int(prep_match.group(2)) if prep_match else None,
        "prepared_full_attention_layers": int(prep_match.group(3)) if prep_match else None,
        "prepared_kernels": int(prep_match.group(4)) if prep_match else None,
        "prepared_profile": prep_match.group(5) if prep_match else None,
        "prepared_ane_models": int(prep_fields.get("ane_models", "-1")) if prep_fields.get("ane_models", "").isdigit() else None,
        "prepared_bucket": int(prep_fields.get("bucket", "-1")) if prep_fields.get("bucket", "").isdigit() else None,
        "prepared_output_dim": int(prep_fields.get("output_dim", "-1")) if prep_fields.get("output_dim", "").isdigit() else None,
        "kernels_fields": kernels_fields,
        "kernel_log_entries": len(kernel_entries),
        "has_layer19_mlp_down": "layer19.mlp_down" in tags,
        "has_layer20_gate_up": "layer20.mlp_gate_up" in tags,
        "tail_mlp_down_absent": all(tag not in tags for tag in expected_tail_absent),
        "cpu_mlp_down_layers": int(kernels_fields.get("cpu_mlp_down_layers", "-1")) if kernels_fields.get("cpu_mlp_down_layers", "").isdigit() else None,
        "trunk_ane": kernels_fields.get("trunk_ane"),
        "kernels_ane_models": int(kernels_fields.get("ane_models", "-1")) if kernels_fields.get("ane_models", "").isdigit() else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", required=True)
    parser.add_argument("--ane-trace", required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--reference-dir", required=True)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--evidence-dir", required=True)
    parser.add_argument("--home-dir", default="/tmp/ghostane-t48-home")
    parser.add_argument("--tmp-dir", default="/Volumes/外挂/cache/ghostane-t48-cache/tmp")
    parser.add_argument("--prefix", default="t48-omni-9b-text")
    parser.add_argument("--expected-model-name", default="wemm-embedding-omni-9b")
    parser.add_argument("--expected-function", default="wemm_ane_32l_h4096_64")
    parser.add_argument("--expected-layers", type=int, default=32)
    parser.add_argument("--expected-gdn-layers", type=int, default=24)
    parser.add_argument("--expected-full-layers", type=int, default=8)
    parser.add_argument("--expected-ane-models", type=int, default=116)
    parser.add_argument("--expected-cpu-mlp-down", type=int, default=12)
    parser.add_argument("--threshold", type=float, default=0.999)
    parser.add_argument("--norm-atol", type=float, default=5e-3)
    parser.add_argument("--cooldown-seconds", type=float, default=2.5)
    args = parser.parse_args()

    exe = str(Path(args.exe).resolve())
    ane_trace = str(Path(args.ane_trace).resolve())
    model_dir = Path(args.model_dir).resolve()
    ref_dir = Path(args.reference_dir).resolve()
    cache_dir = Path(args.cache_dir).resolve()
    ev_dir = Path(args.evidence_dir).resolve()
    ev_dir.mkdir(parents=True, exist_ok=True)
    env = make_env(Path(args.home_dir), Path(args.tmp_dir))

    before_snap = snapshot_dir(model_dir)
    ref_manifest = json.loads((ref_dir / "manifest.json").read_text(encoding="utf-8"))
    ref_vecs = np.load(ref_dir / "vectors.npz")
    mrl_dims = ref_manifest["config_summary"]["matryoshka_dimensions"]
    native_dim = int(ref_manifest["config_summary"]["embedding_dimension"])
    boundary_meta_path = ref_dir / "boundary_meta.json"
    if not boundary_meta_path.is_file():
        raise RuntimeError(f"missing {boundary_meta_path}; run collect_official.py --verify-exact-32768-text --boundary-only")
    boundary_meta = json.loads(boundary_meta_path.read_text(encoding="utf-8"))
    max_tokens = int(boundary_meta["max_tokens"])
    boundary_32768_text = (ref_dir / boundary_meta["boundaries"][str(max_tokens)]["file"]).read_text(encoding="utf-8")
    boundary_32769_text = (ref_dir / boundary_meta["boundaries"][str(max_tokens + 1)]["file"]).read_text(encoding="utf-8")
    for target in (max_tokens, max_tokens + 1):
        bm = boundary_meta["boundaries"][str(target)]
        actual_sha = hashlib.sha256((boundary_32768_text if target == max_tokens else boundary_32769_text).encode("utf-8")).hexdigest()
        if actual_sha != bm["text_sha256"]:
            raise RuntimeError(f"boundary_{target}.txt sha256 mismatch: {actual_sha} != {bm['text_sha256']}")

    result = {
        "prefix": args.prefix,
        "model_id": ref_manifest["model_id"],
        "expected_model_name": args.expected_model_name,
        "reference_dtype": ref_manifest.get("dtype"),
        "model_dir": str(model_dir),
        "home_dir": args.home_dir,
        "tmp_dir": args.tmp_dir,
        "cache_dir": str(cache_dir),
        "threshold_cosine_fp16": args.threshold,
        "norm_atol": args.norm_atol,
        "expected_layout": {
            "layers": args.expected_layers,
            "gdn_layers": args.expected_gdn_layers,
            "full_attention_layers": args.expected_full_layers,
            "ane_models": args.expected_ane_models,
            "cpu_mlp_down_layers": args.expected_cpu_mlp_down,
            "total_projections": args.expected_layers * 4,
        },
        "cli_checks": {},
        "identity_checks": {},
        "layout_checks": {},
        "media_probe": {},
        "media_probe_skips": [],
        "boundary_inputs": boundary_meta,
        "boundary_32768": {},
        "boundary_32769": {},
        "boundary_recovery": {},
        "cold_run": {},
        "warm_run": {},
        "vector_comparisons": [],
        "rejections": [],
        "latency_ms": [],
    }

    # CLI checks: --version, --pooling mean rejection, --ane-quant w8a8 rejection
    ver = subprocess.run([exe, "--version"], env=env, capture_output=True, text=True, timeout=30)
    result["cli_checks"]["version"] = {"rc": ver.returncode, "out": ver.stdout.strip()}
    bad_pool = subprocess.run([exe, "-m", str(model_dir), "--pooling", "mean", "--cache-dir", str(cache_dir)],
                              env=env, capture_output=True, text=True, timeout=60)
    result["cli_checks"]["pooling_mean_reject"] = {
        "rc": bad_pool.returncode,
        "names_omni_9b": args.expected_model_name in bad_pool.stderr,
        "stderr": bad_pool.stderr.strip()[:500],
    }
    bad_w8a8 = subprocess.run([exe, "-m", str(model_dir), "--ane-quant", "w8a8", "--cache-dir", str(cache_dir)],
                              env=env, capture_output=True, text=True, timeout=300)
    w8a8_err = bad_w8a8.stderr.strip()
    result["cli_checks"]["w8a8_reject"] = {
        "rc": bad_w8a8.returncode,
        "rejects_calibration_mismatch": bad_w8a8.returncode != 0 and (
            "model layout has 128" in w8a8_err or "calibration" in w8a8_err.lower()
        ),
        "stderr": w8a8_err[:500],
    }

    # Cold start
    port = free_port()
    cold_log = ev_dir / f"{args.prefix}.service-cold.log"
    t0 = time.perf_counter()
    proc = start_server(exe, str(model_dir), str(cache_dir), port, cold_log, env)
    responses_dump = {"cases": []}
    cold_pid = proc.pid
    try:
        ready, loading = wait_ready(port, proc, timeout_s=1200.0)
        cold_ready_s = time.perf_counter() - t0
        result["cold_run"] = {"ready": ready, "ready_seconds": round(cold_ready_s, 3), "loading_samples": loading}
        if not ready:
            result["cold_run"]["log_tail"] = cold_log.read_text(encoding="utf-8", errors="replace")[-3000:]
            raise RuntimeError("cold server failed to become ready")
        _, props = http_req(f"http://127.0.0.1:{port}/props")
        _, models = http_req(f"http://127.0.0.1:{port}/v1/models")
        result["cold_run"]["props"] = props
        result["cold_run"]["models"] = models
        cold_text = cold_log.read_text(encoding="utf-8", errors="replace")
        props_d = props if isinstance(props, dict) else {}
        towers = props_d.get("modality_towers", {}) if isinstance(props_d.get("modality_towers"), dict) else {}
        vision_tower = towers.get("vision", {}) if isinstance(towers.get("vision"), dict) else {}
        audio_tower = towers.get("audio", {}) if isinstance(towers.get("audio"), dict) else {}
        vision_source = props_d.get("vision_source", {}) if isinstance(props_d.get("vision_source"), dict) else {}
        banner_line = next((ln for ln in cold_text.splitlines() if "listening on http://" in ln), "")
        prepared_line = next((ln for ln in cold_text.splitlines() if "wemm ANE trunk prepared:" in ln), "")
        identity = {
            "props_model": props_d.get("model"),
            "props_id": props_d.get("id"),
            "underlying_model": props_d.get("underlying_model"),
            "models_id": models["data"][0]["id"] if isinstance(models, dict) and models.get("data") else None,
            "models_underlying": models["data"][0].get("underlying_model") if isinstance(models, dict) and models.get("data") else None,
            "function": props_d.get("function"),
            "output_dimensions": props_d.get("output_dimensions"),
            "mrl_dimensions": props_d.get("mrl_dimensions"),
            "modalities": props_d.get("modalities"),
            "modality_towers": towers,
            "profile": props_d.get("profile"),
            "effective_profile": props_d.get("effective_profile"),
            "compute_units": props_d.get("compute_units"),
            "requested_quant": props_d.get("requested_quant"),
            "source_dtype": props_d.get("source_dtype"),
            "weight_precision": props_d.get("weight_precision"),
            "activation_precision": props_d.get("activation_precision"),
            "weight_quantization": props_d.get("weight_quantization"),
            "weight_source_sha256": props_d.get("weight_source_sha256"),
            "weight_source_files": props_d.get("weight_source_files"),
            "index_signature": props_d.get("index_signature"),
            "index_signatures": props_d.get("index_signatures"),
            "index_signature_preimage": props_d.get("index_signature_preimage"),
            "vision_source_summary": {
                k: vision_source.get(k)
                for k in ("available", "state", "format", "file", "blocks", "hidden", "out_hidden", "profile", "compute_units")
                if k in vision_source
            },
            "banner_line": banner_line,
            "banner_generic_omni": "WeMM-Embedding-Omni private ANE trunk" in banner_line,
            "banner_avoids_legacy_09b_and_24l": ("WeMM-Embedding-Omni-0.9B" not in banner_line) and ("24 layers" not in banner_line),
            "log_model_ready_names_omni_9b": f"model={args.expected_model_name}" in cold_text,
            "log_vision_probe_line": next((ln for ln in cold_text.splitlines() if "wemm vision tower:" in ln), ""),
            "log_audio_probe_line": next((ln for ln in cold_text.splitlines() if "wemm audio tower:" in ln), ""),
        }
        result["identity_checks"] = identity
        result["layout_checks"] = parse_ane_layout(cold_text)
        mods = props_d.get("modalities") if isinstance(props_d.get("modalities"), list) else []
        result["media_probe"] = {
            "modalities": mods,
            "vision_available": bool(vision_tower.get("available")),
            "vision_state": vision_tower.get("state"),
            "vision_loaded": bool(vision_tower.get("loaded")),
            "audio_available": bool(audio_tower.get("available")),
            "audio_state": audio_tower.get("state"),
            "audio_loaded": bool(audio_tower.get("loaded")),
            "vision_source_summary": identity["vision_source_summary"],
            "consistent": (
                (("image" in mods) == bool(vision_tower.get("available")))
                and (("video" in mods) == bool(vision_tower.get("available")))
                and (("audio" in mods) == bool(audio_tower.get("available")))
                and vision_tower.get("state") == ("unloaded" if vision_tower.get("available") else "unavailable")
                and audio_tower.get("state") == ("unloaded" if audio_tower.get("available") else "unavailable")
                and not vision_tower.get("loaded", False)
                and not audio_tower.get("loaded", False)
            ),
            "note": "Current main probes config-driven media towers lazily; media accuracy/execution acceptance belongs to #70 [T52c]. T48 only gates text trunk and records probe status.",
        }
        print(f"cold ready in {cold_ready_s:.2f}s; model={identity['props_model']} function={identity['function']} modalities={mods} towers={towers}", flush=True)
        print(f"layout: {json.dumps(result['layout_checks'], ensure_ascii=False)[:700]}", flush=True)

        # Capture ioreg snapshot while the real 9B ANE process is live and resident
        io_h11 = subprocess.run(["ioreg", "-r", "-c", "H11ANEIn", "-l", "-w", "0"],
                                env=env, capture_output=True, text=True, timeout=30)
        io_lb = subprocess.run(["ioreg", "-r", "-c", "H1xANELoadBalancer", "-l", "-w", "0"],
                               env=env, capture_output=True, text=True, timeout=30)
        (ev_dir / f"{args.prefix}.ane-ioreg-H11ANEIn.txt").write_text(io_h11.stdout, encoding="utf-8")
        (ev_dir / f"{args.prefix}.ane-ioreg-during.txt").write_text(io_lb.stdout, encoding="utf-8")
        result["cold_run"]["ioreg_h11_bytes"] = len(io_h11.stdout)
        result["cold_run"]["ioreg_lb_bytes"] = len(io_lb.stdout)
        result["cold_run"]["ioreg_lb_pid_clients"] = io_lb.stdout.count(f"pid {cold_pid}, ghost-ane-embed")
        result["cold_run"]["server_pid"] = cold_pid

        # /tokenize check on short_en_weather
        tok_code, tok_body = http_req(f"http://127.0.0.1:{port}/tokenize", {"content": ref_manifest["cases"][0]["text"]})
        result["tokenize_check"] = {"http": tok_code, "body": str(tok_body)[:300]}

        # Official reference cases across all MRL dims
        pre_boundary_short_vec = None
        for c in ref_manifest["cases"]:
            cid = c["id"]
            for dim in (mrl_dims if c["bucket"] == "64" and cid == "short_en_weather" else [native_dim]):
                payload = {"input": c["text"], "dimensions": dim, "input_type": "raw"}
                st_t = time.perf_counter()
                code, body = http_req(f"http://127.0.0.1:{port}/v1/embeddings", payload, timeout=900.0)
                lat_ms = (time.perf_counter() - st_t) * 1000.0
                emb = body["data"][0]["embedding"] if isinstance(body, dict) and body.get("data") else []
                ref_v = ref_vecs[f"{cid}__{dim}"].astype(np.float64)
                vec = np.asarray(emb, dtype=np.float64)
                finite = bool(vec.size == dim and np.isfinite(vec).all())
                norm = float(np.linalg.norm(vec)) if vec.size else 0.0
                cos = cosine(vec, ref_v) if vec.size == dim else 0.0
                max_abs = float(np.max(np.abs(vec - ref_v))) if vec.size == dim else 999.0
                usage = body.get("usage", {}) if isinstance(body, dict) else {}
                ok = (code == 200 and finite and abs(norm - 1.0) <= args.norm_atol and
                      usage.get("prompt_tokens") == c["token_count"] and cos >= args.threshold)
                result["vector_comparisons"].append({
                    "id": cid, "bucket": c["bucket"], "dimension": dim, "http": code,
                    "tokens": usage.get("prompt_tokens"), "expected_tokens": c["token_count"],
                    "finite": finite, "norm": norm, "norm_err": abs(norm - 1.0),
                    "cosine_official": cos, "max_abs_official": max_abs,
                    "latency_ms": round(lat_ms, 2), "pass": ok,
                })
                print(f"vec {cid} bucket={c['bucket']} dim={dim} http={code} cos={cos:.10f} norm={norm:.7f} lat={lat_ms:.1f}ms pass={ok}", flush=True)
                if cid == "short_en_weather" and dim == native_dim:
                    pre_boundary_short_vec = vec.copy()
                if dim == native_dim:
                    resp_entry = {"id": cid, "dimension": dim, "http": code, "response": body}
                    if isinstance(body, dict) and isinstance(body.get("usage"), dict):
                        resp_entry["usage"] = body.get("usage")
                    responses_dump["cases"].append(resp_entry)

        # Short batch order & isolation check
        texts = [c["text"] for c in ref_manifest["cases"][:3]]
        bcode, bbody = http_req(f"http://127.0.0.1:{port}/v1/embeddings", {"input": texts, "input_type": "raw"})
        batch_ok = False
        batch_cos = []
        if bcode == 200 and isinstance(bbody, dict) and len(bbody.get("data", [])) == 3:
            for idx_i, c in enumerate(ref_manifest["cases"][:3]):
                ref_v = ref_vecs[f"{c['id']}__{native_dim}"].astype(np.float64)
                batch_cos.append(cosine(bbody["data"][idx_i]["embedding"], ref_v))
            batch_ok = all(v >= args.threshold for v in batch_cos)
        result["batch_check"] = {"http": bcode, "cosines": batch_cos, "pass": batch_ok}

        # Latency distribution on short text
        short_text = ref_manifest["cases"][0]["text"]
        for _ in range(11):
            st_t = time.perf_counter()
            http_req(f"http://127.0.0.1:{port}/v1/embeddings", {"input": short_text, "input_type": "raw"})
            result["latency_ms"].append(round((time.perf_counter() - st_t) * 1000.0, 2))

        # Rejection checks. Media requests are conditional on the actual probe:
        # if a tower is unavailable, require honest 501; if lazy-available, record
        # the skip and leave media validation to T52c (#70).
        rejection_cases = [
            ("bad_dim", {"input": short_text, "dimensions": native_dim + 1}, (400,)),
            ("remote_image_url", {"input": {"image": "https://example.com/a.png"}}, (400,)),
            ("input_messages_conflict", {"input": short_text, "messages": [{"role": "user", "content": short_text}]}, (400,)),
        ]
        if not vision_tower.get("available"):
            rejection_cases.append(("unadapted_vision_501", {"input": {"image": "data:image/png;base64,iVBORw0KGgo="}}, (501,)))
        else:
            result["media_probe_skips"].append({
                "check": "unadapted_vision_501", "reason": "vision tower probed available/lazy CPU FP32; media acceptance belongs to #70 [T52c]",
            })
        if not audio_tower.get("available"):
            rejection_cases.append(("unadapted_audio_501", {"input": {"audio": "data:audio/wav;base64,UklGRg=="}}, (501,)))
        else:
            result["media_probe_skips"].append({
                "check": "unadapted_audio_501", "reason": "audio tower probed available/lazy CPU FP32; media acceptance belongs to #70 [T52c]",
            })
        for name, payload, expected_codes in rejection_cases:
            rc_http, rbody = http_req(f"http://127.0.0.1:{port}/v1/embeddings", payload)
            result["rejections"].append({
                "name": name, "http": rc_http, "expected": list(expected_codes),
                "pass": rc_http in expected_codes, "body": str(rbody)[:300],
            })

        # Exact 32768-token acceptance (official tokenizer-verified text)
        print(f"boundary_{max_tokens}: sending exact {max_tokens}-token request...", flush=True)
        st_t = time.perf_counter()
        b32_code, b32_body = http_req(
            f"http://127.0.0.1:{port}/v1/embeddings",
            {"input": boundary_32768_text, "input_type": "raw"},
            timeout=3600.0,
        )
        lat32 = (time.perf_counter() - st_t) * 1000.0
        emb32 = b32_body["data"][0]["embedding"] if isinstance(b32_body, dict) and b32_body.get("data") else []
        vec32 = np.asarray(emb32, dtype=np.float64)
        finite32 = bool(vec32.size == native_dim and np.isfinite(vec32).all())
        norm32 = float(np.linalg.norm(vec32)) if vec32.size else 0.0
        usage32 = b32_body.get("usage", {}) if isinstance(b32_body, dict) else {}
        b32_meta = boundary_meta["boundaries"][str(max_tokens)]
        b32_pass = (
            b32_code == 200 and finite32 and usage32.get("prompt_tokens") == max_tokens
            and abs(norm32 - 1.0) <= args.norm_atol
        )
        result["boundary_32768"] = {
            "http": b32_code,
            "tokens": usage32.get("prompt_tokens"),
            "expected_tokens": max_tokens,
            "finite": finite32,
            "dimension": int(vec32.size),
            "norm": norm32,
            "norm_err": abs(norm32 - 1.0),
            "latency_ms": round(lat32, 2),
            "input_text_sha256": b32_meta["text_sha256"],
            "input_ids_sha256": b32_meta["ids_sha256"],
            "overhead_tokens": b32_meta["overhead_tokens"],
            "note": "Exact max_tokens boundary; no official 32768 reference vector was collected (CPU BF16 reference cost); validates HTTP 200, exact token count, finite values, L2 norm and subsequent recovery.",
            "pass": b32_pass,
        }
        (ev_dir / f"{args.prefix}.boundary-32768.response.json").write_text(
            json.dumps(b32_body, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        (ev_dir / f"{args.prefix}.boundary-32768.json").write_text(
            json.dumps(result["boundary_32768"], indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(f"boundary_{max_tokens}: http={b32_code} tokens={usage32.get('prompt_tokens')}/{max_tokens} finite={finite32} norm={norm32:.7f} lat={lat32:.1f}ms pass={b32_pass}", flush=True)

        # Exact 32769-token rejection (max_tokens + 1 must be rejected with HTTP 400)
        print(f"boundary_{max_tokens + 1}: sending exact {max_tokens + 1}-token request...", flush=True)
        st_t = time.perf_counter()
        b33_code, b33_body = http_req(
            f"http://127.0.0.1:{port}/v1/embeddings",
            {"input": boundary_32769_text, "input_type": "raw"},
            timeout=120.0,
        )
        lat33 = (time.perf_counter() - st_t) * 1000.0
        b33_meta = boundary_meta["boundaries"][str(max_tokens + 1)]
        b33_text = str(b33_body).lower()
        b33_pass = b33_code == 400 and (
            str(max_tokens + 1) in b33_text or "exceed" in b33_text or "context" in b33_text
        )
        result["boundary_32769"] = {
            "http": b33_code,
            "expected_http": 400,
            "expected_tokens": max_tokens + 1,
            "input_text_sha256": b33_meta["text_sha256"],
            "input_ids_sha256": b33_meta["ids_sha256"],
            "overhead_tokens": b33_meta["overhead_tokens"],
            "latency_ms": round(lat33, 2),
            "body": str(b33_body)[:600],
            "pass": b33_pass,
        }
        (ev_dir / f"{args.prefix}.boundary-32769.response.json").write_text(
            json.dumps(b33_body, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        (ev_dir / f"{args.prefix}.boundary-32769.json").write_text(
            json.dumps(result["boundary_32769"], indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(f"boundary_{max_tokens + 1}: http={b33_code} pass={b33_pass} body={str(b33_body)[:220]}", flush=True)

        # Recovery after 32769 rejection: short text must again match official reference and pre-boundary vector
        rec_code, rec_body = http_req(
            f"http://127.0.0.1:{port}/v1/embeddings",
            {"input": ref_manifest["cases"][0]["text"], "input_type": "raw"},
            timeout=900.0,
        )
        rec_emb = rec_body["data"][0]["embedding"] if isinstance(rec_body, dict) and rec_body.get("data") else []
        rec_vec = np.asarray(rec_emb, dtype=np.float64)
        rec_finite = bool(rec_vec.size == native_dim and np.isfinite(rec_vec).all())
        rec_norm = float(np.linalg.norm(rec_vec)) if rec_vec.size else 0.0
        rec_ref = ref_vecs[f"{ref_manifest['cases'][0]['id']}__{native_dim}"].astype(np.float64)
        rec_cos = cosine(rec_vec, rec_ref) if rec_vec.size == native_dim else 0.0
        rec_cos_pre = cosine(rec_vec, pre_boundary_short_vec) if (rec_vec.size == native_dim and pre_boundary_short_vec is not None) else 0.0
        rec_max_abs_pre = float(np.max(np.abs(rec_vec - pre_boundary_short_vec))) if (rec_vec.size == native_dim and pre_boundary_short_vec is not None) else 999.0
        rec_usage = rec_body.get("usage", {}) if isinstance(rec_body, dict) else {}
        rec_meta = ref_manifest["cases"][0]
        rec_pass = (
            rec_code == 200 and rec_finite and abs(rec_norm - 1.0) <= args.norm_atol
            and rec_usage.get("prompt_tokens") == rec_meta["token_count"]
            and rec_cos >= args.threshold and rec_cos_pre >= 0.9999
        )
        result["boundary_recovery"] = {
            "http": rec_code,
            "tokens": rec_usage.get("prompt_tokens"),
            "expected_tokens": rec_meta["token_count"],
            "finite": rec_finite,
            "norm": rec_norm,
            "norm_err": abs(rec_norm - 1.0),
            "cosine_official": rec_cos,
            "cosine_vs_pre_boundary": rec_cos_pre,
            "max_abs_vs_pre_boundary": rec_max_abs_pre,
            "pass": rec_pass,
        }
        (ev_dir / f"{args.prefix}.boundary-recovery.json").write_text(
            json.dumps(result["boundary_recovery"], indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(f"boundary_recovery: http={rec_code} cos_official={rec_cos:.10f} cos_pre={rec_cos_pre:.10f} pass={rec_pass}", flush=True)
    finally:
        result["cold_run"]["exit_code"] = stop_exact(proc)

    # Cooldown so aned finishes tearing down InMemoryModelCache before warm restart.
    time.sleep(args.cooldown_seconds)
    io_after = subprocess.run(["ioreg", "-r", "-c", "H1xANELoadBalancer", "-l", "-w", "0"],
                              env=env, capture_output=True, text=True, timeout=30)
    (ev_dir / f"{args.prefix}.ane-ioreg-after-exit.txt").write_text(io_after.stdout, encoding="utf-8")
    result["cold_run"]["ioreg_lb_pid_clients_after_exit"] = io_after.stdout.count(f"pid {cold_pid}, ghost-ane-embed")

    # Warm start (verify cache hit)
    port_w = free_port()
    warm_log = ev_dir / f"{args.prefix}.service-warm.log"
    t0 = time.perf_counter()
    proc_w = start_server(exe, str(model_dir), str(cache_dir), port_w, warm_log, env)
    try:
        ready_w, _ = wait_ready(port_w, proc_w, timeout_s=900.0)
        warm_ready_s = time.perf_counter() - t0
        warm_text = warm_log.read_text(encoding="utf-8", errors="replace")
        result["warm_run"] = {
            "ready": ready_w, "ready_seconds": round(warm_ready_s, 3),
            "cache_hit_in_log": ("cache_hit=true" in warm_text or "cache=hit" in warm_text or "cache_status=hit" in warm_text or "status=hit" in warm_text),
            "cache_lines": [ln for ln in warm_text.splitlines() if "cache" in ln.lower()][:10],
        }
        if ready_w:
            code, body = http_req(f"http://127.0.0.1:{port_w}/v1/embeddings", {"input": ref_manifest["cases"][0]["text"], "input_type": "raw"})
            if code == 200 and isinstance(body, dict) and body.get("data"):
                ref_v = ref_vecs[f"{ref_manifest['cases'][0]['id']}__{native_dim}"].astype(np.float64)
                result["warm_run"]["cosine_official"] = cosine(body["data"][0]["embedding"], ref_v)
    finally:
        result["warm_run"]["exit_code"] = stop_exact(proc_w)

    time.sleep(args.cooldown_seconds)

    # Real ane_trace hardware evidence: sleep control + warm service workload
    sleep_trace = ev_dir / f"{args.prefix}.trace-sleep.json"
    subprocess.run([ane_trace, "--interval", "50", "--idle-ms", "300", "--output", str(sleep_trace), "--", "/bin/sleep", "1"],
                   env=env, check=False, timeout=60)

    workload_trace = ev_dir / f"{args.prefix}.trace-workload.json"
    workload_log = ev_dir / f"{args.prefix}.trace-workload.log"
    workload_py = ev_dir / f"{args.prefix}._workload_tmp.py"
    workload_py.write_text(
        "import json, os, signal, socket, subprocess, sys, time, urllib.request\n"
        "exe, mdir, cdir, logp, text = sys.argv[1:6]\n"
        "s = socket.socket(); s.bind(('127.0.0.1', 0)); port = s.getsockname()[1]; s.close()\n"
        "f = open(logp, 'wb')\n"
        "p = subprocess.Popen([exe, '-m', mdir, '--cache-dir', cdir, '--host', '127.0.0.1', '--port', str(port)], stdout=f, stderr=subprocess.STDOUT)\n"
        "try:\n"
        "    dl = time.monotonic() + 900\n"
        "    while time.monotonic() < dl:\n"
        "        try:\n"
        "            if urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=5).status == 200: break\n"
        "        except Exception: time.sleep(0.3)\n"
        "    time.sleep(1.0)\n"
        "    body = json.dumps({'input': text, 'input_type': 'raw'}).encode()\n"
        "    for _ in range(10):\n"
        "        req = urllib.request.Request(f'http://127.0.0.1:{port}/v1/embeddings', data=body, headers={'Content-Type': 'application/json'})\n"
        "        urllib.request.urlopen(req, timeout=180).read()\n"
        "finally:\n"
        "    if p.poll() is None:\n"
        "        os.kill(p.pid, signal.SIGTERM)\n"
        "        try: p.wait(timeout=20)\n"
        "        except subprocess.TimeoutExpired: os.kill(p.pid, signal.SIGKILL); p.wait(timeout=5)\n"
        "    f.close()\n",
        encoding="utf-8",
    )
    try:
        tr = subprocess.run([
            ane_trace, "--interval", "50", "--idle-ms", "300",
            "--output", str(workload_trace), "--",
            sys.executable, str(workload_py), exe, str(model_dir), str(cache_dir),
            str(workload_log), ref_manifest["cases"][0]["text"],
        ], env=env, check=False, timeout=1020)
        result["ane_trace"] = {
            "sleep_trace": str(sleep_trace.name),
            "workload_trace": str(workload_trace.name),
            "workload_rc": tr.returncode,
        }
    finally:
        workload_py.unlink(missing_ok=True)

    if result["latency_ms"]:
        arr = np.asarray(result["latency_ms"], dtype=np.float64)
        result["latency_summary_ms"] = {
            "samples": int(arr.size),
            "p50": round(float(np.percentile(arr, 50)), 2),
            "p95": round(float(np.percentile(arr, 95)), 2),
            "p99": round(float(np.percentile(arr, 99)), 2),
            "min": round(float(arr.min()), 2),
            "max": round(float(arr.max()), 2),
        }

    after_snap = snapshot_dir(model_dir)
    result["source_readonly_unchanged"] = (before_snap == after_snap)

    idc = result["identity_checks"]
    lc = result["layout_checks"]
    mp = result["media_probe"]
    layout_ok = (
        lc.get("prepared_layers") == args.expected_layers
        and lc.get("prepared_gdn_layers") == args.expected_gdn_layers
        and lc.get("prepared_full_attention_layers") == args.expected_full_layers
        and lc.get("prepared_kernels") == args.expected_ane_models
        and lc.get("prepared_profile") == "ane-fp16+cpu-fp32"
        and lc.get("prepared_ane_models") == args.expected_ane_models
        and lc.get("kernels_ane_models") == args.expected_ane_models
        and lc.get("cpu_mlp_down_layers") == args.expected_cpu_mlp_down
        and lc.get("trunk_ane") == f"{args.expected_layers}_layers_mixed_linear_mlp"
        and lc.get("kernel_log_entries") == args.expected_ane_models
        and lc.get("has_layer19_mlp_down")
        and lc.get("has_layer20_gate_up")
        and lc.get("tail_mlp_down_absent")
    )
    result["layout_checks"]["pass"] = layout_ok
    identity_ok = (
        idc.get("props_model") == args.expected_model_name
        and idc.get("models_id") == args.expected_model_name
        and idc.get("underlying_model") == args.expected_model_name
        and idc.get("function") == args.expected_function
        and idc.get("output_dimensions") == native_dim
        and idc.get("mrl_dimensions") == mrl_dims
        and idc.get("profile") == "ane-fp16+cpu-fp32"
        and idc.get("effective_profile") == "ane-fp16+cpu-fp32"
        and idc.get("compute_units") == "privateANE+CPU"
        and idc.get("weight_precision") == "fp16"
        and idc.get("activation_precision") == "fp16"
        and idc.get("banner_generic_omni")
        and idc.get("banner_avoids_legacy_09b_and_24l")
        and idc.get("log_model_ready_names_omni_9b")
        and isinstance(idc.get("modalities"), list)
        and "text" in idc.get("modalities", [])
        and (idc.get("modality_towers", {}).get("text", {}).get("available") is True)
        and (idc.get("modality_towers", {}).get("text", {}).get("loaded") is True)
    )
    result["identity_checks"]["pass"] = identity_ok
    result["media_probe"]["pass"] = bool(mp.get("consistent"))
    hardware_ok = (
        result["cold_run"].get("ioreg_lb_pid_clients", 0) > 0
        and result["cold_run"].get("ioreg_lb_pid_clients_after_exit") == 0
        and result.get("ane_trace", {}).get("workload_rc") == 0
    )
    result["hardware_checks"] = {
        "ioreg_clients_during": result["cold_run"].get("ioreg_lb_pid_clients"),
        "ioreg_clients_after_exit": result["cold_run"].get("ioreg_lb_pid_clients_after_exit"),
        "ane_trace_workload_rc": result.get("ane_trace", {}).get("workload_rc"),
        "pass": hardware_ok,
    }

    (ev_dir / f"{args.prefix}.responses.json").write_text(json.dumps(responses_dump, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (ev_dir / f"{args.prefix}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {ev_dir / (args.prefix + '.json')}")
    all_ok = (
        result["source_readonly_unchanged"]
        and result["cold_run"].get("ready")
        and result["warm_run"].get("ready")
        and result["warm_run"].get("cache_hit_in_log")
        and identity_ok
        and layout_ok
        and result["media_probe"]["pass"]
        and hardware_ok
        and result["cli_checks"]["version"]["rc"] == 0
        and result["cli_checks"]["pooling_mean_reject"]["rc"] != 0
        and result["cli_checks"]["pooling_mean_reject"]["names_omni_9b"]
        and result["cli_checks"]["w8a8_reject"]["rc"] != 0
        and result["cli_checks"]["w8a8_reject"]["rejects_calibration_mismatch"]
        and all(v["pass"] for v in result["vector_comparisons"])
        and result["batch_check"]["pass"]
        and all(r["pass"] for r in result["rejections"])
        and result["boundary_32768"].get("pass")
        and result["boundary_32769"].get("pass")
        and result["boundary_recovery"].get("pass")
    )
    print(f"T48 acceptance overall pass={all_ok} identity={identity_ok} layout={layout_ok} media_probe={result['media_probe']['pass']} hardware={hardware_ok} boundary_32768={result['boundary_32768'].get('pass')} boundary_32769={result['boundary_32769'].get('pass')} recovery={result['boundary_recovery'].get('pass')}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
