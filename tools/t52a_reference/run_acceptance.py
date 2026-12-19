#!/usr/bin/env python3
"""Real-process HTTP acceptance runner for T52a Omni-3B vision + audio + interleave.

Assumes the caller holds an exclusive ANE window (ZERO_ANE_PROCS GO).
Uses read-only official Omni-3B checkpoint and isolated HOME/TMPDIR/cache.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import re
import signal
import socket
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np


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
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def mime_for(name: str) -> str:
    ext = Path(name).suffix.lower()
    return {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
        ".wav": "audio/wav",
    }[ext]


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
            body = resp.read().decode("utf-8")
            return resp.status, json.loads(body), (time.perf_counter() - t0) * 1000.0
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(body)
        except Exception:
            parsed = {"raw": body}
        return e.code, parsed, (time.perf_counter() - t0) * 1000.0


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    a64 = np.asarray(a, dtype=np.float64)
    b64 = np.asarray(b, dtype=np.float64)
    return float(np.dot(a64, b64) / (np.linalg.norm(a64) * np.linalg.norm(b64)))


def replace_media_paths(http_input, images_dir: Path, audio_dir: Path):
    if isinstance(http_input, dict):
        out = {}
        for k, v in http_input.items():
            if k == "image":
                out[k] = data_url(images_dir / v, mime_for(v))
            elif k == "audio":
                out[k] = data_url(audio_dir / v, mime_for(v))
            else:
                out[k] = v
        return out
    return [replace_media_paths(item, images_dir, audio_dir) for item in http_input]


def sample_ioreg() -> tuple[str, int]:
    proc = subprocess.run(
        ["ioreg", "-r", "-l", "-c", "H1xANELoadBalancer", "-w0"],
        capture_output=True,
        text=True,
        check=False,
    )
    txt = proc.stdout
    return txt, txt.count("IOUserClientCreator")


def count_pid_clients(ioreg_txt: str, pid: int) -> int:
    return len(re.findall(rf'"IOUserClientCreator" = "pid {pid}, ghost-ane-embed"', ioreg_txt))


def wait_for_ready(base_url: str, proc: subprocess.Popen, timeout_s: float = 180.0):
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--ref-dir", required=True)
    ap.add_argument("--images-dir", required=True)
    ap.add_argument("--audio-dir", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--home-dir", required=True)
    ap.add_argument("--tmp-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--threshold", type=float, default=0.999)
    args = ap.parse_args()

    binary = Path(args.binary).resolve()
    model_dir = Path(args.model_dir).resolve()
    ref_dir = Path(args.ref_dir).resolve()
    images_dir = Path(args.images_dir).resolve()
    audio_dir = Path(args.audio_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    Path(args.home_dir).mkdir(parents=True, exist_ok=True)
    Path(args.tmp_dir).mkdir(parents=True, exist_ok=True)

    before_snap = snapshot_dir(model_dir)
    manifest = json.loads((ref_dir / "manifest.json").read_text())

    port = free_port()
    base_url = f"http://127.0.0.1:{port}"
    log_path = out_dir / "t52a-omni-3b-media.service.log"
    env = os.environ.copy()
    env.update({
        "HOME": args.home_dir,
        "CFFIXED_USER_HOME": args.home_dir,
        "TMPDIR": args.tmp_dir,
    })

    cmd = [
        str(binary),
        "-m", str(model_dir),
        "--cache-dir", args.cache_dir,
        "--host", "127.0.0.1",
        "--port", str(port),
    ]
    print("Starting:", " ".join(cmd), flush=True)
    log_f = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env)
    report = {
        "schema": "ghostane-t52a-omni-3b-media-evidence-v1",
        "model_dir": str(model_dir),
        "binary": str(binary),
        "threshold_cosine": args.threshold,
        "pid": proc.pid,
        "port": port,
        "props_before_media": None,
        "props_after_image": None,
        "props_after_audio": None,
        "models_response": None,
        "image_results": [],
        "audio_results": [],
        "interleave_results": [],
        "rejections": [],
        "ioreg": {},
    }

    try:
        loading_seen, ready_s = wait_for_ready(base_url, proc)
        report["loading_503_samples"] = loading_seen
        report["ready_s"] = ready_s
        print(f"READY in {ready_s:.2f}s (loading_503_samples={loading_seen}, pid={proc.pid})", flush=True)

        code, props0, _ = http_json("GET", f"{base_url}/props")
        assert code == 200, (code, props0)
        report["props_before_media"] = props0
        (out_dir / "t52a-omni-3b-media.props-initial.json").write_text(json.dumps(props0, indent=2, ensure_ascii=False) + "\n")

        code, models_body, _ = http_json("GET", f"{base_url}/v1/models")
        assert code == 200, (code, models_body)
        report["models_response"] = models_body

        # Check initial lazy state.
        modalities = props0.get("modalities", [])
        towers0 = props0.get("modality_towers", {})
        assert set(modalities) == {"text", "image", "video", "audio"}, modalities
        assert towers0["text"]["state"] == "loaded", towers0
        assert towers0["vision"]["available"] is True and towers0["vision"]["state"] == "unloaded", towers0
        assert towers0["audio"]["available"] is True and towers0["audio"]["state"] == "unloaded", towers0
        vs0 = props0.get("vision_source", {})
        assert vs0.get("blocks") == 24 and vs0.get("hidden") == 1024 and vs0.get("out_hidden") == 2048, vs0
        print("Initial /props verified: lazy unloaded vision(24x1024->2048) & audio(available=True)", flush=True)

        def eval_case(case: dict, category: str, want_mrl: bool = False):
            npz = np.load(ref_dir / case["vector_file"])
            inp = replace_media_paths(case["http_input"], images_dir, audio_dir)
            dims = case.get("mrl_dims", [2048]) if want_mrl and case.get("mrl_dims") else [2048]
            for d in dims:
                payload = {"model": props0.get("model", "wemm-embedding-omni-3b"), "input": inp}
                if d != 2048:
                    payload["dimensions"] = d
                code, body, ms = http_json("POST", f"{base_url}/v1/embeddings", payload, timeout=600.0)
                if code != 200:
                    raise RuntimeError(f"{category}/{case['id']} dim={d} HTTP {code}: {body}")
                vec = np.asarray(body["data"][0]["embedding"], dtype=np.float32)
                ref_key = f"mrl_{d}" if d != 2048 and f"mrl_{d}" in npz.files else "final"
                ref = npz[ref_key].astype(np.float32)
                assert vec.shape == ref.shape, (vec.shape, ref.shape)
                finite = bool(np.isfinite(vec).all())
                norm = float(np.linalg.norm(vec.astype(np.float64)))
                l2_err = abs(norm - 1.0)
                cos = cosine(vec, ref)
                max_abs = float(np.max(np.abs(vec - ref)))
                tokens = int(body["usage"]["prompt_tokens"])
                ref_tokens = int(case["token_count"])
                ok = finite and l2_err <= 0.005 and cos >= args.threshold and tokens == ref_tokens
                row = {
                    "id": case["id"],
                    "mode": case["mode"],
                    "dim": d,
                    "http": code,
                    "tokens": tokens,
                    "ref_tokens": ref_tokens,
                    "finite": finite,
                    "l2_norm": norm,
                    "l2_err": l2_err,
                    "cosine": cos,
                    "max_abs": max_abs,
                    "latency_ms": ms,
                    "pass": ok,
                }
                print(f"[{category}] {case['id']} dim={d} tok={tokens}/{ref_tokens} cos={cos:.8f} l2={norm:.6f} ms={ms:.1f} pass={ok}", flush=True)
                yield row

        # 1. Vision cases + MRL
        for i, case in enumerate(manifest["image_cases"]):
            for row in eval_case(case, "image", want_mrl=bool(case.get("mrl_dims"))):
                report["image_results"].append(row)
            if i == 0:
                code, props1, _ = http_json("GET", f"{base_url}/props")
                assert code == 200
                report["props_after_image"] = props1
                (out_dir / "t52a-omni-3b-media.props-after-image.json").write_text(json.dumps(props1, indent=2, ensure_ascii=False) + "\n")
                t1 = props1.get("modality_towers", {})
                assert t1["vision"]["state"] == "loaded" and t1["audio"]["state"] == "unloaded", t1
                print("After first image: vision=loaded, audio=unloaded (independent lazy load verified!)", flush=True)

        # Sample ioreg while engine is active (and before audio finishes/exits)
        ioreg_during, total_clients = sample_ioreg()
        (out_dir / "t52a-omni-3b-media.ane-ioreg-during.txt").write_text(ioreg_during)
        report["ioreg"]["during_pid_clients"] = count_pid_clients(ioreg_during, proc.pid)
        report["ioreg"]["during_total_clients"] = total_clients
        print(f"ioreg during active workload: pid_clients={report['ioreg']['during_pid_clients']}", flush=True)

        # 2. Audio cases + MRL
        for i, case in enumerate(manifest["audio_cases"]):
            for row in eval_case(case, "audio", want_mrl=bool(case.get("mrl_dims"))):
                report["audio_results"].append(row)
            if i == 0:
                code, props2, _ = http_json("GET", f"{base_url}/props")
                assert code == 200
                report["props_after_audio"] = props2
                (out_dir / "t52a-omni-3b-media.props-after-audio.json").write_text(json.dumps(props2, indent=2, ensure_ascii=False) + "\n")
                t2 = props2.get("modality_towers", {})
                assert t2["vision"]["state"] == "loaded" and t2["audio"]["state"] == "loaded", t2
                print("After first audio: vision=loaded, audio=loaded", flush=True)

        # 3. Interleaved case
        for case in manifest["interleave_cases"]:
            for row in eval_case(case, "interleave", want_mrl=False):
                report["interleave_results"].append(row)

        # 4. Rejections
        rejection_cases = [
            ("remote-image-url", {"input": {"image": "https://example.com/a.png"}}, 400),
            ("remote-audio-url", {"input": {"audio": "https://example.com/a.wav"}}, 400),
            ("corrupt-image-bytes", {"input": {"image": "data:image/png;base64,bm90LWEtcG5n"}}, 400),
            ("corrupt-audio-bytes", {"input": {"audio": "data:audio/wav;base64,bm90LWEtd2F2"}}, 400),
            ("invalid-mrl-dim-2049", {"input": "hello", "dimensions": 2049}, 400),
        ]
        for name, payload, expected in rejection_cases:
            code, body, ms = http_json("POST", f"{base_url}/v1/embeddings", payload, timeout=30.0)
            ok = code == expected
            report["rejections"].append({
                "id": name,
                "expected_http": expected,
                "actual_http": code,
                "message": json.dumps(body, ensure_ascii=False)[:300],
                "latency_ms": ms,
                "pass": ok,
            })
            print(f"[reject] {name}: expected={expected} actual={code} pass={ok}", flush=True)

    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)
        log_f.close()

    time.sleep(0.5)
    ioreg_after, after_total = sample_ioreg()
    report["ioreg"]["after_pid_clients"] = count_pid_clients(ioreg_after, proc.pid)
    report["ioreg"]["after_total_clients"] = after_total
    after_snap = snapshot_dir(model_dir)
    report["source_readonly_unchanged"] = (before_snap == after_snap)

    all_rows = report["image_results"] + report["audio_results"] + report["interleave_results"]
    all_pass = (
        bool(all_rows)
        and all(r["pass"] for r in all_rows)
        and all(r["pass"] for r in report["rejections"])
        and report["ioreg"]["during_pid_clients"] > 0
        and report["ioreg"]["after_pid_clients"] == 0
        and report["source_readonly_unchanged"]
    )
    report["all_pass"] = all_pass
    out_json = out_dir / "t52a-omni-3b-media.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(f"Wrote {out_json} (all_pass={all_pass})", flush=True)
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
