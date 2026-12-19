#!/usr/bin/env python3
"""External runtime/hardware evidence collector for T54c1 (stdlib only).

Runs AFTER the blackbox evidence run using the warm content-addressed cache
created by the real engine. It is an external process observer: starts the
real ghost-ane-embed CLI process, waits for /health, drives warm sequential
text/image/audio HTTP requests, samples IOKit ANE clients and process RSS from
the OS, captures compute plan logs, and records latency quantiles/effective
throughput plus the exact server PID/PIDs used for cleanup.
"""
import argparse
import ctypes
import json
import os
import signal
import socket
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def http(port, method, path, body=None, timeout=300):
    data = None if body is None else body.encode("utf-8")
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, method=method)
    if data is not None:
        req.add_header("Content-Type", "application/json")
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", "replace")
            return resp.status, raw, (time.perf_counter() - started) * 1000.0
    except Exception as exc:
        return 0, str(exc), (time.perf_counter() - started) * 1000.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", required=True)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--media", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--audio", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--log", required=True)
    ap.add_argument("--ioreg-out", required=True)
    args = ap.parse_args()
    log_path = Path(args.log).resolve()
    log_handle = log_path.open("w", encoding="utf-8")
    port = free_port()
    env = dict(os.environ)
    env["HOME"] = "/tmp/ghostane-t54c1-home"
    env["CFFIXED_USER_HOME"] = "/tmp/ghostane-t54c1-home"
    env["TMPDIR"] = "/tmp/ghostane-t54c1-tmp"
    env.pop("GHOST_ANE_EMBED_CACHE_DIR", None)
    cmd = [str(Path(args.exe).resolve()), "-m", str(Path(args.gguf).resolve()), "--mmproj", str(Path(args.media).resolve()),
           "--cache-dir", str(Path(args.cache).resolve()), "--host", "127.0.0.1", "--port", str(port), "--metrics"]
    started = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=log_handle, stderr=subprocess.STDOUT, env=env)
    ready_ms = None
    saw_loading_503 = False
    try:
        while time.perf_counter() - started < 600:
            status, body, _ = http(port, "GET", "/health", timeout=2)
            if status == 200 and "ok" in body:
                ready_ms = (time.perf_counter() - started) * 1000.0
                break
            if status == 503 and "loading" in body:
                saw_loading_503 = True
            if proc.poll() is not None:
                break
            time.sleep(0.05)
        if ready_ms is None:
            log_handle.close()
            print("service did not become ready; log:", log_path.read_text(errors="replace")[-3000:], file=sys.stderr)
            return 1
        status, props_raw, _ = http(port, "GET", "/props")
        props = json.loads(props_raw) if status == 200 else {}
        image_files = ["vision_gradient_96x96.png", "vision_landscape_320x180.jpg", "vision_shapes_160x120.webp"]
        audio_files = ["tone440_0.8s.wav", "chirp_0.5s.wav", "tone1k_1.6s.wav", "speech.wav"]
        requests = []
        for idx in range(12):
            requests.append(("image", {"image": str(Path(args.images) / image_files[idx % len(image_files)]),
                                        "text": ["a yellow circle and a blue rectangle", "snowy mountains under a bright sun in a blue sky", "a red square, a green circle and a blue triangle"][idx % 3]}))
        for idx in range(12):
            audio_payload = {"audio": str(Path(args.audio) / audio_files[idx % len(audio_files)])}
            if idx % 3 != 0:
                audio_payload["text"] = "a steady pure tone of one kilohertz"
            requests.append(("audio", audio_payload))
        for idx in range(6):
            requests.append(("text", "hello world" if idx % 2 == 0 else "local multimodal retrieval"))

        ioreg_samples = []
        memory_samples = []
        stop_sampler = threading.Event()

        class RusageInfoV0(ctypes.Structure):
            _fields_ = [
                ("ri_uuid", ctypes.c_uint8 * 16),
                ("ri_user_time", ctypes.c_uint64),
                ("ri_system_time", ctypes.c_uint64),
                ("ri_pkg_idle_wkups", ctypes.c_uint64),
                ("ri_interrupt_wkups", ctypes.c_uint64),
                ("ri_pageins", ctypes.c_uint64),
                ("ri_wired_size", ctypes.c_uint64),
                ("ri_resident_size", ctypes.c_uint64),
                ("ri_phys_footprint", ctypes.c_uint64),
                ("ri_proc_start_abstime", ctypes.c_uint64),
                ("ri_proc_exit_abstime", ctypes.c_uint64),
            ]

        libproc = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
        libproc.proc_pid_rusage.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        libproc.proc_pid_rusage.restype = ctypes.c_int

        def read_rusage(pid):
            info = RusageInfoV0()
            if libproc.proc_pid_rusage(int(pid), 0, ctypes.byref(info)) == 0:
                return int(info.ri_resident_size), int(info.ri_phys_footprint)
            return None

        def sample():
            while not stop_sampler.is_set():
                try:
                    out = subprocess.run(["ioreg", "-l", "-w0", "-r", "-c", "H1xANELoadBalancer"], capture_output=True, text=True, timeout=10).stdout
                    ioreg_samples.append({"t_ms": round((time.perf_counter() - started) * 1000.0, 1),
                                          "pid_match": f'"IOUserClientCreator" = "pid {proc.pid}, ghost-ane-embed"' in out,
                                          "sample_len": len(out), "timeout": False})
                except Exception as exc:
                    ioreg_samples.append({"t_ms": round((time.perf_counter() - started) * 1000.0, 1), "error": str(exc)})
                try:
                    usage = read_rusage(proc.pid)
                    if usage is not None:
                        memory_samples.append({"rss_bytes": usage[0], "footprint_bytes": usage[1]})
                except Exception:
                    pass
                time.sleep(0.25)

        sampler = threading.Thread(target=sample, daemon=True)
        sampler.start()
        # Warmup towers and the lazy GGUF embed_512 bucket before measuring.
        http(port, "POST", "/v1/embeddings", json.dumps({"input": requests[0][1]}), timeout=600)
        http(port, "POST", "/v1/embeddings", json.dumps({"input": requests[12][1]}), timeout=600)
        measurements = []
        for kind, payload in requests:
            body = json.dumps({"input": payload})
            status, raw, elapsed_ms = http(port, "POST", "/v1/embeddings", body, timeout=600)
            parsed = {}
            try:
                parsed = json.loads(raw) if status == 200 else {}
            except Exception:
                parsed = {}
            vec = (parsed.get("data") or [{}])[0].get("embedding", []) if isinstance(parsed, dict) else []
            measurements.append({"kind": kind, "status": status, "latency_ms": round(elapsed_ms, 3),
                                 "dims": len(vec), "function": parsed.get("function") if isinstance(parsed, dict) else None,
                                 "bucket_tokens": parsed.get("bucket_tokens") if isinstance(parsed, dict) else None,
                                 "prompt_tokens": (parsed.get("usage") or {}).get("prompt_tokens") if isinstance(parsed, dict) else None})
        stop_sampler.set()
        sampler.join(timeout=5)
        metrics_status, metrics_body, _ = http(port, "GET", "/metrics")
        hard_status, hard_body, _ = http(port, "GET", "/health")
        try:
            Path(args.ioreg_out).write_text(subprocess.run(["ioreg", "-l", "-w0", "-r", "-c", "H11ANEIn"], capture_output=True, text=True, timeout=30).stdout, encoding="utf-8")
        except Exception:
            pass
        log_handle.flush()
        log_handle.close()
        log_text = log_path.read_text(errors="replace")
        plan_lines = [line.strip() for line in log_text.splitlines() if "compute plan:" in line]
        tower_lines = [line.strip() for line in log_text.splitlines()
                       if any(m in line for m in ("gemma vision tower ready:", "gemma audio tower ready:",
                                                  "gemma gguf media text bucket", "coreml cache decision=", "gemma gguf conversion decision="))]
        latencies = [m["latency_ms"] for m in measurements]
        ordered = sorted(latencies)

        def pct(p):
            return ordered[min(len(ordered) - 1, int(p * (len(ordered) - 1)))]

        by_kind = {}
        for kind in ("image", "audio", "text"):
            vals = [m["latency_ms"] for m in measurements if m["kind"] == kind]
            if vals:
                by_kind[kind] = {"count": len(vals), "min_ms": round(min(vals), 3), "p50_ms": round(statistics.median(vals), 3),
                                 "max_ms": round(max(vals), 3)}
        total_ms = sum(latencies)
        ok_count = sum(1 for m in measurements if m["status"] == 200 and m["dims"] == 768)
        doc = {
            "format": "ghostane-embed-t54c1-runtime-evidence/1",
            "server_pid": proc.pid,
            "command": cmd,
            "startup": {"ready_ms": round(ready_ms, 3), "saw_loading_503": saw_loading_503,
                        "props_modalities": props.get("modalities"), "source_dtype": props.get("source_dtype"),
                        "index_signature": props.get("index_signature"), "modality_towers": props.get("modality_towers"),
                        "media_sources": props.get("media_sources")},
            "warmup": 2,
            "workload": {"requests": len(measurements), "all_http_200_768d": ok_count == len(measurements),
                         "ok_count": ok_count, "total_ms": round(total_ms, 3),
                         "effective_throughput_vectors_per_s": round(len(measurements) / (total_ms / 1000.0), 3),
                         "min_ms": round(ordered[0], 3), "p50_ms": round(pct(0.50), 3),
                         "p95_ms": round(pct(0.95), 3), "p99_ms": round(pct(0.99), 3),
                         "max_ms": round(ordered[-1], 3), "by_kind": by_kind, "measurements": measurements},
            "memory": {"source": "libproc proc_pid_rusage(RUSAGE_INFO_V0) on server pid",
                       "samples": len(memory_samples),
                       "peak_rss_bytes": max(s["rss_bytes"] for s in memory_samples) if memory_samples else None,
                       "median_rss_bytes": int(statistics.median(s["rss_bytes"] for s in memory_samples)) if memory_samples else None,
                       "peak_phys_footprint_bytes": max(s["footprint_bytes"] for s in memory_samples) if memory_samples else None,
                       "median_phys_footprint_bytes": int(statistics.median(s["footprint_bytes"] for s in memory_samples)) if memory_samples else None},
            "ane_tracking": {"ioreg_class": "H1xANELoadBalancer", "samples": len(ioreg_samples),
                             "pid_attributed_samples": sum(1 for s in ioreg_samples if s.get("pid_match")),
                             "sample_details": ioreg_samples,
                             "ioreg_during_file": str(Path(args.ioreg_out).resolve())},
            "compute_plan_lines": plan_lines,
            "cache_and_tower_log_lines": tower_lines,
            "metrics_status": metrics_status,
            "metrics_tail": metrics_body[-1200:] if metrics_status == 200 else metrics_body,
            "health_after": {"status": hard_status, "body": hard_body[:200]},
        }
        Path(args.out).write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {args.out}: ready_ms={ready_ms:.1f} requests={len(measurements)} ok={ok_count} "
              f"p50={doc['workload']['p50_ms']}ms p95={doc['workload']['p95_ms']}ms throughput={doc['workload']['effective_throughput_vectors_per_s']}/s "
              f"peak_rss={doc['memory']['peak_rss_bytes']} ane_samples={doc['ane_tracking']['pid_attributed_samples']}/{doc['ane_tracking']['samples']}")
        return 0 if ok_count == len(measurements) else 1
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)
        try:
            log_handle.close()
        except Exception:
            pass
if __name__ == "__main__":
    raise SystemExit(main())
