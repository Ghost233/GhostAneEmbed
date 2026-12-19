#!/usr/bin/env python3
"""T30b optional W8A8 media smoke: real service image+text and audio+text HTTP.

Run from the repository root after collect_evidence.py has warmed the W8A8
cache (this starts another W8A8 service, which compiles both the 96 activation
quantize/dequantize kernels and the 96 int8-weight conv kernels per process).
Only the external acceptance environment runs this script; the native engine
runtime itself has zero Python dependency.
"""
import argparse
import http.client
import json
import math
import os
import socket
import subprocess
import sys
import time


def reserve_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default="./build/ghost-ane-embed")
    ap.add_argument("--model-dir", default="/Volumes/外挂/cache/wemm-embedding-omni-0.9B-official")
    ap.add_argument("--cache-dir", default="/Volumes/外挂/cache/ghostane-t30b-cache")
    ap.add_argument("--prefix", default="t30b-wemm-w8a8")
    ap.add_argument("--ane-quant", default="w8a8")
    args = ap.parse_args()
    env = dict(os.environ)
    env.update(HOME="/tmp/ghostane-t30b-home", CFFIXED_USER_HOME="/tmp/ghostane-t30b-home",
               TMPDIR="/tmp/ghostane-t30b-tmp", HF_HOME="/Volumes/外挂/cache/ghostane-t30b-cache/hf")
    for k in list(env):
        if k.startswith("GHOSTANE_") or k.startswith("GHOST_ANE"):
            env.pop(k)
    port = reserve_port()
    logpath = f"docs/evidence/{args.prefix}.media-smoke.log"
    lf = open(logpath, "w", encoding="utf-8")
    proc = subprocess.Popen([args.exe, "-m", args.model_dir, "--host", "127.0.0.1", "--port", str(port),
                             "--cache-dir", args.cache_dir, "--ane-quant", args.ane_quant],
                            env=env, stdout=lf, stderr=subprocess.STDOUT)

    def req(method, path, body=None, timeout=180):
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
        headers = {}
        data = None
        if body is not None:
            data = json.dumps(body, ensure_ascii=False).encode()
            headers = {"Content-Type": "application/json", "Content-Length": str(len(data))}
        c.request(method, path, body=data, headers=headers)
        r = c.getresponse()
        raw = r.read().decode("utf-8", "replace")
        st = r.status
        c.close()
        return st, raw

    out = {"ane_quant": args.ane_quant}
    try:
        t0 = time.time()
        ready = False
        while time.time() - t0 < 600:
            if proc.poll() is not None:
                break
            try:
                st, b = req("GET", "/health", timeout=5)
                if st == 200 and "ok" in b:
                    ready = True
                    break
            except OSError:
                pass
            time.sleep(0.05)
        out["ready"] = ready
        out["ready_ms"] = (time.time() - t0) * 1000
        if ready:
            st, raw = req("GET", "/props")
            props = json.loads(raw)
            out["props_requested_quant"] = props.get("requested_quant")
            out["props_modalities"] = props.get("modalities")
            out["props_effective_profile"] = props.get("effective_profile")
            out["props_weight_precision"] = props.get("weight_precision")
            out["props_activation_precision"] = props.get("activation_precision")
            out["props_weight_quantization"] = props.get("weight_quantization")
            out["props_weight_storage"] = props.get("weight_storage")
            for key, payload, needle in [
                ("image_text", {"input": {"image": "tools/wemm_vision_reference/images/square_gradient_96x96.png",
                                          "text": "a gradient square"}}, "a gradient square"),
                ("audio_text", {"input": {"audio": "tools/wemm_audio_reference/audio/speech.wav",
                                          "text": "a short spoken passage"}}, "a short spoken passage"),
            ]:
                st, raw = req("POST", "/v1/embeddings", payload)
                root = json.loads(raw) if raw.startswith("{") else {}
                vec = root.get("data", [{}])[0].get("embedding", []) if st == 200 else []
                out[key] = {
                    "status": st, "dim": len(vec), "finite": all(math.isfinite(x) for x in vec),
                    "l2_norm": math.sqrt(sum(x * x for x in vec)) if vec else None,
                    "requested_quant": root.get("requested_quant"),
                    "effective_profile": root.get("effective_profile"),
                    "weight_precision": root.get("weight_precision"),
                    "activation_precision": root.get("activation_precision"),
                    "weight_quantization": root.get("weight_quantization"),
                    "usage": root.get("usage"), "error": root.get("error") if st != 200 else None,
                }
            st, raw = req("POST", "/v1/embeddings", {"input": "hello world"})
            out["text_recovery"] = {"status": st, "ok": st == 200}
            out["modalities_after"] = (json.loads(req("GET", "/props")[1]) or {}).get("modalities")
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        out["exit_code"] = proc.returncode
        lf.close()
    log = open(logpath, encoding="utf-8", errors="replace").read()
    out["multimodal_log"] = [l for l in log.splitlines()
                             if "wemm multimodal request ok:" in l or "wemm vision ok:" in l or "wemm audio ok:" in l][:5]
    out["kernel_log_count"] = sum(1 for l in log.splitlines() if "wemm kernel " in l)
    out["prepared_line"] = next((l for l in log.splitlines() if "wemm ANE trunk prepared:" in l), "")
    json.dump(out, open(f"docs/evidence/{args.prefix}.media-smoke.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1)[:8000])
    ok = (out.get("ready") and out.get("props_requested_quant") == args.ane_quant and
          out.get("image_text", {}).get("status") == 200 and out.get("audio_text", {}).get("status") == 200 and
          out.get("text_recovery", {}).get("ok") and out.get("exit_code") == 0)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
