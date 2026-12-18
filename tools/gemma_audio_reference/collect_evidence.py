#!/usr/bin/env python3
"""Collect real-service HTTP evidence for T36 Gemma audio tower (stdlib only)."""
import argparse, base64, hashlib, json, os, time, urllib.error, urllib.request
from pathlib import Path
import numpy as np

def call(url, payload, timeout=180):
    request = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()

def main():
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--reference-dir", default=str(here / "references" / "google-embeddinggemma-2"))
    ap.add_argument("--audio-dir", default=str(here / "audio"))
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()
    url = args.base_url.rstrip("/") + "/v1/embeddings"
    ref_dir, audio_dir = Path(args.reference_dir), Path(args.audio_dir)
    ref = json.loads((ref_dir / "audio_cases.json").read_text())
    cases, all_ok = [], True
    for c in ref["cases"]:
        path = str((audio_dir / c["audio_file"]).resolve())
        inp = {"audio": path}
        if c["text"] is not None: inp["text"] = c["text"]
        t0 = time.perf_counter(); code, raw = call(url, {"input": inp}); ms = (time.perf_counter()-t0)*1000
        body = json.loads(raw)
        vec = np.asarray(body["data"][0]["embedding"], dtype=np.float64)
        expected = np.asarray(c["embedding"], dtype=np.float64)
        norm = float(np.linalg.norm(vec)); cos = float(np.dot(vec, expected)/(norm*np.linalg.norm(expected)))
        finite = bool(np.isfinite(vec).all()); max_abs = float(np.abs(vec-expected).max())
        ok = code == 200 and finite and len(vec) == 768 and abs(norm-1.0) < 1e-5 and cos >= 0.999
        all_ok = all_ok and ok
        cases.append({"id": c["id"], "input": {"audio": c["audio_file"], "text": c["text"]}, "expected": {"http": 200, "dimensions": 768, "normalized": True, "cosine_min": 0.999, "prompt_tokens": c["token_count"], "audio_soft_tokens": c["audio_soft_tokens"]}, "actual": {"http": code, "dimensions": len(vec), "finite": finite, "l2_norm": norm, "cosine": cos, "max_abs": max_abs, "prompt_tokens": body.get("usage", {}).get("prompt_tokens"), "latency_ms": round(ms, 3)}, "passed": bool(ok)})
        print(f"{c['id']}: HTTP {code} dim={len(vec)} norm={norm:.9f} cos={cos:.9f} tokens={body.get('usage',{}).get('prompt_tokens')}/{c['token_count']} {'PASS' if ok else 'FAIL'}")
    # Same audio via local path and data URI must produce byte-identical response.
    path = str((audio_dir / "tone440_0.8s.wav").resolve()); raw = Path(path).read_bytes()
    data_uri = "data:audio/wav;base64," + base64.b64encode(raw).decode()
    path_code, path_body = call(url, {"input": {"audio": path}})
    data_code, data_body = call(url, {"input": {"audio": data_uri}})
    uri_ok = path_code == data_code == 200 and path_body == data_body
    all_ok = all_ok and uri_ok
    print(f"path-vs-data-uri: path={path_code} data={data_code} byte_identical={path_body == data_body} {'PASS' if uri_ok else 'FAIL'}")
    rejections = []
    for rid, inp, must in [
        ("remote-http", {"audio": "http://example.com/a.wav"}, ["remote", "400", "never downloads"]),
        ("remote-https", {"audio": "https://example.com/a.wav"}, ["remote", "400", "never downloads"]),
        ("missing-local-file", {"audio": "/definitely/missing/audio.wav"}, ["not found"]),
        ("corrupt-data-uri", {"audio": "data:audio/wav;base64,bm90IGFuIGF1ZGlv"}, []),
        ("audio-and-image", {"audio": path, "image": path}, ["not supported"]),
        ("multiple-audio", {"audio": [path, path]}, ["multiple audio"]),
        ("video-unsupported", {"video": "/tmp/a.mp4"}, ["video"]),
    ]:
        code, raw = call(url, {"input": inp}); body = raw.decode(errors="replace")
        ok = code == 400 and all(m in body.lower() for m in must)
        all_ok = all_ok and ok
        rejections.append({"id": rid, "input": inp, "expected": {"http": 400, "must_contain": must}, "actual": {"http": code, "body": body}, "passed": bool(ok)})
        print(f"{rid}: HTTP {code} {'PASS' if ok else 'FAIL'} {body[:150]}")
    recover_code, recover_body = call(url, {"input": {"audio": path}})
    recover_ok = recover_code == 200 and recover_body == path_body
    all_ok = all_ok and recover_ok
    print(f"recovery-after-rejections: HTTP {recover_code} byte_identical={recover_body == path_body} {'PASS' if recover_ok else 'FAIL'}")
    document = {"format": "gemma-audio-service-evidence/1", "base_url": args.base_url, "reference_sha256": hashlib.sha256((ref_dir / "audio_cases.json").read_bytes()).hexdigest(), "all_passed": bool(all_ok), "cases": cases, "path_data_uri": {"path_http": path_code, "data_http": data_code, "byte_identical": path_body == data_body, "passed": bool(uri_ok)}, "rejections": rejections, "recovery": {"http": recover_code, "byte_identical_to_initial": recover_body == path_body, "passed": bool(recover_ok)}}
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n")
    print(f"all_passed={all_ok} wrote {args.out_json}")
    return 0 if all_ok else 1
if __name__ == "__main__":
    raise SystemExit(main())
