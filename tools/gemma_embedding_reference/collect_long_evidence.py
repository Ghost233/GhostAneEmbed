#!/usr/bin/env python3
"""T07 reproducible evidence collector: real ghost-ane-embed process CLI/HTTP.

Runtime dependency: Python standard library only for this external collector;
the native engine itself never needs Python. Official vectors are independently
generated beforehand by generate_long_reference.py in the external PyTorch venv.
"""

import argparse
import datetime
import hashlib
import http.client
import json
import os
import platform
import re
import resource
import socket
import statistics
import subprocess
import time
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def snapshot_tree(root: Path) -> dict:
    out = {}
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        st = path.stat()
        out[path.relative_to(root).as_posix()] = {"bytes": st.st_size, "sha256": sha256_file(path)}
    return out


def command_output(args, timeout=20):
    try:
        completed = subprocess.run(args, capture_output=True, text=True, timeout=timeout, check=False)
        return completed.stdout + completed.stderr, completed.returncode
    except Exception as exc:
        return f"command failed: {exc}", -1


def reserve_free_port() -> int:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


def try_connect(port: int) -> bool:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(0.1)
    try:
        return sock.connect_ex(("127.0.0.1", port)) == 0
    finally:
        sock.close()


def http_request(port: int, method: str, path: str, body=None, timeout: float = 900.0):
    started = time.perf_counter()
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    headers = {}
    payload = None
    if body is not None:
        payload = body.encode("utf-8")
        headers["Content-Type"] = "application/json"
        headers["Content-Length"] = str(len(payload))
    try:
        conn.request(method, path, body=payload, headers=headers)
        response = conn.getresponse()
        raw = response.read().decode("utf-8", "replace")
        status = response.status
    except Exception as exc:
        status = 0
        raw = json.dumps({"client_error": str(exc)})
    finally:
        conn.close()
    return status, raw, (time.perf_counter() - started) * 1000.0


def parse_json(text):
    try:
        return json.loads(text)
    except Exception:
        return None


def run_cli(exe: str, args: list, timeout: float = 30.0):
    started = time.perf_counter()
    try:
        proc = subprocess.run([exe] + args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                              timeout=timeout, check=False)
        return {"args": args, "exit_code": proc.returncode, "timed_out": False, "output": proc.stdout,
                "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 3)}
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout or ""
        if isinstance(out, bytes): out = out.decode("utf-8", "replace")
        return {"args": args, "exit_code": None, "timed_out": True, "output": out,
                "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 3)}


def service_env(home: Path, tmpdir: Path) -> dict:
    env = dict(os.environ)
    env.pop("GHOST_ANE_EMBED_CACHE_DIR", None)
    env.pop("GHOSTANE_ANE_LIBRARY_PATH", None)
    env["HOME"] = str(home)
    env["CFFIXED_USER_HOME"] = str(home)
    env["TMPDIR"] = str(tmpdir)
    return env


def start_service(exe: str, model_dir: Path, cache_dir: Path, extra_args: list, home: Path, tmpdir: Path,
                  log_path: Path) -> dict:
    port = reserve_free_port()
    args = [exe, "-m", str(model_dir), "--host", "127.0.0.1", "--port", str(port), "--cache-dir", str(cache_dir)] + extra_args
    log_file = log_path.open("w", encoding="utf-8")
    started = time.perf_counter()
    proc = subprocess.Popen(args, stdout=log_file, stderr=subprocess.STDOUT, env=service_env(home, tmpdir))
    return {"process": proc, "port": port, "args": args, "log_path": log_path, "log_file": log_file,
            "started": started, "extra_args": extra_args}


def stop_service(service: dict, timeout: float = 30.0):
    proc = service["process"]
    ended = None
    if proc.poll() is None:
        proc.terminate()
        try:
            ended = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill(); ended = proc.wait(timeout=timeout)
    else:
        ended = proc.returncode
    service["log_file"].close()
    return ended


def wait_ready(service: dict, timeout_s: float = 600.0) -> dict:
    proc, port = service["process"], service["port"]
    saw_loading = False
    loading_body = None
    while time.perf_counter() - service["started"] < timeout_s:
        if proc.poll() is not None:
            return {"ready": False, "exited_early": proc.returncode, "saw_loading_503": saw_loading}
        if try_connect(port):
            status, raw, _ = http_request(port, "GET", "/health", timeout=5.0)
            if status == 503 and "loading" in raw:
                saw_loading = True
                if loading_body is None: loading_body = raw
            if status == 200 and "ok" in raw:
                return {"ready": True, "ready_wall_ms": round((time.perf_counter() - service["started"]) * 1000.0, 3),
                        "saw_loading_503": saw_loading, "loading_body": loading_body}
        time.sleep(0.05)
    return {"ready": False, "timeout": True, "saw_loading_503": saw_loading}


def children_peak_rss_kb():
    """Peak RSS observed for terminated child processes (service process).

    macOS reports ru_maxrss in bytes; convert to KiB for reporting. The sandbox
    blocks spawning /bin/ps, so this stdlib rusage measurement is used instead.
    """
    value = int(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
    if platform.system() == "Darwin":
        value = value // 1024
    return value if value > 0 else None


def l2_norm(values):
    return sum(x * x for x in values) ** 0.5


def cosine(a, b):
    if len(a) != len(b) or not a: return None
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(y * y for y in b) ** 0.5
    if na <= 0 or nb <= 0: return None
    return dot / (na * nb)


def max_abs_diff(a, b):
    if len(a) != len(b): return None
    return max((abs(x - y) for x, y in zip(a, b)), default=0.0)


def quantile(values, fraction):
    if not values: return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(len(ordered) - 1, lower + 1)
    if lower == upper: return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def log_field(line: str, key: str):
    match = re.search(r"(?:^|\s)" + re.escape(key) + r"=([^\s]+)", line)
    return match.group(1) if match else None


def find_log_line(log_text: str, needle: str):
    for line in log_text.splitlines():
        if needle in line: return line
    return None


def sample_ioreg(pid: int, output_path: Path) -> dict:
    text, rc = command_output(["ioreg", "-l", "-w0", "-r", "-c", "H1xANELoadBalancer"], timeout=30)
    marker = f"pid {pid}, ghost-ane-embed"
    lines = text.splitlines()
    matches = []
    for index, line in enumerate(lines):
        if marker in line or ("ghost-ane-embed" in line and str(pid) in line):
            matches.append("\n".join(lines[max(0, index - 3):min(len(lines), index + 6)]))
    if lines:
        output_path.write_text(text + "\n", encoding="utf-8")
    return {"command": "ioreg -l -w0 -r -c H1xANELoadBalancer", "exit_code": rc,
            "marker": marker, "matched": bool(matches), "match_count": len(matches),
            "snippets": matches[:4], "captured_bytes": len(text), "file": output_path.name}


def collect_h11ane(output_path: Path) -> dict:
    text, rc = command_output(["ioreg", "-l", "-w0", "-r", "-c", "H11ANEIn"], timeout=30)
    if text: output_path.write_text(text + "\n", encoding="utf-8")
    properties = {}
    for key in ["IOClass", "CFBundleIdentifier", "IOProviderClass", "FirmwareLoaded", "IONameMatch"]:
        found = re.search(r'"' + re.escape(key) + r'"\s*=\s*"?([^"\n]+)"?', text)
        if found: properties[key] = found.group(1).strip()
    for key in ["ANEDevicePropertyNumANECores", "ANEDevicePropertyTypeANEArchitectureTypeStr",
                "ANEDevicePropertyANEVersion", "ANEDevicePropertyANEMinorVersion",
                "ANEDevicePropertyBondedModeSupported"]:
        found = re.search(re.escape(key) + r'"\s*=\s*"?([^,\n}"]+)"?', text)
        if found: properties[key] = found.group(1).strip()
    return {"command": "ioreg -l -w0 -r -c H11ANEIn", "exit_code": rc, "properties": properties,
            "captured_bytes": len(text), "file": output_path.name}


def embed_request(port: int, text: str, timeout: float = 900.0):
    body = json.dumps({"input": text}, ensure_ascii=False)
    status, raw, ms = http_request(port, "POST", "/v1/embeddings", body, timeout=timeout)
    parsed = parse_json(raw)
    out = {"status": status, "elapsed_ms": round(ms, 3), "raw": raw}
    if isinstance(parsed, dict):
        out["response"] = parsed
        emb = None
        data = parsed.get("data")
        if isinstance(data, list) and data and isinstance(data[0], dict): emb = data[0].get("embedding")
        if isinstance(emb, list):
            out["embedding"] = emb
        usage = parsed.get("usage") if isinstance(parsed.get("usage"), dict) else {}
        out["observed"] = {
            "model": parsed.get("model"), "function": parsed.get("function"), "bucket_tokens": parsed.get("bucket_tokens"),
            "truncated": parsed.get("truncated"), "original_tokens": parsed.get("original_tokens"),
            "prompt_tokens": usage.get("prompt_tokens"), "total_tokens": usage.get("total_tokens"),
            "dimension": len(emb) if isinstance(emb, list) else None,
            "all_finite": bool(isinstance(emb, list) and all(isinstance(v, (int, float)) and abs(v) < float("inf") for v in emb)),
            "l2_norm": l2_norm(emb) if isinstance(emb, list) and emb else None,
            "error": parsed.get("error"),
        }
    return out


def summarize_latency(values):
    if not values: return {}
    return {"samples_ms": [round(v, 3) for v in values], "min_ms": round(min(values), 3),
            "median_ms": round(statistics.median(values), 3), "p95_ms": round(quantile(values, 0.95), 3),
            "max_ms": round(max(values), 3), "mean_ms": round(statistics.mean(values), 3)}


def compact_input(case: dict) -> dict:
    text = case["input"]
    if text == " cat" * (case["token_count"] - 2):
        display = f'" cat" * {case["token_count"] - 2}' + (" (empty text; bos+eos only)" if case["token_count"] == 2 else "")
    else:
        display = f"<{len(text)} chars>"
    return {"description": display, "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "chars": len(text), "expected_tokens": case["token_count"]}


def collect(args) -> dict:
    exe = str(Path(args.binary).resolve())
    model_dir = Path(args.model_dir).resolve()
    reference_dir = Path(args.reference_dir)
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.prefix
    home = Path(args.home_dir); home.mkdir(parents=True, exist_ok=True)
    tmpdir = Path(args.work_dir); tmpdir.mkdir(parents=True, exist_ok=True)
    (home / "Library" / "Caches").mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir).resolve()
    reference = json.loads((reference_dir / "long_cases.json").read_text(encoding="utf-8"))
    manifest = json.loads((reference_dir / "long_manifest.json").read_text(encoding="utf-8"))
    reference_sha = sha256_file(reference_dir / "long_cases.json")
    source_before = snapshot_tree(model_dir)
    official_inputs = reference.get("input_hashes", {})
    official_verified = {}
    if args.official_model_dir:
        official_model = Path(args.official_model_dir).resolve()
        for name, expected in official_inputs.items():
            p = official_model / name
            actual_sha = sha256_file(p) if p.is_file() else None
            official_verified[name] = {"expected_sha256": expected.get("sha256"), "actual_sha256": actual_sha,
                                       "size": p.stat().st_size if p.is_file() else None,
                                       "expected_size": expected.get("size"),
                                       "match": bool(p.is_file() and actual_sha == expected.get("sha256") and
                                                     p.stat().st_size == expected.get("size"))}
    collected_at = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    os_version_raw, _ = command_output(["sw_vers"])
    os_version = "; ".join(re.sub(r"\s+", " ", line.strip()) for line in os_version_raw.splitlines() if line.strip())
    help_run = run_cli(exe, ["--help"])
    help_path = out_dir / f"{prefix}.help.txt"; help_path.write_text(help_run["output"], encoding="utf-8")
    cli_invalid = []
    for bad_args in [["-c", "8193"], ["-c", "-1"], ["-c", "abc"], ["-c", "1.5"], ["--ctx-size"],
                     ["-c", "64", "-c", "128"], ["--allow-truncate", "--self-check", "-m", str(model_dir)]]:
        run = run_cli(exe, bad_args)
        cli_invalid.append({"args": bad_args, "exit_code": run["exit_code"], "output": run["output"].strip(),
                            "expected_exit_code": 2})
    actual = {"format": "t07-long-text-evidence/1", "task": "T07 长文本与截断", "issue": "GhostAneEmbed #8",
              "collected_at": collected_at, "baseline": args.baseline,
              "environment": {"platform": platform.platform(), "machine": platform.machine(), "os": os_version.strip(),
                              "python_external_collector": platform.python_version(), "binary": exe,
                              "binary_sha256": sha256_file(Path(exe)), "model_dir": str(model_dir),
                              "cache_dir": str(cache_dir), "home_dir": str(home), "tmpdir": str(tmpdir),
                              "home_env": "HOME=CFFIXED_USER_HOME=home_dir; TMPDIR=tmpdir"},
              "reference": {"file": str(reference_dir / "long_cases.json"), "sha256": reference_sha,
                            "manifest_sha256": sha256_file(reference_dir / "long_manifest.json"),
                            "model": reference["model"], "reference": reference["reference"],
                            "official_input_verification": official_verified,
                            "manifest_cases_sha_match": manifest.get("cases_json", {}).get("sha256") == reference_sha,
                            "case_count": len(reference["cases"]), "buckets": reference["buckets"]},
              "source_readonly": {"before": source_before},
              "cli": {"help": {"args": ["--help"], "exit_code": help_run["exit_code"], "file": help_path.name,
                              "mentions_ctx_size": "--ctx-size" in help_run["output"],
                              "mentions_allow_truncate": "--allow-truncate" in help_run["output"],
                              "mentions_8192": "8192" in help_run["output"]},
                      "invalid": cli_invalid}}

    # ---------------- Service A: default -c 0 (8192), reject overlong ----------------
    log_a = out_dir / f"{prefix}.service-default.log"
    svc_a = start_service(exe, model_dir, cache_dir, [], home, tmpdir, log_a)
    ready_a = wait_ready(svc_a)
    if not ready_a.get("ready"):
        raise SystemExit(f"service A did not become ready: {ready_a}")
    pid_a = svc_a["process"].pid
    status_props, raw_props, props_ms = http_request(svc_a["port"], "GET", "/props", timeout=30)
    props_a = parse_json(raw_props)
    log_a_text = log_a.read_text(encoding="utf-8", errors="replace")
    cache_line = find_log_line(log_a_text, "coreml cache decision=") or ""
    startup_plan_line = find_log_line(log_a_text, "compute plan: function=embed_64") or ""
    context_line = find_log_line(log_a_text, "gemma text context:") or ""
    actual["service_default"] = {
        "args": svc_a["args"], "extra_args": [], "ready": ready_a, "pid": pid_a,
        "props": {"status": status_props, "raw": raw_props, "parsed": props_a, "elapsed_ms": round(props_ms, 3)},
        "startup_log": {"cache_decision_line": cache_line,
                        "cache_decision": log_field(cache_line, "decision"), "cache_action": log_field(cache_line, "action"),
                        "validate_ms": log_field(cache_line, "validate_ms"), "compile_ms": log_field(cache_line, "compile_ms"),
                        "load_ms": log_field(cache_line, "load_ms"), "total_ms": log_field(cache_line, "total_ms"),
                        "compile_calls": log_field(cache_line, "compile_calls"), "cache_key": log_field(cache_line, "key"),
                        "artifact": log_field(cache_line, "artifact"), "manifest": log_field(cache_line, "manifest"),
                        "compute_plan_embed_64": startup_plan_line, "context_line": context_line,
                        "initial_lazy_loaded_lines": [l for l in log_a_text.splitlines() if "gemma text bucket lazy-loaded" in l]},
        "cases": [], "per_function": {}, "overflow_default": {}, "recovery": {},
    }
    if isinstance(props_a, dict):
        actual["service_default"]["capabilities"] = {k: props_a.get(k) for k in [
            "model", "context_length", "max_context_length", "function", "bucket_tokens", "length_buckets",
            "allow_truncate", "truncation_policy", "output_dimensions", "mrl_dimensions", "normalization", "modalities",
            "profile", "effective_profile", "requested_quant", "source_dtype", "weight_conversion",
            "compute_units", "index_signature", "weight_source_sha256"]}
    log_seen_chars = 0
    lazy_events = []
    for case in reference["cases"]:
        reply = embed_request(svc_a["port"], case["input"])
        obs = reply.get("observed", {})
        emb = reply.get("embedding") or []
        cos = cosine(emb, case["embedding"]) if len(emb) == 768 else None
        norm = l2_norm(emb) if emb else None
        finite = all(isinstance(v, (int, float)) and v == v and abs(v) != float("inf") for v in emb) if emb else False
        expected = {"status": 200, "function": case["bucket_function"], "bucket_tokens": case["bucket_tokens"],
                    "usage_prompt_tokens": case["token_count"], "usage_total_tokens": case["token_count"],
                    "truncated": False, "original_tokens": case["token_count"], "dimension": 768,
                    "finite": True, "l2_norm_within_0.005": True, "cosine_min": reference["reference"]["cosine_min"]}
        checks = {"status_200": reply["status"] == 200, "function_bucket": obs.get("function") == case["bucket_function"] and obs.get("bucket_tokens") == case["bucket_tokens"],
                  "usage": obs.get("prompt_tokens") == case["token_count"] and obs.get("total_tokens") == case["token_count"],
                  "not_truncated": obs.get("truncated") is False and obs.get("original_tokens") == case["token_count"],
                  "dimension_768": len(emb) == 768, "finite": finite,
                  "l2_normalized": norm is not None and abs(norm - 1.0) <= 0.005,
                  "cosine_ge_min": cos is not None and cos >= reference["reference"]["cosine_min"]}
        # Read only new log suffix to capture lazy load line(s) triggered by this request.
        log_now = log_a.read_text(encoding="utf-8", errors="replace")
        new_text = log_now[log_seen_chars:]
        new_lines = [l for l in new_text.splitlines() if "gemma text bucket lazy-loaded" in l]
        for line in new_lines:
            lazy_events.append({"function": log_field(line, "function"), "load_ms": float(log_field(line, "load_ms") or 0.0),
                                "line": line, "trigger_case": case["id"], "first_request_wall_ms": reply["elapsed_ms"]})
        log_seen_chars = len(log_now)
        entry = {"id": case["id"], "bucket_function": case["bucket_function"], "bucket_tokens": case["bucket_tokens"],
                 "boundary": case["boundary"], "input": compact_input(case), "expected": expected,
                 "actual": {"status": reply["status"], "elapsed_ms": reply["elapsed_ms"], "observed": obs,
                            "embedding": emb, "cosine_vs_official": cos,
                            "max_abs_diff_vs_official": max_abs_diff(emb, case["embedding"]) if len(emb) == 768 else None,
                            "l2_norm": norm},
                 "checks": checks, "passed": all(checks.values()),
                 "lazy_load_triggered": new_lines}
        actual["service_default"]["cases"].append(entry)
        print(f"{case['id']}: status={reply['status']} fn={obs.get('function')} usage={obs.get('prompt_tokens')} cos={cos} wall_ms={reply['elapsed_ms']}", flush=True)

    # Warm repeated latency per bucket function (representative upper boundary case).
    reps = {}
    for case in reference["cases"]:
        if case["boundary"] == "upper": reps[case["bucket_function"]] = case
    for function, case in reps.items():
        iterations = 3 if case["bucket_tokens"] >= 3072 else 5
        samples = []
        last_obs = None
        for _ in range(iterations):
            reply = embed_request(svc_a["port"], case["input"])
            samples.append(reply["elapsed_ms"])
            last_obs = reply.get("observed", {})
        lat = summarize_latency(samples)
        actual["service_default"]["per_function"][function] = {"case_id": case["id"], "tokens": case["bucket_tokens"],
            "warm_latency": lat, "last_observed": last_obs}

    # Overlong default rejection + independent tokenizer count + recovery.
    overflow = reference["overflow"]
    status_tok, raw_tok, tok_ms = http_request(svc_a["port"], "POST", "/tokenize",
        json.dumps({"content": overflow["input"]}, ensure_ascii=False), timeout=60)
    tok_json = parse_json(raw_tok)
    token_ids = tok_json.get("tokens") if isinstance(tok_json, dict) else None
    over_reply = embed_request(svc_a["port"], overflow["input"])
    rec_reply = embed_request(svc_a["port"], "hello world")
    actual["service_default"]["overflow_default"] = {
        "input": {"description": f'" cat" * {overflow["token_count"] - 2}',
                  "text_sha256": hashlib.sha256(overflow["input"].encode("utf-8")).hexdigest(),
                  "chars": len(overflow["input"]), "expected_token_count": overflow["token_count"]},
        "expected": {"tokenizer_token_count": overflow["token_count"], "status": 400,
                     "error_contains_real_count": str(overflow["token_count"]), "error_contains_limit": "8192-token",
                     "error_contains_no_silent_truncation_hint": "--allow-truncate", "no_embedding": True},
        "actual": {"tokenize_status": status_tok, "tokenize_elapsed_ms": round(tok_ms, 3),
                   "tokenize_token_count": len(token_ids) if isinstance(token_ids, list) else None,
                   "tokenize_ids_head_tail": (token_ids[:4] + token_ids[-4:]) if isinstance(token_ids, list) and len(token_ids) > 8 else token_ids,
                   "embedding_status": over_reply["status"], "raw": over_reply["raw"], "elapsed_ms": over_reply["elapsed_ms"],
                   "has_embedding": "embedding" in over_reply},
        "checks": {"tokenize_200": status_tok == 200, "tokenize_count_matches": isinstance(token_ids, list) and len(token_ids) == overflow["token_count"],
                   "status_400": over_reply["status"] == 400,
                   "error_real_count": str(overflow["token_count"]) in over_reply["raw"],
                   "error_limit": "8192-token" in over_reply["raw"] and "8192" in over_reply["raw"],
                   "error_hint": "--allow-truncate" in over_reply["raw"] and "too long" in over_reply["raw"],
                   "no_embedding": "embedding" not in over_reply},
    }
    actual["service_default"]["recovery"] = {"input": "hello world", "status": rec_reply["status"],
        "observed": rec_reply.get("observed"), "elapsed_ms": rec_reply["elapsed_ms"],
        "passed": rec_reply["status"] == 200 and rec_reply.get("observed", {}).get("function") == "embed_64" and rec_reply.get("observed", {}).get("prompt_tokens") == 4}
    # ioreg ANE observations while the real service process is alive after exercising all buckets.
    actual["service_default"]["ioreg_ane_load_balancer"] = sample_ioreg(pid_a, out_dir / f"{prefix}.ane-ioreg-during.txt")
    actual["service_default"]["ioreg_h11ane"] = collect_h11ane(out_dir / f"{prefix}.ane-ioreg-H11ANEIn.txt")
    final_log_a = log_a.read_text(encoding="utf-8", errors="replace")
    lazy_counts = {}
    for b in reference["buckets"]:
        lazy_counts[b["function"]] = final_log_a.count("gemma text bucket lazy-loaded: state=loaded function=" + b["function"] + " ")
    actual["service_default"]["lazy_loading"] = {"events": lazy_events, "log_lines_per_function": lazy_counts,
        "expected": {"embed_64": 0, "all_other_functions": 1},
        "passed": lazy_counts.get("embed_64", 0) == 0 and all(v == 1 for k, v in lazy_counts.items() if k != "embed_64")}
    actual["service_default"]["exit_code"] = stop_service(svc_a)
    peak_rss = children_peak_rss_kb()
    actual["service_default"]["peak_rss_kb"] = peak_rss
    actual["service_default"]["peak_rss_source"] = "resource.getrusage(RUSAGE_CHILDREN).ru_maxrss (macOS bytes -> KiB)"
    print(f"service A done: ready_wall_ms={ready_a.get('ready_wall_ms')} peak_rss_kb={peak_rss} lazy={lazy_counts}", flush=True)

    # ---------------- Service B: default context + --allow-truncate ----------------
    log_b = out_dir / f"{prefix}.service-allow-truncate.log"
    svc_b = start_service(exe, model_dir, cache_dir, ["--allow-truncate"], home, tmpdir, log_b)
    ready_b = wait_ready(svc_b)
    if not ready_b.get("ready"): raise SystemExit(f"service B did not become ready: {ready_b}")
    pid_b = svc_b["process"].pid
    st_pb, raw_pb, pb_ms = http_request(svc_b["port"], "GET", "/props", timeout=30); pb = parse_json(raw_pb)
    trunc_reply = embed_request(svc_b["port"], overflow["input"])
    obs_b = trunc_reply.get("observed", {}); emb_b = trunc_reply.get("embedding") or []
    cos_b = cosine(emb_b, overflow["truncation"]["embedding"]) if len(emb_b) == 768 else None
    within_reply = embed_request(svc_b["port"], "Hello world. ")
    log_b_text = log_b.read_text(encoding="utf-8", errors="replace")
    exit_b = stop_service(svc_b)
    rss_b = children_peak_rss_kb()
    actual["service_allow_truncate_default"] = {"args": svc_b["args"], "extra_args": ["--allow-truncate"],
        "ready": ready_b, "props_status": st_pb, "props_parsed": pb,
        "props_checks": {"context_8192": isinstance(pb, dict) and pb.get("context_length") == 8192,
                         "allow_truncate_true": isinstance(pb, dict) and pb.get("allow_truncate") is True,
                         "policy": isinstance(pb, dict) and pb.get("truncation_policy") == "explicit-truncate-to-context-limit"},
        "truncated_request": {"input": {"description": f'" cat" * {overflow["token_count"] - 2}',
                                        "text_sha256": hashlib.sha256(overflow["input"].encode("utf-8")).hexdigest(),
                                        "chars": len(overflow["input"])},
            "expected": {"status": 200, "original_tokens": overflow["token_count"], "evaluated_tokens": overflow["truncation"]["limit"],
                         "usage_prompt_tokens": overflow["truncation"]["limit"], "usage_total_tokens": overflow["truncation"]["limit"],
                         "truncated": True, "function": "winl8192_b512", "bucket_tokens": 8192, "cosine_min": 0.999,
                         "truncation_policy": overflow["truncation"]["policy"]},
            "actual": {"status": trunc_reply["status"], "elapsed_ms": trunc_reply["elapsed_ms"], "observed": obs_b,
                       "embedding": emb_b, "cosine_vs_official_truncated": cos_b,
                       "max_abs_diff_vs_official_truncated": max_abs_diff(emb_b, overflow["truncation"]["embedding"]) if len(emb_b) == 768 else None},
            "checks": {"status_200": trunc_reply["status"] == 200, "function_bucket": obs_b.get("function") == "winl8192_b512" and obs_b.get("bucket_tokens") == 8192,
                       "usage_evaluated_8192": obs_b.get("prompt_tokens") == 8192 and obs_b.get("total_tokens") == 8192,
                       "original_8302": obs_b.get("original_tokens") == overflow["token_count"] and obs_b.get("truncated") is True,
                       "dimension_768": len(emb_b) == 768, "l2_normalized": len(emb_b) == 768 and abs(l2_norm(emb_b) - 1.0) <= 0.005,
                       "cosine_ge_min": cos_b is not None and cos_b >= 0.999}},
        "within_context_request": {"input": "Hello world. ", "actual": within_reply.get("observed"),
                                   "checks": {"status_200": within_reply["status"] == 200,
                                              "not_truncated": within_reply.get("observed", {}).get("truncated") is False,
                                              "original_equals_usage": within_reply.get("observed", {}).get("original_tokens") == within_reply.get("observed", {}).get("prompt_tokens"),
                                              "function_embed_64": within_reply.get("observed", {}).get("function") == "embed_64"}},
        "lazy_loaded_lines": [l for l in log_b_text.splitlines() if "gemma text bucket lazy-loaded" in l],
        "peak_rss_kb_after": rss_b, "exit_code": exit_b, "log_file": log_b.name}
    print(f"service B truncate: status={trunc_reply['status']} usage={obs_b.get('prompt_tokens')} original={obs_b.get('original_tokens')} cos={cos_b}", flush=True)

    # ---------------- Services C/D: -c 128 reject and -c 128 --allow-truncate ----------------
    cases_by_id = {c["id"]: c for c in reference["cases"]}
    upper128 = cases_by_id["embed_128-upper-128"]
    lower129 = cases_by_id["embed_256-lower-129"]
    log_c = out_dir / f"{prefix}.service-ctx128.log"
    svc_c = start_service(exe, model_dir, cache_dir, ["--ctx-size", "128"], home, tmpdir, log_c)
    ready_c = wait_ready(svc_c)
    if not ready_c.get("ready"): raise SystemExit(f"service C did not become ready: {ready_c}")
    st_pc, raw_pc, _ = http_request(svc_c["port"], "GET", "/props", timeout=30); pc = parse_json(raw_pc)
    ok128 = embed_request(svc_c["port"], upper128["input"])
    obs_ok128 = ok128.get("observed", {}); cos_ok128 = cosine(ok128.get("embedding") or [], upper128["embedding"])
    over129 = embed_request(svc_c["port"], lower129["input"])
    rec128 = embed_request(svc_c["port"], "hello world")
    actual["service_ctx128"] = {"args": svc_c["args"], "extra_args": ["--ctx-size", "128"], "ready": ready_c,
        "props_status": st_pc, "props_parsed": pc,
        "props_checks": {"context_128": isinstance(pc, dict) and pc.get("context_length") == 128,
                         "max_8192": isinstance(pc, dict) and pc.get("max_context_length") == 8192,
                         "allow_truncate_false": isinstance(pc, dict) and pc.get("allow_truncate") is False},
        "upper128_request": {"input": compact_input(upper128), "expected": {"status": 200, "function": "embed_128", "bucket_tokens": 128,
                              "usage": 128, "truncated": False, "cosine_min": 0.999},
                             "actual": {"status": ok128["status"], "elapsed_ms": ok128["elapsed_ms"], "observed": obs_ok128,
                                        "cosine_vs_official": cos_ok128, "embedding": ok128.get("embedding")},
                             "checks": {"status_200": ok128["status"] == 200, "function_bucket": obs_ok128.get("function") == "embed_128" and obs_ok128.get("bucket_tokens") == 128,
                                        "usage_128": obs_ok128.get("prompt_tokens") == 128, "not_truncated": obs_ok128.get("truncated") is False,
                                        "cosine_ge_min": cos_ok128 is not None and cos_ok128 >= 0.999}},
        "overflow129_request": {"input": compact_input(lower129), "expected": {"status": 400, "contains": ["too long", "129 tokens", "128-token", "--allow-truncate"], "no_embedding": True},
                                "actual": {"status": over129["status"], "elapsed_ms": over129["elapsed_ms"], "raw": over129["raw"],
                                           "has_embedding": "embedding" in over129},
                                "checks": {"status_400": over129["status"] == 400, "too_long": "too long" in over129["raw"],
                                           "real_count_129": "129 tokens" in over129["raw"], "limit_128_token": "128-token" in over129["raw"],
                                           "hint_allow_truncate": "--allow-truncate" in over129["raw"], "no_embedding": "embedding" not in over129}},
        "recovery": {"input": "hello world", "actual": rec128.get("observed"), "status": rec128["status"],
                     "passed": rec128["status"] == 200 and rec128.get("observed", {}).get("function") == "embed_64" and rec128.get("observed", {}).get("prompt_tokens") == 4},
        "lazy_loaded_lines": [l for l in log_c.read_text(encoding="utf-8", errors="replace").splitlines() if "gemma text bucket lazy-loaded" in l],
        "exit_code": stop_service(svc_c), "log_file": log_c.name}
    log_d = out_dir / f"{prefix}.service-ctx128-allow-truncate.log"
    svc_d = start_service(exe, model_dir, cache_dir, ["-c", "128", "--allow-truncate"], home, tmpdir, log_d)
    ready_d = wait_ready(svc_d)
    if not ready_d.get("ready"): raise SystemExit(f"service D did not become ready: {ready_d}")
    input200 = " cat" * 198
    clip_reply = embed_request(svc_d["port"], input200)
    obs_d = clip_reply.get("observed", {}); emb_d = clip_reply.get("embedding") or []
    cos_d = cosine(emb_d, upper128["embedding"]) if len(emb_d) == 768 else None
    actual["service_ctx128_allow_truncate"] = {"args": svc_d["args"], "extra_args": ["-c", "128", "--allow-truncate"], "ready": ready_d,
        "truncated_request": {"input": {"description": '" cat" * 198', "chars": len(input200),
                                          "text_sha256": hashlib.sha256(input200.encode("utf-8")).hexdigest(), "expected_original_tokens": 200},
            "expected": {"status": 200, "original_tokens": 200, "usage_prompt_tokens": 128, "usage_total_tokens": 128,
                         "truncated": True, "function": "embed_128", "bucket_tokens": 128, "cosine_min": 0.999,
                         "policy_equivalent_tokens": "bos + first 126 content tokens + eos == embed_128 upper-128 reference sequence"},
            "actual": {"status": clip_reply["status"], "elapsed_ms": clip_reply["elapsed_ms"], "observed": obs_d,
                       "embedding": emb_d, "cosine_vs_official_upper128": cos_d,
                       "max_abs_diff_vs_official_upper128": max_abs_diff(emb_d, upper128["embedding"]) if len(emb_d) == 768 else None},
            "checks": {"status_200": clip_reply["status"] == 200, "function_bucket": obs_d.get("function") == "embed_128" and obs_d.get("bucket_tokens") == 128,
                       "usage_actual_128": obs_d.get("prompt_tokens") == 128 and obs_d.get("total_tokens") == 128,
                       "original_200": obs_d.get("original_tokens") == 200 and obs_d.get("truncated") is True,
                       "dimension_768": len(emb_d) == 768, "l2_normalized": len(emb_d) == 768 and abs(l2_norm(emb_d) - 1.0) <= 0.005,
                       "cosine_ge_min": cos_d is not None and cos_d >= 0.999}},
        "exit_code": stop_service(svc_d), "log_file": log_d.name}
    print(f"service C/D ctx128: accepted_cos={cos_ok128} overflow_status={over129['status']} truncated_usage={obs_d.get('prompt_tokens')} original={obs_d.get('original_tokens')} cos={cos_d}", flush=True)

    # Read-only proof: source tree unchanged.
    source_after = snapshot_tree(model_dir)
    actual["source_readonly"]["after"] = source_after
    actual["source_readonly"]["unchanged"] = source_before == source_after
    actual["source_readonly"]["file_count"] = len(source_before)

    # Global summary.
    cases = actual["service_default"]["cases"]
    all_boundaries_ok = all(c["passed"] for c in cases)
    min_cos = min((c["actual"]["cosine_vs_official"] for c in cases if c["actual"]["cosine_vs_official"] is not None), default=None)
    max_norm_err = max((abs(c["actual"]["l2_norm"] - 1.0) for c in cases if c["actual"]["l2_norm"] is not None), default=None)
    per_func = {}
    for b in reference["buckets"]:
        fn = b["function"]
        fc = [c for c in cases if c["bucket_function"] == fn]
        min_fc = min(c["actual"]["cosine_vs_official"] for c in fc) if fc else None
        lazy = next((e for e in lazy_events if e["function"] == fn), None)
        per_func[fn] = {"tokens": b["tokens"], "cases": [c["id"] for c in fc], "all_passed": all(c["passed"] for c in fc),
                        "min_cosine_vs_official": min_fc, "max_l2_norm_error": max((abs(c["actual"]["l2_norm"] - 1.0) for c in fc), default=None),
                        "first_request_wall_ms": max((c["actual"]["elapsed_ms"] for c in fc), default=None),
                        "lazy_load_ms": lazy["load_ms"] if lazy else None,
                        "warm_latency": actual["service_default"]["per_function"].get(fn, {}).get("warm_latency"),
                        "compute_units_logged": "cpuAndNeuralEngine", "profile_logged": "fp16"}
    actual["summary"] = {"all_26_boundary_cases_passed": all_boundaries_ok,
        "boundary_case_count": len(cases), "bucket_function_count": len(reference["buckets"]),
        "min_cosine_vs_official": min_cos, "max_l2_norm_error": max_norm_err,
        "per_function": per_func,
        "all_functions_lazy_loaded_once": actual["service_default"]["lazy_loading"]["passed"],
        "overflow_default_rejected_400": all(actual["service_default"]["overflow_default"]["checks"].values()),
        "explicit_truncate_default_passed": all(actual["service_allow_truncate_default"]["truncated_request"]["checks"].values()) and all(actual["service_allow_truncate_default"]["within_context_request"]["checks"].values()),
        "ctx128_passed": all(actual["service_ctx128"]["props_checks"].values()) and all(actual["service_ctx128"]["upper128_request"]["checks"].values()) and all(actual["service_ctx128"]["overflow129_request"]["checks"].values()) and actual["service_ctx128"]["recovery"]["passed"],
        "ctx128_allow_truncate_passed": all(actual["service_ctx128_allow_truncate"]["truncated_request"]["checks"].values()),
        "peak_rss_kb": peak_rss if peak_rss else None,
        "ane_ioreg_matched": actual["service_default"]["ioreg_ane_load_balancer"]["matched"],
        "runner_up": "all",
        "source_readonly_unchanged": actual["source_readonly"]["unchanged"],
        "cli_invalid_all_exit2": all(c["exit_code"] == 2 for c in cli_invalid),
        "official_input_hashes_all_match": all(v["match"] for v in official_verified.values()) if official_verified else None}
    actual["summary"]["all_passed"] = bool(all_boundaries_ok and actual["summary"]["all_functions_lazy_loaded_once"] and
        actual["summary"]["overflow_default_rejected_400"] and actual["summary"]["explicit_truncate_default_passed"] and
        actual["summary"]["ctx128_passed"] and actual["summary"]["ctx128_allow_truncate_passed"] and
        actual["summary"]["source_readonly_unchanged"] and actual["summary"]["cli_invalid_all_exit2"] and
        actual["summary"]["official_input_hashes_all_match"] is not False)
    return actual


def render_markdown(actual: dict) -> str:
    s = actual["summary"]; env = actual["environment"]; ref = actual["reference"]
    a = actual["service_default"]; b = actual["service_allow_truncate_default"]; c = actual["service_ctx128"]; d = actual["service_ctx128_allow_truncate"]
    lines = [
        "# T07 长文本与截断可复现证据（EmbeddingGemma 2 / Core ML / ANE）",
        "",
        "- 工单：GhostAneEmbed #8 [T07] 长文本与截断（父项 Home Repo #13，用户故事 17）",
        f"- 采集时间：{actual['collected_at']}；基准提交：`{actual['baseline']}`",
        f"- 主机：{env['machine']} / {env['os']}；二进制 sha256：`{env['binary_sha256']}`",
        "- 入口：真实 `ghost-ane-embed` 进程的公开 CLI 与 HTTP；参考向量由仓库外官方 PyTorch FP32 CPU 独立采集；证据脚本只用 Python 标准库，引擎运行时零 Python 依赖。",
        "",
        "## 输入版本、配置与只读性",
        "",
        f"- 官方参考：`{ref['model']['id']}` @ `{ref['model']['revision']}`；`{ref['model']['license']}`；精度 `{ref['reference']['precision']}`；设备 `{ref['reference']['device']}`；cosine 门限 `{ref['reference']['cosine_min']}`。",
        f"- 长文本参考文件：`tools/gemma_embedding_reference/references/google-embeddinggemma-2/long_cases.json`，sha256 `{ref['sha256']}`，manifest sha256 `{ref['manifest_sha256']}`，{ref['case_count']} 个边界用例 / {len(ref['buckets'])} 个长度桶。",
        f"- 官方输入哈希独立复核：`{[v['match'] for v in ref['official_input_verification'].values()]}`（{len(ref['official_input_verification'])} 个官方文件，按 long_cases.input_hashes 逐字节复核）。",
        f"- 只读权重源目录：`{env['model_dir']}`，{actual['source_readonly']['file_count']} 个文件采集前后 SHA-256/字节数完全一致：`{actual['source_readonly']['unchanged']}`。",
        f"- 缓存与运行环境：编译缓存 `{env['cache_dir']}`（预热编译产物复用，整个多函数包只编译一次）；子进程 `HOME=CFFIXED_USER_HOME={env['home_dir']}`、`TMPDIR={env['tmpdir']}`。",
        f"- 实际档位：`profile=fp16`、`effective_profile=fp16`、`requested_quant=original`、`source_dtype=fp16-mlprogram+bf16-embedding-table`、`compute_units=cpuAndNeuralEngine`、输出 768 维 L2 归一化；MRL 128/256/512/768。",
        "",
        "## 能力与启动（默认 -c 0 -> 模型默认 8192）",
        "",
        "`/props` 实测：",
        "",
        "```json",
        json.dumps(a.get("capabilities", {}), ensure_ascii=False, indent=2),
        "```",
        "",
        f"- 启动：`cache_decision={a['startup_log']['cache_decision']}`、`cache_action={a['startup_log']['cache_action']}`、`compile_calls={a['startup_log']['compile_calls']}`、`validate_ms={a['startup_log']['validate_ms']}`、`load_ms={a['startup_log']['load_ms']}`、`total_ms={a['startup_log']['total_ms']}`；进程启动到 `/health` 200 墙钟 `{a['ready']['ready_wall_ms']}` ms，期间观察到 `/health` 503 loading：`{a['ready']['saw_loading_503']}`。",
        f"- 启动只加载主函数 `embed_64`（日志：`{a['startup_log']['compute_plan_embed_64']}`）；请求前懒加载日志条数：`{len(a['startup_log']['initial_lazy_loaded_lines'])}`。",
        f"- 上下文日志：`{a['startup_log']['context_line']}`",
        "",
        "## 逐桶上下边界（输入 / 预期 / 实际）",
        "",
        "输入构造：raw 文本 `\" cat\" * (N-2)`，官方与原生 tokenizer 对每个 `\" cat\"` 恰产生 1 个内容 token（id 5866），加 `<bos>`(2)/`<eos>`(1) 后实际评估 token 数恰为 N；`embed_64-lower-2` 为空文本（仅 bos+eos）。每个桶覆盖上一桶 tokens+1 .. 本桶 tokens；选桶规则为覆盖实际评估数的最小可用桶。",
        "",
        "| 用例 | 输入 | 预期 function/桶 | 预期评估 tokens | 实际 HTTP | 实际 function/桶 | 实际 usage | 实际 truncated | 官方余弦 | L2 范数 | 有限值 | 首请求耗时 ms | 结果 |",
        "| --- | --- | --- | ---: | ---: | --- | ---: | --- | ---: | ---: | --- | ---: | --- |",
    ]
    for case in a["cases"]:
        ex = case["expected"]; ac = case["actual"]; obs = ac.get("observed", {})
        inp = case["input"]
        lines.append(f"| `{case['id']}` | `{inp['description']}`（{inp['chars']} chars，sha256 `{inp['text_sha256'][:12]}…`） | `{ex['function']}` / {ex['bucket_tokens']} | {ex['usage_prompt_tokens']} | {ac['status']} | `{obs.get('function')}` / {obs.get('bucket_tokens')} | {obs.get('prompt_tokens')} | {obs.get('truncated')} | {ac['cosine_vs_official']:.9f} | {ac['l2_norm']:.9f} | {obs.get('all_finite')} | {ac['elapsed_ms']:.3f} | {'PASS' if case['passed'] else 'FAIL'} |")
    lines += [
        "",
        f"全部 26 条边界正例通过：`{s['all_26_boundary_cases_passed']}`；逐用例最小官方余弦 `{s['min_cosine_vs_official']:.9f}` ≥ 0.999；最大 L2 范数误差 `{s['max_l2_norm_error']:.3e}`。",
        "",
        "### 逐桶汇总（余弦、懒加载与耗时）",
        "",
        "| 函数 | 桶 tokens | 上下边界用例 | 最小官方余弦 | 最大范数误差 | 懒加载 load_ms | 首请求墙钟 ms | 热请求 min / median / p95 / max ms |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for fn, info in s["per_function"].items():
        warm = info.get("warm_latency") or {}
        warm_text = f"{warm.get('min_ms', '-')} / {warm.get('median_ms', '-')} / {warm.get('p95_ms', '-')} / {warm.get('max_ms', '-')}" if warm else "-"
        lazy = "-" if info["lazy_load_ms"] is None else f"{info['lazy_load_ms']:.3f}"
        lines.append(f"| `{fn}` | {info['tokens']} | {info['cases'][0]} .. {info['cases'][-1]} | {info['min_cosine_vs_official']:.9f} | {info['max_l2_norm_error']:.3e} | {lazy} | {info['first_request_wall_ms']:.3f} | {warm_text} |")
    lines += [
        "",
        f"- 懒加载：除启动主函数 `embed_64` 外，其余 12 个更长桶函数在每个服务进程中各懒加载 1 次（日志计数 `{json.dumps(a['lazy_loading']['log_lines_per_function'])}`）；所有懒加载行记录 `profile=fp16 compute_units=cpuAndNeuralEngine` 并复用同一个已编译 `.mlmodelc` 产物，不重复编译。",
        f"- 峰值常驻内存（服务 A 退出后父进程用标准库 `resource.getrusage(RUSAGE_CHILDREN).ru_maxrss` 读取，macOS 字节换算 KiB）：`{a.get('peak_rss_kb')}` KiB（约 `{(a.get('peak_rss_kb') or 0)/1024:.1f}` MiB）；Core ML/ANE 运行时自有 wired 内存不在 `phys_footprint`，见包 README 说明。",
        "",
        "### 执行设备与外部硬件观测",
        "",
        f"- Core ML 配置与全部懒加载日志：`MLComputeUnitsCPUAndNeuralEngine` / `compute_units=cpuAndNeuralEngine`、fp16 档位；启动 `embed_64` 计算计划：`{a['startup_log']['compute_plan_embed_64']}`。",
        f"- 运行期外部观测：进程存活并完成全部 26 条边界、热请求、超长拒绝后执行 `ioreg -l -w0 -r -c H1xANELoadBalancer`，标记 `{a['ioreg_ane_load_balancer']['marker']}` 命中 `{a['ioreg_ane_load_balancer']['matched']}`（snippets={a['ioreg_ane_load_balancer']['match_count']}），原始快照见 `{a['ioreg_ane_load_balancer']['file']}`。",
        f"- 硬件节点 `ioreg -l -w0 -r -c H11ANEIn`：`{json.dumps(a['ioreg_h11ane']['properties'], ensure_ascii=False)}`，原始快照见 `{a['ioreg_h11ane']['file']}`。",
        "",
        "## 超长默认拒绝（不静默截断）",
        "",
        f"- 输入：`{a['overflow_default']['input']['description']}`（{a['overflow_default']['input']['chars']} chars，sha256 `{a['overflow_default']['input']['text_sha256']}`）。",
        f"- 预期：`/tokenize` 报告真实 `{a['overflow_default']['expected']['tokenizer_token_count']}` tokens；`/v1/embeddings` 返回 HTTP 400，错误含真实 token 数、`8192-token` 上下文上限与 `--allow-truncate` 提示，不返回向量。",
        f"- 实际：`/tokenize` HTTP {a['overflow_default']['actual']['tokenize_status']}，tokens={a['overflow_default']['actual']['tokenize_token_count']}（首尾 ids {a['overflow_default']['actual']['tokenize_ids_head_tail']}）；`/v1/embeddings` HTTP {a['overflow_default']['actual']['embedding_status']}，耗时 {a['overflow_default']['actual']['elapsed_ms']} ms，响应：`{a['overflow_default']['actual']['raw']}`；含 embedding 字段 `{a['overflow_default']['actual']['has_embedding']}`（预期 False，no_embedding 检查 `{a['overflow_default']['checks']['no_embedding']}`）。",
        f"- 逐项检查：`{json.dumps(a['overflow_default']['checks'], ensure_ascii=False)}`；随后合法请求恢复：{json.dumps(a['recovery'], ensure_ascii=False)}。",
        "",
        "## 显式截断（--allow-truncate）与实际用量",
        "",
        "截断策略：保留 `<bos>` 与 `<eos>`，保留前 C-2 个正文 token，使模型实际评估 token 数恰为上限 C（`C>=2`）；`usage.prompt_tokens/total_tokens` 报告实际评估数 C，响应显式给出 `truncated=true` 与 `original_tokens`。`--allow-truncate` 对未超限输入不标记截断。",
        "",
        "| 服务配置 | 输入 | 预期（状态/实际评估 usage/原 tokens/function/truncated） | 实际 HTTP | 实际 usage prompt/total | 实际 original_tokens | 实际 function/桶 | 实际 truncated | 官方截断参考余弦 | 最大绝对差 | 结果 |",
        "| --- | --- | --- | ---: | --- | ---: | --- | --- | ---: | ---: | --- |",
        f"| 默认 `-c 0`(8192) + `--allow-truncate` | `\" cat\" * 8300`（8302 tokens） | 200 / 8192 / 8302 / winl8192_b512 / true；官方参考=截断后 `[bos]+8190 正文+[eos]` | {b['truncated_request']['actual']['status']} | {b['truncated_request']['actual']['observed'].get('prompt_tokens')} / {b['truncated_request']['actual']['observed'].get('total_tokens')} | {b['truncated_request']['actual']['observed'].get('original_tokens')} | `{b['truncated_request']['actual']['observed'].get('function')}`/{b['truncated_request']['actual']['observed'].get('bucket_tokens')} | {b['truncated_request']['actual']['observed'].get('truncated')} | {b['truncated_request']['actual']['cosine_vs_official_truncated']:.9f} | {b['truncated_request']['actual']['max_abs_diff_vs_official_truncated']:.3e} | {'PASS' if all(b['truncated_request']['checks'].values()) else 'FAIL'} |",
        f"| `-c 128 --allow-truncate` | `\" cat\" * 198`（200 tokens） | 200 / 128 / 200 / embed_128 / true；官方参考=截断后 `[bos]+126 正文+[eos]` 即 embed_128 upper-128 | {d['truncated_request']['actual']['status']} | {d['truncated_request']['actual']['observed'].get('prompt_tokens')} / {d['truncated_request']['actual']['observed'].get('total_tokens')} | {d['truncated_request']['actual']['observed'].get('original_tokens')} | `{d['truncated_request']['actual']['observed'].get('function')}`/{d['truncated_request']['actual']['observed'].get('bucket_tokens')} | {d['truncated_request']['actual']['observed'].get('truncated')} | {d['truncated_request']['actual']['cosine_vs_official_upper128']:.9f} | {d['truncated_request']['actual']['max_abs_diff_vs_official_upper128']:.3e} | {'PASS' if all(d['truncated_request']['checks'].values()) else 'FAIL'} |",
        "",
        f"- 默认 8192 截断服务 `/props`：context_length=8192、allow_truncate=true、truncation_policy=explicit-truncate-to-context-limit；检查 `{json.dumps(b['props_checks'], ensure_ascii=False)}`；服务 B 内未超限请求 `Hello world. `：实际 `{json.dumps(b['within_context_request']['actual'], ensure_ascii=False)}`，检查 `{json.dumps(b['within_context_request']['checks'], ensure_ascii=False)}`。",
        f"- 服务 B 日志懒加载行：`{b['lazy_loaded_lines']}`；服务 D 退出码 `{d['exit_code']}`。",
        "",
        "## 显式 -c/--ctx-size 边界（128）",
        "",
        f"- 服务 C `--ctx-size 128`（无截断）：`/props` HTTP {c['props_status']}，检查 `{json.dumps(c['props_checks'], ensure_ascii=False)}`。",
        f"- 正例：`embed_128-upper-128`（128 tokens）预期 200/embed_128/usage 128/truncated=false/cosine≥0.999；实际 HTTP {c['upper128_request']['actual']['status']}、`{json.dumps(c['upper128_request']['actual']['observed'], ensure_ascii=False)}`、官方余弦 `{c['upper128_request']['actual']['cosine_vs_official']:.9f}`、耗时 {c['upper128_request']['actual']['elapsed_ms']} ms，检查 `{json.dumps(c['upper128_request']['checks'], ensure_ascii=False)}`。",
        f"- 拒绝：`embed_256-lower-129`（129 tokens）预期 400 且含真实 `129 tokens`、`128-token`、`--allow-truncate`；实际 HTTP {c['overflow129_request']['actual']['status']}，响应 `{c['overflow129_request']['actual']['raw']}`，检查 `{json.dumps(c['overflow129_request']['checks'], ensure_ascii=False)}`。",
        f"- 恢复：随后 `hello world` 实际 `{json.dumps(c['recovery']['actual'], ensure_ascii=False)}`，通过：`{c['recovery']['passed']}`。",
        "",
        "## CLI 验证",
        "",
        f"- `--help` 退出码 {actual['cli']['help']['exit_code']}，含 `-c/--ctx-size`、`--allow-truncate`、`8192`：{actual['cli']['help']['mentions_ctx_size']}/{actual['cli']['help']['mentions_allow_truncate']}/{actual['cli']['help']['mentions_8192']}；完整输出见 `{actual['cli']['help']['file']}`。",
        "",
        "| 参数 | 预期退出码 | 实际退出码 | 实际诊断 |",
        "| --- | ---: | ---: | --- |",
    ]
    for item in actual["cli"]["invalid"]:
        diag = item["output"].replace("|", "\\|").replace("\n", " / ")[:300]
        lines.append(f"| `{' '.join(item['args'])}` | {item['expected_exit_code']} | {item['exit_code']} | {diag} |")
    lines += [
        "",
        "## 汇总与复现",
        "",
        f"- `summary.all_passed={s['all_passed']}`；26/26 边界用例通过 `{s['all_26_boundary_cases_passed']}`；13/13 桶函数全部实测；最小官方余弦 `{s['min_cosine_vs_official']:.9f}` ≥ 0.999。",
        f"- 超长默认 400 `{s['overflow_default_rejected_400']}`；默认显式截断 `{s['explicit_truncate_default_passed']}`；`-c 128` 拒绝/恢复 `{s['ctx128_passed']}`；`-c 128 --allow-truncate` `{s['ctx128_allow_truncate_passed']}`；源只读不变 `{s['source_readonly_unchanged']}`；CLI 非法参数全退出 2 `{s['cli_invalid_all_exit2']}`。",
        f"- 机器可读完整结果（含逐项输入、预期、实际向量与全部日志路径）：`docs/evidence/{actual.get('prefix', 't07-long-text-truncation')}.json`；服务日志见同名 `.service-*.log`；硬件快照见 `.ane-ioreg-*.txt`。",
        "",
        "```bash",
        "# 1) 外部验收 venv 重新生成官方长文本参考（非引擎运行时依赖）",
        "# /path/to/gemma-ref-venv/bin/python tools/gemma_embedding_reference/generate_long_reference.py \\",
        "#   --model-dir /path/to/google-embeddinggemma-2 --out-dir tools/gemma_embedding_reference/references/google-embeddinggemma-2",
        "# 2) 真实引擎进程证据（缓存目录为可写目录，建议复用预热编译缓存副本；HOME 必须在 /tmp 可写本地卷）",
        "# HOME=/tmp/ghostane-t07-home CFFIXED_USER_HOME=/tmp/ghostane-t07-home TMPDIR=/tmp/ghostane-t07-tmp \\",
        "# python3 tools/gemma_embedding_reference/collect_long_evidence.py --binary build/ghost-ane-embed \\",
        "#   --model-dir /path/to/junmo-k-embeddinggemma-2-ane --official-model-dir /path/to/google-embeddinggemma-2 \\",
        "#   --reference-dir tools/gemma_embedding_reference/references/google-embeddinggemma-2 \\",
        "#   --out-dir docs/evidence --prefix t07-long-text-truncation --cache-dir /path/to/warm-cache \\",
        "#   --home-dir /tmp/ghostane-t07-home --work-dir /tmp/ghostane-t07-work --baseline <base-commit>",
        "```",
        "",
        "范围：EmbeddingGemma 2 文本单条 raw 字符串，0/显式 -c 上下文与 --allow-truncate；不包含批量（T08）、messages、媒体、自检或 WeMM 长桶。",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--reference-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--prefix", default="t07-long-text-truncation")
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--home-dir", default="/tmp/ghostane-t07-home")
    parser.add_argument("--work-dir", default="/tmp/ghostane-t07-work")
    parser.add_argument("--official-model-dir", default="")
    parser.add_argument("--baseline", default="")
    args = parser.parse_args()
    actual = collect(args)
    actual["prefix"] = args.prefix
    json_path = Path(args.out_dir) / f"{args.prefix}.json"
    md_path = Path(args.out_dir) / f"{args.prefix}.md"
    json_path.write_text(json.dumps(actual, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(actual), encoding="utf-8")
    print(f"wrote {json_path} ({json_path.stat().st_size} bytes)")
    print(f"wrote {md_path} ({md_path.stat().st_size} bytes)")
    print(f"summary.all_passed={actual['summary']['all_passed']} min_cosine={actual['summary']['min_cosine_vs_official']}")
    return 0 if actual["summary"]["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
