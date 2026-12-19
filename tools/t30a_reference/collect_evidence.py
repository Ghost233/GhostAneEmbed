#!/usr/bin/env python3
"""External acceptance collector for T30a Core ML W8A8 (runtime zero Python).

Drives the real native ghost-ane-embed process through public CLI/HTTP, audits
the checked-in calibration against the conversion report and Core ML MLProgram
op counts (optional coremltools), compares official PyTorch FP32 reference
vectors, samples memory/latency/batch throughput, captures IOKit ANE
attribution, and records same-source fp16 and w8a16 comparisons.
"""
from __future__ import annotations
import argparse, ctypes, datetime, hashlib, json, os, platform, re, shutil, statistics, subprocess, sys, threading, time
sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "t28_reference"))
import collect_evidence as h

THRESHOLD = 0.995
MRL_DIMENSIONS = [128, 256, 512, 768]

class _RusageV0(ctypes.Structure):
    _fields_ = [("ri_uuid", ctypes.c_ubyte * 16), ("ri_user_time", ctypes.c_uint64), ("ri_system_time", ctypes.c_uint64),
                ("ri_pkg_idle_wkups", ctypes.c_uint64), ("ri_interrupt_wkups", ctypes.c_uint64), ("ri_pageins", ctypes.c_uint64),
                ("ri_wired_size", ctypes.c_uint64), ("ri_resident_size", ctypes.c_uint64), ("ri_phys_footprint", ctypes.c_uint64),
                ("ri_proc_start_abstime", ctypes.c_uint64), ("ri_proc_exit_abstime", ctypes.c_uint64)]

def process_memory(pid: int):
    try:
        lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
        lib.proc_pid_rusage.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        lib.proc_pid_rusage.restype = ctypes.c_int
        buf = _RusageV0()
        if lib.proc_pid_rusage(pid, 0, ctypes.byref(buf)) == 0:
            return {"rss_kib": int(buf.ri_resident_size // 1024), "phys_footprint_kib": int(buf.ri_phys_footprint // 1024)}
    except Exception:
        pass
    return {"rss_kib": None, "phys_footprint_kib": None}

def parse_json_obj(text):
    obj = h.parse_json(text)
    return obj

def dir_metrics(root: Path):
    result = {"files": 0, "bytes": 0, "by_suffix": {}, "weight_bin_bytes": 0, "model_mil_bytes": 0, "model_mlmodel_bytes": 0, "manifest_bytes": 0}
    if not root.exists():
        return result
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        size = p.stat().st_size
        result["files"] += 1
        result["bytes"] += size
        result["by_suffix"][p.name] = result["by_suffix"].get(p.name, 0) + size
        if p.name == "weight.bin": result["weight_bin_bytes"] += size
        if p.name == "model.mil": result["model_mil_bytes"] += size
        if p.name == "model.mlmodel": result["model_mlmodel_bytes"] += size
        if p.name == "manifest.json" and p.parent == root: result["manifest_bytes"] += size
    return result

def run_pack_only(exe: str, mode: str, model_dir: str, cache_dir: Path, home: str, tmpdir: str, log_path: Path, prefix: str):
    args = ["--pack-only", "-m", model_dir, "--ane-quant", mode, "--cache-dir", str(cache_dir)]
    r = h.run_cli(exe, args, timeout=1800.0, home=home, tmpdir=tmpdir)
    log_path.write_text(r["output"], encoding="utf-8")
    parsed = None
    text = r["output"]
    decoder = json.JSONDecoder()
    for idx, ch in enumerate(text):
        if ch != "{":
            continue
        try:
            obj, _end = decoder.raw_decode(text[idx:])
            if isinstance(obj, dict) and obj.get("mode") == "pack-only":
                parsed = obj
                break
        except Exception:
            continue
    result = {"mode": mode, "args": args[1:], "exit_code": r["exit_code"], "timed_out": r["timed_out"], "elapsed_ms": r["elapsed_ms"],
              "report": parsed, "log": str(log_path)}
    if parsed:
        entry = Path(str(parsed.get("cache_entry_dir", "")))
        result["entry_dir"] = str(entry)
        result["entry_bytes"] = dir_metrics(entry).get("bytes", 0)
        conv = Path(str(parsed.get("conversion_report_path", ""))) if parsed.get("conversion_report_path") else Path(str(parsed.get("cache_entry_dir", ""))) / "conversion_report.json"
        if conv.is_file():
            try:
                result["conversion_report"] = json.loads(conv.read_text(encoding="utf-8"))
            except Exception:
                pass
        manifest_path = Path(str(parsed.get("manifest_path", "")))
        if manifest_path.is_file():
            try:
                result["manifest"] = json.loads(manifest_path.read_text(encoding="utf-8"))
            except Exception:
                pass
    return result

def percentile(values, p):
    if not values: return None
    s = sorted(values)
    k = (len(s) - 1) * p
    lo = int(k); hi = min(lo + 1, len(s) - 1)
    frac = k - lo
    return s[lo] * (1 - frac) + s[hi] * frac

def observe_service(exe: str, mode: str, model_dir: str, cache_dir: Path, home: str, tmpdir: str, out_dir: Path, prefix: str,
                    ref_cases, mrl_cases, rounds: int, batch_size: int, batch_repeats: int, accuracy: bool, ioreg: bool):
    log_path = out_dir / f"{prefix}.{mode}.service.log"
    extra = ["--ane-quant", mode, "--metrics"]
    proc, port, started, log_file, argv = h.start_service(exe, model_dir, str(cache_dir), extra, home, tmpdir, log_path)
    memory_samples = []
    stop_sampler = threading.Event()
    def sampler():
        while not stop_sampler.is_set():
            if proc.poll() is not None: break
            m = process_memory(proc.pid); m["t_ms"] = (time.perf_counter() - started) * 1000.0
            memory_samples.append(m)
            time.sleep(0.04)
    th = threading.Thread(target=sampler, daemon=True); th.start()
    obs = {"mode": mode, "args": argv[1:], "port": port, "ready": False, "saw_loading_503": False, "loading_health_samples": 0,
           "loading_embedding_status": None, "first_health_status": None, "ready_wall_ms": None, "props": None, "models": None,
           "native": [], "mrl": [], "prop_responses": None}
    connect_deadline = time.perf_counter() + 40.0
    while time.perf_counter() < connect_deadline:
        if proc.poll() is not None: break
        if h.try_connect(port): break
        time.sleep(0.01)
    while time.perf_counter() - started < 600.0:
        status, body, _ = h.http_request(port, "GET", "/health", timeout=10.0)
        if obs["first_health_status"] is None and status != 0: obs["first_health_status"] = status
        if status == 503 and "loading" in body:
            obs["saw_loading_503"] = True; obs["loading_health_samples"] += 1
            if obs["loading_embedding_status"] is None:
                es, eb, _ = h.http_request(port, "POST", "/v1/embeddings", json.dumps({"input": "hello world"}), timeout=10.0)
                obs["loading_embedding_status"] = es
        if status == 200 and "ok" in body:
            obs["ready"] = True; obs["ready_wall_ms"] = (time.perf_counter() - started) * 1000.0; break
        if proc.poll() is not None: break
        time.sleep(0.02)
    if obs["ready"]:
        ps, pb, _ = h.http_request(port, "GET", "/props", timeout=60.0)
        ms, mb, _ = h.http_request(port, "GET", "/v1/models", timeout=60.0)
        obs["props_status"] = ps; obs["models_status"] = ms
        obs["props"] = parse_json_obj(pb); obs["models"] = parse_json_obj(mb)
        if accuracy:
            for c in ref_cases:
                rs, rb, elapsed = h.http_request(port, "POST", "/v1/embeddings", json.dumps({"input": c["input"]}, ensure_ascii=False), timeout=120.0)
                obs["native"].append({"id": c["id"], "input": c["input"], "status": rs, "elapsed_ms": elapsed, "response": parse_json_obj(rb)})
            for mc in mrl_cases:
                for dim in MRL_DIMENSIONS:
                    rs, rb, elapsed = h.http_request(port, "POST", "/v1/embeddings",
                                                     json.dumps({"input": mc["input"], "dimensions": dim}, ensure_ascii=False), timeout=120.0)
                    obs["mrl"].append({"id": mc["id"], "dimensions": dim, "status": rs, "elapsed_ms": elapsed, "response": parse_json_obj(rb)})
            # overlong rejection and recovery
            os_, ob, _ = h.http_request(port, "POST", "/v1/embeddings", json.dumps({"input": "a" * 600}), timeout=30.0)
            rr, rb, _ = h.http_request(port, "POST", "/v1/embeddings", json.dumps({"input": "hello world"}), timeout=30.0)
            obs["overflow"] = {"overlong_status": os_, "overlong_body": parse_json_obj(ob), "recovery_status": rr,
                               "recovery_ok": bool(parse_json_obj(rb) and len(parse_json_obj(rb).get("data", [])) == 1)}
        if ioreg:
            try:
                io = subprocess.run(["ioreg", "-l", "-w0", "-r", "-c", "H1xANELoadBalancer"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=30)
                raw = io.stdout
                (out_dir / f"{prefix}.ane-ioreg-during.{mode}.txt").write_text(raw, encoding="utf-8")
                pid_lines = [ln.strip() for ln in raw.splitlines() if re.search(r"IOUserClientCreator.*pid %d[, ]" % proc.pid, ln)]
                obs["ane_ioreg_matching_lines"] = len(pid_lines)
                obs["ane_ioreg_excerpt"] = pid_lines[:4]
            except Exception as exc:
                obs["ane_ioreg_error"] = str(exc)
        # latency single request
        lat = []
        for _ in range(rounds):
            s_, b_, ms_ = h.http_request(port, "POST", "/v1/embeddings", json.dumps({"input": "hello world"}), timeout=30.0)
            if s_ == 200:
                lat.append(ms_)
        obs["latency_ms"] = {"n": len(lat), "p50": percentile(lat, 0.50), "p95": percentile(lat, 0.95), "min": min(lat) if lat else None, "max": max(lat) if lat else None}
        texts = [c["input"] for c in ref_cases[:batch_size]]
        if len(texts) < batch_size:
            texts = (texts + ["The quick brown fox jumps over the lazy dog."] * batch_size)[:batch_size]
        thr = []
        for _ in range(batch_repeats):
            s_, b_, ms_ = h.http_request(port, "POST", "/v1/embeddings", json.dumps({"input": texts}, ensure_ascii=False), timeout=120.0)
            parsed = parse_json_obj(b_)
            if s_ == 200 and parsed and len(parsed.get("data", [])) == batch_size:
                thr.append({"elapsed_ms": ms_, "items_per_s": batch_size * 1000.0 / ms_,"prompt_tokens": parsed.get("usage", {}).get("prompt_tokens")})
        obs["batch"] = {"size": batch_size, "repeats": thr, "items_per_s_median": statistics.median([x["items_per_s"] for x in thr]) if thr else None}
    stop_sampler.set()
    obs["exit_code"] = h.stop_service(proc, log_file)
    th.join(timeout=2.0)
    obs["peak_rss_kib"] = max([m["rss_kib"] for m in memory_samples if m["rss_kib"] is not None] or [None], key=lambda x: x or -1)
    obs["peak_phys_footprint_kib"] = max([m["phys_footprint_kib"] for m in memory_samples if m["phys_footprint_kib"] is not None] or [None], key=lambda x: x or -1)
    obs["memory_sample_count"] = len(memory_samples)
    obs["stderr_log"] = log_path.read_text(encoding="utf-8")
    return obs

def eval_vectors(obs, ref_cases, threshold):
    refs = {c["id"]: c for c in ref_cases}
    rows = []
    for item in obs.get("native", []):
        resp = item.get("response") or {}
        emb = h.extract_embedding(resp)
        ref = refs[item["id"]]
        if emb is None: rows.append({"id": item["id"], "status": item["status"], "passed": False}); continue
        arr = np.asarray(emb, dtype=np.float64)
        finite = bool(np.all(np.isfinite(arr))); norm = h.l2_norm(emb) if finite else None
        cos = h.cosine(emb, ref["embedding"]) if finite and len(emb) == len(ref["embedding"]) else None
        mad = h.max_abs_diff(emb, ref["embedding"]) if finite and len(emb) == len(ref["embedding"]) else None
        passed = item["status"] == 200 and len(emb) == 768 and finite and abs(norm - 1.0) <= 1e-4 and cos is not None and cos >= threshold
        rows.append({"id": item["id"], "status": item["status"], "dimensions": len(emb), "finite": finite, "l2_norm": norm,
                     "official_cosine": cos, "max_abs_diff_vs_official": mad, "passed": passed})
    return rows

def eval_mrl(obs, mrl_cases, threshold):
    refs = {(c["id"], d): c["mrl_embeddings"][str(d)] for c in mrl_cases for d in MRL_DIMENSIONS}
    by_dim = {d: [] for d in MRL_DIMENSIONS}
    rows = []
    for item in obs.get("mrl", []):
        d = item["dimensions"]; resp = item.get("response") or {}; emb = h.extract_embedding(resp); ref = refs.get((item["id"], d))
        if emb is None or ref is None:
            rows.append({"id": item["id"], "dimensions": d, "status": item["status"], "passed": False}); continue
        arr = np.asarray(emb, dtype=np.float64); finite = bool(np.all(np.isfinite(arr))); norm = h.l2_norm(emb) if finite else None
        cos = h.cosine(emb, ref) if finite and len(emb) == d else None
        sig = resp.get("index_signature") if isinstance(resp, dict) else None
        passed = item["status"] == 200 and len(emb) == d and finite and abs(norm - 1.0) <= 1e-4 and cos is not None and cos >= threshold
        rows.append({"id": item["id"], "dimensions": d, "status": item["status"], "finite": finite, "l2_norm": norm,
                     "official_cosine": cos, "index_signature": sig, "passed": passed})
        by_dim[d].append({"cos": cos, "norm": norm, "finite": finite, "passed": passed, "sig": sig})
    summary = {}
    for d, items in by_dim.items():
        valid = [i for i in items if i["cos"] is not None]
        norm_devs = [abs(i["norm"] - 1.0) for i in items if i["norm"] is not None]
        summary[d] = {"count": len(items), "min_cosine": min([i["cos"] for i in valid]) if valid else None,
                      "max_norm_deviation": max(norm_devs) if norm_devs else None,
                      "finite": all(i["finite"] for i in items), "signature_values": sorted(set(i["sig"] for i in items if i["sig"])),
                      "passed": len(items) == len(mrl_cases) and all(i["passed"] for i in items)}
    return rows, summary

def fmt(x, digits=6):
    if x is None: return "n/a"
    if isinstance(x, float): return f"{x:.{digits}f}"
    return str(x)

def render_markdown(report):
    L = []
    L.append(f"# T30a Core ML · W8A8 证据（{report['collected_utc']}）")
    L.append("")
    L.append(f"- 引擎二进制：`{report['environment']['exe']}`；SHA-256 `{report['environment']['exe_sha256']}`")
    L.append(f"- 只读权重源：`{report['environment']['model_dir']}`（采集前后逐文件字节/mtime/SHA-256 不变：{report['source_unchanged']}）")
    L.append(f"- 机器/系统：{report['machine']} / {report['platform']}")
    L.append("- 运行时：ghost-ane-embed 原生进程零 Python 依赖；Python/numpy 仅用于外部采集、独立校准审计与官方 PyTorch 参考对照。")
    L.append("")
    L.append("## 实现口径与校准")
    c = report.get("calibration", {})
    L.append(f"- 档位：requested_quant=w8a8，effective_profile/profile=w8a8；权重：218 个线性/投影源张量按输出通道对称 int8 量化（fp16 scale=max_abs/127，zero_point=0，constexpr_affine_dequantize，同源复用权重解码）；报告 weight_precision=`{c.get('conversion_report_weight_precision')}`, weight_quantization=`{c.get('conversion_report_weight_quantization')}`。")
    L.append(f"- 激活：报告 activation_precision=`{c.get('conversion_report_activation_precision')}`, activation_quantization=`{c.get('conversion_report_activation_quantization')}`；在每个 int8 权重 linear 输入插入 MIL quantize(output_dtype=int8, zero_point=0) -> dequantize(fp16)，每输入通道(axis=-1) fp16 symmetric scale；规模 {c.get('report_activation_ops')}。")
    L.append(f"- 激活范围：{c.get('report_activation_scope')}")
    L.append(f"- 校准来源：{c.get('reference_file')}；官方 PyTorch FP32 forward，固定 corpus SHA-256 `{c.get('reference_corpus_sha256')}`，fp16 scale bits SHA-256 `{c.get('reference_scale_bits_sha256')}`；样本/边界见校准审计 `{c.get('checks')}`。")
    L.append(f"- 校准审计：reference={c.get('reference_scheme')}；report calibration={c.get('report_activation_calibration')}；权重方案={c.get('weight_scheme')}；manifest config={c.get('manifest_config')}。")
    L.append("")
    L.append("## 真实 CLI / HTTP 输入、预期与实际")
    L.append("")
    L.append("| 输入 | 预期 | 实际退出码/状态 | 实际摘要 | 判定 |")
    L.append("| --- | --- | ---: | --- | --- |")
    help_ = report["cli"]["help"]
    L.append(f"| `--help` | exit 0 且列出 w8a8/activation_quantization/per-input-channel/quantize(int8) | {help_['exit_code']} | { {k:v for k,v in help_.items() if k!='exit_code'} } | {'PASS' if report['checks'].get('cli_help') else 'FAIL'} |")
    for ck in report["cli"]["checks"]:
        L.append(f"| `{' '.join(ck['args'])}` | exit {ck['expected_exit']} 明确诊断 | {ck['actual_exit']} | {ck['diagnostic'][:180].replace('|',' ')} | {'PASS' if ck['passed'] else 'FAIL'} |")
    for m in report["modes"]:
        s = report["modes"][m]["service"]
        L.append(f"| 服务 `{m}` 加载期 | /health 503 loading；/v1/embeddings 503；就绪 200 | first={s.get('first_health_status')} loading_embed={s.get('loading_embedding_status')} ready={s.get('ready_health_status', 'ready' if s.get('ready') else None)} | ready_wall_ms={fmt(s.get('ready_wall_ms'),3)} | {'PASS' if s.get('ready') else 'FAIL'} |")
    w = report["modes"].get("w8a8", {})
    for r in w.get("native_eval", []):
        L.append(f"| w8a8 原生 `{r['id']}` | 200/768/L2=1/官方 cosine≥{report['threshold']} | {r.get('status')} | dim={r.get('dimensions')} norm={fmt(r.get('l2_norm'),9)} cosine={fmt(r.get('official_cosine'),9)} maxabs={fmt(r.get('max_abs_diff_vs_official'),9)} | {'PASS' if r.get('passed') else 'FAIL'} |")
    ov = w.get("overflow")
    if ov:
        L.append(f"| w8a8 超长 600 字符 | HTTP 400；随后合法请求 200 | {ov.get('overlong_status')} / {ov.get('recovery_status')} | recovery={ov.get('recovery_ok')} | {'PASS' if report['checks'].get('w8a8_overflow_recovery') else 'FAIL'} |")
    L.append("")
    L.append("## MRL 逐维 128/256/512/768")
    L.append("")
    L.append("| 维 | 用例 | 最小官方余弦 | 最大 L2 偏差 | 有限 | 签名等值 | 判定 |")
    L.append("| ---: | ---: | ---: | ---: | --- | --- | --- |")
    for d, v in (w.get("mrl_summary") or {}).items():
        L.append(f"| {d} | {v.get('count')} | {fmt(v.get('min_cosine'),9)} | {fmt(v.get('max_norm_deviation'),9)} | {v.get('finite')} | {len(v.get('signature_values') or []) == 1} | {'PASS' if v.get('passed') else 'FAIL'} |")
    L.append("")
    L.append("## 实际档位、签名、体积、速度与 ANE 归属")
    L.append("")
    L.append("| 模式 | ready_ms | 单条 p50/p95 ms | 批量 items/s 中位 | 峰值 RSS KiB | 峰值 phys_footprint KiB | ioreg ANE 匹配行 |")
    L.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for m, e in report["modes"].items():
        s = e["service"]; lat = s.get("latency_ms") or {}
        L.append(f"| {m} | {fmt(s.get('ready_wall_ms'),3)} | {fmt(lat.get('p50'),3)} / {fmt(lat.get('p95'),3)} | {fmt((s.get('batch') or {}).get('items_per_s_median'),3)} | {s.get('peak_rss_kib')} | {s.get('peak_phys_footprint_kib')} | {s.get('ane_ioreg_matching_lines')} |")
    L.append("")
    for m, e in report["modes"].items():
        p = e["service"].get("props_summary") or {}
        L.append(f"- `{m}` /props: requested_quant=`{p.get('requested_quant')}`, effective_profile=`{p.get('effective_profile')}`, profile=`{p.get('profile')}`, weight_precision=`{p.get('weight_precision')}`, activation_precision=`{p.get('activation_precision')}`, weight_quantization=`{p.get('weight_quantization')}`, activation_quantization=`{p.get('activation_quantization')}`, weight_conversion=`{p.get('weight_conversion')}`, index_signature=`{p.get('index_signature')}`。")
    for k, v in report.get("comparisons", {}).items():
        L.append(f"- 对照 `{k}`: {json.dumps(v, ensure_ascii=False)}")
    L.append("")
    L.append("## 汇总检查")
    L.append("")
    for k, v in report.get("checks", {}).items():
        L.append(f"- {k}: {v}")
    L.append(f"- all_passed={report.get('all_passed')}")
    L.append("")
    L.append("注意：延迟、批量吞吐、内存和 IOKit 归属为当前主机本次实测，不是跨机性能承诺；Core ML 编译计划/实际设备归属另见 /props 与 ioreg 快照。")
    return "\n".join(L) + "\n"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", required=True); ap.add_argument("--model-dir", required=True); ap.add_argument("--reference-dir", required=True)
    ap.add_argument("--cache-root", required=True); ap.add_argument("--out-dir", default="docs/evidence"); ap.add_argument("--prefix", default="t30a-coreml-w8a8")
    ap.add_argument("--incompatible-package", default=""); ap.add_argument("--wemm-dir", default=""); ap.add_argument("--already-quantized-source", default="")
    ap.add_argument("--rounds", type=int, default=30); ap.add_argument("--batch-size", type=int, default=8); ap.add_argument("--batch-repeats", type=int, default=5)
    ap.add_argument("--reuse-prepared", action="store_true")
    ap.add_argument("--modes", default="w8a8,fp16,w8a16")
    args = ap.parse_args()
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    ref_dir = Path(args.reference_dir)
    refs = json.loads((ref_dir / "cases.json").read_text(encoding="utf-8"))["cases"]
    mrl = json.loads((ref_dir / "mrl_cases.json").read_text(encoding="utf-8"))["cases"]
    model_dir = Path(args.model_dir)
    cache_root = Path(args.cache_root); cache_root.mkdir(parents=True, exist_ok=True)
    home = os.environ.get("HOME", "/tmp/ghostane-t30a-home"); tmpdir = os.environ.get("TMPDIR", "/tmp/ghostane-t30a-tmp")
    exe = str(Path(args.exe).resolve())
    source_before = h.snapshot_source(model_dir)
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    report = {"format": "ghostane-t30a-coreml-w8a8-evidence/1", "collected_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
              "platform": platform.platform(), "machine": platform.machine(), "python": platform.python_version(),
              "environment": {"exe": exe, "exe_sha256": h.sha256_file(Path(exe)), "model_dir": str(model_dir), "cache_root": str(cache_root), "home": home, "tmpdir": tmpdir},
              "threshold": THRESHOLD, "cli": {}, "modes": {}, "calibration": {}, "source_before": source_before}
    # CLI evidence
    help_run = h.run_cli(exe, ["--help"], 30.0, home, tmpdir)
    (out / f"{args.prefix}.help.txt").write_text(help_run["output"], encoding="utf-8")
    report["cli"]["help"] = {"exit_code": help_run["exit_code"], "has_w8a8": "w8a8" in help_run["output"], "has_activation_quantization": "activation_quantization" in help_run["output"],
                             "has_per_input_channel": "per-input-channel" in help_run["output"], "has_quantize_dequantize": "quantize(int8)" in help_run["output"],
                             "has_reserved_w4a16": "w4a16" in help_run["output"]}
    cli_checks = []
    for label, cli_args in [("w4a16", ["--ane-quant", "w4a16", "--version"]), ("bogus", ["--ane-quant", "bogus", "--version"])]:
        r = h.run_cli(exe, cli_args, 30.0, home, tmpdir)
        expected = 1 if label == "w4a16" else 2
        cli_checks.append({"name": label, "args": cli_args, "expected_exit": expected, "actual_exit": r["exit_code"], "passed": r["exit_code"] == expected, "diagnostic": r["output"][:600]})
    reject_specs = [("w8a8_plus_mmproj", [exe, "-m", str(model_dir), "--ane-quant", "w8a8", "--mmproj", "/tmp/nonexistent-mmproj"])]
    if args.incompatible_package: reject_specs.append(("w8a8_prebuilt_package", [exe, "-m", args.incompatible_package, "--ane-quant", "w8a8"]))
    if args.wemm_dir: reject_specs.append(("w8a8_wemm", [exe, "-m", args.wemm_dir, "--ane-quant", "w8a8"]))
    if args.already_quantized_source: reject_specs.append(("w8a8_already_quantized_gguf", [exe, "-m", args.already_quantized_source, "--ane-quant", "w8a8"]))
    for name, cmd in reject_specs:
        env = dict(os.environ); env.pop("GHOST_ANE_EMBED_CACHE_DIR", None); env["HOME"] = home; env["CFFIXED_USER_HOME"] = home; env["TMPDIR"] = tmpdir
        try:
            p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=120, env=env)
            out_text = p.stdout; code = p.returncode
        except subprocess.TimeoutExpired as exc:
            out_text = str(exc); code = None
        cli_checks.append({"name": name, "args": cmd[1:], "expected_exit": 1, "actual_exit": code, "passed": code == 1 and "w8a8" in out_text, "diagnostic": out_text[:800]})
    report["cli"]["checks"] = cli_checks
    # pack-only and service per mode
    for mode in modes:
        cache_dir = cache_root / mode
        pack = None
        if not args.reuse_prepared:
            pack = run_pack_only(exe, mode, str(model_dir), cache_dir, home, tmpdir, out / f"{args.prefix}.{mode}.pack-only.log", args.prefix)
            (out / f"{args.prefix}.{mode}.pack-only.json").write_text(json.dumps(pack.get("report"), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        service = observe_service(exe, mode, str(model_dir), cache_dir, home, tmpdir, out, args.prefix, refs, mrl, args.rounds, args.batch_size, args.batch_repeats,
                                  accuracy=(mode in ("w8a8", "fp16")), ioreg=True)
        mode_entry = {"pack": pack, "service": service}
        if mode == "w8a8":
            native_rows = eval_vectors(service, refs, THRESHOLD)
            mrl_rows, mrl_summary = eval_mrl(service, mrl, THRESHOLD)
            mode_entry["native_eval"] = native_rows; mode_entry["mrl_eval"] = mrl_rows; mode_entry["mrl_summary"] = mrl_summary
            mode_entry["overflow"] = service.get("overflow")
            # calibration/report audit
            cal_path = Path(__file__).resolve().parent / "reference_calibration.json"
            cal = json.loads(cal_path.read_text(encoding="utf-8")) if cal_path.is_file() else None
            conv = (pack or {}).get("conversion_report", {})
            q = conv.get("quantization", {})
            calrep = q.get("activation_calibration", {})
            manifest = (pack or {}).get("manifest", {})
            report["calibration"] = {"reference_file": str(cal_path), "reference_scheme": cal.get("scheme") if cal else None,
                "reference_corpus_sha256": cal.get("corpus", {}).get("sha256") if cal else None,
                "reference_scale_bits_sha256": cal.get("scale_bits_sha256") if cal else None,
                "conversion_report_profile": conv.get("profile"), "conversion_report_effective_profile": conv.get("effective_profile"),
                "conversion_report_weight_precision": conv.get("weight_precision"), "conversion_report_activation_precision": conv.get("activation_precision"),
                "conversion_report_weight_quantization": conv.get("weight_quantization"), "conversion_report_activation_quantization": conv.get("activation_quantization"),
                "report_activation_calibration": calrep,
                "report_activation_ops": {k: q.get(k) for k in ["activation_quantize_ops", "activation_dequantize_ops", "activation_quantized_linear_ops", "activation_total_weight_linear_ops", "activation_scale_channels", "activation_scale_bytes", "activation_logical_zero_point_bytes", "activation_pre_scale_ops", "activation_post_scale_ops", "activation_inline_pre_scale_bytes", "activation_inline_post_scale_bytes", "activation_mil_scalar_scale_bytes"]},
                "report_activation_scale_decomposition": q.get("activation_scale_decomposition"),
                "report_activation_mil_quantize_scale": q.get("activation_mil_quantize_scale"),
                "report_activation_scope": q.get("activation_scope"),
                "weight_scheme": {k: q.get(k) for k in ["scheme", "weight_precision", "activation_precision", "op", "granularity", "axis", "quantization_mode", "source_tensors", "source_elements", "affine_dequantize_ops", "int8_payload_bytes", "scale_bytes", "max_abs_dequantization_error", "rms_dequantization_error"]},
                "manifest_config": manifest.get("config") if isinstance(manifest, dict) else None,
                "checks": {
                    "corpus_sha256_matches": bool(cal and calrep.get("corpus_sha256") == cal.get("corpus", {}).get("sha256")),
                    "scale_bits_sha256_matches": bool(cal and calrep.get("scale_bits_sha256") == cal.get("scale_bits_sha256")),
                    "samples_match": bool(cal and calrep.get("samples") == cal.get("corpus", {}).get("used_texts") and calrep.get("default_margin") == cal.get("scheme", {}).get("default_margin") and calrep.get("pooled_margin") == cal.get("scheme", {}).get("pooled_margin")),
                    "activation_ops_146_146_241": q.get("activation_quantize_ops") == 146 and q.get("activation_dequantize_ops") == 146 and q.get("activation_quantized_linear_ops") == 241 and q.get("activation_total_weight_linear_ops") == 241,
                    "activation_scale_channels_128000": q.get("activation_scale_channels") == 128000 and q.get("activation_scale_bytes") == 256000,
                    "weights_int8_218_tensors": q.get("source_tensors") == 218 and q.get("int8_payload_bytes") == 136708096 and q.get("affine_dequantize_ops") == 241,
                    "scalar_decomposed_scaling": q.get("activation_mil_quantize_scale") == "float16-scalar-per-tensor" and q.get("activation_pre_scale_ops") == 146 and q.get("activation_post_scale_ops") == 146 and q.get("activation_inline_pre_scale_bytes") == 256000 and q.get("activation_inline_post_scale_bytes") == 256000 and q.get("activation_mil_scalar_scale_bytes") == 292,
                }}
        report["modes"][mode] = mode_entry
    # cross-mode comparisons
    report["comparisons"] = {}
    if "w8a8" in report["modes"] and "fp16" in report["modes"]:
        w = report["modes"]["w8a8"]; f = report["modes"]["fp16"]
        wp = w["service"].get("props") or {}; fp = f["service"].get("props") or {}
        report["comparisons"]["w8a8_vs_fp16"] = {
            "cache_key_w8a8": (w.get("pack") or {}).get("report", {}).get("cache_key") if w.get("pack") else wp.get("cache_key"),
            "cache_key_fp16": (f.get("pack") or {}).get("report", {}).get("cache_key") if f.get("pack") else fp.get("cache_key"),
            "index_signature_w8a8_768": wp.get("index_signature"), "index_signature_fp16_768": fp.get("index_signature"),
            "weight_precision_w8a8": wp.get("weight_precision"), "activation_precision_w8a8": wp.get("activation_precision"),
            "weight_quantization_w8a8": wp.get("weight_quantization"), "activation_quantization_w8a8": wp.get("activation_quantization"),
            "profile_w8a8": wp.get("profile"), "effective_profile_w8a8": wp.get("effective_profile"),
            "weight_precision_fp16": fp.get("weight_precision"), "activation_precision_fp16": fp.get("activation_precision"),
            "weight_conversion_fp16": fp.get("weight_conversion"),
            "generated_w8a8": dir_metrics(Path(w["pack"]["entry_dir"])) if w.get("pack") and w["pack"].get("entry_dir") else None,
            "generated_fp16": dir_metrics(Path(f["pack"]["entry_dir"])) if f.get("pack") and f["pack"].get("entry_dir") else None,
        }
    if "w8a8" in report["modes"] and "w8a16" in report["modes"]:
        w = report["modes"]["w8a8"]; f = report["modes"]["w8a16"]
        wp = w["service"].get("props") or {}; fp = f["service"].get("props") or {}
        report["comparisons"]["w8a8_vs_w8a16"] = {
            "cache_key_w8a8": wp.get("cache_key") or (w.get("pack") or {}).get("report", {}).get("cache_key"),
            "cache_key_w8a16": fp.get("cache_key") or (f.get("pack") or {}).get("report", {}).get("cache_key"),
            "index_signature_w8a8_768": wp.get("index_signature"), "index_signature_w8a16_768": fp.get("index_signature"),
            "activation_precision_w8a16": fp.get("activation_precision"), "activation_quantization_w8a16": fp.get("activation_quantization"),
            "effective_profile_w8a16": fp.get("effective_profile"),
            "generated_w8a8": dir_metrics(Path(w["pack"]["entry_dir"])) if w.get("pack") and w["pack"].get("entry_dir") else None,
            "generated_w8a16": dir_metrics(Path(f["pack"]["entry_dir"])) if f.get("pack") and f["pack"].get("entry_dir") else None,
        }
    source_after = h.snapshot_source(model_dir)
    report["source_after"] = source_after; report["source_unchanged"] = source_before == source_after
    # summary checks
    checks = {"cli_help": report["cli"]["help"]["exit_code"] == 0 and all(report["cli"]["help"].get(k) for k in ["has_w8a8", "has_activation_quantization", "has_per_input_channel", "has_quantize_dequantize"]),
              "cli_checks": all(c["passed"] for c in cli_checks), "source_unchanged": source_before == source_after}
    if "w8a8" in report["modes"]:
        w = report["modes"]["w8a8"]
        checks["w8a8_ready"] = bool(w["service"].get("ready"))
        if w.get("native_eval") is not None: checks["w8a8_native_9"] = all(r.get("passed") for r in w["native_eval"])
        if w.get("mrl_summary"): checks["w8a8_mrl_36"] = all(v["passed"] for v in w["mrl_summary"].values())
        if w.get("overflow"): checks["w8a8_overflow_recovery"] = w["overflow"]["overlong_status"] == 400 and w["overflow"]["recovery_ok"]
        checks["w8a8_calibration_audit"] = all((report.get("calibration", {}).get("checks") or {}).values())
        checks["w8a8_ane_ioreg"] = (w["service"].get("ane_ioreg_matching_lines") or 0) >= 1
    report["checks"] = checks; report["all_passed"] = all(checks.values())
    (out / f"{args.prefix}.responses.json").write_text(json.dumps({m: {"props": report["modes"][m]["service"].get("props"), "models": report["modes"][m]["service"].get("models"),
        "native": report["modes"][m]["service"].get("native"), "mrl": report["modes"][m]["service"].get("mrl")} for m in report["modes"]}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    # strip huge nested service logs/responses out of main JSON? keep structured compact summary plus logs refs
    compact_modes = {}
    for m, e in report["modes"].items():
        s = dict(e["service"]); s.pop("native", None); s.pop("mrl", None); s.pop("stderr_log", None); s.pop("props", None); s.pop("models", None)
        s["props_summary"] = e["service"].get("props"); s["models_summary"] = e["service"].get("models")
        ce = {"pack": None, "service": s}
        if e.get("pack") is not None:
            p = dict(e["pack"]); p.pop("log", None); ce["pack"] = p
        for k in ["native_eval", "mrl_eval", "mrl_summary", "overflow"]:
            if k in e: ce[k] = e[k]
        compact_modes[m] = ce
    report["modes"] = compact_modes
    (out / f"{args.prefix}.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out / f"{args.prefix}.md").write_text(render_markdown(report), encoding="utf-8")
    print(json.dumps({"all_passed": report["all_passed"], "checks": checks, "w8a8_min_cos": min([r.get("official_cosine", 0) or 0 for r in report["modes"].get("w8a8", {}).get("native_eval", [])] or [0])}, ensure_ascii=False))
    return 0 if report["all_passed"] else 1

if __name__ == "__main__":
    raise SystemExit(main())