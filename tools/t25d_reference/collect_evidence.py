#!/usr/bin/env python3
"""External acceptance evidence collector for T25d WeMM batch retrieval.

This harness is external to the native engine: it starts the real
ghost-ane-embed process through its public CLI, drives only public HTTP
endpoints over loopback, and compares every batch item with its same-task
single baseline and independently generated official PyTorch CPU FP32 vectors.
The service runtime has zero Python dependency. Two sequential real services
are measured: the untouched official model directory (prompts={}) and a
temporary test prompt catalog over symlinks to the read-only weights. Shared
ANE contention is diagnosed from the log and the child service is always
stopped by its exact process handle.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

_EXT_PATH = Path(__file__).resolve().parents[1] / "t25b_reference" / "collect_evidence.py"
_EXT_SPEC = importlib.util.spec_from_file_location("t25b_collect_evidence_ext", _EXT_PATH)
ext = importlib.util.module_from_spec(_EXT_SPEC)
_EXT_SPEC.loader.exec_module(ext)

DIMS = [64, 128, 256, 512, 1024]
MODEL_ID = "wemm-embedding-omni-0.9b"
PROFILE = "ane-fp16+cpu-fp32"
COMPUTE_UNITS = "privateANE+CPU"
REQUESTED_QUANT = "original"
TOP_K = 3
OVERFLOW_TEXT = " ".join(["word"] * 80)
BOUNDARY_TEXT = " ".join(["hello world"] * 26)


def signature(weight_aggregate, dim):
    return ext.expected_signatures(weight_aggregate, "bf16_prefix", PROFILE, COMPUTE_UNITS, REQUESTED_QUANT)[int(dim)]["sha256"]


def parse_engine_lines(text):
    out = {"requests": [], "batches": [], "rejected": [], "routing_rejected": [], "errors": []}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if "wemm request ok:" in line:
            kv = ext.parse_kv_line(line, "wemm request ok:")
            if kv is not None:
                out["requests"].append(kv)
        elif "wemm batch ok:" in line:
            kv = ext.parse_kv_line(line, "wemm batch ok:")
            if kv is not None:
                out["batches"].append(kv)
        elif "wemm batch rejected:" in line:
            kv = ext.parse_kv_line(line, "wemm batch rejected:")
            if kv is not None:
                kv["raw_line"] = line
                out["rejected"].append(kv)
                if kv.get("reason") == "task_routing":
                    out["routing_rejected"].append(kv)
        elif "wemm batch element error:" in line:
            out["errors"].append(line)
    return out


class EngineClient:
    def __init__(self, port, log_path):
        self.port = port
        self.log_path = log_path
        self.log_text = ""

    def read_log(self):
        try:
            return self.log_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ""

    def drain(self):
        text = self.read_log()
        new = text[len(self.log_text):] if len(text) >= len(self.log_text) else text
        self.log_text = text
        return parse_engine_lines(new)

    def post(self, label, body):
        self.drain()
        status, raw, wall_ms = ext.http_request(self.port, "POST", "/v1/embeddings", body, timeout=180.0)
        engine = self.drain()
        return {"label": label, "request_body": body, "http": status, "wall_ms": wall_ms,
                "response": ext.parse_json(raw), "raw": raw, "engine": engine}


def record_call(client, raw_store, mode, label, body):
    rec = client.post(label, body)
    raw_store.append({"mode": mode, "label": label, "request_body": body, "http": rec["http"],
                      "wall_ms": rec["wall_ms"], "raw_response": rec["raw"]})
    return rec


def single_body(text, input_type=None, prompt_name="", dim=None, include_dimensions=True):
    payload = {"input": text}
    if input_type is not None:
        payload["input_type"] = input_type
    if prompt_name:
        payload["prompt_name"] = prompt_name
    if dim is not None and include_dimensions:
        payload["dimensions"] = int(dim)
    return json.dumps(payload, ensure_ascii=False)


def batch_body(texts, input_type=None, prompt_name="", dim=None, include_dimensions=True):
    payload = {"input": list(texts)}
    if input_type is not None:
        payload["input_type"] = input_type
    if prompt_name:
        payload["prompt_name"] = prompt_name
    if dim is not None and include_dimensions:
        payload["dimensions"] = int(dim)
    return json.dumps(payload, ensure_ascii=False)


def object_body(items, prompt_name="", dim=None):
    payload = {"input": items}
    if prompt_name:
        payload["prompt_name"] = prompt_name
    if dim is not None:
        payload["dimensions"] = int(dim)
    return json.dumps(payload, ensure_ascii=False)


def is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def valid_vector(vec, width):
    return isinstance(vec, list) and len(vec) == width and all(is_number(v) and np.isfinite(float(v)) for v in vec)


def entry_from(obj, index=0):
    if not isinstance(obj, dict):
        return None
    data = obj.get("data")
    if not isinstance(data, list) or len(data) <= index or not isinstance(data[index], dict):
        return None
    return data[index]


def l2_norm_error(vec):
    return abs(ext.l2_norm(vec) - 1.0)


def common_fields_ok(obj, dim, expected_sig):
    return bool(isinstance(obj, dict) and obj.get("model") == MODEL_ID and obj.get("object") == "list" and
                obj.get("dimensions") == int(dim) and obj.get("normalization") == "bf16_prefix" and
                obj.get("index_signature") == expected_sig)


def evaluate_single(mode, task, item_id, text, input_type, prompt_name, dim, rec, refs, expected_sig, ref_case_id):
    obj = rec["response"]
    entry = entry_from(obj, 0)
    vec = entry.get("embedding") if entry else None
    tokens = ref_case_id["tokens"]
    width_ok = valid_vector(vec, dim)
    finite = bool(width_ok and all(np.isfinite(float(x)) for x in vec))
    bf16 = ext.bf16_representable(vec) if width_ok else False
    norm_error = l2_norm_error(vec) if width_ok else None
    cosine_ref = ext.cosine(vec, ref_case_id["vectors"][dim]) if width_ok else None
    usage = obj.get("usage", {}) if isinstance(obj, dict) else {}
    fields_ok = common_fields_ok(obj, dim, expected_sig)
    entry_ok = bool(entry and entry.get("index") == 0 and entry.get("object") == "embedding" and
                    "encoding_format" not in entry and width_ok)
    usage_ok = isinstance(usage, dict) and usage.get("prompt_tokens") == tokens and usage.get("total_tokens") == tokens
    passed = bool(rec["http"] == 200 and entry_ok and finite and bf16 and norm_error is not None and norm_error <= 0.005 and
                  cosine_ref is not None and cosine_ref >= 0.999 and usage_ok and fields_ok)
    return {
        "kind": "single", "mode": mode, "task": task, "item_id": item_id, "input": text,
        "input_type": input_type, "prompt_name": prompt_name, "request_dimensions": dim,
        "expected": {"reference_case": ref_case_id["id"], "tokens": tokens, "width": dim, "index": 0,
                     "normalization": "bf16_prefix", "index_signature": expected_sig},
        "actual": {"http": rec["http"], "index": entry.get("index") if entry else None,
                   "entry_object": entry.get("object") if entry else None, "has_encoding_format": bool(entry and "encoding_format" in entry),
                   "width": len(vec) if isinstance(vec, list) else None, "finite": bool(finite),
                   "bf16_representable": bool(bf16), "l2_norm": ext.l2_norm(vec) if width_ok else None,
                   "l2_norm_error": norm_error, "cosine_vs_official": cosine_ref,
                   "usage_prompt_tokens": usage.get("prompt_tokens") if isinstance(usage, dict) else None,
                   "usage_total_tokens": usage.get("total_tokens") if isinstance(usage, dict) else None,
                   "dimensions": obj.get("dimensions") if isinstance(obj, dict) else None,
                   "normalization": obj.get("normalization") if isinstance(obj, dict) else None,
                   "index_signature": obj.get("index_signature") if isinstance(obj, dict) else None},
        "usage_ok": bool(usage_ok), "fields_ok": bool(fields_ok), "wall_ms": rec["wall_ms"],
        "engine": rec.get("engine", {}), "pass": passed,
        "vector": vec if width_ok else None,
    }


def evaluate_batch(mode, label, rec, inputs, item_ids, item_tasks, single_vectors, ref_case_ids, dim, expected_tokens,
                   expected_sig, refs):
    obj = rec["response"]
    data = obj.get("data") if isinstance(obj, dict) else None
    n = len(inputs)
    data_ok = isinstance(data, list) and len(data) == n
    items = []
    worst_diff = None
    worst_ref_cos = None
    all_items_ok = bool(data_ok)
    for i in range(n):
        entry = data[i] if data_ok and isinstance(data[i], dict) else None
        vec = entry.get("embedding") if entry else None
        width_ok = valid_vector(vec, dim)
        finite = bool(width_ok and all(np.isfinite(float(x)) for x in vec))
        bf16 = ext.bf16_representable(vec) if width_ok else False
        norm_error = l2_norm_error(vec) if width_ok else None
        expected_single = single_vectors[i]
        diff = ext.max_abs(vec, expected_single) if width_ok and len(expected_single) == len(vec) else float("inf")
        exact_equal = bool(width_ok and vec == expected_single)
        ref_case = ref_case_ids[i]
        cosine_ref = ext.cosine(vec, ref_case["vectors"][dim]) if (ref_case is not None and width_ok) else None
        item = {
            "position": i, "input_id": item_ids[i], "task": item_tasks[i], "input": inputs[i],
            "expected": {"single_baseline": item_ids[i] + " single at dim " + str(dim), "reference_case": ref_case["id"] if ref_case else None,
                         "tokens": ref_case["tokens"] if ref_case else None, "index": i, "width": dim},
            "actual": {"index": entry.get("index") if entry else None, "object": entry.get("object") if entry else None,
                       "has_encoding_format": bool(entry and "encoding_format" in entry),
                       "width": len(vec) if isinstance(vec, list) else None, "finite": finite,
                       "bf16_representable": bool(bf16), "l2_norm": ext.l2_norm(vec) if width_ok else None,
                       "l2_norm_error": norm_error, "cosine_vs_official": cosine_ref,
                       "max_abs_diff_vs_single": diff if np.isfinite(diff) else None, "exact_equal_single": exact_equal},
            "ok": bool(entry and entry.get("index") == i and entry.get("object") == "embedding" and
                       "encoding_format" not in entry and width_ok and finite and bf16 and
                       norm_error is not None and norm_error <= 0.005 and exact_equal and diff == 0.0 and
                       (cosine_ref is None or cosine_ref >= 0.999)),
        }
        items.append(item)
        if not item["ok"]:
            all_items_ok = False
        if np.isfinite(diff):
            worst_diff = diff if worst_diff is None else max(worst_diff, diff)
        if cosine_ref is not None:
            worst_ref_cos = cosine_ref if worst_ref_cos is None else min(worst_ref_cos, cosine_ref)
    usage = obj.get("usage", {}) if isinstance(obj, dict) else {}
    usage_ok = isinstance(usage, dict) and usage.get("prompt_tokens") == expected_tokens and usage.get("total_tokens") == expected_tokens
    fields_ok = common_fields_ok(obj, dim, expected_sig)
    passed = bool(rec["http"] == 200 and data_ok and all_items_ok and usage_ok and fields_ok)
    return {
        "kind": "batch", "mode": mode, "label": label, "request_body": rec["request_body"], "inputs": inputs,
        "item_ids": item_ids, "item_tasks": item_tasks, "input_ids": [c["id"] if c else None for c in ref_case_ids],
        "requested_dimensions": "omitted" if '"dimensions"' not in rec["request_body"] else dim,
        "effective_dimensions": dim, "expected_tokens": expected_tokens, "expected_index_signature": expected_sig,
        "http": rec["http"], "wall_ms": rec["wall_ms"], "data_length": len(data) if isinstance(data, list) else 0,
        "fields_ok": bool(fields_ok), "usage_ok": bool(usage_ok),
        "usage_prompt_tokens": usage.get("prompt_tokens") if isinstance(usage, dict) else None,
        "usage_total_tokens": usage.get("total_tokens") if isinstance(usage, dict) else None,
        "min_cosine_vs_official": worst_ref_cos, "max_abs_diff_vs_single": worst_diff,
        "items": items, "engine": rec.get("engine", {}), "pass": passed,
    }


def top_k_ranking(doc_ids, doc_vectors_map, query_vector, k=TOP_K):
    scored = [(doc_id, ext.cosine(query_vector, doc_vectors_map[doc_id])) for doc_id in doc_ids]
    ordered = sorted(scored, key=lambda pair: -pair[1])
    return [{"document_id": doc_id, "cosine": score} for doc_id, score in ordered[:k]]


def evaluate_retrieval(mode, dim, refs, query_ids, query_texts, query_vectors_map, doc_ids, doc_texts, doc_vectors_map,
                       query_ref_prefix, doc_ref_prefix, top_k=TOP_K):
    rows = []
    passed = True
    for qid in query_ids:
        ref_query = refs[query_ref_prefix + qid]["vectors"][dim]
        ref_docs = {d: refs[doc_ref_prefix + d]["vectors"][dim] for d in doc_ids}
        expected = top_k_ranking(doc_ids, ref_docs, ref_query, top_k)
        actual = top_k_ranking(doc_ids, doc_vectors_map, query_vectors_map[qid], top_k)
        match = [x["document_id"] for x in expected] == [x["document_id"] for x in actual]
        cosine_query_to_ref = ext.cosine(query_vectors_map[qid], ref_query)
        ref_scores = sorted((ext.cosine(ref_query, ref_docs[d]) for d in doc_ids), reverse=True)
        rank_gap = (ref_scores[top_k - 1] - ref_scores[top_k]) if len(ref_scores) > top_k else None
        ok = bool(match and cosine_query_to_ref >= 0.999)
        passed = passed and ok
        rows.append({"query_id": qid, "query": query_texts[query_ids.index(qid)], "expected_top_k": expected,
                     "actual_top_k": actual, "ranking_match": bool(match),
                     "query_cosine_vs_official": cosine_query_to_ref,
                     "reference_topk_next_gap": rank_gap, "pass": ok})
    gaps = [r["reference_topk_next_gap"] for r in rows if r["reference_topk_next_gap"] is not None]
    return {"mode": mode, "dimensions": dim, "metric": "cosine", "top_k": top_k, "queries": rows,
            "min_reference_topk_next_gap": min(gaps) if gaps else None, "pass": bool(passed)}


def evaluate_reject(spec, rec):
    obj = rec["response"]
    err = obj.get("error") if isinstance(obj, dict) else None
    has_data = isinstance(obj, dict) and "data" in obj
    raw_has_data = '"data"' in rec["raw"]
    needles_ok = isinstance(err, str) and all(needle in err for needle in spec["needles"])
    tokens = None
    token_ok = True
    if spec.get("kind") == "overlong":
        matches = re.findall(r"([0-9]+) tokens", err or "")
        tokens = int(matches[0]) if matches else None
        token_ok = tokens is not None and tokens > 64
    engine = rec.get("engine", {})
    zero_forwards = len(engine.get("requests", [])) == 0
    passed = bool(rec["http"] == 400 and isinstance(err, str) and needles_ok and not has_data and not raw_has_data and token_ok and zero_forwards)
    return {
        "mode": None, "label": spec["label"], "request_body": rec["request_body"], "expected": spec["expected"],
        "http": rec["http"], "error": err, "actual_token_count": tokens, "needles_ok": bool(needles_ok),
        "has_data_field": bool(has_data or raw_has_data), "zero_forwards": bool(zero_forwards),
        "engine_rejected_log": engine.get("rejected", []), "engine_requests_during_reject": len(engine.get("requests", [])),
        "wall_ms": rec["wall_ms"], "pass": passed,
    }


def run_reject_and_recover(client, raw_store, mode, spec, recovery, baseline_raw, refs):
    rec = record_call(client, raw_store, mode, "reject/" + spec["label"], spec["body"])
    row = evaluate_reject(spec, rec)
    row["mode"] = mode
    rec2 = record_call(client, raw_store, mode, recovery["label"], recovery["body"])
    ev = evaluate_batch(mode, recovery["label"], rec2, recovery["inputs"], recovery["item_ids"], recovery["item_tasks"],
                        recovery["single_vectors"], recovery["ref_case_ids"], recovery["dim"], recovery["tokens"],
                        recovery["signature"], refs)
    byte_equal = rec2["raw"] == baseline_raw
    row["recovery"] = {"label": recovery["label"], "request_body": recovery["body"], "http": rec2["http"],
                       "dimensions": recovery["dim"], "max_abs_diff_vs_single": ev.get("max_abs_diff_vs_single"),
                       "usage_ok": ev.get("usage_ok"), "fields_ok": ev.get("fields_ok"), "data_length": ev.get("data_length"),
                       "byte_identical_to_pre_rejection_baseline": bool(byte_equal), "engine": rec2.get("engine", {}),
                       "wall_ms": rec2["wall_ms"], "pass": bool(ev["pass"] and byte_equal)}
    row["pass"] = bool(row["pass"] and row["recovery"]["pass"])
    return row, ev


def distribution(values):
    if not values:
        return {"count": 0, "min": None, "mean": None, "p50": None, "p95": None, "max": None}
    arr = np.asarray(values, dtype=np.float64)
    return {"count": len(values), "min": float(arr.min()), "mean": float(arr.mean()), "p50": float(np.percentile(arr, 50)),
            "p95": float(np.percentile(arr, 95)), "max": float(arr.max())}


def performance_summary(mode_report):
    single_fwd, single_total, batch_item_fwd, batch_item_total = [], [], [], []
    perf_batches = []
    for row in mode_report.get("singles", []):
        for req in row.get("engine", {}).get("requests", []):
            single_fwd.append(float(req.get("forward_ms", 0.0)))
            single_total.append(float(req.get("total_ms", 0.0)))
    for row in mode_report.get("batches", []):
        eng = row.get("engine", {})
        for req in eng.get("requests", []):
            batch_item_fwd.append(float(req.get("forward_ms", 0.0)))
            batch_item_total.append(float(req.get("total_ms", 0.0)))
        for b in eng.get("batches", []):
            samples = int(b.get("samples", 0))
            tokens = int(b.get("total_tokens", 0))
            total_ms = float(b.get("total_ms", 0.0))
            perf_batches.append({"label": row.get("label"), "samples": samples, "total_tokens": tokens,
                                 "dimensions": int(b.get("dim", 0)), "service_batch_total_ms": total_ms,
                                 "http_wall_ms": row.get("wall_ms"),
                                 "effective_tokens_per_s": (tokens / (total_ms / 1000.0)) if total_ms > 0 else None,
                                 "effective_samples_per_s": (samples / (total_ms / 1000.0)) if total_ms > 0 else None,
                                 "item_forward_ms": [float(r.get("forward_ms", 0.0)) for r in eng.get("requests", [])],
                                 "item_tokens": [int(r.get("tokens", 0)) for r in eng.get("requests", [])]})
    peak = max([float(b.get("peak_rss_mb", 0.0)) for b in mode_report.get("log_parsed", {}).get("batches", [])] or [0.0])
    return {"service_batch_effective_throughput": perf_batches,
            "batch_item_forward_ms": distribution(batch_item_fwd), "batch_item_total_ms": distribution(batch_item_total),
            "single_item_forward_ms": distribution(single_fwd), "single_item_total_ms": distribution(single_total),
            "peak_rss_mb_from_batches": peak}


def props_checks(props, files, weight_aggregate):
    return {
        "model_id": props.get("id") == MODEL_ID and props.get("model") == MODEL_ID and props.get("underlying_model") == MODEL_ID,
        "profile_fields": props.get("normalization") == "bf16_prefix" and props.get("profile") == PROFILE and
                          props.get("effective_profile") == PROFILE and props.get("compute_units") == COMPUTE_UNITS and
                          props.get("requested_quant") == REQUESTED_QUANT and props.get("source_dtype") == "bf16-safetensors",
        "mrl_dimensions": props.get("mrl_dimensions") == DIMS and props.get("output_dimensions") == 1024,
        "weight_source_files": props.get("weight_source_files") == files,
        "weight_source_aggregate": props.get("weight_source_sha256") == weight_aggregate,
        "index_signatures": props.get("index_signatures") == {str(d): signature(weight_aggregate, d) for d in DIMS},
    }


def log_checks(parsed, prepared, mode):
    batches = parsed["batches"]
    requests = parsed["requests"]
    rejects = parsed["rejected"]
    base = {
        "prepared_line_present": isinstance(prepared, dict),
        "per_item_fresh_state_marker": any(b.get("isolation") == "fresh_zero_state_per_item" and b.get("gdn_layers") == 18 and b.get("attention_layers") == 6 for b in batches),
        "all_dims_batch_logged": all(any(int(b.get("dim", -1)) == d for b in batches) for d in DIMS),
        "every_forward_24_layers_96_kernels": bool(requests) and all(int(r.get("ane_layers", 0)) == 24 and int(r.get("ane_kernels", 0)) == 96 for r in requests),
        "peak_rss_logged": any("peak_rss_mb" in b for b in batches),
        "tasks_logged": bool(batches) and all(isinstance(b.get("tasks"), str) and b.get("tasks") for b in batches),
    }
    if mode == "official":
        base.update({
            "raw_query_document_tasks_logged": all(any(token in b.get("tasks", "") for b in batches) for token in ("raw", "query", "document")),
            "unconfigured_prompt_rejected_logged": any(int(r.get("index", -1)) == 0 and r.get("reason") == "task_routing" for r in rejects),
        })
    else:
        base.update({
            "configured_query_document_class_raw_tasks_logged": all(any(token in b.get("tasks", "") for b in batches) for token in ("query+query", "document+document", "raw+Classification", "raw")),
            "rejected_indices_logged": {int(r.get("index", -1)) for r in rejects} >= {1, 2},
            "rejected_real_token_counts_gt64_limit64": any(int(r.get("tokens", 0)) == 66 and int(r.get("limit", 0)) == 64 for r in rejects) and
                                                         any(int(r.get("tokens", 0)) > 64 and int(r.get("limit", 0)) == 64 for r in rejects),
            "task_routing_reject_logged": any(r.get("reason") == "task_routing" and int(r.get("index", -1)) == 1 for r in rejects),
        })
    return base


def collect(args):
    exe = str(Path(args.exe).resolve())
    model_dir = Path(args.model_dir).resolve()
    reference_dir = Path(args.reference_dir).resolve()
    evidence_dir = Path(args.evidence_dir).resolve()
    evidence_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.prefix
    manifest_path = reference_dir / "manifest.json"
    vectors_path = reference_dir / "vectors.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    raw_vectors = json.loads(vectors_path.read_text(encoding="utf-8"))
    refs = {}
    for entry in manifest["cases"]:
        cid = entry["id"]
        refs[cid] = {**entry, "tokens": entry["token_count"], "vectors": {d: np.asarray(raw_vectors[cid][str(d)], dtype=np.float64) for d in DIMS}}
    queries = manifest["corpus"]["queries"]
    documents = manifest["corpus"]["documents"]
    q_ids = [q["id"] for q in queries]
    q_texts = [q["text"] for q in queries]
    d_ids = [d["id"] for d in documents]
    d_texts = [d["text"] for d in documents]
    doc_index = {did: i for i, did in enumerate(d_ids)}
    classification_ids = list(manifest["classification_document_ids"])
    classification_texts = [d_texts[doc_index[cid]] for cid in classification_ids]
    rank_query_ids = list(manifest["retrieval"].get("rank_queries", q_ids))
    rank_doc_ids = list(manifest["retrieval"].get("rank_documents", d_ids))
    rank_query_texts = [q_texts[q_ids.index(qid)] for qid in rank_query_ids]
    rank_doc_texts = [d_texts[doc_index[did]] for did in rank_doc_ids]
    test_prompts = dict(manifest["test_prompts"])

    before_snapshot = ext.snapshot_dir(model_dir)
    files = {name: ext.sha256_file(model_dir / name) for name in ("config.json", "model.safetensors", "tokenizer.json")}
    aggregate_preimage = "GhostAneEmbed|weight-source-v1"
    for name in sorted(files):
        aggregate_preimage += "|" + name + "=" + files[name]
    weight_aggregate = hashlib.sha256(aggregate_preimage.encode()).hexdigest()
    original_config_sha = ext.sha256_file(model_dir / "config_sentence_transformers.json")
    ref_source_match = all(manifest.get("source_files", {}).get(name, {}).get("sha256") == digest for name, digest in files.items())

    report = {
        "tool": "ghost-ane-embed", "task": "T25d WeMM batch retrieval", "generated_at": datetime.now(timezone.utc).isoformat(),
        "workdir": str(Path.cwd()), "exe": exe, "binary_sha256": ext.sha256_file(Path(exe)),
        "host": {"platform": platform.platform(), "machine": platform.machine(),
                 "macos": subprocess.run(["sw_vers", "-productVersion"], capture_output=True, text=True).stdout.strip()},
        "model": {"id": manifest.get("model_id"), "revision": manifest.get("revision"), "dir": str(model_dir),
                  "config_sha256": files["config.json"], "tokenizer_sha256": files["tokenizer.json"],
                  "weights_sha256": files["model.safetensors"]},
        "reference": {"dir": str(reference_dir), "manifest_sha256": ext.sha256_file(manifest_path),
                      "vectors_sha256": ext.sha256_file(vectors_path), "pooling_normalization": manifest.get("pooling_normalization"),
                      "dimensions": manifest.get("dimensions"), "source_files_match_model": bool(ref_source_match),
                      "official_config_prompts": manifest.get("official_config_sentence_transformers", {}).get("prompts"),
                      "test_prompts": test_prompts, "retrieval": manifest.get("retrieval", {})},
        "source": {"files": files, "weight_source_sha256": weight_aggregate, "weight_source_preimage": aggregate_preimage,
                   "snapshot_before": before_snapshot, "config_sentence_transformers_sha256_before": original_config_sha},
        "runtime": {"cache_dir": str(Path(args.cache_dir).resolve())},
        "official": {"singles": [], "batches": [], "retrieval": [], "rejections": [], "task_distinctness": [], "boundary_cases": []},
        "configured": {"singles": [], "batches": [], "retrieval": [], "rejections": [], "task_distinctness": [], "boundary_cases": []},
    }
    help_proc = subprocess.run([exe, "--help"], capture_output=True, text=True, timeout=30)
    help_text = help_proc.stdout + help_proc.stderr
    (evidence_dir / (prefix + ".help.txt")).write_text(help_text, encoding="utf-8")
    help_checks = {
        "exit_zero": help_proc.returncode == 0,
        "mentions_t25c_t25d": "T25c/T25d" in help_text,
        "mentions_input_type_task_batch": "input_type=raw/query/document" in help_text,
        "mentions_prompt_name": "prompt_name" in help_text,
        "mentions_homogeneous_dimensions": "homogeneous MRL" in help_text,
        "mentions_fresh_zero_state": "fresh zero-initialized 24-layer GDN/attention state" in help_text,
        "mentions_whole_batch_reject": "reject the whole batch with HTTP 400 naming the failing index" in help_text,
    }
    report["help"] = {"exit_code": help_proc.returncode, "checks": help_checks}

    raw_store = []
    official_log_path = evidence_dir / (prefix + ".official-service.log")

    # ------------------------------------------------------------------ official prompts={}
    def run_official():
        proc, port, started, log_file, cmd = ext.start_service(exe, str(model_dir), str(Path(args.cache_dir).resolve()), official_log_path)
        mode_report = report["official"]
        mode_report["command"] = cmd
        mode_report["port"] = port
        ready = ext.wait_ready(proc, port, args.wait_seconds)
        mode_report["loading"] = ready
        exit_code = None
        try:
            if not (ready.get("ready_health_status") == 200 and "ok" in str(ready.get("ready_health_body"))):
                exit_code = ext.stop_service(proc, log_file)
                mode_report["exit_code"] = exit_code
                mode_report["error"] = "official service did not become ready inside the wait window (diagnose shared ANE contention from service log)"
                mode_report["log_text_tail"] = official_log_path.read_text(encoding="utf-8", errors="replace")[-4000:]
                mode_report["ok"] = False
                return
            client = EngineClient(port, official_log_path)
            props_status, props_raw, props_ms = ext.http_request(port, "GET", "/props", None, timeout=30.0)
            props = ext.parse_json(props_raw) or {}
            mode_report["props"] = {"http": props_status, "wall_ms": props_ms, "body": props}
            mode_report["props_checks"] = props_checks(props, files, weight_aggregate)
            singles = {}
            query_vectors = {d: {} for d in DIMS}
            doc_vectors = {d: {} for d in DIMS}
            baseline_query64_raw = None
            baseline_doc64_raw = None
            single_q_ane64_raw = None
            for dim in DIMS:
                sig = signature(weight_aggregate, dim)
                for qid, qtext in zip(q_ids, q_texts):
                    rec = record_call(client, raw_store, "official", "single/query/" + qid + "/dim" + str(dim),
                                      single_body(qtext, "query", "", dim))
                    ev = evaluate_single("official", "query", qid, qtext, "query", "", dim, rec, refs, sig, refs["raw:" + qid])
                    vec = ev.pop("vector")
                    if dim == 64 and qid == "q_ane":
                        single_q_ane64_raw = rec["raw"]
                    singles[("query", qid, dim)] = vec
                    query_vectors[dim][qid] = vec
                    mode_report["singles"].append(ev)
                for did, dtext in zip(d_ids, d_texts):
                    rec = record_call(client, raw_store, "official", "single/document/" + did + "/dim" + str(dim),
                                      single_body(dtext, "document", "", dim))
                    ev = evaluate_single("official", "document", did, dtext, "document", "", dim, rec, refs, sig, refs["raw:" + did])
                    vec = ev.pop("vector")
                    singles[("document", did, dim)] = vec
                    doc_vectors[dim][did] = vec
                    mode_report["singles"].append(ev)
                raw_singles_dim = {}
                if dim in (64, 1024):
                    for idx in (0, 1, 3):
                        did, dtext = d_ids[idx], d_texts[idx]
                        rec = record_call(client, raw_store, "official", "single/raw/" + did + "/dim" + str(dim),
                                          single_body(dtext, None, "", dim))
                        ev = evaluate_single("official", "raw", did, dtext, None, "", dim, rec, refs, sig, refs["raw:" + did])
                        vec = ev.pop("vector")
                        singles[("raw", did, dim)] = vec
                        raw_singles_dim[did] = vec
                        mode_report["singles"].append(ev)
                q_tokens = sum(refs["raw:" + qid]["tokens"] for qid in q_ids)
                rec_q = record_call(client, raw_store, "official", "batch/query/dim" + str(dim),
                                    batch_body(q_texts, "query", "", dim))
                ev_q = evaluate_batch("official", "official prompts={} query batch dim=" + str(dim), rec_q, q_texts, q_ids,
                                      ["query"] * len(q_ids), [singles[("query", qid, dim)] for qid in q_ids],
                                      [refs["raw:" + qid] for qid in q_ids], dim, q_tokens, sig, refs)
                mode_report["batches"].append(ev_q)
                if dim == 64:
                    baseline_query64_raw = rec_q["raw"]
                d_tokens = sum(refs["raw:" + did]["tokens"] for did in d_ids)
                rec_d = record_call(client, raw_store, "official", "batch/document/dim" + str(dim),
                                    batch_body(d_texts, "document", "", dim))
                ev_d = evaluate_batch("official", "official prompts={} document batch dim=" + str(dim), rec_d, d_texts, d_ids,
                                      ["document"] * len(d_ids), [singles[("document", did, dim)] for did in d_ids],
                                      [refs["raw:" + did] for did in d_ids], dim, d_tokens, sig, refs)
                mode_report["batches"].append(ev_d)
                if dim == 64:
                    baseline_doc64_raw = rec_d["raw"]
                if dim in (64, 1024):
                    raw_inputs = [d_texts[idx] for idx in (0, 1, 3)]
                    raw_ids = [d_ids[idx] for idx in (0, 1, 3)]
                    raw_tokens = sum(refs["raw:" + did]["tokens"] for did in raw_ids)
                    rec_r = record_call(client, raw_store, "official", "batch/raw/dim" + str(dim),
                                        batch_body(raw_inputs, None, "", dim))
                    ev_r = evaluate_batch("official", "official prompts={} raw batch dim=" + str(dim), rec_r, raw_inputs,
                                          raw_ids, ["raw"] * len(raw_ids), [raw_singles_dim[did] for did in raw_ids],
                                          [refs["raw:" + did] for did in raw_ids], dim, raw_tokens, sig, refs)
                    mode_report["batches"].append(ev_r)
                mode_report["retrieval"].append(evaluate_retrieval(
                    "official", dim, refs, rank_query_ids, rank_query_texts,
                    {qid: query_vectors[dim][qid] for qid in rank_query_ids}, rank_doc_ids, rank_doc_texts,
                    {did: doc_vectors[dim][did] for did in rank_doc_ids}, "raw:", "raw:", top_k=TOP_K))
                mode_report["retrieval"].append(evaluate_retrieval(
                    "official", dim, refs, q_ids, q_texts, query_vectors[dim], d_ids, d_texts, doc_vectors[dim],
                    "raw:", "raw:", top_k=1))
            # Isolation at d=64 for official prompts={} batches.
            sig64 = signature(weight_aggregate, 64)
            rev_q_ids = list(reversed(q_ids))
            rev_q_texts = list(reversed(q_texts))
            rec_rev = record_call(client, raw_store, "official", "batch/query/reversed/dim64",
                                  batch_body(rev_q_texts, "query", "", 64))
            mode_report["batches"].append(evaluate_batch(
                "official", "official reversed query batch dim=64", rec_rev, rev_q_texts, rev_q_ids, ["query"] * len(rev_q_ids),
                [singles[("query", qid, 64)] for qid in rev_q_ids], [refs["raw:" + qid] for qid in rev_q_ids], 64,
                sum(refs["raw:" + qid]["tokens"] for qid in rev_q_ids), sig64, refs))
            sub_ids = [d_ids[i] for i in (5, 0, 7)]
            sub_texts = [d_texts[doc_index[did]] for did in sub_ids]
            rec_sub = record_call(client, raw_store, "official", "batch/document/subset/dim64",
                                  batch_body(sub_texts, "document", "", 64))
            mode_report["batches"].append(evaluate_batch(
                "official", "official reordered document subset dim=64", rec_sub, sub_texts, sub_ids, ["document"] * len(sub_ids),
                [singles[("document", did, 64)] for did in sub_ids], [refs["raw:" + did] for did in sub_ids], 64,
                sum(refs["raw:" + did]["tokens"] for did in sub_ids), sig64, refs))

            def query_recovery(prefix_label):
                return {"label": prefix_label, "body": batch_body(q_texts, "query", "", 64), "inputs": q_texts,
                        "item_ids": q_ids, "item_tasks": ["query"] * len(q_ids),
                        "single_vectors": [singles[("query", qid, 64)] for qid in q_ids],
                        "ref_case_ids": [refs["raw:" + qid] for qid in q_ids],
                        "tokens": sum(refs["raw:" + qid]["tokens"] for qid in q_ids), "dim": 64, "signature": sig64}

            reject_specs = [
                {"label": "official unknown prompt_name Classification batch",
                 "body": batch_body(q_texts, None, "Classification", 64),
                 "expected": "HTTP 400 naming batch element index 0, prompt_name value and empty catalog; no data; no ANE forward",
                 "needles": ["batch element at index 0", "prompt_name", "Classification", "no non-empty prompts"], "kind": "routing"},
                {"label": "official raw batch overflow at index 1",
                 "body": batch_body([d_texts[0], OVERFLOW_TEXT, d_texts[1]], None, "", 64),
                 "expected": "HTTP 400 naming batch element index 1 with real tokens > 64 and limit 64; no data; no ANE forward",
                 "needles": ["batch element at index 1", "too long", "64"], "kind": "overlong"},
                {"label": "official query batch overflow at index 2",
                 "body": batch_body([q_texts[0], q_texts[1], OVERFLOW_TEXT], "query", "", 64),
                 "expected": "HTTP 400 naming batch element index 2 with real tokens > 64 and limit 64; no data; no ANE forward",
                 "needles": ["batch element at index 2", "too long", "64"], "kind": "overlong"},
            ]
            for spec in reject_specs:
                row, ev = run_reject_and_recover(client, raw_store, "official", spec,
                                                 query_recovery("recovery/official/query/dim64-after-" + spec["label"]),
                                                 baseline_query64_raw, refs)
                mode_report["rejections"].append(row)
                mode_report["batches"].append(ev)
            rec_final_q = record_call(client, raw_store, "official", "final/query/batch/dim64",
                                      batch_body(q_texts, "query", "", 64))
            mode_report["final_query_batch"] = {"label": "official final query batch dim=64", "http": rec_final_q["http"],
                                                "byte_identical_to_pre_rejection_baseline": rec_final_q["raw"] == baseline_query64_raw,
                                                "pass": bool(rec_final_q["http"] == 200 and rec_final_q["raw"] == baseline_query64_raw)}
            rec_final_single = record_call(client, raw_store, "official", "final/single/query/q_ane/dim64",
                                           single_body(q_texts[0], "query", "", 64))
            ev_final = evaluate_single("official", "query", "q_ane", q_texts[0], "query", "", 64, rec_final_single, refs,
                                       sig64, refs["raw:q_ane"])
            ev_final.pop("vector", None)
            ev_final["byte_identical_to_pre_rejection_single"] = rec_final_single["raw"] == single_q_ane64_raw
            ev_final["pass"] = bool(ev_final["pass"] and ev_final["byte_identical_to_pre_rejection_single"])
            mode_report["final_single_recovery"] = ev_final
            mode_report["ioreg"] = ext.collect_ioreg(proc.pid, evidence_dir, prefix + ".official")
            exit_code = ext.stop_service(proc, log_file)
        finally:
            if proc.poll() is None:
                exit_code = ext.stop_service(proc, log_file)
        mode_report["exit_code"] = exit_code
        full_log = official_log_path.read_text(encoding="utf-8", errors="replace")
        parsed = parse_engine_lines(full_log)
        prepared_line = next((line.strip() for line in full_log.splitlines() if "wemm ANE trunk prepared:" in line), None)
        prepared = ext.parse_kv_line(prepared_line or "", "wemm ANE trunk prepared:")
        mode_report["prepared_line"] = prepared_line
        mode_report["prepared"] = prepared
        mode_report["log_parsed"] = parsed
        mode_report["log_checks"] = log_checks(parsed, prepared, "official")
        mode_report["after_snapshot"] = ext.snapshot_dir(model_dir)
        mode_report["source_unchanged_after_mode"] = mode_report["after_snapshot"] == before_snapshot
        mode_report["performance"] = performance_summary(mode_report)

    run_official()
    if report["official"].get("error"):
        report["ok"] = False
        report["outputs"] = {"json": prefix + ".json", "markdown": prefix + ".md", "responses": prefix + ".responses.json"}
        return finish(report, raw_store, evidence_dir, prefix)

    # ---------------------------------------------------- configured test prompt catalog
    def run_configured():
        mode_report = report["configured"]
        tmp_parent = Path(os.environ.get("TMPDIR", "/tmp"))
        tmp_parent.mkdir(parents=True, exist_ok=True)
        temp_root = Path(tempfile.mkdtemp(prefix="ghostane-t25d-collect-", dir=str(tmp_parent)))
        try:
            custom_dir = temp_root / "configured-model"
            custom_dir.mkdir()
            for name in ("config.json", "tokenizer.json", "model.safetensors"):
                (custom_dir / name).symlink_to(model_dir / name)
            config_doc = {"model_type": "SentenceTransformer", "prompts": test_prompts}
            config_text = json.dumps(config_doc, ensure_ascii=False, indent=2) + "\n"
            (custom_dir / "config_sentence_transformers.json").write_text(config_text, encoding="utf-8")
            report["runtime"]["configured_model_dir"] = str(custom_dir)
            report["runtime"]["configured_prompts_config_sha256"] = hashlib.sha256(config_text.encode()).hexdigest()
            report["runtime"]["configured_prompts_note"] = "Temporary project test prompts over symlinks to read-only weights; not provider-official prefixes."
            configured_log_path = evidence_dir / (prefix + ".configured-service.log")
            proc, port, started, log_file, cmd = ext.start_service(exe, str(custom_dir), str(Path(args.cache_dir).resolve()), configured_log_path)
            mode_report["command"] = cmd
            mode_report["port"] = port
            ready = ext.wait_ready(proc, port, args.wait_seconds)
            mode_report["loading"] = ready
            exit_code = None
            try:
                if not (ready.get("ready_health_status") == 200 and "ok" in str(ready.get("ready_health_body"))):
                    exit_code = ext.stop_service(proc, log_file)
                    mode_report["exit_code"] = exit_code
                    mode_report["error"] = "configured service did not become ready inside the wait window (diagnose shared ANE contention from service log)"
                    mode_report["log_text_tail"] = configured_log_path.read_text(encoding="utf-8", errors="replace")[-4000:]
                    mode_report["ok"] = False
                    return
                client = EngineClient(port, configured_log_path)
                props_status, props_raw, props_ms = ext.http_request(port, "GET", "/props", None, timeout=30.0)
                props = ext.parse_json(props_raw) or {}
                mode_report["props"] = {"http": props_status, "wall_ms": props_ms, "body": props}
                mode_report["props_checks"] = props_checks(props, files, weight_aggregate)
                singles = {}
                query_vectors = {d: {} for d in DIMS}
                doc_vectors = {d: {} for d in DIMS}
                class_vectors = {d: {} for d in DIMS}
                baseline_query64_raw = None
                baseline_doc64_raw = None
                single_q_ane64_raw = None
                for dim in DIMS:
                    sig = signature(weight_aggregate, dim)
                    for qid, qtext in zip(q_ids, q_texts):
                        rec = record_call(client, raw_store, "configured", "single/query/" + qid + "/dim" + str(dim),
                                          single_body(qtext, "query", "", dim))
                        ev = evaluate_single("configured", "query", qid, qtext, "query", "", dim, rec, refs, sig, refs["query:" + qid])
                        vec = ev.pop("vector")
                        if dim == 64 and qid == "q_ane":
                            single_q_ane64_raw = rec["raw"]
                        singles[("query", qid, dim)] = vec
                        query_vectors[dim][qid] = vec
                        mode_report["singles"].append(ev)
                    for did, dtext in zip(d_ids, d_texts):
                        rec = record_call(client, raw_store, "configured", "single/document/" + did + "/dim" + str(dim),
                                          single_body(dtext, "document", "", dim))
                        ev = evaluate_single("configured", "document", did, dtext, "document", "", dim, rec, refs, sig, refs["document:" + did])
                        vec = ev.pop("vector")
                        singles[("document", did, dim)] = vec
                        doc_vectors[dim][did] = vec
                        mode_report["singles"].append(ev)
                    for cid, ctext in zip(classification_ids, classification_texts):
                        rec = record_call(client, raw_store, "configured", "single/Classification/" + cid + "/dim" + str(dim),
                                          single_body(ctext, None, "Classification", dim))
                        ev = evaluate_single("configured", "Classification", cid, ctext, None, "Classification", dim, rec, refs,
                                             sig, refs["classification:" + cid])
                        vec = ev.pop("vector")
                        singles[("Classification", cid, dim)] = vec
                        class_vectors[dim][cid] = vec
                        mode_report["singles"].append(ev)
                    raw_singles_dim = {}
                    if dim in (64, 1024):
                        for cid in ("d_ane", "d_eiffel"):
                            idx = doc_index[cid]
                            rec = record_call(client, raw_store, "configured", "single/raw/" + cid + "/dim" + str(dim),
                                              single_body(d_texts[idx], "raw", "", dim))
                            ev = evaluate_single("configured", "raw", cid, d_texts[idx], "raw", "", dim, rec, refs, sig, refs["raw:" + cid])
                            vec = ev.pop("vector")
                            singles[("raw", cid, dim)] = vec
                            raw_singles_dim[cid] = vec
                            mode_report["singles"].append(ev)

                    q_tokens = sum(refs["query:" + qid]["tokens"] for qid in q_ids)
                    rec_q = record_call(client, raw_store, "configured", "batch/query/dim" + str(dim),
                                        batch_body(q_texts, "query", "", dim))
                    ev_q = evaluate_batch("configured", "configured query batch dim=" + str(dim), rec_q, q_texts, q_ids,
                                          ["query"] * len(q_ids), [singles[("query", qid, dim)] for qid in q_ids],
                                          [refs["query:" + qid] for qid in q_ids], dim, q_tokens, sig, refs)
                    mode_report["batches"].append(ev_q)
                    if dim == 64:
                        baseline_query64_raw = rec_q["raw"]
                    d_tokens = sum(refs["document:" + did]["tokens"] for did in d_ids)
                    rec_d = record_call(client, raw_store, "configured", "batch/document/dim" + str(dim),
                                        batch_body(d_texts, "document", "", dim))
                    ev_d = evaluate_batch("configured", "configured document batch dim=" + str(dim), rec_d, d_texts, d_ids,
                                          ["document"] * len(d_ids), [singles[("document", did, dim)] for did in d_ids],
                                          [refs["document:" + did] for did in d_ids], dim, d_tokens, sig, refs)
                    mode_report["batches"].append(ev_d)
                    if dim == 64:
                        baseline_doc64_raw = rec_d["raw"]
                    c_tokens = sum(refs["classification:" + cid]["tokens"] for cid in classification_ids)
                    rec_c = record_call(client, raw_store, "configured", "batch/Classification/dim" + str(dim),
                                        batch_body(classification_texts, None, "Classification", dim))
                    ev_c = evaluate_batch("configured", "configured prompt_name Classification batch dim=" + str(dim), rec_c,
                                          classification_texts, classification_ids, ["Classification"] * len(classification_ids),
                                          [singles[("Classification", cid, dim)] for cid in classification_ids],
                                          [refs["classification:" + cid] for cid in classification_ids], dim, c_tokens, sig, refs)
                    mode_report["batches"].append(ev_c)
                    if dim in (64, 1024):
                        raw_ids = ["d_ane", "d_eiffel"]
                        raw_inputs = [d_texts[doc_index[cid]] for cid in raw_ids]
                        raw_tokens = sum(refs["raw:" + cid]["tokens"] for cid in raw_ids)
                        rec_r = record_call(client, raw_store, "configured", "batch/raw/dim" + str(dim),
                                            batch_body(raw_inputs, "raw", "", dim))
                        ev_r = evaluate_batch("configured", "configured raw batch dim=" + str(dim), rec_r, raw_inputs,
                                              raw_ids, ["raw"] * len(raw_ids), [raw_singles_dim[cid] for cid in raw_ids],
                                              [refs["raw:" + cid] for cid in raw_ids], dim, raw_tokens, sig, refs)
                        mode_report["batches"].append(ev_r)
                        mixed_items = [
                            {"text": d_texts[0], "input_type": "raw"},
                            {"text": q_texts[0], "input_type": "query"},
                            {"text": d_texts[1], "input_type": "document"},
                            {"text": d_texts[7], "input_type": "raw"},
                        ]
                        mixed_inputs = [item["text"] for item in mixed_items]
                        rec_m = record_call(client, raw_store, "configured", "batch/object-mixed/dim" + str(dim),
                                            object_body(mixed_items, "", dim))
                        ev_m = evaluate_batch(
                            "configured", "configured mixed input_type object batch dim=" + str(dim), rec_m, mixed_inputs,
                            ["d_ane", "q_ane", "d_gdn", "d_eiffel"], ["raw", "query", "document", "raw"],
                            [raw_singles_dim["d_ane"], singles[("query", "q_ane", dim)], singles[("document", "d_gdn", dim)],
                             raw_singles_dim["d_eiffel"]],
                            [refs["raw:d_ane"], refs["query:q_ane"], refs["document:d_gdn"], refs["raw:d_eiffel"]],
                            dim,
                            refs["raw:d_ane"]["tokens"] + refs["query:q_ane"]["tokens"] +
                            refs["document:d_gdn"]["tokens"] + refs["raw:d_eiffel"]["tokens"], sig, refs)
                        mode_report["batches"].append(ev_m)
                    if dim == 64:
                        items = [{"text": d_texts[0]}, {"text": d_texts[7], "input_type": "raw"}]
                        rec_p = record_call(client, raw_store, "configured", "batch/object-prompt-name/dim64",
                                            object_body(items, "Classification", 64))
                        ev_p = evaluate_batch(
                            "configured", "configured object prompt_name Classification batch dim=64", rec_p,
                            [d_texts[0], d_texts[7]], ["d_ane", "d_eiffel"], ["Classification", "Classification"],
                            [singles[("Classification", "d_ane", 64)], singles[("Classification", "d_eiffel", 64)]],
                            [refs["classification:d_ane"], refs["classification:d_eiffel"]], 64,
                            refs["classification:d_ane"]["tokens"] + refs["classification:d_eiffel"]["tokens"], sig, refs)
                        mode_report["batches"].append(ev_p)
                    distinct = {
                        "mode": "configured", "dimensions": dim,
                        "query_q_ane_vs_raw_reference": ext.cosine(query_vectors[dim]["q_ane"], refs["raw:q_ane"]["vectors"][dim]),
                        "document_d_ane_vs_raw_reference": ext.cosine(doc_vectors[dim]["d_ane"], refs["raw:d_ane"]["vectors"][dim]),
                        "classification_d_ane_vs_raw_reference": ext.cosine(class_vectors[dim]["d_ane"], refs["raw:d_ane"]["vectors"][dim]),
                        "classification_d_ane_vs_document_vector": ext.cosine(class_vectors[dim]["d_ane"], doc_vectors[dim]["d_ane"]),
                    }
                    distinct["pass"] = all(distinct[key] < 0.999 for key in (
                        "query_q_ane_vs_raw_reference", "document_d_ane_vs_raw_reference",
                        "classification_d_ane_vs_raw_reference", "classification_d_ane_vs_document_vector"))
                    mode_report["task_distinctness"].append(distinct)
                    mode_report["retrieval"].append(evaluate_retrieval(
                        "configured", dim, refs, rank_query_ids, rank_query_texts,
                        {qid: query_vectors[dim][qid] for qid in rank_query_ids}, rank_doc_ids, rank_doc_texts,
                        {did: doc_vectors[dim][did] for did in rank_doc_ids}, "query:", "document:", top_k=TOP_K))
                    mode_report["retrieval"].append(evaluate_retrieval(
                        "configured", dim, refs, q_ids, q_texts, query_vectors[dim], d_ids, d_texts, doc_vectors[dim],
                        "query:", "document:", top_k=1))

                sig64 = signature(weight_aggregate, 64)
                rev_q_ids = list(reversed(q_ids))
                rev_q_texts = list(reversed(q_texts))
                rec_rev = record_call(client, raw_store, "configured", "batch/query/reversed/dim64",
                                      batch_body(rev_q_texts, "query", "", 64))
                mode_report["batches"].append(evaluate_batch(
                    "configured", "configured reversed query batch dim=64", rec_rev, rev_q_texts, rev_q_ids, ["query"] * len(rev_q_ids),
                    [singles[("query", qid, 64)] for qid in rev_q_ids], [refs["query:" + qid] for qid in rev_q_ids], 64,
                    sum(refs["query:" + qid]["tokens"] for qid in rev_q_ids), sig64, refs))
                sub_ids = ["d_index", "d_ane", "d_eiffel"]
                sub_texts = [d_texts[doc_index[did]] for did in sub_ids]
                rec_sub = record_call(client, raw_store, "configured", "batch/document/subset/dim64",
                                      batch_body(sub_texts, "document", "", 64))
                mode_report["batches"].append(evaluate_batch(
                    "configured", "configured reordered document subset dim=64", rec_sub, sub_texts, sub_ids, ["document"] * len(sub_ids),
                    [singles[("document", did, 64)] for did in sub_ids], [refs["document:" + did] for did in sub_ids], 64,
                    sum(refs["document:" + did]["tokens"] for did in sub_ids), sig64, refs))
                dup_ids = ["q_ane", "q_zh", "q_ane"]
                dup_texts = [q_texts[q_ids.index(qid)] for qid in dup_ids]
                rec_dup = record_call(client, raw_store, "configured", "batch/query/duplicate/dim64",
                                      batch_body(dup_texts, "query", "", 64))
                mode_report["batches"].append(evaluate_batch(
                    "configured", "configured duplicate query batch dim=64", rec_dup, dup_texts, dup_ids, ["query"] * 3,
                    [singles[("query", qid, 64)] for qid in dup_ids], [refs["query:" + qid] for qid in dup_ids], 64,
                    sum(refs["query:" + qid]["tokens"] for qid in dup_ids), sig64, refs))

                def recovery_spec(label, kind):
                    if kind == "query":
                        return {"label": label, "body": batch_body(q_texts, "query", "", 64), "inputs": q_texts,
                                "item_ids": q_ids, "item_tasks": ["query"] * len(q_ids),
                                "single_vectors": [singles[("query", qid, 64)] for qid in q_ids],
                                "ref_case_ids": [refs["query:" + qid] for qid in q_ids],
                                "tokens": sum(refs["query:" + qid]["tokens"] for qid in q_ids), "dim": 64, "signature": sig64}
                    return {"label": label, "body": batch_body(d_texts, "document", "", 64), "inputs": d_texts,
                            "item_ids": d_ids, "item_tasks": ["document"] * len(d_ids),
                            "single_vectors": [singles[("document", did, 64)] for did in d_ids],
                            "ref_case_ids": [refs["document:" + did] for did in d_ids],
                            "tokens": sum(refs["document:" + did]["tokens"] for did in d_ids), "dim": 64, "signature": sig64}

                conflict_items = [{"text": q_texts[0], "input_type": "query"}]
                reject_specs = [
                    {"label": "query task boundary 66 tokens at index 1",
                     "body": batch_body([q_texts[0], BOUNDARY_TEXT, q_texts[1]], "query", "", 64),
                     "expected": "HTTP 400: batch element index 1, query instruction pushes boundary input to 66 tokens > 64; zero forwards; no data",
                     "needles": ["batch element at index 1", "too long", "66", "64"], "kind": "overlong", "recovery_kind": "query"},
                    {"label": "document task overflow at index 2",
                     "body": batch_body([d_texts[0], d_texts[1], OVERFLOW_TEXT], "document", "", 64),
                     "expected": "HTTP 400: batch element index 2, real token count > 64 exceeds bucket; zero forwards; no data",
                     "needles": ["batch element at index 2", "too long", "64"], "kind": "overlong", "recovery_kind": "document"},
                    {"label": "document task malformed pre-rendered at index 1",
                     "body": batch_body([d_texts[0], "<|im_start|>user\nhello world", d_texts[1]], "document", "", 64),
                     "expected": "HTTP 400: batch element index 1, official Embedding chat one-user-turn diagnostic; zero forwards; no data",
                     "needles": ["batch element at index 1", "Embedding chat requires one user turn without a generation prompt"],
                     "kind": "routing", "recovery_kind": "document"},
                    {"label": "invalid batch dimensions 384",
                     "body": batch_body(q_texts, "query", "", 384),
                     "expected": "HTTP 400 naming dimensions and supported [64, 128, 256, 512, 1024]; zero forwards; no data",
                     "needles": ["dimensions", "[64, 128, 256, 512, 1024]"], "kind": "http", "recovery_kind": "query"},
                    {"label": "query input_type plus prompt_name conflict",
                     "body": batch_body(q_texts, "query", "Classification", 64),
                     "expected": "HTTP 400 prompt_name cannot combine with non-raw input_type; zero forwards; no data",
                     "needles": ["prompt_name", "input_type", "cannot be combined"], "kind": "http", "recovery_kind": "query"},
                    {"label": "unknown prompt_name NoSuchTask",
                     "body": batch_body(q_texts, None, "NoSuchTask", 64),
                     "expected": "HTTP 400 batch element index 0 naming prompt_name NoSuchTask and configured prompt names; zero forwards; no data",
                     "needles": ["batch element at index 0", "prompt_name", "NoSuchTask", "configured prompt names"],
                     "kind": "routing", "recovery_kind": "query"},
                    {"label": "object batch non-raw input_type plus top-level prompt_name conflict",
                     "body": object_body(conflict_items, "Classification", 64),
                     "expected": "HTTP 400 prompt_name/input_type conflict before object batch evaluation; zero forwards; no data",
                     "needles": ["prompt_name", "input_type", "cannot be combined"], "kind": "http", "recovery_kind": "query"},
                    {"label": "empty query array",
                     "body": json.dumps({"input": [], "input_type": "query", "dimensions": 64}),
                     "expected": "HTTP 400 input must not be empty array; zero forwards; no data",
                     "needles": ["empty array"], "kind": "http", "recovery_kind": "query"},
                    {"label": "non-string query element at index 2",
                     "body": json.dumps({"input": [q_texts[0], q_texts[1], 42], "input_type": "query", "dimensions": 64}),
                     "expected": "HTTP 400 string batch element at index 2; zero forwards; no data",
                     "needles": ["string batch element at index 2"], "kind": "http", "recovery_kind": "query"},
                    {"label": "malformed JSON batch",
                     "body": "{not json",
                     "expected": "HTTP 400 invalid JSON before backend; zero forwards; no data",
                     "needles": ["invalid JSON"], "kind": "http", "recovery_kind": "query"},
                ]
                for spec in reject_specs:
                    row, ev = run_reject_and_recover(client, raw_store, "configured", spec,
                                                     recovery_spec("recovery/configured/" + spec["recovery_kind"] + "/dim64-after-" + spec["label"],
                                                                   spec["recovery_kind"]),
                                                     baseline_query64_raw if spec["recovery_kind"] == "query" else baseline_doc64_raw,
                                                     refs)
                    mode_report["rejections"].append(row)
                    mode_report["batches"].append(ev)

                # Positive prompt budget boundary: Classification + 26*"hello world" is exactly 64 tokens.
                rec_boundary = record_call(
                    client, raw_store, "configured", "batch/Classification/boundary-64/dim64",
                    batch_body([d_texts[0], BOUNDARY_TEXT], None, "Classification", 64))
                expected_boundary_tokens = refs["classification:d_ane"]["tokens"] + 64
                b_obj = rec_boundary["response"]
                b_data = b_obj.get("data") if isinstance(b_obj, dict) else None
                boundary_items_ok = False
                if isinstance(b_data, list) and len(b_data) == 2:
                    boundary_items_ok = True
                    for i, entry in enumerate(b_data):
                        vec = entry.get("embedding") if isinstance(entry, dict) else None
                        width_ok = valid_vector(vec, 64)
                        if not (isinstance(entry, dict) and entry.get("index") == i and
                                entry.get("object") == "embedding" and width_ok and
                                ext.bf16_representable(vec) and l2_norm_error(vec) <= 0.005):
                            boundary_items_ok = False
                        if i == 0 and (valid_vector(vec, 64) and vec != singles[("Classification", "d_ane", 64)]):
                            boundary_items_ok = False
                boundary_ok = bool(
                    rec_boundary["http"] == 200 and common_fields_ok(b_obj, 64, sig64) and boundary_items_ok and
                    b_obj.get("usage", {}).get("prompt_tokens") == expected_boundary_tokens and
                    b_obj.get("usage", {}).get("total_tokens") == expected_boundary_tokens)
                mode_report["boundary_cases"].append({
                    "label": "prompt_name Classification accepts exact 64-token boundary input",
                    "request_body": rec_boundary["request_body"],
                    "expected": "HTTP 200, two 64-d finite bf16 items, usage = classification:d_ane tokens + 64, first item equals single baseline; boundary item 64 configured tokens accepted",
                    "expected_tokens": expected_boundary_tokens,
                    "actual_tokens": b_obj.get("usage", {}).get("prompt_tokens") if isinstance(b_obj, dict) else None,
                    "http": rec_boundary["http"], "data_length": len(b_data) if isinstance(b_data, list) else 0,
                    "wall_ms": rec_boundary["wall_ms"], "pass": boundary_ok, "engine": rec_boundary.get("engine", {})})

                rec_final_q = record_call(client, raw_store, "configured", "final/query/batch/dim64",
                                          batch_body(q_texts, "query", "", 64))
                ev_final_q = evaluate_batch("configured", "configured final query batch dim=64", rec_final_q, q_texts, q_ids,
                                            ["query"] * len(q_ids), [singles[("query", qid, 64)] for qid in q_ids],
                                            [refs["query:" + qid] for qid in q_ids], 64,
                                            sum(refs["query:" + qid]["tokens"] for qid in q_ids), sig64, refs)
                mode_report["batches"].append(ev_final_q)
                mode_report["final_query_batch"] = {"label": "configured final query batch dim=64", "http": rec_final_q["http"],
                                                    "byte_identical_to_pre_rejection_baseline": rec_final_q["raw"] == baseline_query64_raw,
                                                    "pass": bool(rec_final_q["http"] == 200 and rec_final_q["raw"] == baseline_query64_raw)}
                rec_final_d = record_call(client, raw_store, "configured", "final/document/batch/dim64",
                                          batch_body(d_texts, "document", "", 64))
                mode_report["final_document_batch"] = {"label": "configured final document batch dim=64", "http": rec_final_d["http"],
                                                       "byte_identical_to_pre_rejection_baseline": rec_final_d["raw"] == baseline_doc64_raw,
                                                       "pass": bool(rec_final_d["http"] == 200 and rec_final_d["raw"] == baseline_doc64_raw)}
                rec_final_single = record_call(client, raw_store, "configured", "final/single/query/q_ane/dim64",
                                               single_body(q_texts[0], "query", "", 64))
                ev_final = evaluate_single("configured", "query", "q_ane", q_texts[0], "query", "", 64, rec_final_single, refs,
                                           sig64, refs["query:q_ane"])
                ev_final.pop("vector", None)
                ev_final["byte_identical_to_pre_rejection_single"] = rec_final_single["raw"] == single_q_ane64_raw
                ev_final["pass"] = bool(ev_final["pass"] and ev_final["byte_identical_to_pre_rejection_single"])
                mode_report["final_single_recovery"] = ev_final
                mode_report["ioreg"] = ext.collect_ioreg(proc.pid, evidence_dir, prefix + ".configured")
                exit_code = ext.stop_service(proc, log_file)
            finally:
                if proc.poll() is None:
                    exit_code = ext.stop_service(proc, log_file)
            mode_report["exit_code"] = exit_code
            full_log = configured_log_path.read_text(encoding="utf-8", errors="replace")
            parsed = parse_engine_lines(full_log)
            prepared_line = next((line.strip() for line in full_log.splitlines() if "wemm ANE trunk prepared:" in line), None)
            prepared = ext.parse_kv_line(prepared_line or "", "wemm ANE trunk prepared:")
            mode_report["prepared_line"] = prepared_line
            mode_report["prepared"] = prepared
            mode_report["log_parsed"] = parsed
            mode_report["log_checks"] = log_checks(parsed, prepared, "configured")
            mode_report["log_checks"]["configured_task_prompt_count"] = "configured=3" in full_log
            mode_report["after_snapshot"] = ext.snapshot_dir(model_dir)
            mode_report["source_unchanged_after_mode"] = mode_report["after_snapshot"] == before_snapshot
            mode_report["performance"] = performance_summary(mode_report)
        finally:
            shutil.rmtree(temp_root, ignore_errors=True)

    run_configured()

    after_snapshot = ext.snapshot_dir(model_dir)
    after_config_sha = ext.sha256_file(model_dir / "config_sentence_transformers.json")
    report["source"].update({
        "snapshot_after_all_services": after_snapshot,
        "unchanged_after_all_services": after_snapshot == before_snapshot,
        "config_sentence_transformers_sha256_after": after_config_sha,
        "config_sentence_transformers_unchanged": after_config_sha == original_config_sha,
    })

    def all_pass(mode, key):
        rows = report[mode].get(key, [])
        return bool(rows) and all(row.get("pass") for row in rows)

    checks = [
        all(help_checks.values()),
        all(report["official"].get("props_checks", {}).values()),
        all_pass("official", "singles"), all_pass("official", "batches"), all_pass("official", "retrieval"),
        all_pass("official", "rejections"),
        report["official"].get("final_query_batch", {}).get("pass"),
        report["official"].get("final_single_recovery", {}).get("pass"),
        all(report["official"].get("log_checks", {}).values()),
        report["official"].get("exit_code") == 0,
        report["official"].get("source_unchanged_after_mode"),
        report["official"].get("ioreg", {}).get("matched_pid_process"),
        all(report["configured"].get("props_checks", {}).values()),
        all_pass("configured", "singles"), all_pass("configured", "batches"), all_pass("configured", "retrieval"),
        all_pass("configured", "task_distinctness"), all_pass("configured", "rejections"), all_pass("configured", "boundary_cases"),
        report["configured"].get("final_query_batch", {}).get("pass"),
        report["configured"].get("final_document_batch", {}).get("pass"),
        report["configured"].get("final_single_recovery", {}).get("pass"),
        all(report["configured"].get("log_checks", {}).values()),
        report["configured"].get("exit_code") == 0,
        report["configured"].get("source_unchanged_after_mode"),
        report["configured"].get("ioreg", {}).get("matched_pid_process"),
        report["source"].get("unchanged_after_all_services"),
        report["source"].get("config_sentence_transformers_unchanged"),
        ref_source_match,
    ]
    report["checks"] = [bool(x) for x in checks]
    report["ok"] = all(report["checks"])
    report["outputs"] = {
        "json": prefix + ".json", "markdown": prefix + ".md", "responses": prefix + ".responses.json",
        "official_service_log": prefix + ".official-service.log",
        "configured_service_log": prefix + ".configured-service.log",
        "help": prefix + ".help.txt",
        "official_ioreg_during": prefix + ".official.ane-ioreg-during.txt",
        "official_ioreg_h11anein": prefix + ".official.ane-ioreg-H11ANEIn.txt",
        "configured_ioreg_during": prefix + ".configured.ane-ioreg-during.txt",
        "configured_ioreg_h11anein": prefix + ".configured.ane-ioreg-H11ANEIn.txt",
    }
    return finish(report, raw_store, evidence_dir, prefix)


def fnum(value, digits=6):
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, (int, float)):
        return f"{float(value):.{digits}f}" if isinstance(value, float) else str(value)
    return str(value)


def marker(ok):
    return "PASS" if ok else "FAIL"


def cell(text):
    return str(text).replace("|", "\\|").replace("\n", " ")


def finish(report, raw_store, evidence_dir, prefix):
    (evidence_dir / (prefix + ".responses.json")).write_text(json.dumps(raw_store, ensure_ascii=False, indent=2), encoding="utf-8")
    (evidence_dir / (prefix + ".json")).write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    (evidence_dir / (prefix + ".md")).write_text(render_markdown(report, prefix) + "\n", encoding="utf-8")
    print(json.dumps({
        "ok": report.get("ok"), "error": report.get("error"),
        "official": {"singles": len(report.get("official", {}).get("singles", [])),
                     "batches": len(report.get("official", {}).get("batches", [])),
                     "retrieval": len(report.get("official", {}).get("retrieval", [])),
                     "rejections": len(report.get("official", {}).get("rejections", []))},
        "configured": {"singles": len(report.get("configured", {}).get("singles", [])),
                       "batches": len(report.get("configured", {}).get("batches", [])),
                       "retrieval": len(report.get("configured", {}).get("retrieval", [])),
                       "rejections": len(report.get("configured", {}).get("rejections", [])),
                       "boundary": len(report.get("configured", {}).get("boundary_cases", [])),
                       "task_distinctness": len(report.get("configured", {}).get("task_distinctness", []))},
        "source_unchanged": report.get("source", {}).get("unchanged_after_all_services"),
        "config_unchanged": report.get("source", {}).get("config_sentence_transformers_unchanged"),
    }, ensure_ascii=False, indent=2))
    return report


def render_singles(lines, mode_report):
    lines += ["", "### 单条基线（逐项输入/预期/实际）", "",
              "| task | item | 输入 | type/prompt_name | 维度 | HTTP | 宽度 | 有限 | bf16 | L2 范数误差 | 官方余弦 | 期望/实际 tokens | 签名 | 结果 |",
              "| --- | --- | --- | --- | ---: | ---: | ---: | --- | --- | ---: | ---: | --- | --- | --- |"]
    for row in mode_report.get("singles", []):
        a, e = row["actual"], row["expected"]
        lines.append("| " + " | ".join([
            row["task"], row["item_id"], "§" + cell(row["input"]) + "§",
            (str(row.get("input_type")) + "/" + str(row.get("prompt_name") or "-")),
            str(row["request_dimensions"]), str(a.get("http")), str(a.get("width")), fnum(a.get("finite")),
            fnum(a.get("bf16_representable")), fnum(a.get("l2_norm_error"), 9), fnum(a.get("cosine_vs_official"), 9),
            str(e.get("tokens")) + "/" + str(a.get("usage_prompt_tokens")),
            marker(a.get("index_signature") == e.get("index_signature")), marker(row["pass"])]) + " |")


def render_batches_and_items(lines, mode_report):
    lines += ["", "### 批次总览（逐项输入/预期/实际）", "",
              "| batch | 输入 | tasks | 维度 | HTTP | data | 期望 tokens | 实际 usage | 与单条 max_abs_diff | 最小官方余弦 | 字段/签名 | 结果 |",
              "| --- | --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | --- | --- |"]
    for row in mode_report.get("batches", []):
        if row.get("label", "").find("recovery after") >= 0:
            pass
        inputs = " / ".join(x if len(x) <= 26 else x[:23] + "..." for x in row.get("inputs", []))
        lines.append("| " + " | ".join([
            cell(row["label"]), "§" + cell(inputs) + "§", cell(",".join(row.get("item_tasks", []))),
            str(row.get("effective_dimensions")), str(row.get("http")), str(row.get("data_length")),
            str(row.get("expected_tokens")), str(row.get("usage_prompt_tokens")) + "/" + str(row.get("usage_total_tokens")),
            fnum(row.get("max_abs_diff_vs_single"), 9), fnum(row.get("min_cosine_vs_official"), 9),
            marker(row.get("fields_ok") and row.get("usage_ok")), marker(row["pass"])]) + " |")
    lines += ["", "### 逐样本明细（输入/预期/实际）", "",
              "| batch | pos | input id | 输入 | task | 预期参考/单条tokens | 实际 index/object | 宽度 | 有限 | bf16 | L2 范数误差 | 与单条 max_abs_diff | 官方余弦 | 结果 |",
              "| --- | ---: | --- | --- | --- | --- | --- | ---: | --- | --- | ---: | ---: | ---: | --- |"]
    for row in mode_report.get("batches", []):
        for item in row.get("items", []):
            a, e = item["actual"], item["expected"]
            lines.append("| " + " | ".join([
                cell(row["label"]), str(item["position"]), cell(item["input_id"]), "§" + cell(item["input"]) + "§",
                cell(item["task"]), cell(str(e.get("reference_case")) + " / " + str(e.get("tokens")) + " tokens"),
                str(a.get("index")) + "/" + str(a.get("object")), str(a.get("width")), fnum(a.get("finite")),
                fnum(a.get("bf16_representable")), fnum(a.get("l2_norm_error"), 9),
                fnum(a.get("max_abs_diff_vs_single"), 9), fnum(a.get("cosine_vs_official"), 9),
                marker(item["ok"])]) + " |")


def render_retrieval(lines, mode_report):
    lines += ["", "### 真实检索排序 Top-K 对照（官方 PyTorch CPU FP32 vs 真实引擎批量向量）", "",
              "- 精选 5 文档索引 × 3 查询：Top-3 严格排序对照（参考 Top-3/4 间隔 ≥0.086）；全量 10 文档 × 5 查询：Top-1 严格排序对照（参考 Top-1/2 间隔 ≥0.18）。", "",
              "| 维度 | K | query | 输入 | 预期 Top-K（官方余弦） | 实际 Top-K（引擎余弦） | 排序一致 | 官方 Top-K/(K+1) 间隔 | query 对官方余弦 | 结果 |",
              "| ---: | ---: | --- | --- | --- | --- | --- | ---: | ---: | --- |"]
    for row in mode_report.get("retrieval", []):
        for q in row.get("queries", []):
            exp = "; ".join(x["document_id"] + ":" + fnum(x["cosine"], 4) for x in q["expected_top_k"])
            act = "; ".join(x["document_id"] + ":" + fnum(x["cosine"], 4) for x in q["actual_top_k"])
            lines.append("| " + " | ".join([
                str(row["dimensions"]), str(row.get("top_k", TOP_K)), cell(q["query_id"]), "§" + cell(q["query"]) + "§",
                cell(exp), cell(act), fnum(q.get("ranking_match")), fnum(q.get("reference_topk_next_gap"), 6),
                fnum(q.get("query_cosine_vs_official"), 9), marker(q["pass"])]) + " |")


def render_rejections(lines, mode_report):
    lines += ["", "### 批量异常拒绝与立即恢复（逐项输入/预期/实际）", "",
              "| 拒绝项 | 预期 | HTTP | 实际 error | 实际 tokens | 含 data | 拒绝期间前向数 | 拒绝日志 | 恢复请求 | 恢复 HTTP | 恢复逐值等于单条 | 恢复字节等于拒绝前基线 | 恢复 max_abs_diff | 结果 |",
              "| --- | --- | ---: | --- | ---: | --- | ---: | --- | --- | ---: | --- | --- | ---: | --- |"]
    for row in mode_report.get("rejections", []):
        rec = row.get("recovery", {})
        logs = "; ".join(
            "index=" + str(x.get("index")) + ",tokens=" + str(x.get("tokens")) + ",limit=" + str(x.get("limit")) + ",reason=" + str(x.get("reason", "-"))
            for x in row.get("engine_rejected_log", [])) or "-"
        lines.append("| " + " | ".join([
            cell(row["label"]), cell(row["expected"]), str(row["http"]), "§" + cell(row.get("error") or "") + "§",
            str(row.get("actual_token_count") or "-"), fnum(row.get("has_data_field")), str(row.get("engine_requests_during_reject")),
            cell(logs), cell(rec.get("label")), str(rec.get("http")),
            fnum(rec.get("usage_ok") and rec.get("fields_ok") and rec.get("max_abs_diff_vs_single") == 0.0) +
            "（max_abs_diff=" + fnum(rec.get("max_abs_diff_vs_single"), 9) + "）",
            fnum(rec.get("byte_identical_to_pre_rejection_baseline")), fnum(rec.get("max_abs_diff_vs_single"), 9),
            marker(row["pass"])]) + " |")


def render_mode_section(lines, heading, mode_report, intro):
    lines += ["", heading, "", intro]
    if mode_report.get("error"):
        lines += ["", "- 采集未完成：" + str(mode_report.get("error")), "- 退出码：" + str(mode_report.get("exit_code")),
                  "- 日志尾部：", "", "§§§", str(mode_report.get("log_text_tail", "")), "§§§"]
        return
    props = mode_report.get("props", {}).get("body", {})
    lines += [
        "", "- 服务命令：§" + " ".join(mode_report.get("command", [])) + "§；端口 " + str(mode_report.get("port")),
        "- /props：" + ",".join(k + "=" + marker(v) for k, v in mode_report.get("props_checks", {}).items()),
        "- 准备/缓存启动日志：§" + str(mode_report.get("prepared_line")) + "§",
        "- 就绪：首次 /health " + str(mode_report.get("loading", {}).get("first_health_status")) + "，loading 采样 " +
        str(mode_report.get("loading", {}).get("loading_health_samples")) + " 次，就绪墙钟 " +
        fnum(mode_report.get("loading", {}).get("ready_wall_ms"), 1) + " ms；SIGTERM 退出码 " + str(mode_report.get("exit_code")),
        "- 单进程只服务一个模型：" + marker(props.get("model") == MODEL_ID) + "（model/effective_profile=" +
        str(props.get("model")) + "/" + str(props.get("effective_profile")) + "）",
    ]
    render_singles(lines, mode_report)
    render_batches_and_items(lines, mode_report)
    render_retrieval(lines, mode_report)
    render_rejections(lines, mode_report)
    if mode_report.get("task_distinctness"):
        lines += ["", "### 任务前缀方向差异（配置模板）", "",
                  "| 维度 | query/raw | document/raw | Classification/raw | Classification/document | 结果 |",
                  "| ---: | ---: | ---: | ---: | ---: | --- |"]
        for row in mode_report["task_distinctness"]:
            lines.append("| " + " | ".join([
                str(row["dimensions"]), fnum(row["query_q_ane_vs_raw_reference"], 9),
                fnum(row["document_d_ane_vs_raw_reference"], 9),
                fnum(row["classification_d_ane_vs_raw_reference"], 9),
                fnum(row["classification_d_ane_vs_document_vector"], 9), marker(row["pass"])]) + " |")
    if mode_report.get("boundary_cases"):
        lines += ["", "### 预算边界正例", "",
                  "| 用例 | 输入 | 预期 | 实际 HTTP/data/usage | 结果 |", "| --- | --- | --- | --- | --- |"]
        for row in mode_report["boundary_cases"]:
            lines.append("| " + " | ".join([
                cell(row["label"]), "§" + cell(row["request_body"]) + "§", cell(row["expected"]),
                str(row.get("http")) + "/" + str(row.get("data_length")) + "/" + str(row.get("actual_tokens")) +
                "（期望 " + str(row.get("expected_tokens")) + "）", marker(row["pass"])]) + " |")
    if mode_report.get("final_query_batch"):
        fq = mode_report["final_query_batch"]
        lines += ["", "- 最终恢复批次：§" + str(fq.get("label")) + "§ HTTP " + str(fq.get("http")) +
                  "，与拒绝前基线逐字节一致：" + marker(fq.get("byte_identical_to_pre_rejection_baseline")) +
                  "，通过：" + marker(fq.get("pass")) + "。"]
    if mode_report.get("final_document_batch"):
        fq = mode_report["final_document_batch"]
        lines += ["- 最终恢复 document 批次：§" + str(fq.get("label")) + "§ HTTP " + str(fq.get("http")) +
                  "，与拒绝前基线逐字节一致：" + marker(fq.get("byte_identical_to_pre_rejection_baseline")) +
                  "，通过：" + marker(fq.get("pass")) + "。"]
    if mode_report.get("final_single_recovery"):
        fs = mode_report["final_single_recovery"]
        lines += ["- 最终单条恢复：HTTP " + str(fs.get("actual", {}).get("http")) + "，官方余弦 " +
                  fnum(fs.get("actual", {}).get("cosine_vs_official"), 9) + "，逐值等于拒绝前单条基线：" +
                  marker(fs.get("byte_identical_to_pre_rejection_single")) + "，通过：" + marker(fs.get("pass")) + "。"]


def render_logs_and_perf(lines, mode_report, mode):
    parsed = mode_report.get("log_parsed", {})
    lines += ["", "### " + mode + " 服务日志与隔离证据", "",
              "- 日志检查：" + ", ".join(k + "=" + marker(v) for k, v in mode_report.get("log_checks", {}).items()),
              "- 评测前向日志条数：" + str(len(parsed.get("requests", []))) + "（每条确认 ane_layers=24 ane_kernels=96）；" +
              "批次摘要 " + str(len(parsed.get("batches", []))) + " 条；拒绝日志 " + str(len(parsed.get("rejected", []))) + " 条。",
              "- 批次摘要（来自真实服务日志）：", "", "§§§"]
    for b in parsed.get("batches", []):
        lines.append("wemm batch ok: " + " ".join(f"{k}={v}" for k, v in b.items() if k != "raw_line"))
    lines += ["§§§", "- 整批拒绝日志：", "", "§§§"]
    for r in parsed.get("rejected", []):
        lines.append(r.get("raw_line", json.dumps(r, ensure_ascii=False)))
    lines += ["§§§"]
    ioreg = mode_report.get("ioreg", {})
    lines += ["- ioreg：服务 PID=" + str(ioreg.get("pid")) + "，§" + str(ioreg.get("client_creator")) + "§，matched=" +
              marker(ioreg.get("matched_pid_process")) + "；H11ANEIn=" + json.dumps(ioreg.get("h11ane", {}), ensure_ascii=False)]
    perf = mode_report.get("performance", {})
    prep = mode_report.get("prepared")
    lines += ["- 性能：缓存命中 cache_hit=" + str(prep.get("cache_hit") if isinstance(prep, dict) else None) +
              "，准备总耗时 " + str(prep.get("total_prepare_ms") if isinstance(prep, dict) else None) + " ms，峰值 RSS=" +
              fnum(perf.get("peak_rss_mb_from_batches"), 1) + " MB。"]

    def perf_table(perf_data):
        lines.extend(["", "| 类别 | 指标 | 数量 | min | mean | p50 | p95 | max |", "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
        for cls, key in [("batch item", "batch_item_forward_ms"), ("batch item", "batch_item_total_ms"),
                         ("single", "single_item_forward_ms"), ("single", "single_item_total_ms")]:
            d = perf_data.get(key, {})
            lines.append("| " + " | ".join([cls, key.replace("_ms", ""), str(d.get("count", 0)), fnum(d.get("min"), 3),
                                             fnum(d.get("mean"), 3), fnum(d.get("p50"), 3), fnum(d.get("p95"), 3),
                                             fnum(d.get("max"), 3)]) + " |")
        lines.extend(["", "| 批次 | 样本 | 真实 tokens | 维度 | 服务 batch total_ms | HTTP wall_ms | 有效 tokens/s | 有效 samples/s | 每项 forward_ms | 每项 tokens |",
                      "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |"])
        for row in perf_data.get("service_batch_effective_throughput", []):
            lines.append("| " + " | ".join([
                cell(row["label"]), str(row["samples"]), str(row["total_tokens"]), str(row["dimensions"]),
                fnum(row["service_batch_total_ms"], 3), fnum(row["http_wall_ms"], 3),
                fnum(row["effective_tokens_per_s"], 1), fnum(row["effective_samples_per_s"], 2),
                ", ".join(fnum(x, 3) for x in row["item_forward_ms"]), ", ".join(str(x) for x in row["item_tokens"])]) + " |")

    perf_table(perf)


def render_markdown(report, prefix):
    lines = []
    host = report.get("host", {})
    lines += [
        "# T25d WeMM 批量检索联验证据（真实引擎进程）", "",
        "- 工单：GhostAneEmbed #34 [T25d] WeMM 批量检索联验（父项 Home Repo #13，用户故事 3、15、16）",
        "- 采集时间（UTC）：" + str(report.get("generated_at")),
        "- 工作目录：§" + str(report.get("workdir")) + "§",
        "- 主机：" + str(host.get("platform")) + " / " + str(host.get("machine")) + " / macOS " + str(host.get("macos")),
        "- 原生二进制：§" + str(report.get("binary_sha256")) + "§（§" + str(report.get("exe")) + "§，C++/ObjC++ 引擎，运行时零 Python 依赖）",
        "- 模型：§" + str(report.get("model", {}).get("id")) + "§ @ §" + str(report.get("model", {}).get("revision")) + "§；只读源目录 §" + str(report.get("model", {}).get("dir")) + "§",
        "- 官方参考：§" + str(report.get("reference", {}).get("dir")) + "§，manifest sha256 §" + str(report.get("reference", {}).get("manifest_sha256")) +
        "§，vectors.json sha256 §" + str(report.get("reference", {}).get("vectors_sha256")) +
        "§（外部官方 PyTorch CPU FP32 独立生成，34 cases × 5 维 = 170 向量，bf16_prefix；manifest source_files 与只读源独立 hash 一致：" +
        marker(report.get("reference", {}).get("source_files_match_model")) + "）",
        "- 外部环境：仅采集/参考生成脚本使用 Python/numpy/torch；§ghost-ane-embed§ 运行时零 Python 依赖",
        "- 机器可读主结果：§docs/evidence/" + prefix + ".json§；原始 HTTP 请求/响应：§" + prefix + ".responses.json§；官方目录服务日志：§" +
        prefix + ".official-service.log§；测试模板服务日志：§" + prefix + ".configured-service.log§",
        "",
    ]
    lines += ["## 输入版本、只读源指纹与配置", "",
              "| 只读源文件 | 独立 SHA-256（标准库 hashlib） | /props 实际 | 结果 |", "| --- | --- | --- | --- |"]
    props = report.get("official", {}).get("props", {}).get("body", {})
    for name, digest in report.get("source", {}).get("files", {}).items():
        actual = props.get("weight_source_files", {}).get(name) if isinstance(props.get("weight_source_files"), dict) else None
        lines.append("| §" + name + "§ | §" + digest + "§ | §" + str(actual) + "§ | " + marker(actual == digest) + " |")
    lines += ["",
              "- 权重源聚合指纹（独立 hashlib §GhostAneEmbed|weight-source-v1§）：§" + str(report.get("source", {}).get("weight_source_sha256")) +
              "§；/props 实际 §" + str(props.get("weight_source_sha256")) + "§",
              "- 聚合预像：§" + str(report.get("source", {}).get("weight_source_preimage")) + "§",
              "- 只读源目录快照（条目/大小/mtime）：official 服务前后一致 " + marker(report.get("official", {}).get("source_unchanged_after_mode")) +
              "；configured 服务前后一致 " + marker(report.get("configured", {}).get("source_unchanged_after_mode")) +
              "；两次服务总前后一致 " + marker(report.get("source", {}).get("unchanged_after_all_services")),
              "- 官方 §config_sentence_transformers.json§ SHA-256 前后不变：" + marker(report.get("source", {}).get("config_sentence_transformers_unchanged")) +
              "（§" + str(report.get("source", {}).get("config_sentence_transformers_sha256_before")) + "§）",
              "- 实际档位：§requested_quant=" + REQUESTED_QUANT + "§、§profile/effective_profile=" + PROFILE + "§、§compute_units=" + COMPUTE_UNITS +
              "§、§source_dtype=bf16-safetensors§、固定 64-token 短桶；单进程只服务 wemm-embedding-omni-0.9b",
              "- 官方目录实际配置事实：§prompts=" + json.dumps(report.get("reference", {}).get("official_config_prompts"), ensure_ascii=False) +
              "§（raw/query/document 只走原生用户轮 + §<embedding>§，不编造前缀）",
              "- 第二段配置模板说明：" + str(report.get("runtime", {}).get("configured_prompts_note")) + "；测试 prompts=" +
              json.dumps(report.get("reference", {}).get("test_prompts"), ensure_ascii=False) +
              "；临时目录 §" + str(report.get("runtime", {}).get("configured_model_dir")) + "§（官方只读 config/tokenizer/weights 符号链接 + 临时 prompts 配置 sha256 §" +
              str(report.get("runtime", {}).get("configured_prompts_config_sha256")) + "§）",
              "- CLI --help 检查：" + ", ".join(k + "=" + marker(v) for k, v in report.get("help", {}).get("checks", {}).items()) +
              "（exit " + str(report.get("help", {}).get("exit_code")) + "）",
              "",
              "## 契约与实现",
              "",
              "- 请求入口：真实引擎只通过公开 CLI/HTTP 运行；本次新增/复用统一任务批处理接缝 §EmbeddingBackend::embed_text_batch(std::vector<TextRequest>, ...)§。默认实现按顺序调用 §embed_text§、失败清空输出并加 §batch element at index i:§；保持 Gemma l2 后端既有语义。",
              "- HTTP 层（§src/embedding_http.{h,cpp}§）：所有纯文本批次（字符串数组、嵌套纯文本 messages 组、全文本扁平对象数组及其逐项 §input_type§）组装有序 §TextRequest{text,input_type,prompt_name,dimensions}§ 经一次 §embed_text_batch§ 调用；同一批仅允许一个已校验 MRL 维度；响应仍统一校验宽度、有限值、逐项 index、usage 求和、§bf16_prefix§ 归一化协议与逐维 §index_signature§。",
              "- WeMM 后端（§src/wemm_embedding.{h,cpp}§）：覆写 §embed_text_batch§，整批持有单一推理互斥锁；阶段 1 对每项调用既有 §apply_wemm_task_prompt§（raw/query/document/prompt_name、已带模板幂等、畸形包装诊断）再 §tokenize_raw_text_locked§ 校验 64-token 预算，任一拒绝即整批 400/带失败下标、清空输出且不进入任何 ANE 前向；阶段 2 逐项 §forward_short§，每次前向新分配缓冲、18 层 GDN 与 6 层全注意力从零状态开始；批摘要日志追加 §tasks=...§ 实际路由标签；旧 §embed_raw_text_batch§ 作为兼容入口委托统一实现。",
              "- 数据驱动模板不变：官方目录 §prompts={}§ 下 query/document 不注入任何前缀；临时目录注入测试用 query/document/Classification 行为只用于验证数据驱动、幂等和预算，不宣称是官方模型随附模板。",
              "- 检索：查询向量使用 query 批次、文档向量使用 document 批次（官方目录使用 raw 等价向量），按余弦相似度排序；预期排序由外部官方 PyTorch CPU FP32 逐维参考向量计算，实际排序由真实引擎批量向量计算。严格排序对照包括精选 5 文档索引 × 3 查询的 Top-3（参考 Top-3/4 间隔 ≥0.086）与全量 10 文档 × 5 查询的 Top-1（参考 Top-1/2 间隔 ≥0.18），避免近并列歧义。",
              "",
              "## 验证结果总览", ""]
    for mode in ("official", "configured"):
        mr = report.get(mode, {})
        if mr.get("error"):
            lines.append("- " + mode + "：采集失败（" + str(mr.get("error")) + "）")
            continue
        items = sum(len(b.get("items", [])) for b in mr.get("batches", []))
        lines.append("- " + mode + "：单条 " + str(len(mr.get("singles", []))) + " 项（PASS " +
                     str(sum(1 for x in mr.get("singles", []) if x["pass"])) + "）；批次 " + str(len(mr.get("batches", []))) +
                     " 个/逐样本 " + str(items) + " 项（PASS " + str(sum(1 for x in mr.get("batches", []) if x["pass"])) +
                     " 批）；检索对照 " + str(len(mr.get("retrieval", []))) + " 项（每维精选 5 文档×3 查询 Top-3 + 全量 10 文档×5 查询 Top-1；PASS " +
                     str(sum(1 for r in mr.get("retrieval", []) if r["pass"])) + " 维）；拒绝恢复 " +
                     str(len(mr.get("rejections", []))) + " 项（PASS " + str(sum(1 for x in mr.get("rejections", []) if x["pass"])) + " 项）")
    lines.append("- 总判定：ok=" + marker(report.get("ok")) + "；检查项 " + str(len(report.get("checks", []))) + " 项，通过 " +
                 str(sum(1 for x in report.get("checks", []) if x)) + " 项。")
    render_mode_section(lines, "## A. 官方目录服务（prompts={}）：raw/query/document 批量与官方 FP32 参考", report.get("official", {}),
                        "官方只读目录保持 §prompts={}§；分别以 query/document 请求五种 MRL 维度批次并与同维度单条逐值对照，检查 index、签名、归一化、usage、官方参考余弦；未配置 prompt_name 整批 400 且零前向，随后立即恢复。")
    render_mode_section(lines, "## B. 临时测试模板服务：数据驱动 query/document/prompt_name 批量、隔离、检索与拒绝恢复", report.get("configured", {}),
                        "临时目录通过只读权重/配置符号链接 + 测试 prompts 注入 query/document/Classification 模板（非官方前缀）。对五维 MRL 分别运行 query/document/Classification 批次与单条基线对照、跨任务方向差异、混合逐项 input_type 对象批、raw 路径、逆序/替换/重复隔离、检索 Top-3、预算/路由拒绝与立即恢复。")
    lines += ["", "## C. 执行日志、硬件跟踪与性能（同条件实测）", ""]
    for mode in ("official", "configured"):
        if report.get(mode, {}).get("error"):
            continue
        render_logs_and_perf(lines, report[mode], mode)
    lines += [
        "", "- 结论：两个真实服务进程均仅在各自单模型下服务；每条成功前向日志记录 §ane_layers=24 ane_kernels=96§ 与请求维度，批摘要记录 §tasks=§ 路由标签及 §isolation=fresh_zero_state_per_item gdn_layers=18 attention_layers=6§；拒绝请求在日志中仅有拒绝记录/零前向。",
        "- 范围与未重复测量：本单聚焦 WeMM-Embedding-Omni-0.9B 的 64-token 短文本批量检索联验（任务前缀、MRL 64/128/256/512/1024、样本隔离、检索排序、拒绝恢复）；长上下文 T24、媒体塔 T40/T23/T41/T42 耗时与显式 --ane-quant fp16 的档位隔离引用对应专项证据，不在本单重复测量。批量为每项独立 64-token 短桶前向（非多样本拼接矩阵批），有效吞吐按批内真实 tokens / batch total_ms 记录。",
        "",
        "## 验证命令与退出码", "",
        "- 采集命令（在隔离 HOME/CFFIXED_USER_HOME=/tmp/ghostane-t25d-home、TMPDIR=/tmp/ghostane-t25d-tmp 下，且仅在 ANE 独占窗口内重放）：",
        "  §HOME=/tmp/ghostane-t25d-home CFFIXED_USER_HOME=/tmp/ghostane-t25d-home TMPDIR=/tmp/ghostane-t25d-tmp /Volumes/外挂/cache/wemm-ref-venv/bin/python -B tools/t25d_reference/collect_evidence.py --exe ./build/ghost-ane-embed --model-dir /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official --reference-dir tools/t25d_reference/references/WeMM-Embedding-Omni-0.9B-t25d --cache-dir /Volumes/外挂/cache/ghostane-t25d-cache --evidence-dir docs/evidence --prefix " + prefix + "§",
        "- 采集器退出码：本报告 ok=" + marker(report.get("ok")) + "；official 服务 SIGTERM 退出码 " + str(report.get("official", {}).get("exit_code")) +
        "；configured 服务 SIGTERM 退出码 " + str(report.get("configured", {}).get("exit_code")) + "。",
        "- 配套验证原始输出：§" + prefix + ".serving-blackbox.txt§（真实进程 C++ 黑盒）、§" + prefix + ".embedding-http-tests.txt§（纯单测）、§" + prefix + ".unit-tests.txt§（秒级回归）、§" + prefix + ".ctest.txt§（CTest）。",
        "- 离线参考复现：§python -B tools/t25d_reference/generate_reference.py --model-dir /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official --out tools/t25d_reference/references/WeMM-Embedding-Omni-0.9B-t25d§（需先移走旧参考目录；不在引擎运行时使用）。",
        "",
    ]
    return "\n".join(lines).replace("§", chr(96))


def main():
    parser = argparse.ArgumentParser(description="Collect T25d WeMM batch retrieval evidence from real engine processes")
    parser.add_argument("--exe", default="./build/ghost-ane-embed")
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--reference-dir", default="tools/t25d_reference/references/WeMM-Embedding-Omni-0.9B-t25d")
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--evidence-dir", default="docs/evidence")
    parser.add_argument("--prefix", default="t25d-wemm-batch-retrieval")
    parser.add_argument("--wait-seconds", type=float, default=240.0)
    args = parser.parse_args()
    report = collect(args)
    return 0 if report.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
