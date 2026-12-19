#!/usr/bin/env python3
"""Independent post-verification of captured T24 real-service HTTP responses.

External acceptance tooling only. Reads the raw .response.json files and
records.jsonl captured by wemm_long_context_blackbox_tests with
GHOSTANE_T24_EVIDENCE_DIR, recomputes norm/bf16/cosine/max-abs against the
official PyTorch long-text reference package, and writes machine-readable
JSON plus a human-readable Markdown evidence report.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import platform
import sys
from pathlib import Path

import numpy as np

SERVICE_CONFIG = {
    "A": {"context_length": 32768, "max_context_length": 32768, "allow_truncate": False,
          "truncation_policy": "reject-overlong"},
    "B": {"context_length": 512, "max_context_length": 32768, "allow_truncate": True,
          "truncation_policy": "explicit-truncate-to-context-limit"},
    "C": {"context_length": 32768, "max_context_length": 32768, "allow_truncate": True,
          "truncation_policy": "explicit-truncate-to-context-limit"},
    "D": {"context_length": 64, "max_context_length": 32768, "allow_truncate": True,
          "truncation_policy": "explicit-truncate-to-context-limit"},
}


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def bf16_representable(values):
    arr = np.asarray(values, dtype=np.float32)
    bits = arr.view(np.uint32)
    return bool(np.all((bits & np.uint32(0xFFFF)) == 0))


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence-dir", required=True)
    parser.add_argument("--reference-dir", required=True)
    parser.add_argument("--cases", required=True)
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--out-md", required=True)
    args = parser.parse_args(argv)

    evidence_dir = Path(args.evidence_dir)
    reference_dir = Path(args.reference_dir)
    manifest = json.loads((reference_dir / "manifest.json").read_text(encoding="utf-8"))
    cases_payload = json.loads(Path(args.cases).read_text(encoding="utf-8"))
    case_texts = {row["id"]: row["text"] for row in cases_payload["cases"]}
    ref_meta = {row["id"]: row for row in manifest["cases"]}
    text_original_tokens = {}
    for cid, row in ref_meta.items():
        if cid in case_texts:
            text_original_tokens[case_texts[cid]] = int(row["original_tokens"])
    npz = np.load(reference_dir / "vectors.npz")
    records = []
    for line in (evidence_dir / "records.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(json.loads(line))

    rows = []
    failures = 0
    for record in records:
        rid = record["id"]
        service = rid[0]
        cfg = SERVICE_CONFIG.get(service, {})
        raw = (evidence_dir / record["response_file"]).read_text(encoding="utf-8")
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            payload = None
        status = int(record["http_status"])
        kind = record.get("kind", "embedding")
        if kind == "props":
            ok = False
            doc = payload
            if record.get("request") == "/v1/models":
                # /v1/models wraps the identical capability document in data[0].
                if isinstance(payload, dict) and isinstance(payload.get("data"), list) and len(payload["data"]) == 1:
                    doc = payload["data"][0]
                    ok_wrapper = payload.get("object") == "list"
                else:
                    doc = None
                    ok_wrapper = False
            else:
                ok_wrapper = True
            if status == 200 and isinstance(doc, dict) and cfg:
                ok = bool(ok_wrapper and
                          doc.get("context_length") == cfg["context_length"] and
                          doc.get("max_context_length") == cfg["max_context_length"] and
                          doc.get("allow_truncate") is cfg["allow_truncate"] and
                          doc.get("truncation_policy") == cfg["truncation_policy"] and
                          doc.get("function") == "wemm_ane_24l_64" and
                          doc.get("bucket_tokens") == 64 and
                          doc.get("normalization") == "bf16_prefix")
            failures += not ok
            rows.append({"id": rid, "kind": "props", "path": record["request"], "http_status": status,
                         "expectation": record["expectation"],
                         "context_length": doc.get("context_length") if isinstance(doc, dict) else None,
                         "max_context_length": doc.get("max_context_length") if isinstance(doc, dict) else None,
                         "allow_truncate": doc.get("allow_truncate") if isinstance(doc, dict) else None,
                         "truncation_policy": doc.get("truncation_policy") if isinstance(doc, dict) else None,
                         "actual_ok": bool(ok), "response_file": record["response_file"]})
            continue
        request_text = ""
        try:
            request_obj = json.loads(record["request"])
            request_input = request_obj.get("input")
        except Exception:
            request_input = None
        if isinstance(request_input, str):
            request_text = request_input
        elif isinstance(request_input, list) and all(isinstance(x, str) for x in request_input):
            request_text = "\n".join(request_input)
        row = {
            "id": rid, "service": service, "kind": kind,
            "input_kind": "text" if isinstance(request_input, str) else ("batch" if isinstance(request_input, list) else "other"),
            "input_chars": len(request_text),
            "input_sha256": hashlib.sha256(request_text.encode("utf-8")).hexdigest(),
            "input_preview": request_text[:96],
            "request_sha256": hashlib.sha256(record["request"].encode("utf-8")).hexdigest(),
            "reference_case": record.get("reference_case", ""),
            "expectation": record.get("expectation", ""),
            "http_status": status,
            "elapsed_ms": record.get("elapsed_ms"),
            "response_file": record.get("response_file"),
        }
        if status == 200 and isinstance(payload, dict):
            data = payload.get("data", [])
            row["usage_prompt_tokens"] = payload.get("usage", {}).get("prompt_tokens")
            row["usage_total_tokens"] = payload.get("usage", {}).get("total_tokens")
            row["response_context_length"] = payload.get("context_length")
            row["response_max_context_length"] = payload.get("max_context_length")
            row["response_allow_truncate"] = payload.get("allow_truncate")
            row["response_truncation_policy"] = payload.get("truncation_policy")
            row["items"] = []
            for item in data:
                values = item.get("embedding", [])
                arr = np.asarray(values, dtype=np.float64)
                norm = float(np.linalg.norm(arr)) if arr.size else float("nan")
                item_row = {
                    "index": item.get("index"),
                    "dimension": len(values),
                    "finite": bool(arr.size and np.isfinite(arr).all()),
                    "bf16_representable": bf16_representable(values),
                    "l2_norm": norm,
                    "norm_error": abs(norm - 1.0) if math.isfinite(norm) else float("nan"),
                    "truncated": item.get("truncated"),
                    "original_tokens": item.get("original_tokens"),
                    "evaluated_tokens": item.get("evaluated_tokens"),
                    "chunks": item.get("chunks"),
                }
                ref_case = record.get("reference_case", "")
                if ref_case and isinstance(request_input, str):
                    dim = len(values)
                    ref_vec = npz[f"{ref_case}__{dim}"].astype(np.float64)
                    if ref_vec.shape[0] == dim and arr.size == dim and norm > 0:
                        dot = float(np.dot(arr, ref_vec))
                        ref_norm = float(np.linalg.norm(ref_vec))
                        item_row["cosine_vs_official"] = dot / (norm * ref_norm)
                        item_row["max_abs_diff_vs_official"] = float(np.max(np.abs(arr - ref_vec)))
                    else:
                        item_row["cosine_vs_official"] = None
                item_row["actual_ok"] = bool(
                    item_row["finite"] and item_row["bf16_representable"] and
                    item_row["norm_error"] <= 0.005 and
                    (item_row.get("cosine_vs_official") is None or item_row["cosine_vs_official"] >= 0.999))
                row["items"].append(item_row)
            row["top_truncated"] = payload.get("truncated")
            row["top_original_tokens"] = payload.get("original_tokens")
            row["top_function"] = payload.get("function")
            row["top_bucket_tokens"] = payload.get("bucket_tokens")
            row["top_dimensions"] = payload.get("dimensions")
            row["top_normalization"] = payload.get("normalization")
            row["top_model"] = payload.get("model")
        elif status == 400 and isinstance(payload, dict):
            row["error"] = payload.get("error")
            row["no_data_field"] = "data" not in raw
        if status == 200 and isinstance(request_input, str) and isinstance(payload, dict):
            ref_case = record.get("reference_case", "")
            if ref_case and cfg:
                original_expected = text_original_tokens.get(request_text)
                evaluated_expected = int(ref_meta[ref_case]["evaluated_tokens"])
                if original_expected is not None:
                    truncated_expected = original_expected > evaluated_expected
                    chunks_expected = (evaluated_expected + 63) // 64
                    row["expected"] = {
                        "original_tokens": original_expected,
                        "evaluated_tokens": evaluated_expected,
                        "truncated": truncated_expected,
                        "chunks": chunks_expected,
                        **cfg,
                    }
                    item = row["items"][0] if row.get("items") else {}
                    row["expected_match"] = bool(
                        len(row.get("items", [])) == 1 and
                        row["top_original_tokens"] == original_expected and
                        row["top_truncated"] is truncated_expected and
                        row["top_function"] == "wemm_ane_24l_64" and
                        row["top_bucket_tokens"] == 64 and
                        row["top_dimensions"] == record["dimension"] and
                        row["top_normalization"] == "bf16_prefix" and
                        row["usage_prompt_tokens"] == evaluated_expected and
                        row["usage_total_tokens"] == evaluated_expected and
                        item.get("original_tokens") == original_expected and
                        item.get("evaluated_tokens") == evaluated_expected and
                        item.get("truncated") is truncated_expected and
                        item.get("chunks") == chunks_expected and
                        row["response_context_length"] == cfg["context_length"] and
                        row["response_max_context_length"] == cfg["max_context_length"] and
                        row["response_allow_truncate"] is cfg["allow_truncate"] and
                        row["response_truncation_policy"] == cfg["truncation_policy"])
                    row["actual_ok"] = bool(all(item.get("actual_ok", False) for item in row["items"]) and
                                            row["expected_match"])
                else:
                    row["actual_ok"] = bool(all(item.get("actual_ok", False) for item in row["items"]))
            else:
                row["actual_ok"] = bool(all(item.get("actual_ok", False) for item in row["items"]))
        elif status == 400:
            error = row.get("error", "")
            if isinstance(payload, dict) and "error" in payload:
                row["expected"] = record.get("expectation", "")
                if "batch element at index 1" in record.get("expectation", ""):
                    bad = not ("batch element at index 1" in error and "too long" in error and
                               "32769" in error and "32768" in error and "--allow-truncate" in error and
                               row.get("no_data_field"))
                else:
                    bad = not ("too long" in error and "32769" in error and "32768" in error and
                               "--allow-truncate" in error and row.get("no_data_field"))
                row["actual_ok"] = not bad
            else:
                row["actual_ok"] = False
        elif status == 200 and isinstance(request_input, list) and isinstance(payload, dict):
            items = row.get("items", [])
            sum_eval = sum((item.get("evaluated_tokens") or 0) for item in items)
            row["batch_usage_matches_evaluated_sum"] = bool(
                payload.get("usage", {}).get("prompt_tokens") == sum_eval and
                payload.get("usage", {}).get("total_tokens") == sum_eval)
            row["actual_ok"] = bool(items and all(item.get("actual_ok", False) for item in items) and
                                    row["batch_usage_matches_evaluated_sum"] and
                                    payload.get("context_length") == cfg.get("context_length") and
                                    payload.get("max_context_length") == cfg.get("max_context_length") and
                                    payload.get("allow_truncate") is cfg.get("allow_truncate"))
        else:
            row["actual_ok"] = False
        row.setdefault("actual_ok", False)
        failures += not row["actual_ok"]
        rows.append(row)

    first_baselines = {}
    for record in records:
        rid = record["id"]
        if "baseline" not in rid:
            continue
        raw = (evidence_dir / record["response_file"]).read_text(encoding="utf-8")
        if rid.endswith("baseline-before"):
            first_baselines[rid[0]] = raw
    recovery = []
    for record in records:
        rid = record["id"]
        if "baseline-after" not in rid:
            continue
        raw = (evidence_dir / record["response_file"]).read_text(encoding="utf-8")
        ok = first_baselines.get(rid[0]) == raw
        failures += not ok
        recovery.append({"id": rid, "byte_identical_to_service_baseline": ok,
                         "response_file": record["response_file"]})
    logs = {}
    for path in sorted(evidence_dir.glob("service-*.log")):
        text = path.read_text(encoding="utf-8", errors="replace")
        logs[path.name] = {"bytes": len(text), "sha256": sha256_file(path),
                           "lines": len(text.splitlines())}
    rejected = [row for row in rows if row["kind"] != "props" and row["http_status"] == 400]
    embeddings = [row for row in rows if row["kind"] == "embedding" and row["http_status"] == 200 and
                  row.get("reference_case")]
    min_cos = min((item.get("cosine_vs_official") for row in embeddings
                   for item in row.get("items", []) if item.get("cosine_vs_official") is not None),
                  default=None)
    max_norm_error = max((item.get("norm_error") for row in embeddings
                          for item in row.get("items", []) if item.get("norm_error") is not None),
                         default=None)
    max_abs = max((item.get("max_abs_diff_vs_official") for row in embeddings
                   for item in row.get("items", []) if item.get("max_abs_diff_vs_official") is not None),
                  default=None)
    result = {
        "task": "GhostAneEmbed #30 [T24] WeMM long-context service",
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "host": {"platform": platform.platform(), "machine": platform.machine(),
                 "python_external_only": platform.python_version(), "numpy": np.__version__},
        "reference": {
            "directory": str(reference_dir),
            "manifest_sha256": sha256_file(reference_dir / "manifest.json"),
            "vectors_sha256": sha256_file(reference_dir / "vectors.npz"),
            "report_sha256": sha256_file(reference_dir / "report.md"),
            "cases": len(ref_meta),
            "vectors": len(npz.files),
            "cases_manifest": ref_meta,
            "vectors_json": json.loads((reference_dir / "vectors.json").read_text(encoding="utf-8")),
        },
        "cases_file": {"path": str(args.cases), "sha256": sha256_file(args.cases)},
        "summary": {
            "records_checked": len(rows),
            "embedding_vectors_checked_against_official": len(embeddings),
            "http_400_rejections": len(rejected),
            "recovery_checks": len(recovery),
            "failures": failures,
            "all_passed": failures == 0,
            "min_cosine_vs_official": min_cos,
            "max_norm_error": max_norm_error,
            "max_abs_diff_vs_official": max_abs,
            "threshold_cosine": 0.999,
            "threshold_norm_error": 0.005,
        },
        "records": rows,
        "recovery": recovery,
        "service_logs": logs,
        "evidence_dir": str(evidence_dir),
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# T24 WeMM 长上下文服务独立复核",
        "",
        f"- 生成时间（UTC）：{result['generated_at_utc']}",
        f"- 参考包：{reference_dir}；cases={len(ref_meta)}，vectors={len(npz.files)}；vectors.npz SHA-256 {result['reference']['vectors_sha256']}",
        f"- 输入文件：{args.cases} SHA-256 {result['cases_file']['sha256']}",
        f"- 汇总：records={len(rows)}，official vector comparisons={len(embeddings)}，HTTP 400 rejections={len(rejected)}，recovery={len(recovery)}，failures={failures}",
        f"- 最小官方余弦：{min_cos}（门限 0.999）；最大范数误差：{max_norm_error}（门限 0.005）；最大绝对差：{max_abs}",
        "",
        "| id | input case | dim | HTTP | orig/eval | truncated | chunks | context | cosine | norm err | 结果 |",
        "| --- | --- | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in rows:
        if row["kind"] == "props":
            continue
        if row.get("http_status") == 400:
            lines.append(f"| {row['id']} | rejection | - | 400 | - | - | - | - | - | - | {'PASS' if row['actual_ok'] else 'FAIL'} |")
            continue
        for item in row.get("items", []):
            cos = item.get("cosine_vs_official")
            cos_text = "n/a" if cos is None else f"{cos:.9f}"
            norm_err = item.get("norm_error")
            norm_text = "n/a" if norm_err is None else f"{norm_err:.6f}"
            lines.append(
                f"| {row['id']} | {row.get('reference_case') or row['input_kind']} | {item.get('dimension')} | "
                f"{row.get('http_status')} | {item.get('original_tokens')}/{item.get('evaluated_tokens')} | "
                f"{item.get('truncated')} | {item.get('chunks')} | {row.get('response_context_length')} | "
                f"{cos_text} | {norm_text} | "
                f"{'PASS' if row.get('actual_ok') and item.get('actual_ok') else 'FAIL'} |")
    lines += ["", "## 恢复与日志", ""]
    for rec in recovery:
        lines.append(f"- {rec['id']}: byte_identical={rec['byte_identical_to_service_baseline']}")
    for name, info in logs.items():
        lines.append(f"- {name}: {info['lines']} lines, {info['bytes']} bytes, sha256 {info['sha256']}")
    Path(args.out_md).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_md).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(result["summary"], ensure_ascii=False))
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
