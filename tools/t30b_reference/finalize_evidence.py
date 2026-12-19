#!/usr/bin/env python3
"""T30b external evidence finalizer (runs only in external acceptance environment).

Reads the collected T30b main report plus the independently collected ane_trace
JSON and media_smoke JSON, injects their summaries and two supplemental checks,
and re-renders the Markdown report. Does not touch ANE or start any service.
Run after collect_evidence.py, ane_trace, and media_smoke.py.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--evidence-dir", default="docs/evidence")
    ap.add_argument("--prefix", default="t30b-wemm-w8a8")
    args = ap.parse_args()
    ev = Path(args.evidence_dir)
    prefix = args.prefix
    report_path = ev / f"{prefix}.json"
    trace_path = ev / f"{prefix}.ane-trace.json"
    media_path = ev / f"{prefix}.media-smoke.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    tr = json.loads(trace_path.read_text(encoding="utf-8"))

    def channel_map(win):
        return {c["group"] + "/" + c["subgroup"] + "/" + c["name"]: c["delta"] for c in win["channels"]}

    summary = {
        "child_exit_code": tr["child_exit_code"],
        "host": tr["host"],
        "instrument": tr["instrument"],
        "interval_ms": tr["interval_ms"],
        "idle_window": {"duration_ms": tr["idle_window"]["duration_ms"],
                        "sample_count": tr["idle_window"]["sample_count"],
                        "channels": channel_map(tr["idle_window"])},
        "workload_window": {"duration_ms": tr["workload_window"]["duration_ms"],
                            "sample_count": tr["workload_window"]["sample_count"],
                            "channels": channel_map(tr["workload_window"])},
    }
    report["ane_trace_summary"] = summary
    wc = summary["workload_window"]["channels"]
    ic = summary["idle_window"]["channels"]
    trace_ok = (tr["child_exit_code"] == 0 and wc.get("PMP0/AF BW/ANE L0 RD", 0) > 0
                and wc.get("PMP0/AF BW/ANE L1 RD+WR", 0) > 0
                and wc.get("PMP0/SOC-NI Util BW/SOC-NI8 ANE UP", 0) > 0
                and wc.get("PMP0/AF BW/ANE L0 RD", 0) > ic.get("PMP0/AF BW/ANE L0 RD", 0))
    media_ok = False
    if media_path.is_file():
        media = json.loads(media_path.read_text(encoding="utf-8"))
        report["media_smoke"] = media
        report["evidence_files"]["media_smoke_json"] = str(media_path.resolve())
        report["evidence_files"]["media_smoke_log"] = str((ev / f"{prefix}.media-smoke.log").resolve())
        media_ok = bool(media.get("ready") and media.get("props_requested_quant") == "w8a8"
                        and media.get("image_text", {}).get("status") == 200
                        and media.get("audio_text", {}).get("status") == 200
                        and media.get("text_recovery", {}).get("ok")
                        and media.get("exit_code") == 0)
    supplemental_names = ("ane_trace_child_exit_zero_and_ANE_channels_nonzero",
                          "media_smoke_w8a8_text_trunk_http200_and_clean_exit")
    base = [x for x in report.get("summary", []) if x.get("check") not in supplemental_names]
    supplemental = [
        {"check": supplemental_names[0], "pass": bool(trace_ok)},
        {"check": supplemental_names[1], "pass": bool(media_ok)},
    ]
    report["supplemental_checks"] = supplemental
    report["summary"] = base + supplemental
    report["failed_checks"] = [x for x in report["summary"] if not x["pass"]]
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")

    spec = importlib.util.spec_from_file_location("t30b_collect_evidence", Path(__file__).resolve().parent / "collect_evidence.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    (ev / f"{prefix}.md").write_text(module.render_markdown(report), encoding="utf-8")
    print(json.dumps({"checks": len(report["summary"]), "failed": report["failed_checks"],
                      "json": str(report_path), "md": str(ev / f"{prefix}.md")}, ensure_ascii=False, indent=1))
    return 0 if not report["failed_checks"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
