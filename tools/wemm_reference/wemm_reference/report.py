"""Deterministic markdown evidence reports."""
from __future__ import annotations

import json
from dataclasses import dataclass


@dataclass(frozen=True)
class CheckResult:
    name: str
    expected: str
    actual: str
    passed: bool
    detail: str | None = None


def _cell(value):
    return str(value).replace("|", "\\|").replace("\n", " ")


def render_case_report(case_id, text, tokens, checks):
    lines = [f"### {case_id}", "", f"- Input: {json.dumps(text, ensure_ascii=False)}",
             f"- Tokens: {len(tokens)}",
             f"- Token preview: {_cell(' '.join(tokens[:24]))}", "",
             "| check | expected | actual | result |",
             "| --- | --- | --- | --- |"]
    for check in checks:
        result = "PASS" if check.passed else "FAIL"
        actual = check.actual + (f" ({check.detail})" if check.detail else "")
        lines.append(f"| {_cell(check.name)} | {_cell(check.expected)} | "
                     f"{_cell(actual)} | {result} |")
    return "\n".join(lines) + "\n"


def render_summary(results_by_case):
    checks = [check for checks in results_by_case.values() for check in checks]
    passed = sum(1 for check in checks if check.passed)
    failed = len(checks) - passed
    lines = [f"## Summary", "",
             f"{len(checks)} checks, {passed} passed, {failed} failed."]
    for case_id, checks in results_by_case.items():
        case_failed = sum(1 for check in checks if not check.passed)
        lines.append(f"- {case_id}: {'PASS' if case_failed == 0 else f'FAIL ({case_failed})'}")
    return "\n".join(lines) + "\n"
