"""Replayable input cases for the WeMM reference harness."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
KNOWN_KEYS = {"id", "text", "notes"}


@dataclass(frozen=True)
class Case:
    id: str
    text: str
    notes: str | None = None

    def to_json(self):
        row = {"id": self.id, "text": self.text}
        if self.notes is not None:
            row["notes"] = self.notes
        return row


def validate_cases(raw):
    if not isinstance(raw, list):
        raise ValueError("cases must be a JSON array")
    if not raw:
        raise ValueError("at least one case is required")
    cases, seen = [], set()
    for index, row in enumerate(raw):
        if not isinstance(row, dict):
            raise ValueError(f"case {index} must be an object")
        if "media" in row:
            raise ValueError(
                f"case {index}: media samples belong to the multimodal extension; "
                "this tool covers the text tower only")
        unknown = sorted(set(row) - KNOWN_KEYS)
        if unknown:
            raise ValueError(f"case {index}: unknown keys {unknown}")
        case_id = row.get("id")
        if not isinstance(case_id, str) or not ID_PATTERN.match(case_id):
            raise ValueError(f"case {index}: id must match {ID_PATTERN.pattern}")
        if case_id in seen:
            raise ValueError(f"duplicate case id: {case_id}")
        seen.add(case_id)
        text = row.get("text")
        if not isinstance(text, str):
            raise ValueError(f"case {case_id}: text must be a string")
        notes = row.get("notes")
        if notes is not None and not isinstance(notes, str):
            raise ValueError(f"case {case_id}: notes must be a string")
        cases.append(Case(id=case_id, text=text, notes=notes))
    return cases


def load_cases(path):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        if set(payload) != {"cases"}:
            raise ValueError("a case file object must contain exactly the 'cases' key")
        payload = payload["cases"]
    return validate_cases(payload)
