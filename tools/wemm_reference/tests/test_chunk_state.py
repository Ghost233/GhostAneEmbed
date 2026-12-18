import io
import json
import tempfile
import unittest
from argparse import Namespace
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from wemm_reference import chunk_state


class ChunkStateToolTest(unittest.TestCase):
    def test_deterministic_cases_match_committed_file(self):
        root = Path(__file__).resolve().parents[1]
        payload = json.loads((root / "cases" / "long-sequence.json").read_text(encoding="utf-8"))
        self.assertEqual([len(case["input_ids"]) for case in payload["cases"]],
                         [64, 512, 2048, 8192, 32768])
        for case in payload["cases"]:
            length = len(case["input_ids"])
            ids = case["input_ids"]
            self.assertEqual(case["id"], f"long-{length}")
            self.assertEqual(ids, [1000 + (i * 7919) % 200000 for i in range(length - 1)] + [248077])
            self.assertEqual(chunk_state.input_fingerprint(ids), chunk_state.input_fingerprint(ids))
        plan = chunk_state.parse_probe_plan("64:7,64;512:7,333,1000")
        self.assertEqual(plan, {64: [7, 64], 512: [7, 333, 1000]})

    def _make_reference(self, directory):
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "manifest.json").write_text(json.dumps({"cases": [{"id": "case-a"}], "inputs_sha256": "abc"}))
        vectors = {"case-a__2": np.array([0.6, 0.8], dtype=np.float32),
                   "case-a__4": np.array([0.3, 0.4, 0.5, 0.6], dtype=np.float32)}
        np.savez(directory / "vectors.npz", **vectors)
        (directory / "vectors.json").write_text(json.dumps({"case-a": {"2": "case-a__2", "4": "case-a__4"}}))
        (directory / "boundaries.json").write_text(json.dumps({"case-a": [2, 4]}))

    def _candidate(self, path, chunk_vectors):
        results = []
        for schedule, vectors in (("whole", {"2": [0.6, 0.8], "4": [0.3, 0.4, 0.5, 0.6]}),
                                  ("chunk-2", chunk_vectors)):
            for dim, vector in vectors.items():
                results.append({"case": "case-a", "schedule": schedule, "chunk_size": 4 if schedule == "whole" else 2,
                                "dimension": int(dim), "embedding": list(map(float, vector))})
        candidate = {"status": "passed", "results": results,
                     "cases": [{"case": "case-a", "baseline": {"chunk_boundaries": [4]},
                                "schedules": [{"chunk_size": 2, "chunk_boundaries": [2, 4]}]}]}
        path.write_text(json.dumps(candidate))
        return path

    def _run_compare(self, reference, candidate):
        out = io.StringIO()
        with redirect_stdout(out):
            code = chunk_state.command_chunk_compare(Namespace(reference_dir=str(reference),
                                                                candidate=str(candidate), profile="fp32"))
        return code, out.getvalue()

    def test_compare_accepts_matching_schedules_and_probes(self):
        with tempfile.TemporaryDirectory() as tmp:
            ref, cand = Path(tmp) / "ref", Path(tmp) / "cand.json"
            self._make_reference(ref)
            self._candidate(cand, {"2": [0.6, 0.8], "4": [0.3, 0.4, 0.5, 0.6]})
            code, output = self._run_compare(ref, cand)
            self.assertEqual(code, 0, output)
            self.assertIn("4 vector comparisons", output)
            self.assertIn("3 boundary probes verified", output)

    def test_compare_rejects_tampered_schedule_and_missing_probe(self):
        with tempfile.TemporaryDirectory() as tmp:
            ref, cand = Path(tmp) / "ref", Path(tmp) / "cand.json"
            self._make_reference(ref)
            self._candidate(cand, {"2": [-0.6, -0.8], "4": [0.3, 0.4, 0.5, 0.6]})
            code, output = self._run_compare(ref, cand)
            self.assertEqual(code, 1, output)
            self.assertIn("FAIL", output)
            boundaries = json.loads((ref / "boundaries.json").read_text())
            boundaries["case-a"] = [4]
            (ref / "boundaries.json").write_text(json.dumps(boundaries))
            self._candidate(cand, {"2": [0.6, 0.8], "4": [0.3, 0.4, 0.5, 0.6]})
            code, output = self._run_compare(ref, cand)
            self.assertEqual(code, 1, output)
            self.assertIn("missing probes", output)


if __name__ == "__main__":
    unittest.main()
