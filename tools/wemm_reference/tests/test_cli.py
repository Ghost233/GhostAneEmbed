import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np

from wemm_reference.checkpoints import save_evidence
from wemm_reference.cli import main
from wemm_reference.mrl import pool


def build_reference(directory, hidden, dimensions=(2, 4)):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    manifest = {
        "profile": {"num_layers": 1, "mrl_dimensions": list(dimensions),
                    "output_dimension": max(dimensions),
                    "pooling_normalization": "bf16_full_then_fp32_mrl"},
        "cases": [{"id": "case-a", "text": "hello"}],
    }
    (directory / "manifest.json").write_text(json.dumps(manifest))
    arrays = {
        "tokenization/input_ids": np.array([[1, 2, 3]]),
        "tokenization/attention_mask": np.array([[1, 1, 1]]),
        "tokenization/position_ids": np.array([[[0, 1, 2]]]),
        "embedding/token_embeddings": hidden,
        "recurrence/layer_00.input": hidden,
        "recurrence/layer_00.mixer": hidden,
        "recurrence/layer_00.output": hidden,
        "recurrence/final_norm": hidden,
        "pooling/last_token_hidden": hidden[0, -1],
    }
    index = {}
    vectors = {}
    for dimension in dimensions:
        vector = pool(hidden[0, -1], dimension, output_dimension=max(dimensions),
                      normalization="bf16_full_then_fp32_mrl")
        arrays[f"pooling/mrl_{dimension:03d}"] = vector
        vectors[f"case-a__{dimension}"] = vector
        index.setdefault("case-a", {})[str(dimension)] = f"case-a__{dimension}"
    arrays[f"final/embedding_{max(dimensions)}"] = vectors[f"case-a__{max(dimensions)}"]
    save_evidence(directory / "case-a.npz", arrays, metadata={"case": "case-a"})
    np.savez_compressed(directory / "vectors.npz", **vectors)
    (directory / "vectors.json").write_text(json.dumps(index))


class CliTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        rng = np.random.default_rng(3)
        self.hidden = rng.standard_normal((1, 3, 8)).astype(np.float32)
        build_reference(self.dir / "ref", self.hidden)

    def tearDown(self):
        self.tmp.cleanup()

    def run_cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def candidate(self, vectors):
        path = self.dir / "candidate.json"
        path.write_text(json.dumps({"results": [
            {"case": "case-a", "dimension": dimension, "embedding": vector.tolist()}
            for dimension, vector in vectors.items()]}))
        return path

    def test_check_accepts_saved_reference(self):
        code, out, _ = self.run_cli("check", "--reference-dir", str(self.dir / "ref"))
        self.assertEqual(code, 0, out)
        self.assertIn("case-a: PASS", out)

    def test_check_rejects_tampered_vector(self):
        arrays, metadata = np.load(self.dir / "ref" / "case-a.npz"), None
        payload = {key: arrays[key] for key in arrays.files}
        payload["pooling/mrl_002"] = np.array([1.0, 0.0], dtype=np.float32)
        save_evidence(self.dir / "ref" / "case-a.npz", payload)
        code, out, _ = self.run_cli("check", "--reference-dir", str(self.dir / "ref"))
        self.assertEqual(code, 1)
        self.assertIn("FAIL", out)

    def test_compare_accepts_matching_candidate(self):
        index = json.loads((self.dir / "ref" / "vectors.json").read_text())
        vectors = np.load(self.dir / "ref" / "vectors.npz")
        candidate = self.candidate({int(d): vectors[k] for d, k in index["case-a"].items()})
        code, out, _ = self.run_cli("compare", "--reference-dir", str(self.dir / "ref"),
                                   "--candidate", str(candidate))
        self.assertEqual(code, 0, out)
        self.assertIn("PASS", out)

    def test_compare_rejects_different_candidate(self):
        index = json.loads((self.dir / "ref" / "vectors.json").read_text())
        vectors = np.load(self.dir / "ref" / "vectors.npz")
        candidate = self.candidate({int(d): np.roll(vectors[k], 1)
                                    for d, k in index["case-a"].items()})
        code, out, _ = self.run_cli("compare", "--reference-dir", str(self.dir / "ref"),
                                   "--candidate", str(candidate))
        self.assertEqual(code, 1)
        self.assertIn("FAIL", out)


if __name__ == "__main__":
    unittest.main()
