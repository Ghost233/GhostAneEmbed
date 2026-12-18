import tempfile
import unittest
from pathlib import Path

import numpy as np

from wemm_reference.checkpoints import (
    EvidenceRecorder,
    checkpoint_names,
    load_evidence,
    save_evidence,
    validate_checkpoint_set,
)


class RecorderTest(unittest.TestCase):
    def test_records_in_declared_order(self):
        recorder = EvidenceRecorder()
        recorder.record("tokenization/input_ids", np.array([1, 2]))
        recorder.record("embedding/token_embeddings", np.zeros((2, 4)))
        self.assertEqual(list(recorder.arrays()), [
            "tokenization/input_ids", "embedding/token_embeddings"])

    def test_rejects_duplicate_names(self):
        recorder = EvidenceRecorder()
        recorder.record("a", np.zeros(1))
        with self.assertRaises(ValueError):
            recorder.record("a", np.zeros(1))

    def test_rejects_empty_name(self):
        with self.assertRaises(ValueError):
            EvidenceRecorder().record("", np.zeros(1))

    def test_npz_roundtrip(self):
        recorder = EvidenceRecorder()
        recorder.record("tokenization/input_ids", np.array([[1, 2, 3]]))
        recorder.record("final/embedding_1024", np.ones((1, 1024), dtype=np.float32))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "case.npz"
            save_evidence(path, recorder.arrays(), metadata={"case": "a"})
            arrays, metadata = load_evidence(path)
        self.assertEqual(metadata["case"], "a")
        np.testing.assert_array_equal(arrays["tokenization/input_ids"], [[1, 2, 3]])
        self.assertEqual(arrays["final/embedding_1024"].dtype, np.float32)

    def test_checkpoint_names_cover_layers_and_pooling(self):
        names = checkpoint_names(num_layers=2, mrl_dimensions=(64, 1024))
        self.assertIn("recurrence/layer_00.output", names)
        self.assertIn("recurrence/layer_01.output", names)
        self.assertIn("recurrence/final_norm", names)
        self.assertIn("pooling/last_token_hidden", names)
        self.assertIn("pooling/mrl_064", names)
        self.assertIn("final/embedding_1024", names)

    def test_validate_reports_missing_and_unexpected(self):
        expected = {"a", "b"}
        problems = validate_checkpoint_set({"a", "c"}, expected)
        self.assertTrue(any("missing" in p and "b" in p for p in problems))
        self.assertTrue(any("unexpected" in p and "c" in p for p in problems))

    def test_validate_accepts_complete_set(self):
        self.assertEqual(validate_checkpoint_set({"a", "b"}, {"a", "b"}), [])


if __name__ == "__main__":
    unittest.main()
