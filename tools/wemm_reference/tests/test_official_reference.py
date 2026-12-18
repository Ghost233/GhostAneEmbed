import os
import unittest

import numpy as np
import torch

MODEL_DIR = os.environ.get("WEMM_MODEL_DIR")


@unittest.skipUnless(MODEL_DIR and os.path.isdir(MODEL_DIR),
                     "WEMM_MODEL_DIR is not set to an official checkpoint directory")
class OfficialReferenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from wemm_reference.official import OfficialReference
        cls.reference = OfficialReference(MODEL_DIR, dtype=torch.float32, device="cpu")
        cls.case = {"id": "text-en-basic", "text": "hello world"}

    def test_profile_matches_checkpoint_config(self):
        profile = self.reference.profile
        self.assertEqual(profile.output_dimension, 1024)
        self.assertEqual(profile.mrl_dimensions, (64, 128, 256, 512, 1024))
        self.assertEqual(profile.pooling_normalization, "bf16_prefix")
        self.assertEqual(self.reference.config["embedding_token_id"], 248077)
        self.assertEqual(self.reference.config["text_config"]["num_hidden_layers"], 24)

    def test_tokenization_is_replayable(self):
        inputs = self.reference.tokenize(self.case["text"])
        self.assertEqual(inputs["input_ids"].ndim, 2)
        self.assertEqual(inputs["input_ids"].shape, inputs["attention_mask"].shape)
        self.assertEqual(int(inputs["input_ids"][0, -1]), 248077)
        self.assertEqual(self.reference.tokenize(self.case["text"])["input_ids"].tolist(),
                         inputs["input_ids"].tolist())

    def test_layered_recurrence_checkpoints(self):
        record = self.reference.capture(self.case)
        names = set(record["checkpoints"])
        for index in range(24):
            self.assertIn(f"recurrence/layer_{index:02d}.output", names)
        self.assertIn("recurrence/final_norm", names)
        self.assertIn("embedding/token_embeddings", names)
        self.assertIn("pooling/last_token_hidden", names)

    def test_native_and_mrl_vectors_are_valid(self):
        record = self.reference.capture(self.case)
        native = record["vectors"][1024]
        self.assertEqual(native.shape, (1024,))
        self.assertTrue(np.isfinite(native).all())
        self.assertLess(abs(float(np.linalg.norm(native)) - 1.0), 5e-3)
        for dimension in (64, 128, 256, 512, 1024):
            vector = record["vectors"][dimension]
            self.assertEqual(vector.shape, (dimension,))
            self.assertTrue(np.isfinite(vector).all())
            self.assertLess(abs(float(np.linalg.norm(vector)) - 1.0), 5e-3)

    def test_independent_pooling_matches_official_forward(self):
        record = self.reference.capture(self.case)
        inputs = self.reference.tokenize(self.case["text"])
        for dimension in (None, 64, 256, 1024):
            official = self.reference.embed(inputs, dimension=dimension)
            independent = record["vectors"][dimension or 1024]
            if dimension is not None:
                cosine = float(np.dot(official, independent) /
                               (np.linalg.norm(official) * np.linalg.norm(independent)))
                self.assertGreaterEqual(cosine, 0.999999)

    def test_mrl_prefix_consistency_from_saved_hidden(self):
        record = self.reference.capture(self.case)
        hidden = record["checkpoints"]["pooling/last_token_hidden"]
        for dimension in (64, 128, 256, 512):
            expected = self.reference.pool(hidden, dimension)
            np.testing.assert_allclose(record["vectors"][dimension], expected, atol=1e-6)

    def test_rejects_unsupported_dimension(self):
        inputs = self.reference.tokenize(self.case["text"])
        with self.assertRaises(ValueError):
            self.reference.embed(inputs, dimension=100)

    def test_is_deterministic(self):
        first = self.reference.embed(self.reference.tokenize("hello world"))
        second = self.reference.embed(self.reference.tokenize("hello world"))
        np.testing.assert_array_equal(first, second)


if __name__ == "__main__":
    unittest.main()
