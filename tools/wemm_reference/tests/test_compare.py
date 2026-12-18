import unittest

import numpy as np

from wemm_reference.compare import cosine, compare_vectors, threshold_for_profile


class CompareTest(unittest.TestCase):
    def test_cosine_identical(self):
        value = np.array([1.0, 2.0, 3.0])
        self.assertAlmostEqual(cosine(value, value), 1.0, places=12)

    def test_cosine_orthogonal(self):
        self.assertAlmostEqual(cosine(np.array([1.0, 0.0]), np.array([0.0, 1.0])), 0.0)

    def test_cosine_rejects_zero_vector(self):
        with self.assertRaises(ValueError):
            cosine(np.zeros(3), np.ones(3))

    def test_cosine_rejects_shape_mismatch(self):
        with self.assertRaises(ValueError):
            cosine(np.ones(3), np.ones(4))

    def test_thresholds_follow_acceptance_matrix(self):
        self.assertEqual(threshold_for_profile("fp32"), 0.9999)
        self.assertEqual(threshold_for_profile("fp16"), 0.999)
        self.assertEqual(threshold_for_profile("w8a16"), 0.995)
        self.assertEqual(threshold_for_profile("w8a8"), 0.995)
        self.assertEqual(threshold_for_profile("w4a16"), 0.995)
        with self.assertRaises(ValueError):
            threshold_for_profile("int3")

    def test_compare_reports_each_dimension(self):
        reference = {"64": np.array([1.0, 0.0]), "1024": np.array([0.6, 0.8])}
        candidate = {"64": np.array([1.0, 0.0]), "1024": np.array([0.6, 0.8])}
        rows = compare_vectors(reference, candidate, profile="fp32")
        self.assertEqual([row["dimension"] for row in rows], [64, 1024])
        self.assertTrue(all(row["passed"] for row in rows))

    def test_compare_flags_low_cosine(self):
        reference = {"1024": np.array([1.0, 0.0])}
        candidate = {"1024": np.array([0.0, 1.0])}
        rows = compare_vectors(reference, candidate, profile="fp32")
        self.assertFalse(rows[0]["passed"])
        self.assertAlmostEqual(rows[0]["cosine"], 0.0)

    def test_compare_rejects_missing_dimension(self):
        with self.assertRaises(ValueError):
            compare_vectors({"64": np.ones(2)}, {}, profile="fp32")


if __name__ == "__main__":
    unittest.main()
