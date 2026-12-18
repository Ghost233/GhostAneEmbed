import unittest

import numpy as np
import torch

from wemm_reference.mrl import check_vector, mrl_dimensions, pool


class PoolTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7)
        self.hidden = rng.standard_normal((3, 1024)).astype(np.float32)

    def test_native_dimension_keeps_full_width(self):
        out = pool(self.hidden, None, output_dimension=1024,
                   normalization="bf16_prefix")
        self.assertEqual(out.shape, (3, 1024))
        self.assertEqual(out.dtype, np.float32)

    def test_every_mrl_output_is_unit_norm_to_bf16_precision(self):
        # The checkpoint normalizes in bfloat16, so unit norm only holds to
        # bf16 precision (~4e-3), not to fp32 precision.
        for dimension in (64, 128, 256, 512, 1024):
            out = pool(self.hidden, dimension, output_dimension=1024,
                       normalization="bf16_prefix")
            np.testing.assert_allclose(np.linalg.norm(out, axis=-1), 1.0, atol=5e-3)
            self.assertEqual(check_vector(out, atol=5e-3), [])

    def test_check_vector_reports_bf16_norm_error_without_explicit_tolerance(self):
        out = pool(self.hidden, 64, output_dimension=1024, normalization="bf16_prefix")
        problems = check_vector(out)
        self.assertTrue(any("norm" in problem for problem in problems))

    def test_bf16_prefix_slices_before_normalizing(self):
        out = pool(self.hidden, 64, output_dimension=1024,
                   normalization="bf16_prefix")
        expected = torch.nn.functional.normalize(
            torch.from_numpy(self.hidden).to(torch.bfloat16)[:, :64],
            p=2, dim=-1).float().numpy()
        np.testing.assert_array_equal(out, expected)

    def test_native_vector_prefix_is_not_an_mrl_vector(self):
        native = pool(self.hidden, None, output_dimension=1024,
                      normalization="bf16_prefix")
        mrl = pool(self.hidden, 64, output_dimension=1024,
                   normalization="bf16_prefix")
        self.assertFalse(np.allclose(native[:, :64], mrl, atol=1e-3))

    def test_full_then_mrl_normalizes_twice(self):
        out = pool(self.hidden, 64, output_dimension=1024,
                   normalization="bf16_full_then_fp32_mrl")
        full = torch.nn.functional.normalize(
            torch.from_numpy(self.hidden).to(torch.bfloat16), p=2, dim=-1).float()
        expected = torch.nn.functional.normalize(full[:, :64], p=2, dim=-1).numpy()
        np.testing.assert_allclose(out, expected, rtol=0, atol=1e-7)

    def test_rejects_dimension_above_output_dimension(self):
        with self.assertRaises(ValueError):
            pool(self.hidden, 2048, output_dimension=1024,
                 normalization="bf16_prefix")

    def test_rejects_zero_and_negative_dimension(self):
        for dimension in (0, -1):
            with self.assertRaises(ValueError):
                pool(self.hidden, dimension, output_dimension=1024,
                     normalization="bf16_prefix")

    def test_rejects_unknown_normalization(self):
        with self.assertRaises(ValueError):
            pool(self.hidden, 64, output_dimension=1024, normalization="fp8")

    def test_rejects_output_dimension_above_hidden(self):
        with self.assertRaises(ValueError):
            pool(self.hidden, None, output_dimension=2048,
                 normalization="bf16_prefix")

    def test_mrl_dimensions_unions_native_dimension(self):
        self.assertEqual(mrl_dimensions(1024, [64, 256, 1024]),
                         (64, 256, 1024))
        self.assertEqual(mrl_dimensions(1024, [512, 64]),
                         (64, 512, 1024))

    def test_mrl_dimensions_rejects_out_of_range(self):
        for dimensions in ([0], [2048], [64, 64.0], [True]):
            with self.assertRaises(ValueError):
                mrl_dimensions(1024, dimensions)


class CheckVectorTest(unittest.TestCase):
    def test_accepts_finite_unit_vector(self):
        vector = np.array([[0.6, 0.8]], dtype=np.float32)
        self.assertEqual(check_vector(vector), [])

    def test_reports_non_finite(self):
        problems = check_vector(np.array([[np.nan, 1.0]], dtype=np.float32))
        self.assertTrue(any("finite" in problem for problem in problems))

    def test_reports_non_unit_norm(self):
        problems = check_vector(np.array([[1.0, 1.0]], dtype=np.float32))
        self.assertTrue(any("norm" in problem for problem in problems))

    def test_reports_empty(self):
        problems = check_vector(np.zeros((0, 8), dtype=np.float32))
        self.assertTrue(any("empty" in problem for problem in problems))


if __name__ == "__main__":
    unittest.main()
