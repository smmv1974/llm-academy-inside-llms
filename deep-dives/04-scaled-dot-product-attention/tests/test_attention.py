"""Reference verification; does not depend on unfinished student exercises."""
import importlib.util
from pathlib import Path
import unittest

import numpy as np

SOLUTION = Path(__file__).resolve().parents[1] / "solutions" / "scaled_attention.py"
spec = importlib.util.spec_from_file_location("lesson04_solution", SOLUTION)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class TestScaledAttention(unittest.TestCase):
    def setUp(self):
        self.q = np.array([[[1.0, 0.0]]])
        self.k = np.array([[[1.0, 0.0], [0.0, 1.0]]])
        self.v = np.array([[[2.0, 0.0], [0.0, 4.0]]])

    def test_reference_weights(self):
        _, w = module.scaled_dot_product_attention(self.q, self.k, self.v)
        np.testing.assert_allclose(w[0, 0], [0.66976155, 0.33023845], atol=1e-7)

    def test_reference_context(self):
        o, _ = module.scaled_dot_product_attention(self.q, self.k, self.v)
        np.testing.assert_allclose(o[0, 0], [1.3395231, 1.3209538], atol=2e-4)

    def test_normalization(self):
        w = module.stable_softmax(np.array([[1000., 1001., 999.]]))
        self.assertTrue(np.isfinite(w).all())
        np.testing.assert_allclose(w.sum(axis=-1), [1.])

    def test_scale_and_shape(self):
        q = np.ones((2, 3, 4))
        k = np.ones((2, 5, 4))
        v = np.ones((2, 5, 6))
        o, w = module.scaled_dot_product_attention(q, k, v)
        self.assertEqual(o.shape, (2, 3, 6))
        self.assertEqual(w.shape, (2, 3, 5))
        np.testing.assert_allclose(w.sum(axis=-1), np.ones((2, 3)))

    def test_mask_forbids_key(self):
        o, w = module.scaled_dot_product_attention(self.q, self.k, self.v,
                                                  mask=np.array([[[1, 0]]]))
        np.testing.assert_allclose(w, [[[1., 0.]]])
        np.testing.assert_allclose(o, [[[2., 0.]]])

    def test_causal_mask(self):
        q = k = v = np.eye(3)[None, :, :]
        _, w = module.scaled_dot_product_attention(q, k, v,
                         mask=np.tril(np.ones((3, 3), dtype=bool)))
        np.testing.assert_array_equal(np.triu(w[0], 1), np.zeros((3, 3)))
        np.testing.assert_allclose(w.sum(-1), [[1., 1., 1.]])

    def test_fully_masked_row_rejected(self):
        with self.assertRaises(ValueError):
            module.scaled_dot_product_attention(self.q, self.k, self.v,
                                               mask=np.zeros((1, 1, 2)))

    def test_invalid_shapes_rejected(self):
        with self.assertRaises(ValueError):
            module.scaled_dot_product_attention(self.q, np.ones((1, 2, 3)), self.v)

    def test_nonfinite_logits_rejected(self):
        with self.assertRaises(ValueError):
            module.stable_softmax(np.array([float('nan'), 1.0]))


if __name__ == '__main__':
    unittest.main()
