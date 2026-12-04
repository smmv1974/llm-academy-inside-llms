"""Student self-checks; expect failures until exercise TODOs are finished."""
import importlib.util
from pathlib import Path
import unittest
import numpy as np

path = Path(__file__).resolve().parents[1] / 'exercises' / 'scaled_attention_exercise.py'
spec = importlib.util.spec_from_file_location('student_attention', path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

class StudentChecks(unittest.TestCase):
    def test_softmax(self):
        p = module.stable_softmax(np.array([1000., 1001.]))
        self.assertAlmostEqual(float(p.sum()), 1.0)
    def test_attention(self):
        q = np.array([[[1., 0.]]]); k = np.array([[[1., 0.], [0., 1.]]]); v = np.array([[[2., 0.], [0., 4.]]])
        out, w = module.scaled_dot_product_attention(q, k, v)
        np.testing.assert_allclose(w.sum(-1), [[1.]])
        np.testing.assert_allclose(out[0,0], [1.3395231,1.3209538],atol=2e-4)
if __name__ == '__main__': unittest.main()
