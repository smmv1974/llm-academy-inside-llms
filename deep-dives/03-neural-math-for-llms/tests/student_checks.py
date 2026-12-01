"""Optional exercise checks. Intentionally fail until exercise TODOs are completed.

Run only these tests with:
    python -m unittest discover -s tests -p 'student_checks.py' -v
"""
import importlib.util
from pathlib import Path
import unittest
import torch

path = Path(__file__).resolve().parents[1] / 'exercises' / 'neural_math_for_llms_exercise.py'
spec = importlib.util.spec_from_file_location('student_exercise', path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class StudentExerciseChecks(unittest.TestCase):
    def test_embedding(self):
        result = module.embedding_lookup(torch.tensor([[1,3,2]], dtype=torch.long))
        self.assertEqual(tuple(result.shape), (1,3,4))

    def test_projection(self):
        result = module.linear_projection(
            torch.tensor([[2.,1.]]),
            torch.tensor([[1.,0.,2.], [0.,3.,1.]])
        )
        self.assertTrue(torch.allclose(result, torch.tensor([[2.,3.,5.]])))

    def test_nonlinearity(self):
        result = module.nonlinear_transform(torch.tensor([-2.,0.,1.5]))
        self.assertTrue(torch.allclose(result, torch.tensor([0.,0.,9.])))

    def test_gradient_step(self):
        actual = module.gradient_step()
        for got,want in zip(actual, (4., -8., 1.8, .16)):
            self.assertAlmostEqual(got,want,places=5)


if __name__=='__main__':
    unittest.main()
