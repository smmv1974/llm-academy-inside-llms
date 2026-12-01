"""Tests for the extracted reference solution and the student's TODO exercise.

Run reference tests: python -m unittest discover -s tests -v
Run student tests:   python -m unittest discover -s tests -p 'test_student_*.py' -v
"""

import importlib.util
from pathlib import Path
import unittest

import torch
import torch.nn as nn

LESSON = Path(__file__).resolve().parents[1]


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


reference = load_module(LESSON / 'solutions' / 'neural_math_for_llms.py', 'reference_solution')
original = load_module(LESSON / 'docs' / 'extracted_original.py', 'uploaded_original')


class TestOriginalAndReference(unittest.TestCase):
    def test_original_source_runs(self):
        original.run_neural_math_suite()

    def test_commented_solution_runs(self):
        reference.run_neural_math_suite()

    def test_embedding_lookup_shape(self):
        ids = torch.tensor([[1, 3, 2]], dtype=torch.long)
        output = nn.Embedding(5, 4)(ids)
        self.assertEqual(tuple(output.shape), (1, 3, 4))

    def test_manual_matrix_values(self):
        x = torch.tensor([[2.0, 1.0]])
        W = torch.tensor([[1., 0., 2.], [0., 3., 1.]])
        self.assertTrue(torch.allclose(x @ W, torch.tensor([[2., 3., 5.]])))

    def test_linear_layer_transpose_convention(self):
        x = torch.tensor([[2.0, 1.0]])
        W = torch.tensor([[1., 0., 2.], [0., 3., 1.]])
        layer = nn.Linear(2, 3, bias=False)
        with torch.no_grad():
            layer.weight.copy_(W.T)
        self.assertTrue(torch.allclose(layer(x), torch.tensor([[2., 3., 5.]])))

    def test_relu_not_same_as_linear_for_negative_inputs(self):
        x = torch.tensor([-2.0, 0.0, 1.5])
        relu_out = 3 * torch.relu(2 * x)
        linear_out = 6 * x
        self.assertTrue(torch.allclose(relu_out, torch.tensor([0., 0., 9.])))
        self.assertFalse(torch.allclose(relu_out, linear_out))

    def test_autograd_vs_analytic_and_finite_difference(self):
        w = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
        loss = (2*w - 4)**2
        loss.backward()
        gradient = w.grad.item()
        eps = 1e-6
        numerical = (((2*(1+eps)-4)**2) - ((2*(1-eps)-4)**2))/(2*eps)
        self.assertAlmostEqual(gradient, -8, places=8)
        self.assertAlmostEqual(gradient, numerical, places=5)

    def test_one_step_loss_reduces(self):
        before = (2*1.0-4)**2
        new_w = 1.0 - 0.1*(-8.0)
        after = (2*new_w - 4)**2
        self.assertAlmostEqual(new_w, 1.8)
        self.assertAlmostEqual(after, .16)
        self.assertLess(after, before)

    def test_reshape_axis_bug_fails_loudly(self):
        linear = nn.Linear(4, 2)
        correct = torch.randn(1, 3, 4)
        self.assertEqual(tuple(linear(correct).shape), (1, 3, 2))
        wrong = correct.transpose(1, 2)  # [1,4,3] with 3 features instead of 4
        with self.assertRaises(RuntimeError):
            linear(wrong)


if __name__ == '__main__':
    unittest.main()
