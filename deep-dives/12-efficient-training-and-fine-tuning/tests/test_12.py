"""Focused invariant and executable walkthrough test. Set CW_TARGET=exercise to assess student code."""
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / ("exercises/cw12_efficient_fine_tuning_exercise.py" if os.environ.get("CW_TARGET") == "exercise" else "solutions/cw12_efficient_fine_tuning.py")
spec = importlib.util.spec_from_file_location("cw_lab_12", TARGET)
m = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = m
spec.loader.exec_module(m)

class LabTests(unittest.TestCase):
    def test_focused_invariant(self):
        import torch
        layer=m.LoRALinear(4,3,rank=2)
        x=torch.ones(2,4)
        self.assertTrue(torch.allclose(layer(x),layer.base_linear(x)))
        self.assertFalse(layer.base_linear.weight.requires_grad)

    def test_walkthrough(self):
        result = subprocess.run([sys.executable, str(TARGET)], capture_output=True, text=True, timeout=180, env=dict(os.environ, PYTHONUTF8="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue(result.stdout.strip(), "Expected walkthrough output")

if __name__ == "__main__":
    unittest.main()
