"""Unit tests for either completed solution or student exercise.

Default: python -m unittest discover -s tests -v
Exercise: TEST_TARGET=exercise python -m unittest discover -s tests -v
"""

import importlib.util
import os
from pathlib import Path
import random
import unittest

ROOT = Path(__file__).resolve().parents[1]
TARGET = os.environ.get("TEST_TARGET", "solution")
if TARGET not in ("solution", "exercise"):
    raise ValueError("TEST_TARGET must be 'solution' or 'exercise'")
SCRIPT = ROOT / ("solutions/autoregressive_generator.py" if TARGET == "solution"
                 else "exercises/autoregressive_generator_exercise.py")
spec = importlib.util.spec_from_file_location("generator_under_test", SCRIPT)
module = importlib.util.module_from_spec(spec)
assert spec and spec.loader
spec.loader.exec_module(module)


class GeneratorTests(unittest.TestCase):
    def test_greedy_trace(self):
        trace = module.run_autoregressive_generator(
            "START", module.TOY_TRANSITIONS, greedy=True
        )
        self.assertEqual([entry[2] for entry in trace],
                         ["Inside", "the", "Model", module.EOS])
        self.assertEqual([entry[1] for entry in trace],
                         ["START", "START_Inside", "START_Inside_the",
                          "START_Inside_the_Model"])
        prob = 1.0
        for step, prefix, token, p in trace:
            prob *= p
        self.assertAlmostEqual(prob, 0.336)

    def test_early_stop_and_missing_context(self):
        trace = module.run_autoregressive_generator(
            "UNRECOGNIZED", module.TOY_TRANSITIONS, greedy=True
        )
        self.assertEqual(len(trace), 1)
        self.assertEqual(trace[0][2], module.EOS)

    def test_max_tokens(self):
        self.assertEqual(module.run_autoregressive_generator(
            "START", module.TOY_TRANSITIONS, max_tokens=0, greedy=True), [])
        trace = module.run_autoregressive_generator(
            "START", module.TOY_TRANSITIONS, max_tokens=2, greedy=True
        )
        self.assertEqual(len(trace), 2)
        self.assertNotEqual(trace[-1][2], module.EOS)
        with self.assertRaises(ValueError):
            module.run_autoregressive_generator("START", module.TOY_TRANSITIONS,
                                                max_tokens=-1)

    def test_invalid_distributions(self):
        for distribution in ({}, {"A": 0.5, "B": 0.3},
                             {"A": -0.1, "B": 1.1}):
            with self.subTest(distribution=distribution):
                with self.assertRaises(ValueError):
                    module.stable_sample(distribution)

    def test_seed_repeatable(self):
        a = module.run_autoregressive_generator(
            "START", module.TOY_TRANSITIONS, greedy=False, base_seed=101
        )
        b = module.run_autoregressive_generator(
            "START", module.TOY_TRANSITIONS, greedy=False, base_seed=101
        )
        self.assertEqual(a, b)

    def test_does_not_change_global_rng_state(self):
        random.seed(777)
        original_state = random.getstate()
        module.stable_sample({"A": 0.5, "B": 0.5}, seed=42)
        self.assertEqual(random.getstate(), original_state)


if __name__ == "__main__":
    unittest.main()
