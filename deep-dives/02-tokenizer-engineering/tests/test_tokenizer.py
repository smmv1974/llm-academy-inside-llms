"""Automated tests for either reference solution or completed exercise.

Default: python -m unittest discover -s tests -v
PowerShell: $env:TEST_TARGET='exercise'; python -m unittest discover -s tests -v
Reset: Remove-Item Env:TEST_TARGET
"""
import importlib.util
import contextlib
import io
import os
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
TARGET = os.getenv("TEST_TARGET", "solution")
if TARGET not in ("solution", "exercise"):
    raise ValueError("TEST_TARGET must be 'solution' or 'exercise'")
FILE = ROOT / (
    "solutions/toy_bpe_tokenizer.py"
    if TARGET == "solution"
    else "exercises/toy_bpe_tokenizer_exercise.py"
)
spec = importlib.util.spec_from_file_location("toy_bpe_under_test", FILE)
module = importlib.util.module_from_spec(spec)
assert spec is not None and spec.loader is not None
spec.loader.exec_module(module)


class ToyBPETests(unittest.TestCase):
    def learn(self, corpus=None, n=2):
        with contextlib.redirect_stdout(io.StringIO()):
            return module.train_toy_bpe(corpus or {"low": 2, "lower": 1}, num_merges=n)

    def test_weighted_initial_counts(self):
        vocab = {tuple("low"): 2, tuple("lower"): 1}
        stats = module.get_stats(vocab)
        self.assertEqual(stats[("l", "o")], 3)
        self.assertEqual(stats[("o", "w")], 3)
        self.assertEqual(stats[("w", "e")], 1)
        self.assertEqual(stats[("e", "r")], 1)

    def test_merge_preserves_frequencies_and_inputs(self):
        vocab = {tuple("low"): 2, tuple("lower"): 1}
        snapshot = vocab.copy()
        merged = module.merge_vocab(("l", "o"), vocab)
        self.assertEqual(merged, {("lo", "w"): 2, ("lo", "w", "e", "r"): 1})
        self.assertEqual(vocab, snapshot)

    def test_merges_all_nonoverlapping_occurrences(self):
        merged = module.merge_vocab(("a", "a"), {tuple("aaaa"): 1})
        self.assertEqual(merged, {("aa", "aa"): 1})

    def test_training_merges_and_tie_breaking(self):
        self.assertEqual(self.learn(), [("l", "o"), ("lo", "w")])

    def test_expected_source_tokenization(self):
        self.assertEqual(module.tokenize_word("lowest", self.learn()), ["low", "e", "s", "t"])

    def test_seen_words(self):
        merges = self.learn()
        self.assertEqual(module.tokenize_word("low", merges), ["low"])
        self.assertEqual(module.tokenize_word("lower", merges), ["low", "e", "r"])

    def test_no_merges_or_empty_word(self):
        self.assertEqual(self.learn(n=0), [])
        self.assertEqual(module.tokenize_word("hello", []), list("hello"))
        self.assertEqual(module.tokenize_word("", self.learn()), [])

    def test_no_neighbor_pair_stops_training(self):
        self.assertEqual(self.learn({"a": 1, "b": 1}, n=5), [])

    def test_training_stops_when_out_of_pairs(self):
        with contextlib.redirect_stdout(io.StringIO()):
            merges = module.train_toy_bpe({"ab": 1}, num_merges=5)
        self.assertEqual(merges, [("a", "b")])


if __name__ == "__main__":
    unittest.main()
