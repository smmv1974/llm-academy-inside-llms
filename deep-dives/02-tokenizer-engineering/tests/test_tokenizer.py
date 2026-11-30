"""Run against the solution by default; use BPE_TARGET=exercise for your work."""
import contextlib
import importlib.util
import io
import os
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
path = ROOT / ("exercises/tokenizer_bpe_exercise.py" if os.getenv("BPE_TARGET") == "exercise" else "solutions/tokenizer_bpe.py")
spec = importlib.util.spec_from_file_location("bpe", path)
bpe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bpe)

class TokenizerTests(unittest.TestCase):
    def setUp(self):
        self.corpus = {"low": 2, "lower": 1}
        self.vocab = {tuple(w): f for w, f in self.corpus.items()}

    def train(self, n):
        with contextlib.redirect_stdout(io.StringIO()):
            return bpe.train_toy_bpe(self.corpus, n)

    def test_weighted_counts(self):
        self.assertEqual(bpe.get_stats(self.vocab), {('l','o'):3, ('o','w'):3, ('w','e'):1, ('e','r'):1})

    def test_merge(self):
        self.assertEqual(bpe.merge_vocab(('l','o'), self.vocab), {('lo','w'):2, ('lo','w','e','r'):1})

    def test_non_overlapping_merge(self):
        self.assertEqual(bpe.merge_vocab(('a','a'), {('a','a','a'):1}), {('aa','a'):1})

    def test_tie_and_order(self):
        self.assertEqual(self.train(2), [('l','o'), ('lo','w')])

    def test_budgets(self):
        expected = [list('lowest'), ['lo','w','e','s','t'], ['low','e','s','t'], ['low','e','s','t']]
        for n, tokens in enumerate(expected):
            with self.subTest(n=n):
                self.assertEqual(bpe.tokenize_word('lowest', self.train(n)), tokens)

    def test_third_merge(self):
        self.assertEqual(self.train(3)[-1], ('e','r'))

    def test_no_pairs(self):
        self.assertEqual(bpe.train_toy_bpe({'a':1}, 10), [])

    def test_empty_word(self):
        self.assertEqual(bpe.tokenize_word('', self.train(2)), [])

if __name__ == '__main__':
    unittest.main()
