import importlib.util
import pathlib
import unittest
import math
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "exercises" / "cw8_transformer_families_exercise.py"
spec = importlib.util.spec_from_file_location("lesson_solution", MODULE_PATH)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

class TestLesson(unittest.TestCase):
    def setUp(self):
        self.m=m.TransformerFamilyDemo(16,2,4,50)
    def test_masks(self):
        enc,dec,cross=self.m.get_visibility_masks(5,3)
        self.assertEqual(tuple(enc.shape),(5,5))
        self.assertTrue(dec.equal(torch.tril(torch.ones(3,3,dtype=torch.bool))))
        self.assertEqual(tuple(cross.shape),(3,5))
    def test_encoder_head(self):
        self.assertEqual(tuple(self.m.forward_encoder_cls(torch.randn(1,5,16)).shape),(1,4))
    def test_decoder_head(self):
        self.assertEqual(tuple(self.m.forward_decoder_lm(torch.randn(1,3,16)).shape),(1,3,50))
    def test_cross_attention(self):
        out,s=self.m.forward_cross_attention(torch.randn(1,3,16),torch.randn(1,5,16))
        self.assertEqual(tuple(out.shape),(1,3,16))
        self.assertEqual(tuple(s.shape),(1,2,3,5))

if __name__ == '__main__': unittest.main()
