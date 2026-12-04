import importlib.util
import pathlib
import unittest
import math
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "exercises" / "decoder_block_walkthrough_exercise.py"
spec = importlib.util.spec_from_file_location("lesson_solution", MODULE_PATH)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

class TestLesson(unittest.TestCase):
    def test_rmsnorm(self):
        y=m.RMSNorm(2,0.)(torch.tensor([[1.,3.]]))
        self.assertTrue(torch.allclose(y,torch.tensor([[1.,3.]])/math.sqrt(5),atol=1e-6))
    def test_swiglu(self):
        self.assertEqual(tuple(m.SwiGLUMLP(8,24)(torch.randn(2,3,8)).shape),(2,3,8))
    def test_causal_attention_shape(self):
        self.assertEqual(tuple(m.CausalSelfAttention(8,2)(torch.randn(2,5,8)).shape),(2,5,8))
    def test_decoder_block(self):
        self.assertEqual(tuple(m.TransformerDecoderBlock(8,24,2)(torch.randn(2,5,8)).shape),(2,5,8))
    def test_tying(self):
        tied=m.ToyDecoderLM(tie_weights=True)
        untied=m.ToyDecoderLM(tie_weights=False)
        self.assertIs(tied.lm_head.weight,tied.tok_embeddings.weight)
        self.assertEqual(sum(p.numel() for p in untied.parameters())-sum(p.numel() for p in tied.parameters()),800)
        self.assertEqual(tuple(tied(torch.randint(0,100,(2,5))).shape),(2,5,100))

if __name__ == '__main__': unittest.main()
