import importlib.util
import pathlib
import unittest
import math
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "exercises" / "tiny_language_model_training_exercise.py"
spec = importlib.util.spec_from_file_location("lesson_solution", MODULE_PATH)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

class TestLesson(unittest.TestCase):
    def test_dataset(self):
        ds=m.CharDataset('abcab',2,{'a':0,'b':1,'c':2})
        self.assertEqual(len(ds),3)
        x,y=ds[0]
        self.assertEqual(x.tolist(),[0,1])
        self.assertEqual(y.tolist(),[1,2])
    def test_attention_shape(self):
        x=torch.randn(1,3,32)
        self.assertEqual(tuple(m.CausalSelfAttention(32,2,8)(x).shape),(1,3,32))
    def test_transformer_block(self):
        self.assertEqual(tuple(m.TransformerBlock(32,2,8)(torch.randn(1,3,32)).shape),(1,3,32))
    def test_model_logits(self):
        model=m.TinyLM(16,32,8)
        self.assertEqual(tuple(model(torch.tensor([[7,9,4]])).shape),(1,3,16))
    def test_backward(self):
        model=m.TinyLM(16,32,8)
        x=torch.tensor([[7,9,4]])
        loss=torch.nn.functional.cross_entropy(model(x).reshape(-1,16),torch.tensor([[9,4,2]]).reshape(-1))
        loss.backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))

if __name__ == '__main__': unittest.main()
