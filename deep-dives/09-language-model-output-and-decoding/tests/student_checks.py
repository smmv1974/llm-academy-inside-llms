import importlib.util
import pathlib
import unittest
import math
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "exercises" / "cw09_sampling_engine_exercise.py"
spec = importlib.util.spec_from_file_location("lesson_solution", MODULE_PATH)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

class TestLesson(unittest.TestCase):
    def test_temperature(self):
        z=torch.tensor([2.,1.,0.])
        _,p=m.sample_next_token(z,temperature=.5)
        self.assertTrue(torch.allclose(p,torch.tensor([.8668,.1173,.0159]),atol=1e-3))
    def test_topk(self):
        _,p=m.sample_next_token(torch.log(torch.tensor([.5,.3,.15,.05])),top_k=2)
        self.assertTrue(torch.allclose(p,torch.tensor([.625,.375,0.,0.]),atol=1e-5))
    def test_topp(self):
        _,p=m.sample_next_token(torch.log(torch.tensor([.5,.3,.15,.05])),top_p=.7)
        self.assertTrue(torch.allclose(p,torch.tensor([.625,.375,0.,0.]),atol=1e-5))
    def test_allowed_mask(self):
        tok,p=m.sample_next_token(torch.tensor([4.,3.,2.]),temperature=0.,allowed_mask=torch.tensor([False,True,False]))
        self.assertEqual(tok,1)
        self.assertEqual(p[1].item(),1.)
    def test_seeded(self):
        g1=torch.Generator().manual_seed(123)
        g2=torch.Generator().manual_seed(123)
        z=torch.tensor([1.,2.,3.])
        self.assertEqual(m.sample_next_token(z,generator=g1)[0],m.sample_next_token(z,generator=g2)[0])

if __name__ == '__main__': unittest.main()
