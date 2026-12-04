import importlib.util
import pathlib
import unittest
import math
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "exercises" / "cw6_position_and_head_designs_exercise.py"
spec = importlib.util.spec_from_file_location("lesson_solution", MODULE_PATH)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

class TestLesson(unittest.TestCase):
    def test_rope_vector_length(self):
        x=torch.tensor([1.,0.],dtype=torch.float64)
        y=m.rotate_2d(x,math.pi/2)
        self.assertAlmostEqual(y.norm().item(),1.,places=8)
    def test_rotary_relative(self):
        x=torch.tensor([1.,0.],dtype=torch.float64)
        self.assertAlmostEqual(m.rotary_score(x,x,0.,0.),1.)
        self.assertAlmostEqual(m.rotary_score(x,x,0.,math.pi/2),0.,places=6)
    def test_alibi(self):
        b=m.alibi_causal_bias(4,.5)
        self.assertTrue(torch.allclose(b[-1],torch.tensor([-1.5,-1.,-.5,0.])))
        self.assertTrue(torch.isneginf(b[0,1]))
    def test_gqa(self):
        k=torch.randn(1,2,3,4)
        expanded=m.expand_gqa_kv(k,8)
        self.assertEqual(tuple(expanded.shape),(1,8,3,4))
        self.assertTrue(torch.equal(expanded[:,3],k[:,0]))
    def test_cache(self):
        self.assertEqual(m.kv_cache_bytes(32,8,4096,128),536870912)

if __name__ == '__main__': unittest.main()
