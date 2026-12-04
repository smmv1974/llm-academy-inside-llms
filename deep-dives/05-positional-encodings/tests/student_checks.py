import importlib.util
import pathlib
import unittest
import math
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "exercises" / "cw5_positional_encodings_walkthrough_exercise.py"
spec = importlib.util.spec_from_file_location("lesson_solution", MODULE_PATH)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

class TestLesson(unittest.TestCase):
    def test_rope_precompute(self):
        cis = m.precompute_rope_cis(4,4)
        self.assertEqual(tuple(cis.shape),(4,2))
        self.assertTrue(torch.allclose(cis[0].real,torch.ones(2)))
    def test_rope_rotation(self):
        q=torch.tensor([[[[1.,0.],[1.,0.]]]])
        cis=torch.polar(torch.ones(2,1),torch.tensor([[0.],[math.pi/2]]))
        qr,kr=m.apply_rotary_emb(q,q,cis)
        self.assertEqual(tuple(qr.shape),(1,1,2,2))
        self.assertAlmostEqual(torch.dot(qr[0,0,0],kr[0,0,1]).item(),0.,places=5)
    def test_alibi(self):
        b=m.build_alibi_bias(1,4)
        self.assertEqual(tuple(b.shape),(1,4,4))
        self.assertLess(b[0,3,0],b[0,3,1])
    def test_gqa(self):
        kv=torch.arange(8.).reshape(1,2,2,2)
        k,v=m.expand_kv_gqa(kv,kv+1,8)
        self.assertEqual(tuple(k.shape),(1,8,2,2))
        self.assertTrue(torch.equal(k[:,3],kv[:,0]))
    def test_kv_cache(self):
        self.assertEqual(m.kv_cache_mib(1,4096,32,8,128),512.)
        self.assertEqual(m.kv_cache_mib(1,4096,32,2,128),128.)

if __name__ == '__main__': unittest.main()
