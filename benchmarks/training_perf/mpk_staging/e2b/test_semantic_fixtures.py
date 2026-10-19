import ast
import importlib.util
from pathlib import Path
import unittest
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
spec=importlib.util.spec_from_file_location('semantic',HERE/'semantic_fixtures.py')
s=importlib.util.module_from_spec(spec)
spec.loader.exec_module(s)


class Semantics(unittest.TestCase):
    def test_actual_native_rmsnorm_source_equivalence(self):
        path=ROOT/'benchmarks/.venv/lib/python3.12/site-packages/vllm/ir/ops/layernorm.py'
        tree=ast.parse(path.read_text())
        node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='rms_norm')
        node.decorator_list=[]
        scope={'torch':torch,'Tensor':torch.Tensor}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),str(path),'exec'),scope)
        x=torch.tensor([[.03125,17.75,-3.125,2.09375]],dtype=torch.bfloat16,device='cpu')
        w=torch.tensor([.875,1.125,1.75,.625],dtype=torch.bfloat16,device='cpu')
        self.assertTrue(torch.equal(s.rmsnorm(x,w),scope['rms_norm'](x,w,1e-6)))
        self.assertFalse(torch.equal(s.rmsnorm(x,w),s.rmsnorm(x,w+1)))
        self.assertTrue(torch.equal(s.rmsnorm(x),scope['rms_norm'](x,None,1e-6)))

    def test_proportional_noncontiguous_active_dims(self):
        c,si=s.proportional_cache(512,.25,1000000.,73,torch.bfloat16)
        self.assertEqual(c.shape,(256,))
        self.assertTrue(torch.equal(c[64:],torch.ones(192,dtype=torch.bfloat16)))
        self.assertTrue(torch.equal(si[64:],torch.zeros(192,dtype=torch.bfloat16)))
        x=torch.arange(512,device='cpu',dtype=torch.float32).to(torch.bfloat16).reshape(1,512)
        y=s.neox_rope(x,c,si)
        self.assertTrue(torch.equal(x[:,64:256],y[:,64:256]))
        self.assertTrue(torch.equal(x[:,320:],y[:,320:]))
        self.assertFalse(torch.equal(x[:,:64],y[:,:64]))
        self.assertFalse(torch.equal(x[:,256:320],y[:,256:320]))
        # At position0 every lane is an exact identity.
        c,si=s.proportional_cache(512,.25,1000000.,0,torch.bfloat16)
        self.assertTrue(torch.equal(x,s.neox_rope(x,c,si)))

    def test_sliding_boundaries(self):
        self.assertEqual(list(s.visible_positions(3,512)),[0,1,2,3])
        self.assertEqual((min(s.visible_positions(512,512)),max(s.visible_positions(512,512))),(1,512))
        self.assertEqual(len(s.visible_positions(26000,512)),512)
        self.assertEqual(len(s.visible_positions(26000,0)),26001)

    def test_softcap_separate_bf16_roundings(self):
        x=torch.tensor([-.11328125,1.171875,7.34375,46.5],dtype=torch.bfloat16,device='cpu')
        expected=((x/30).tanh()*30)
        self.assertTrue(torch.equal(s.softcap(x,30),expected))
        fused=(torch.tanh(x.float()/30)*30).to(torch.bfloat16)
        self.assertFalse(torch.equal(expected,fused))


if __name__=='__main__':unittest.main()
