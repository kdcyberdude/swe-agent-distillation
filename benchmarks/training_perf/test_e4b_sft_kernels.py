import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
from torch import nn
from e4b_sft_kernels import install
class Projection(nn.Module):
    def __init__(self):
        super().__init__(); self.base_layer=nn.Linear(2,2,bias=False)
        self.lora_A=nn.ModuleDict({'default':nn.Linear(2,2,bias=False)})
        self.lora_B=nn.ModuleDict({'default':nn.Linear(2,2,bias=False)})
        self.lora_dropout=nn.ModuleDict({'default':nn.Identity()})
        self.active_adapters=['default'];self.scaling={'default':1.};self.merged=False;self.disable_adapters=False;self.lora_variant={}
    def forward(self,x):
        # Reproduce the generated owner's direct matrix calls.
        result=self.base_layer(x);a=self.lora_A['default'].weight;b=self.lora_B['default'].weight
        return torch.addmm(result,x@a.T,b.T)
class Model(nn.Module):
    def __init__(self):super().__init__();self.layers=nn.ModuleList(Projection() for _ in range(258))
    def named_modules(self,*args,**kwargs):
        return iter((f'model.language_model.layers.{i}.mlp.gate_proj',p) for i,p in enumerate(self.layers))
def test_generated_owner_patch_and_restore():
    old=torch.get_float32_matmul_precision();torch.set_float32_matmul_precision('highest')
    model=Model();p=model.layers[0];native=p.forward;x=torch.randn(3,2,requires_grad=True)
    expected=native(x)
    stack,report,_=install(model,'native',tf32=True)
    try:
        y=p(x);y.sum().backward();torch.testing.assert_close(y,expected)
        assert report['tf32_stats']['forward_calls']==2 and report['tf32_stats']['backward_calls']==2
        assert torch.get_float32_matmul_precision()=='highest'
        previous=dict(report['tf32_stats']);report['enabled']=False
        torch.testing.assert_close(p(x),expected);assert report['tf32_stats']==previous
        report['enabled']=True;p.eval();torch.testing.assert_close(p(x),expected);assert report['tf32_stats']==previous
    finally:stack.close();torch.set_float32_matmul_precision(old)
    assert 'forward' not in p.__dict__
