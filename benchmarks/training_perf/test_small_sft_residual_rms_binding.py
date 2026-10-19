"""Native decoder graph coverage, including first-layer third-branch gradients."""
import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch.utils.checkpoint import checkpoint

import small_sft_residual_rms_binding as candidate
from test_small_sft_residual_rms_capture import Norm


def native_source():
    path = Path(torch.__file__).parents[1]/'transformers/models/gemma4/modeling_gemma4.py'
    source = path.read_text()
    tree = ast.parse(source)
    layer = next(node for node in tree.body if isinstance(node,ast.ClassDef) and node.name=='Gemma4TextDecoderLayer')
    forward = next(node for node in layer.body if isinstance(node,ast.FunctionDef) and node.name=='forward')
    return '\n'.join(line[4:] for line in source.splitlines()[forward.lineno-1:forward.end_lineno])+'\n'


def operation(x,w,*,residual=None):
    values = x.float()
    y = (values*(values.square().mean(-1,keepdim=True)+1e-6).pow(-.5)*w.float()).to(x.dtype)
    return (y,x) if residual is None else residual+y


@pytest.mark.parametrize('layer_idx',[0,34])
@pytest.mark.parametrize('checkpointed',[False,True])
def test_all_native_decoder_branches_and_root_fanout(layer_idx,checkpointed):
    source = native_source()
    def build(changed):
        scope = dict(torch=torch,Cache=object,_residual_pre=lambda n,x,role:operation(x,n.weight),
            _residual_post=lambda n,x,r,role:operation(x,n.weight,residual=r))
        exec(compile(candidate.rewrite(source) if changed else source,'decoder-test','exec'),scope)
        layer = SimpleNamespace(layer_idx=layer_idx,hidden_size=1536,enable_moe_block=False,
            hidden_size_per_layer_input=256,layer_scalar=torch.tensor([1.25],dtype=torch.bfloat16),
            self_attn=lambda hidden_states,**kwargs:(hidden_states*.25,None),
            mlp=lambda x:x*.5,per_layer_input_gate=lambda x:x*.75,
            act_fn=torch.nn.functional.silu,per_layer_projection=lambda x:x*.125)
        for name in ('input_layernorm','post_attention_layernorm','pre_feedforward_layernorm',
                'post_feedforward_layernorm','post_per_layer_input_norm'):
            setattr(layer,name,Norm())
        return lambda x:scope['forward'](layer,x,per_layer_input=x*.125)
    torch.manual_seed(988)
    values = torch.randn(1,7,1536,dtype=torch.bfloat16);g=torch.randn_like(values)
    outputs=[]
    for changed in (False,True):
        x = values.clone().requires_grad_();compute=build(changed)
        y = checkpoint(compute,x,use_reentrant=False) if checkpointed else compute(x)
        y.backward(g)
        outputs.append((y,x.grad))
    assert all(torch.equal(a,b) for a,b in zip(*outputs))


def test_exact_native_source_guards_and_restore(monkeypatch):
    source = native_source()
    assert candidate.rewrite(source).count('_residual_post(')==3
    with pytest.raises(AssertionError):candidate.rewrite(source.replace('residual + hidden_states','hidden_states + residual'))
    scope=dict(torch=torch,Cache=object)
    exec(compile(source,'decoder-binding-test','exec'),scope)
    class Layer:pass
    Layer.forward=scope['forward']
    original=Layer.forward
    monkeypatch.setattr(candidate.inspect,'getsource',lambda fn:source)
    monkeypatch.setattr(candidate.candidate,'create',lambda torch,enabled:operation)
    for rank in range(6):
        with candidate.binding(torch,SimpleNamespace(Gemma4TextDecoderLayer=Layer),rank=rank) as state:
            assert state['enabled']==(rank in (2,3,4))
            assert (Layer.forward is original)==(rank in (0,1,5))
        assert state['restored'] and Layer.forward is original
    with pytest.raises(RuntimeError):
        with candidate.binding(torch,SimpleNamespace(Gemma4TextDecoderLayer=Layer),rank=2):
            raise RuntimeError('failure')
    assert Layer.forward is original
