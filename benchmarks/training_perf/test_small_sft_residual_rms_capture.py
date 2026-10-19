"""Native hooks must preserve checkpointed branches, retire, and restore owners."""
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json

import pytest
import torch
from torch.utils.checkpoint import checkpoint

import small_sft_residual_rms_capture as candidate
import small_sft_residual_rms_capture_run as worker
import training_state


class Norm(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1536,dtype=torch.bfloat16),requires_grad=False)

    def forward(self,x):
        values = x.float()
        return (values*(values.square().mean(-1,keepdim=True)+1e-6).pow(-.5)*self.weight.float()).to(x.dtype)


class Layer(torch.nn.Module):
    def __init__(self,config,layer_idx):
        super().__init__()
        self.enable_moe_block = False
        self.hidden_size_per_layer_input = 256
        for role in candidate.ROLES:setattr(self,role,Norm())
        self.per_layer_input_gate = torch.nn.Identity()

    def forward(self,x):
        h = x+self.post_attention_layernorm(self.input_layernorm(x)*.25)
        h = h+self.post_feedforward_layernorm(self.pre_feedforward_layernorm(h)*.5)
        h = h+self.post_per_layer_input_norm(self.per_layer_input_gate(h)*.75)
        return h*2


@pytest.mark.parametrize('checkpointed',[False,True])
def test_native_samples_checkpoint_and_hash_only_export(tmp_path,checkpointed):
    torch.manual_seed(814)
    values = torch.randn(1,7,1536,dtype=torch.bfloat16)
    g = torch.randn_like(values)
    original_init = Layer.__init__
    original_record,original_save = training_state.tensor_record,training_state.save_file
    baseline = values.clone().requires_grad_()
    Layer(None,34)(baseline).backward(g)
    with candidate.binding(torch,SimpleNamespace(Gemma4TextDecoderLayer=Layer),output=tmp_path,rank=2):
        layer = Layer(None,34)
        x = values.clone().requires_grad_()
        y = checkpoint(layer,x,use_reentrant=False) if checkpointed else layer(x)
        y.backward(g)
        assert torch.equal(x.grad,baseline.grad)
        assert all(not module._forward_hooks and not module._forward_pre_hooks for module in layer.modules())
        local,metadata = training_state.tensor_record(torch.tensor(1.))
        assert metadata['sha256']==hashlib.sha256(local.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()
        training_state.save_file({str(i):torch.tensor(1.) for i in range(400)},str(tmp_path/'rank2.training-state.safetensors'))
    assert (Layer.__init__,training_state.tensor_record,training_state.save_file)==(original_init,original_record,original_save)
    assert not (tmp_path/'rank2.training-state.safetensors').exists()
    metadata = json.loads((tmp_path/'rank2.residual-rms-capture.json').read_text())
    assert metadata['complete'] and metadata['hooks_retired'] and metadata['restored']
    from safetensors.torch import load_file
    samples = load_file(tmp_path/'residual-rms-actual.safetensors')
    assert len(samples)==26
    assert torch.equal(samples['input_layernorm.dX'],baseline.grad)


def test_failure_restores_and_preserves_partial_inputs(tmp_path):
    original = Layer.__init__
    with pytest.raises(RuntimeError,match='partial'):
        with candidate.binding(torch,SimpleNamespace(Gemma4TextDecoderLayer=Layer),output=tmp_path,rank=2):
            Layer(None,34)(torch.ones(1,3,1536,dtype=torch.bfloat16,requires_grad=True))
            raise RuntimeError('partial')
    assert Layer.__init__ is original
    metadata = json.loads((tmp_path/'rank2.residual-rms-capture.json').read_text())
    assert not metadata['complete'] and metadata['restored']
    assert (tmp_path/'residual-rms-actual.safetensors').is_file()


def test_capture_worker_preserves_recipe_with_exact_inverse():
    source = Path(worker.__file__).with_name('small_sft_forward_cache_run.py').read_text()
    changed = worker.rewrite(source)
    compile(changed,'capture-worker','exec')
    assert changed.count('capture.binding(')==1
    assert changed.count('compressed.binding(')==1
    assert 'small_sft_compressed_mlp_scratch_binding as compressed' in changed
    with pytest.raises((AssertionError,ValueError)):worker.rewrite(source.replace(' as capacity,',' as changed_capacity,'))


def test_state_hash_mode_has_no_observer_or_model_binary(tmp_path):
    with candidate.binding(torch,SimpleNamespace(Gemma4TextDecoderLayer=Layer),output=tmp_path,rank=2,observe=False):
        layer = Layer(None,34)
        layer(torch.ones(1,3,1536,dtype=torch.bfloat16))
        assert all(not m._forward_hooks and not m._forward_pre_hooks for m in layer.modules())
    metadata=json.loads((tmp_path/'rank2.residual-rms-capture.json').read_text())
    assert metadata['restored'] and 'complete' not in metadata
    assert not (tmp_path/'residual-rms-actual.safetensors').exists()


def test_model_worker_uses_hash_only_mode_and_same_qualified_recipe():
    import small_sft_residual_rms_model_run as model
    source=Path(model.__file__).with_name('small_sft_forward_cache_run.py').read_text()
    changed=model.rewrite(source)
    compile(changed,'model-worker','exec')
    assert changed.count('observe=False')==1
    assert changed.count('compressed.binding(')==1 and changed.count('_residual_scope(')==1
