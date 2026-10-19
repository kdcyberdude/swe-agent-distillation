from contextlib import nullcontext
import inspect
from types import FunctionType,SimpleNamespace

import pytest
import torch

from benchmarks.resum_training import checkpoint_key
from benchmarks.training_perf import large_sft_checkpoint_scalars as candidate
from benchmarks.training_perf import large_sft_checkpoint_scalar_probe as probe
from benchmarks.training_perf import test_large_sft_token_pipeline_run as previous


def test_actual_loader_preserves_all60_nonunit_checkpoint_scales(monkeypatch):
    import safetensors
    def policy():
        result=torch.nn.Module();result.text_model=torch.nn.Module()
        result.text_model.layers=torch.nn.ModuleList([torch.nn.Module() for _ in range(60)])
        for layer in result.text_model.layers:
            layer.layer_scalar=torch.nn.Parameter(torch.empty(1,device='meta',dtype=torch.bfloat16),requires_grad=False)
        return result
    tensors={f'model.language_model.layers.{i}.layer_scalar':torch.tensor([.0986328125+i/128],dtype=torch.bfloat16) for i in range(60)}
    reader=SimpleNamespace(keys=lambda:tensors.keys(),get_tensor=lambda name:tensors[name])
    monkeypatch.setattr(safetensors,'safe_open',lambda *_args,**_kwargs:nullcontext(reader))
    original_to=torch.Tensor.to
    def to(value,*args,**kwargs):
        if isinstance(kwargs.get('device'),int):kwargs['device']='cpu'
        return original_to(value,*args,**kwargs)
    monkeypatch.setattr(torch.Tensor,'to',to)
    old=SimpleNamespace(resum=SimpleNamespace(checkpoint_key=checkpoint_key,materialize_nonpersistent_buffers=lambda *_:None))
    native=SimpleNamespace(BASE=candidate.parent.base.ROOT)
    broken=policy();candidate.parent.materialize(torch,broken,native,old,0,1)
    assert all(layer.layer_scalar.item()==1 for layer in broken.text_model.layers)
    with pytest.raises(AssertionError,match='Checkpoint layer scale differs'):candidate.verify(torch,broken,reader)
    fixed=policy();report=candidate.materialize(torch,fixed,native,old,0,1)
    assert report['layers']==60 and report['all_checkpoint_scalar_bytes']
    assert report['values']==[float(tensors[f'model.language_model.layers.{i}.layer_scalar'][0]) for i in range(60)]
    tensors.pop('model.language_model.layers.59.layer_scalar')
    with pytest.raises(AssertionError):candidate.materialize(torch,policy(),native,old,0,1)


@pytest.mark.parametrize('stage_index',[0,1,5])
def test_corrected_loader_keeps_existing_seed_trainability_and_embedding_contract(monkeypatch,stage_index):
    context=SimpleNamespace(**{**vars(candidate.parent),'materialize':candidate._materialize})
    execute=FunctionType(previous.test_loader_keeps_native_seed_BF16_trainability_and_tied_embedding.__code__,
        {**previous.__dict__,'candidate':context},'test_existing_loader_contract')
    execute(monkeypatch,stage_index)


@pytest.mark.parametrize('kind',['local','global','stage'])
def test_fresh_actual_generated_probe_source_adds_scalar_parity_without_relaxing_byte_gates(kind):
    source=probe.stage.source() if kind=='stage' else probe.pipeline.parent.global_probe.source() if kind=='global' else inspect.getsource(probe.pipeline.parent.local.run)
    code=candidate.probe_compile(source,'canonical decoder source','exec')
    assert code is not None
    with pytest.raises(AssertionError):probe.run(dict(native_control_result='old_unit_scale_control'),None,kind)


def test_scalar_fix_is_only_a_checkpoint_missing_mapping_fallback_condition():
    original=inspect.getsource(candidate.parent.materialize)
    assert candidate.corrected_source(original).replace("elif source is None and name.endswith('layer_scalar')", "elif name.endswith('layer_scalar')",1)==original
