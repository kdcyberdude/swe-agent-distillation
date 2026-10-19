import pytest
import torch
from safetensors.torch import save_file

from benchmarks.training_perf import large_sft_fresh_global47_readout as audit


def test_payload_equality_ignores_file_headers_but_requires_every_tensor_bit(tmp_path):
    left=tmp_path/'left.safetensors';right=tmp_path/'right.safetensors'
    values=dict(incoming=torch.tensor([0.,1.,2.],dtype=torch.bfloat16))
    save_file(values,str(left),metadata=dict(label='control'))
    save_file(values,str(right),metadata=dict(label='candidate'))
    assert audit.payloads_exact(left,right)==1
    values['incoming'][0]=-0.
    save_file(values,str(right))
    with pytest.raises(AssertionError,match='bytes differ'):audit.payloads_exact(left,right)


def test_existing_deep_reader_gets_real_changed_cache_geometry():
    assert audit.validate_results.__code__ is audit.parent.validate_results.__code__
    assert audit.validate_results.__globals__['model'] is audit.model
    assert audit.validate_results.__globals__['legacy'].GPU_MLP==audit.model.GPU_MLP
    assert audit.validate_results.__globals__['legacy'].schedule.GPU_MLP==audit.model.GPU_MLP
    assert audit.read_model.__globals__['validate_results'] is audit.validate_results
