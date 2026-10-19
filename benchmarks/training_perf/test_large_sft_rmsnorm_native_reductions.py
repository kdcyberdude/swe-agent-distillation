import inspect
from types import SimpleNamespace

import pytest
import torch

from benchmarks.training_perf import large_sft_rmsnorm_native_reductions as native


def test_native_reduction_binding_keeps_forward_and_defaults_off():
    original = SimpleNamespace(__name__='qat_actor_eager_native_norm_forward_v2')
    with pytest.raises(ValueError,match='Explicit'):
        native.create(torch,original)
    function = native.create(torch,original,enabled=True)
    cls = inspect.getclosurevars(function).nonlocals['RetiredChunks']
    assert cls.backward.__globals__['vjp'] is native.vjp
    assert '_backward' not in cls.forward.__code__.co_names
    assert native.binding.__kwdefaults__ == dict(enabled=False)


def test_native_reduction_VJP_rejects_CPU_operands_before_GPU_access():
    inputs = torch.ones(1,13,512,dtype=torch.bfloat16)
    with pytest.raises(AssertionError):
        native.vjp(torch,inputs,None,inputs)


@pytest.mark.parametrize('shape',[(1,2049,5376),(1,2049,4,512)])
def test_direct_chunk_output_has_flat_kernel_storage(shape):
    output = torch.empty(shape,dtype=torch.bfloat16)
    for start in (0,1024,2048):
        part = output[:,start:start+1024]
        assert part.is_contiguous() and part.stride(-1) == 1
        assert part.storage_offset() == start*output[0,0].numel()
