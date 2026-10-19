from types import SimpleNamespace

import pytest
import torch

from benchmarks.training_perf import large_sft_native_gelu_product as candidate


def backend():
    def forward(gate,up,debug):
        activation = torch.nn.functional.gelu(gate,approximate='tanh')
        return activation*up,activation
    def backward(gate,up,incoming,debug):
        activation = torch.nn.functional.gelu(gate,approximate='tanh')
        ga = incoming*up
        return torch.ops.aten.gelu_backward(ga,gate,approximate='tanh'),incoming*activation,ga
    return SimpleNamespace(forward=forward,backward=backward)


def test_strided_sibling_views_keep_native_autograd_and_save_only_two_inputs():
    generator = torch.Generator().manual_seed(53)
    combined = torch.randn((1,2048,24),generator=generator,dtype=torch.bfloat16).requires_grad_()
    gate,up = combined[:,:,:12],combined[:,:,12:]
    incoming = torch.randn(gate.shape,generator=generator,dtype=torch.bfloat16)
    original = torch.nn.functional.gelu(gate,approximate='tanh')*up
    expected = torch.autograd.grad(original,(gate,up),incoming)
    saved = []
    def pack(value):saved.append(value);return value
    with torch.autograd.graph.saved_tensors_hooks(pack,lambda value:value):
        result = candidate.create(torch,backend())(gate,up)
    actual = torch.autograd.grad(result,(gate,up),incoming)
    assert torch.equal(result,original) and all(torch.equal(a,b) for a,b in zip(actual,expected))
    assert saved == [gate,up] and not gate.is_contiguous() and not up.is_contiguous()
    assert sum(v.numel()*v.element_size() for v in saved) == 2*gate.numel()*gate.element_size()


def test_saved_native_inputs_reject_mutation():
    gate = torch.ones((1,16,12),dtype=torch.bfloat16,requires_grad=True)
    up = torch.ones_like(gate,requires_grad=True)
    result = candidate.create(torch,backend())(gate,up)
    with torch.no_grad():gate.add_(1)
    with pytest.raises(RuntimeError,match='modified by an inplace operation'):
        result.sum().backward()


def test_primary_source_hashes_and_full_native_scalar_body(tmp_path,monkeypatch):
    import hashlib
    body = ('      gpu_kernel(it, [] GPU_LAMBDA(scalar_t x) -> scalar_t {\n'
        '        return c10::cuda::compat::tanh(inner);\n      });\n')*2
    body += ('          gpu_kernel(it, [] GPU_LAMBDA(scalar_t dy, scalar_t x) -> scalar_t {\n'
        '            return dy*tanh_derivative;\n        });\n')*2
    native,license_path = tmp_path/'native.cu',tmp_path/'LICENSE'
    native.write_text(body);license_path.write_text('Test license')
    monkeypatch.setattr(candidate,'GELU_SHA',hashlib.sha256(body.encode()).hexdigest())
    monkeypatch.setattr(candidate,'LICENSE_SHA',hashlib.sha256(b'Test license').hexdigest())
    source = candidate.source(native,license_path)
    assert 'return c10::cuda::compat::tanh(inner);' in source
    assert 'return dy*tanh_derivative;' in source
    native.write_text(body+' ')
    with pytest.raises(AssertionError):candidate.source(native,license_path)
