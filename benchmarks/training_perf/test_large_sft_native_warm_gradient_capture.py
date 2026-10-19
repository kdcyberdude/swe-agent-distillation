import pytest
import torch
from safetensors.torch import load_file

from benchmarks.training_perf import large_sft_native_warm_gradient_capture as candidate


def test_capture_preserves_actual_gradient_bytes_and_ignores_later_updates(tmp_path):
    # Exercise the full capture byte budget and220 slots without model weights.
    parameter=torch.nn.Parameter(torch.zeros(43827200-219,dtype=torch.bfloat16));parameter.grad=torch.ones_like(parameter)
    parameter.grad[::7]=-3
    small=[torch.nn.Parameter(torch.zeros(1,dtype=torch.bfloat16)) for _ in range(219)]
    for row in small:row.grad=torch.ones_like(row)
    parameters=[parameter,*small];names=[f'parameter{i}' for i in range(220)]
    before=parameter.grad.clone()
    namespace=dict(repetition=0,torch=torch,plan=dict(diagnostic_initial_adapter_sha256='matched',source_sha256={'source.py':'tested'}),
        rank=0,initial_digest='matched',selected=parameters,parameter_names=names,output=tmp_path,
        ids=torch.tensor([1,2,3]),example=dict(loss_start=2))
    candidate.capture(namespace)
    tensors=load_file(str(tmp_path/'rank0.warm_gradients.safetensors'))
    assert torch.equal(tensors['gradient_000'].view(torch.int16),before.view(torch.int16))
    assert torch.equal(parameter.grad.view(torch.int16),before.view(torch.int16))
    assert len(tensors)==220
    candidate.capture({**namespace,'repetition':1})
    with pytest.raises(AssertionError):candidate.capture({**namespace,'initial_digest':'wrong checkpoint'})


def test_actual_native_rank_path_binds_capture_before_generated_run_and_restores(monkeypatch,tmp_path):
    original=candidate.base.capture_local_gradients;calls=[]
    def execute(plan,output):
        assert candidate.base.capture_local_gradients is candidate.capture
        calls.append((plan,output));raise RuntimeError('retained native failure')
    monkeypatch.setattr(candidate.parent,'rank_main',execute)
    with pytest.raises(RuntimeError,match='retained native failure'):candidate.rank_main({'same':'plan'},tmp_path)
    assert calls==[({'same':'plan'},tmp_path)] and candidate.base.capture_local_gradients is original
