from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import small_sft62_gradient_batch as candidate


@pytest.mark.parametrize('trajectory,repetition',[(False,0),(True,0),(True,1),(True,2)])
def test_hash_norm_snapshot_count_and_clipping_are_exact(trajectory,repetition):
    generator = torch.Generator().manual_seed(913)
    gradients = [torch.randn(3,7,generator=generator,dtype=torch.bfloat16).T,
        torch.randn(5,generator=generator),torch.zeros(2,9,dtype=torch.bfloat16)]
    parameters = [SimpleNamespace(grad=g) for g in gradients]
    names = ['lora_A.first','lora_B.second','lora_A.third']
    before = candidate.native(torch,parameters,names,trajectory,repetition,'cpu')
    after = candidate.batched(torch,parameters,names,trajectory,repetition,'cpu')
    assert before[0].hexdigest()==after[0].hexdigest() and torch.equal(before[1],after[1])
    assert before[3]==after[3] and before[2].keys()==after[2].keys()
    for key in before[2]:
        assert torch.equal(before[2][key],after[2][key])
        assert before[2][key].stride()==after[2][key].stride()
    norm_before,norm_after = [float(x[1].sqrt()) for x in (before,after)]
    for g in gradients:
        assert torch.equal(g*min(1.,1./norm_before),g*min(1.,1./norm_after))


@pytest.mark.parametrize('bad',[None,float('nan'),float('inf')])
def test_missing_and_nonfinite_gradients_rejected(bad):
    p = SimpleNamespace(grad=None if bad is None else torch.tensor([bad]))
    for function in (candidate.native,candidate.batched):
        with pytest.raises(RuntimeError):function(torch,[p],['lora_A'],True,1,'cpu')


def test_actual_identity_driver_and_both_original_loop_sources():
    validation = candidate.Validation()
    parameters = [SimpleNamespace(grad=torch.randn(7,3,dtype=torch.bfloat16))]
    assert not validation(torch,parameters,['lora_A'],True,0,'cpu')[2]
    assert validation(torch,parameters,['lora_A'],True,1,'cpu')[2]
    assert validation.passed and validation.audited_gradients==1 and validation.calls==2
    here = Path(candidate.__file__).parent
    for path in (here/'sft.py',here/'research/baseline32k-native-sft-loop-v1.py'):
        source = path.read_text();changed=candidate.transform(source)
        assert 'if args.model == "31b":' in changed
        assert 'p.grad.mul_(min(1., 1. / norm))' in changed
        assert 'optimizer.step()' in changed
        compile(changed,'batched_native_loop','exec')
