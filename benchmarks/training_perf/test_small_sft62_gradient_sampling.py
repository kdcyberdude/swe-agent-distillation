from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import small_sft62_gradient_batch as reference
import small_sft62_gradient_sampling as candidate


@pytest.mark.parametrize('trajectory,repetition',[(False,0),(True,0),(True,1),(True,3)])
def test_unhashed_keeps_native_FP64_norm_count_snapshots_clipping_and_input_bytes(trajectory,repetition):
    rng=torch.Generator().manual_seed(273)
    values=[torch.randn(3,7,generator=rng,dtype=torch.bfloat16).T,torch.randn(17,generator=rng),torch.zeros(2,5,dtype=torch.bfloat16)]
    originals=[g.clone() for g in values];parameters=[SimpleNamespace(grad=g) for g in values];names=['lora_A.0','lora_B.1','lora_A.2']
    before=reference.native(torch,parameters,names,trajectory,repetition,'cpu')
    after=candidate.unhashed(torch,parameters,names,trajectory,repetition,'cpu')
    assert after[0] is None and torch.equal(before[1],after[1]) and before[3]==after[3]
    assert before[2].keys()==after[2].keys() and all(torch.equal(before[2][k],after[2][k]) for k in before[2])
    for g,original in zip(values,originals):
        assert torch.equal(g,original)
        assert torch.equal(g*min(1.,1./float(before[1].sqrt())),g*min(1.,1./float(after[1].sqrt())))


@pytest.mark.parametrize('bad',[None,float('nan'),float('inf')])
def test_unhashed_preserves_each_missing_and_finite_rejection(bad):
    p=SimpleNamespace(grad=None if bad is None else torch.tensor([bad]))
    with pytest.raises(RuntimeError):candidate.unhashed(torch,[p],['lora_A'],True,3,'cpu')


def test_sampling_returns_null_only_at_declared_steps_and_both_native_loops_keep_outer_checks(tmp_path):
    v=candidate.Validation();parameters=[SimpleNamespace(grad=torch.randn(7,3,dtype=torch.bfloat16))]
    for step in (0,1,2,3,17,64,65):
        result=v(torch,parameters,['lora_A'],True,step,'cpu')
        assert (result[0] is not None)==candidate.sampled(step)
    assert v.logged_repetitions==[0,1,2,64] and v.unhashed_calls==3 and v.calls==7 and v.passed
    v.write(tmp_path,0)
    here=Path(candidate.__file__).parent
    for p in (here/'sft.py',here/'research/baseline32k-native-sft-loop-v1.py'):
        text=candidate.transform(p.read_text());compile(text,'sampled_native_loop','exec')
        assert '"gradient_sha256": gradients.hexdigest() if gradients is not None else None' in text
        assert 'p.grad.mul_(min(1., 1. / norm))' in text and 'optimizer.step()' in text
