import inspect

import pytest
import torch

from benchmarks.training_perf import large_sft_fp16_accum_probe as candidate


@pytest.mark.parametrize('factor',[1.,2.**-40,0.])
@pytest.mark.parametrize('split',[0,32])
def test_scaled_bf16_inputs_preserve_zero_and_small_gradient_range(factor,split):
    torch.manual_seed(117)
    left = (torch.randn(1,13,64)*factor).bfloat16()
    right = (torch.randn(64,16)*.01).bfloat16()
    prepared,scale = candidate.scaled_operand(torch,right)
    original = torch.backends.cuda.matmul.allow_fp16_accumulation
    actual = candidate.matmul(torch,left,prepared,scale,split_k=split)
    reference = left.double()@right.double()
    assert torch.backends.cuda.matmul.allow_fp16_accumulation == original
    assert torch.isfinite(actual).all()
    if factor:
        assert (actual.double()-reference).norm()/reference.norm() < .005
    else:
        assert not actual.count_nonzero()


def test_accumulator_flag_restores_after_failure():
    original = torch.backends.cuda.matmul.allow_fp16_accumulation
    with pytest.raises(ValueError):
        with candidate.accumulator(torch):
            assert torch.backends.cuda.matmul.allow_fp16_accumulation
            raise ValueError('original operation failure')
    assert torch.backends.cuda.matmul.allow_fp16_accumulation == original


def test_native_case_fixture_and_fp64_gate_source_inverse():
    original = inspect.getsource(candidate.parent.run)
    changed = candidate.render_run(original)
    for before,after in reversed(candidate.REPLACEMENTS):changed = changed.replace(after,before,1)
    assert changed == original
