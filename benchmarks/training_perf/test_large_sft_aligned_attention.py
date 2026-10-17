from types import SimpleNamespace

import pytest
import torch

from benchmarks.training_perf import large_sft_aligned_attention as candidate


@pytest.mark.parametrize('inner,columns,transpose',[(13,17,False),(16,17,True),(13,16,True),(16,16,False)])
def test_private_zero_padding_preserves_requested_bf16_contraction(inner,columns,transpose):
    torch.manual_seed(7)
    left=torch.randn(2,7,inner).bfloat16()
    right=torch.randn(2,columns,inner).bfloat16().transpose(1,2) if transpose else torch.randn(2,inner,columns).bfloat16()
    def bmm(a,b,*,out_dtype):
        assert a.is_contiguous() and b.is_contiguous()
        assert a.shape[-1]%8==b.shape[-1]%8==0
        return torch.bmm(a.double(),b.double()).float()
    proxy=SimpleNamespace(**{**vars(torch),'bmm':bmm})
    actual=candidate.aligned_bmm(proxy,left,right,out_dtype=torch.float32)
    expected=torch.bmm(left.double(),right.double())
    assert actual.shape==(2,7,columns)
    torch.testing.assert_close(actual,expected.float(),atol=0,rtol=0)


def test_forward_uses_the_original_provider_and_original_operands(monkeypatch):
    calls=[];original=object();backward=object()
    def create(torch,*,enabled):
        calls.append(torch)
        return SimpleNamespace(forward=original if torch is real else object(),vjp=backward)
    real=SimpleNamespace()
    monkeypatch.setattr(candidate.parent,'create',create)
    core=candidate.create(real,enabled=True)
    assert core.forward is original and core.vjp is backward
    assert calls[1] is real and calls[0] is not real
