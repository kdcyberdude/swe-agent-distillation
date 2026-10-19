from types import SimpleNamespace

import pytest
import torch

from benchmarks.training_perf import large_sft_mm_attention as candidate


@pytest.mark.parametrize('batch',[1,4])
def test_separate_dispatch_preserves_each_original_bf16_contraction(batch):
    torch.manual_seed(7)
    left=torch.randn(batch,7,13).bfloat16()
    right=torch.randn(batch,17,13).bfloat16().transpose(1,2)
    calls=[]
    def mm(a,b,*,out_dtype):
        calls.append((a.shape,b.shape,out_dtype))
        return torch.mm(a.double(),b.double()).float()
    proxy=SimpleNamespace(**{**vars(torch),'mm':mm})
    actual=candidate.separate_mm(proxy,left,right,out_dtype=torch.float32)
    expected=torch.bmm(left.double(),right.double()).float()
    torch.testing.assert_close(actual,expected,atol=0,rtol=0)
    assert len(calls)==batch
