import pytest
import torch

from benchmarks.training_perf import large_sft_native_norm_quality_run as candidate


@pytest.mark.parametrize('shape,weighted',[((1,128,256),True),((1,17,32,512),True),((1,19,16,256),False)])
def test_chunk_oracle_matches_original_row_reductions_and_counts_every_head(shape,weighted):
    generator=torch.Generator().manual_seed(7)
    x=torch.randn(shape,generator=generator,dtype=torch.bfloat16)
    g=torch.randn(shape,generator=generator,dtype=torch.bfloat16)
    w=torch.randn(shape[-1],generator=generator,dtype=torch.bfloat16) if weighted else None
    r=torch.rsqrt(x.float().square().mean(-1,keepdim=True)+1e-6)
    dr=(((g*w).float() if w is not None else g.float())*x.float()).sum(-1,keepdim=True)
    assert candidate.warm_statistics(torch,x,g,w,r,dr)==x.numel()//shape[-1]
    bad=dr.clone();bad.flatten()[0]+=1
    with pytest.raises(AssertionError,match='dr bytes'):candidate.warm_statistics(torch,x,g,w,r,bad)


def test_model_and_provider_guards_remain_in_exact_scope_inverse():
    source=candidate.scope_source();compile(source,'native norm warm batching','exec')
    assert "assert plan['norm_native_reductions'] is True" in source
    assert "selected=candidate.create_vjp(statistics)" in source
    assert "assert row['calls']>0" in source
    assert '_warm_statistics(torch,x,g,w,r,dr)' in source
