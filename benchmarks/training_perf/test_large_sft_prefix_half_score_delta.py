import torch

from benchmarks.training_perf import large_sft_prefix_half_score_delta as candidate
from benchmarks.training_perf import large_sft_prefix_half_score_delta_probe as probe


def test_pack_inverse_keeps_original_FP32_arithmetic_and_adds_only_prefix():
    source=candidate.source()
    assert 'if (column+j<32)' in source
    assert '__shfl_down_sync' in source
    assert '__float2half_rn(std::ldexp(d,*derivative_shift))' in source
    assert 'return {delta,ph,pl,dh,dl,p,ds,php,plp,dhp,dlp};' in source


def test_prefix_and_tail_cover_each_key_once_and_use_original_BF16_right_operands():
    torch.manual_seed(7)
    p=torch.randn(1,16,96)*.01;ds=torch.randn_like(p)*.001
    q=torch.randn(1,16,32).bfloat16();k=torch.randn(1,96,32).bfloat16();g=torch.randn_like(q)
    ph=(p*2**14).half();dh=(ds*2**14).half()
    def pack(x):
        h=x[:,:,:32].bfloat16();return h,(x[:,:,:32]-h.float()).bfloat16()
    php,plp=pack(p);dhp,dlp=pack(ds)
    result=(None,ph,ph,dh,dh,None,None,php,plp,dhp,dlp)
    actual=candidate.products(torch,result,q,k,g,14)
    expected=(ds@k.float(),ds.transpose(1,2)@q.float(),p.transpose(1,2)@g.float())
    for a,b in zip(actual,expected):torch.testing.assert_close(a,b,rtol=.01,atol=1e-5)
    zero=candidate.products(torch,tuple(torch.zeros_like(x) if isinstance(x,torch.Tensor) else x for x in result),q,k,g,14)
    assert all(not x.count_nonzero() for x in zero)


def test_probe_compares_current_dual_BF16_control_and_unchanged_FP64_gates():
    source=probe.operation_source()
    compile(source,'prefix test','exec')
    assert 'native = candidate.parent.bind' in source
    assert "for kind in ('dense','actual','zero')" in source
    assert 'reference = a.double()@b.double()' in source
    assert "c['max_representation_excess_over_RMS']<=.02" in source
    assert "c['relative_L2']<=.005" in source
