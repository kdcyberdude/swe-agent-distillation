import pytest
import torch

from benchmarks.training_perf import large_sft_half_score_delta as candidate


def test_output_representation_inverse_preserves_full_native_FP32_tree_and_debug_values():
    source = candidate.source()
    assert 'float reduced=((accumulator[0]+accumulator[1])+accumulator[2])+accumulator[3];' in source
    assert '__fmul_rn(p,__fsub_rn(gradients.val[j],reduced))' in source
    assert 'ps.val[j]=p;ds.val[j]=d;' in source
    assert 'config.step_input==512 && config.step_output==1' in source
    assert 'auto pl=ph,dh=at::empty_like(ph),dl=dh;' in source
    assert source.count('__float2half_rn') == 2
    assert 'at::BFloat16' not in source and '__nv_bfloat16' not in source


@pytest.mark.parametrize('magnitude',[0,1e-12,1e-3,1])
def test_scaled_half_product_includes_original_operand_error_and_handles_zero(magnitude):
    generator = torch.Generator().manual_seed(37)
    left = torch.randn((1,17,128),generator=generator)*magnitude
    right = torch.randn((1,128,31),generator=generator,dtype=torch.bfloat16)
    shift = candidate.derivative_shift(torch,left)
    represented = torch.ldexp(left,shift).to(torch.float16)
    actual = candidate.product(torch,represented,right,shift)
    expected = left.double()@right.double()
    assert torch.isfinite(actual).all()
    assert (actual.double()-expected).norm() <= .005*expected.norm()
    if magnitude == 0:assert not actual.count_nonzero()
