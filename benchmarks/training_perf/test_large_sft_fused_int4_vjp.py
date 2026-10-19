import ast

from benchmarks.training_perf import large_sft_fused_int4_vjp as candidate


def test_original_axis_decode_and_BF16_round_boundary_precede_unchanged_dot():
    source=candidate.source();ast.parse(source)
    assert 'packed >> ((k[None, :] % 8) * 4)' in source
    assert 'k[None, :] // 32' in source
    assert "tl.cast(signed.to(tl.float32) * scale, tl.bfloat16" in source
    assert source.index('weight = tl.cast')<source.index('tl.dot(incoming, weight, accumulator')


def test_configurations_cover_native_dimensions_and_mask_natural_row_tails():
    source=candidate.source()
    assert 'm[:, None] < M' in source
    assert len(set(candidate.CONFIGURATIONS))==6
    for bm,bk,bn,warps,stages in candidate.CONFIGURATIONS:
        assert bm%16==bk%32==bn%32==0 and warps in (4,8) and stages in (1,2,3)
