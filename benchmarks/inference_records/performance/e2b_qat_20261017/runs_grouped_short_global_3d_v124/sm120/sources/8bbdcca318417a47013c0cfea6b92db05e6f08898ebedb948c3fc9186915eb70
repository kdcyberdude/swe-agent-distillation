import ast

import pytest

from inference_adk_qat_short3d import transform
from inference_adk_qat_short3d_probe import query_rows


SOURCE = '''
def unified_attention(max_seqlen_q, threshold, softmax_segm_max, softmax_segm_expsum):
    tuned = max_seqlen_q > 1
    use_3d = not (threshold is None or max_seqlen_q > 1 or invariant)
    kernel[grid](IS_3D=use_3d)
    if use_3d:
        reduce_segments[grid](segm_max_ptr=softmax_segm_max)
'''


def test_only_dispatch_guard_and_empty_segment_mask_change():
    result = transform(SOURCE)
    expected = ast.parse(SOURCE.replace('threshold is None or max_seqlen_q > 1',
                                       'threshold is None or max_seqlen_q > 5').replace(
        '        reduce_segments',
        '        softmax_segm_max.masked_fill_(softmax_segm_expsum == 0, float("-inf"))\n'
        '        reduce_segments'))
    assert ast.dump(result) == ast.dump(expected)


@pytest.mark.parametrize('source', [SOURCE.replace('use_3d =', 'other ='),
    SOURCE.replace('max_seqlen_q > 1 or invariant', 'max_seqlen_q > 2 or invariant'),
    SOURCE.replace('reduce_segments[grid]', 'other[grid]'), SOURCE + SOURCE])
def test_changed_or_ambiguous_native_contract_fails(source):
    with pytest.raises(ValueError):
        transform(source)


def test_causal_group_rows_preserve_real_consecutive_positions():
    assert query_rows([18,33,257],[5,2,3]) == [13,14,15,16,17,31,32,254,255,256]


@pytest.mark.parametrize('lengths,counts', [([1],[2]),([18],[6]),([18],[]),([0],[1])])
def test_invalid_query_groups_fail(lengths,counts):
    with pytest.raises(ValueError):query_rows(lengths,counts)


def test_grouped_variant_keeps_native_query_block_and_warp_controls_outside_short_global():
    source = SOURCE.replace('    tuned =', '    BLOCK_M = 16 if num_queries_per_kv <= 16 else 32\n'
                            '    BLOCK_Q = BLOCK_M // num_queries_per_kv\n'
                            '    launch_num_warps: int | None = None\n'
                            '    if head_size == 256:\n        BLOCK_M = 32\n    tuned =')
    tree = transform(source,grouped=True)
    statements = tree.body[0].body[:3]
    controls = ast.Module(body=statements,type_ignores=[])
    for length,window,head,expected in [(5,(-1,-1),512,(64,8,8)),(1,(-1,-1),512,(16,2,None)),
            (8,(-1,-1),512,(16,2,None)),(5,(511,0),512,(16,2,None)),(5,(-1,-1),256,(16,2,None))]:
        values=dict(max_seqlen_q=length,window_size=window,head_size=head,num_queries_per_kv=8)
        exec(compile(controls,'<test>','exec'),values)
        assert tuple(values[k] for k in ['BLOCK_M','BLOCK_Q','launch_num_warps']) == expected


def test_grouped_variant_rejects_changed_launch_contract():
    with pytest.raises(ValueError,match='launch tuning'):
        transform(SOURCE,grouped=True)
