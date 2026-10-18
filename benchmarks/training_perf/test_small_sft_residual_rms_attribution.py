"""Producer-identity joins reject graph ambiguity instead of guessing call roles."""
import pytest

from small_sft_residual_rms_attribution import parse,classify


def norm(op,source,weight):
    return parse(f':RMS, seq = {op}, op_id = {op}, sizes = [[1, 17, 1536], [1536], []], input_op_ids = [({source},0), ({weight},0), (0,-1)]')


def add(op,a,b):
    return parse(f':aten::add, op_id = {op}, sizes = [[1, 17, 1536], [1, 17, 1536], []], input_op_ids = [({a},0), ({b},0), (0,-1)]')


def test_actual_colon_label_and_backward_sequence():
    assert parse(':RMSBackward, stashed seq = 17, op_id = 41, sizes = [[1, 17, 1536]], input_op_ids = [(40,0)]')['sequence']==17
    assert parse(':unrelated, op_id = 41') is None
    with pytest.raises(AssertionError):parse('RMS, seq = 1')


def test_replay_joins_by_weight_and_exact_producer_with_ple_without_prenorm():
    records = [norm(11,1,101),norm(12,1,101),norm(20,2,102),norm(21,3,103),add(30,1,20),add(31,21,4)]
    pairs,post,pre = classify(records)
    assert len(pairs)==2 and post=={(102,0),(103,0)} and pre=={(101,0)}
    assert pairs[0]['pre_weight']==(101,0) and pairs[1]['pre_weight'] is None


def test_ambiguous_pre_weight_or_two_norm_sum_is_rejected():
    with pytest.raises(AssertionError,match='Ambiguous pre'):
        classify([norm(11,1,101),norm(12,1,102),norm(20,2,103),add(30,1,20)])
    with pytest.raises(AssertionError,match='two-normalization'):
        classify([norm(11,1,101),norm(12,2,102),add(30,11,12)])
