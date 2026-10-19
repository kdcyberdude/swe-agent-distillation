"""Producer-identity joins reject graph ambiguity instead of guessing call roles."""
import pytest

from small_sft_residual_rms_attribution import parse,classify,outermost,attach_outputs,original_forward


def norm(op,source,weight,output=None):
    result = parse(f':RMS, seq = {op}, op_id = {op}, sizes = [[1, 17, 1536], [1536], []], input_op_ids = [({source},0), ({weight},0), (0,-1)]')
    return dict(result,output_producer=op if output is None else output)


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


def test_actual_allocation_producer_differs_from_custom_function_id():
    pairs,post,pre = classify([norm(11,1,101,111),norm(20,2,102,120),add(30,1,120)])
    assert pairs==[dict(norm_op=20,add_op=30,post_weight=(102,0),pre_weight=(101,0))]


def test_nested_dispatcher_is_one_operation_and_changed_arguments_reject():
    outer = dict(add(30,1,120),cpu_start=10,cpu_end=30)
    inner = dict(add(32,1,120),cpu_start=12,cpu_end=25)
    assert outermost([inner,outer])==[outer]
    with pytest.raises(AssertionError,match='Different nested'):
        outermost([outer,dict(inner,inputs=[(2,0),(120,0),(0,-1)])])


def test_output_allocation_scope_thread_and_duplicate_guards():
    frame = dict(norm(20,2,102),pid=1,tid=2,cpu_start=10,cpu_end=30)
    allocation = parse('aten::empty_like, op_id = 120, sizes = [[1, 17, 1536], [], [], [], [], []], input_op_ids = [(2,0), (0,-1), (0,-1), (0,-1), (0,-1), (0,-1)]')
    outer = dict(allocation,pid=1,tid=2,cpu_start=12,cpu_end=20)
    inner = dict(outer,op=122,cpu_start=14,cpu_end=18)
    attach_outputs([frame],[outer,inner])
    assert frame['output_producer']==120
    for rows in [[dict(outer,tid=3)],[outer,dict(outer,op=124,cpu_start=21,cpu_end=25)]]:
        with pytest.raises(AssertionError,match='one original output allocation'):attach_outputs([dict(frame)],rows)


def test_sequence_reuse_on_replay_thread_and_future_forward_are_not_original():
    backward = dict(pid=5,cpu_start=30)
    original = dict(pid=5,tid=5,cpu_end=10)
    replay = dict(pid=5,tid=9,cpu_end=20)
    future = dict(pid=5,tid=5,cpu_end=40)
    assert original_forward([original,replay,future],backward) is original
    with pytest.raises(AssertionError):original_forward([replay,future],backward)
    with pytest.raises(AssertionError):original_forward([original,dict(original,cpu_end=15)],backward)
