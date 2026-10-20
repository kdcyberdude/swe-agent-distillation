import ast
import copy
from pathlib import Path

import pytest

import inference_adk_qat_prefill_reuse as prefill
from inference_adk_qat_query3_tile import transform,cpu_controls

NATIVE=Path(__file__).parents[1]/'inference_records/performance/e2b_qat_20261017/preparation/kv_lossless_attention_v145/native_unified_attention.py'


def test_actual_native_host_only_changes_the_two_selection_guards():
    host=prefill.host_source(NATIVE.read_text())
    original=prefill.transform(host)
    candidate=transform(host)
    modified=[]
    for left,right in zip(ast.walk(original),ast.walk(candidate),strict=True):
        if isinstance(left,ast.Compare) and ast.dump(left)!=ast.dump(right):
            modified.append((left,right))
    assert len(modified)==2
    for left,right in modified:
        assert ast.unparse(left)=='max_seqlen_q >= 64'
        assert ast.unparse(right)=='max_seqlen_q == 3'
    inverse=copy.deepcopy(candidate)
    for node in ast.walk(inverse):
        if isinstance(node,ast.Compare) and ast.unparse(node)=='max_seqlen_q == 3':
            node.ops=[ast.GtE()];node.comparators=[ast.Constant(64)]
    assert ast.dump(inverse,include_attributes=False)==ast.dump(original,include_attributes=False)


@pytest.mark.parametrize('count',[1,2,3,4,5,17,64,8192])
def test_guard_selects_only_three_query_global512(count):
    tree=transform(prefill.host_source(NATIVE.read_text()))
    guards=[n.test for n in ast.walk(tree) if isinstance(n,ast.IfExp) and 'max_seqlen_q == 3' in ast.unparse(n.test)]
    assert len(guards)==2
    for guard in guards:
        expression=compile(ast.Expression(guard),'<selection>','eval')
        for head,window in ((512,(-1,-1)),(256,(-1,-1)),(512,(511,0))):
            assert eval(expression,dict(max_seqlen_q=count,head_size=head,window_size=window))==(count==3 and head==512 and window==(-1,-1))


def test_actual_source_controls_and_drift_rejection():
    assert cpu_controls(NATIVE)['passed']
    with pytest.raises(ValueError,match='source changed'):
        prefill.host_source(NATIVE.read_text()+'\n')
