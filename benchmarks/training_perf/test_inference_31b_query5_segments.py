import ast
import copy
from pathlib import Path

import pytest

from inference_adk_qat_prefill_reuse import host_source
from inference_31b_query5_segments import GUARD,transform

NATIVE = Path(__file__).parents[1]/'inference_records/performance/e2b_qat_20261017/preparation/kv_lossless_attention_v145/native_unified_attention.py'


def test_native_AST_inversion_preserves_every_other_host_statement():
    source = host_source(NATIVE.read_text())
    tree = transform(source)
    assignments = {n.targets[0].id:n for n in tree.body[0].body
        if isinstance(n,ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0],ast.Name)}
    clauses = assignments['use_3d'].value.operand.values
    positions = [i for i,n in enumerate(clauses) if isinstance(n,ast.BoolOp) and ast.unparse(n.values[0]) == 'max_seqlen_q > 1']
    assert len(positions) == 1
    i = positions[0]; clauses[i] = clauses[i].values[0]
    assignments['TILE_SIZE_DECODE'].value = assignments['TILE_SIZE_DECODE'].value.orelse
    assert ast.dump(tree,include_attributes=False) == ast.dump(ast.parse(source),include_attributes=False)


@pytest.mark.parametrize('change',[{},dict(max_seqlen_q=4),dict(head_size=256),dict(window_size=(1023,0)),
    dict(num_query_heads=8,num_kv_heads=1),dict(num_seqs=2)])
def test_exact_geometry_guard(change):
    values = dict(max_seqlen_q=5,head_size=512,window_size=(-1,-1),num_query_heads=32,num_kv_heads=4,num_seqs=1)
    values.update(change)
    assert eval(GUARD,values) == (not change)
