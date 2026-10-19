import ast
from pathlib import Path
from types import SimpleNamespace as S

import pytest

from inference_31b_value_columns import ColumnRouter,kernel_tree

SOURCE=Path(__file__).parents[1]/'inference_records/performance/31b_mfu50_20261018/preparation/native_unified_attention_exact_source_CPU_v1.py'


@pytest.mark.parametrize('parts',[2,4])
def test_native_score_softmax_and_loop_AST_unchanged(parts):
    source=SOURCE.read_text();original=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='kernel_unified_attention')
    changed=kernel_tree(ast.get_source_segment(source,original),parts).body[0]
    def signature(node):
        return [ast.dump(n,include_attributes=False) for n in ast.walk(node) if isinstance(n,ast.Call)
            and ast.unparse(n.func) in ('tl.dot','softmax_step','compute_tile_loop_bounds','compute_kv_seq_mask')]
    assert signature(original)==signature(changed)
    loop=lambda node:next(n for n in ast.walk(node) if isinstance(n,ast.For) and ast.unparse(n.target)=='j')
    assert ast.dump(loop(original).iter)==ast.dump(loop(changed).iter)
    assert changed.name==f'kernel_value_columns_{parts}'


def arguments():
    tensor=S(shape=(5,32,512),dtype='BF16')
    return dict(query_ptr=tensor,key_cache_ptr=tensor,value_cache_ptr=tensor,
        num_seqs=1,num_query_heads=32,num_queries_per_kv=8,BLOCK_M=16,BLOCK_Q=2,
        HEAD_SIZE=512,HEAD_SIZE_PADDED=512,SLIDING_WINDOW=0,KV_QUANT_MODE=0,
        IS_3D=False,USE_TD=False,USE_TD_QO=False,USE_FP8=False,Q_IS_FP8=False)


def test_only_grid_changes_all_native_arguments_and_return_identity_preserved():
    calls=[];sentinel=object()
    class Kernel:
        def __init__(self,name):self.name=name
        def __getitem__(self,grid):
            def launch(*args,**kwargs):calls.append((self.name,grid,args,kwargs));return sentinel
            return launch
    router=ColumnRouter(Kernel('native'),Kernel('columns'),2,'BF16');kwargs=arguments()
    assert router[(3,4)](**kwargs) is sentinel
    assert calls[0][0:3]==('columns',(3,4,2),())
    assert all(calls[0][3][k] is v for k,v in kwargs.items())
    for change in (dict(num_seqs=2),dict(SLIDING_WINDOW=1024),dict(KV_QUANT_MODE=1),dict(USE_TD=True),
            dict(USE_TD_QO=True),dict(IS_3D=True),dict(HEAD_SIZE=256),dict(BLOCK_M=32)):
        assert router[(3,4)](**(kwargs|change)) is sentinel
        assert calls[-1][0:3]==('native',(3,4),())
    assert router.selected==1 and router.fallback==8


@pytest.mark.parametrize('parts',[1,3,True])
def test_undeclared_value_parts_rejected(parts):
    with pytest.raises(ValueError):kernel_tree('',parts)
