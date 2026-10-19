import ast
import copy
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks.training_perf import large_sft_local_range_online_forward as worker


def test_source_inverse_preserves_the_online_arithmetic():
    source=worker.source()
    for before,after in reversed(worker.CENTERING+worker.RANGES):source=source.replace(after,before,1)
    assert source==worker.parent.KERNEL_SOURCE
    assert 'numerator=tl.dot(high,value,numerator' in worker.source()
    assert 'numerator=tl.dot(low,value,numerator' in worker.source()
    assert '(maximum-safe_maximum)*1.4426950408889634' in worker.source()


def test_range_source_keeps_the_previously_screened_centered_arithmetic():
    from benchmarks.training_perf import large_sft_centered_dual_forward as reference
    source=worker.source()
    for before,after in reversed(worker.RANGES):source=source.replace(after,before,1)
    assert source==reference.source()


def coordinates():
    """Execute the real generated kernel's integer and mask expressions."""
    function=ast.parse(worker.source()).body[0]
    names={'block','head','kvhead','local_rows','rows','lanes','first','last','columns','legal'}
    loads={n.targets[0].id:n.value for n in ast.walk(function) if isinstance(n,ast.Assign)
        and len(n.targets)==1 and isinstance(n.targets[0],ast.Name) and n.targets[0].id in ('query','key','value')}
    def selected(statements):
        result=[]
        for node in statements:
            if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name) and node.targets[0].id in names:result.append(copy.deepcopy(node))
            elif isinstance(node,(ast.If,ast.For)):
                body=selected(node.body)
                if body:
                    clone=copy.deepcopy(node);clone.body=body;clone.orelse=[]
                    if isinstance(node,ast.For):
                        for target,load in (('query_mask','query'),('key_mask','key'),('value_mask','value')):
                            clone.body.append(ast.Assign(targets=[ast.Name(id=target,ctx=ast.Store())],value=copy.deepcopy(loads[load].args[1])))
                        clone.body+=ast.parse('records.append((rows,local_rows,columns,legal,query_mask,key_mask,value_mask))').body
                    result.append(clone)
        return result
    arguments='T QS QROWS BASE KTOTAL M N W G tl records'.split()
    generated=ast.FunctionDef(name='run',args=ast.arguments(posonlyargs=[],args=[ast.arg(arg=x) for x in arguments],kwonlyargs=[],kw_defaults=[],defaults=[]),
        body=selected(function.body),decorator_list=[])
    module=ast.fix_missing_locations(ast.Module(body=[generated],type_ignores=[]));scope={}
    exec(compile(module,__file__+':actual_generated_index_expressions','exec'),scope)
    return scope['run']


@pytest.mark.parametrize('total',worker.parent.LENGTHS)
def test_generated_ranges_match_full_causal_window_and_keep_loads_in_bounds(total):
    run=coordinates()
    for start in range(0,total,1024):
        end=min(start+1024,total);base=max(0,start-1024);width=end-start
        for block in dict.fromkeys((0,(width-1)//32)):
            tl=SimpleNamespace(program_id=lambda axis:block if axis==0 else 14,
                arange=np.arange,minimum=np.minimum,maximum=np.maximum)
            records=[];run(total,start,width,base,end-base,32,64,1024,2,tl,records)
            expected=list(worker.parent.key_tiles(total,start+block*32,1024))
            assert [int(r[2][0]) for r in records]==expected
            for rows,local,columns,legal,qmask,kmask,vmask in records:
                assert np.array_equal(kmask.reshape(-1),vmask.reshape(-1))
                live=columns[kmask.reshape(-1)]-base
                assert np.all((live>=0)&(live<end-base))
                assert np.array_equal(qmask.reshape(-1),local<width)
                assert not np.any(legal[local>=width])
            for row,absolute in enumerate(records[0][0]):
                actual=np.concatenate([columns[legal[row]] for _,_,columns,legal,*_ in records])
                expected=np.arange(max(0,absolute-1023),absolute+1) if absolute<end else np.array([],dtype=int)
                assert np.array_equal(actual,expected),(total,start,block,int(absolute))


def test_range_geometry_rejects_wrong_KV_window_before_allocation():
    device=SimpleNamespace(type='cuda',index=0)
    class Tensor:
        dtype='BF16'
        def __init__(self,shape):self.shape,self.device=shape,device
        def stride(self,index=None):
            strides=(self.shape[1]*self.shape[2]*256,self.shape[2]*256,256,1)
            return strides if index is None else strides[index]
    torch=SimpleNamespace(bfloat16='BF16',cuda=SimpleNamespace(current_device=lambda:0))
    q=Tensor((1,32,468,256));k=Tensor((1,16,1492,256))
    worker.validate(torch,q,k,k,1024,start=31744,end=32212,total=32212,base=30720)
    with pytest.raises(AssertionError):worker.validate(torch,q,k,k,1024,start=31744,end=32212,total=32212,base=31744)
    with pytest.raises(AssertionError):worker.validate(torch,q,k,k,1024,start=31744,end=32768,total=32212,base=30720)
