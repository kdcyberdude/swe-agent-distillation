import importlib.util,types
from pathlib import Path
H=Path(__file__).with_name('research')
def load(path,name):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
class FakeFunction:pass
class FakeTorch:
 def __init__(self,cap):
  self.ops_registered={};self.cuda=types.SimpleNamespace(get_device_capability=lambda:cap)
  self.autograd=types.SimpleNamespace(Function=FakeFunction,function=types.SimpleNamespace(once_differentiable=lambda fn:fn))
  self.library=types.SimpleNamespace(custom_op=self.register)
 def register(self,name,fn,**kwargs):self.ops_registered[name]=fn;return fn

def semantics(code):
 return (code.co_code.hex(),tuple(semantics(c) if isinstance(c,types.CodeType) else c for c in code.co_consts),code.co_names,code.co_varnames,code.co_freevars,code.co_cellvars,code.co_argcount,code.co_kwonlyargcount,code.co_flags)
import pytest

@pytest.mark.parametrize('cap,tile',[((8,9),8),((12,0),16)])
def test_actual_provider_matches_numerically_qualified_forward_and_vjp(cap,tile):
    actual=FakeTorch(cap);qualified=FakeTorch(cap)
    actual_fn=load(H/'small_sft50_cached_scheduled_attention.py','actual_'+str(tile)).create(actual,enabled=True)
    qualified_fn=load(H/'small_sft50_schedule_attention.py','qualified_'+str(tile)).create(qualified,enabled=True,tile=tile)
    a=actual.ops_registered['small_sft::global_bmm_backward'].__globals__['_vjp']
    b=qualified.ops_registered['small_sft::global_bmm_backward'].__globals__['_vjp']
    assert semantics(a.__code__)==semantics(b.__code__)
    cells=lambda f:dict(zip(f.__code__.co_freevars,[c.cell_contents for c in f.__closure__ or []]))
    assert cells(a)['group_heads']==cells(b)['group_heads']==(2 if cap[0]==8 else 1)
    primal=actual.ops_registered['small_sft::global_stream_forward']
    actual_forward=cells(primal)['stream'].forward
    qualified_forward=cells(qualified_fn)['Global'].forward.__globals__['_stream_forward']
    assert semantics(actual_forward.__code__)==semantics(qualified_forward.__code__)
    assert actual_forward.__globals__['SOURCE']==qualified_forward.__globals__['SOURCE']
