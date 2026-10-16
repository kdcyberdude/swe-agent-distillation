"""Actual per-layer CUDA brackets; retain all witnesses and unchanged useful work."""
import importlib.util
from pathlib import Path
from types import FunctionType
p=Path(__file__).with_name('small_sft50_fine_observer.py')
s=importlib.util.spec_from_file_location('sft50_indexed_groups',p);base=importlib.util.module_from_spec(s);s.loader.exec_module(base)
fine=base.base.base.base
assert fine.GROUP==3 and fine.GROUPS==12 and fine.RECORDS_PER_UPDATE==38
fine.GROUP=1;fine.GROUPS=35;fine.RECORDS_PER_UPDATE=107
query=base.query
def capacity(function,before,after):
    code=function.__code__
    assert sum(type(v) is int and v==before for v in code.co_consts)==1
    constants=tuple(after if type(v) is int and v==before else v for v in code.co_consts)
    changed=code.replace(co_consts=constants)
    assert changed.replace(co_consts=code.co_consts)==code
    result=FunctionType(changed,function.__globals__,function.__name__,function.__defaults__,function.__closure__)
    result.__kwdefaults__=function.__kwdefaults__
    return result
query.frozen.Observer.__init__=capacity(query.frozen.Observer.__init__,8192,32768)
query.core.CompletionObserver.__init__=capacity(query.core.CompletionObserver.__init__,16384,65536)
query.POLICY={**query.POLICY,'record_cap':32768,'maximum_events':65536,
              'useful_work_groups':'One actual original layer per bracket; no interpolation or boundary-work credit without containment'}
Observer=base.Observer
