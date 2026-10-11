"""Default-off event-only retry: original event bodies, measured context allowance."""
import importlib.util
import inspect
from pathlib import Path
from types import FunctionType

HERE=Path(__file__).resolve().parent
PREFIX='baseline32k-SFT600-cupti-event-'
spec=importlib.util.spec_from_file_location('frozen_event_worker1',HERE/(PREFIX+'probe-worker-v1.py'))
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
native,require,read,write,sha=old.native,old.require,old.read,old.write,old.sha
ROOT,HELPER,OPERATION=old.ROOT,old.HELPER,old.OPERATION
PREP=HERE/(PREFIX+'PREP-v2.json');AP=HERE/(PREFIX+'admitted-v2.json')
ENTRY=Path(__file__).resolve()
COST=dict(old.COST,incremental_GPU_memory_MiB={str(i):1024 for i in range(6)})
validate_result,library_gate=old.validate_result,old.library_gate


def private(original,replacements,overrides):
    source=inspect.getsource(original)
    edited=source
    for before,after in replacements:
        require(edited.count(before)==1,'Exact private source seam: '+before[:80])
        edited=edited.replace(before,after,1)
    inverse=edited
    for before,after in reversed(replacements):
        require(inverse.count(after)==1,'Unique private inverse seam')
        inverse=inverse.replace(after,before,1)
    require(inverse==source,'Byte-exact source inverse outside declared retry edits')
    namespace=dict(original.__globals__,**overrides)
    exec(compile(edited,str(ENTRY)+':private','exec'),namespace)
    result=namespace[original.__name__]
    result.source_inverse_verified=True
    return result


scope=dict(vars(old),PREP=PREP,AP=AP,ENTRY=ENTRY,COST=COST,__file__=__file__,__doc__=__doc__)
for name in ('validate_plan','admission','queue_sources','run','main'):
    function=FunctionType(getattr(old,name).__code__,scope,name,
        getattr(old,name).__defaults__,getattr(old,name).__closure__)
    scope[name]=function;globals()[name]=function


if __name__=='__main__':main()
