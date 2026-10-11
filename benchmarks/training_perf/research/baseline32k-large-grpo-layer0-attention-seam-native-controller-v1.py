"""Original native leases/cleanup with a90-second passive seam budget."""
from pathlib import Path
from types import FunctionType
origin=__import__('baseline32k-large-grpo-native-KV-controller-v1')
globals().update({name:value for name,value in vars(origin).items() if not name.startswith('__')})
prior=__import__('baseline32k-large-grpo-native-KV-controller-v1')
runtime=__import__('baseline32k-large-grpo-layer0-attention-seam-native-runtime-v1')
ENTRY=Path(__file__).resolve()
for name in ('validate','source_admission','leases','environment','cleanup_rpc','execute','main'):
    function=getattr(prior,name);code=function.__code__
    if name in ('validate','leases'):
        runtime.require(code.co_consts.count(300)==1,'One actual original native queue budget in '+name)
        code=code.replace(co_consts=tuple(90 if type(value) is int and value==300 else value for value in code.co_consts))
    globals()[name]=FunctionType(code,globals(),name,function.__defaults__)
if __name__=='__main__':main()
