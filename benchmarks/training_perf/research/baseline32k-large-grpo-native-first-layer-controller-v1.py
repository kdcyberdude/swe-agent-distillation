"""Actual six-card native observer route; original ownership guards unchanged."""
from pathlib import Path
from types import FunctionType
origin=__import__('baseline32k-large-grpo-native-body-replay-controller-v5')
globals().update({name:value for name,value in vars(origin).items() if not name.startswith('__')})
prior=origin
runtime=__import__('baseline32k-large-grpo-native-first-layer-runtime-v1')
ENTRY=Path(__file__).resolve()
for name in ('validate','source_admission','leases','environment','cleanup_rpc','execute','main'):
    function=getattr(prior,name)
    globals()[name]=FunctionType(function.__code__,globals(),name,function.__defaults__)
if __name__=='__main__':main()
