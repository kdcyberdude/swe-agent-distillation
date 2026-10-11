"""Exact earned90-second native ownership/cleanup; depth runtime route only."""
from pathlib import Path
from types import FunctionType
origin=__import__('baseline32k-large-grpo-layer0-attention-seam-native-controller-v1')
globals().update({name:value for name,value in vars(origin).items() if not name.startswith('__')})
prior=__import__('baseline32k-large-grpo-layer0-attention-seam-native-controller-v1')
runtime=__import__('baseline32k-large-grpo-depth-sweep-native-runtime-v1')
ENTRY=Path(__file__).resolve()
for name in ('validate','source_admission','leases','environment','cleanup_rpc','execute','main'):
    function=getattr(prior,name);globals()[name]=FunctionType(function.__code__,globals(),name,function.__defaults__)
if __name__=='__main__':main()
