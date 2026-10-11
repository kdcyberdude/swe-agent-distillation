"""Append-only warm-counterfactual route; native-v3 controller guards unchanged."""
from pathlib import Path
from types import FunctionType
prior = __import__('baseline32k-large-grpo-native-body-replay-controller-v3')
globals().update({name:value for name,value in vars(prior).items() if not name.startswith('__')})
runtime = __import__('baseline32k-large-grpo-native-body-replay-runtime-v4')
ENTRY = Path(__file__).resolve()
for name in ('validate','source_admission','leases','environment','cleanup_rpc','execute','main'):
    function = getattr(prior,name)
    globals()[name] = FunctionType(function.__code__,globals(),name,function.__defaults__)
if __name__ == '__main__':main()
