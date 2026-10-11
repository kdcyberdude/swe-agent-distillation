"""Host cache-receipt route; all earned controller/lease/environment guards unchanged."""
from pathlib import Path
from types import FunctionType
base = __import__('baseline32k-large-grpo-native-body-replay-controller-v4')
globals().update({name:value for name,value in vars(base).items() if not name.startswith('__')})
prior = base
runtime = __import__('baseline32k-large-grpo-native-body-replay-runtime-v5')
ENTRY = Path(__file__).resolve()
for name in ('validate','source_admission','leases','environment','cleanup_rpc','execute','main'):
    function = getattr(prior,name)
    globals()[name] = FunctionType(function.__code__,globals(),name,function.__defaults__)
if __name__ == '__main__':main()
