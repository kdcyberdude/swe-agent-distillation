"""Private auxiliary compile cache; original queue/source/lease guards unchanged."""
from pathlib import Path
from types import FunctionType
origin=__import__('baseline32k-large-grpo-native-first-layer-controller-v1')
globals().update({name:value for name,value in vars(origin).items() if not name.startswith('__')})
prior=__import__('baseline32k-large-grpo-native-first-layer-controller-v1')
runtime=__import__('baseline32k-large-grpo-native-first-layer-runtime-v2')
ENTRY=Path(__file__).resolve()
for name in ('validate','source_admission','leases','cleanup_rpc','execute','main'):
    function=getattr(prior,name)
    globals()[name]=FunctionType(function.__code__,globals(),name,function.__defaults__)
native_environment=FunctionType(prior.environment.__code__,globals(),'native_environment',prior.environment.__defaults__)
def environment(output):
    rpc,identity=native_environment(output)
    owned=Path(output)/'cache'
    os.environ['VLLM_CACHE_ROOT']=str(owned/'vllm')
    os.environ['TORCHINDUCTOR_CACHE_DIR']=str(owned/'inductor')
    return rpc,identity
if __name__=='__main__':main()
