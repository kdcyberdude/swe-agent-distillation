"""Same native math/calibration, corrected observed global32-token cache pages."""
from types import FunctionType
depth_prior=__import__('baseline32k-large-grpo-depth-sweep-native-runtime-v1')
globals().update({name:value for name,value in vars(depth_prior).items() if not name.startswith('__')})
observer=__import__('baseline32k-large-grpo-depth-sweep-observer-v2')
FIXTURE=HERE/'baseline32k-large-grpo-depth-sweep-native-input-v2.json'
PREP=HERE/'baseline32k-large-grpo-depth-sweep-native-PREP-v2.json'
AP=HERE/'baseline32k-large-grpo-depth-sweep-native-admitted-v2.json'
original_operation=depth_prior.operation
def operation():
    return dict(original_operation(),actual_hybrid_cache_block_tokens=dict(local=16,global_attention=32),
        global_full_KV_logical_pages=51,global_cache_math_D512_physical_K512_V512=True,
        actual_cache_scale_shape_sharing_predicates_retained=True)
for name,value in vars(depth_prior).items():
    if isinstance(value,FunctionType) and value.__globals__ is vars(depth_prior) and name!='operation':
        function=FunctionType(value.__code__,globals(),value.__name__,value.__defaults__,value.__closure__)
        function.__kwdefaults__=value.__kwdefaults__;globals()[name]=function
