"""Same early native observation; append-only cache-budget admission paths."""
from pathlib import Path
from types import FunctionType
origin=__import__('baseline32k-large-grpo-native-first-layer-runtime-v2')
globals().update({name:value for name,value in vars(origin).items() if not name.startswith('__')})
prior=__import__('baseline32k-large-grpo-native-first-layer-runtime-v2')
FIXTURE=HERE/'baseline32k-large-grpo-native-first-layer-input-v3.json'
PREP=HERE/'baseline32k-large-grpo-native-first-layer-PREP-v3.json'
AP=HERE/'baseline32k-large-grpo-native-first-layer-admitted-v3.json'
def operation():
    return dict(prior.operation(),kind='large_QAT_native_embedding_layer0_precompile_correspondence_v3',
        fresh_cache_budget_bytes=3*2**30,preserved_disk_headroom_bytes=8*2**30,
        cache_budget_enforcement='Sampled 0.5-second metadata watchdog; overshoot is possible, not an aggregate filesystem quota.')
for name in ('check_fixture','body_install','body_uninstall','original_run','host_run','install','uninstall','run_native'):
    function=getattr(prior,name)
    globals()[name]=FunctionType(function.__code__,globals(),name,function.__defaults__)
