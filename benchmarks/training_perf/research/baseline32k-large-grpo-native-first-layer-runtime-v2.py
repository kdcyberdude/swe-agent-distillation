"""Auxiliary outputs are configured before native compile; calibration still required."""
import ast
import inspect
from pathlib import Path
from types import FunctionType
origin=__import__('baseline32k-large-grpo-native-first-layer-runtime-v1')
globals().update({name:value for name,value in vars(origin).items() if not name.startswith('__')})
prior=__import__('baseline32k-large-grpo-native-first-layer-runtime-v1')
FIXTURE=HERE/'baseline32k-large-grpo-native-first-layer-input-v2.json'
PREP=HERE/'baseline32k-large-grpo-native-first-layer-PREP-v2.json'
AP=HERE/'baseline32k-large-grpo-native-first-layer-admitted-v2.json'
EARLY_WORKER=HERE/'baseline32k-large-grpo-native-first-layer-early-worker-v2.py'

def engine_options():
    return dict(prior.engine_options(),worker_cls='baseline32k-large-grpo-native-first-layer-early-worker-v2.NativeFirstLayerWorker')

def operation():
    return dict(prior.operation(),kind='large_QAT_native_embedding_layer0_precompile_correspondence_v2',
        native_engine_options=engine_options(),auxiliary_outputs_set_before_profile_compile=True,
        private_auxiliary_vllm_and_inductor_cache=True)

for name in ('check_fixture','body_install','body_uninstall','original_run','host_run','uninstall','run_native'):
    function=getattr(prior,name)
    globals()[name]=FunctionType(function.__code__,globals(),name,function.__defaults__)
terminal=prior.terminal
before='require(not original_layers and original_flag is False and runner.speculative_config is None'
after='require(tuple(original_layers) == (0,1) and original_flag is True and runner.speculative_config is None'
original_install_source=inspect.getsource(prior.install)
require(original_install_source.count(before)==1,'One original initial auxiliary-state assertion')
install_source=original_install_source.replace(before,after,1)
require(install_source.replace(after,before,1)==original_install_source,'Only initial auxiliary state differs; observation/body/cleanup unchanged')
exec(compile(ast.parse(install_source),str(EARLY_WORKER)+':already_precompiled_auxiliary_outputs','exec'),globals())
