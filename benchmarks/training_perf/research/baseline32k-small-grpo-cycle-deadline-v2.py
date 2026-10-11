"""Default-off external collector deadline repair over immutable entry-v1.

Only Parent._collect's process lifetime changes120->360. Original diagnostic120,
acting requests/seeds/math, tools, rewards, learner and ownership remain intact.
"""
import hashlib
import importlib.util
from pathlib import Path
import sys
from types import FunctionType

ENTRY = Path(__file__).with_name('baseline32k-small-grpo-cycle-entry-v1.py')
ENTRY_SHA = '2e73cb461b913a0bcf8417d7f6aa227340ef91b9a56365dd4a38c1ad56c16978'


def load_entry():
    if hashlib.sha256(ENTRY.read_bytes()).hexdigest()!=ENTRY_SHA:
        raise ValueError('Immutable original entry changed')
    spec=importlib.util.spec_from_file_location('_baseline32k_deadline_original_entry',ENTRY)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def bind(runtime,packet):
    binding=packet['baseline_binding']
    if (type(binding.get('collector_process_timeout_seconds')) is not int
            or binding['collector_process_timeout_seconds']!=360
            or binding.get('original_diagnostic_episode_timeout_seconds')!=120
            or packet['episode_timeout_seconds']!=120
            or packet['rollout_budget']!={'max_steps':8,'max_output_tokens':512,
                'tool_timeout_seconds':30,'episode_timeout_seconds':120,
                'parent_timeout_seconds':3300,'time_cap_graded_episode_guaranteed':False,
                'synthetic_rewards_allowed':False}):
        raise ValueError('Explicit360 collector lifetime with unchanged diagnostic/request/tool limits required')
    original=runtime.Parent._collect
    code=original.__code__
    if (original.__name__!='_collect' or code.co_consts.count(120)!=1
            or code.co_varnames[:4]!=('self','index','identity','cycle_id')
            or 'wait' not in code.co_names):
        raise ValueError('Unique actual original collector wait seam required')
    replacement_code=code.replace(co_consts=tuple(360 if item==120 else item for item in code.co_consts))
    replacement=FunctionType(replacement_code,original.__globals__,original.__name__,
        original.__defaults__,original.__closure__)
    replacement.__kwdefaults__=original.__kwdefaults__
    runtime.Parent._collect=replacement
    return runtime


def main():
    if not any(flag in sys.argv[1:] for flag in ('--run','--collector','--phase')):
        print('{"default_off":true,"GPU_calls":0,"collector_process_timeout_seconds":360}')
        return
    entry=load_entry()
    original_prepared=entry.prepared
    entry.prepared=lambda packet:bind(original_prepared(packet),packet)
    entry.main()


if __name__=='__main__':
    main()
