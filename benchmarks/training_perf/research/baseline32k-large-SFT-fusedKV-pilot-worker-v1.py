"""Default-off original native capacity loop with only global KV contraction fused."""
import argparse
import os
from pathlib import Path
from types import FunctionType, SimpleNamespace

old = __import__('baseline32k-large-SFT600-observer-worker-v1')
candidate = __import__('baseline32k-large-attention-fused-op-candidate-v1')
HERE, ROOT = old.HERE, old.ROOT
ENTRY = Path(__file__).resolve()
PREFIX = 'baseline32k-large-SFT-fusedKV-pilot-'
PREP, AP = (HERE/(PREFIX+name+'-v1.json') for name in ('PREP','admitted'))
require, read, write, sha = old.require, old.read, old.write, old.sha
OBSERVER, STAGE = old.OBSERVER, old.STAGE
PILOT = dict(stage='original_reset_warmup_one_measured_Adam',global_KV='frozen64x64w8_BK32',
    local_attention='unchanged',forward_and_pointwise='unchanged',head_high_low_FP32_sum_order='unchanged',
    useful_arithmetic='original_native_requested_FW_and_VJP_estimate',
    reference='earned_native_capacity_Adam_step1_and_original_loss_gradient_norm',
    raw_gradient_oracle=False,broader_numerical_or_quality_qualified=False)


def validate_plan(prep, plan):
    require(prep['pilot'] == plan['pilot'] == PILOT, 'Frozen only-global-KV pilot contract')
    return old.validate_plan(prep,plan)


def expected(tokens):
    launches = 2*10*4*((tokens+255)//256)  # two passes, ten global layers, four G8 cohorts
    return dict(launches=launches,replaced_mm_calls=32*launches,replaced_group_adds=14*launches)


class Bridge(old.Bridge):
    core = None
    def provider(self):
        def create(torch, *, enabled=False):
            require(enabled is True and self.core is None, 'One admitted original attention binding')
            self.core = candidate.create(torch,enabled=True)
            return self.core
        return SimpleNamespace(LENGTHS=candidate.native().LENGTHS,create=create)


namespace = dict(vars(old.native), ENTRY=ENTRY, PREP=PREP, AP=AP,validate_plan=validate_plan)
for name in ('admission','queue_sources','rank_leases'):
    function = getattr(old.native,name)
    namespace[name] = FunctionType(function.__code__,namespace,name,function.__defaults__,function.__closure__)
admission, queue_sources, rank_leases = (namespace[name] for name in ('admission','queue_sources','rank_leases'))
native_run = FunctionType(old.native.run.__code__,namespace,'run',old.native.run.__defaults__,old.native.run.__closure__)


def bind_run(bridge):
    before = "        candidate = load(HERE / 'baseline32k-large-natural-attention-v1.py', 'attention32k_natural_long')\n"
    after = "        candidate = _pilot_provider()\n"
    def private(function, receiver, edits, *, globals_override=None):
        if function is native_run:
            edits = edits+[(before,after,1)]
            globals_override = dict(globals_override or {},_pilot_provider=bridge.provider)
        return old.observer.private(function,receiver,edits,globals_override=globals_override)
    facade = SimpleNamespace(**dict(vars(old.observer),private=private))
    binder = FunctionType(old.bind_run.__code__,dict(old.bind_run.__globals__,observer=facade),'bind_run')
    binder.__kwdefaults__ = old.bind_run.__kwdefaults__
    return binder(native_run,bridge)


def run(plan, output):
    rank = int(os.environ['LOCAL_RANK']); bridge = Bridge(plan,output,rank)
    bind_run(bridge)(plan,output)
    require(bridge.core is not None, 'Actual original native attention core created')
    value = dict(rank=rank,contract=PILOT,kv_fusion_ledger=dict(bridge.core.kv_fusion_ledger),
        remaining_native_ledger=dict(bridge.core.ledger),expected=expected(plan['operation']['actual_tokens'][rank]),
        native_useful_arithmetic_unchanged=True,numerical_qualified=False,training_quality_qualified=False)
    value['passed'] = value['kv_fusion_ledger'] == value['expected']
    write(Path(output)/f'rank{rank}.fusedKV-ledger.json',value)
    require(value['passed'],'Actual all-global native VJP fusion count; local fallback unchanged')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',action='store_true');parser.add_argument('--plan',type=Path);parser.add_argument('--output',type=Path)
    args = parser.parse_args()
    if args.run:run(admission(args.plan),args.output)
    else:print('{"default_off":true,"framework_imports":0,"GPU_calls":0,"AP_or_dispatch":false}')
