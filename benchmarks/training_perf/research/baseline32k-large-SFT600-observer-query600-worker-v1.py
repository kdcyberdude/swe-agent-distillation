"""Held original warmup+native>=600 SFT loop with fail-open query envelopes."""
from pathlib import Path
from types import FunctionType,SimpleNamespace
held=__import__('baseline32k-large-SFT600-observer-full600-worker-v1')
binding=__import__('baseline32k-large-SFT600-observer-query600-binding-v1')
capacity,native,observer,HERE,ROOT=held.capacity,held.native,held.observer,held.HERE,held.ROOT
ENTRY=Path(__file__).resolve();PREP=HERE/'baseline32k-large-SFT600-observer-query600-PREP-v1.json'
AP=HERE/'baseline32k-large-SFT600-observer-query600-admitted-v1.json'
STAGE='full600'
OBSERVER=dict(held.OBSERVER,event_cap=binding.POLICY['event_cap'],record_cap=binding.POLICY['record_cap'],
    event_completion_method='actual_NOT_READY_before_SUCCESS_after',query_policy=binding.POLICY,
    actual_operation_probe_only_earned=True,loaded_all6_qualification=False)
require,read,write,sha=native.require,native.read,native.write,native.sha


def validate_plan(prep,plan):
    require(prep['observer']==plan['observer']==OBSERVER and plan['operation']['optimizer_steps'] is None
        and plan['operation']['minimum_training_seconds']==600
        and plan['cost']['worker_seconds']==1240 and plan['cost']['controller_seconds']==1280
        and prep['timeout_seconds']==plan['timeout_seconds']==1300,'Exact held1240/1280/1300 original native600 stage')
    return native.validate_plan(prep,plan)


class Bridge(held.Bridge):
    ingress=FunctionType(capacity.Bridge.ingress.__code__,dict(capacity.Bridge.ingress.__globals__,
        observer=SimpleNamespace(**dict(vars(observer),Observer=binding.Observer)),OBSERVER=OBSERVER),
        'ingress',capacity.Bridge.ingress.__defaults__)


namespace=dict(vars(native),ENTRY=ENTRY,PREP=PREP,AP=AP,validate_plan=validate_plan)
for name in ('admission','queue_sources','rank_leases'):
    fn=getattr(native,name);namespace[name]=FunctionType(fn.__code__,namespace,name,fn.__defaults__,fn.__closure__)
admission,queue_sources,rank_leases=(namespace[name] for name in ('admission','queue_sources','rank_leases'))
original_run=FunctionType(native.run.__code__,namespace,'run',native.run.__defaults__,native.run.__closure__)


def run(plan,output):
    bridge=Bridge(plan,output,int(held.os.environ['LOCAL_RANK']))
    return capacity.bind_run(original_run,bridge,stage=STAGE)(plan,output)


namespace['run']=run
main=FunctionType(native.main.__code__,namespace,'main',native.main.__defaults__,native.main.__closure__)
if __name__=='__main__':main()
