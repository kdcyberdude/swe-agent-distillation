"""Original full1646 learner/q gate, passive two-past-row stages only."""
from pathlib import Path
from types import FunctionType,SimpleNamespace
stage_prior=__import__('baseline32k-large-grpo-depth-window-learner-worker-v2')
globals().update({name:value for name,value in vars(stage_prior).items() if not name.startswith('__')})
observer=__import__('baseline32k-large-grpo-past-row-window20-observer-v1')
ENTRY=Path(__file__).resolve()
PREP=HERE/'baseline32k-large-grpo-past-row-window20-learner-PREP-v1.json'
AP=HERE/'baseline32k-large-grpo-past-row-window20-learner-admitted-v1.json'
def operation():
    return dict(stage_prior.operation(),past_stage_positions=[1430,1431],past_stage_layers=list(range(60)),
        past_stage_fields=['Q','KV_current','O'],past_stage_extra_tensor_bytes=6389760,
        original_full1646_token_identity_required=True,local20_past1431_attended_positions=[408,1432],
        local20_full_KV_extra_bytes=16777216)
validate_plan=FunctionType(stage_prior.validate_plan.__code__,dict(stage_prior.validate_plan.__globals__,operation=operation),stage_prior.validate_plan.__name__)
capacity_namespace=dict(stage_prior.capacity_namespace,ENTRY=ENTRY,PREP=PREP,AP=AP,validate_plan=validate_plan)
for name,value in stage_prior.capacity_namespace.items():
    if isinstance(value,FunctionType) and value.__globals__ is stage_prior.capacity_namespace:
        function=FunctionType(value.__code__,capacity_namespace,value.__name__,value.__defaults__,value.__closure__)
        function.__kwdefaults__=value.__kwdefaults__;capacity_namespace[name]=function
capacity_namespace['validate_plan']=validate_plan
capacity=SimpleNamespace(**capacity_namespace)
admission,queue_sources,rank_leases=capacity.admission,capacity.queue_sources,capacity.rank_leases
observed_parity=FunctionType(stage_prior.observed_parity.__code__,globals(),stage_prior.observed_parity.__name__)
# Original window finally publishes current-field repeatability before q rejection.
scoped_parity=FunctionType(stage_prior.scoped_parity.__code__,dict(stage_prior.scoped_parity.__globals__,observed_parity=observed_parity),stage_prior.scoped_parity.__name__)
screen=FunctionType(stage_prior.screen.__code__,dict(stage_prior.screen.__globals__,scoped_parity=scoped_parity),stage_prior.screen.__name__)
namespace=dict(stage_prior.namespace,ENTRY=ENTRY,PREP=PREP,AP=AP,capacity=capacity,
    admission=admission,queue_sources=queue_sources,rank_leases=rank_leases,screen=screen)
run=FunctionType(stage_prior.run.__code__,namespace,stage_prior.run.__name__)
main=FunctionType(stage_prior.main.__code__,dict(stage_prior.main.__globals__,run=run,admission=admission),stage_prior.main.__name__)
if __name__=='__main__':main()
