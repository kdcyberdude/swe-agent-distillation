"""Observe the actual resident v8 registry binding after its execution entry."""
from contextlib import contextmanager
from pathlib import Path
from types import FunctionType
origin=__import__('baseline32k-large-grpo-cycle-cost-screen-worker-v12')
globals().update({name:value for name,value in vars(origin).items() if not name.startswith('__')})
prior=__import__('baseline32k-large-grpo-cycle-cost-screen-worker-v12')
ENTRY=Path(__file__).resolve()
PREP=HERE/'baseline32k-large-grpo-cycle-cost-screen-PREP-v13.json'
AP=HERE/'baseline32k-large-grpo-cycle-cost-screen-admitted-v13.json'
def operation():
    return dict(prior.operation(),original_backend_registered_NAME='gemma_tiled_efficient_training_v8',
        observer_binding_order='inside_original_resident_execution_after_attention_binding',
        pre_execution_registry_backend_not_used=True)
validate_plan=FunctionType(prior.validate_plan.__code__,dict(prior.validate_plan.__globals__,operation=operation),prior.validate_plan.__name__)
capacity_namespace=dict(prior.capacity_namespace,ENTRY=ENTRY,PREP=PREP,AP=AP,validate_plan=validate_plan)
for name,value in prior.capacity_namespace.items():
    if isinstance(value,FunctionType) and value.__globals__ is prior.capacity_namespace:
        function=FunctionType(value.__code__,capacity_namespace,value.__name__,value.__defaults__,value.__closure__)
        function.__kwdefaults__=value.__kwdefaults__;capacity_namespace[name]=function
capacity_namespace['validate_plan']=validate_plan
capacity=SimpleNamespace(**capacity_namespace)
admission,queue_sources,rank_leases=capacity.admission,capacity.queue_sources,capacity.rank_leases
def scoped_parity(namespace,policy,segment,real,device,execution,evidence_output):
    torch=namespace['torch'];rank=int(Path(evidence_output).name.split('.',1)[0].removeprefix('rank'))
    @contextmanager
    def observed_execution(target):
        # Original resident entry registers its real backend before the observer
        # acquires it. Cleanup restores that binding before resident exit checks.
        with execution(target):
            from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
            name=target.text_model.config._attn_implementation
            require(name=='gemma_tiled_efficient_training_v8','Actual factory9/v25 registered attention8 name')
            with prior.KV_observer(torch,ALL_ATTENTION_FUNCTIONS,name,segment,rank,evidence_output):yield
    return prior.prior.scoped_parity(namespace,policy,segment,real,device,observed_execution,evidence_output)
screen=FunctionType(prior.screen.__code__,dict(prior.screen.__globals__,scoped_parity=scoped_parity),prior.screen.__name__)
namespace=dict(prior.namespace,ENTRY=ENTRY,PREP=PREP,AP=AP,capacity=capacity,admission=admission,
    queue_sources=queue_sources,rank_leases=rank_leases,screen=screen)
run=FunctionType(prior.run.__code__,namespace,prior.run.__name__)
main=FunctionType(prior.main.__code__,dict(prior.main.__globals__,run=run,admission=admission),prior.main.__name__)
if __name__=='__main__':main()
