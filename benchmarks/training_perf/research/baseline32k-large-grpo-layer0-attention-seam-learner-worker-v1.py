"""Retain the original full1646 row Q/KV/O inside its proven v8 binding."""
from contextlib import contextmanager
from pathlib import Path
from types import FunctionType,SimpleNamespace
origin=__import__('baseline32k-large-grpo-cycle-cost-screen-worker-v13')
globals().update({name:value for name,value in vars(origin).items() if not name.startswith('__')})
prior=__import__('baseline32k-large-grpo-cycle-cost-screen-worker-v13')
observer=__import__('baseline32k-large-grpo-layer0-attention-seam-observer-v1')
ENTRY=Path(__file__).resolve()
PREP=HERE/'baseline32k-large-grpo-layer0-attention-seam-learner-PREP-v1.json'
AP=HERE/'baseline32k-large-grpo-layer0-attention-seam-learner-admitted-v1.json'
def operation():
    return dict(prior.operation(),recipe='large_grpo_original_first_wave_passive_Q_KV_O_seam',
        passive_learner_attention_seam=True,mathematical_head_dim=256,attended_key_positions=[586,1610],
        copied_padding_or_masked_future_values=0,original_math_changed=False,
        output_layout='B,T,H,D',native_paired_capture_required_before_dispatch=True)
budget={300:90,280:80,240:70}
require(all(prior.validate_plan.__code__.co_consts.count(value)==1 for value in budget),'Exact existing Q-only budget constants')
code=prior.validate_plan.__code__.replace(co_consts=tuple(budget.get(value,value) if type(value) is int else value for value in prior.validate_plan.__code__.co_consts))
validate_plan=FunctionType(code,dict(prior.validate_plan.__globals__,operation=operation),prior.validate_plan.__name__)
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
        with execution(target):
            from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
            name=target.text_model.config._attn_implementation
            require(name=='gemma_tiled_efficient_training_v8','Actual resident v8 interface after original entry')
            with observer.learner_binding(torch,ALL_ATTENTION_FUNCTIONS,name,segment,rank,Path(evidence_output).parent):yield
    # Proven13 installs its sampler-boundary KV observer inside our context;
    # both observers restore before original resident attention_binding exits.
    return prior.scoped_parity(namespace,policy,segment,real,device,observed_execution,evidence_output)
screen=FunctionType(prior.screen.__code__,dict(prior.screen.__globals__,scoped_parity=scoped_parity),prior.screen.__name__)
namespace=dict(prior.namespace,ENTRY=ENTRY,PREP=PREP,AP=AP,capacity=capacity,admission=admission,
    queue_sources=queue_sources,rank_leases=rank_leases,screen=screen)
run=FunctionType(prior.run.__code__,namespace,prior.run.__name__)
main=FunctionType(prior.main.__code__,dict(prior.main.__globals__,run=run,admission=admission),prior.main.__name__)
if __name__=='__main__':main()
