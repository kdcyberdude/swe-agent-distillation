"""Observe original full-row learner layer0 K/V before the unchanged backend."""
from contextlib import contextmanager
import hashlib
from pathlib import Path
from types import FunctionType
prior=__import__('baseline32k-large-grpo-cycle-cost-screen-worker-v11')
globals().update({name:value for name,value in vars(prior).items() if not name.startswith('__')})
prior=__import__('baseline32k-large-grpo-cycle-cost-screen-worker-v11')
ENTRY=Path(__file__).resolve()
PREP=HERE/'baseline32k-large-grpo-cycle-cost-screen-PREP-v12.json'
AP=HERE/'baseline32k-large-grpo-cycle-cost-screen-admitted-v12.json'
NATIVE_KV=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-large-grpo-native-layer0-KV-correspondence-v1'
def operation():
    return dict(prior.operation(),recipe='large_grpo_original_first_wave_passive_learner_layer0_KV_q_diagnostic',
        passive_learner_KV_layer_index=0,passive_learner_KV_prediction_position=1609,
        native_KV_calibration_required_before_dispatch=True,
        original_full1646_attention_backend_delegated_once=True,
        native_cached394_vs_learner_full1646_projection_shape_distinction=True)
validate_plan=FunctionType(prior.validate_plan.__code__,dict(prior.validate_plan.__globals__,operation=operation),prior.validate_plan.__name__)
capacity_namespace=dict(prior.capacity_namespace,ENTRY=ENTRY,PREP=PREP,AP=AP,validate_plan=validate_plan)
for name,value in prior.capacity_namespace.items():
    if isinstance(value,FunctionType) and value.__globals__ is prior.capacity_namespace:
        function=FunctionType(value.__code__,capacity_namespace,value.__name__,value.__defaults__,value.__closure__)
        function.__kwdefaults__=value.__kwdefaults__;capacity_namespace[name]=function
capacity_namespace['validate_plan']=validate_plan
capacity=prior.SimpleNamespace(**capacity_namespace)
admission,queue_sources,rank_leases=capacity.admission,capacity.queue_sources,capacity.rank_leases
@contextmanager
def KV_observer(torch,interfaces,backend_name,segment,rank,output):
    if rank!=1:
        yield
        return
    require(not torch.is_grad_enabled() and len(segment.input_ids)==1646,'Original full1646 no-grad row only')
    original=interfaces.get_interface(backend_name,None);calls=[];witness={}
    previous_local=interfaces._local_mapping.get(backend_name)
    had_local=backend_name in interfaces._local_mapping
    require(callable(original),'Actual original registered learner attention backend')
    def observed(module,query,key,value,*args,**kwargs):
        if module.layer_idx==0:
            require(not torch.is_grad_enabled() and key.dtype==value.dtype==torch.bfloat16
                and tuple(key.shape)==tuple(value.shape)==(1,16,1646,256),
                'Original layer0 full-row BF16 postnorm/RoPE K and postnorm V')
            selected=torch.cat((key[0,:,1609,:],value[0,:,1609,:]),dim=-1)
            raw=tensor_bytes(torch,selected)
            require(len(raw)==16384 and not calls,'One original layer0 backend call; one16KiB token witness')
            witness.update(selected_shape=[16,512],BF16_KV_hex=raw.hex(),BF16_KV_sha256=hashlib.sha256(raw).hexdigest(),
                actual_key_shape=list(key.shape),actual_value_shape=list(value.shape),
                actual_key_dtype=str(key.dtype),actual_value_dtype=str(value.dtype),
                actual_key_stride=list(key.stride()),actual_value_stride=list(value.stride()))
            calls.append(module.layer_idx)
        return original(module,query,key,value,*args,**kwargs)
    interfaces[backend_name]=observed
    try:yield
    finally:
        if had_local:interfaces[backend_name]=previous_local
        else:del interfaces[backend_name]
        write(Path(output).with_name('rank1.learner-layer0-KV-witness.json'),dict(witness,
            checked_at_UTC=prior.parity_receipt.__globals__['datetime'].now(prior.parity_receipt.__globals__['timezone'].utc).isoformat(),
            rank=rank,original_full_input_tokens=1646,prediction_position=1609,action_position=1610,token_id=100,
            K_includes_original_k_norm_and_RoPE=True,V_includes_original_weightless_v_norm=True,
            actual_backend_name=backend_name,actual_original_backend_calls=len(calls),
            original_backend_binding_restored=interfaces.get_interface(backend_name,None) is original,
            observer_returns_original_backend_result=True,original_math_changed=False,
            native_KV_correspondence_checked=False,backward_steps=0,optimizer_steps=0,MFU=None))
@contextmanager
def boundary_observer(torch,policy,segment,rank,output):
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    backend_name=policy.text_model.config._attn_implementation
    require(backend_name=='gemma_tiled_efficient_training_v4','Actual original registered tiled attention')
    with prior.boundary_observer(torch,policy,segment,rank,output) as states:
        with KV_observer(torch,ALL_ATTENTION_FUNCTIONS,backend_name,segment,rank,output):yield states
scoped_parity=FunctionType(prior.scoped_parity.__code__,dict(prior.scoped_parity.__globals__,boundary_observer=boundary_observer),prior.scoped_parity.__name__)
screen=FunctionType(prior.screen.__code__,dict(prior.screen.__globals__,scoped_parity=scoped_parity),prior.screen.__name__)
namespace=dict(prior.namespace,ENTRY=ENTRY,PREP=PREP,AP=AP,capacity=capacity,admission=admission,
    queue_sources=queue_sources,rank_leases=rank_leases,screen=screen)
run=FunctionType(prior.run.__code__,namespace,prior.run.__name__)
main=FunctionType(prior.main.__code__,dict(prior.main.__globals__,run=run,admission=admission),prior.main.__name__)
if __name__=='__main__':main()
