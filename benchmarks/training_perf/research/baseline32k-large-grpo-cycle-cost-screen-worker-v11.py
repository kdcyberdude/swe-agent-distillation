"""Passive original learner embedding/layer0 witnesses; original Q gate is unchanged."""
from contextlib import contextmanager
import hashlib
import math
from pathlib import Path
from types import FunctionType,SimpleNamespace
prior=__import__('baseline32k-large-grpo-cycle-cost-screen-worker-v10')
HERE,ROOT=prior.HERE,prior.ROOT
ENTRY=Path(__file__).resolve()
PREP=HERE/'baseline32k-large-grpo-cycle-cost-screen-PREP-v11.json'
AP=HERE/'baseline32k-large-grpo-cycle-cost-screen-admitted-v11.json'
CONTROL=prior.CONTROL
HEAD_CONTROL=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-large-grpo-original-first-wave-common-hidden-head-q-diagnostic-v10'
NATIVE_INPUT=HERE/'baseline32k-large-grpo-native-first-layer-input-v3.json'
def operation():
    value=prior.prior.operation();value.pop('norm_ablation')
    value.update(recipe='large_grpo_original_first_wave_passive_embedding_layer0_q_diagnostic',
        original_control6_backbone_and_C_norms=True,passive_learner_boundaries=[0,1],
        original_selected_head_chunk_size=128,control_q_repeatability_max_abs=1e-4,
        original_rank1_input_tokens=1646,native_rank1_prefix_tokens=1610,
        rank1_prediction_position=1609,observer_output_hash_is_diagnostic_not_quality=True,
        numerical_qualification=False)
    return value
validate_plan=FunctionType(prior.validate_plan.__code__,dict(prior.validate_plan.__globals__,operation=operation),prior.validate_plan.__name__)
capacity_namespace=dict(prior.capacity_namespace,ENTRY=ENTRY,PREP=PREP,AP=AP,validate_plan=validate_plan)
for name,value in prior.capacity_namespace.items():
    if isinstance(value,FunctionType) and value.__globals__ is prior.capacity_namespace:
        function=FunctionType(value.__code__,capacity_namespace,value.__name__,value.__defaults__,value.__closure__)
        function.__kwdefaults__=value.__kwdefaults__;capacity_namespace[name]=function
capacity_namespace['validate_plan']=validate_plan
capacity=SimpleNamespace(**capacity_namespace)
admission,queue_sources,rank_leases=capacity.admission,capacity.queue_sources,capacity.rank_leases
require,read,sha=capacity.require,capacity.read,capacity.sha
load=prior.load
canonical_first=prior.canonical_first
tensor_bytes=prior.tensor_bytes

def write(path,value):
    leaf=Path(path).name
    if leaf.endswith('.parity.json'):
        rank=int(leaf.split('.',1)[0].removeprefix('rank'));reference=read(CONTROL/'worker'/leaf)
        require(value['positions']==reference['positions'] and value['behavior_logprobs']==reference['behavior_logprobs'],
            'Same original six first-wave actions and immutable behavior q')
        value=dict(value,original_control6={'path':str(CONTROL/'worker'/leaf),'sha256':sha(CONTROL/'worker'/leaf)},
            passive_boundary_observer=True,backward_steps=0,gradient_AVG_executed=False,
            full_learner_numerical_qualified=False)
    if leaf.endswith(('.screen.json','.result.json')) or leaf=='summary.json':
        value=dict(value,scope='Original first-wave Q-only passive learner boundaries; no native body attribution before both controls reproduce.',
            learner_stage_completed=False,backward_steps=0,gradient_AVG_executed=False,optimizer_steps=0,complete_cycles=0,MFU=None)
    capacity.write(path,value)

@contextmanager
def boundary_observer(torch,policy,segment,rank,output):
    require(not torch.is_grad_enabled(),'Passive witness only in original no-grad audit')
    control=read(CONTROL/f'worker/rank{rank}.parity.json')
    head=read(HEAD_CONTROL/f'worker/rank{rank}.head.json')['prespecified_worst_action']
    index=head['index'];position=head['prediction_position'];states={};calls=[]
    require(control['positions'][index]-1==position and segment.input_ids[position+1]==head['token_id'],
        'Same earned original action/prediction correspondence')
    if rank==1:
        fixture=read(NATIVE_INPUT)
        require(len(segment.input_ids)==1646 and position==1609 and head['token_id']==100
            and list(segment.input_ids[:1610])==fixture['prompt_token_ids'],
            'Full original1646 learner row retained; exact same1610 native prefix')
    def capture(boundary):
        def hook(module,inputs,value):
            require(not torch.is_grad_enabled() and value.dtype==torch.bfloat16
                and tuple(value.shape)==(1,len(segment.input_ids),5376),'Original full-row BF16 no-grad boundary')
            row=value[:,position,:];raw=tensor_bytes(torch,row)
            states[boundary]=dict(boundary=boundary,shape=[1,5376],BF16_hex=raw.hex(),sha256=hashlib.sha256(raw).hexdigest())
            calls.append(boundary)
            return None
        return hook
    handles=[]
    try:
        handles.append(policy.text_model.embed_tokens.register_forward_hook(capture(0)))
        handles.append(policy.text_model.layers[0].register_forward_hook(capture(1)))
        yield states
    finally:
        for handle in handles:handle.remove()
        write(Path(output).with_name(f'rank{rank}.learner-first-layer-witness.json'),dict(rank=rank,
            checked_at_UTC=prior.parity_receipt.__globals__['datetime'].now(prior.parity_receipt.__globals__['timezone'].utc).isoformat(),
            original_full_input_tokens=len(segment.input_ids),action_position=position+1,prediction_position=position,
            token_id=head['token_id'],boundaries=[states[k] for k in sorted(states)],observer_calls=calls,
            all_hooks_removed=True,original_math_changed=False,backward_steps=0,optimizer_steps=0,MFU=None))

def selected_with_observation(namespace,hidden,head,ids,positions,*,chunk_size,softcap,evidence_output,states):
    torch=namespace['torch'];native=namespace['old'].resum.selected_logprobs
    require(not torch.is_grad_enabled() and chunk_size==128 and softcap==30,'Original selected-head math and no-grad state')
    scores=native(hidden,head,ids,positions,chunk_size=chunk_size,softcap=softcap).float()
    rank=int(Path(evidence_output).name.split('.',1)[0].removeprefix('rank'))
    control=read(CONTROL/f'worker/rank{rank}.parity.json')
    reference=read(HEAD_CONTROL/f'worker/rank{rank}.head.json')['prespecified_worst_action']
    actual=scores.cpu().tolist();raw=tensor_bytes(torch,hidden[reference['prediction_position']:reference['prediction_position']+1])
    q_delta=max(abs(a-b) for a,b in zip(actual,control['current_logprobs']))
    repeated=(len(actual)==len(control['current_logprobs']) and math.isfinite(q_delta) and q_delta<=1e-4)
    hidden_sha=hashlib.sha256(raw).hexdigest()
    calibrated=repeated and hidden_sha==reference['BF16_hidden_sha256'] and sorted(states)==[0,1]
    write(Path(evidence_output).with_name(f'rank{rank}.learner-first-layer-calibration.json'),dict(rank=rank,
        original_control6_q_max_abs_error=q_delta,original_control6_q_reproduced=repeated,
        original_HEAD10_final_hidden_sha256=reference['BF16_hidden_sha256'],observed_final_hidden_sha256=hidden_sha,
        final_hidden_matches_original=hidden_sha==reference['BF16_hidden_sha256'],
        observer_boundaries_present=sorted(states)==[0,1],learner_observer_calibrated=calibrated,
        BF16_final_hidden_hex=raw.hex(),original_selected_head_M128=True,
        native_control_and_layer_attribution_checked=False,
        exact_hash_scope='Passive observer repeatability on retained input, not numerical/training quality qualification.',
        original_q_gate_unchanged=True,original_q_mean_limit=.02,original_q_max_limit=.10,
        no_new_rollouts=True,backward_steps=0,gradient_AVG_executed=False,optimizer_steps=0,complete_cycles=0,MFU=None))
    return scores
parity_receipt=FunctionType(prior.parity_receipt.__code__,dict(prior.parity_receipt.__globals__,write=write),prior.parity_receipt.__name__)
original_scoped=FunctionType(prior.original_scoped.__code__,dict(prior.original_scoped.__globals__,parity_receipt=parity_receipt),prior.original_scoped.__name__)
def scoped_parity(namespace,policy,segment,real,device,execution,evidence_output):
    require(real,'Actual original first wave contains six real rows')
    rank=int(Path(evidence_output).name.split('.',1)[0].removeprefix('rank'))
    torch=namespace['torch'];old=namespace['old']
    with torch.no_grad(),boundary_observer(torch,policy,segment,rank,evidence_output) as states:
        resum=dict(vars(old.resum))
        resum['selected_logprobs']=lambda *args,**kwargs:selected_with_observation(namespace,*args,**kwargs,
            evidence_output=evidence_output,states=states)
        private=dict(namespace,old=SimpleNamespace(**dict(vars(old),resum=SimpleNamespace(**resum))))
        return original_scoped(private,policy,segment,real,device,execution,evidence_output)
screen=FunctionType(prior.screen.__code__,dict(prior.screen.__globals__,scoped_parity=scoped_parity,write=write),prior.screen.__name__)
namespace=dict(prior.namespace,ENTRY=ENTRY,PREP=PREP,AP=AP,capacity=capacity,admission=admission,
    queue_sources=queue_sources,rank_leases=rank_leases,require=require,read=read,sha=sha,write=write,load=load,screen=screen)
run=FunctionType(prior.run.__code__,namespace,prior.run.__name__)
main=FunctionType(prior.main.__code__,dict(prior.main.__globals__,run=run,admission=admission,require=require),prior.main.__name__)
if __name__=='__main__':main()
