"""Q-only head row-shape diagnostic on common original learner hidden states."""
import hashlib
from pathlib import Path
from types import FunctionType,SimpleNamespace
prior=__import__('baseline32k-large-grpo-cycle-cost-screen-worker-v9')
HERE,ROOT=prior.HERE,prior.ROOT
ENTRY=Path(__file__).resolve()
PREP=HERE/'baseline32k-large-grpo-cycle-cost-screen-PREP-v10.json'
AP=HERE/'baseline32k-large-grpo-cycle-cost-screen-admitted-v10.json'
CONTROL=prior.CONTROL

def operation():
    value=prior.operation();value.pop('norm_ablation')
    value.update(recipe='large_grpo_original_first_wave_common_hidden_head_q_diagnostic',
        original_control6_backbone_and_C_norms=True,head_rows_control=128,
        head_rows_diagnostic=1,FP32_reference_vocabulary_tile=4096,
        reference_actions='one_prespecified_control6_worst_action_per_rank',
        FP64_used=False,full_FP32_head_copy=False,
        diagnostic_logit_relative_L2_limit=.01,diagnostic_logit_max_BF16_ULP_limit=4.,
        diagnostic_q_mean_limit=.02,diagnostic_q_max_limit=.10)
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
# Original cost6 body, including original C normalization; no norm ablation.
load=prior.prior.load
canonical_first=prior.canonical_first

def write(path,value):
    leaf=Path(path).name
    if leaf.endswith('.parity.json'):
        rank=int(leaf.split('.',1)[0].removeprefix('rank'));reference=read(CONTROL/'worker'/leaf)
        require(value['positions']==reference['positions'] and value['behavior_logprobs']==reference['behavior_logprobs'],'Same original first-wave actions/q')
        value=dict(value,original_control6_parity={'path':str(CONTROL/'worker'/leaf),'sha256':sha(CONTROL/'worker'/leaf)},
            original_control6_backbone_and_C_norms=True,backward_steps=0,gradient_AVG_executed=False,
            head_diagnostic={'path':str(Path(path).with_name(f'rank{rank}.head.json'))},full_learner_numerical_qualified=False)
    if leaf.endswith(('.screen.json','.result.json')):
        value=dict(value,scope='Common learner-hidden head diagnostic only; original control6 body and q gate retained. No actor-hidden/body, derivative, learner, cycle or MFU qualification.',
            backward_steps=0,gradient_AVG_executed=False,optimizer_steps=0,complete_cycles=0)
    if leaf=='summary.json':
        value=dict(value,learner_stage_completed=False,q_diagnostic_completed=value['passed'],
            learner_optimizer_steps=0,backward_steps=0,gradient_AVG_executed=False,
            physical_bandwidth_scope='All six reserved cards during no-grad head diagnostic; passive observer gaps remain unknown.',
            board_scope='Actual whole no-grad diagnostic wall time, not a complete GRPO cycle.')
    capacity.write(path,value)

def FP32_reference(torch,state,weight,softcap,tile):
    # One row, only bounded vocabulary tiles become FP32. No full head copy.
    logits=torch.cat([torch.mm(state.float(),weight[start:start+tile].float().transpose(0,1))
        for start in range(0,weight.shape[0],tile)],dim=1)
    rounded=logits.to(torch.bfloat16)
    native_softcap=torch.tanh(rounded/softcap)*softcap
    smooth_softcap=torch.tanh(logits/softcap)*softcap
    return logits,native_softcap,torch.log_softmax(native_softcap.float(),dim=-1),torch.log_softmax(smooth_softcap,dim=-1)

def distribution(values):
    ordered=sorted(abs(x) for x in values)
    return dict(count=len(values),mean_abs=sum(ordered)/len(ordered),max_abs=ordered[-1],
        median_abs=ordered[len(ordered)//2],P90_abs=ordered[min(len(ordered)-1,int(.9*len(ordered)))],
        above_02=sum(x>.02 for x in ordered),above_10=sum(x>.10 for x in ordered))

def tensor_bytes(torch,value):
    return bytes(value.detach().contiguous().view(torch.uint8).cpu().reshape(-1).tolist())

def selected_with_diagnostics(namespace,hidden,head,ids,positions,*,chunk_size,softcap,evidence_output):
    torch=namespace['torch'];native=namespace['old'].resum.selected_logprobs
    require(not torch.is_grad_enabled() and chunk_size==128 and softcap==30,'Original no-grad BF16softcap30 selected head')
    require(hidden.dtype==head.weight.dtype==torch.bfloat16 and hidden.shape[1]==5376
        and tuple(head.weight.shape)==(262144,5376) and not hasattr(head.weight,'to_local')
        and head.weight.device==hidden.device,'Actual original replicated tied BF16 head geometry')
    require(not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
        and not torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,'Original strict reduction flags retained')
    before=head.weight._version
    baseline=native(hidden,head,ids,positions,chunk_size=chunk_size,softcap=softcap).float()
    one=native(hidden,head,ids,positions,chunk_size=1,softcap=softcap).float()
    rank=int(Path(evidence_output).name.split('.',1)[0].removeprefix('rank'))
    control_path=CONTROL/f'worker/rank{rank}.parity.json';control=read(control_path)
    original_positions=positions.cpu().tolist()
    require(original_positions==control['positions'],'Prescribed control6 positions unchanged')
    worst=max(range(len(original_positions)),key=lambda i:abs(control['current_logprobs'][i]-control['behavior_logprobs'][i]))
    selected=hidden.index_select(0,positions-1);state=selected[worst:worst+1]
    label=int(ids[int(original_positions[worst])].item())
    start=(worst//chunk_size)*chunk_size;block=selected[start:start+chunk_size]
    block_logits=head(block)[worst-start:worst-start+1];single_logits=head(state)
    reference,reference_softcap,reference_native_q,reference_smooth_q=FP32_reference(torch,state,head.weight,softcap,4096)
    delta_logits=single_logits.float()-reference.to(torch.bfloat16).float()
    scale=reference.abs().clamp_min(2.**-126)
    spacing=torch.pow(2.,torch.floor(torch.log2(scale))-7)
    logit_relative_L2=float(delta_logits.norm()/reference.norm().clamp_min(1e-30))
    max_ULP=float((delta_logits.abs()/spacing).max())
    raw=tensor_bytes(torch,state)
    native_scores,one_scores=baseline.cpu().tolist(),one.cpu().tolist();q=control['behavior_logprobs']
    errors=[a-b for a,b in zip(one_scores,native_scores)]
    top=sorted(range(len(errors)),key=lambda i:abs(errors[i]),reverse=True)[:8]
    finite=all(bool(torch.isfinite(x).all()) for x in (baseline,one,reference,reference_native_q,reference_smooth_q))
    value=dict(scope='Common represented BF16 learner-hidden/head only; old actor hidden/logits unavailable. Diagnostic thresholds are screens, not numerical/quality promotion.',
        rank=rank,positions=original_positions,behavior_logprobs=q,native_M_action_logprobs=native_scores,
        native_M1_logprobs=one_scores,all_inputs_from_original_control6_body=True,
        M1_minus_Maction=distribution(errors),Maction_minus_behavior=distribution([a-b for a,b in zip(native_scores,q)]),
        M1_minus_behavior=distribution([a-b for a,b in zip(one_scores,q)]),
        top_M1_Maction=[dict(action_index=i,position=original_positions[i],difference=errors[i]) for i in top],
        prespecified_worst_action=dict(index=worst,position=original_positions[worst],prediction_position=original_positions[worst]-1,token_id=label,
            control6_q=q[worst],control6_current=control['current_logprobs'][worst],native_Maction=native_scores[worst],native_M1=one_scores[worst],
            FP32dot_native_BF16softcap_q=float(reference_native_q[0,label]),FP32dot_smooth_FP32softcap_q=float(reference_smooth_q[0,label]),
            Maction_raw_logits_sha256=hashlib.sha256(tensor_bytes(torch,block_logits)).hexdigest(),
            M1_raw_logits_sha256=hashlib.sha256(tensor_bytes(torch,single_logits)).hexdigest(),
            FP32dot_raw_logits_sha256=hashlib.sha256(tensor_bytes(torch,reference)).hexdigest(),
            BF16_hidden_shape=list(state.shape),BF16_hidden_sha256=hashlib.sha256(raw).hexdigest(),BF16_hidden_hex=raw.hex(),
            logit_relative_L2_to_FP32dot_rounded=logit_relative_L2,max_BF16_ULP_to_FP32dot_rounded=max_ULP),
        declared_thresholds=dict(q_mean=.02,q_max=.10,logit_relative_L2=.01,max_BF16_ULP=4.,
            justification='q limits preserve the original objective guard;1% L2/4 BF16 ULP are conservative operation diagnostics for cast/reduction outliers, no full-model qualification. FP32 is the higherprecision dot reference for identical BF16 operands.'),
        finite=finite,diagnostic_logit_screen_passed=finite and logit_relative_L2<=.01 and max_ULP<=4.,
        original_q_acceptance_uses_Maction_only=True,original_q_thresholds_unchanged=True,
        original_training_VJP_held=True,backward_steps=0,gradient_AVG_executed=False,optimizer_steps=0,complete_cycles=0,MFU=None,
        control6={'path':str(control_path),'sha256':sha(control_path)},head_weight_geometry=list(head.weight.shape),
        head_weight_version_before_after=[before,head.weight._version],head_weight_data_ptr=head.weight.data_ptr(),
        FP32_vocabulary_tile=4096,FP32_weight_scratch_bytes_at_most=4096*5376*4,full_FP32_head_copy=False,FP64_used=False)
    require(head.weight._version==before,'Diagnostic did not change tied head')
    write(Path(evidence_output).with_name(f'rank{rank}.head.json'),value)
    return baseline

parity_receipt=FunctionType(prior.parity_receipt.__code__,dict(prior.parity_receipt.__globals__,write=write),prior.parity_receipt.__name__)
original_scoped=FunctionType(prior.scoped_parity.__code__,dict(prior.scoped_parity.__globals__,parity_receipt=parity_receipt),prior.scoped_parity.__name__)
def scoped_parity(namespace,policy,segment,real,device,execution,evidence_output):
    old=namespace['old'];resum=dict(vars(old.resum))
    resum['selected_logprobs']=lambda *args,**kwargs:selected_with_diagnostics(namespace,*args,**kwargs,evidence_output=evidence_output)
    private=dict(namespace,old=SimpleNamespace(**dict(vars(old),resum=SimpleNamespace(**resum))))
    return original_scoped(private,policy,segment,real,device,execution,evidence_output)

screen=FunctionType(prior.screen.__code__,dict(prior.screen.__globals__,scoped_parity=scoped_parity,write=write),prior.screen.__name__)
source,inverse,original_screen_source=prior.source,prior.inverse,prior.original_screen_source
namespace=dict(prior.namespace,ENTRY=ENTRY,PREP=PREP,AP=AP,capacity=capacity,admission=admission,
    queue_sources=queue_sources,rank_leases=rank_leases,require=require,read=read,sha=sha,write=write,load=load,screen=screen)
run=FunctionType(prior.run.__code__,namespace,prior.run.__name__)
main=FunctionType(prior.main.__code__,dict(prior.main.__globals__,run=run,admission=admission,require=require),prior.main.__name__)
if __name__=='__main__':main()
