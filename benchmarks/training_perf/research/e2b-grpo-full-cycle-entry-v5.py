"""Prospective native E2B K6 learner/cycle core; no actor/service is launched.

The parent supplies separately admitted fresh collectors and actor-load witnesses.
Existing 31B admission/runner guards remain unchanged. Imported native helpers
use explicit FP32 attention/head/stable VJP; clipped ratio, interval weighting and masks stay unchanged.
"""
import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import time
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[3]
MODEL='gemma-4-E2B-it'
ARITHMETIC="default_BF16_body_FP32_attention_FP32_head_stable_selected_VJP_v1"
DENSITY="e2b_observed_neutral_distribution_v2"
PINS={'benchmarks/training_perf/research/e2b_grpo_native_v3.py': 'f071307f2602cf08fadf41defb3004c5a2a683977192547b3008aa699149e9ae', 'benchmarks/training_perf/research/e2b_grpo_native_v2.py': '3dfd6c03cf39e6a32bd4d73861931dc1c2e85e2333c6f48381d99395a81f6cb3', 'benchmarks/training_perf/research/e2b_fp32_head_autograd_v1.py': '99ca6bb50298d08845e296000f52750f03964cc40353f32d8d041eb918d04a2f', 'benchmarks/training_perf/research/e2b_stable_selected_logprob_v1.py': '99cb3a6e9eadb36b1309e28a3e5bc4d9b8eafab21ad4b3f2dc0cefc6e426c760', 'grpo_workstation_lab/adapters/live_sampler_density_capture_v1.py': '41269a3e2c4b2e4c4a0c763424337137fbc4ac0dd46ab206f3a96ece7d7430c4', 'benchmarks/training_perf/research/e2b_grpo_native_v4.py': '44951758bc1117a832dac9a81e49a8adf126cf1aafe08bfea8956325078ce1de', 'benchmarks/training_perf/research/e2b_attention_candidate_v1_integration.py': '6413fd9f5adbccfc6881a240636f447eeb5858de9d53a2a0bf44a671eae84abf'}


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(2**20),b''):h.update(block)
    return h.hexdigest()


def required(ok,message):
    if not ok:raise ValueError(message)


def module(relative,name):
    path=ROOT/relative
    required(sha(path)==PINS[relative],'Pinned GRPO dependency changed: '+relative)
    spec=importlib.util.spec_from_file_location(name,path)
    result=importlib.util.module_from_spec(spec);spec.loader.exec_module(result)
    return result


def native():
    for path,digest in PINS.items():required(sha(ROOT/path)==digest,'Pinned arithmetic dependency changed: '+path)
    helper=module('benchmarks/training_perf/research/e2b_grpo_native_v4.py','_e2b_full_cycle_native_v4')
    factory=module('benchmarks/training_perf/research/e2b_grpo_native_v2.py','_e2b_full_cycle_factory_v2')
    return SimpleNamespace(BASE=factory.BASE,CONFIG_SHA256=factory.CONFIG_SHA256,
        make_policy=helper.make_policy,objective=helper.objective,
        score_selected_actions=helper.score_selected_actions,segment_loss=helper.segment_loss,
        arithmetic_context=helper.arithmetic_context,require_arithmetic_context=helper.require_arithmetic_context)


def validate_observed_density(*,witness,prompt_ids,returned_ids,old_logprobs,
                              finish_reason,stop_reason,seed,identity,request_id):
    """Validate actual worker envelope against one natural committed call.

    Source capture/admission remains caller-owned. Loaded legacy processors are
    retained; observed full-vocabulary equality earns the NEW contract only.
    """
    capture=module('grpo_workstation_lab/adapters/live_sampler_density_capture_v1.py','_e2b_terminal_v3')
    required(identity['arithmetic_mode']==ARITHMETIC and identity['sampler_contract']==DENSITY and
        identity['head_dtype']=='float32','Explicit prospective arithmetic/density identity required')
    required(witness['engine_request_id']==request_id and witness['worker_pid']==identity['actor_worker_pid'] and
        witness['CUDA_VISIBLE_DEVICES']==identity['actor_uuid'] and witness['all_passed'], 'Frozen live actor/request binding differs')
    internal=witness['internal_engine_request_id']
    required(re.fullmatch(re.escape(request_id)+r'-[0-9a-f]{8}',internal), 'Original external/internal request binding differs')
    required(type(seed) is int and prompt_ids and returned_ids and len(old_logprobs)==len(returned_ids), 'Explicit original prompt/actions/seed required')
    digest=hashlib.sha256(json.dumps(prompt_ids,separators=(',',':')).encode()).hexdigest()
    expected_alias=identity['actor_alias'] if identity['adapter_sha256'] is not None else None
    for index,step in enumerate(witness['steps']):
        legacy=step['legacy_capture_step'];requested,effective=step['requested'],step['effective_used_fields']
        required(step['density_basis']==DENSITY and step['passed'] and step['full_vocab_logits_byte_equal'] and
            step['requested_and_effective_neutral'] and len(step['raw_FP32_logits_sha256'])==64 and
            step['raw_FP32_logits_sha256']==step['actual_TopKTopP_input_sha256'], 'Actual full-vocabulary distribution equality required')
        required(step['external_engine_request_id']==request_id and step['engine_request_id']==internal and step['action_index']==index and
            step['actual_sampling_seed']==seed and step['prompt_ids_sha256']==digest and
            step['lora_alias']==expected_alias and
            (step['lora_id'] is None if expected_alias is None else step['lora_id']==identity['adapter_id']),
            'Committed action/prompt/seed/adapter binding differs')
        required(step['loaded_processors_observed']==effective['logits_processors'], 'Loaded processors observation was hidden')
        branch=step['actual_penalty_branch']
        required(branch['called'] and branch['no_penalties'] and branch['returned_same_tensor'] and
            len(branch['before_sha256'])==64 and branch['before_sha256']==branch['after_sha256'], 'Actual no-penalty early return required')
        rows=step['raw_penalty_metadata']
        required(set(rows)=={'presence_penalties','frequency_penalties','repetition_penalties'} and all(
            row['dtype']=='torch.float32' and len(row['bits_hex'])==8 and not row['used_by_penalty_branch'] and
            isinstance(row['value_text'],str) for row in rows.values()), 'Original inactive penalty-buffer bits required')
        if step['legacy_capture_available']:
            required(legacy is not None and step['legacy_capture_error'] is None and
                legacy['sampled_token_id']==step['sampled_token_id'] and legacy['raw_model_logprob']==step['raw_model_logprob'], 'Original legacy capture differs')
        else:
            required(legacy is None and isinstance(step['legacy_capture_error'],str) and
                step['legacy_capture_error'].startswith('ValueError: '), 'Original legacy failure must remain explicit')
        required(requested=={'temperature':1.,'top_p':1.,'top_k':0,'min_p':0.,'presence_penalty':0.,'frequency_penalty':0.,'repetition_penalty':1.} and
            effective['temperature']==1 and effective['top_p'] is None and effective['top_k'] is None and
            effective['no_penalties'] and not effective['all_greedy'] and not any(effective[k] for k in (
            'allowed_token_mask','bad_words','thinking_budget','speculative_tokens','structured_outputs','trace_decode',
            'repetition_detection','allowed_token_ids_requested','bad_words_requested','extra_args')), 'Nonneutral observed sampling rejected')
    terminal=capture.finish_call(steps=witness['steps'],returned_ids=returned_ids,finish_reason=finish_reason,
        stop_reason=stop_reason,completion_tokens=len(returned_ids))
    required(terminal['sampling_logprobs']==terminal['raw_model_logprobs']==old_logprobs,
        'Original behavior probability was replaced or differs')
    return terminal


def verify_density_source(density,links):
    """Bind normalized metadata to retained original quiet take-RPC payload."""
    source=density['sampler_source'];path=Path(source['path']);digest=source['sha256']
    required(links.get(str(path))==digest and sha(path)==digest, 'Original sampler source link changed or absent')
    capture=json.loads(path.read_text());text=capture['response_utf8']
    required(capture['method']=='e2b_take_distribution_witness' and capture['args']==[density['engine_request_id']] and
        hashlib.sha256(text.encode()).hexdigest()==capture['response_sha256'], 'Original sampler RPC response binding differs')
    response=json.loads(text)['results'];required(len(response)==1 and isinstance(response[0],dict),'TP1 original witness required')
    required(all(density.get(key)==value for key,value in response[0].items()), 'Normalized witness differs from original worker envelope')


def allowed_tasks():
    # Metadata-only conservative exclusion; this does not grant runtime admission.
    path=ROOT/'grpo_workstation_lab/configs/evaluation_contract_family_partition_v3.json'
    partitions=json.loads(path.read_text())['partitions']
    groups={role:{task['instance_id'] for cluster in clusters for task in cluster['tasks']}
            for role,clusters in partitions.items()}
    return groups['train']-set().union(*(groups[k] for k in ('test','validation','quarantine')))


def validate_group(document,*,identity,allowed=None,verify_sources=True):
    helper,capture=native(),module('grpo_workstation_lab/adapters/live_sampler_density_capture_v1.py','_e2b_sampling_capture_v1')
    records=document['rollouts']
    required(document.get('kind')=='e2b_native_fresh_K6_group_v5' and len(records)==6,'Complete new E2B K6 capture required')
    required(document.get('cycle_id') and document.get('synthetic') is False and document.get('actor_identity')==identity,
             'Fresh cycle and frozen exact actor identity required')
    required(identity['arithmetic_mode']==ARITHMETIC and identity['sampler_contract']==DENSITY and identity['head_dtype']=='float32','Explicit V4 FP32-attention score/density protocol required')
    required(identity['base_model']==MODEL and identity['precision']=='bf16' and identity['config_sha256']==helper.CONFIG_SHA256,
             'Native E2B model/precision/config identity required')
    required(len({r['environment_reset_id'] for r in records})==6 and len({r['seed'] for r in records})==6,
             'Six independently reset environments/seeds required')
    required(len({r['snapshot_sha256'] for r in records})==1 and records[0]['snapshot_sha256']==identity['snapshot_sha256'],
             'Equivalent original task snapshot required')
    allowed=allowed_tasks() if allowed is None else allowed
    rollouts=[helper.objective.Rollout.from_dict(r) for r in records]
    required(len({r.rollout_id for r in rollouts})==6 and len({r.task_id for r in rollouts})==1 and rollouts[0].task_id in allowed,
             'One TRAIN task; TEST84/validation/quarantine cannot be training')
    expected=(identity['policy_version'],MODEL,'bf16',identity['policy_checkpoint'],identity['base_checkpoint_sha256'])
    required({(r.policy_version,r.policy_base,r.policy_precision,r.policy_checkpoint,r.base_checkpoint_sha256) for r in rollouts}=={expected},
             'Mixed actor/checkpoint epochs or wrong E2B base')
    for attempt,(raw,rollout) in enumerate(zip(records,rollouts)):
        required(rollout.reward in (0.,1.) and rollout.reward_source.startswith('grader:'),'Real binary external grader reward required')
        required(raw['actor_identity']==identity and raw['cycle_id']==document['cycle_id'] and raw['attempt_index']==attempt and raw['reset_observed'] is True and raw['tool_attempt'] is True,
                 'Frozen actor and actual independently reset tool attempt required')
        required(len(raw['density_calls'])==len(rollout.segments)==len(raw['request_token_counts']),'All acting calls need exact density/count capture')
        intervals=[s.resum_segment_index for s in rollout.segments]
        required(intervals[0]==0 and intervals==sorted(intervals),'Original compaction intervals must remain ordered from0')
        for call,(segment,counts,density) in enumerate(zip(rollout.segments,raw['request_token_counts'],raw['density_calls'])):
            prompt,generated=counts['input_tokens'],counts['output_tokens']
            required(type(prompt) is int and type(generated) is int and prompt>0 and generated>0 and prompt+generated==len(segment.input_ids)<=32768,
                     'Combined prompt/tool/template/reasoning/output ceiling violated')
            required(list(segment.action_mask)==[False]*prompt+[True]*generated and all(type(x) is bool for x in raw['segments'][call]['action_mask']),
                     'Prompt/tool/frozen-compactor tokens must remain masked')
            validate_observed_density(witness=density,prompt_ids=list(segment.input_ids[:prompt]),
                returned_ids=list(segment.input_ids[prompt:]),old_logprobs=list(segment.old_logprobs[prompt:]),
                finish_reason=density['finish_reason'],stop_reason=density.get('stop_reason'),
                seed=density['request_seed'],identity=identity,request_id=density['engine_request_id'])
    if verify_sources:
        required(bool(document.get('direct_source_sha256')),'Original transport/reset/grader/density source links required')
        for path,digest in document['direct_source_sha256'].items():required(sha(path)==digest,'Direct capture source changed')
        for raw in records:
            for density in raw['density_calls']:verify_density_source(density,document['direct_source_sha256'])
    return rollouts


class DDPPolicyView:
    """Keep native head/config access while forward passes through DDP hooks."""
    def __init__(self,ddp):self.ddp,self.lm_head,self.config=ddp,ddp.module.lm_head,ddp.module.config
    def parameters(self):return self.ddp.parameters()
    def __call__(self,ids):return self.ddp(ids)


def train_one_group(policy,rollouts,optimizer,*,prepared_sha256,rank=0,world_size=1):
    import torch
    import torch.distributed as dist
    helper=native()
    helper.require_arithmetic_context()
    required(len(prepared_sha256)==64 and all(c in '0123456789abcdef' for c in prepared_sha256),'Prepared group hash required')
    consumed=getattr(optimizer,'_e2b_consumed_groups',[])
    required(prepared_sha256 not in consumed,'Fresh group cannot be reused for training')
    required(type(optimizer) is torch.optim.AdamW and all(g['lr']==1e-5 for g in optimizer.param_groups),'Native AdamW learningrate1e-5 required')
    required(world_size==1 or (dist.is_initialized() and dist.get_world_size()==world_size),'Parent-owned learner process group required')
    view=DDPPolicyView(policy) if hasattr(policy,'module') else policy
    base=policy.module if hasattr(policy,'module') else policy
    advantages=helper.objective.rollout_advantages(rollouts)
    denominators,intervals=helper.objective.compaction_denominators(rollouts)
    schedule=helper.objective.segment_schedule(rollouts,advantages,rank=rank,world_size=world_size)
    params=[p for p in policy.parameters() if p.requires_grad]
    device=params[0].device
    # Independent teacher-forced current scores, never copied from behavior.
    was_training=policy.training;policy.eval();error=torch.zeros(3,dtype=torch.float64,device=device);maximum=error.new_zeros(())
    try:
        with torch.no_grad():
            for rollout,segment,advantage,real in schedule:
                scores=helper.score_selected_actions(view,segment).float()
                old=torch.tensor([p for p in segment.old_logprobs if p is not None],dtype=torch.float32,device=device)
                required(bool(torch.isfinite(scores).all()),'Nonfinite current action scores')
                if real:
                    delta=(scores-old).abs().double();error+=torch.stack((delta.sum(),delta.new_tensor(delta.numel()),delta.new_tensor(1)))
                    maximum=torch.maximum(maximum,delta.max())
    finally:policy.train(was_training)
    if world_size>1:dist.all_reduce(error);dist.all_reduce(maximum,op=dist.ReduceOp.MAX)
    audit={'action_tokens':int(error[1]),'acting_calls':int(error[2]),'mean_abs_logprob_error':float(error[0]/error[1]),
        'max_abs_logprob_error':float(maximum),'mean_limit':.02,'max_limit':.10,'original_behavior_replaced':False}
    required(audit['action_tokens']==sum(r.action_count for r in rollouts) and audit['mean_abs_logprob_error']<=.02 and audit['max_abs_logprob_error']<=.10,
             'All-action independently recomputed native/behavior audit failed')
    optimizer.zero_grad(set_to_none=True);base.zero_grad(set_to_none=True)
    if not any(advantages.values()):
        optimizer._e2b_consumed_groups=consumed+[prepared_sha256]
        return {'optimizer_steps':0,'zero_variance_group':True,'audit':audit,'objective':0.}
    loss_sum=0.
    for rollout,segment,advantage,real in schedule:
        key=(rollout.task_id,rollout.rollout_id,segment.resum_segment_index)
        loss=helper.segment_loss(view,segment,advantage if real else 0.,
            compaction_action_count=denominators[key],compaction_count=intervals)
        required(bool(torch.isfinite(loss)),'Nonfinite native GRPO objective')
        loss_sum+=float(loss.detach()) if real else 0.
        (loss*world_size).backward()
    required(all(p.grad is None for p in base.parameters() if not p.requires_grad),'Frozen base acquired gradients')
    required(all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in params),'Missing/nonfinite LoRA gradients')
    # E2B DDP parameters/gradients are replicated: no world-size norm summation.
    norm=torch.nn.utils.clip_grad_norm_(params,1.)
    required(0<float(norm)<float('inf'),'Finite nonzero native adapter gradient required')
    optimizer.step();optimizer._e2b_consumed_groups=consumed+[prepared_sha256]
    if world_size>1:
        total=torch.tensor(loss_sum,dtype=torch.float64,device=device);dist.all_reduce(total);loss_sum=float(total)
    return {'optimizer_steps':1,'zero_variance_group':False,'audit':audit,'objective':loss_sum,
        'replicated_DDP_grad_norm_before_clip':float(norm),'real_calls':sum(real for *_,real in schedule),
        'physical_calls':len(schedule),'scope':'One new group, native gradient; no quality/convergence claim'}


def save_resume(policy,optimizer,path,*,identity,cycle_id,steps):
    import torch
    base=policy.module if hasattr(policy,'module') else policy
    adapters={name:p.detach().cpu().clone() for name,p in base.named_parameters() if p.requires_grad}
    required(adapters and all('lora_' in name for name in adapters),'Adapters-only export required')
    payload={'format':'e2b_grpo_native_resume_v5','identity':identity,'cycle_id':cycle_id,'optimizer_steps':steps,'score_arithmetic':ARITHMETIC,
        'consumed_fresh_group_sha256':getattr(optimizer,'_e2b_consumed_groups',[]),
        'adapters':adapters,'optimizer':optimizer.state_dict(),'cpu_rng':torch.random.get_rng_state(),
        'cuda_rng':torch.cuda.get_rng_state(next(base.parameters()).device) if next(base.parameters()).device.type=='cuda' else None}
    with Path(path).open('xb') as stream:torch.save(payload,stream)
    return sha(path)


def restore_resume(policy,optimizer,path,*,identity,cycle_id):
    import torch
    payload=torch.load(path,map_location='cpu',weights_only=True)
    required(payload['format']=='e2b_grpo_native_resume_v5' and payload['score_arithmetic']==ARITHMETIC and payload['identity']==identity and payload['cycle_id']==cycle_id,
             'Resume actor/base/version/cycle identity mismatch')
    base=policy.module if hasattr(policy,'module') else policy
    params={name:p for name,p in base.named_parameters() if p.requires_grad}
    required(set(params)==set(payload['adapters']),'Resume adapter topology changed')
    with torch.no_grad():
        for name,parameter in params.items():parameter.copy_(payload['adapters'][name])
    optimizer.load_state_dict(payload['optimizer']);optimizer._e2b_consumed_groups=payload['consumed_fresh_group_sha256'];torch.random.set_rng_state(payload['cpu_rng'])
    if payload['cuda_rng'] is not None:torch.cuda.set_rng_state(payload['cuda_rng'],next(base.parameters()).device)
    return payload['optimizer_steps']


def expected_actor_shapes(config):
    """Exact native35q/15v topology; shared layers have no v adapter."""
    result={};shared_start=config['num_hidden_layers']-config['num_kv_shared_layers']
    for index,kind in enumerate(config['layer_types']):
        dim=config['global_head_dim'] if kind=='full_attention' else config['head_dim']
        outputs={'q_proj':config['num_attention_heads']*dim}
        if index<shared_start:outputs['v_proj']=(config.get('num_global_key_value_heads') or config['num_key_value_heads'])*dim
        for target,out_features in outputs.items():
            prefix=f'base_model.model.model.language_model.layers.{index}.self_attn.{target}'
            result[prefix+'.lora_A.weight']=[32,config['hidden_size']]
            result[prefix+'.lora_B.weight']=[out_features,32]
    required(len(result)==100,'E2B actor topology must have100 adapter tensors')
    return result


def export_actor_adapter(policy,directory,*,identity):
    import torch
    from safetensors.torch import save_file
    helper=native();base=policy.module if hasattr(policy,'module') else policy
    config=json.loads((helper.BASE/'config.json').read_text())['text_config']
    expected=expected_actor_shapes(config)
    weights={helper.objective.peft_key(name):p.detach().cpu().contiguous().clone()
             for name,p in base.named_parameters() if p.requires_grad}
    required(set(weights)==set(expected),'Actor adapter names must match actual35q/15v topology')
    digest=hashlib.sha256();nonzero_b=0
    for name in sorted(weights):
        tensor=weights[name]
        required(tensor.dtype==torch.bfloat16 and list(tensor.shape)==expected[name] and bool(torch.isfinite(tensor).all()),
                 'Actor adapter shape/dtype/finite mismatch')
        digest.update(name.encode());digest.update(tensor.view(torch.uint8).numpy().tobytes())
        if name.endswith('lora_B.weight'):nonzero_b+=int(torch.count_nonzero(tensor))
    directory=Path(directory);directory.mkdir()
    save_file(weights,str(directory/'adapter_model.safetensors'))
    peft={'base_model_name_or_path':str(helper.BASE),'bias':'none','inference_mode':True,'lora_alpha':64,
        'lora_dropout':0.,'peft_type':'LORA','r':32,'target_modules':['q_proj','v_proj'],'task_type':'CAUSAL_LM'}
    (directory/'adapter_config.json').write_text(json.dumps(peft,indent=2)+'\n')
    manifest={'kind':'e2b_native_actor_adapter_v5','identity':identity,'tensor_sha256':digest.hexdigest(),
        'safetensors_file_sha256':sha(directory/'adapter_model.safetensors'),'adapter_dtype':'bfloat16',
        'tensor_count':100,'projection_count':50,'nonzero_B_elements':nonzero_b,
        'runtime_loaded_adapter_verified':False,'scope':'File/projection bytes only; parent must separately observe actual actor load'}
    (directory/'adapter_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return manifest


def full_cycle(*,collect_attempt,identity,cycle_id,learn_export,actor_reload,fresh_learner_reload):
    """Parent-admitted callbacks: six fresh attempts -> update -> two reloads.

    Actual collectors own run_one/Docker/grader and immutable density capture;
    learner owns DDP; actor witness must prove actual E2B projection bytes. This
    wrapper supplies neither callbacks nor runtime admission or service access.
    """
    began=time.monotonic();records=[]
    for index in range(6):records.append(collect_attempt(index,identity,cycle_id))
    links={}
    for record in records:
        for path,digest in record['direct_source_sha256'].items():
            required(path not in links or links[path]==digest,'Conflicting immutable capture source links')
            links[path]=digest
    document={'kind':'e2b_native_fresh_K6_group_v5','synthetic':False,'cycle_id':cycle_id,
        'actor_identity':identity,'rollouts':records,'direct_source_sha256':links}
    rollouts=validate_group(document,identity=identity)
    export=learn_export(rollouts,document)
    actor=actor_reload(export)
    learner=fresh_learner_reload(export)
    required(actor['actual_adapter_bytes_loaded'] is True and actor['adapter_projection_count']==50 and
        (export['optimizer_steps']==0 or actor['actual_nonzero_B_bytes_loaded'] is True) and
        actor['adapter_sha256']==export['adapter_sha256'] and learner['adapter_sha256']==export['adapter_sha256'] and
        learner['optimizer_steps']==export['optimizer_steps'] and learner['adam_restored'] is True and learner['rank_rng_restored'] is True and learner['fresh_process'] is True,
        'Actor byte-load and independent learner adapter/Adam/RNG restore witnesses required')
    return {'kind':'e2b_grpo_full_cycle_v5','cycle_id':cycle_id,'fresh_attempts':6,'new_tool_attempts':6,
        'optimizer_steps':export['optimizer_steps'],'zero_variance_groups':int(export['optimizer_steps']==0),
        'export':export,'actor_reload':actor,'fresh_learner_reload':learner,'complete_wall_seconds':time.monotonic()-began,
        'scope':'Parent callback complete-cycle boundary includes freshK6/tools/grader/update/export/actorreload/freshlearnerreload; no32k/qualityclaim'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--validate-group',type=Path,required=True)
    args=parser.parse_args();document=json.loads(args.validate_group.read_text())
    rows=validate_group(document,identity=document['actor_identity'])
    print(json.dumps({'valid_fresh_attempts':len(rows),'actions':sum(r.action_count for r in rows),'GPU_jobs_launched':0}))


if __name__=='__main__':main()
