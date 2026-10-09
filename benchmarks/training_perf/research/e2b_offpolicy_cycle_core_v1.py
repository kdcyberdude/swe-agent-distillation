"""Explicit provisional actual-q clipped-token protocol; no runtime admission.

The immutable native V5 core supplies all original arithmetic, masks, rewards,
DDP scaling, AdamW and resume/export operations. Only its correspondence gate
becomes a retained diagnostic under this separately selected protocol.
"""
import ast
import copy
import hashlib
import json
import math
from pathlib import Path
import struct
import types

ROOT=Path(__file__).resolve().parents[3]
ORIGINAL=Path(__file__).with_name('e2b-grpo-full-cycle-entry-v5.py')
ORIGINAL_SHA='21f6670b3ce9093bb342723baedcbdb972545ac87d21007e77c07391e3126fcd'
PROTOCOL='prospective_actual_q_clipped_token_surrogate_v1'
GROUP_KIND='e2b_prospective_offpolicy_fresh_K6_group_v1'
CYCLE_KIND='e2b_prospective_offpolicy_full_cycle_v1'
RESUME_FORMAT='e2b_prospective_offpolicy_resume_v1'
ADAPTER_KIND='e2b_prospective_offpolicy_actor_adapter_v1'
MODEL='gemma-4-E2B-it'
ARITHMETIC='default_BF16_body_FP32_attention_FP32_head_stable_selected_VJP_v1'
DENSITY='e2b_observed_neutral_distribution_v2'
_PRIVATE=None


def required(value,message):
    if not value:raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _contract(protocol,identity=None,document=None):
    required(protocol==PROTOCOL,'Explicit prospective actual-q protocol required')
    if identity is not None:
        required(identity.get('optimization_protocol')==PROTOCOL,'Explicit prospective actor/learner identity required')
    if document is not None:
        required(document.get('optimization_protocol')==PROTOCOL and document.get('kind')==GROUP_KIND,
            'Distinct prospective group identity required; legacy group is not admitted')


def _validate_rollouts(rollouts):
    required(len(rollouts)==6,'Six actual source-bound rollouts required')
    for rollout in rollouts:
        required(rollout.reward in (0.,1.) and rollout.reward_source.startswith('grader:'),'Original actual grader rewards required')
        required(bool(rollout.segments),'Original nonempty acting calls required')
        for segment in rollout.segments:
            required(len(segment.input_ids)>=2 and len(segment.input_ids)==len(segment.action_mask)==len(segment.old_logprobs)
                and not segment.action_mask[0] and any(segment.action_mask),'Original prompt/action alignment required')
            for active,q in zip(segment.action_mask,segment.old_logprobs):
                required(type(active) is bool and active==(q is not None),'Original boolean action mask/actual-q alignment required')
                if active:required(type(q) in (int,float) and math.isfinite(q) and q<=0,'Actual source q must be finite log probability <=0')


def _stats(values):
    values=sorted(values)
    required(values and all(math.isfinite(x) for x in values),'Finite nonempty diagnostics required')
    return {'min':values[0],'mean':math.fsum(values)/len(values),'max':values[-1],
        'p50':values[(len(values)-1)//2],'p90':values[(len(values)-1)*90//100],
        'p99':values[(len(values)-1)*99//100]}


def _f32(value):
    return struct.unpack('<f',struct.pack('<f',value))[0]


def _segment_diagnostic(p,q,log_ratio,ratio,*,rollout,segment,advantage,denominator,intervals):
    """Pure CPU summaries of the actual FP32 tensor expressions, not new IS."""
    positions=[i for i,active in enumerate(segment.action_mask) if active]
    expected=[_f32(v) for v,active in zip(segment.old_logprobs,segment.action_mask) if active]
    required(len(p)==len(q)==len(log_ratio)==len(ratio)==len(positions)>0 and q==expected,
        'Independent score/count or unchanged actual-q source differs')
    required(all(math.isfinite(x) and x<=0 for x in p+q),'Finite conditional p/q log probabilities <=0 required')
    required(all(math.isfinite(x) and abs(x)<20 for x in log_ratio),'Log-ratio clamp saturation rejected')
    required(all(math.isfinite(x) and x>0 for x in ratio),'Finite positive actual ratios required')
    required(math.isfinite(advantage) and denominator>=len(positions) and intervals>0,'Original advantage/compaction denominator required')
    low,high=_f32(.8),_f32(1.2)
    clipped=[(advantage>0 and r>high) or (advantage<0 and r<low) for r in ratio]
    active=[advantage!=0 and not c for c in clipped]
    call=next(i for i,s in enumerate(rollout.segments) if s is segment)
    sign='positive' if advantage>0 else 'negative' if advantage<0 else 'zero'
    encode=lambda values:hashlib.sha256(b''.join(struct.pack('<f',v) for v in values)).hexdigest()
    outliers=sorted(range(len(p)),key=lambda i:abs(log_ratio[i]),reverse=True)[:8]
    return {'task_id':rollout.task_id,'rollout_id':rollout.rollout_id,'call_index':call,
        'compaction_interval':segment.resum_segment_index,'action_tokens':len(positions),
        'advantage':advantage,'advantage_sign':sign,'compaction_action_count':denominator,'interval_count':intervals,
        'signed_log_ratio':_stats(log_ratio),'actual_ratio':_stats(ratio),
        'below_point8':sum(r<low for r in ratio),'above_1point2':sum(r>high for r in ratio),
        'clipped_surrogate_actions':sum(clipped),'active_gradient_contribution_actions':sum(active),
        'zero_advantage_actions':len(p) if advantage==0 else 0,'trajectory_log_ratio_contribution':math.fsum(log_ratio),
        'behavior_q_f32_le_sha256':encode(q),'independent_current_p_f32_le_sha256':encode(p),
        'actual_FP32_log_ratio_sha256':encode(log_ratio),'actual_FP32_ratio_sha256':encode(ratio),
        'largest_abs_log_ratio_actions':[{'input_position':positions[i],'p_logprob':p[i],'q_logprob':q[i],
            'signed_log_ratio':log_ratio[i],'ratio':ratio[i],'surrogate_clipped':clipped[i],'active_contribution':active[i]} for i in outliers],
        'scope':'Actual FP32 p/q ratios for the recorded phase; clipping counts under actual advantage. Trajectory log-ratio sum is diagnostic only; no trajectory weighting or quality claim.'}


def _observe(scores,old,rollout,segment,advantage,real,denominators,intervals,rows):
    import torch
    required(scores.ndim==old.ndim==1 and scores.numel()==old.numel()==segment.action_count,
        'All selected actions require independently recomputed current scores')
    # Exactly the original objective's FP32 ratio expression; no q replacement.
    delta=scores.float()-old.float();ratio=torch.exp(delta.clamp(-20,20))
    key=(rollout.task_id,rollout.rollout_id,segment.resum_segment_index)
    row=_segment_diagnostic(scores.detach().cpu().tolist(),old.detach().cpu().tolist(),
        delta.detach().cpu().tolist(),ratio.detach().cpu().tolist(),rollout=rollout,segment=segment,
        advantage=advantage if real else 0.,denominator=denominators[key],intervals=intervals)
    if real:rows.append(row)


def _coverage(rollouts,rows,dist,world_size):
    if world_size>1:
        gathered=[None]*world_size;dist.all_gather_object(gathered,rows)
        rows=[row for rank_rows in gathered for row in rank_rows]
    expected={(r.task_id,r.rollout_id,i):s.action_count for r in rollouts for i,s in enumerate(r.segments)}
    actual={(r['task_id'],r['rollout_id'],r['call_index']):r['action_tokens'] for r in rows}
    required(len(rows)==len(actual) and actual==expected,
        'Independent full-action/call/source coverage differs')
    return rows


def _finish_audit(audit,rollouts,rows,advantages,dist,world_size,prepared_sha256):
    rows=_coverage(rollouts,rows,dist,world_size)
    required(audit['action_tokens']==sum(r.action_count for r in rollouts),'Original independent action count differs')
    passed=audit['mean_abs_logprob_error']<=.02 and audit['max_abs_logprob_error']<=.10
    audit.update(optimization_protocol=PROTOCOL,original_correspondence_passed=passed,
        original_correspondence_status='passed' if passed else 'failed',original_correspondence_gate_enforced=False,
        original_core_v5_unchanged=True,prepared_group_sha256=prepared_sha256,
        source_binding='Trusted admitted caller validates original group/source/witness mechanics before train; actual file prepared SHA retained. No stand-alone training CLI.',
        pre_update_action_contract_passed=True,training_quality='unmeasured',per_call=rows,
        actual_loss_diagnostics={'status':'not_executed_yet' if any(advantages.values()) else 'zero_variance_skip_no_backward'})
    audit['by_advantage_sign']={sign:{key:sum(row[key] for row in rows if row['advantage_sign']==sign)
        for key in ('action_tokens','clipped_surrogate_actions','active_gradient_contribution_actions','zero_advantage_actions')}
        for sign in ('positive','negative','zero')}
    audit['by_rollout']=[{'task_id':r.task_id,'rollout_id':r.rollout_id,
        'action_tokens':sum(row['action_tokens'] for row in rows if row['rollout_id']==r.rollout_id),
        'trajectory_log_ratio':math.fsum(row['trajectory_log_ratio_contribution'] for row in rows if row['rollout_id']==r.rollout_id),
        'scope':'Sum over actual policy actions/prefixes; diagnostic only, not a sequence correction'} for r in rollouts]
    if any(advantages.values()):
        required(sum(row['active_gradient_contribution_actions'] for row in rows)>0,
            'Informative group has all surrogate contributions clipped; no update admitted')


def _loss(helper,rollout,real,rows,policy,segment,advantage,*,compaction_action_count,compaction_count):
    """Observe the actual objective inputs; delegate its original formula once."""
    original=helper.objective.clipped_grpo_loss;calls=0
    required(Path(original.__code__.co_filename).resolve()==ROOT/'benchmarks/resum_training.py',
        'Original clipped objective dispatch required')
    def observed(current,old,actual_advantage,*,clip_epsilon):
        nonlocal calls
        calls+=1
        required(calls==1 and actual_advantage==advantage and clip_epsilon==.2,'Original one-call advantage/clipping dispatch required')
        key=(rollout.task_id,rollout.rollout_id,segment.resum_segment_index)
        _observe(current,old,rollout,segment,advantage,real,{key:compaction_action_count},compaction_count,rows)
        return original(current,old,actual_advantage,clip_epsilon=clip_epsilon)
    helper.objective.clipped_grpo_loss=observed
    try:
        value=helper.segment_loss(policy,segment,advantage,compaction_action_count=compaction_action_count,
            compaction_count=compaction_count)
        required(calls==1,'Actual original clipped objective was not observed')
        return value
    finally:helper.objective.clipped_grpo_loss=original


def _finish_loss(audit,rollouts,rows,dist,world_size):
    rows=_coverage(rollouts,rows,dist,world_size)
    active=sum(r['active_gradient_contribution_actions'] for r in rows)
    required(active>0,'Informative actual training objective has all contributions clipped')
    audit['actual_loss_diagnostics']={'status':'actual_objective_inputs_verified','per_call':rows,
        'active_gradient_contribution_actions':active,
        'clipped_surrogate_actions':sum(r['clipped_surrogate_actions'] for r in rows),
        'scope':'Actual training-mode original clipped loss inputs, independently guarded; audit eval scores are a separate phase.'}


def original_tree():
    """Minimal private-source seams; immutable V5 remains byte-for-byte intact."""
    required(sha(ORIGINAL)==ORIGINAL_SHA,'Immutable original core changed')
    tree=ast.parse(ORIGINAL.read_text());counts={'diagnostic':0,'gate':0,'loss':0,'loss_complete':0}
    identities={'e2b_native_fresh_K6_group_v5':GROUP_KIND,'e2b_grpo_full_cycle_v5':CYCLE_KIND,
        'e2b_grpo_native_resume_v5':RESUME_FORMAT,'e2b_native_actor_adapter_v5':ADAPTER_KIND}
    class Transform(ast.NodeTransformer):
        def visit_Constant(self,node):
            if isinstance(node.value,str) and node.value in identities:return ast.copy_location(ast.Constant(identities[node.value]),node)
            return node
        def visit_FunctionDef(self,node):
            node=self.generic_visit(node)
            if node.name=='train_one_group':
                position=next(i for i,n in enumerate(node.body) if isinstance(n,ast.Import))
                node.body[position:position]=ast.parse('_offpolicy_rows = []; _offpolicy_loss_rows = []').body
            return node
        def visit_Assign(self,node):
            node=self.generic_visit(node)
            if isinstance(node.value,ast.Call) and ast.unparse(node.value.func)=='helper.segment_loss':
                counts['loss']+=1
                node.value.func=ast.Name('_offpolicy_loss',ast.Load())
                node.value.args=ast.parse('(helper, rollout, real, _offpolicy_loss_rows)',mode='eval').body.elts+node.value.args
            return node
        def visit_Expr(self,node):
            node=self.generic_visit(node)
            if isinstance(node.value,ast.Call) and isinstance(node.value.func,ast.Name) and node.value.func.id=='required':
                message=node.value.args[-1]
                if isinstance(message,ast.Constant) and message.value=='Nonfinite current action scores':
                    counts['diagnostic']+=1
                    return [node,*ast.parse('_offpolicy_observe(scores, old, rollout, segment, advantage, real, denominators, intervals, _offpolicy_rows)').body]
                if isinstance(message,ast.Constant) and message.value=='All-action independently recomputed native/behavior audit failed':
                    counts['gate']+=1
                    return ast.parse('_offpolicy_finish(audit, rollouts, _offpolicy_rows, advantages, dist, world_size, prepared_sha256)').body
                if isinstance(message,ast.Constant) and message.value=='Frozen base acquired gradients':
                    counts['loss_complete']+=1
                    return [*ast.parse('_offpolicy_finish_loss(audit, rollouts, _offpolicy_loss_rows, dist, world_size)').body,node]
            return node
        def visit_Dict(self,node):
            node=self.generic_visit(node)
            if any(isinstance(v,ast.Constant) and v.value in identities.values() for v in node.values):
                node.keys.append(ast.Constant('optimization_protocol'));node.values.append(ast.Constant(PROTOCOL))
            return node
    changed=Transform().visit(copy.deepcopy(tree))
    required(counts=={'diagnostic':1,'gate':1,'loss':1,'loss_complete':1},'Exact original score/audit/loss seams required')
    return ast.fix_missing_locations(changed)


def _private():
    global _PRIVATE
    if _PRIVATE is None:
        value=types.ModuleType('_e2b_offpolicy_original_v5');value.__file__=str(ORIGINAL)
        value.__dict__.update(_offpolicy_observe=_observe,_offpolicy_finish=_finish_audit,
            _offpolicy_loss=_loss,_offpolicy_finish_loss=_finish_loss)
        exec(compile(original_tree(),str(ORIGINAL),'exec'),value.__dict__)
        _PRIVATE=value
    return _PRIVATE


def native(*,protocol):
    _contract(protocol);return _private().native()


def validate_group(document,*,identity,protocol,allowed=None,verify_sources=True):
    _contract(protocol,identity,document)
    # Validate source q before importing native/framework helpers.
    for raw in document['rollouts']:
        for segment in raw['segments']:
            required(len(segment['input_ids'])==len(segment['action_mask'])==len(segment['old_logprobs']),
                'Original raw token/action/q lengths differ')
            for active,q in zip(segment['action_mask'],segment['old_logprobs']):
                required(type(active) is bool and active==(q is not None),'Original action/q mask differs')
                if active:required(type(q) in (float,int) and math.isfinite(q) and q<=0,'Actual q must be finite <=0')
    rows=_private().validate_group(document,identity=identity,allowed=allowed,verify_sources=verify_sources)
    _validate_rollouts(rows);return rows


def train_one_group(policy,rollouts,optimizer,*,prepared_sha256,protocol,rank=0,world_size=1):
    _contract(protocol);_validate_rollouts(rollouts)
    return _private().train_one_group(policy,rollouts,optimizer,prepared_sha256=prepared_sha256,rank=rank,world_size=world_size)


def save_resume(policy,optimizer,path,*,identity,cycle_id,steps,protocol):
    _contract(protocol,identity)
    return _private().save_resume(policy,optimizer,path,identity=identity,cycle_id=cycle_id,steps=steps)


def restore_resume(policy,optimizer,path,*,identity,cycle_id,protocol):
    _contract(protocol,identity)
    return _private().restore_resume(policy,optimizer,path,identity=identity,cycle_id=cycle_id)


def export_actor_adapter(policy,directory,*,identity,protocol):
    _contract(protocol,identity);return _private().export_actor_adapter(policy,directory,identity=identity)


def full_cycle(*,collect_attempt,identity,cycle_id,learn_export,actor_reload,fresh_learner_reload,protocol):
    _contract(protocol,identity)
    return _private().full_cycle(collect_attempt=collect_attempt,identity=identity,cycle_id=cycle_id,
        learn_export=learn_export,actor_reload=actor_reload,fresh_learner_reload=fresh_learner_reload)


def expected_actor_shapes(config):
    return _private().expected_actor_shapes(config)


def validate_observed_density(*,protocol,**kwargs):
    _contract(protocol,kwargs['identity']);return _private().validate_observed_density(**kwargs)


if __name__=='__main__':
    print(json.dumps({'protocol':PROTOCOL,'status':'source_preparation_only','runtime_admitted':False,'GPU_jobs_launched':0}))
