"""One genuine K6 engineering step; canonical actor parity stays independently recorded."""
import ast
import inspect
import hashlib
from pathlib import Path
from types import FunctionType
import qat_recomputed_serial_update_v25 as canonical

for name, value in canonical.__dict__.items():
    if not name.startswith('__'):
        globals()[name] = value
SOURCE_RECORD = ROOT/'grpo_workstation_lab/reports/qatrecomputed_engineering_minibatch_update_v28_CPU_candidate.json'
ADMISSIONS = ROOT/'grpo_workstation_lab/orchestration/genuine_K6_minibatch_engineering_admissions_v28.json'
CONTRACT = {**canonical.CONTRACT, 'kind':'genuine_K6_minibatch_engineering_update_v28',
    'mode':'engineering_diagnostic_only', 'canonical_matched_policy_qualified':False,
    'behavior_probabilities':'unchanged_actual_QATSERVICEV93_captured_raw_logprobs',
    'initial_mismatch_policy':'finite_recorded_no_canonical_parity_qualification',
    'schedule':'one_uniform_complete_segment_per_original_trajectory',
    'sampling_seed':2026100301, 'original_prepared_segments':130, 'original_prepared_actions':44754,
    'selected_segments':6, 'selected_actions':1867, 'rounds':1,
    'sampling_weight':'original_segment_count_multiplies_original_advantage_once',
    'action_denominator':'unchanged_original_rollout_action_count_times6',
    'gradient_estimator_scope':'unbiased_pre_global_clip_only_not_AdamW_step',
    'minibatch_scope':'conditional_user_authorized_genuine_complete_calls'}
for name, value in canonical.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is canonical.__dict__:
        bound = FunctionType(value.__code__, globals(), value.__name__, value.__defaults__, value.__closure__)
        bound.__kwdefaults__ = value.__kwdefaults__
        globals()[name] = bound

# Keep the canonical source/runtime/lease/cgroup/review checks; only type and
# prerequisite names differ in this isolated registry.
_admission_tree = ast.parse(inspect.getsource(canonical.require_execution_admission))
_admission_tree.body[0].name = '_typed_admission_base'
for node in ast.walk(_admission_tree):
    if isinstance(node, ast.Constant):
        replacements = {'recomputed_serial_learner_admissions_v1':'genuine_K6_minibatch_engineering_admissions_v28',
            'qat_recomputed_serial_update_v1_review':'genuine_K6_minibatch_engineering_update_v28_review',
            'natural_policy_parity':'genuine_behavior_provenance'}
        if isinstance(node.value,str) and node.value in replacements: node.value = replacements[node.value]
    if isinstance(node, ast.Assign) and any(isinstance(t,ast.Name) and t.id=='needed' for t in node.targets):
        node.value.elts.extend([ast.Constant('engineering_decision'),ast.Constant('minibatch_sampling')])
exec(compile(ast.fix_missing_locations(_admission_tree),__file__,'exec'),globals())
_ACTIVE_ENGINEERING = None


def require_execution_admission(args):
    global _ACTIVE_ENGINEERING
    record = _typed_admission_base(args)
    if args.backward_only or args.resume or args.learning_rate != 1e-5 or args.maximum_segment_tokens != 32768:
        raise ValueError('Engineering26 is exactly one fresh LR1e-5 step at ceiling32768')
    links = record['prerequisites']
    behavior = links['genuine_behavior_provenance']
    if Path(behavior['path']).resolve() != args.provenance.resolve() or behavior['sha256'] != old.file_sha256(args.provenance):
        raise ValueError('Original genuine behavior provenance link differs')
    decision = json.loads(Path(links['engineering_decision']['path']).read_text())
    expected = runtime_contract(args)
    if (decision.get('kind') != 'genuine_K6_minibatch_engineering_decision_v28'
        or decision.get('engineering_cycle_authorized') is not True
        or decision.get('canonical_matched_policy_qualified') is not False
        or decision.get('finite_initial_mismatch_recorded_and_accepted') is not True
        or decision.get('runtime_contract') != expected
        or decision.get('minibatch_scope_authorized') is not True):
        raise ValueError('Explicit matching engineering decision is required')
    capacity = json.loads(Path(links['backward32k']['path']).read_text())
    if (capacity.get('kind') != 'genuine_K6_engineering_backward32k_prerequisite_v26'
        or capacity.get('status') != 'pass' or capacity.get('actual_full_model_backward') is not True
        or capacity.get('combined_tokens') != 32768 or capacity.get('ranks') != list(range(6))
        or capacity.get('optimizer_steps') != 0 or capacity.get('policy_factory') != 'qat_bf16_recomputed_policy_v25'):
        raise ValueError('Actual matching factory25 full32768 backward proof required')
    sampling = links['minibatch_sampling']
    if Path(sampling['path']).resolve() != SELECTION_RECORD.resolve() or sampling['sha256'] != SELECTION_SHA:
        raise ValueError('Exact complete-call sampling evidence required')
    _ACTIVE_ENGINEERING = {'output':str(args.output.resolve()), 'runtime_contract':expected,
        'source_sha256':record['source_sha256'], 'decision':links['engineering_decision'],
        'behavior':behavior, 'sampling':sampling}
    return record


def ratio_statistics(current, behavior, advantages, recorded_ratios=None):
    """CPU or CUDA tensor statistics; the unchanged loss uses this same clamp."""
    current, behavior = current.float(), behavior.float()
    drift = current-behavior
    if not bool(torch.isfinite(current).all() and torch.isfinite(behavior).all() and torch.isfinite(drift).all()):
        raise RuntimeError('Nonfinite engineering action probabilities')
    ratio = drift.clamp(-20,20).exp() if recorded_ratios is None else recorded_ratios.float()
    if not bool(torch.isfinite(ratio).all()) or not torch.allclose(ratio,drift.clamp(-20,20).exp(),rtol=1e-6,atol=0):
        raise RuntimeError('Recorded finite clamped ratios differ')
    positive, negative = advantages > 0, advantages < 0
    counts = torch.stack([(drift < -20).sum(), (drift > 20).sum(),
        (ratio < .8).sum(), (ratio > 1.2).sum(), positive.sum(), negative.sum(),
        ((ratio < .8)&positive).sum(), ((ratio > 1.2)&positive).sum(),
        ((ratio < .8)&negative).sum(), ((ratio > 1.2)&negative).sum(),
        (((ratio > 1.2)&positive)|((ratio < .8)&negative)).sum()]).double()
    extrema = torch.stack([drift.min(),drift.max(),ratio.min(),ratio.max()]).double()
    return drift, counts, extrema


def audit_rollout_parity(policy, schedule, device):
    if _ACTIVE_ENGINEERING is None: raise RuntimeError('Engineering admission must precede audit')
    rank = dist.get_rank(); was_training = policy.training; policy.eval()
    raw, current_all, behavior_all, advantage_all = [], [], [], []
    try:
        with torch.no_grad():
            for round_index, (rollout, segment, advantage, real) in enumerate(schedule):
                ids = torch.tensor(segment.input_ids,dtype=torch.long,device=device)
                positions = torch.tensor([i for i,a in enumerate(segment.action_mask) if a],dtype=torch.long,device=device)
                hidden = policy(ids.unsqueeze(0)).squeeze(0)
                scores = old.resum.selected_logprobs(hidden,policy.lm_head,ids,positions,
                    chunk_size=128,softcap=policy.config.final_logit_softcapping).float()
                expected = torch.tensor([segment.old_logprobs[i] for i in positions.tolist()],dtype=torch.float32,device=device)
                finite=torch.tensor(int(bool(torch.isfinite(scores).all() and torch.isfinite(expected).all()
                    and torch.isfinite(scores-expected).all())),device=device)
                dist.all_reduce(finite,op=dist.ReduceOp.MIN)
                if not finite.item():raise RuntimeError('Nonfinite engineering audit score')
                if real:
                    current_all.append(scores.detach().cpu());behavior_all.append(expected.cpu())
                    advantage_all.append(torch.full_like(scores.detach().cpu(),advantage))
                    raw.append({'rollout_id':rollout.rollout_id,'segment_index':next(i for i,s in enumerate(rollout.segments) if s is segment),
                        'positions':positions.cpu().tolist(),'current_logprobs':scores.cpu().tolist(),
                        'behavior_logprobs':expected.cpu().tolist(),
                        'clamped_ratios':(scores-expected).clamp(-20,20).exp().cpu().tolist(),'advantage':advantage,
                        'original_advantage':_ORIGINAL_ADVANTAGES[(rollout.task_id,rollout.rollout_id)],
                        'inverse_sampling_weight':len(rollout.segments), 'sampling_probability':1/len(rollout.segments),
                        'original_rollout_action_count':rollout.action_count, 'original_rollout_segment_count':len(rollout.segments),
                        'reward':rollout.reward})
                print(json.dumps({'event':'engineering_initial_audit_round_complete','rank':rank,'round':round_index+1,'rounds':len(schedule),'real':real}),flush=True)
                del hidden,scores,expected,ids,positions
    finally: policy.train(was_training)
    current, behavior, advantages = [torch.cat(parts).to(device) for parts in (current_all,behavior_all,advantage_all)]
    drift, counts, extrema = ratio_statistics(current,behavior,advantages)
    totals = torch.tensor([drift.abs().double().sum().item(),drift.numel(),len(raw),drift.double().sum().item()],dtype=torch.float64,device=device)
    maximum = drift.abs().double().max()
    dist.all_reduce(totals);dist.all_reduce(counts);dist.all_reduce(maximum,op=dist.ReduceOp.MAX)
    lows=extrema[[0,2]].clone();highs=extrema[[1,3]].clone()
    dist.all_reduce(lows,op=dist.ReduceOp.MIN);dist.all_reduce(highs,op=dist.ReduceOp.MAX)
    if int(totals[1]) != 1867 or int(totals[2]) != 6:
        raise RuntimeError('Exactly1867actions/6 selected complete segments required before minibatch step')
    mean,max_error = float(totals[0]/totals[1]),float(maximum)
    names=('log_ratio_below_minus20','log_ratio_above20','ratio_below_point8','ratio_above1point2',
        'positive_advantage_actions','negative_advantage_actions','positive_below_point8',
        'positive_above1point2','negative_below_point8','negative_above1point2','active_PPO_clipped_actions')
    metrics={name:int(value) for name,value in zip(names,counts.tolist())}
    metrics.update({name+'_fraction':value/1867 for name,value in list(metrics.items())})
    receipt={'schema_version':1,'kind':'genuine_K6_minibatch_engineering_initial_action_audit_rank_v28','rank':rank,
        **_ACTIVE_ENGINEERING,'raw_segments':raw,'canonical_matched_policy_qualified':False}
    folder=Path(_ACTIVE_ENGINEERING['output']).parent/'initial_behavior_audit'
    folder.mkdir(exist_ok=True)
    path=folder/f'audit-rank{rank}.json'
    with path.open('x') as stream:stream.write(json.dumps(receipt,indent=2));stream.write('\n')
    print(json.dumps({'event':'engineering_initial_audit_rank_receipt_written','rank':rank,'actions':current.numel(),'path':str(path)}),flush=True)
    linked={'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
    links=[None]*6;dist.all_gather_object(links,linked);dist.barrier()
    return {'kind':'genuine_K6_minibatch_engineering_initial_action_audit_v28','scope':'all real actions of exactly6 fixed uniformly sampled complete original segments',
        'actions':1867,'segments':6, 'original_prepared_actions':44754, 'original_prepared_segments':130,
        'sampling_seed':2026100301, 'sampling_record_sha256':SELECTION_SHA, 'prior_full130_audit_borrowed_as_pass':False,'mean_abs_error':mean,'max_abs_error':max_error,
        'mean_limit':.02,'max_limit':.10,'strict_mean_passed':mean<=.02,'strict_max_passed':max_error<=.10,
        'strict_actor_learner_parity_passed':mean<=.02 and max_error<=.10,
        'canonical_matched_policy_qualified':False,'finite_scores':True,
        'mean_signed_log_ratio':float(totals[3]/totals[1]),'minimum_signed_log_ratio':float(lows[0]),
        'maximum_signed_log_ratio':float(highs[0]),'minimum_clamped_ratio':float(lows[1]),
        'maximum_clamped_ratio':float(highs[1]),'ratio_statistics':metrics,
        'audit_receipts':{str(i):link for i,link in enumerate(links)},'engineering_decision':_ACTIVE_ENGINEERING['decision']}


_observational_backward_segment = backward_segment
_BACKWARD_ROUND = 0


def backward_segment(*args, **kwargs):
    global _BACKWARD_ROUND
    started = time.monotonic()
    value = _observational_backward_segment(*args, **kwargs)
    _BACKWARD_ROUND += 1
    print(json.dumps({'event':'engineering_backward_round_complete', 'rank':dist.get_rank(),
        'round':_BACKWARD_ROUND, 'elapsed_seconds':time.monotonic()-started}), flush=True)
    return value



SELECTION_RECORD = ROOT/'grpo_workstation_lab/reports/genuine_K6_minibatch28_selection_CPU_v1.json'
SELECTION_SHA = '91427e234a721855af9478ba3e33eca52af5a8afb979ee93940d8cb8f2b8efae'
_ORIGINAL_ADVANTAGES = None


def selected_complete_calls(rollouts):
    import random
    if old.file_sha256(SELECTION_RECORD) != SELECTION_SHA:
        raise ValueError('Frozen genuine complete-call selection changed')
    selection = json.loads(SELECTION_RECORD.read_text())
    if len(rollouts) != 6 or sum(len(r.segments) for r in rollouts) != 130 or sum(r.action_count for r in rollouts) != 44754:
        raise ValueError('Original full130 genuine rollout scope required')
    rng = random.Random(2026100301)
    result = []
    for rank,(rollout,row) in enumerate(zip(rollouts,selection['selected'])):
        index = rng.randrange(len(rollout.segments)); segment = rollout.segments[index]
        digest = hashlib.sha256(json.dumps(list(segment.input_ids),separators=(',',':')).encode()).hexdigest()
        if (row['rank'] != rank or row['rollout_id'] != rollout.rollout_id or row['task_id'] != rollout.task_id
            or row['segment_index'] != index or row['original_segment_count'] != len(rollout.segments)
            or row['original_action_denominator'] != rollout.action_count or row['reward'] != rollout.reward
            or row['selected_input_ids_sha256'] != digest or row['selected_action_count'] != segment.action_count
            or row['selected_positions'] != [i for i,a in enumerate(segment.action_mask) if a]):
            raise ValueError('Complete original call/denominator/reward selection differs')
        result.append((rollout,segment,index))
    return result


def serialized_segment_schedule(rollouts,advantages,*,rank,world_size):
    global _ORIGINAL_ADVANTAGES
    if world_size != 6 or not 0 <= rank < 6:raise ValueError('Exactly6 valid minibatch ranks required')
    _ORIGINAL_ADVANTAGES = dict(advantages)
    rollout,segment,_ = selected_complete_calls(rollouts)[rank]
    return [(rollout,segment,advantages[(rollout.task_id,rollout.rollout_id)]*len(rollout.segments),True)]


_base_runtime_contract = runtime_contract


def runtime_contract(args):
    result = _base_runtime_contract(args)
    selection = json.loads(SELECTION_RECORD.read_text())
    if (old.file_sha256(SELECTION_RECORD) != SELECTION_SHA or result['prepared_sha256'] != selection['full_prepared_sha256']
        or result['provenance_sha256'] != selection['full_provenance_sha256']):
        raise ValueError('Original immutable prepared/provenance sampling source differs')
    return {**result,'sampling_record_sha256':SELECTION_SHA,'selected_segment_indices':[row['segment_index'] for row in selection['selected']],
        'original_segment_counts':[row['original_segment_count'] for row in selection['selected']],
        'original_action_denominators':[row['original_action_denominator'] for row in selection['selected']],
        'maximum_selected_segment_tokens':13003}

if __name__=='__main__':main()
