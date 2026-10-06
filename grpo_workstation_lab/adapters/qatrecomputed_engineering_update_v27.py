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
SOURCE_RECORD = ROOT/'grpo_workstation_lab/reports/qatrecomputed_engineering_update_v27_CPU_candidate.json'
ADMISSIONS = ROOT/'grpo_workstation_lab/orchestration/genuine_K6_engineering_admissions_v27.json'
CONTRACT = {**canonical.CONTRACT, 'kind':'genuine_K6_engineering_update_v26',
    'mode':'engineering_diagnostic_only', 'canonical_matched_policy_qualified':False,
    'behavior_probabilities':'unchanged_actual_QATSERVICEV93_captured_raw_logprobs',
    'initial_mismatch_policy':'finite_recorded_no_canonical_parity_qualification'}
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
        replacements = {'recomputed_serial_learner_admissions_v1':'genuine_K6_engineering_admissions_v26',
            'qat_recomputed_serial_update_v1_review':'genuine_K6_engineering_update_v26_review',
            'natural_policy_parity':'genuine_behavior_provenance'}
        if isinstance(node.value,str) and node.value in replacements: node.value = replacements[node.value]
    if isinstance(node, ast.Assign) and any(isinstance(t,ast.Name) and t.id=='needed' for t in node.targets):
        node.value.elts.append(ast.Constant('engineering_decision'))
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
    if (decision.get('kind') != 'genuine_K6_engineering_decision_v26'
        or decision.get('engineering_cycle_authorized') is not True
        or decision.get('canonical_matched_policy_qualified') is not False
        or decision.get('finite_initial_mismatch_recorded_and_accepted') is not True
        or decision.get('runtime_contract') != expected):
        raise ValueError('Explicit matching engineering decision is required')
    capacity = json.loads(Path(links['backward32k']['path']).read_text())
    if (capacity.get('kind') != 'genuine_K6_engineering_backward32k_prerequisite_v26'
        or capacity.get('status') != 'pass' or capacity.get('actual_full_model_backward') is not True
        or capacity.get('combined_tokens') != 32768 or capacity.get('ranks') != list(range(6))
        or capacity.get('optimizer_steps') != 0 or capacity.get('policy_factory') != 'qat_bf16_recomputed_policy_v25'):
        raise ValueError('Actual matching factory25 full32768 backward proof required')
    _ACTIVE_ENGINEERING = {'output':str(args.output.resolve()), 'runtime_contract':expected,
        'source_sha256':record['source_sha256'], 'decision':links['engineering_decision'],
        'behavior':behavior}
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
                        'clamped_ratios':(scores-expected).clamp(-20,20).exp().cpu().tolist(),'advantage':advantage})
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
    if int(totals[1]) != 44754 or int(totals[2]) != 130:
        raise RuntimeError('All44754actions/130segments are required before engineering step')
    mean,max_error = float(totals[0]/totals[1]),float(maximum)
    names=('log_ratio_below_minus20','log_ratio_above20','ratio_below_point8','ratio_above1point2',
        'positive_advantage_actions','negative_advantage_actions','positive_below_point8',
        'positive_above1point2','negative_below_point8','negative_above1point2','active_PPO_clipped_actions')
    metrics={name:int(value) for name,value in zip(names,counts.tolist())}
    metrics.update({name+'_fraction':value/44754 for name,value in list(metrics.items())})
    receipt={'schema_version':1,'kind':'genuine_K6_engineering_initial_action_audit_rank_v26','rank':rank,
        **_ACTIVE_ENGINEERING,'raw_segments':raw,'canonical_matched_policy_qualified':False}
    folder=Path(_ACTIVE_ENGINEERING['output']).parent/'initial_behavior_audit'
    folder.mkdir(exist_ok=True)
    path=folder/f'audit-rank{rank}.json'
    with path.open('x') as stream:stream.write(json.dumps(receipt,indent=2));stream.write('\n')
    print(json.dumps({'event':'engineering_initial_audit_rank_receipt_written','rank':rank,'actions':current.numel(),'path':str(path)}),flush=True)
    linked={'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
    links=[None]*6;dist.all_gather_object(links,linked);dist.barrier()
    return {'kind':'genuine_K6_engineering_initial_action_audit_v26','scope':'all real actions, all prepared segments',
        'actions':44754,'segments':130,'mean_abs_error':mean,'max_abs_error':max_error,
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


if __name__=='__main__':main()
