"""Zero-step engineering26 restore; failed canonical parity is retained honestly."""
import ast
import inspect
from types import FunctionType
import k6_restore_only_v25 as canonical
import qatrecomputed_engineering_minibatch_update_v28 as engineering

for name,value in canonical.__dict__.items():
    if not name.startswith('__'):globals()[name]=value
SOURCE_RECORD=engineering.SOURCE_RECORD
for name,value in canonical.__dict__.items():
    if isinstance(value,FunctionType) and value.__globals__ is canonical.__dict__:
        code=value.__code__.replace(co_names=tuple('qatrecomputed_engineering_minibatch_update_v28'
            if n=='qat_recomputed_serial_update_v25' else n for n in value.__code__.co_names))
        bound=FunctionType(code,globals(),value.__name__,value.__defaults__,value.__closure__)
        bound.__kwdefaults__=value.__kwdefaults__;globals()[name]=bound


def require_engineering_report(report,metadata,source,pins,rollouts,audit_reference=None):
    parity=report.get('parity',{})
    require(report.get('optimizer_steps')==1 and report.get('adapter_sha256')==metadata['adapter_sha256']
        and report.get('source_sha256')==source and report.get('contract')==engineering.CONTRACT
        and parity.get('kind')=='genuine_K6_minibatch_engineering_initial_action_audit_v28'
        and parity.get('actions')==1867 and parity.get('segments')==6
        and parity.get('original_prepared_actions')==44754 and parity.get('original_prepared_segments')==130
        and parity.get('sampling_record_sha256')==engineering.SELECTION_SHA
        and parity.get('prior_full130_audit_borrowed_as_pass') is False
        and parity.get('mean_limit')==.02 and parity.get('max_limit')==.10
        and parity.get('finite_scores') is True and parity.get('canonical_matched_policy_qualified') is False
        and math.isfinite(parity.get('mean_abs_error',math.inf))
        and math.isfinite(parity.get('max_abs_error',math.inf))
        and parity.get('strict_mean_passed')==(parity['mean_abs_error']<=.02)
        and parity.get('strict_max_passed')==(parity['max_abs_error']<=.10)
        and parity.get('strict_actor_learner_parity_passed')==
            (parity['mean_abs_error']<=.02 and parity['max_abs_error']<=.10),
        'One engineering step and honest complete finite audit required')
    links=parity.get('audit_receipts',{})
    require(set(links)=={str(i) for i in range(6)},'Allsix immutable initial audit receipts required')
    if audit_reference is not None:require(parity==audit_reference,'Collective engineering audit differs between ranks')
    if report['rank']!=0:
        require(audit_reference is not None,'Rank0 audit reference required');return
    import torch
    expected={(r.rollout_id,i):(r,s) for r,s,i in engineering.selected_complete_calls(rollouts)}
    seen=set();actuals=[];olds=[];advs=[];ratios=[]
    advantages=engineering.old.resum.rollout_advantages(rollouts)
    for rank in range(6):
        link=links[str(rank)];path=controls.pinned(link['path'],pins)
        require(controls.digest(path)==link['sha256'],'Engineering raw audit changed')
        receipt=controls.read_json(path)
        require(receipt.get('kind')=='genuine_K6_minibatch_engineering_initial_action_audit_rank_v28'
            and receipt.get('rank')==rank and receipt.get('source_sha256')==source
            and receipt.get('runtime_contract')==metadata['runtime_contract']
            and receipt.get('canonical_matched_policy_qualified') is False,'Audit provenance differs')
        for row in receipt['raw_segments']:
            key=(row['rollout_id'],row['segment_index'])
            require(key in expected and key not in seen,'Duplicate/unknown genuine audit segment')
            seen.add(key);r,s=expected[key]
            positions=[i for i,a in enumerate(s.action_mask) if a]
            old=torch.tensor([s.old_logprobs[i] for i in positions],dtype=torch.float32)
            actual=torch.tensor(row['current_logprobs'],dtype=torch.float32)
            require(row['positions']==positions and len(actual)==len(old)
                and torch.equal(old,torch.tensor(row['behavior_logprobs'],dtype=torch.float32))
                and row['original_advantage']==advantages[(r.task_id,r.rollout_id)]
                and row['advantage']==advantages[(r.task_id,r.rollout_id)]*len(r.segments)
                and row['inverse_sampling_weight']==len(r.segments) and row['sampling_probability']==1/len(r.segments)
                and row['original_rollout_action_count']==r.action_count and row['original_rollout_segment_count']==len(r.segments)
                and row['reward']==r.reward,'Original complete behavior/actions/reward/weighted advantage changed')
            actuals.append(actual);olds.append(old);advs.append(torch.full_like(actual,row['advantage']))
            ratios.append(torch.tensor(row['clamped_ratios'],dtype=torch.float32))
    require(seen==set(expected),'Exactly6 selected complete genuine audit segments required')
    drift,counts,extrema=engineering.ratio_statistics(torch.cat(actuals),torch.cat(olds),torch.cat(advs),torch.cat(ratios))
    mean=float(drift.abs().double().mean());maximum=float(drift.abs().max())
    require(abs(mean-parity['mean_abs_error'])<=1e-12 and maximum==parity['max_abs_error'],
        'Raw engineering score metrics differ')
    metrics=parity['ratio_statistics']
    names=('log_ratio_below_minus20','log_ratio_above20','ratio_below_point8','ratio_above1point2',
        'positive_advantage_actions','negative_advantage_actions','positive_below_point8',
        'positive_above1point2','negative_below_point8','negative_above1point2','active_PPO_clipped_actions')
    require(all(int(value)==metrics[name] and metrics[name+'_fraction']==int(value)/1867
        for name,value in zip(names,counts.tolist()))
        and abs(float(drift.double().mean())-parity['mean_signed_log_ratio'])<=1e-12
        and extrema.tolist()==[parity['minimum_signed_log_ratio'],parity['maximum_signed_log_ratio'],
            parity['minimum_clamped_ratio'],parity['maximum_clamped_ratio']],
        'Raw ratio/clamp/clipping/signed metrics differ')


# Only the manifest namespace and former strict-parity require are replaced.
_preflight_tree=ast.parse(inspect.getsource(canonical.preflight))
for node in ast.walk(_preflight_tree):
    if isinstance(node,ast.Import):
        for alias in node.names:
            if alias.name.startswith('qat_recomputed_serial_update_'):alias.name='qatrecomputed_engineering_minibatch_update_v28'
    if isinstance(node,ast.Constant) and isinstance(node.value,str):
        node.value={'k6_restore_only_parent_manifest_v1':'k6_minibatch_engineering_restore_only_parent_manifest_v28',
            r'K6RESTOREONLY[0-9]+':r'K6MINIBATCHENGINEERINGRESTOREONLY28'}.get(node.value,node.value)
    if isinstance(node,ast.Expr) and isinstance(node.value,ast.Call) and any(
        isinstance(a,ast.Constant) and a.value=='actual all-rank update and unchanged actor parity proof required'
        for a in node.value.args):
        node.value=ast.parse('require_engineering_report(report,metadata,source,pins,rollouts,audit_reference)').body[0].value
# Keep the original all-six rank identity check independently of the new helper.
_for=next(n for n in ast.walk(_preflight_tree) if isinstance(n,ast.For) and isinstance(n.target,ast.Name) and n.target.id=='rank')
_at=next(i for i,n in enumerate(_for.body) if isinstance(n,ast.Expr) and isinstance(n.value,ast.Call) and isinstance(n.value.func,ast.Name) and n.value.func.id=='require_engineering_report')
_function=_preflight_tree.body[0]
_for_index=_function.body.index(_for)
_function.body.insert(_for_index,ast.parse("audit_reference=controls.read_json(controls.pinned(update/'update-rank0.json',pins))['parity']").body[0])
_for.body.insert(_at,ast.parse("require(report.get('rank')==rank,'Allsix engineering rank identities required')").body[0])
exec(compile(ast.fix_missing_locations(_preflight_tree),__file__,'exec'),globals())

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--manifest',type=Path,required=True)
    run(parser.parse_args().manifest)
