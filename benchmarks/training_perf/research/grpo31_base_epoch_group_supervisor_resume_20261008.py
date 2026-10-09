"""Default-off original seed1 collection, bound to the earned partial BASE group."""
import ast
import copy
import hashlib
from pathlib import Path
import resource

import grpo31_genuine_supervisor_v5_resume_20261008 as prior

PRIOR=Path(prior.__file__).resolve()
if hashlib.sha256(PRIOR.read_bytes()).hexdigest()!='f2ddf407602b206ed539dfc0ff1b1ae6515af8cc61ea2797a8a12de345493fd7':
    raise ValueError('Frozen inspection-safe genuine supervisor changed')
inspection_safe_drain=prior.inspection_safe_drain


def partial_gate(plan):
    spec=plan['prior_partial_group']
    if set(spec)!={'path','sha256','source_admission'}:raise ValueError('Root-bound partial group prerequisite required')
    if prior.d.sha(spec['path'])!=spec['sha256']:raise ValueError('Prior partial BASE group changed')
    authority=spec['source_admission']
    if set(authority)!={'path','sha256'} or prior.d.sha(authority['path'])!=authority['sha256']:
        raise ValueError('Root partial-group source admission changed')
    group=prior.d.read(spec['path'])
    if not (group['schema']=='grpo31_BASE_per_attempt_epoch_group_v1' and group['status']=='PARTIAL_BASE_EPOCH_BINDING_ONLY'
        and group['completed_attempts']==1 and group['pending_attempts']==5 and group['prespecified_seeds']==plan['seeds']
        and group['instance_id']==plan['task']['instance_id'] and group['episodes'][0]['rollout_index']==0
        and group['episodes'][0]['seed']==plan['seeds'][0] and len(group['per_attempt_epochs'])==1
        and group['no_fake_common_epoch'] is True and group['same_attempt_counted_once'] is True
        and group['records'] is None and group['optimizer_admission'] is False
        and group['full_cycle_admission'] is False and group['automatic_promotion'] is False):
        raise ValueError('Only original seed0 once, no missing/duplicate/fake-epoch/optimizer handoff')
    return dict(prior_partial_group=spec,prescribed_attempt_index=1,prescribed_seed=plan['seeds'][1],
        planned_denominator=6,previous_attempts_counted_once=True,future_case_CURRENT_export_required=True,
        no_common_epoch_rebinding=True,optimizer_admission=False)


_tree=copy.deepcopy(prior._tree)
REPLACEMENTS={
    'grpo31-genuine-episode-resume-20261008-preparation-v5.json':'grpo31-base-epoch-group-seed1-resume-20261008-preparation-v1.json',
    'grpo31-genuine-episode-resume-20261008-admitted-plan-v6.json':'grpo31-base-epoch-group-seed1-resume-20261008-admitted-plan-v2.json',
    'grpo31_genuine_episode_entry_v3_resume_20261008':'grpo31_base_epoch_group_episode_resume_20261008'}
SEAMS={name:0 for name in REPLACEMENTS};SEAMS.update(index_manifest=0,index_command=0,index_cleanup=0,partial_gate=0)
for node in ast.walk(_tree):
    if isinstance(node,ast.Constant) and isinstance(node.value,str) and node.value in REPLACEMENTS:
        SEAMS[node.value]+=1;node.value=REPLACEMENTS[node.value]
    if isinstance(node,ast.Import):
        for alias in node.names:
            if alias.name in REPLACEMENTS:SEAMS[alias.name]+=1;alias.name=REPLACEMENTS[alias.name]
    if isinstance(node,ast.keyword) and node.arg=='bounded_attempt_index' and isinstance(node.value,ast.Constant) and node.value.value==0:
        node.value.value=1;SEAMS['index_manifest']+=1
    if isinstance(node,ast.List):
        for index in range(len(node.elts)-1):
            if isinstance(node.elts[index],ast.Constant) and node.elts[index].value=='--index' and isinstance(node.elts[index+1],ast.Constant) and node.elts[index+1].value=='0':
                node.elts[index+1].value='1';SEAMS['index_command']+=1
    if isinstance(node,ast.Subscript) and ast.unparse(node)=="episode_manifest['episodes'][0]":
        node.slice.value=1;SEAMS['index_cleanup']+=1
    if isinstance(node,ast.FunctionDef) and node.name=='execute':
        for index,statement in enumerate(node.body):
            if isinstance(statement,ast.Assign) and ast.unparse(statement).startswith('plan, lease = queue_admission('):
                node.body[index+1:index+1]=ast.parse("partial=partial_gate(plan); d.write(output/'prior-partial-handoff.json',partial)").body
                SEAMS['partial_gate']+=1;break
if any(value!=1 for value in SEAMS.values()):raise ValueError('Exact seed1/earned-partial source seams differ: '+str(SEAMS))
exec(compile(ast.fix_missing_locations(_tree),__file__,'exec'),globals())
