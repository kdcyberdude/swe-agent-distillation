"""Largest original calls in an exact current V6 group; isolated zero-step proof."""
import ast
import copy
from types import FunctionType, SimpleNamespace

import qat_native_marlin_short_CPU_cache_partial_comparison_v1 as partial
import qat_native_marlin_short_CPU_cache_comparison_v1 as storage_comparison
import resum_grpo_training_native_value_v6 as learner
from short_local_head8_six_call_comparison_v1 import attention_scope

storage, planner, require_replicated_head = partial.storage, partial.planner, partial.require_replicated_head
MAX_COMBINED, MAX_ACTIONS = 16384, 8192
BRANCHES=('baseline','whole_cpu_cache_short_local_head8')


def factory25_scope():return learner.full_precision_bf16_reduction()


def selected_schedule(rollouts,advantages,rank):
    original=learner.serialized_segment_schedule(rollouts,advantages,rank=rank,world_size=6)
    real=[(index,entry) for index,entry in enumerate(original) if entry[3]]
    if not real:raise ValueError('Every original rank must have a real capacity call')
    combined=max(real,key=lambda row:(len(row[1][1].input_ids),-row[0]))
    actions=max(real,key=lambda row:(sum(row[1][1].action_mask),-row[0]))
    if actions[0]!=combined[0]:return [combined[1],actions[1]]
    rollout,segment,_,_=combined[1]
    padding=learner.old.resum.Segment(segment.input_ids[:2],(False,True),(None,0.),segment.resum_segment_index)
    return [combined[1],(rollout,padding,0.,False)]


def selected_keys(inputs):
    keys=[learner.call_key(rollout,segment) for rank in range(6)
        for rollout,segment,_,real in selected_schedule(inputs['rollouts'],inputs['advantages'],rank) if real]
    if None in keys or len(keys)!=len(set(keys)) or not 6<=len(keys)<=12:
        raise ValueError('Disjoint original-rank geometry selection must retain6..12 real calls')
    return set(keys)


def prepare(prepared,provenance,native_current,checkpoint):
    learner.configure_policy_factory('qat_bf16_recomputed_policy_v25')
    records=learner.plain_json.loads(prepared.read_text())
    proof=learner.verify_preparation(prepared,provenance,records[0]['base_checkpoint_sha256'])
    rollouts=learner.validate_rollouts(prepared,records[0]['policy_version'],proof['source_model_sha256'],32768)
    group=learner.checked_link(proof['complete_group_binding'])
    manifest=learner.checked_link({'path':str(provenance.parent/'manifest.json'),'sha256':group['manifest_sha256']})
    metadata=learner.verify_resume(checkpoint,records[0]['policy_version'],records[0]['policy_checkpoint'],
        proof['source_model_sha256'],learner.old.file_sha256(prepared))
    if (manifest['partition']!='train' or manifest['iteration']!=3
        or metadata['updates_completed']!=2 or metadata['policy_version']!='native-p2'
        or records[0]['policy_version']!=metadata['policy_version']
        or records[0]['policy_checkpoint']!=metadata['adapter_sha256']
        or metadata['contract']!=learner.CONTRACT or metadata['source_sha256']!=learner.plain_json.loads(learner.SOURCE_RECORD.read_text())['source_sha256']):
        raise ValueError('Actual original V6 nonzero export and matching fresh next-group policy required')
    advantages=learner.old.resum.rollout_advantages(rollouts)
    if not any(advantages.values()):return {'zero_variance':True,'optimizer_steps':0,'production_admission':False}
    learner.verify_native_values(native_current)
    plan=planner.plan(records,learner._NATIVE_VALUES,learner._GROUP['denominators'],learner._GROUP['interval_count'],advantages)
    inputs={'plan':plan,'rollouts':rollouts,'advantages':advantages,'checkpoint':checkpoint,
        'checkpoint_metadata':metadata,'prepared_sha256':learner.old.file_sha256(prepared),'prepared_path':prepared,
        'native_current_path':native_current,'native_current_sha256':learner.old.file_sha256(native_current),
        'zero_variance':False,'optimizer_steps':0,'production_admission':False,'group_iteration':manifest['iteration']}
    inputs['cache_active_segments']=[segment for rank in range(6)
        for _,segment,_,real in selected_schedule(rollouts,advantages,rank) if real]
    inputs['cache_selected_keys']=selected_keys(inputs)
    bounds=storage.workload_bounds(inputs)
    if bounds['maximum_combined_tokens']>MAX_COMBINED or bounds['maximum_action_tokens']>MAX_ACTIONS:
        raise ValueError('Bounded capacity witness cannot qualify long/large-action inputs')
    return inputs


# The reviewed partial core retains the complete native map/audit/denominators,
# exact backward_segment, collective finite guards and no-step disarming.
_partial_tree=copy.deepcopy(partial._tree)
_partial_tree.body[0].name='_capacity_backward'
_core_changes={'learner':0,'step_counter':0}
for node in ast.walk(_partial_tree):
    if isinstance(node,ast.Import):
        for alias in node.names:
            if alias.name=='resum_grpo_training_native_value_v4':
                alias.name='resum_grpo_training_native_value_v6';_core_changes['learner']+=1
    if isinstance(node,ast.Dict):
        for index,key in enumerate(node.keys):
            if isinstance(key,ast.Constant) and key.value=='checkpoint_updates_completed':
                node.values[index]=ast.parse("inputs['checkpoint_metadata']['updates_completed']",mode='eval').body
                _core_changes['step_counter']+=1
_capacity_globals={**partial.__dict__,**globals()}
exec(compile(ast.fix_missing_locations(_partial_tree),__file__,'exec'),_capacity_globals)
_capacity_backward=_capacity_globals['_capacity_backward']
if _core_changes!={'learner':1,'step_counter':1}:raise ValueError('Exact inherited partial core changed')


def partial_baseline_branch(policy,optimizer,inputs,device,audit_directory,source_pins,branch):
    if branch!='baseline' or selected_keys(inputs)!=inputs['cache_selected_keys']:
        raise ValueError('Immutable geometry-selected original calls required')
    with factory25_scope():result=_capacity_backward(policy,optimizer,inputs,device,audit_directory,source_pins)
    expected=[]
    import torch
    for rollout,segment,advantage,real in selected_schedule(inputs['rollouts'],inputs['advantages'],result['rank']):
        if not real:expected.append(0.);continue
        key=learner.call_key(rollout,segment)
        current=torch.tensor(learner._NATIVE_VALUES[key],dtype=torch.float32,device=device)
        behavior=torch.tensor([value for value,active in zip(segment.old_logprobs,segment.action_mask) if active],dtype=torch.float32,device=device)
        denominator=learner._GROUP['denominators'][(rollout.task_id,rollout.rollout_id,segment.resum_segment_index)]
        term=learner.old.resum.clipped_grpo_loss(current,behavior,advantage,clip_epsilon=.2)/(denominator*learner._GROUP['interval_count'])
        expected.append(term.item())
    if result['losses']!=expected:raise ValueError('Original complete-group native loss terms changed')
    return {**result,'selected_original_calls':len(inputs['cache_selected_keys']),'selected_call_keys':sorted(inputs['cache_selected_keys']),
        'original_group_calls':inputs['plan']['original_calls'],'original_native_objective_loss_exact':True,
        'partial_workload':True,'complete_group_backward':False,'complete_cycle_verified':False,'production_admission':False}


_storage_tree=ast.parse(__import__('inspect').getsource(storage_comparison.run_branch))
_storage_tree.body[0].name='_storage_branch'
_storage_changes=0
for node in ast.walk(_storage_tree):
    if isinstance(node,ast.Import):
        for alias in node.names:
            if alias.name=='resum_grpo_training_native_value_v4':alias.name='resum_grpo_training_native_value_v6';_storage_changes+=1
_storage_globals={**storage_comparison.__dict__,**globals(),'original':SimpleNamespace(run_branch=partial_baseline_branch)}
exec(compile(ast.fix_missing_locations(_storage_tree),__file__,'exec'),_storage_globals)
_storage_branch=_storage_globals['_storage_branch']
if _storage_changes!=1:raise ValueError('Exact reviewed storage comparison learner import changed')


def run_branch(policy,optimizer,inputs,device,audit_directory,source_pins,branch):
    if branch not in BRANCHES:raise ValueError('One COMMON baseline and one combined capacity branch required')
    with attention_scope(policy,'baseline' if branch=='baseline' else 'short_local_head8'):
        result=_storage_branch(policy,optimizer,inputs,device,audit_directory,source_pins,
            'baseline' if branch=='baseline' else 'whole_cpu_cache')
    configs=[policy.config,*[layer.self_attn.config for layer in policy.text_model.layers]]
    if not all(config._attn_implementation=='gemma_tiled_efficient_training_v8' for config in configs):
        raise ValueError('Original attention configs must close after capacity branch')
    if branch!='baseline' and not (result['all240_packed_buffers_match_baseline']
        and result['all_original_call_selected_forward_outputs_exact_equal']
        and result['original_native_objective_loss_exact']):
        raise ValueError('All packed bytes and original selected native objective forwards must be exact')
    return {**result,'branch':branch,'attention_backend':'gemma_tiled_efficient_training_v8' if branch=='baseline' else 'gemma_short_local_head8_attention_v1',
        'attention_config_restored_to_original_V8':True,'capacity_witness_only':True,'complete_group_backward':False,
        'full_K6_speed_qualification':False,'end_to_end_half_elapsed_verified':False}
