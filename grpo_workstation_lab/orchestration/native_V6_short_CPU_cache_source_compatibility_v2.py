"""Frozen BASE equality and exact current-p2/group3 geometry remain separate."""
import ast
import inspect
from types import FunctionType

import native_V6_short_CPU_cache_source_compatibility_v1 as _geometry_profile_v1
for name,value in _geometry_profile_v1.__dict__.items():
    if not name.startswith('__'):globals()[name]=value
for name,value in _geometry_profile_v1.__dict__.items():
    if isinstance(value,FunctionType) and value.__globals__ is _geometry_profile_v1.__dict__:
        bound=FunctionType(value.__code__,globals(),value.__name__,value.__defaults__,value.__closure__)
        bound.__kwdefaults__=value.__kwdefaults__;globals()[name]=bound
import launch_V6_nonzero_short_combined_capacity_parent_v2 as witness

PACKET=LEARNER_PACKET=LAB/'reports/resum_V6_earned_current_geometry_v1_CPU_candidate.json'
BASE_MAX_COMBINED,BASE_MAX_ACTIONS=8767,2032
MAX_COMBINED,MAX_ACTIONS=16384,8192
WITNESS_PACKET_SHA='dd37331d50169f26372ad0784533aeef7bde00152d901354fdc8d9617461f993'
P2_FRESH_RESUME={'path':str(LAB/'reports/actual_second_native_update_export_fresh_resume_v1.json'),
    'sha256':'40a8d65722f716cf8e34b2ee82d92f7d25c7e0d3753bc1f462c0cb8bb01e5019'}


def group_links(args):
    return {name:{'path':str(Path(getattr(args,attribute)).resolve()),'sha256':sha(Path(getattr(args,attribute)))}
        for name,attribute in (('prepared_rollouts','rollouts'),('provenance','provenance'),('native_current_values','native_current_values'))}


def verify_nonzero_capacity(row,state):
    proof=row['actual_current_capacity_witness']
    legacy_gate.proof.require(set(proof)=={'manifest','terminal'},'Exact existing capacity manifest and ROOT terminal links required')
    manifest=checked(proof['manifest'])
    legacy_gate.proof.require(manifest['capacity_CPU_packet']=={'path':str(witness.PACKET),'sha256':WITNESS_PACKET_SHA},
        'Past capacity must retain its immutable514 source; future source cannot relabel it')
    actual=witness.verify_actual_capacity(Path(proof['manifest']['path']),proof['terminal'])
    legacy_gate.proof.require(actual['manifest']==manifest and manifest['qualified_current_policy']==state
        and state['version']=='native-p2' and manifest['actual_earned_BASE_combined_qualification']==row['actual_BASE_profile_qualification']
        and manifest['native_storage_profile']==PROFILE and manifest['whole_CPU_cache_enabled'] is True
        and manifest['short_local_head8_enabled'] is True and manifest['COMMON_deterministic_algorithms'] is True
        and manifest['COMMON_warn_only'] is False and manifest['CUBLAS_WORKSPACE_CONFIG']==':4096:8',
        'Only actual same-state p2 combined COMMON witness qualifies current geometry')
    exported=checked(manifest['current_export_training_state']);directory=Path(manifest['current_export_training_state']['path']).parent
    legacy_gate.proof.require(exported['policy_version']==state['version'] and exported['adapter_sha256']==state['checkpoint']
        and exported['updates_completed']==2 and exported['base_sha256']==adapter.BASE_SHA,
        'Current p2 bytes and actual saved count2 are independent of group iteration3')
    legacy_resume(directory,state['version'],state['checkpoint'],adapter.BASE_SHA,'0'*64)
    expected={name:{'path':manifest[field],'sha256':manifest['source_sha256'][str(Path(manifest[field]).relative_to(ROOT))]}
        for name,field in (('prepared_rollouts','benchmark_prepared_rollouts'),('provenance','benchmark_provenance'),
            ('native_current_values','benchmark_native_current_values'))}
    legacy_gate.proof.require(row['qualified_group']==expected,'Actual capacity must bind this exact complete original group')
    group_manifest=load(Path(expected['provenance']['path']).parent/'manifest.json')
    legacy_gate.proof.require(group_manifest['partition']=='train' and group_manifest['iteration']==3,
        'Only matching current p2 fresh group3 is qualified')
    legacy_gate.proof.require(row['actual_current_export_fresh_resume']==P2_FRESH_RESUME,
        'Only the actual immutable p2 all6 fresh resume receipt qualifies this narrow current-state witness')
    resume=checked(row['actual_current_export_fresh_resume'])
    legacy_gate.proof.require(resume['kind']=='ROOT_actual_second_native_update_export_fresh_resume_v1'
        and resume['status']=='pass' and resume['current_boot_id']==current_boot() and resume['all6_fresh_resume_exact'] is True
        and resume['fresh_resume_optimizer_steps']==0 and resume['campaign_optimizer_updates_complete']==2
        and resume['export']==str(directory) and resume['adapter_tensor_sha256']==state['checkpoint']
        and resume['policy_version']==state['version'],'Actual current p2 full6 fresh state resume required')
    for relative,digest in resume['source_and_raw_proofs'].items():
        legacy_gate.proof.require(sha(ROOT/relative)==digest,'Actual p2 full6 resume proof changed')
    bounds={'maximum_combined_tokens':actual['actual_maximum_combined_tokens'],
        'maximum_action_tokens':actual['actual_maximum_action_tokens']}
    legacy_gate.proof.require(0<bounds['maximum_combined_tokens']<=MAX_COMBINED
        and 0<bounds['maximum_action_tokens']<=MAX_ACTIONS,'Actual current capacity exceeds original short backend limits')
    raw=actual['all6_raw_rank_results'];peaks=[]
    for item in raw.values():
        admission=item['branches']['whole_cpu_cache_short_local_head8']['cache_memory_admission']
        legacy_gate.proof.require(admission['same_unit_baseline_memory_peak_bytes']==item['actual_pre_cache_unit_memory_peak_bytes']
            and admission['whole_CPU_cache_memory_eligible'] is True and admission['additional_six_private_full_caches_bytes']==6*FULL_CPU_BYTES
            and admission['counterfactual_peak_upper_bound_bytes']==admission['same_unit_baseline_memory_peak_bytes']+6*FULL_CPU_BYTES
            and admission['counterfactual_peak_upper_bound_bytes']<=PEAK_BYTES
            and admission['host_MemAvailable_bytes']>=6*FULL_CPU_BYTES+RESERVE_BYTES
            and admission['actual_owner_invocation_id']==actual['owner']['invocation_id'],
            'Actual completed same-unit COMMON baseline and collective before-cache numeric admission required')
        peaks.append(admission['same_unit_baseline_memory_peak_bytes'])
    baseline=max(peaks)
    peak=actual['actual_pre_retirement_closure']['actual_memory']['peak_bytes']
    legacy_gate.proof.require(0<baseline<=peak<=PEAK_BYTES and baseline+6*FULL_CPU_BYTES<=PEAK_BYTES,
        'Actual completed COMMON baseline plus all6 private caches must fit160GiB')
    return {**bounds,'actual_baseline_unit_memory_peak_bytes':baseline,'actual_candidate_unit_memory_peak_bytes':peak,
        'actual_cgroup_memory_max_bytes':PEAK_BYTES+RESERVE_BYTES,'admitted_fresh_load_highwater_bytes':baseline}


def qualification_gate(spec):
    row=checked(spec)
    legacy_gate.proof.require(Path(spec['path']).resolve().parent==LAB/'reports'
        and row['kind']==QUALIFICATION_KIND and row['status']=='pass' and row['current_boot_id']==current_boot()
        and row['profile']==PROFILE and row['comparison_tolerance'] is None and row['root_short_cache_execution_qualified'] is True
        and row['production_source_packet']=={'path':str(PACKET),'sha256':sha(PACKET)}
        and row['base_checkpoint_sha256']==adapter.BASE_SHA,'Actual exact current-geometry ROOT qualification required')
    profile_review(row['independent_profile_source_review'])
    base=_geometry_profile_v1.checked(row['actual_BASE_profile_qualification'])
    original=_geometry_profile_v1.qualification_gate(row['actual_BASE_profile_qualification'])
    legacy_gate.proof.require(base['qualified_current_policy']=={'version':'base','checkpoint':BASE_POLICY_CHECKPOINT}
        and original['maximum_combined_tokens']==BASE_MAX_COMBINED and original['maximum_action_tokens']==BASE_MAX_ACTIONS,
        'Immutable earned BASE144 envelope must remain8767/2032')
    qualified=verify_nonzero_capacity(row,row['qualified_current_policy'])
    legacy_gate.proof.require(row['qualified_envelope']=={key:value for key,value in qualified.items()
        if key!='admitted_fresh_load_highwater_bytes'},'Only exact observed current-state bounds and peaks may be returned')
    return qualified


def qualified_state_available(spec,policy,group):
    if not Path(spec['path']).is_file():return False
    row=checked(spec)
    if (row.get('qualified_current_policy')!=policy or row.get('qualified_group')!=group
        or row.get('current_boot_id')!=current_boot() or row.get('status')!='pass'
        or row.get('root_short_cache_execution_qualified') is not True):return False
    qualification_gate(spec)
    return True


_reader_changes={}
for _function_name in ('make_compatibility','verify_actual_export'):
    _reader_tree=ast.parse(inspect.getsource(getattr(_geometry_profile_v1,_function_name)));_reader_count=0
    for node in ast.walk(_reader_tree):
        if isinstance(node,ast.Import):
            for alias in node.names:
                if alias.name=='resum_grpo_training_native_value_v6_short_CPU_cache_v1':
                    alias.name='resum_grpo_training_native_value_v6_short_CPU_cache_v2';_reader_count+=1
    legacy_gate.proof.require(_reader_count==1,'Only exact new learner reader binding may change')
    _reader_changes[_function_name]=_reader_count
    exec(compile(ast.fix_missing_locations(_reader_tree),__file__,'exec'),globals())
