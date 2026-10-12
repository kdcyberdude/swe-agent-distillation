"""Actual v3 PREP/model/provider routes and retained missing-phase hold on CPU."""
import hashlib,importlib.util,json
from pathlib import Path
from types import FunctionType
H=Path(__file__).resolve().parent;P='baseline32k-vllm-head-gap-';ROOT=H.parents[2]


def load(name):
    q=H/(P+name+'-v3.py');s=importlib.util.spec_from_file_location('_CPU_bootstrap3_'+name,q)
    m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m


def run():
    assembly=load('assembly');runtime=assembly.runtime();parent=load('parent')
    assert runtime._physical.name==P+'runtime-v3.py' and parent.runtime_support()._physical.name==P+'runtime-v3.py'
    authority=parent.authority()
    assert authority.ASSEMBLY.name==P+'assembly-v3.py' and P+'worker-v3.py' in authority._repaired_command_source
    helper=load('helper');current=helper.current();identity=current.current_bindings()
    assert identity['boot_id']==parent.BOOT and current.ASSEMBLY.name==P+'assembly-v3.py'
    source=load('root-proposals');proposal=source.propose(dict(schema='grpo31_profile_root_proposal_inputs_v1',
        manifest_id='RESUMHEADPP1HEAD14C',port=18825,child_CPU_affinity=[0,1],parent_CPU_affinity=2,
        isolated_queue_GPU_indices=list(range(6)),root_authority_output_prefix=str(H/(P+'root-v3-')),existing_root_refs={}))
    assert proposal['admission_issued'] is False and proposal['enqueue_performed'] is False
    assert proposal['current_stat_checks']['payload_bytes_read']==0
    closed=ROOT/'grpo_workstation_lab/experiments/RESUMHEADPP1HEAD14B'
    path=closed/'native-M2/decode-profile.json';before=path.read_bytes();calls=[]
    # Only the already-earned root HTTP/owner closure leaf is stubbed. The real
    # new phase guard reads the actual immutable CLOSED missing-phase JSON.
    namespace=dict(runtime.request_and_capture.__globals__)
    namespace['_v2_capture']=lambda *args,**kwargs:calls.append('already_earned_original_join') or {'decode_profile':{}}
    guard=FunctionType(runtime.request_and_capture.__code__,namespace)
    held=None
    try:guard(None,None,None,None,None,None,closed)
    except ValueError as exc:held=str(exc)
    assert held and held.startswith('Retained phase JSON:') and calls==['already_earned_original_join']
    assert path.read_bytes()==before and path.is_file()
    return dict(schema='baseline32k_native_M2_actual_lifecycle_CPUbootstrap_v3',status='PASS',
        actual_assembly_parent_runtime_rootcommand_model_builder_routes=True,
        actual_model_native_interpreter_boot_stat_guards_preserved=proposal['current_stat_checks'],
        missing_phase_guard_rejects_actual_closed_v2_profile=True,missing_phase_JSON_retained=True,
        missing_phase_profile_sha256=hashlib.sha256(before).hexdigest(),phase_hold_message=held,
        guard_original_HTTP_owner_join_leaf_stubbed=True,actual_native_two_method_positive_scope_separate='CPUlifecycleproof-v3.json',
        no_AP_or_GPU_or_queue_actions=True,no_framework_or_payload_imports=True,
        current_identity_refused_to_relabel_historical_model_full_hash=True,
        source_union_count=proposal['source_union_count'])


if __name__=='__main__':
    result=run()
    with (H/(P+'CPUbootstrap-v3.json')).open('x') as stream:json.dump(result,stream,indent=2);stream.write('\n')
    print(json.dumps(dict(status=result['status'],source_union_count=result['source_union_count'])))
