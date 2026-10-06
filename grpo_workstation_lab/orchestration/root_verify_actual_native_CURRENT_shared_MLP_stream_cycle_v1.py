"""ROOT-only closed CURRENT pair reader; default performs no payload/live reads."""
import argparse
from datetime import datetime
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import time
from types import FunctionType

LAB=Path(__file__).resolve().parents[1]
ROOT=LAB.parent
PACKET={'path':str(LAB/'reports/native_CURRENT_shared_MLP_stream_v1_CPU_candidate.json'),
    'sha256':'668b9d14d6b0d67e4c6986663f34bcb50a57cb89c33251a16e30c2e85316cb46'}
RANKS=set(map(str,range(6)))
COMMON={'COMMON_deterministic_algorithms':True,'COMMON_warn_only':False,'CUBLAS_WORKSPACE_CONFIG':':4096:8'}
CLOSE_HELPER={'path':str(LAB/'orchestration/root_close_native_CURRENT_shared_MLP_stream_cycle_v1.py'),
    'sha256':'2f5c5b0c678da31e98b010aed21818ae2cd183bdfbde69284598ce5212d1abe0'}
FRESH_HELPER={'path':str(LAB/'orchestration/root_close_native_CURRENT_original_factory_fresh_v2.py'),
    'sha256':'1ae1812ac8b8475d9228e9cc73113a0a83a8885f08269a525d88349718ca0b20'}
FRESH_ORIGINAL_HELPER={'path':str(LAB/'orchestration/root_close_native_CURRENT_original_factory_fresh_v1.py'),
    'sha256':'e6de8db409891f873d98fe767308a2c012a80aa27911c9ace019334f8ab7e53b'}


def require(value,message):
    if not value: raise ValueError(message)


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda:handle.read(2**20),b''): digest.update(chunk)
    return digest.hexdigest()


def checked(spec):
    require(set(spec)=={'path','sha256'},'Exact typed path/SHA required')
    path=Path(spec['path']).resolve()
    require(path.is_relative_to(LAB) and sha(path)==spec['sha256'],'Exact local immutable evidence required')
    return json.loads(path.read_text())


def elapsed(launch,fresh,anchors):
    begin=datetime.fromisoformat(launch['start_UTC'])
    end=datetime.fromisoformat(fresh['end_UTC'])
    require(begin.utcoffset() is not None and end.utcoffset() is not None,'Timezone-aware actual UTC anchors required')
    seconds=(end-begin).total_seconds()
    require(math.isfinite(seconds) and seconds>0,'Positive full controller-through-fresh elapsed required')
    start_anchor=launch.get('phase_start_clock_anchor')
    if start_anchor is not None:
        require(start_anchor['UTC']==launch['start_UTC'],'Actual complete controller start must bind its captured anchor')
    offsets=[]
    for row in anchors:
        require(type(row['time_ns']) is type(row['monotonic_ns']) is int,'Actual integer phase clock anchors required')
        wall=datetime.fromisoformat(row['UTC']).timestamp()
        require(abs(wall-row['time_ns']/1e9)<=.001,'Captured UTC/time_ns anchor differs')
        offsets.append(row['time_ns']-row['monotonic_ns'])
    require(not offsets or max(offsets)-min(offsets)<=10**9,'Wall/monotonic clock offset changed by more than1s')
    return {'elapsed_seconds':seconds,'clock_domain':'timezone-aware UTC wall',
        'controller_start_UTC':launch['start_UTC'],'complete_phase_end_UTC':fresh['end_UTC'],
        'controller_start_monotonic_ns':launch.get('start_monotonic_ns',None if start_anchor is None else start_anchor['monotonic_ns']),
        'phase_clock_anchors':anchors,'clock_offset_drift_checked':len(offsets)>=2,
        'clock_offset_drift_scope':'saved actual anchors only',
        'full_phase_clock_offset_drift_checked':start_anchor is not None and start_anchor in anchors and len(offsets)>=2}


def require_scope(row):
    state=row['actual_four_stream_scope']; stats=state['scope_statistics']
    require(row['scope_closed_before_inspection'] is True and row['candidate_optimizer_steps_at_comparison']==0
        and state['enabled'] is True and state['all61_original_configs_restored'] is True,
        'Actual used candidate scope must close before original inspection/Step')
    require(stats['closed'] is stats['state_cleared'] is stats['all_streams_fenced'] is True
        and stats['fenced_streams']==[True]*4 and len(stats['stream_handles'])==len(set(stats['stream_handles']))==4
        and all(type(value) is int for value in stats['stream_handles'])
        and stats['eligible_forwards']>=stats['eligible_backwards']>0
        and stats['inner_calls']==stats['drained_calls']>0 and 0<stats['max_pending_calls']<=4
        and stats['fallback_forwards']==0 and stats['fallback_lengths']=={},
        'Four distinct stable handles and complete ordered drains/fences/clear required')


def semantic_runtime(runtime,arm):
    normalized=json.loads(json.dumps(runtime))
    require(normalized['controlled_CURRENT_execution']['arm']==arm,'Exact controlled runtime arm required')
    normalized['controlled_CURRENT_execution'].pop('arm')
    return normalized


def require_parity_pair(left,right,baseline,candidate,audit_bundle):
    for parity,arm in ((left,baseline),(right,candidate)):
        require(all(row['parity']==parity for row in arm['preclips'].values()),
            'All six original native audit bundles must agree within each arm')
    a=audit_bundle(left,Path(baseline['manifest']['resource_request']['artifact_root']),
        baseline['manifest']['runtime_contract'],baseline['metadata']['source_sha256'])
    b=audit_bundle(right,Path(candidate['manifest']['resource_request']['artifact_root']),
        candidate['manifest']['runtime_contract'],candidate['metadata']['source_sha256'])
    require(a==b,'Both owner-specific native receipts must independently verify and retain exact original segment/action semantics')


def exact_tree(left,right,torch):
    if isinstance(left,torch.Tensor) or isinstance(right,torch.Tensor):
        require(isinstance(left,torch.Tensor) and isinstance(right,torch.Tensor),'Tensor/scalar state structure changed')
        require(left.dtype==right.dtype and left.shape==right.shape,'Actual state tensor dtype/shape changed')
        return bool(torch.equal(left.detach().cpu().contiguous().reshape(-1).view(torch.uint8),right.detach().cpu().contiguous().reshape(-1).view(torch.uint8)))
    if isinstance(left,dict) or isinstance(right,dict):
        return isinstance(left,dict) and isinstance(right,dict) and set(left)==set(right) and all(exact_tree(left[key],right[key],torch) for key in left)
    if isinstance(left,(list,tuple)) or isinstance(right,(list,tuple)):
        return type(left) is type(right) and len(left)==len(right) and all(exact_tree(a,b,torch) for a,b in zip(left,right))
    return type(left) is type(right) and left==right


def compare_gradients(left,right):
    """Called only by ROOT execution; no CUDA or distributed process group."""
    require(left['named_local_gradients']==right['named_local_gradients'] and left['named_local_gradients'],
        'All original named gradient shapes/dtypes/placements/optimizer IDs must match')
    require(left['optimizer_param_groups']==right['optimizer_param_groups']
        and left['candidate_gradients_before_clipping'] is right['candidate_gradients_before_clipping'] is True
        and left['comparison_tolerance'] is right['comparison_tolerance'] is None,'Original unclipped gradient metadata required')
    for item in (left,right): require(sha(item['path'])==item['sha256'],'Actual preclip gradient payload changed')
    import torch
    from safetensors.torch import load_file
    require(not torch.cuda.is_initialized(),'ROOT gradient reader must remain CPU-only')
    a,b=load_file(left['path'],device='cpu'),load_file(right['path'],device='cpu')
    expected={row['parameter_name']+suffix for row in left['named_local_gradients'] for suffix in ('.local_fp32','.local_bf16')}
    require(set(a)==set(b)==expected,'Every saved original gradient view required')
    elements=0; nonzero=False
    for row in left['named_local_gradients']:
        require(row['original_gradient_dtype'] in ('torch.float32','torch.bfloat16'),'Supported original gradient dtype required')
        for suffix,dtype in (('.local_fp32',torch.float32),('.local_bf16',torch.bfloat16)):
            key=row['parameter_name']+suffix
            require(a[key].dtype==b[key].dtype==dtype and list(a[key].shape)==row['local_shape']
                and torch.isfinite(a[key]).all() and torch.isfinite(b[key]).all(), 'Finite original dtype/local gradient shape required')
            require(exact_tree(a[key],b[key],torch),'Actual named preclip gradient raw bytes differ: '+key)
        elements+=a[row['parameter_name']+'.local_fp32'].numel()
        nonzero|=bool(torch.count_nonzero(a[row['parameter_name']+'.local_fp32']))
    return {'local_elements':elements,'local_nonzero':nonzero,'all_named_FP32_BF16_raw_bytes_exact':True}


def compare_saved_state(left,right,rank,baseline_restore,candidate_restore):
    """Reuse original live DTensor canonical witness; only ordinary RNG loads on CPU."""
    canonical=baseline_restore['optimizer_state']
    require(canonical==candidate_restore['optimizer_state'] and set(canonical)=={'sha256','tensor_count','optimizer_step_values'}
        and len(canonical['sha256'])==64 and canonical['tensor_count']>0 and set(canonical['optimizer_step_values'])=={5.},
        'Actual same-rank original fresh full optimizer tensor/scalar digest must match')
    result={}
    for name in ('optimizer','rng'):
        a,b=left['rank_state_sha256'][rank][name],right['rank_state_sha256'][rank][name]
        paths=[Path(row['checkpoint'])/(name+'-rank'+rank+'.pt') for row in (left,right)]
        require(sha(paths[0])==a and sha(paths[1])==b,'Saved actual optimizer/RNG payload changed')
        if a!=b and name=='rng':
            import torch
            require(not torch.cuda.is_initialized(),'ROOT state reader must remain CPU-only')
            require(exact_tree(torch.load(paths[0],map_location='cpu',weights_only=True),
                torch.load(paths[1],map_location='cpu',weights_only=True),torch),'Actual post-step '+name+' tensor/scalar bytes differ')
        result[name]={'actual_files_rehashed':True,'payload_file_hash_equal':a==b,'state_tensor_scalar_bytes_exact':True,
            'comparison_method':'identical_rehashed_file_bytes' if a==b else
                ('original_live_DTENSOR_to_local_canonical_tensor_scalar_digest' if name=='optimizer' else 'CPU_raw_tensor_bytes')}
        if name=='optimizer': result[name]['actual_original_fresh_canonical_state']=canonical
    return result


def require_ended(ended,manifest,owner,terminal):
    require(ended['ended'] is True and ended['state_at_launch']=='ended'
        and ended['id']==manifest['id'] and ended['unit']==owner['unit']
        and ended['main_pid_at_launch']==str(owner['main_pid'])
        and ended['terminal_proof']==terminal['path'] and ended['terminal_proof_sha256']==terminal['sha256'],
        'Exact immutable original owner lease must be ended')


def load_arm(spec,arm,packet):
    complete=checked(spec['arm_complete'])
    require(complete['kind']=='ROOT_actual_CURRENT_matched_arm_complete_v1' and complete['status']=='pass'
        and complete['arm']==arm and complete['all_GPU_phases_complete'] is True
        and complete['new_rollouts']==complete['campaign_counter_mutations']==0
        and complete['optimizer_update_diagnostic_only']==1,'Actual complete original update and fresh controller phases required')
    closure=checked(complete['update_closure']); fresh=checked(complete['fresh_closure'])
    launch=checked(complete['actual_update_launch_execution'])
    require(closure['kind']=='ROOT_actual_CURRENT_update_natural_terminal_v1' and closure['status']=='pass'
        and closure['phase']=='update_export_only_before_fresh' and closure['closure_helper']==CLOSE_HELPER
        and closure['source_sha256']==packet['source_sha256']
        and closure['original_worker_epoch_gone'] is closure['selected_GPU_apps_absent'] is closure['raw_gradients_rehashed'] is True
        and closure['actual_optimizer_updates']==5 and closure['campaign_counter_mutations']==closure['service_actions']==0,
        'Actual closed original CURRENT update proof required')
    require(sha(CLOSE_HELPER['path'])==CLOSE_HELPER['sha256'],'Exact reviewed update closure helper required')
    close=importlib.import_module('root_close_native_CURRENT_shared_MLP_stream_cycle_v1')
    manifest=checked(closure['manifest']); owner=checked(closure['owner']); terminal=checked(closure['terminal'])
    require(complete['update_manifest']==closure['manifest'] and complete['update_owner']==closure['owner'],
        'Actual full charged completion must bind this exact update epoch')
    artifact=Path(manifest['resource_request']['artifact_root'])
    require(arm==manifest['controlled_arm'] and artifact==LAB/'experiments'/manifest['id'], 'Exact arm artifact required')
    close.validate_identity(artifact,manifest,owner,json.loads((artifact/'parent_admission_v1.json').read_text()),
        json.loads((artifact/'parent_worker_release_v1.json').read_text()),packet)
    require(terminal['original_owner']==owner and terminal['actual_terminal']['state']=='inactive'
        and terminal['actual_terminal']['main_pid']==0 and terminal['actual_systemd_outcome']=={'Result':'success','ExecMainStatus':'0'}
        and terminal['original_worker_epoch_gone'] is terminal['selected_GPU_apps_absent'] is True
        and terminal['source_sha256']==packet['source_sha256'] and terminal['closure_helper']==CLOSE_HELPER,
        'Exact successful naturally closed CURRENT epoch required')
    require_ended(closure['ended_lease'],manifest,owner,closure['terminal'])
    ended=checked(closure['lease_close'])
    require(ended['original_owner']==owner and ended['ended_lease']==closure['ended_lease']
        and ended['terminal']==closure['terminal'],'Actual update terminal/lease proof links differ')
    metadata=checked(closure['training_state']); compatibility=checked(closure['original_resume_compatibility'])
    p4=checked(compatibility['training_state'])
    require(Path(closure['training_state']['path'])==artifact/'updated/training_state.json'
        and compatibility['updates_completed']==4 and compatibility['checkpoint']==str(close.P4), 'Actual P4→Step5 state required')
    updates={key:checked(value) for key,value in closure['all6_update_rank'].items()}
    preclips={key:checked(value) for key,value in closure['all6_preclip'].items()}
    close.validate_rows(metadata,p4,updates,preclips,manifest,owner,packet)
    for key in RANKS:
        require(Path(closure['all6_update_rank'][key]['path'])==artifact/'updated'/('update-rank'+key+'.json')
            and Path(closure['all6_preclip'][key]['path'])==artifact/arm/'preclip'/('preclip-rank'+key+'.json'),
            'Exact all-six named update/preclip artifacts required')
        for ref in updates[key]['parity']['audit_receipts'].values():
            require(Path(ref['path']).is_relative_to(artifact)
                and terminal['raw_artifacts_rehashed'].get(ref['path'])==ref['sha256'],
                'Each original native audit receipt must belong to this exact ROOT-rehashed artifact')
    require(launch['returncode']==0 and launch['actual_launch']['launched_once'] is True
        and launch['actual_launch']['optimizer_steps_authorized']==1
        and launch['actual_launch']['whole_group_native_current_strict_passed'] is True
        and launch['actual_launch']['original_owner']==owner,'Actual controller start must bind this exact update owner')
    if arm=='candidate':
        released=checked(closure['backing_release'])
        require(released['owner']==owner and released['owned_children_gone'] is True
            and released['fresh_profile']=='separate_ROOT_original_factory25_storage_COMMON_no_shared_backing',
            'All shared readers must exit before exact backing release/fresh phase')
        for row in preclips.values(): require_scope(row)
    else: require(closure['backing_release'] is None,'Original baseline cannot claim shared backing use')
    require(fresh['kind']=='ROOT_actual_CURRENT_original_factory_fresh_natural_terminal_v1'
        and fresh['status']=='pass' and fresh['closure_helper']==FRESH_HELPER
        and fresh['actual_terminal']['state']=='inactive' and fresh['actual_terminal']['main_pid']==0
        and fresh['original_worker_epochs_gone'] is fresh['selected_GPU_apps_absent'] is True
        and fresh['optimizer_steps']==0 and fresh['restored_updates_completed']==5
        and fresh['sequence_tokens']==1597 and fresh['action_tokens']==295
        and set(fresh['all6_restore_rank'])==RANKS,'All-six original-factory full genuine zero-Step fresh closure required')
    require(all(sha(spec['path'])==spec['sha256'] for spec in (FRESH_HELPER,FRESH_ORIGINAL_HELPER)),
        'Exact ROOT fresh closure helper and inherited source required')
    fresh_helper=importlib.import_module('root_close_native_CURRENT_original_factory_fresh_v2')
    fresh_manifest=checked(fresh['manifest']); fresh_owner=checked(fresh['owner'])
    require(fresh_manifest['CURRENT_update_manifest']==closure['manifest']
        and fresh_manifest['fresh_execution_profile']=='original_factory25_original_V8_strict_COMMON_no_shared_readers'
        and fresh_manifest['shared_backing_readers']==0,'Fresh must consume this exact export with original storage/COMMON')
    require(fresh['training_state']==closure['training_state'],'Fresh must restore this exact immutable Step5 training state')
    fresh_terminal=checked(fresh['terminal'])
    require(fresh_terminal['original_owner']==fresh_owner and fresh_terminal['actual_terminal']==fresh['actual_terminal']
        and fresh_terminal['original_worker_epochs_gone'] is fresh_terminal['selected_GPU_apps_absent'] is True
        and fresh_terminal['closure_helper']==FRESH_HELPER,'Exact original fresh terminal owner/source required')
    require_ended(fresh['ended_lease'],fresh_manifest,fresh_owner,fresh['terminal'])
    restores={key:checked(value) for key,value in fresh['all6_restore_rank'].items()}
    validate_fresh=FunctionType(fresh_helper.validate_rank.__code__,
        {**fresh_helper.validate_rank.__globals__,'_epochs':set()},argdefs=fresh_helper.validate_rank.__defaults__)
    for key,row in restores.items():
        started=checked(fresh['all6_started_rank'][key])
        validate_fresh(int(key),row,started,fresh_manifest,fresh_owner,metadata,fresh['manifest']['sha256'])
    anchors=list(spec.get('phase_clock_anchors',[]))
    for name in ('phase_start_clock_anchor','phase_end_clock_anchor'):
        if name in launch and launch[name] not in anchors: anchors.append(launch[name])
    if fresh['phase_clock_anchor'] not in anchors: anchors=[*anchors,fresh['phase_clock_anchor']]
    if complete['phase_end_clock_anchor'] not in anchors: anchors=[*anchors,complete['phase_end_clock_anchor']]
    require(complete['end_UTC']==complete['phase_end_clock_anchor']['UTC']
        and datetime.fromisoformat(complete['end_UTC'])>=datetime.fromisoformat(fresh['end_UTC']),
        'Actual charged phase end must include natural fresh closure and helper serialization')
    return {'closure':closure,'fresh':fresh,'manifest':manifest,'owner':owner,'metadata':metadata,
        'updates':updates,'preclips':preclips,'restores':restores,'checkpoint':str(artifact/'updated'),
        'timing':{**elapsed(launch,{'end_UTC':complete['end_UTC']},anchors),'fresh_proof_end_UTC':fresh['end_UTC']},'complete':complete}


def verify(inputs):
    require(inputs['kind']=='ROOT_actual_CURRENT_matched_cycle_closed_inputs_v1'
        and inputs['source_packet']==PACKET and inputs['qualification_claimed'] is False,
        'Exact closed CURRENT pair descriptor required')
    packet=checked(PACKET)
    original_summary=LAB/'adapters/k6_restore_only_v1.py'
    require(sha(original_summary)==packet['source_sha256'][str(original_summary.relative_to(ROOT))],
        'Exact original full tensor/scalar canonical witness source required')
    baseline=load_arm(inputs['baseline'],'baseline',packet)
    candidate=load_arm(inputs['candidate'],'candidate',packet)
    require(baseline['owner']['invocation_id']!=candidate['owner']['invocation_id']
        and baseline['owner']['unit']!=candidate['owner']['unit'], 'Independent original baseline/candidate owners required')
    declared=candidate['manifest']['metadata_sidecar_provenance']
    require(candidate['manifest']['runtime_contract']['controlled_CURRENT_execution']['metadata_gate']==declared,
        'Explicit candidate audit-provenance runtime augmentation required')
    import sys
    sys.path.insert(0,str(LAB/'adapters'))
    sidecar_path=LAB/'adapters/native_CURRENT_candidate_audit_provenance_gate_v1.py'
    require(candidate['manifest']['source_sha256'].get(str(sidecar_path.relative_to(ROOT)))==sha(sidecar_path),
        'Exact source-pinned candidate metadata glue required before import')
    import native_CURRENT_candidate_audit_provenance_gate_v1 as sidecar
    proof=sidecar.source_gate(candidate['manifest'])
    require(proof['metadata_gate']==declared and all(candidate['manifest']['source_sha256'].get(key)==value
        for key,value in proof['source_sha256'].items()),'Every explicit candidate glue/review source must remain pinned')
    left=semantic_runtime(baseline['manifest']['runtime_contract'],'baseline')
    right=semantic_runtime(candidate['manifest']['runtime_contract'],'candidate');right['controlled_CURRENT_execution'].pop('metadata_gate')
    require(left==right and all(left[key]==value for key,value in COMMON.items())
        and baseline['metadata']['contract']==candidate['metadata']['contract'],
        'Only declared nonnumeric metadata provenance may differ from immutable690 CORE/COMMON contract')
    expected=checked(candidate['manifest']['original_CURRENT_baseline_closure'])
    require(expected['kind']=='ROOT_actual_CURRENT_baseline_before_candidate_v1'
        and {key:value for key,value in expected.items() if key!='kind'}
            =={key:value for key,value in baseline['closure'].items() if key!='kind'},
        'Candidate must consume this exact naturally closed original baseline')
    require(baseline['metadata']['adapter_sha256']==candidate['metadata']['adapter_sha256']
        and baseline['metadata']['applied_prepared_sha256']==candidate['metadata']['applied_prepared_sha256'],
        'Same actual post-clip BF16 adapter export and unchanged original history required')
    gradients={};states={};elements=0;nonzero=False
    fields=('losses','grad_norm','rounds','real_segments','initial_state','prepared_buffers','selected_outputs')
    require_parity_pair(baseline['preclips']['0']['parity'],candidate['preclips']['0']['parity'],baseline,candidate,sidecar.audit_bundle)
    for rank in sorted(RANKS):
        a,b=baseline['preclips'][rank],candidate['preclips'][rank]
        require(all(a[key]==b[key] for key in fields),'Exact complete original objective/FW/packed/P4 optimizer+RNG witnesses required')
        receipt=b['comparison_before_clip']
        require(receipt['scope']=='named_unclipped_gradients_no_new_tolerance'
            and receipt['all_six_ranks_exact_equal'] is receipt['all6_original_objective_forward_packed_state_exact'] is True
            and receipt['comparison_tolerance'] is None and receipt['global_unequal_elements']==0
            and receipt['global_max_abs_difference']==receipt['global_relative_l2_difference']==0
            and receipt['global_elements']>0 and receipt['local_named_gradients']
            and all(row['exact_equal'] is True and row['unequal_elements']==row['max_abs_difference']==0
                for row in receipt['local_named_gradients']), 'Actual original six-rank before-clip raw comparator must pass')
        gradients[rank]=compare_gradients(a['diagnostic_gradients'],b['diagnostic_gradients'])
        elements+=gradients[rank]['local_elements'];nonzero|=gradients[rank]['local_nonzero']
        states[rank]=compare_saved_state({**baseline['metadata'],'checkpoint':baseline['checkpoint']},
            {**candidate['metadata'],'checkpoint':candidate['checkpoint']},rank,baseline['restores'][rank],candidate['restores'][rank])
    require(nonzero and all(row['comparison_before_clip']['global_elements']==elements
        for row in candidate['preclips'].values()), 'Nonzero complete actual global named gradient coverage required')
    btime=baseline['timing']['elapsed_seconds'];ctime=candidate['timing']['elapsed_seconds'];fraction=ctime/btime
    return {'kind':'ROOT_actual_native_CURRENT_shared_MLP_stream_cycle_qualification_v1','status':'pass',
        'actual_CURRENT_P4_group5_cycle_correctness_qualified':True,'controlled_CURRENT_cycle_half_elapsed_verified':fraction<=.5,
        'baseline_complete_elapsed_seconds':btime,'candidate_complete_elapsed_seconds':ctime,'charged_fraction':fraction,
        'elapsed_time_reduction_percent':100*(1-fraction),'clock_domain':'timezone-aware UTC wall',
        'timings':{'baseline':baseline['timing'],'candidate':candidate['timing']},
        'all6_named_preclip_raw_gradients':gradients,'global_gradient_elements':elements,'actual_nonzero_gradients':nonzero,
        'all6_actual_postStep_AdamW_RNG_state':states,'postStep_adapter_sha256':candidate['metadata']['adapter_sha256'],
        'source_packet':PACKET,'immutable_numeric_CORE_source_map_entries':len(packet['source_sha256']),
        'candidate_nonnumeric_execution_glue':declared,'full_manifest_sources_identical_claim':False,
        'actual_original_workload':{'calls':140,'scheduled_rounds_per_rank':24,'actions':48238,'compaction_intervals':12,
            'maximum_combined_tokens':8534,'policy_before':'native-p4','optimizer_updates_before':4,'updates_after':5,
            'fresh_original_factory_tokens':1597,'fresh_original_factory_actions':295,'fresh_optimizer_steps':0},
        'scope':'Controlled diagnostic genuine original P4/group5 only; original strict COMMON in both arms',
        'complete_charge':'ROOT controller start before admission/setup through natural fresh closure, including frozen build/backing release/update/export/checks/phase gaps/fresh',
        'inputs':inputs,'CUDA_initialized':False,'GPU_actions':0,'service_actions':0,'lease_actions':0,
        'production_admission':False,'changed_profile32768_qualified':False,'all_CURRENT_workloads_qualified':False,
        'new_rollouts':0,'campaign_counter_mutations':0,'end_to_end_rollout_half_elapsed_verified':False,'external_quality_gain_claimed':False,
        'reader_source':{'path':str(Path(__file__).resolve()),'sha256':sha(__file__)}}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--inputs',type=Path); parser.add_argument('--inputs-sha')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args(argv)
    if args.execute:
        require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','ROOT closed reader must hide CUDA devices')
        require(args.inputs is not None and args.inputs_sha and args.output is not None,'Exact typed closed inputs and new output required')
        started=time.monotonic()
        result=verify(checked({'path':str(args.inputs.resolve()),'sha256':args.inputs_sha}))
        result['verification_elapsed_seconds']=time.monotonic()-started
        output=args.output.resolve()
        require(output.is_relative_to(LAB/'reports') and output.suffix=='.json','Create-only lab report required')
        with output.open('x') as handle:
            json.dump(result,handle,sort_keys=True,indent=2);handle.write('\n');handle.flush();os.fsync(handle.fileno())
        result={key:result[key] for key in ('status','actual_CURRENT_P4_group5_cycle_correctness_qualified',
            'controlled_CURRENT_cycle_half_elapsed_verified','charged_fraction','verification_elapsed_seconds')}
    else: result={'status':'CPU_closed_reader_source_only_completion_pending','GPU_actions':0,'payload_reads':0,'qualification_claimed':False}
    print(json.dumps(result)); return result

if __name__=='__main__': main()
