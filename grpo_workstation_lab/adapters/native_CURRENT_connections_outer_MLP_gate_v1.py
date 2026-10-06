"""Held heterogeneous scope: earned original CURRENT and predecessor proofs first."""
from pathlib import Path
import native_CURRENT_connections_outer_MLP_configuration_v1 as configuration
import native_CURRENT_outer_MLP_gate_v1 as __gate_source

LAB,ROOT,require,sha,checked=(getattr(__gate_source,key) for key in ('LAB','ROOT','require','sha','checked'))
original=__gate_source.original
ALLOCATOR=__gate_source.ALLOCATOR
before_torch,allocator_snapshot,require_outer_scope=(getattr(__gate_source,key) for key in
    ('before_torch','allocator_snapshot','require_outer_scope'))
PACKET=LAB/'reports/native_CURRENT_connections_outer_MLP_v1_CPU_candidate.json'
PROFILE='controlled_CURRENT_V6_all32_mixed_connections_async_outer_only_MLP_v1'
IDENT='RESUMNATIVEK6UPDATECURRENTCONNECTIONSOUTERMLP1'
RESTORE_IDENT='RESUMNATIVEK6RESTOREV6CURRENTCONNECTIONSOUTERMLP1'
EXECUTION_FIELDS={**__gate_source.EXECUTION_FIELDS,'native_storage_profile':PROFILE,
    'candidate_backward_attention':'all32_stable_streams_5090_connections8_4090_connections32_COPY8_original_V8_ordered_drains'}
SELECTOR_PACKET={'path':str(LAB/'reports/gemma_V8_heterogeneous_stable_streams_v1_CPU_candidate.json'),
    'sha256':'9147583ad6c31c1b6cfcf92b6e33e810d39e74442b9ea96c94243beecab9e930'}
PREDECESSOR_PACKET={'path':str(__gate_source.PACKET),
    'sha256':'9cbd81ef67a4c21eaa9b7b9ffc5057e2fde9c4cec5c090fedb595f285bd82ce9'}
PREDECESSOR_READER={'path':str(LAB/'orchestration/root_verify_actual_native_CURRENT_outer_MLP_cycle_v1.py'),
    'sha256':'6a4131404e97fe84666772e7ff3e61e284113d448ab47d4fca2c28dd778e8493'}
CONTROLS={'path':str(LAB/'reports/ROOT_actual_V8_connections_three_cold_controls_closed_v1.json'),
    'sha256':'80a2a4b4d329c453c016ac3d4271e4699c88e5dfe17ad40e7ee07ae33a8c4009'}
READOUT={'path':str(LAB/'reports/ROOT_V8_connections_three_controls_CPU_readout_v1.json'),
    'sha256':'43ac2faf62d1ef93fe4cc5ee419ab5459ca9a7e8e946efcea0ea0389bb7d66be'}
MIXED_PATH=LAB/'experiments/V8MIXEDCONNECTIONSSIXASYNCV1/root_actual_component_closed_v1.json'

def predecessor_evidence(ref):
    proof=checked(ref)
    require(proof['kind']=='ROOT_actual_native_CURRENT_outer_MLP_cycle_qualification_v1' and proof['status']=='pass'
        and proof['actual_CURRENT_P4_group5_cycle_correctness_qualified'] is True
        and proof['global_gradient_elements']==43827200 and proof['actual_nonzero_gradients'] is True
        and set(proof['all6_named_preclip_raw_gradients'])==set(proof['all6_actual_postStep_AdamW_RNG_state'])==set(map(str,range(6)))
        and all(row['all_named_FP32_BF16_raw_bytes_exact'] for row in proof['all6_named_preclip_raw_gradients'].values())
        and sum(row['local_elements'] for row in proof['all6_named_preclip_raw_gradients'].values())==43827200
        and all(row[name]['actual_files_rehashed'] and row[name]['state_tensor_scalar_bytes_exact']
            for row in proof['all6_actual_postStep_AdamW_RNG_state'].values() for name in ('optimizer','rng'))
        and proof['actual_original_workload']=={'calls':140,'scheduled_rounds_per_rank':24,'actions':48238,
            'compaction_intervals':12,'maximum_combined_tokens':8534,'policy_before':'native-p4',
            'optimizer_updates_before':4,'updates_after':5,'fresh_original_factory_tokens':1597,
            'fresh_original_factory_actions':295,'fresh_optimizer_steps':0}
        and proof['candidate_outer_MLP_execution']['source_packet']==PREDECESSOR_PACKET
        and proof['reader_source']==PREDECESSOR_READER and sha(PREDECESSOR_READER['path'])==PREDECESSOR_READER['sha256']
        and proof['production_admission'] is False and proof['campaign_counter_mutations']==proof['new_rollouts']==0,
        'Actual closed full predecessor raw/state/export/original-fresh proof required, not component readiness')
    complete=checked(proof['inputs']['candidate']['arm_complete'])
    update,fresh=(checked(complete[key]) for key in ('update_closure','fresh_closure'))
    manifest=checked(update['manifest'])
    require(complete['status']=='pass' and complete['all_GPU_phases_complete'] is True
        and update['status']==fresh['status']=='pass' and manifest['id']==__gate_source.IDENT
        and manifest['outer_MLP_execution']==proof['candidate_outer_MLP_execution']
        and update['ended_lease']['ended'] is fresh['ended_lease']['ended'] is True,
        'Exact predecessor update and original-fresh closed owner/lease edges required')
    pins={str(Path(ref['path']).relative_to(ROOT)):ref['sha256']}
    for item in (proof['inputs']['candidate']['arm_complete'],complete['update_closure'],complete['fresh_closure'],update['manifest']):
        pins[str(Path(item['path']).relative_to(ROOT))]=item['sha256']
    return pins

def selector_evidence(ref):
    packet,review=checked(SELECTOR_PACKET),checked(ref)
    require(packet['kind']=='gemma_V8_heterogeneous_stable_streams_v1_CPU_candidate' and packet['CPU_checks_status']=='pass'
        and packet['CUDA_initialized'] is False and packet['GPU_runtime_actions']==0
        and review['kind']=='gemma_V8_heterogeneous_stable_streams_v1_independent_source_review'
        and review['status']=='pass_CPU_source_scope_only' and review['independent_review'] is True
        and review['reviewed_packet']==SELECTOR_PACKET and review['source_sha256']==packet['source_sha256'],
        'ROOT reviewed selector source required separately from the new full caller')
    pins={str(Path(name).relative_to(ROOT)) if Path(name).is_absolute() else name:digest for name,digest in packet['source_sha256'].items()}
    for item in (SELECTOR_PACKET,ref):pins[str(Path(item['path']).relative_to(ROOT))]=item['sha256']
    for mode,item in packet['actual_component_closed'].items():
        closed=checked(item);owner,manifest,terminal,result=(checked(closed[key]) for key in ('owner','manifest','terminal','results'))
        require(closed['status']=='pass' and closed['lease']['ended'] is True
            and closed['lease']['id']==manifest['id'] and closed['lease']['unit']==owner['unit']
            and closed['lease']['terminal_proof']==closed['terminal']['path']
            and closed['lease']['terminal_proof_sha256']==closed['terminal']['sha256']
            and closed['lease']['main_pid_at_launch']==str(owner['main_pid'])
            and terminal['owner']==owner and terminal['terminal']['state']=='inactive'
            and result['strict_component_pass'] is True and result['optimizer_steps']==0
            and result['manifest_sha256']==closed['manifest']['sha256'] and result['invocation_id']==owner['invocation_id'],
            'Exact naturally closed eight and32 component owner/strict result/lease required')
        for link in (item,*[closed[key] for key in ('owner','manifest','terminal','results')]):
            pins[str(Path(link['path']).relative_to(ROOT))]=link['sha256']
    return packet['qualification_fields'],pins

def connections_evidence(spec):
    require(spec['actual_three_cold_controls']==CONTROLS and spec['actual_connections_readout']==READOUT,
        'Exact completed cold controls and measured metadata decision required')
    controls,readout=checked(CONTROLS),checked(READOUT)
    require(controls['kind']=='ROOT_actual_V8_connections_three_cold_controls_closed_v1' and controls['status']=='pass'
        and controls['preceding_qualification']==spec['actual_predecessor_full_cycle']
        and [(row['arm'],row['expected_connections']) for row in controls['arms']]==list(zip(('eight_before','thirtytwo','eight_after'),(8,32,8)))
        and readout['kind']=='ROOT_V8_connections_three_controls_CPU_readout_v1'
        and readout['status']=='pass_metadata_analysis_only' and readout['inputs']['final_sequence']==CONTROLS
        and len(readout['rows'])==12,'Completed three cold-process controls must bind this actual full predecessor')
    pins={str(Path(item['path']).relative_to(ROOT)):item['sha256'] for item in (CONTROLS,READOUT)}
    for row in controls['arms']:
        closed=checked(row['closed'])
        require(closed['status']=='pass' and closed['lease']['ended'] is True,'Each measured cold control must already be closed')
        pins[str(Path(row['closed']['path']).relative_to(ROOT))]=row['closed']['sha256']
    ref=spec['actual_mixed_component']
    require(ref['path']==str(MIXED_PATH),'Only the exact ROOT-owned joint mixed component can admit the full candidate')
    closed=checked(ref);owner,manifest,terminal,result=(checked(closed[key]) for key in ('owner','manifest','terminal','results'))
    require(closed['status']=='pass' and manifest['id']=='V8MIXEDCONNECTIONSSIXASYNCV1'
        and closed['lease']['ended'] is True and closed['lease']['unit']==owner['unit']
        and closed['lease']['main_pid_at_launch']==str(owner['main_pid'])
        and closed['lease']['terminal_proof']==closed['terminal']['path']
        and closed['lease']['terminal_proof_sha256']==closed['terminal']['sha256']
        and terminal['owner']==owner and terminal['terminal']['state']=='inactive'
        and result['kind']=='V8_mixed_connections_fixed_six_async_component_result_v1'
        and result['strict_component_pass'] is True and result['optimizer_steps']==0
        and result['CUDA_connection_environment_before_Torch']=={'CUDA_DEVICE_MAX_CONNECTIONS':'8','CUDA_DEVICE_MAX_COPY_CONNECTIONS':'8'}
        and result['manifest_sha256']==closed['manifest']['sha256'] and result['invocation_id']==owner['invocation_id'],
        'Actual naturally closed mixed all-six component with exact owner/manifest/lease required')
    require(len(closed['ranks'])==6,'All six actual mixed component rank proofs required')
    for rank,item in enumerate(closed['ranks']):
        row=checked(item)
        require(row['kind']=='V8_mixed_connections_fixed_six_async_rank_result_v1'
            and row['rank']==row['physical_index']==rank and row['GPU_uuid']==configuration.UUIDS[rank]
            and row['GPU_name']=='NVIDIA GeForce RTX '+('5090' if rank in (0,1,5) else '4090')
            and row['pci_bus_id']==configuration.BUSES[rank] and row['strict_component_pass'] is True
            and row['optimizer_steps']==0 and row['manifest_sha256']==closed['manifest']['sha256']
            and row['invocation_id']==owner['invocation_id'] and row['main_pid']==owner['main_pid']
            and row['main_start_ticks']==owner['main_start_ticks'] and row['source_sha256']==manifest['source_sha256']
            and row['allocator_backend']=='cudaMallocAsync'
            and row['allocator_import_environment']=={'PYTORCH_ALLOC_CONF':ALLOCATOR,'PYTORCH_CUDA_ALLOC_CONF':ALLOCATOR}
            and row['CUDA_connection_environment_before_Torch']=={'CUDA_DEVICE_MAX_CONNECTIONS':str(configuration.CONNECTIONS_BY_RANK[rank]),
                'CUDA_DEVICE_MAX_COPY_CONNECTIONS':'8'}
            and set(row['cases'])=={'global','local'}
            and all(case['strict_component_pass'] and set(case['checks'])=={'thirtytwo','eight_after'}
                and all(set(outputs)=={'forward','dQ','dK','dV'} and all(check['raw_bytes_exact'] and check['exact_equal']
                    and check['changed_values']==0 for check in outputs.values()) for outputs in case['checks'].values())
                and all(case['cross_saved_eight_exact'].values())
                and all(run['timing']['peak_reserved_bytes']<=12*2**30 for run in case['runs'].values())
                for case in row['cases'].values()),'Exact all32 mixed identity/environment/full FW and three VJP bytes required')
        scope=row['closed_stream_scopes']['thirtytwo']['scope']
        require(scope['closed'] is scope['state_cleared'] is scope['all_streams_fenced'] is True
            and scope['fenced_streams']==[True]*32 and len(scope['stream_handles'])==len(set(scope['stream_handles']))==32
            and scope['inner_calls']==scope['drained_calls']==304 and scope['max_pending_calls']==32
            and scope['fallback_forwards']==0 and scope['fallback_lengths']=={},'Actual mixed32 FIFO/drain/fence proof required')
        pins[str(Path(item['path']).relative_to(ROOT))]=item['sha256']
    for item in (ref,*[closed[key] for key in ('owner','manifest','terminal','results')]):
        pins[str(Path(item['path']).relative_to(ROOT))]=item['sha256']
    return pins

def source_gate(manifest,*,require_pins=True):
    old=__gate_source.source_gate(manifest,require_pins=require_pins)
    spec=manifest['connections_execution']
    require(set(spec)=={'profile','source_packet','independent_review','selector_source_packet','selector_source_review','actual_predecessor_full_cycle','configuration','actual_three_cold_controls','actual_connections_readout','actual_mixed_component'}
        and spec['profile']==PROFILE and spec['source_packet']['path']==str(PACKET)
        and spec['selector_source_packet']==SELECTOR_PACKET and spec['configuration']==configuration.CONFIGURATION,'Exact held heterogeneous descriptor required')
    packet,review=checked(spec['source_packet']),checked(spec['independent_review'])
    require(packet['kind']=='native_CURRENT_connections_outer_MLP_v1_CPU_candidate' and packet['CPU_checks_status']=='pass'
        and packet['CUDA_initialized'] is False and packet['GPU_runtime_actions']==0
        and review['kind']=='native_CURRENT_connections_outer_MLP_v1_independent_source_review'
        and review['status']=='pass_CPU_source_scope_only' and review['independent_review'] is True
        and review['reviewed_packet']==spec['source_packet'] and review['source_sha256']==packet['source_sha256'],
        'Exact new controlled caller review required')
    qualification,selector_pins=selector_evidence(spec['selector_source_review'])
    pins={**old['source_sha256'],**packet['source_sha256'],**selector_pins,
        **predecessor_evidence(spec['actual_predecessor_full_cycle']),**connections_evidence(spec)}
    for ref in (spec['source_packet'],spec['independent_review']):pins[str(Path(ref['path']).relative_to(ROOT))]=ref['sha256']
    require(all(sha(ROOT/name)==digest for name,digest in pins.items()),'New supplied-identity source changed')
    if require_pins:require(all(manifest['source_sha256'].get(name)==digest for name,digest in pins.items()),'Manifest must pin every new proof/source')
    return {**old,**qualification,'source_sha256':pins}

def require_scope(row):
    import native_CURRENT_connections_outer_MLP_attention_v1 as selector
    identity=row['actual_connections_GPU_identity'];rank=row['rank'];state=row['actual_connections_stream_scope']
    count=32
    require(identity['rank']==identity['physical_index']==state['physical_index']==rank
        and identity['GPU_uuid']==selector.UUIDS[rank] and identity['pci_bus_id']==selector.BUSES[rank]
        and identity['GPU_name']=='NVIDIA GeForce RTX '+('5090' if rank in (0,1,5) else '4090')
        and identity['manifest_sha256']==row['manifest_sha256']
        and state['enabled'] is True and state['all61_original_configs_restored'] is True
        and state['selected_stream_count']==count and state['selected_backend']==selector.BACKENDS[count]
        and row['scope_closed_before_inspection'] is True and row['candidate_optimizer_steps_at_comparison']==0,
        'Actual admitted per-rank selector/config/closed-before-Step witness required')
    stats=state['scope_statistics']
    require(stats['closed'] is stats['state_cleared'] is stats['all_streams_fenced'] is True
        and stats['fenced_streams']==[True]*count and len(stats['stream_handles'])==len(set(stats['stream_handles']))==count
        and all(type(handle) is int for handle in stats['stream_handles'])
        and stats['eligible_forwards']>=stats['eligible_backwards']>0 and stats['inner_calls']==stats['drained_calls']>0
        and stats['max_pending_calls']==count and stats['fallback_forwards']==0 and stats['fallback_lengths']=={},
        'Every selected stable stream must drain/fence/clear before raw inspection and Step')
    allocator=row['actual_eight_async_allocator']
    require(allocator['backend']=='cudaMallocAsync' and allocator['import_environment']==
        {'PYTORCH_ALLOC_CONF':ALLOCATOR,'PYTORCH_CUDA_ALLOC_CONF':ALLOCATOR},'Unchanged allocator attestation required')
    require_outer_scope(row['actual_outer_MLP_scope'])
    configured=state['actual_pre_Torch_connections']
    require(all(configured[key]==identity[key] for key in ('rank','physical_index','GPU_uuid','pci_bus_id','manifest_sha256'))
        and configured['before_Torch_import'] is True
        and configured['CUDA_DEVICE_MAX_CONNECTIONS']==str(configuration.CONNECTIONS_BY_RANK[rank])
        and configured['CUDA_DEVICE_MAX_COPY_CONNECTIONS']=='8','Exact actual pre-Torch mixed connections required')
