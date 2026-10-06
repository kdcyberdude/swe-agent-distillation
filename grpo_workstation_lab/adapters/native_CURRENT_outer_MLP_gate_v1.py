"""Default-off eight/async plus reviewed outer-only MLP checkpoint descriptor."""
from pathlib import Path
import native_CURRENT_eight_async_gate_v1 as __gate_source

LAB, ROOT, require, sha, checked = (getattr(__gate_source, key) for key in ('LAB','ROOT','require','sha','checked'))
original = __gate_source.original
ALLOCATOR = __gate_source.ALLOCATOR
before_torch, allocator_snapshot = __gate_source.before_torch, __gate_source.allocator_snapshot
PACKET = LAB / 'reports/native_CURRENT_outer_MLP_v1_CPU_candidate.json'
PROFILE = 'controlled_CURRENT_V6_eight_async_outer_only_MLP_checkpoint_v1'
IDENT = 'RESUMNATIVEK6UPDATECURRENTOUTERMLP1'
RESTORE_IDENT = 'RESUMNATIVEK6RESTOREV6CURRENTOUTERMLP1'
EXECUTION_FIELDS = {**__gate_source.EXECUTION_FIELDS, 'native_storage_profile': PROFILE,
    'candidate_MLP_checkpoint': 'short_original_outer_decoder_only_chunk1024'}
CLOSED = {'path': str(LAB/'experiments/MLPOUTERCHECKPOINT6V1/root_actual_component_closed_v1.json'),
    'sha256': '334ca560e9687efe94f30ea6302f83c1a1b7b40d2ed518a6b9f0dbb4051639e2'}


def component_evidence():
    closed = checked(CLOSED)
    owner, manifest, terminal, result = (checked(closed[key]) for key in ('owner','manifest','terminal','results'))
    ended = closed['lease']
    require(closed['status'] == 'pass' and manifest['id'] == ended['id'] == 'MLPOUTERCHECKPOINT6V1'
        and manifest['unit'] == owner['unit'] == ended['unit'] and ended['ended'] is True
        and ended['state_at_launch'] == 'ended' and ended['main_pid_at_launch'] == str(owner['main_pid'])
        and ended['terminal_proof'] == closed['terminal']['path']
        and ended['terminal_proof_sha256'] == closed['terminal']['sha256']
        and terminal['owner'] == owner and terminal['terminal']['state'] == 'inactive'
        and terminal['outcome'] == {'Result':'success','ExecMainStatus':'0'}
        and result['kind'] == 'actual_MLP_outer_checkpoint_component_six_complete_v1'
        and result['strict_component_pass'] is result['source_bound'] is True
        and result['optimizer_steps'] == 0 and len(closed['ranks']) == 6,
        'Exact actual naturally closed all-six MLP raw/capacity component required')
    pins = {str(Path(CLOSED['path']).relative_to(ROOT)): CLOSED['sha256']}
    for key in ('owner','manifest','terminal','results'):
        ref=closed[key]; pins[str(Path(ref['path']).relative_to(ROOT))]=ref['sha256']
    for rank, ref in enumerate(closed['ranks']):
        row=checked(ref)
        require(row['physical_index'] == rank and row['GPU_uuid'] == manifest['resource_request']['gpu_uuids'][rank]
            and row['strict_component_pass'] is row['source_bound'] is True and row['optimizer_steps'] == 0
            and row['source_sha256'] == manifest['source_sha256'] and row['contract'] == manifest['component_contract']
            and row['manifest_sha256'] == closed['manifest']['sha256'] and row['invocation_id'] == owner['invocation_id']
            and row['isolate_binding_component_not_full60_guard_admission'] is True
            and row['torch_peak_reserved_device_bytes'] <= 8*2**30
            and [row['runs'][phase]['native_FW_calls'] for phase in ('baseline_before','candidate','baseline_after')] == [81,54,81]
            and all(test['exact_equal'] and test['raw_bytes_exact'] for arm in row['checks'].values() for test in arm.values())
            and all(run['cache_empty_after_clear'] and run['original_MLP_binding_restored'] and run['RNG_exact']
                and run['frozen_no_gradient'] for run in row['runs'].values()),
            'All6 original BF16 B/C/B bytes, replay count, state and memory required')
        pins[str(Path(ref['path']).relative_to(ROOT))]=ref['sha256']
    for name,digest in manifest['source_sha256'].items():
        require(sha(ROOT/name)==digest,'Actual MLP component source changed')
        pins[name]=digest
    return {'actual_component_closed':CLOSED,'source_sha256':pins,'whole_model_qualified':False}


def source_gate(manifest, *, require_pins=True):
    old = __gate_source.source_gate(manifest, require_pins=require_pins)
    spec = manifest['outer_MLP_execution']
    require(set(spec)=={'profile','source_packet','independent_review','actual_component_closed'}
        and spec['profile']==PROFILE and spec['source_packet']['path']==str(PACKET)
        and spec['actual_component_closed']==CLOSED,'Exact new outer-MLP execution descriptor required')
    packet,review=checked(spec['source_packet']),checked(spec['independent_review'])
    require(packet['kind']=='native_CURRENT_outer_MLP_v1_CPU_candidate' and packet['CPU_checks_status']=='pass'
        and packet['CUDA_initialized'] is False and packet['GPU_runtime_actions']==0
        and review['kind']=='native_CURRENT_outer_MLP_v1_independent_source_review'
        and review['status']=='pass_CPU_source_scope_only' and review['independent_review'] is True
        and review['reviewed_packet']==spec['source_packet'] and review['source_sha256']==packet['source_sha256'],
        'Exact focused new source peer required')
    evidence=component_evidence(); pins={**old['source_sha256'],**evidence['source_sha256'],**packet['source_sha256']}
    for ref in (spec['source_packet'],spec['independent_review']): pins[str(Path(ref['path']).relative_to(ROOT))]=ref['sha256']
    require(all(sha(ROOT/name)==digest for name,digest in pins.items()),'New execution source changed')
    if require_pins: require(all(manifest['source_sha256'].get(name)==digest for name,digest in pins.items()),'Manifest must pin new execution sources')
    return {**old,'source_sha256':pins,'actual_outer_MLP_component_closed':CLOSED}


def require_outer_scope(state):
    require(state['enabled'] is True and state['closed'] is True and state['all_original_forwards_restored'] is True
        and state['layers']==60 and 0<state['max_combined']<=8767 and state['token_chunk']==1024,
        'All60 guarded MLP bindings must close/restore before inspection and Step')


def require_scope(row):
    __gate_source.require_scope(row)
    require_outer_scope(row['actual_outer_MLP_scope'])
