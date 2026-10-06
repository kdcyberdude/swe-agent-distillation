"""Exact all-six component/source admission for one default-off CURRENT successor."""
import json
import os
from pathlib import Path
import sys

import native_CURRENT_shared_MLP_stream_runtime_v1 as original

LAB, ROOT, require, sha, checked = (getattr(original, name) for name in ('LAB', 'ROOT', 'require', 'sha', 'checked'))
PACKET = LAB / 'reports/native_CURRENT_eight_async_v1_CPU_candidate.json'
PROFILE = 'controlled_CURRENT_V6_shared_host_MLP_eight_stable_streams_cudaMallocAsync_v1'
IDENT = 'RESUMNATIVEK6UPDATECURRENTEIGHTASYNC1'
RESTORE_IDENT = 'RESUMNATIVEK6RESTOREV6CURRENTEIGHTASYNC1'
READOUT = LAB / 'reports/ROOT_V8_eight_stream_cudaMallocAsync_actual_component_readout_v1.json'
READOUT_SHA = '0652f0c4ed9151b9abb964e5f535a1f90e661a3cedd89b6411b93d1b92a2861c'
CLOSED = {'path': str(LAB / 'experiments/V8EIGHTSTREAMSIXASYNCV1/root_actual_component_closed_v1.json'),
    'sha256': 'abfaac78cd8968c7c1eade59a3953225afd46ac8e510f4bd62a4c3acaa9f8eb8'}
ALLOCATOR = 'backend:cudaMallocAsync'
EXECUTION_FIELDS = {'native_storage_profile': PROFILE,
    'candidate_backward_attention': 'eight_stable_streams_original_V8_arithmetic_ordered_drains',
    'candidate_allocator_backend': 'cudaMallocAsync'}


def before_torch():
    require('torch' not in sys.modules and all(os.environ.get(name) == ALLOCATOR
        for name in ('PYTORCH_CUDA_ALLOC_CONF', 'PYTORCH_ALLOC_CONF')),
        'Fresh child with both exact cudaMallocAsync aliases required BEFORE Torch import')


def component_evidence():
    report = checked({'path': str(READOUT), 'sha256': READOUT_SHA})
    require(report['kind'] == 'ROOT_V8_eight_stream_cudaMallocAsync_actual_component_readout_v1'
        and report['status'] == 'pass_scoped_synthetic_component_only' and report['closed'] == CLOSED
        and report['same_allocator_raw_check_count'] == 192 and report['all192_same_allocator_raw_checks_exact'] is True
        and report['cross_allocator_saved_full_timed_tensor_hash_comparisons'] == 144
        and report['cross_allocator_full_timed_tensor_hashes_exact'] is True
        and set(report['case_summary']) == {'global', 'local'}
        and all(row['eight_all6_within_original4GiB_gate'] is True for row in report['case_summary'].values()),
        'Exact actual all-six global/local eight-stream raw/memory gates required')
    closed = checked(CLOSED); owner, manifest, terminal = (checked(closed[key]) for key in ('owner', 'manifest', 'terminal'))
    ended = closed['lease']
    require(closed['status'] == 'pass' and manifest['id'] == ended['id'] == 'V8EIGHTSTREAMSIXASYNCV1'
        and manifest['unit'] == owner['unit'] == ended['unit'] and ended['ended'] is True
        and ended['state_at_launch'] == 'ended' and ended['main_pid_at_launch'] == str(owner['main_pid'])
        and ended['terminal_proof'] == closed['terminal']['path'] and ended['terminal_proof_sha256'] == closed['terminal']['sha256']
        and terminal['owner'] == owner and terminal['terminal']['state'] == 'inactive'
        and terminal['outcome'] == {'Result': 'success', 'ExecMainStatus': '0'}
        and terminal['selected_GPU_contexts_gone'] is True and len(closed['ranks']) == 6,
        'Naturally closed exact actual all-six component owner/terminal/lease required')
    pins = {str(READOUT.relative_to(ROOT)): READOUT_SHA, str(Path(CLOSED['path']).relative_to(ROOT)): CLOSED['sha256']}
    for key in ('owner', 'manifest', 'terminal', 'results'):
        spec = closed[key]; checked(spec); pins[str(Path(spec['path']).relative_to(ROOT))] = spec['sha256']
    for rank, spec in enumerate(closed['ranks']):
        row = checked(spec)
        require(row['rank'] == row['physical_index'] == rank and row['GPU_uuid'] == manifest['resource_request']['gpu_uuids'][rank]
            and row['strict_component_pass'] is True and row['optimizer_steps'] == 0 and row['full_model_loaded'] is False
            and row['manifest_sha256'] == closed['manifest']['sha256'] and row['invocation_id'] == owner['invocation_id']
            and row['allocator_backend'] == 'cudaMallocAsync'
            and row['allocator_import_environment'] == {'PYTORCH_ALLOC_CONF': ALLOCATOR, 'PYTORCH_CUDA_ALLOC_CONF': ALLOCATOR},
            'Exact six physical card/allocator/raw component identities required')
        pins[str(Path(spec['path']).relative_to(ROOT))] = spec['sha256']
    for name, digest in manifest['source_sha256'].items():
        require(sha(ROOT / name) == digest, 'Actual async component source changed: ' + name)
        require(name not in pins or pins[name] == digest, 'Component source conflict')
        pins[name] = digest
    return {'both_actual_eight_stream_components_qualified': True, 'maximum_component_length': 8767,
        'actual_component_readout': {'path': str(READOUT), 'sha256': READOUT_SHA}, 'actual_component_closed': CLOSED,
        'source_sha256': pins, 'whole_model_qualified': False}


def source_gate(manifest, *, require_pins=True):
    spec = manifest['eight_async_execution']
    require(set(spec) == {'profile', 'source_packet', 'independent_review', 'actual_component_readout', 'actual_component_closed', 'allocator'}
        and spec['profile'] == PROFILE and spec['source_packet']['path'] == str(PACKET) and spec['allocator'] == ALLOCATOR,
        'Only explicit reviewed eight/async execution descriptor admitted')
    packet, review = checked(spec['source_packet']), checked(spec['independent_review'])
    require(packet['kind'] == 'native_CURRENT_eight_async_v1_CPU_candidate' and packet['CPU_checks_status'] == 'pass'
        and packet['CUDA_initialized'] is False and packet['GPU_runtime_actions'] == 0
        and review['kind'] == 'native_CURRENT_eight_async_v1_independent_source_review'
        and review['status'] == 'pass_CPU_source_scope_only' and review['independent_review'] is True
        and review['reviewed_packet'] == spec['source_packet'] and review['source_sha256'] == packet['source_sha256'],
        'Exact focused independent new execution-source review required')
    evidence = component_evidence()
    require(all(spec[key] == evidence[key] for key in ('actual_component_readout', 'actual_component_closed')),
        'No substituted eight/allocator evidence admitted')
    require(all(name not in evidence['source_sha256'] or evidence['source_sha256'][name] == digest
        for name, digest in packet['source_sha256'].items()), 'Immutable component/new execution source conflict')
    pins = {**evidence['source_sha256'], **packet['source_sha256']}
    for ref in (spec['source_packet'], spec['independent_review']): pins[str(Path(ref['path']).relative_to(ROOT))] = ref['sha256']
    require(all(sha(ROOT / name) == digest for name, digest in pins.items()), 'Exact new execution sources changed')
    if require_pins:
        require(all(manifest['source_sha256'].get(name) == digest for name, digest in pins.items()),
            'All new eight/async sources and component evidence must be manifest-pinned')
    return {**evidence, 'source_sha256': pins}


def allocator_snapshot(runtime, device):
    torch = runtime.namespace['torch']; rank = runtime.namespace['dist'].get_rank()
    require(torch.cuda.memory.get_allocator_backend() == 'cudaMallocAsync'
        and all(os.environ.get(name) == ALLOCATOR for name in ('PYTORCH_ALLOC_CONF', 'PYTORCH_CUDA_ALLOC_CONF')),
        'Actual allocator backend and both pre-import aliases must agree')
    request = runtime.manifest['resource_request']; free, total = torch.cuda.mem_get_info(device)
    row = {'backend': 'cudaMallocAsync', 'import_environment': {name: os.environ[name] for name in
        ('PYTORCH_ALLOC_CONF', 'PYTORCH_CUDA_ALLOC_CONF')}, 'device_free_bytes': free, 'device_total_bytes': total,
        'peak_allocated_bytes': torch.cuda.max_memory_allocated(device), 'peak_reserved_bytes': torch.cuda.max_memory_reserved(device)}
    require(max(row['peak_allocated_bytes'], row['peak_reserved_bytes']) <= request['per_gpu_peak_vram_gib_estimate_by_index'][rank] * 2**30
        and free >= request['per_gpu_reserve_gib'] * 2**30, 'Unchanged per-card peak/device-free reserve required before Step')
    row['reserved_semantics'] = 'Installed2.13 cudaMallocAsync driver-pool aggregate ReservedMemHigh, not native inactive-split/snapshot stats'
    return row


def require_scope(row):
    state = row['actual_eight_stream_scope']; stats = state['scope_statistics']
    require(row['scope_closed_before_inspection'] is True and row['candidate_optimizer_steps_at_comparison'] == 0
        and state['enabled'] is True and state['all61_original_configs_restored'] is True
        and stats['closed'] is stats['state_cleared'] is stats['all_streams_fenced'] is True
        and stats['fenced_streams'] == [True] * 8
        and len(stats['stream_handles']) == len(set(stats['stream_handles'])) == 8
        and all(type(value) is int for value in stats['stream_handles'])
        and stats['eligible_forwards'] >= stats['eligible_backwards'] > 0
        and stats['inner_calls'] == stats['drained_calls'] > 0 and 0 < stats['max_pending_calls'] <= 8
        and stats['fallback_forwards'] == 0 and stats['fallback_lengths'] == {},
        'Eight distinct actual handles and original ordered drains/fences/restoration required')
    memory = row['actual_eight_async_allocator']
    require(memory['backend'] == 'cudaMallocAsync' and memory['import_environment'] == {
        'PYTORCH_ALLOC_CONF': ALLOCATOR, 'PYTORCH_CUDA_ALLOC_CONF': ALLOCATOR},
        'Actual pre-Step async allocator attestation required')
