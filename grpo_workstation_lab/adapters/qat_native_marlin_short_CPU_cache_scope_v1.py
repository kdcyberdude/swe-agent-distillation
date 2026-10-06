"""Diagnostic storage scope only; original V4 projection/packing/VJP unchanged."""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import time
from types import FunctionType

import qat_actor_native_marlin_linear_v1 as whole
import qat_actor_native_marlin_linear_v4 as native

FULL_CPU_BYTES = 16535715840
MAX_COMBINED = 16384
MAX_ACTIONS = 8192
WORLD_SIZE = 6
_ACTIVE_SCOPE = False


def workload_bounds(inputs):
    calls = inputs.get('cache_active_segments',
        [segment for rollout in inputs['rollouts'] for segment in rollout.segments])
    native.require(bool(calls), 'Actual original calls required for cache bounds')
    combined = max(len(segment.input_ids) for segment in calls)
    actions = max(sum(segment.action_mask) for segment in calls)
    return {'maximum_combined_tokens': combined, 'maximum_action_tokens': actions,
        'whole_CPU_cache_shape_eligible': combined <= MAX_COMBINED and actions <= MAX_ACTIONS,
        'maximum_admitted_combined_tokens': MAX_COMBINED, 'maximum_admitted_action_tokens': MAX_ACTIONS}


def memory_gate(peak_bytes, available_bytes, peak_budget_bytes, reserve_bytes):
    extra = WORLD_SIZE * FULL_CPU_BYTES  # Conservative: subtract no current cache.
    return {'same_unit_baseline_memory_peak_bytes': peak_bytes, 'host_MemAvailable_bytes': available_bytes,
        'additional_six_private_full_caches_bytes': extra, 'peak_budget_bytes': peak_budget_bytes,
        'host_reserve_bytes': reserve_bytes, 'counterfactual_peak_upper_bound_bytes': peak_bytes + extra,
        'whole_CPU_cache_memory_eligible': peak_bytes + extra <= peak_budget_bytes
            and available_bytes >= extra + reserve_bytes,
        'scope': 'Same workload already completed by baseline in this unit; conservative planning bound, not measured cache peak.'}


def owned_memory_identity(expected, manifest, admission, owner, cgroup, invocation, manifest_sha, main_start, main_cgroup):
    native.require(owner['unit'] == expected['unit'] == manifest['unit']
        and manifest['resource_request']['artifact_root'] == expected['artifact_root']
        and admission['manifest_sha256'] == manifest_sha and admission['root_authorized_once'] is True
        and invocation == owner['invocation_id'] and bool(invocation)
        and owner['control_group'] == cgroup == main_cgroup
        and Path(cgroup).name == owner['unit'] and cgroup.startswith('/')
        and owner['main_start_ticks'] == main_start,
        'Actual manifest/admission/parent unit, invocation, live owner and cgroups differ')


def actual_memory_gate(inputs):
    cgroup = [line.partition('0::')[2] for line in Path('/proc/self/cgroup').read_text().splitlines()
        if line.startswith('0::')]
    native.require(len(cgroup) == 1, 'Exactly one actual unified cgroup required')
    expected = inputs['cache_owner_expectation']
    artifact = Path(expected['artifact_root'])
    manifest_path = artifact / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    admission = json.loads((artifact / 'parent_admission_v1.json').read_text())
    owner = json.loads((artifact / 'parent_owned_v1.json').read_text())
    proc = Path('/proc') / str(owner['main_pid'])
    main_start = int((proc / 'stat').read_text().rsplit(')', 1)[1].split()[19])
    main_cgroups = [line.partition('0::')[2] for line in (proc / 'cgroup').read_text().splitlines()
        if line.startswith('0::')]
    native.require(len(main_cgroups) == 1, 'Live original owner unified cgroup required')
    owned_memory_identity(expected, manifest, admission, owner, cgroup[0], os.environ.get('INVOCATION_ID'),
        hashlib.sha256(manifest_path.read_bytes()).hexdigest(), main_start, main_cgroups[0])
    directory = Path('/sys/fs/cgroup') / cgroup[0].lstrip('/')
    peak = int((directory / 'memory.peak').read_text())
    available = next(int(line.split()[1]) * 1024 for line in Path('/proc/meminfo').read_text().splitlines()
        if line.startswith('MemAvailable:'))
    bound = inputs['cache_resource_bounds']
    maximum = int((directory / 'memory.max').read_text())
    native.require(maximum == bound['peak_budget_bytes'] + bound['host_reserve_bytes'],
        'Actual owned cgroup192GiB memory bound differs')
    return {**memory_gate(peak, available, bound['peak_budget_bytes'], bound['host_reserve_bytes']),
        'actual_cgroup': str(directory), 'actual_owner_invocation_id': owner['invocation_id'],
        'actual_owner_pid': owner['main_pid'], 'actual_owner_start_ticks': main_start,
        'actual_unit': owner['unit'], 'cgroup_memory_max_bytes': maximum}


def _tensor_sha(value):
    import torch
    native.require(value.device.type == 'cpu', 'Hash the existing prepared CPU buffer without another GPU copy')
    return hashlib.sha256(value.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


@contextmanager
def cache_scope(inputs, request_whole):
    """Full32k/large-action inputs take the identical V4 storage path."""
    global _ACTIVE_SCOPE
    native.require(not _ACTIVE_SCOPE, 'Overlapping native cache diagnostic scopes are forbidden')
    bounds = workload_bounds(inputs)
    enabled = request_whole and bounds['whole_CPU_cache_shape_eligible']
    original_layer, original_limit, original_prepared = native._current_layer, native.CPU_LIMIT_BYTES, native._native_prepared
    profile = {'workload_bounds': bounds, 'whole_CPU_cache_enabled': enabled,
        'instrumented': True,
        'native_prepared_calls': 0, 'native_prepared_wall_seconds': 0.,
        'prepare_calls_that_repacked': 0, 'prepare_calls_that_repacked_wall_seconds': 0.,
        'prepared_buffer_hash_seconds': 0., 'prepared_buffers': {}, 'prepared_unique_bytes': 0}
    if request_whole and not bounds['whole_CPU_cache_shape_eligible']:
        # The capacity32k fallback changes no V4 binding, cache, limit or metric.
        profile['instrumented'] = False
        _ACTIVE_SCOPE = True
        try:
            yield profile
        finally:
            profile['final_cache_readout'] = native.cache_readout()
            _ACTIVE_SCOPE = False
        return
    original_objects = (native._CPU_CACHE, native._GPU_CACHE, native._METRICS)
    # Clear in place so no preceding packed GPU layer is retained in a saved
    # snapshot. Existing norm callbacks continue to address these same objects.
    native.clear_native_marlin_caches()
    original_metrics = dict(native._METRICS)
    _ACTIVE_SCOPE = True
    if enabled:
        # V1's storage-only function uses V4's existing cache objects/metrics.
        # The selector and V25 factory have already passed their original gates.
        native._current_layer = FunctionType(whole._current_layer.__code__, native.__dict__)
        native.CPU_LIMIT_BYTES = FULL_CPU_BYTES
    def profiled_prepared(spec, device):
        before = native._METRICS['native_repack_calls']
        started = time.monotonic()
        result = original_prepared(spec, device)
        seconds = time.monotonic() - started
        repacks = native._METRICS['native_repack_calls'] - before
        profile['native_prepared_calls'] += 1
        profile['native_prepared_wall_seconds'] += seconds
        profile['prepare_calls_that_repacked'] += repacks
        if repacks: profile['prepare_calls_that_repacked_wall_seconds'] += seconds
        key = (spec['path'], spec['group_stems'], spec['group_shape'])
        name = '|'.join(spec['group_stems'])
        if name not in profile['prepared_buffers']:
            hashed = time.monotonic()
            q, scales = native._CPU_CACHE[key]
            row = {'group_shape': list(spec['group_shape']), 'q_shape': list(q.shape),
                'q_dtype': str(q.dtype), 'q_sha256': _tensor_sha(q), 'scale_shape': list(scales.shape),
                'scale_dtype': str(scales.dtype), 'scale_sha256': _tensor_sha(scales),
                'bytes': q.numel() * q.element_size() + scales.numel() * scales.element_size()}
            profile['prepared_buffers'][name] = row
            profile['prepared_unique_bytes'] += row['bytes']
            profile['prepared_buffer_hash_seconds'] += time.monotonic() - hashed
        return result
    native._native_prepared = profiled_prepared
    try:
        yield profile
    finally:
        profile['final_cache_readout'] = {**native.cache_readout(),
            'CPU_cache_scope': 'whole_checkpoint_diagnostic' if enabled else 'one_current_layer',
            'frozen_readout_scope': 'one_current_layer'}
        native._native_prepared = original_prepared
        native._current_layer, native.CPU_LIMIT_BYTES = original_layer, original_limit
        native.clear_native_marlin_caches()
        native._CPU_CACHE, native._GPU_CACHE, native._METRICS = original_objects
        native._METRICS.clear(); native._METRICS.update(original_metrics)
        _ACTIVE_SCOPE = False
