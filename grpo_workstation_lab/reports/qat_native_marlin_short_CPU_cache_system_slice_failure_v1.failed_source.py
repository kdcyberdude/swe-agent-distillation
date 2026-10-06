"""Diagnostic storage scope only; original V4 projection/packing/VJP unchanged."""
from contextlib import contextmanager
import hashlib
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
    calls = [segment for rollout in inputs['rollouts'] for segment in rollout.segments]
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


def actual_memory_gate(inputs):
    cgroup = [line.partition('0::')[2] for line in Path('/proc/self/cgroup').read_text().splitlines()
        if line.startswith('0::')]
    native.require(len(cgroup) == 1 and cgroup[0].startswith('/system.slice/grpo-lab-'),
        'Exact root-owned systemd cgroup required for cache memory evidence')
    directory = Path('/sys/fs/cgroup') / cgroup[0].lstrip('/')
    peak = int((directory / 'memory.peak').read_text())
    available = next(int(line.split()[1]) * 1024 for line in Path('/proc/meminfo').read_text().splitlines()
        if line.startswith('MemAvailable:'))
    bound = inputs['cache_resource_bounds']
    return {**memory_gate(peak, available, bound['peak_budget_bytes'], bound['host_reserve_bytes']),
        'actual_cgroup': str(directory), 'cgroup_memory_max_bytes': int((directory / 'memory.max').read_text())}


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
