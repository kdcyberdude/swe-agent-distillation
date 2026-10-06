"""Unwired full144 original-attention comparison using a shared prepared provider.

This reuses the original guarded backward and selected-output recorder. It does
not allocate backing, launch workers, grant capacity, or change a registry.
"""
from contextlib import contextmanager
import time
from types import FunctionType, SimpleNamespace

import BASE_cache_matched_cycle_comparison_v1 as original
import qat_actor_native_marlin_linear_v4 as native


class PreparedObserver:
    def __init__(self, provider):
        if not callable(provider):
            raise ValueError('Explicit shared prepared provider required')
        self.provider = provider
        self.profile = None

    def __call__(self, spec):
        started = time.monotonic()
        prepared = self.provider(spec)
        profile = self.profile
        if profile is None:
            return prepared
        profile['shared_provider_calls'] += 1
        profile['shared_provider_wall_seconds'] += time.monotonic() - started
        name = '|'.join(spec['group_stems'])
        if name not in profile['prepared_buffers']:
            hashed = time.monotonic()
            q, scales = prepared
            row = {'group_shape': list(spec['group_shape']), 'q_shape': list(q.shape),
                'q_dtype': str(q.dtype), 'q_sha256': original.storage._tensor_sha(q),
                'scale_shape': list(scales.shape), 'scale_dtype': str(scales.dtype),
                'scale_sha256': original.storage._tensor_sha(scales),
                'bytes': q.numel() * q.element_size() + scales.numel() * scales.element_size()}
            profile['prepared_buffers'][name] = row
            profile['prepared_unique_bytes'] += row['bytes']
            profile['prepared_buffer_hash_seconds'] += time.monotonic() - hashed
        return prepared

    @contextmanager
    def scope(self, inputs, request_whole):
        if self.profile is not None or not request_whole:
            raise ValueError('One explicit shared-provider comparison scope required')
        native.require(not native._CPU_CACHE, 'A private prepared CPU cache remains')
        native.clear_native_marlin_caches()
        profile = {'workload_bounds': original.storage.workload_bounds(inputs),
            'whole_CPU_cache_enabled': True, 'CPU_prepared_storage': 'one_owner_shared_readonly_backing',
            'instrumented': True, 'shared_provider_calls': 0, 'shared_provider_wall_seconds': 0.,
            'prepared_buffer_hash_seconds': 0., 'prepared_buffers': {}, 'prepared_unique_bytes': 0}
        self.profile = profile
        try:
            yield profile
        finally:
            profile['final_cache_readout'] = native.cache_readout()
            self.profile = None
            native.clear_native_marlin_caches()


def run_branch(policy, optimizer, inputs, device, audit_directory, source_pins, observer, memory_gate):
    """Caller must supply actual current-owner capacity checks and historical rows."""
    import torch
    if not isinstance(observer, PreparedObserver) or not callable(memory_gate):
        raise ValueError('Shared observer and actual owner capacity gate required')
    if (not torch.are_deterministic_algorithms_enabled()
            or torch.is_deterministic_algorithms_warn_only_enabled()
            or inputs['control_deterministic_algorithms'] is not True):
        raise ValueError('Historical COMMON deterministic runtime required')
    if len(inputs['_baseline_prepared_buffers']) != 240:
        raise ValueError('Historical actual all240 prepared buffer rows required')
    # Only replace the profiler's storage callbacks. Its selected-logprob
    # recorder, all original calls, native objective, hashes and restoration
    # remain the original function. No cloned storage active flag is used.
    storage = SimpleNamespace(workload_bounds=original.storage.workload_bounds,
        actual_memory_gate=memory_gate, cache_scope=observer.scope,
        FULL_CPU_BYTES=original.storage.FULL_CPU_BYTES,
        _tensor_sha=original.storage._tensor_sha)
    run = FunctionType(original._profiled.__code__,
        {**original._profiled.__globals__, 'storage': storage},
        argdefs=original._profiled.__defaults__, closure=original._profiled.__closure__)
    result = run(policy, optimizer, inputs, device, audit_directory, source_pins, 'whole_cpu_cache')
    return {**result, 'branch': 'shared_host_dense_and_prepared',
        'attention_backend': 'gemma_tiled_efficient_training_v8',
        'runtime_storage_exception': 'One sealed shared CPU dense and prepared backing; original full BF16 input VJP with per-VJP GPU staging.',
        'prepared_provider_scope_closed_before_step': observer.profile is None,
        'shared_backing_released_before_step': False,
        'actual_whole_cycle_half_elapsed_verified': False,
        'production_admission': False}
