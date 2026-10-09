"""Scoped lifetime-only retention of the selected native one-layer packed cache."""
from contextlib import contextmanager
import time


@contextmanager
def packed_layer_retention(native, norms, retain):
    original = (norms.clear_native_marlin_gpu_cache, native._native_prepared,
                native.cache_readout)
    stats = {'retention_enabled': retain, 'deferred_norm_release_calls': 0,
             'observed_prepared_calls': 0, 'actual_GPU_cache_hits': 0,
             'actual_GPU_cache_misses': 0, 'logical_H2D_input_bytes': 0,
             'maximum_live_packed_bytes': 0, 'explicit_update_clears': 0,
             'prepared_hit_host_seconds': 0., 'prepared_miss_host_seconds': 0.,
             'tensor_versions_unchanged_on_cache_hit': True}
    versions = {}

    def release():
        if retain:
            stats['deferred_norm_release_calls'] += 1
        else:
            original[0]()

    def prepared(spec, device):
        key = (spec['path'], spec['group_stems'], spec['group_shape'])
        cache = native._GPU_CACHE.get(device.index)
        hit = cache is not None and cache['layer'] == spec['layer'] and key in cache['items']
        stats['observed_prepared_calls'] += 1
        stats['actual_GPU_cache_hits' if hit else 'actual_GPU_cache_misses'] += 1
        if not hit:
            n, k = spec['group_shape']
            stats['logical_H2D_input_bytes'] += n * k * 9 // 16
        began = time.perf_counter()
        result = original[1](spec, device)
        stats['prepared_hit_host_seconds' if hit else 'prepared_miss_host_seconds'] += time.perf_counter() - began
        native.require(len(native._GPU_CACHE) == 1 and native._CPU_CACHE == {},
                       'One rank device and no prepared host mirror')
        cache = native._GPU_CACHE[device.index]
        native.require(cache['layer'] == spec['layer'] and cache['bytes'] <= native.GPU_LAYER_LIMIT_BYTES
                       and len(cache['items']) <= 4, 'Original one-layer/four-group bound')
        stats['maximum_live_packed_bytes'] = max(stats['maximum_live_packed_bytes'], cache['bytes'])
        identity = tuple((id(x), x._version, tuple(x.shape), tuple(x.stride()),
                          x.storage_offset(), str(x.dtype)) for x in result)
        if hit:
            native.require(versions[key] == identity, 'Immutable same-layout cached operands')
        versions[key] = identity
        return result

    def readout():
        return {**original[2](), 'packed_retention': dict(stats)}

    def update_clear():
        native.clear_native_marlin_gpu_cache()
        versions.clear()
        stats['explicit_update_clears'] += 1
        native.require(not native._GPU_CACHE, 'No packed GPU state crosses an update boundary')

    native.require(not native._CPU_PREPARED_MIRROR_ENABLED and native._CPU_INPUT_LAYOUT_CACHE_ENABLED,
                   'Exact selected gpu_only plus host layer cache')
    norms.clear_native_marlin_gpu_cache = release
    native._native_prepared, native.cache_readout = prepared, readout
    try:
        yield stats, update_clear
    finally:
        native.clear_native_marlin_gpu_cache()
        norms.clear_native_marlin_gpu_cache, native._native_prepared, native.cache_readout = original
        stats['methods_restored'] = (norms.clear_native_marlin_gpu_cache, native._native_prepared,
                                    native.cache_readout) == original
        native.require(stats['methods_restored'] and not native._GPU_CACHE, 'Strict scoped cleanup')
