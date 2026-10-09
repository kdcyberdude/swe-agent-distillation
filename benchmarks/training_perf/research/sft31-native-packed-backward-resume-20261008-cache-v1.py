"""Bounded immutable hot-layer reuse around unchanged native projection calls."""
from contextlib import contextmanager
import time


@contextmanager
def hot_layer_retention(native, norms, hot_layers, hot_byte_cap, first_layer, last_layer):
    original = (norms.clear_native_marlin_gpu_cache, native._native_prepared, native.cache_readout)
    hot_layers = frozenset(hot_layers)
    native.require(first_layer < last_layer and hot_layers <= set(range(first_layer, last_layer + 1)),
                   'Explicit bounded hot-layer geometry')
    native.require(not native._CPU_PREPARED_MIRROR_ENABLED and native._CPU_INPUT_LAYOUT_CACHE_ENABLED
                   and not native._GPU_CACHE, 'Original selected cache state at entry')
    held, identities = {}, {}
    current_layer, descending = None, False
    visits = []
    stats = {'hot_layers': sorted(hot_layers), 'hot_byte_cap': hot_byte_cap,
             'prepared_calls': 0, 'same_layer_hits': 0, 'cross_layer_hits': 0,
             'actual_preparation_misses': 0, 'logical_H2D_input_bytes': 0,
             'deferred_norm_release_calls': 0, 'explicit_update_clears': 0,
             'passed_backward_layer_releases': 0, 'maximum_held_bytes': 0,
             'maximum_union_packed_bytes': 0, 'maximum_extra_vs_current_layer_bytes': 0,
             'prepared_hit_host_seconds': 0., 'prepared_miss_host_seconds': 0.,
             'versions_unchanged': True}

    def identity(values):
        return tuple((id(v), v._version, tuple(v.shape), tuple(v.stride()),
                      v.storage_offset(), str(v.dtype)) for v in values)

    def held_bytes():
        return sum(item[2] for item in held.values())

    def release():
        stats['deferred_norm_release_calls'] += 1

    def prepared(spec, device):
        nonlocal current_layer, descending
        layer = spec['layer']
        if layer != current_layer:
            if current_layer is None:
                native.require(layer == first_layer, 'First native layer of exact traversal')
            elif not descending and layer == current_layer + 1:
                native.require(layer <= last_layer, 'Ascending exact native traversal')
            else:
                native.require(layer == current_layer - 1 and
                               (descending or current_layer == last_layer),
                               'Single ascending then descending native traversal')
                descending = True
                for key in [k for k, item in held.items() if item[0] == current_layer]:
                    del held[key]
                    identities.pop(key)
                stats['passed_backward_layer_releases'] += 1
            current_layer = layer
            visits.append(layer)
        key = (spec['path'], spec['group_stems'], spec['group_shape'])
        cache = native._GPU_CACHE.get(device.index)
        same = cache is not None and cache['layer'] == layer and key in cache['items']
        extra = not same and key in held
        stats['prepared_calls'] += 1
        stats['same_layer_hits' if same else 'cross_layer_hits' if extra else 'actual_preparation_misses'] += 1
        began = time.perf_counter()
        if extra:
            result = native._cache_current_layer(device.index, layer, key, held[key][1])
        else:
            result = original[1](spec, device)
        stats['prepared_hit_host_seconds' if same or extra else 'prepared_miss_host_seconds'] += time.perf_counter() - began
        if not same and not extra:
            n, k = spec['group_shape']
            stats['logical_H2D_input_bytes'] += n * k * 9 // 16
        native.require(len(native._GPU_CACHE) == 1 and native._CPU_CACHE == {},
                       'One current native rank cache and no prepared host mirror')
        cache = native._GPU_CACHE[device.index]
        native.require(cache['layer'] == layer and cache['bytes'] <= native.GPU_LAYER_LIMIT_BYTES
                       and len(cache['items']) <= 4, 'Original current-layer/four-group bound')
        if key in identities:
            native.require(identity(result) == identities[key], 'Immutable retained prepared operands')
        if layer in hot_layers and key not in held:
            size = sum(v.numel() * v.element_size() for v in result)
            held[key] = (layer, result, size)
            identities[key] = identity(result)
        total = held_bytes()
        native.require(total <= hot_byte_cap, 'Explicit total retained hot-layer byte cap')
        overlap = sum(held[k][2] for k in cache['items'] if k in held)
        union = total + cache['bytes'] - overlap
        stats['maximum_held_bytes'] = max(stats['maximum_held_bytes'], total)
        stats['maximum_union_packed_bytes'] = max(stats['maximum_union_packed_bytes'], union)
        stats['maximum_extra_vs_current_layer_bytes'] = max(stats['maximum_extra_vs_current_layer_bytes'],
                                                            union - cache['bytes'])
        return result

    def readout():
        return {**original[2](), 'hot_layer_retention': dict(stats)}

    def update_clear():
        nonlocal current_layer, descending
        wanted = list(range(first_layer, last_layer + 1)) + list(range(last_layer - 1, first_layer - 1, -1))
        native.require(visits == wanted and current_layer == first_layer and descending,
                       'Complete original ascending/descending traversal before update clear')
        native.clear_native_marlin_gpu_cache()
        held.clear()
        identities.clear()
        visits.clear()
        current_layer, descending = None, False
        stats['explicit_update_clears'] += 1
        native.require(not native._GPU_CACHE and not held, 'No packed state crosses update boundary')

    norms.clear_native_marlin_gpu_cache = release
    native._native_prepared, native.cache_readout = prepared, readout
    try:
        yield stats, update_clear
    finally:
        native.clear_native_marlin_gpu_cache()
        held.clear()
        identities.clear()
        norms.clear_native_marlin_gpu_cache, native._native_prepared, native.cache_readout = original
        stats['methods_restored'] = (norms.clear_native_marlin_gpu_cache, native._native_prepared,
                                    native.cache_readout) == original
        stats['held_empty'] = not held
        native.require(stats['methods_restored'] and not native._GPU_CACHE and not held, 'Strict scoped cleanup')
