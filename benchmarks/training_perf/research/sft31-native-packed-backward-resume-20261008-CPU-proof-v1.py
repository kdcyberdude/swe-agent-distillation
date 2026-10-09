"""CPU metadata-only lifetime, byte-ledger and failure-path checks."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import struct
from types import SimpleNamespace
import time

resource.setrlimit(resource.RLIMIT_AS, (1024**3, 1024**3))
assert os.sched_getaffinity(0) == {47}
assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
start = time.monotonic()
HERE = Path(__file__).resolve().parent
PREFIX = 'sft31-native-packed-backward-resume-20261008-'
path = HERE / (PREFIX + 'cache-v1.py')
spec = importlib.util.spec_from_file_location('new_hot_cache', path)
cache = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cache)
weight_path = HERE.parents[2] / 'models/gemma-4-31b-it-qat-w4a16-ct/model.safetensors'
with weight_path.open('rb') as stream:
    size = struct.unpack('<Q', stream.read(8))[0]
    assert size < 2 * 1024**2
    raw_header = stream.read(size)
header = json.loads(raw_header)


class Value:
    def __init__(self, shape, dtype, width):
        self.shape, self.dtype, self.width, self._version = shape, dtype, width, 0

    def stride(self):
        return self.shape[1], 1

    def storage_offset(self):
        return 0

    def numel(self):
        return self.shape[0] * self.shape[1]

    def element_size(self):
        return self.width


def require(value, message):
    if not value:
        raise RuntimeError(message)


def groups(layer):
    stem = 'model.language_model.layers.' + str(layer) + '.'
    qkv = [stem + 'self_attn.' + name for name in ('q_proj', 'k_proj', 'v_proj')]
    if qkv[2] + '.weight_packed' not in header:
        qkv[2] = qkv[1]
    pairs = [qkv, [stem + 'self_attn.o_proj'],
             [stem + 'mlp.gate_proj', stem + 'mlp.up_proj'], [stem + 'mlp.down_proj']]
    result = []
    for names in pairs:
        n = sum(header[name + '.weight_packed']['shape'][0] for name in names)
        k = header[names[0] + '.weight_packed']['shape'][1] * 8
        result.append({'path': str(weight_path), 'group_stems': tuple(names), 'group_shape': (n, k), 'layer': layer})
    return result


def native_fake():
    native = SimpleNamespace(_GPU_CACHE={}, _CPU_CACHE={}, _CPU_PREPARED_MIRROR_ENABLED=False,
                             _CPU_INPUT_LAYOUT_CACHE_ENABLED=True, GPU_LAYER_LIMIT_BYTES=306561024,
                             require=require, cache_readout=lambda: {})
    created = {}

    def clear():
        native._GPU_CACHE.clear()

    def store(device, layer, key, values):
        current = native._GPU_CACHE.get(device)
        if current is None or current['layer'] != layer:
            current = {'layer': layer, 'items': {}, 'bytes': 0}
            native._GPU_CACHE[device] = current
        if key not in current['items']:
            current['items'][key] = values
            current['bytes'] += sum(v.numel() * v.element_size() for v in values)
        return current['items'][key]

    def prepare(spec, device):
        key = spec['path'], spec['group_stems'], spec['group_shape']
        current = native._GPU_CACHE.get(device.index)
        if current is not None and current['layer'] == spec['layer'] and key in current['items']:
            return current['items'][key]
        n, k = spec['group_shape']
        values = Value((n, k // 8), 'int32', 4), Value((n, k // 32), 'BF16', 2)
        created[key] = values
        return store(device.index, spec['layer'], key, values)

    native.clear_native_marlin_gpu_cache = clear
    native._cache_current_layer, native._native_prepared = store, prepare
    return native, SimpleNamespace(clear_native_marlin_gpu_cache=clear), created


checks = []
device = SimpleNamespace(index=0)


def exercise(first, last, hot, cap, expected_misses, expected_h2d, expected_extra):
    native, norms, created = native_fake()
    originals = norms.clear_native_marlin_gpu_cache, native._native_prepared, native.cache_readout
    with cache.hot_layer_retention(native, norms, hot, cap, first, last) as (stats, clear):
        for layer in list(range(first, last + 1)) + list(range(last - 1, first - 1, -1)):
            for group in groups(layer):
                for _ in range(2):
                    native._native_prepared(group, device)
                    norms.clear_native_marlin_gpu_cache()
        clear()
        assert stats['actual_preparation_misses'] == expected_misses
        assert stats['logical_H2D_input_bytes'] == expected_h2d
        assert stats['maximum_extra_vs_current_layer_bytes'] == expected_extra
        assert stats['maximum_held_bytes'] <= cap and stats['explicit_update_clears'] == 1
    assert stats['methods_restored'] and stats['held_empty'] and native._GPU_CACHE == {}
    assert originals == (norms.clear_native_marlin_gpu_cache, native._native_prepared, native.cache_readout)
    return stats


small = exercise(4, 5, (4, 5), 575963136, 8, 575963136, 269402112)
checks.append('Two real layer4/5 metadata geometries:8 misses versus12 one-layer;269402112 fewer bytes; exact575963136 resident/269402112 extra; complete clear and method restoration')
full = exercise(0, 59, tuple(range(53, 60)), 1960132608, 452, 31111299072, 1653571584)
checks.append('Full source-derived ascending/descending geometry:452 misses versus476; exact31,111,299,072 input bytes; extra1,653,571,584B with original306561024 current-layer cap unchanged')

for failure in ('cap', 'order', 'incomplete', 'mutation'):
    native, norms, created = native_fake()
    originals = norms.clear_native_marlin_gpu_cache, native._native_prepared, native.cache_readout
    caught = False
    try:
        with cache.hot_layer_retention(native, norms, (4, 5), 1 if failure == 'cap' else 575963136, 4, 5) as (_, clear):
            for group in groups(4):
                native._native_prepared(group, device)
            if failure == 'incomplete':
                clear()
            elif failure == 'order':
                native._native_prepared(groups(3)[0], device)
            else:
                for group in groups(5):
                    native._native_prepared(group, device)
                if failure == 'mutation':
                    key = groups(4)[0]
                    created[(key['path'], key['group_stems'], key['group_shape'])][0]._version += 1
                    native._native_prepared(key, device)
    except RuntimeError:
        caught = True
    assert caught and native._GPU_CACHE == {}
    assert originals == (norms.clear_native_marlin_gpu_cache, native._native_prepared, native.cache_readout)
    checks.append('Reject ' + failure + ' and restore all methods/caches on exception')

result = {'schema': 'sft31_hot_layer_cache_CPU_proof_v1', 'status': 'PASS', 'checks': checks,
          'small_geometry': small, 'prospective_full_geometry': full,
          'source_sha256': {str(path): hashlib.sha256(path.read_bytes()).hexdigest(),
                            str(Path(__file__).resolve()): hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
          'checkpoint_header': {'path': str(weight_path), 'header_bytes': size,
                                'header_sha256': hashlib.sha256(raw_header).hexdigest(), 'full_weights_read': False},
          'scope': 'Fake prepared-tensor metadata proves ledger/traversal/failure branches only. No GPU allocation, actual data-byte identity, runtime FSDP peak or throughput/quality qualification.',
          'resources': {'CPU': 47, 'threads': 1, 'AS_cap_bytes': 1024**3,
                        'actual_VmHWM_bytes': int(next(l.split()[1] for l in Path('/proc/self/status').read_text().splitlines() if l.startswith('VmHWM:'))) * 1024,
                        'seconds': time.monotonic() - start, 'framework_imports': 0, 'GPU_calls': 0}}
output = HERE / (PREFIX + 'CPU-proof-result-v1.json')
with output.open('x') as stream:
    json.dump(result, stream, indent=2, allow_nan=False)
    stream.write('\n')
print(json.dumps({'result': str(output), 'sha256': hashlib.sha256(output.read_bytes()).hexdigest(),
                  'status': result['status'], 'checks': len(checks), 'resources': result['resources']}))
