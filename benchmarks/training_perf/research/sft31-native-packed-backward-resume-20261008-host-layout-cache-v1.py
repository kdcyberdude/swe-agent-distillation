"""Default-unused exact native CPU-layout files with one current mapping owner."""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import struct
import sys

NATIVE_SHA = '0c8dd417974f434467fdd6ef72d4b881bc07c7757a3fe17b2854aa47d05506e8'


def require(value, message):
    if not value:
        raise RuntimeError(message)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def stat(path):
    s = Path(path).stat()
    return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns]


def read(path):
    require(Path(path).stat().st_size < 8 * 1024**2, 'Bounded data manifest')
    return json.loads(Path(path).read_text())


def header(path):
    with Path(path).open('rb') as stream:
        size = struct.unpack('<Q', stream.read(8))[0]
        require(0 < size < 2 * 1024**2, 'Bounded safetensors header')
        raw = stream.read(size)
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def geometry(items, layer):
    stem = 'model.language_model.layers.' + str(layer) + '.'
    qkv = [stem + 'self_attn.' + s for s in ('q_proj', 'k_proj', 'v_proj')]
    if qkv[2] + '.weight_packed' not in items:
        qkv[2] = qkv[1]
    result = []
    for names in (qkv, [stem + 'self_attn.o_proj'],
                  [stem + 'mlp.gate_proj', stem + 'mlp.up_proj'], [stem + 'mlp.down_proj']):
        n = sum(items[s + '.weight_packed']['shape'][0] for s in names)
        k = items[names[0] + '.weight_packed']['shape'][1] * 8
        result.append({'group_stems': names, 'group_shape': [n, k], 'payload_bytes': n * k * 9 // 16})
    return result


def full_checkpoint_receipt(pin, checkpoint):
    require(sha(pin['path']) == pin['sha256'], 'Earned original full-checkpoint receipt pin')
    value = read(pin['path'])
    identity = value['current_file_identity']
    require(value['status'] == 'pass' and value['original_full_hash_matches'] is True
            and value['full_payload_hash_freshly_recomputed'] is True and value['model_modified'] is False
            and value['model_path'] == checkpoint['path']
            and [identity[k] for k in ('device', 'inode', 'size', 'mtime_ns')] == checkpoint['stat']
            and value['boot_id'] == Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
            'Same boot/stat original full-checkpoint hash evidence reused')
    return value['sha256']


def validate_data(path, digest):
    """Hash derived files once before the timed operation, independently of mapping."""
    require(sha(path) == digest, 'Immutable derivation manifest pin')
    value = read(path)
    require(value['schema'] == 'native_original_CPU_layout_derived_data_v1'
            and value['native_source_sha256'] == NATIVE_SHA, 'Exact original native derivation')
    checkpoint = value['checkpoint_identity']
    require(stat(checkpoint['path']) == checkpoint['stat']
            and header(checkpoint['path'])[1] == checkpoint['header_sha256'], 'Original checkpoint current identity')
    if value['scope'] == 'FULL240':
        pin = value['checkpoint_full_identity_receipt']
        require(full_checkpoint_receipt(pin, checkpoint) == checkpoint['full_sha256'],
                'Earned full-checkpoint receipt reused')
    for layer in value['layers']:
        artifact = layer['artifact']
        before = stat(artifact['path'])
        require(before == artifact['stat'] and Path(artifact['path']).stat().st_mode & 0o222 == 0,
                'Read-only derived layer size/stat')
        require(sha(artifact['path']) == artifact['sha256'] and stat(artifact['path']) == before
                and header(artifact['path'])[1] == artifact['header_sha256'], 'Actual complete derived layer content pin')
    return {'schema': 'actual_native_CPU_layout_data_validation_v1', 'manifest_path': str(Path(path).resolve()),
            'manifest_sha256': digest, 'layers': value['layers'], 'checkpoint_identity': checkpoint,
            'all_artifact_hashes_checked': True}


@contextmanager
def mapped_input_layout_cache(native, manifest_path, manifest_sha256, validation):
    """Keep arithmetic and native GPU preparation unchanged; map only one layer."""
    from safetensors import safe_open
    require(sha(native.__file__) == NATIVE_SHA and sha(manifest_path) == manifest_sha256,
            'Frozen native source and exact derived-data manifest')
    manifest = read(manifest_path)
    require(validation == {'schema': 'actual_native_CPU_layout_data_validation_v1',
            'manifest_path': str(Path(manifest_path).resolve()), 'manifest_sha256': manifest_sha256,
            'layers': manifest['layers'], 'checkpoint_identity': manifest['checkpoint_identity'],
            'all_artifact_hashes_checked': True}, 'Actual complete content validation required before timing')
    require(native._CPU_INPUT_LAYOUT_CACHE_ENABLED and not native._CPU_PREPARED_MIRROR_ENABLED
            and not native._CPU_INPUT_LAYOUT_CACHE and native._CPU_INPUT_LAYOUT_LAYER is None,
            'Original empty one-layer CPU input cache in gpu_only mode')
    layers = {row['layer']: row for row in manifest['layers']}
    original = native._cpu_input_layout, native.cache_readout, native.clear_native_marlin_caches
    owner, current_path = None, None
    identities, seen = {}, set()
    stats = {'mapping_opens': 0, 'mapping_hits': 0, 'mapping_layer_releases': 0,
             'maximum_mapped_payload_bytes': 0, 'maximum_CPU_cache_bytes': 0,
             'versions_unchanged': True, 'current_layer_scope': True}

    def mapped_paths():
        text = Path('/proc/self/maps').read_text()
        return sorted(path for path in seen if path in text)

    def identity(pair):
        return tuple((id(v), v._version, tuple(v.shape), tuple(v.stride()),
                      v.storage_offset(), str(v.dtype)) for v in pair)

    def release(strict):
        nonlocal owner, current_path
        valid = all(identity(pair) == identities[key] for key, pair in native._CPU_INPUT_LAYOUT_CACHE.items())
        stats['versions_unchanged'] = stats['versions_unchanged'] and valid
        native._CPU_INPUT_LAYOUT_CACHE.clear()
        identities.clear()
        native._CPU_INPUT_LAYOUT_LAYER = None
        native._METRICS['CPU_input_layout_bytes'] = 0
        if owner is not None:
            owner.__exit__(None, None, None)
            owner, current_path = None, None
            stats['mapping_layer_releases'] += 1
        stats['unreleased_mapping_paths'] = mapped_paths()
        if strict:
            require(valid, 'Retained readonly CPU layout versions changed')
            require(not stats['unreleased_mapping_paths'], 'Outstanding tensor/storage alias blocks layer mapping release')

    def layout(spec):
        nonlocal owner, current_path
        checkpoint = manifest['checkpoint_identity']
        require(str(Path(spec['path']).resolve()) == checkpoint['path']
                and list(spec['checkpoint_stat']) == checkpoint['stat'] == stat(spec['path']),
                'Original immutable checkpoint/spec identity')
        layer = spec['layer']
        require(layer in layers, 'Only declared derived layers')
        record = layers[layer]
        artifact = record['artifact']
        require(stat(artifact['path']) == artifact['stat'], 'Derived layer unchanged at every access')
        if native._CPU_INPUT_LAYOUT_LAYER != layer:
            had_layer = native._CPU_INPUT_LAYOUT_LAYER is not None
            release(True)
            if had_layer:
                native._METRICS['CPU_input_layer_evictions'] += 1
            owner = safe_open(artifact['path'], framework='pt', device='cpu')
            owner.__enter__()
            current_path = artifact['path']
            seen.add(current_path)
            native._CPU_INPUT_LAYOUT_LAYER = layer
            stats['mapping_opens'] += 1
            stats['maximum_mapped_payload_bytes'] = max(stats['maximum_mapped_payload_bytes'], record['payload_bytes'])
            require(record['payload_bytes'] <= native.CPU_LIMIT_BYTES, 'Original one-layer mapped payload bound')
        key = (spec['path'], spec['group_stems'], spec['group_shape'])
        if key in native._CPU_INPUT_LAYOUT_CACHE:
            pair = native._CPU_INPUT_LAYOUT_CACHE[key]
            require(identity(pair) == identities[key], 'Immutable CPU layout cache-hit versions')
            native._METRICS['CPU_input_layout_hits'] += 1
            stats['mapping_hits'] += 1
            return pair
        group = next((g for g in record['groups'] if tuple(g['group_stems']) == spec['group_stems']
                      and tuple(g['group_shape']) == spec['group_shape']), None)
        require(group is not None, 'Exact ordered native group including duplicate K-for-V')
        pair = tuple(owner.get_tensor(group[name]['key']) for name in ('q', 'scales'))
        for tensor, name in zip(pair, ('q', 'scales')):
            expected = group[name]
            require(str(tensor.dtype) == expected['dtype'] and list(tensor.shape) == expected['shape']
                    and list(tensor.stride()) == expected['stride'] and tensor.is_contiguous(), 'Exact native layout dtype/shape/stride')
        size = group['payload_bytes']
        require(native._METRICS['CPU_input_layout_bytes'] + size <= native.CPU_LIMIT_BYTES,
                'Original current-layer CPU input-layout byte cap')
        native._CPU_INPUT_LAYOUT_CACHE[key] = pair
        identities[key] = identity(pair)
        native._METRICS['CPU_input_layout_bytes'] += size
        native._METRICS['CPU_input_layout_misses'] += 1
        native._METRICS['CPU_input_peak_layout_bytes'] = max(native._METRICS['CPU_input_peak_layout_bytes'],
                                                           native._METRICS['CPU_input_layout_bytes'])
        stats['maximum_CPU_cache_bytes'] = max(stats['maximum_CPU_cache_bytes'], native._METRICS['CPU_input_layout_bytes'])
        require(mapped_paths() == [current_path], 'Exactly one active derived layer mapping')
        return pair

    def readout():
        return {**original[1](), 'mapped_CPU_input_layouts': dict(stats)}

    def clear():
        release(True)
        original[2]()

    native._cpu_input_layout, native.cache_readout, native.clear_native_marlin_caches = layout, readout, clear
    try:
        yield stats
    finally:
        failing = sys.exc_info()[0] is not None
        try:
            release(not failing)
        finally:
            native._cpu_input_layout, native.cache_readout, native.clear_native_marlin_caches = original
            stats['methods_restored'] = (native._cpu_input_layout, native.cache_readout, native.clear_native_marlin_caches) == original
            stats['CPU_cache_empty'] = not native._CPU_INPUT_LAYOUT_CACHE
            stats['all_mapping_owners_released'] = not mapped_paths()
