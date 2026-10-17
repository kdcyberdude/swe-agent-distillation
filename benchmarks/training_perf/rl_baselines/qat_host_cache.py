"""Keep native prepared W4 weights on CPU across generation layers."""

PREPARED_BYTES = 16535715840


def snapshot(torch, native, path):
    import hashlib
    values = native._CPU_CACHE
    if len(values) != 240 or sum(t.numel()*t.element_size() for pair in values.values() for t in pair) != PREPARED_BYTES:
        raise ValueError('Full original prepared-weight cache required for snapshot')
    hashes = {key: [hashlib.sha256(memoryview(t.contiguous().view(torch.uint8).numpy())).hexdigest()
                   for t in pair] for key, pair in values.items()}
    torch.save(values, path)
    return hashes


def reload(torch, native, path, hashes):
    import hashlib
    if native._CPU_CACHE:
        raise ValueError('Reload requires an empty prepared CPU cache')
    values = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    if set(values) != set(hashes):
        raise ValueError('Prepared-weight snapshot keys changed')
    for key, pair in values.items():
        actual = [hashlib.sha256(memoryview(t.contiguous().view(torch.uint8).numpy())).hexdigest() for t in pair]
        if actual != hashes[key]:
            raise ValueError('Prepared-weight snapshot bytes changed')
    native._CPU_CACHE.update(values)
    native._METRICS['CPU_prepared_bytes'] = sum(t.numel()*t.element_size() for pair in values.values() for t in pair)
    if native._METRICS['CPU_prepared_bytes'] != PREPARED_BYTES:
        raise ValueError('Prepared-weight snapshot byte count changed')


def install(native):
    # Called after factory construction: its topology checks still use the
    # original one-layer limit. Only prepared CPU cache lifetime changes.
    original = native._current_layer
    limit = native.CPU_LIMIT_BYTES
    if native._CPU_CACHE or native._GPU_CACHE or native._METRICS['native_forward_calls']:
        raise ValueError('Prepared host cache must precede native weight use')

    def current_layer(device, layer):
        cache = native._GPU_CACHE.get(device)
        if cache is None or cache['layer'] != layer:
            if cache is not None:
                native._METRICS['GPU_layer_transitions'] += 1
            native._GPU_CACHE[device] = cache = {'layer': layer, 'items': {}, 'bytes': 0}
        native._METRICS['GPU_current_layer_bytes'] = sum(
            value['bytes'] for value in native._GPU_CACHE.values())
        return cache

    def generation_mode(enabled):
        # Learner checkpoint inputs alone can occupy >113GiB across six ranks.
        # Release the92GiB rollout cache before saving those activations.
        native.clear_native_marlin_gpu_cache()
        native._CPU_CACHE.clear()
        native._METRICS['CPU_prepared_bytes'] = 0
        native.CPU_LIMIT_BYTES = PREPARED_BYTES if enabled else limit
        native._current_layer = current_layer if enabled else original

    generation_mode(True)

    def restore():
        if native._current_layer not in (current_layer, original):
            raise ValueError('Native cache lifetime binding changed unexpectedly')
        native._current_layer = original
        native.CPU_LIMIT_BYTES = limit
    return restore, generation_mode
