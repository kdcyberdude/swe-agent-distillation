"""Default-off admitted 5090/4090 scope; frozen 32/8-stream arithmetic reused."""
from contextlib import contextmanager
from importlib import import_module

ORIGINAL = 'gemma_tiled_efficient_training_v8'
BACKENDS = {8: 'gemma_V8_eight_stable_streams_component_v1',
            32: 'gemma_V8_thirtytwo_stable_streams_component_v1'}
UUIDS = ('GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4', 'GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67',
         'GPU-ef79a5da-b848-4f9d-0757-fef2c475b445', 'GPU-7e8e4db9-0d09-83aa-6c18-5107564e3dc7',
         'GPU-7cd4029c-4d25-a4fb-f511-553261bcb77c', 'GPU-1738707b-dfa6-96df-839a-a291d4272011')
BUSES = ('00000000:01:00.0', '00000000:02:00.0', '00000000:21:00.0',
         '00000000:C1:00.0', '00000000:C2:00.0', '00000000:E1:00.0')
EIGHT_CLOSED_SHA = 'abfaac78cd8968c7c1eade59a3953225afd46ac8e510f4bd62a4c3acaa9f8eb8'
THIRTYTWO_CLOSED_SHA = '1e05f3f60266854cee43bb193a11a2a3f1a641d6d35c73ef168e2d7f99939b2a'
_ACTIVE = False
_CLOSED = True


def _require(ok, message):
    if not ok:
        raise RuntimeError(message)


def selected_stream_count(manifest, admission, identity):
    """Consume upstream verified dictionaries; this is not a live admission gate."""
    rank = identity.get('physical_index')
    _require(type(rank) is int and rank in range(6) and type(identity.get('rank')) is int and identity['rank'] == rank,
             'Exact admitted physical rank0..5 required; unknown devices never select32')
    request = manifest.get('resource_request', {})
    sha = admission.get('manifest_sha256')
    _require(admission.get('root_authorized_once') is True
             and admission.get('all_selected_GPUs_released_before_launch') is True
             and isinstance(sha, str) and len(sha) == 64 and all(c in '0123456789abcdef' for c in sha)
             and identity.get('manifest_sha256') == sha
             and request.get('physical_gpu_indices') == list(range(6))
             and request.get('gpu_uuids') == list(UUIDS),
             'Previously verified admission, manifest digest and exact six-card roster required')
    count = 32 if rank in (0, 1, 5) else 8
    name = 'NVIDIA GeForce RTX ' + ('5090' if count == 32 else '4090')
    _require(identity.get('GPU_uuid') == UUIDS[rank] and identity.get('GPU_name') == name
             and identity.get('pci_bus_id') == BUSES[rank], 'Exact authoritative PCI/NVML GPU identity required')
    return count


@contextmanager
def attention_scope(policy, device, *, enabled=False, maximum_sequence_length=None,
                    manifest=None, admission=None, admitted_identity=None, qualification=None):
    """Whole-group long fallback precedes fast imports and stream construction.

    The ROOT caller must verify source/owner/lease/manifest bytes and allocator
    before policy construction. These supplied dictionaries cannot earn admission.
    """
    global _ACTIVE, _CLOSED
    _require(type(enabled) is bool and not _ACTIVE, 'Explicit bool selection and nonnested attention scope required')
    state = {'enabled': False, 'requested_enabled': enabled, 'selected_stream_count': None,
             'selected_backend': None, 'all61_original_configs_restored': False, 'scope_statistics': None}
    if not enabled:
        state['fallback'] = 'default_off'
        yield state
        return
    _require(type(maximum_sequence_length) is int and maximum_sequence_length > 0,
             'Actual positive whole-group maximum sequence length required')
    if maximum_sequence_length > 8767:
        state['fallback'] = 'whole_group_original_V8_long'
        yield state
        return
    _require(not _ACTIVE and qualification is not None
             and qualification.get('both_actual_eight_and_thirtytwo_stream_components_qualified') is True
             and qualification.get('eight_component_closed_sha256') == EIGHT_CLOSED_SHA
             and qualification.get('thirtytwo_component_closed_sha256') == THIRTYTWO_CLOSED_SHA,
             'One scope and exact naturally closed eight/32 global/local component evidence required')
    _require(all(isinstance(row, dict) for row in (manifest, admission, admitted_identity)),
             'Checked manifest/admission/authoritative identity dictionaries required')
    count = selected_stream_count(manifest, admission, admitted_identity)
    configs = [policy.config, *[layer.self_attn.config for layer in policy.text_model.layers]]
    _require(len(configs) == 61 and all(config._attn_implementation == ORIGINAL for config in configs),
             'All61 original V8 configs required before the bounded branch')
    distinct = {id(config): config for config in configs}
    backend = BACKENDS[count]
    leaf = import_module(backend)  # First possible Torch-backed import, after every selection gate.
    _require(leaf.register_training_backend() == backend, 'Exact selected frozen training backend required')
    state.update(enabled=True, selected_stream_count=count, selected_backend=backend,
                 physical_index=admitted_identity['physical_index'])
    _ACTIVE, _CLOSED = True, False
    try:
        with leaf.stream_scope(device):
            for config in distinct.values():
                config._attn_implementation = backend
            try:
                yield state
            finally:
                for config in distinct.values():
                    config._attn_implementation = ORIGINAL
                state['all61_original_configs_restored'] = all(config._attn_implementation == ORIGINAL for config in configs)
    finally:
        _ACTIVE = False
        state['scope_statistics'] = leaf.scope_readout()
    stats = state['scope_statistics']
    _require(state['all61_original_configs_restored'] is True
             and stats['closed'] is True and stats['state_cleared'] is True and stats['all_streams_fenced'] is True
             and stats['fenced_streams'] == [True] * count
             and len(stats['stream_handles']) == len(set(stats['stream_handles'])) == count
             and stats['eligible_backwards'] > 0 and stats['eligible_forwards'] >= stats['eligible_backwards']
             and stats['inner_calls'] == stats['drained_calls'] > 0 and stats['max_pending_calls'] == count,
             'Selected stable streams must fully drain/fence/clear before gradient inspection or Step')
    _CLOSED = True


def require_closed():
    _require(not _ACTIVE and _CLOSED, 'Attention scope live or failed before gradient inspection or Step')
