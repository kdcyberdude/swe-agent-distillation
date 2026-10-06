"""ROOT-only exact natural closure for the eight/async CURRENT candidate; default dry."""
from types import FunctionType
import root_close_native_CURRENT_shared_MLP_stream_cycle_v1 as __close_original

globals().update({name: value for name, value in vars(__close_original).items() if not name.startswith('__')})
import sys
sys.path.insert(0, str(LAB / 'adapters'))
import native_CURRENT_eight_async_gate_v1 as eight
for _name, _value in vars(__close_original).items():
    if isinstance(_value, FunctionType) and _value.__globals__ is vars(__close_original):
        result = FunctionType(_value.__code__, globals(), _value.__name__, _value.__defaults__, _value.__closure__)
        result.__kwdefaults__ = _value.__kwdefaults__; globals()[_name] = result
IDENTITIES = {eight.IDENT: 'candidate'}
_eight_identity_core = validate_identity
_eight_rows_core = validate_rows


def validate_identity(artifact, manifest, owner, admission, release, packet):
    _eight_identity_core(artifact, manifest, owner, admission, release, packet)
    eight.source_gate(manifest)
    profile = manifest['runtime_contract']['controlled_CURRENT_execution']
    require(profile['profile'] == eight.PROFILE and profile['eight_async_execution'] == manifest['eight_async_execution'],
        'Actual eight/async execution must be explicit alongside immutable numerical CORE')


def validate_rows(metadata, p4, rows, preclips, manifest, owner, packet):
    _eight_rows_core(metadata, p4, rows, preclips, manifest, owner, packet)
    for key, before in preclips.items():
        eight.require_scope(before)
        memory = before['actual_eight_async_allocator']; request = manifest['resource_request']
        require(max(memory['peak_allocated_bytes'], memory['peak_reserved_bytes']) <= request['per_gpu_peak_vram_gib_estimate_by_index'][int(key)] * 2**30
            and memory['device_free_bytes'] >= request['per_gpu_reserve_gib'] * 2**30,
            'Unchanged actual driver-pool peak and device-free reserve required')


if __name__ == '__main__': main()
