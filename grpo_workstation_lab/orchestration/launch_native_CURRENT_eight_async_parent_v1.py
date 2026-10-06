"""Candidate-only eight/async CURRENT successor; default dry, no runtime actions."""
import ast
import textwrap
from types import FunctionType

import launch_native_CURRENT_shared_MLP_stream_cycle_parent_v6 as __eight_parent_source

globals().update({name: value for name, value in vars(__eight_parent_source).items() if not name.startswith('__')})
__parent_source = vars(__eight_parent_source)['__parent_source']
__environment_source_v5 = vars(__eight_parent_source)['__environment_source_v5']
sys.path.insert(0, str(G / 'adapters'))
import native_CURRENT_eight_async_gate_v1 as eight

PARENT_PACKET = eight.PACKET
IDENTITIES = {'candidate': (eight.IDENT, 29838)}
_allocator_changes = 0
_entry_changes = 0
_runtime_changes = 0
for _name, _value in vars(__eight_parent_source).items():
    if not isinstance(_value, FunctionType) or _value.__globals__ is not vars(__eight_parent_source): continue
    _constants = []
    for _constant in _value.__code__.co_consts:
        if _constant == 'PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True':
            _constant = 'PYTORCH_CUDA_ALLOC_CONF=' + eight.ALLOCATOR; _allocator_changes += 1
        elif _constant == 'adapters/native_CURRENT_shared_MLP_stream_update_v2.py':
            _constant = 'adapters/native_CURRENT_eight_async_update_v1.py'; _entry_changes += 1
        _constants.append(_constant)
    _code = _value.__code__.replace(co_consts=tuple(_constants))
    # Both cpu_ready aliases use the same exact old function; change only its import.
    if _value.__name__ == 'cpu_ready' and 'native_CURRENT_shared_MLP_stream_runtime_v1' in _code.co_names:
        _code = _code.replace(co_names=tuple('native_CURRENT_eight_async_runtime_v1'
            if name == 'native_CURRENT_shared_MLP_stream_runtime_v1' else name for name in _code.co_names))
        _runtime_changes += 1
    _bound = FunctionType(_code, globals(), _value.__name__, _value.__defaults__, _value.__closure__)
    _bound.__kwdefaults__ = _value.__kwdefaults__; globals()[_name] = _bound
c.require(_allocator_changes > 0 and _entry_changes > 0 and _runtime_changes > 0,
    'Exact working allocator, candidate entry and CPU construction seams required')
_eight_parent_build = build
_original_candidate_gate = candidate_source_gate


def candidate_source_gate(manifest):
    # Old actual BASE storage/MLP and immutable CURRENT baseline proofs stay truthful.
    _original_candidate_gate(manifest)
    actual = eight.source_gate(manifest, require_pins=False)
    manifest['source_sha256'].update(actual['source_sha256'])
    eight.source_gate(manifest)


def build(args):
    c.require(args.controlled_arm in (None, 'candidate'), 'No new baseline arm or rollout repeat admitted')
    manifest, ready = _eight_parent_build(args)
    if manifest is None: return manifest, ready  # Original whole long dispatch already ran before fast construction.
    c.require(manifest['id'] == eight.IDENT and manifest['controlled_arm'] == 'candidate', 'One new exact candidate namespace required')
    command = manifest['command']; boundary = command.index('/usr/bin/python3')
    c.require('PYTORCH_CUDA_ALLOC_CONF=' + eight.ALLOCATOR in command[:boundary]
        and not any(value.startswith('PYTORCH_ALLOC_CONF=') for value in command[:boundary]),
        'Only original expandable-segment alias replaced before coordinator Torch import')
    command.insert(boundary, 'PYTORCH_ALLOC_CONF=' + eight.ALLOCATOR)
    # Workers/source0 inherit both aliases from this owned coordinator.
    c.require(command[command.index('/usr/bin/python3'):] == manifest['coordinator_command'],
        'Original coordinator and all shared build/update command boundaries retained')
    c.require(manifest['resource_request']['host_ram_peak_gib_estimate'] == 160
        and manifest['resource_request']['host_ram_reserve_gib'] == 32
        and manifest['resource_request']['per_gpu_peak_vram_gib_estimate_by_index'] == [27,27,23,23,23,27]
        and manifest['resource_request']['per_gpu_reserve_gib'] == .4,
        'Original whole host and per-card budgets must remain unchanged')
    return manifest, ready


if __name__ == '__main__': main()
