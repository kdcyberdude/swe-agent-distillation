"""New fresh namespace; original restore plus static-first earned-pin merge."""
from types import FunctionType, SimpleNamespace
from pathlib import Path as _Path
FRESH_SOURCE = _Path(__file__).resolve()
import launch_native_CURRENT_connections_outer_MLP_fresh_parent_v1 as __source

globals().update({name: value for name, value in vars(__source).items() if not name.startswith('__')})
for _private in ('__heterogeneous_fresh_source', '__outer_fresh_source', '__fresh_parent_original'):
    globals()[_private] = vars(__source)[_private]
import native_CURRENT_assigned_six_preparation_original_fresh_worker_v1 as worker
import native_CURRENT_assigned_six_preparation_runtime_v1 as current
PARENT_PACKET = current.ASSIGNED_PACKET
WORKER = Path(worker.__file__)
RESTORE_IDENT = 'RESUMNATIVEK6RESTOREV6CURRENTASSIGNEDSIXPREP1'
PORT = 29856
eight = SimpleNamespace(**{**vars(__source.eight), 'IDENT': current.IDENT,
    'RESTORE_IDENT': RESTORE_IDENT, 'PACKET': PARENT_PACKET, 'source_gate': current.assigned_source_gate})
update_manifest_link = None
_replacements = {
    'RESUMNATIVEK6RESTOREV6CURRENTCONNECTIONSOUTERMLP1': RESTORE_IDENT,
    'native_CURRENT_connections_outer_MLP_v1_CPU_candidate': 'native_CURRENT_assigned_six_preparation_parent_v1_CPU_preparation',
    'native_CURRENT_connections_outer_MLP_v1_independent_source_review': 'native_CURRENT_assigned_six_preparation_v1_independent_source_review',
    'connections_execution': 'assigned_preparation'}
_changes = {'descriptor': 0, 'entry': 0, 'port': 0}
for _name, _value in vars(__source).items():
    if not isinstance(_value, FunctionType) or _value.__globals__ is not vars(__source): continue
    _constants = []
    for _constant in _value.__code__.co_consts:
        if type(_constant) is int and _constant == 29854:
            _constant = PORT; _changes['port'] += 1
        if isinstance(_constant, str):
            if _constant == 'connections_execution': _changes['descriptor'] += 1
            _constant = _replacements.get(_constant, _constant)
            if 'import native_CURRENT_connections_outer_MLP_fresh_restore_worker_v1 as restore' in _constant:
                _constant = _constant.replace('import native_CURRENT_connections_outer_MLP_fresh_restore_worker_v1 as restore',
                    'import native_CURRENT_assigned_six_preparation_original_fresh_worker_v1 as restore')
                _changes['entry'] += 1
        _constants.append(_constant)
    _bound = FunctionType(_value.__code__.replace(co_consts=tuple(_constants)), globals(),
        _value.__name__, _value.__defaults__, _value.__closure__)
    _bound.__kwdefaults__ = _value.__kwdefaults__; globals()[_name] = _bound
c.require(_changes == {'descriptor': 1, 'entry': 1, 'port': 2}, 'Only fresh descriptor/worker/port bindings change')
_original_validate = validate_manifest_without_writing


def source_pins():
    pins = dict(c.load(PARENT_PACKET)['source_sha256'])
    for path in (FRESH_SOURCE, WORKER):
        relative = str(path.relative_to(R))
        c.require(pins.get(relative) == p.sha(path), 'Combined packet must pin every exact new fresh source')
    return dict(sorted(pins.items()))


def validate_manifest_without_writing(manifest):
    packet = current.checked(manifest['restore_CPU_candidate'])
    review = current.checked(manifest['independent_restore_source_review'])
    c.require(manifest['restore_CPU_candidate'] == {'path': str(PARENT_PACKET), 'sha256': p.sha(PARENT_PACKET)}
        and packet['kind'] == 'native_CURRENT_assigned_six_preparation_parent_v1_CPU_preparation'
        and packet['CPU_checks_status'] == 'pass' and packet['CUDA_initialized'] is False
        and packet['GPU_runtime_actions'] == 0
        and review['kind'] == 'native_CURRENT_assigned_six_preparation_v1_independent_source_review'
        and review['status'] == 'pass_CPU_source_scope_only' and review['independent_review'] is True
        and review['reviewed_packet'] == manifest['restore_CPU_candidate']
        and review['source_sha256'] == packet['source_sha256']
        and all(manifest['source_sha256'].get(name) == digest for name, digest in packet['source_sha256'].items()),
        'Exact static packet/review required before earned dynamic source merge')
    evidence = current.assigned_source_gate(current.checked(manifest['CURRENT_update_manifest']))
    pins = manifest['source_sha256']
    for relative, digest in evidence['source_sha256'].items():
        c.require(relative not in pins or pins[relative] == digest, 'Static and actual earned dynamic pins must agree')
        pins[relative] = digest
    manifest['source_sha256'] = dict(sorted(pins.items()))
    return _original_validate(manifest)


if __name__ == '__main__': main()
