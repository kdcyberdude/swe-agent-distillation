"""ID2 fresh parent; original static-first earned-pin merge unchanged."""
from types import FunctionType, SimpleNamespace
from pathlib import Path as _Path
__fresh_source = _Path(__file__).resolve()
import launch_native_CURRENT_assigned_six_preparation_original_fresh_v1 as __prior_namespace

globals().update({name: value for name, value in vars(__prior_namespace).items() if not name.startswith('__')})
for _private in ('__source', '__heterogeneous_fresh_source', '__outer_fresh_source', '__fresh_parent_original'):
    globals()[_private] = vars(__prior_namespace)[_private]
import native_CURRENT_assigned_six_preparation_original_fresh_worker_v2 as worker
import native_CURRENT_assigned_six_preparation_runtime_v2 as current
FRESH_SOURCE = __fresh_source
PARENT_PACKET = current.ASSIGNED_PACKET
WORKER = Path(worker.__file__)
RESTORE_IDENT = 'RESUMNATIVEK6RESTOREV6CURRENTASSIGNEDSIXPREP2'
PORT = 29856
eight = SimpleNamespace(**{**vars(__prior_namespace.eight), 'IDENT': current.IDENT,
    'RESTORE_IDENT': RESTORE_IDENT, 'PACKET': PARENT_PACKET, 'source_gate': current.assigned_source_gate})
update_manifest_link = None
_changes_v2 = 0
for _name, _value in vars(__prior_namespace).items():
    if not isinstance(_value, FunctionType) or _value.__globals__ is not vars(__prior_namespace): continue
    _constants = []
    for _constant in _value.__code__.co_consts:
        if isinstance(_constant, str):
            _constant = _constant.replace('RESUMNATIVEK6RESTOREV6CURRENTASSIGNEDSIXPREP1', RESTORE_IDENT)
            if 'import native_CURRENT_assigned_six_preparation_original_fresh_worker_v1 as restore' in _constant:
                _constant = _constant.replace('import native_CURRENT_assigned_six_preparation_original_fresh_worker_v1 as restore',
                    'import native_CURRENT_assigned_six_preparation_original_fresh_worker_v2 as restore')
                _changes_v2 += 1
        _constants.append(_constant)
    _bound = FunctionType(_value.__code__.replace(co_consts=tuple(_constants)), globals(),
        _value.__name__, _value.__defaults__, _value.__closure__)
    _bound.__kwdefaults__ = _value.__kwdefaults__; globals()[_name] = _bound
c.require(_changes_v2 == 1, 'Only the original fresh child import is rebound for ID2')

if __name__ == '__main__': main()
