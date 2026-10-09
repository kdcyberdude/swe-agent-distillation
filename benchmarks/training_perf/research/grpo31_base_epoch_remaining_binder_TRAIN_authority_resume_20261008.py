"""Original native authority for explicit independently prescribed TRAIN epochs."""
import hashlib
from pathlib import Path
from types import FunctionType

import grpo31_genuine_authority_v2_resume_20261008 as _TRAIN_original_authority

if hashlib.sha256(Path(_TRAIN_original_authority.__file__).read_bytes()).hexdigest() != 'e2b938cb9faeb416c3f1eeda074c43d57ab2be1ffc315bce89cfaeeb7d1faf29':
    raise ValueError('Frozen original BASE native authority changed')

_namespace = globals()
_own_file = __file__
for _name, _value in _TRAIN_original_authority.__dict__.items():
    if not _name.startswith('__'): _namespace[_name] = _value
PLAN = Path(_own_file).with_name('grpo31-base-remaining-independent-TRAIN-resume-20261008-source-packet-v2.json')
SCHEMA = 'grpo31_TRAIN_stable_epoch_BASE_native_authority_v1'
ACTOR_KIND = 'single5090_current31b_TRAIN_stable_epoch_BASE_actor_v1'
_constant_routes = {'grpo31_genuine_BASE_source_packet_v1': 'grpo31_TRAIN_stable_epoch_source_packet_v1',
    'GENUINE_BASE_DUAL_SCOPE_ONE_ATTEMPT': 'GENUINE_TRAIN_BASE_STABLE_OR_MULTIPLE_EPOCH_K6'}
_import_routes = {'grpo31_genuine_numeric_resume_20261008': 'grpo31_base_epoch_remaining_binder_TRAIN_numeric_resume_20261008'}
SEAMS = dict.fromkeys((*_constant_routes, *_import_routes), 0)
for _name, _value in _TRAIN_original_authority.__dict__.items():
    if isinstance(_value, FunctionType) and _value.__globals__ is _TRAIN_original_authority.__dict__:
        for _item in _value.__code__.co_consts:
            if isinstance(_item, str) and _item in _constant_routes: SEAMS[_item] += 1
        for _item in _value.__code__.co_names:
            if _item in _import_routes: SEAMS[_item] += 1
        _code = _value.__code__.replace(co_consts=tuple(_constant_routes.get(item, item) if isinstance(item, str) else item
            for item in _value.__code__.co_consts), co_names=tuple(_import_routes.get(item, item) for item in _value.__code__.co_names))
        _bound = FunctionType(_code, _namespace, _value.__name__, _value.__defaults__, _value.__closure__)
        _bound.__kwdefaults__ = _value.__kwdefaults__; _namespace[_name] = _bound
# The builder transformer contains the old source-packet kind as source data too.
if SEAMS != {'grpo31_genuine_BASE_source_packet_v1': 2,
    'GENUINE_BASE_DUAL_SCOPE_ONE_ATTEMPT': 1, 'grpo31_genuine_numeric_resume_20261008': 2}:
    raise ValueError('Exact typed TRAIN authority source/provenance/observer seams differ: ' + repr(SEAMS))

if __name__ == '__main__':
    print('{"status":"DEFAULT_OFF_SOURCE_AUTHORITY_ONLY","GPU_calls":0,"service_launches":0,"full_cycle_admission":false}')
