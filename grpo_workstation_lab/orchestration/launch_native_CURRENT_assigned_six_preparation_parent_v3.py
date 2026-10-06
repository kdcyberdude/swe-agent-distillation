"""Explicit bytecode environment; new namespace; frozen numeric937 unchanged."""
from types import FunctionType, SimpleNamespace
import launch_native_CURRENT_assigned_six_preparation_parent_v2 as __source

globals().update({name: value for name, value in vars(__source).items() if not name.startswith('__')})
for _private in ('__parent_source', '__heterogeneous_parent_source', '__outer_parent_source',
        '__eight_parent_source', '__environment_source_v5'):
    globals()[_private] = vars(__source)[_private]
import native_CURRENT_assigned_six_preparation_parent_support_v3 as support
PARENT_PACKET = support.PACKET
IDENTITIES = {'candidate': (support.IDENT, 29855)}
eight = SimpleNamespace(**{**vars(__source.eight), 'IDENT': support.IDENT})
_changes = {'entry': 0, 'runtime': 0}
for _name, _value in vars(__source).items():
    if not isinstance(_value, FunctionType) or _value.__globals__ is not vars(__source): continue
    _constants = tuple('adapters/native_CURRENT_assigned_six_preparation_update_v2.py'
        if value == 'adapters/native_CURRENT_assigned_six_preparation_update_v1.py' else value
        for value in _value.__code__.co_consts)
    _names = tuple('native_CURRENT_assigned_six_preparation_runtime_v2'
        if value == 'native_CURRENT_assigned_six_preparation_runtime_v1' else value
        for value in _value.__code__.co_names)
    _changes['entry'] += sum(a != b for a, b in zip(_constants, _value.__code__.co_consts))
    _changes['runtime'] += sum(a != b for a, b in zip(_names, _value.__code__.co_names))
    _bound = FunctionType(_value.__code__.replace(co_consts=_constants, co_names=_names), globals(),
        _value.__name__, _value.__defaults__, _value.__closure__)
    _bound.__kwdefaults__ = _value.__kwdefaults__; globals()[_name] = _bound
c.require(_changes['entry'] > 0 and _changes['runtime'] > 0, 'Exact new entry/runtime namespace seams required')
_assigned_v3_build = build


def validate_command_environment(command):
    values = [word.split('=', 1) for word in command[:command.index('/usr/bin/python3')]
        if '=' in word and not word.startswith('--')]
    environment = dict(values)
    c.require(len(environment) == len(values) and all(environment.get(key) == value
        for key, value in support.component.ENV.items()), 'Every original required service environment key must be explicit once')
    return environment


def build(args):
    manifest, ready = _assigned_v3_build(args)
    if manifest is None: return manifest, ready
    command = manifest['command']; boundary = command.index('/usr/bin/python3')
    c.require(not any(word.startswith('PYTHONDONTWRITEBYTECODE=') for word in command[:boundary]),
        'Only one explicit bytecode environment setting admitted')
    command.insert(boundary, 'PYTHONDONTWRITEBYTECODE=1')
    validate_command_environment(command)
    c.require(command[command.index('/usr/bin/python3'):] == manifest['coordinator_command'],
        'Original coordinator/training argument boundary remains exact')
    return manifest, ready


if __name__ == '__main__': main()
