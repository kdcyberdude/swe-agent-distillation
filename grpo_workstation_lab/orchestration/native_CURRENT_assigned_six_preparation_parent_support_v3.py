"""Unconsumed namespace only; original six-writer math and OMP4 gate retained."""
from contextlib import contextmanager
from types import FunctionType
import native_CURRENT_assigned_six_preparation_parent_support_v1 as __v1
import native_CURRENT_assigned_six_preparation_parent_support_v2 as __source

globals().update({name: value for name, value in vars(__source).items() if not name.startswith('__')})
IDENT = 'RESUMNATIVEK6UPDATECURRENTASSIGNEDSIXPREP2'
UNIT = 'grpo-lab-' + IDENT.lower() + '.service'
O = G / 'experiments' / IDENT
ENTRY = G / 'adapters/native_CURRENT_assigned_six_preparation_update_v2.py'
PACKET = G / 'reports/native_CURRENT_assigned_six_preparation_parent_v2_CPU_preparation.json'
for _name, _value in vars(__source).items():
    if isinstance(_value, FunctionType) and (_value.__globals__ is vars(__source) or _value.__globals__ is vars(__v1)):
        globals()[_name] = _bind(_value, globals())
_gate_namespace = dict(vars(component), IDENT=IDENT, UNIT=UNIT, O=O)
_owner_gate = _bind(component.owner_gate, _gate_namespace)
_gate_namespace.update(validate_manifest=lambda manifest, path: _validate_manifest(manifest, path, writer=True),
    runtime_owner=_runtime_owner)
_writer_gate_original = _bind(component.writer_gate, _gate_namespace,
    {'writer_commands': 'assigned_preparation_writer_commands', 'assignments': 'assigned_preparation_assignments'})
prepared_backing = contextmanager(_bind(__source.prepared_backing.__wrapped__, globals()))
