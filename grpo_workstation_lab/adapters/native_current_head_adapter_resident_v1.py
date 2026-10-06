"""Reuse actual all-PP selected adapter byte/mapping witness at a new pinned export."""
from pathlib import Path
from types import FunctionType, SimpleNamespace

import postupdate27_resident_hook_v1 as _previous_resident
import native_current_head_adapter_contract_v1 as contract

for name, value in _previous_resident.__dict__.items():
    if not name.startswith('__'):
        globals()[name] = value
for name, value in _previous_resident.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is _previous_resident.__dict__:
        bound = FunctionType(value.__code__, globals(), value.__name__, value.__defaults__, value.__closure__)
        bound.__kwdefaults__ = value.__kwdefaults__
        globals()[name] = bound

_original_before = before_request
_original_after = after_request_finished


def before_request(runner, request, native):
    contract.require_immutable_export(_export)
    return _original_before(runner, request, native)


def after_request_finished(runner, native):
    contract.require_immutable_export(_export)
    result = _original_after(runner, native)
    contract.require_immutable_export(_export)
    return result


def install():
    global controls, _export
    manifest, _artifact = contract.admission(__file__)
    _export = contract.export_identity(manifest)
    cfg = manifest['current_head_capture']
    controls = SimpleNamespace(ROOT=contract.source.ROOT, MODEL=contract.source.MODEL,
        ALIAS=cfg['policy_alias'], UPDATED=Path(cfg['adapter_directory']), POLICY_VERSION=cfg['policy_version'],
        sha=contract.source.sha, export_identity=lambda: _export)
    frozen.capture_base_resident = bounded.capture_base_resident
    frozen.capture_after_request = bounded.capture_after_request
    frozen.before_request = before_request
    frozen.after_request_finished = after_request_finished
