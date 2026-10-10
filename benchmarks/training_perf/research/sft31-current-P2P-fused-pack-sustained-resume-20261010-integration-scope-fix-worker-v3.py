"""Default-off V3: retain original P2 scope-loader wrapper around manual context."""
import hashlib
import importlib.util
from pathlib import Path

_scope_here = Path(__file__).resolve().parent
_scope_old = 'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-mount-fix-'
_scope_new = 'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-scope-fix-'
_scope_provider = _scope_here / (_scope_old + 'worker-v2.py')
if hashlib.sha256(_scope_provider.read_bytes()).hexdigest() != '1e3b4a2210e698b7e3a4189229c081d309aeec1cfebf98f4776702769d19a23d':
    raise ValueError('Frozen failed actual mount V2 worker')
_scope_spec = importlib.util.spec_from_file_location('frozen_actual_mount_V2_scope_control', _scope_provider)
_scope_v2 = importlib.util.module_from_spec(_scope_spec); _scope_spec.loader.exec_module(_scope_v2)
# Keep the reviewed mount guard bound to its exact frozen ledger/provider namespace.
validate_mount_transition = _scope_v2.validate_mount_transition
_mount_refs, _mount_pinned = _scope_v2._mount_refs, _scope_v2._mount_pinned
_scope_source = _scope_v2.seams.change(_scope_v2._mount_source, (
    ("PREFIX = '" + _scope_old + "'", "PREFIX = '" + _scope_new + "'"),
    ("f'prepare-{mode}-v2.json'", "f'prepare-{mode}-v3.json'"),
    ("f'admitted-{mode}-v2.json'", "f'admitted-{mode}-v3.json'"),
    ("PREFIX + 'controller-v2.py'", "PREFIX + 'controller-v3.py'"),
    ('    v4.raw_route_context = route.raw_route_context = gpu.raw_route_context',
     '    route.raw_route_context = v4.raw_route_context  # Original factory-loader swap calls the new gpu context.')))
exec(compile(_scope_source, __file__ + ':whole_mount_V2_scope_inverse', 'exec'), globals())
