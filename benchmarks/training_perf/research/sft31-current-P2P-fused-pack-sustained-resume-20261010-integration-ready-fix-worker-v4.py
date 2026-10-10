"""Default-off V4: keep complete original MLP/P2/manual/raw context chain."""
import hashlib
import importlib.util
from pathlib import Path

_ready_here=Path(__file__).resolve().parent
_ready_old='sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-scope-fix-'
_ready_new='sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-ready-fix-'
_ready_path=_ready_here/(_ready_old+'worker-v3.py')
if hashlib.sha256(_ready_path.read_bytes()).hexdigest()!='76a6fbf51eeb3b3ed1b40da2509de671fbc0bb86766a6b7672d35a04e14603fd':
    raise ValueError('Frozen failed actual V3 context provider')
_ready_spec=importlib.util.spec_from_file_location('frozen_actual_ready_failure_V3',_ready_path)
_scope_v3=importlib.util.module_from_spec(_ready_spec);_ready_spec.loader.exec_module(_scope_v3)
validate_mount_transition=_scope_v3.validate_mount_transition
_mount_refs,_mount_pinned=_scope_v3._mount_refs,_scope_v3._mount_pinned
_ready_source=_scope_v3.seams.change(_scope_v3._scope_source, (
    ("PREFIX = '"+_ready_old+"'", "PREFIX = '"+_ready_new+"'"),
    ("f'prepare-{mode}-v3.json'", "f'prepare-{mode}-v4.json'"),
    ("f'admitted-{mode}-v3.json'", "f'admitted-{mode}-v4.json'"),
    ("PREFIX + 'controller-v3.py'", "PREFIX + 'controller-v4.py'"),
    ('    route.raw_route_context = v4.raw_route_context  # Original factory-loader swap calls the new gpu context.',
     '    # Keep original outer MLP context, its P2 factory wrapper, and the new inner GPU context.')))
exec(compile(_ready_source,__file__+':whole_scope_V3_ready_inverse','exec'),globals())
