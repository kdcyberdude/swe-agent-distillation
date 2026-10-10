"""Default-off fresh original-assignment ReadyV4 matching control."""
import hashlib,importlib.util
from pathlib import Path
_here=Path(__file__).resolve().parent
OLD='sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-ready-fix-'
NEW='sft31-current-placement-matching-control-resume-20261011-'
_path=_here/(OLD+'worker-v4.py')
if hashlib.sha256(_path.read_bytes()).hexdigest()!='bc585bb093fcb2146c28e7a6a8a7832a9a14c560a0cd23555e7736a9bc60b645':raise ValueError('Frozen original ReadyV4 worker')
_spec=importlib.util.spec_from_file_location('private_exact_ready_matching_control',_path)
_control_ready=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(_control_ready)
validate_mount_transition=_control_ready.validate_mount_transition
_mount_refs,_mount_pinned=_control_ready._mount_refs,_control_ready._mount_pinned
original=_control_ready._ready_source
changes=(("PREFIX = '"+OLD+"'","PREFIX = '"+NEW+"'"),
 ("f'prepare-{mode}-v4.json'","f'prepare-{mode}-v1.json'"),
 ("f'admitted-{mode}-v4.json'","f'admitted-{mode}-v1.json'"),
 ("PREFIX + 'controller-v4.py'","PREFIX + 'controller-v1.py'"),
 ("for mode in ('integration', 'sustained')","for mode in ('integration',)"))
source=_control_ready.seams.change(original,changes);inverse=source
for before,after in reversed(changes):inverse=inverse.replace(after,before,1)
if inverse!=original:raise ValueError('Whole original ReadyV4 identity inverse')
exec(compile(source,__file__+':whole_original_ReadyV4_control_identity_inverse','exec'),globals())
