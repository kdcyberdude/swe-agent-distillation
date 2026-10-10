"""Default-off V4 controller naming; original checkpoint/runtime guards exact."""
import hashlib
import importlib.util
from pathlib import Path

_ready_here=Path(__file__).resolve().parent
_ready_old='sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-scope-fix-'
_ready_new='sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-ready-fix-'
_ready_path=_ready_here/(_ready_old+'controller-v3.py')
if hashlib.sha256(_ready_path.read_bytes()).hexdigest()!='ade7734a297c8b1f20d92d80a6038ef566f9c66ca7e1b42a47ef26b21700c0c6':
    raise ValueError('Frozen V3 controller provider')
_ready_spec=importlib.util.spec_from_file_location('exact_scope_V3_controller_for_ready',_ready_path)
_ready_v3=importlib.util.module_from_spec(_ready_spec);_ready_spec.loader.exec_module(_ready_v3)
_ready_source=_ready_v3.worker.seams.change(_ready_v3._scope_source, (
    ("PREFIX = '"+_ready_old+"'", "PREFIX = '"+_ready_new+"'"),
    ("worker = load(HERE / (PREFIX + 'worker-v3.py'),", "worker = load(HERE / (PREFIX + 'worker-v4.py'),"),
    ("(worker.CB + 'worker-v1.py', PREFIX + 'worker-v3.py')", "(worker.CB + 'worker-v1.py', PREFIX + 'worker-v4.py')")))
exec(compile(_ready_source,__file__+':whole_scope_V3_ready_controller_inverse','exec'),globals())
