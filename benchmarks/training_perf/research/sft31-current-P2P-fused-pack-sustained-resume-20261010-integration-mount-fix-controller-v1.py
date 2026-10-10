"""Default-off controller; exact V2 guards and reviewed mount successor worker."""
import hashlib
import importlib.util
from pathlib import Path

_mount_here = Path(__file__).resolve().parent
_mount_old = 'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-render-fix-'
_mount_new = 'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-mount-fix-'
_mount_provider = _mount_here / (_mount_old + 'controller-v2.py')
if hashlib.sha256(_mount_provider.read_bytes()).hexdigest() != '92a2b6c4a919b2a4f1a9364e79a9bc9ea486669362d928172960cb11ddb9e0c3':
    raise ValueError('Frozen V2 controller provider')
_mount_spec = importlib.util.spec_from_file_location('exact_frozen_V2_mount_controller', _mount_provider)
_mount_v2 = importlib.util.module_from_spec(_mount_spec); _mount_spec.loader.exec_module(_mount_v2)
_mount_source = _mount_v2.worker.seams.change(_mount_v2._fix_rendered, (
    ("PREFIX = '" + _mount_old + "'", "PREFIX = '" + _mount_new + "'"),
    ("worker = load(HERE / (PREFIX + 'worker-v2.py'),", "worker = load(HERE / (PREFIX + 'worker-v1.py'),"),
    ("(worker.CB + 'worker-v1.py', PREFIX + 'worker-v2.py')", "(worker.CB + 'worker-v1.py', PREFIX + 'worker-v1.py')")))
exec(compile(_mount_source, __file__ + ':whole_V2_controller_mount_inverse', 'exec'), globals())
