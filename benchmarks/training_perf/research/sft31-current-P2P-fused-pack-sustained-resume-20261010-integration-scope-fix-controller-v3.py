"""Default-off V3 controller; exact original runtime/checkpoint guards."""
import hashlib
import importlib.util
from pathlib import Path

_scope_here = Path(__file__).resolve().parent
_scope_old = 'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-mount-fix-'
_scope_new = 'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-scope-fix-'
_scope_provider = _scope_here / (_scope_old + 'controller-v2.py')
if hashlib.sha256(_scope_provider.read_bytes()).hexdigest() != 'c8ee574a95e01637be11ab50be4dfe2e4c2cc7b8c12ddbdb789ecec132c8af44':
    raise ValueError('Frozen actual mount V2 controller')
_scope_spec = importlib.util.spec_from_file_location('frozen_mount_V2_controller', _scope_provider)
_scope_v2 = importlib.util.module_from_spec(_scope_spec); _scope_spec.loader.exec_module(_scope_v2)
_scope_source = _scope_v2.worker.seams.change(_scope_v2._mount_source, (
    ("PREFIX = '" + _scope_old + "'", "PREFIX = '" + _scope_new + "'"),
    ("worker = load(HERE / (PREFIX + 'worker-v2.py'),", "worker = load(HERE / (PREFIX + 'worker-v3.py'),"),
    ("(worker.CB + 'worker-v1.py', PREFIX + 'worker-v2.py')", "(worker.CB + 'worker-v1.py', PREFIX + 'worker-v3.py')")))
exec(compile(_scope_source, __file__ + ':whole_mount_V2_controller_inverse', 'exec'), globals())
