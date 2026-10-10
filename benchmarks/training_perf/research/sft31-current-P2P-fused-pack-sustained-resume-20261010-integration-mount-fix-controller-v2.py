"""Default-off V2 controller naming successor; runtime guards unchanged."""
import hashlib
import importlib.util
from pathlib import Path

_scope_here = Path(__file__).resolve().parent
_scope_prefix = 'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-mount-fix-'
_scope_path = _scope_here / (_scope_prefix + 'controller-v1.py')
_scope_raw = _scope_path.read_text()
if hashlib.sha256(_scope_raw.encode()).hexdigest() != '6c6769cf4dba4bbbb1753a18418b8b6049bdd7b0d522a239707a23f06a01d050':
    raise ValueError('Frozen V1 mount controller')
_scope_spec = importlib.util.spec_from_file_location('frozen_mount_controller_control', _scope_path)
_scope_old = importlib.util.module_from_spec(_scope_spec); _scope_spec.loader.exec_module(_scope_old)
_scope_source = _scope_old.worker.seams.change(_scope_raw, (
    ("    (\"worker = load(HERE / (PREFIX + 'worker-v2.py'),\", \"worker = load(HERE / (PREFIX + 'worker-v1.py'),\"),\n", '    # Keep original V2 worker suffix.\n'),
    ("    (\"(worker.CB + 'worker-v1.py', PREFIX + 'worker-v2.py')\", \"(worker.CB + 'worker-v1.py', PREFIX + 'worker-v1.py')\")))",
     '    ))')))
exec(compile(_scope_source, __file__ + ':whole_V1_controller_naming_inverse', 'exec'), globals())
