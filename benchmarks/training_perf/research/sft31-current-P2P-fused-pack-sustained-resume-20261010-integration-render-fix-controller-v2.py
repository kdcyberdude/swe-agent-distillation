"""Default-off V2 controller; exact V1 controller and repaired worker namespace."""
import hashlib
import importlib.util
from pathlib import Path

_fix_here = Path(__file__).resolve().parent
_fix_v1 = 'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-'
_fix_prefix = 'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-render-fix-'
_fix_source = (_fix_here / (_fix_v1 + 'controller-v1.py')).read_text()
if hashlib.sha256(_fix_source.encode()).hexdigest() != 'e82f0e3f87deabf17425da3352d9acca2636e28fe87c0ba3e868a3ee1b3f9447':
    raise ValueError('Frozen V1 controller provider')
_fix_spec = importlib.util.spec_from_file_location('exact_V2_controller_inverse', _fix_here / 'sft31-current-ten-minute-sustained-resume-20261010-installer-v1.py')
_fix_seams = importlib.util.module_from_spec(_fix_spec); _fix_spec.loader.exec_module(_fix_seams)
_fix_rendered = _fix_seams.change(_fix_source, (
    ("PREFIX = '" + _fix_v1 + "'", "PREFIX = '" + _fix_prefix + "'"),
    ("worker = load(HERE / (PREFIX + 'worker-v1.py'),", "worker = load(HERE / (PREFIX + 'worker-v2.py'),"),
    ("(worker.CB + 'worker-v1.py', PREFIX + 'worker-v1.py')", "(worker.CB + 'worker-v1.py', PREFIX + 'worker-v2.py')")))
exec(compile(_fix_rendered, __file__ + ':whole_V1_controller_inverse', 'exec'), globals())
