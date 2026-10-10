"""V7 launcher names only; frozen V6 controller/count guards remain exact."""
import hashlib
import importlib.util
from pathlib import Path

_v7_here = Path(__file__).resolve().parent
_v7_prefix = 'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-backward-prefetch-'
_v7_path = _v7_here / (_v7_prefix + 'controller-v6.py')
if hashlib.sha256(_v7_path.read_bytes()).hexdigest() != '989597720e844ef978034747941a242c84cad837fd4ba3b1cc89608d74442584':
    raise ValueError('Frozen V6 controller')
_v7_spec = importlib.util.spec_from_file_location('private_backward_V6_controller_definitions', _v7_path)
_v6_controller = importlib.util.module_from_spec(_v7_spec)
_v7_spec.loader.exec_module(_v6_controller)
_v7_source = _v6_controller.worker.seams.change(_v6_controller._v6_source, (
    ("worker = load(HERE / (PREFIX + 'worker-v6.py'),", "worker = load(HERE / (PREFIX + 'worker-v7.py'),"),
    ("(worker.CB + 'worker-v1.py', PREFIX + 'worker-v6.py')", "(worker.CB + 'worker-v1.py', PREFIX + 'worker-v7.py')")))
exec(compile(_v7_source, __file__ + ':whole_V6_controller_names_inverse', 'exec'), globals())
