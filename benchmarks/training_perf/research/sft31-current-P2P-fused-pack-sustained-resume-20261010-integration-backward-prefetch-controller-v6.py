"""V6 controller naming only; exact V5 reverse count guards retained."""
import hashlib
import importlib.util
from pathlib import Path

_v6_here=Path(__file__).resolve().parent
_v6_prefix='sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-backward-prefetch-'
_v6_path=_v6_here/(_v6_prefix+'controller-v5.py')
if hashlib.sha256(_v6_path.read_bytes()).hexdigest()!='cb24e4d72e63d7dc694b038b917600083c74a9a162075448fb0cac95012005e0':
    raise ValueError('Frozen V5 reverse count controller')
_v6_spec=importlib.util.spec_from_file_location('frozen_backward_V5_controller',_v6_path)
_v5=importlib.util.module_from_spec(_v6_spec);_v6_spec.loader.exec_module(_v5)
_v6_source=_v5.worker.seams.change(_v5._ready_source,(
    ("worker = load(HERE / (PREFIX + 'worker-v5.py'),","worker = load(HERE / (PREFIX + 'worker-v6.py'),"),
    ("(worker.CB + 'worker-v1.py', PREFIX + 'worker-v5.py')","(worker.CB + 'worker-v1.py', PREFIX + 'worker-v6.py')")))
exec(compile(_v6_source,__file__+':whole_V5_controller_names_inverse','exec'),globals())
