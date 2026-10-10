"""Default-off V5 controller; strict guards and reverse-prefetch counts."""
import hashlib
import importlib.util
from pathlib import Path

_ready_here=Path(__file__).resolve().parent
_ready_old='sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-ready-fix-'
_ready_new='sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-backward-prefetch-'
_ready_path=_ready_here/(_ready_old+'controller-v4.py')
if hashlib.sha256(_ready_path.read_bytes()).hexdigest()!='4d509ec3f8b1fcd005bffd4e21e99b96abddc27260a0f6d46680790056c66a05':
    raise ValueError('Frozen Ready V4 controller provider')
_ready_spec=importlib.util.spec_from_file_location('exact_scope_V3_controller_for_ready',_ready_path)
_ready_v3=importlib.util.module_from_spec(_ready_spec);_ready_spec.loader.exec_module(_ready_v3)
_ready_source=_ready_v3.worker.seams.change(_ready_v3._ready_source, (
    ("PREFIX = '"+_ready_old+"'", "PREFIX = '"+_ready_new+"'"),
    ("worker = load(HERE / (PREFIX + 'worker-v4.py'),", "worker = load(HERE / (PREFIX + 'worker-v5.py'),"),
    ("(worker.CB + 'worker-v1.py', PREFIX + 'worker-v4.py')", "(worker.CB + 'worker-v1.py', PREFIX + 'worker-v5.py')"),
    ("and record['forward_only'] and record['cap_bytes_per_rank'] == worker.CAP,", "and record['forward_only'] is False and record['backward_prefetch'] is True and record['cap_bytes_per_rank'] == worker.CAP,"),
    ("== 2 * c['raw_gathers']\n", "== 2 * c['raw_gathers'] + n + 1\n")))
exec(compile(_ready_source,__file__+':whole_ready_V4_backward_controller_inverse','exec'),globals())
