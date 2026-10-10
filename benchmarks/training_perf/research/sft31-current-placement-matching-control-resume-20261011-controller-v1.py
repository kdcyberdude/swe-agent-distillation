"""Held matching controller; original ReadyV4 guards and budgets exact."""
import hashlib,importlib.util
from pathlib import Path
here=Path(__file__).resolve().parent
old='sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-ready-fix-'
new='sft31-current-placement-matching-control-resume-20261011-'
p=here/(old+'controller-v4.py')
if hashlib.sha256(p.read_bytes()).hexdigest()!='4d509ec3f8b1fcd005bffd4e21e99b96abddc27260a0f6d46680790056c66a05':raise ValueError('Frozen ReadyV4 controller')
spec=importlib.util.spec_from_file_location('private_original_matching_controller',p)
prior=importlib.util.module_from_spec(spec);spec.loader.exec_module(prior)
original=prior._ready_source
changes=(("PREFIX = '"+old+"'","PREFIX = '"+new+"'"),
 ("worker = load(HERE / (PREFIX + 'worker-v4.py'),","worker = load(HERE / (PREFIX + 'worker-v1.py'),"),
 ("(worker.CB + 'worker-v1.py', PREFIX + 'worker-v4.py')","(worker.CB + 'worker-v1.py', PREFIX + 'worker-v1.py')"))
source=prior.worker.seams.change(original,changes);inverse=source
for before,after in reversed(changes):inverse=inverse.replace(after,before,1)
if inverse!=original:raise ValueError('Whole original ReadyV4 controller identity inverse')
exec(compile(source,__file__+':whole_original_ReadyV4_control_controller_inverse','exec'),globals())
