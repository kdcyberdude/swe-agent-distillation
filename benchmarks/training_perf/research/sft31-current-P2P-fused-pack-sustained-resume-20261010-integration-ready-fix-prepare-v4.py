"""Held V4 ready-chain successor; immutable original workload/mount contracts."""
import hashlib
import importlib.util
from pathlib import Path

_ready_here=Path(__file__).resolve().parent
_ready_old='sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-scope-fix-'
_ready_new='sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-ready-fix-'
_ready_path=_ready_here/(_ready_old+'prepare-v3.py')
_ready_raw=_ready_path.read_text()
if hashlib.sha256(_ready_raw.encode()).hexdigest()!='c726d8754c8b160d4bdd05a26bfa61f6792ecfba26272858c092a56ad4371a18':
    raise ValueError('Frozen V3 held source packet provider')
_ready_spec=importlib.util.spec_from_file_location('exact_scope_V3_preparation_for_ready',_ready_path)
_ready_v3=importlib.util.module_from_spec(_ready_spec);_ready_spec.loader.exec_module(_ready_v3)
_ready_source=_ready_v3.worker.seams.change(_ready_raw, (
    ("PREFIX = '"+_ready_old+"'", "PREFIX = '"+_ready_new+"'"),
    ("OLD = 'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-mount-fix-'", "OLD = '"+_ready_old+"'"),
    ("PREFIX + 'worker-v3.py'", "PREFIX + 'worker-v4.py'"),
    ("f'prepare-{mode}-v2.json'", "f'prepare-{mode}-v3.json'"),
    ('463ab9e905a8927d782e042f575cd3a859bb9138bf13ca0666339179cdfa7ff5','ae42917e67a7a2fed8ccaa70f56329451c05ac10196753fb500c6f00ee5744f7'),
    ('087fcf95dc697837e5cc4797ee03ee34cabcb65a7e0a9e5223b5a7717f16d5ee','6d3a44006356bc321023d031721281b866570a06bbbd21befbd2054f98443b87'),
    ('_scope_fix_resume_20261010_v3','_ready_fix_resume_20261010_v4'),
    ('default_off_continuous_combined_scope_successor_v3','default_off_continuous_combined_ready_successor_v4'),
    ("PREFIX + 'controller-v3.py'", "PREFIX + 'controller-v4.py'"),
    ("f'queue-manifest-{mode}-v3.json'", "f'queue-manifest-{mode}-v4.json'"),
    ("('worker-v3.py', 'controller-v3.py', 'prepare-v3.py', 'proof-v3.py', 'guide-v3.md')", "('worker-v4.py', 'controller-v4.py', 'prepare-v4.py', 'proof-v4.py', 'guide-v4.md')"),
    ("PREFIX + 'proof-v3.json'", "PREFIX + 'proof-v4.json'")))
exec(compile(_ready_source,__file__+':whole_scope_V3_ready_prepare_inverse','exec'),globals())
