"""Held V2 source-only successor; training and ledger scopes separately exact."""
import hashlib
import importlib.util
from pathlib import Path

_scope_here = Path(__file__).resolve().parent
_scope_prefix = 'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-mount-fix-'
_scope_path = _scope_here / (_scope_prefix + 'prepare-v1.py')
_scope_raw = _scope_path.read_text()
if hashlib.sha256(_scope_raw.encode()).hexdigest() != '2109cebe47076006000cda6b874f37de87c673de8196455fdeb4c3b949aa96cd':
    raise ValueError('Frozen failed V1 preparation control')
_scope_spec = importlib.util.spec_from_file_location('frozen_mount_prepare_control', _scope_path)
_scope_old = importlib.util.module_from_spec(_scope_spec); _scope_spec.loader.exec_module(_scope_old)
_scope_source = _scope_old.worker.seams.change(_scope_raw, (
    ("worker = load(HERE / (PREFIX + 'worker-v1.py'),", "worker = load(HERE / (PREFIX + 'worker-v2.py'),"),
    ("path = HERE / (PREFIX + 'ledger-v1.json')", "path = HERE / (PREFIX + 'ledger-v2.json')"),
    ("ref(HERE / (PREFIX + 'ledger-v1.json'))", "ref(HERE / (PREFIX + 'ledger-v2.json'))"),
    ("    plan['checkpoint_identity'] = worker.read(refs['new_ledger']['path'])['checkpoint_identity']",
     "    plan['checkpoint_identity'] = {**plan['checkpoint_identity'], 'stat': worker.read(refs['fresh_root_fullhash']['path'])['current_stat']}"),
    ("'_mount_fix_resume_20261010_v1'", "'_mount_fix_resume_20261010_v2'"),
    ("str(HERE / (PREFIX + 'controller-v1.py'))", "str(HERE / (PREFIX + 'controller-v2.py'))"),
    ("f'queue-manifest-{mode}-v1.json'", "f'queue-manifest-{mode}-v2.json'"),
    ("('worker-v1.py', 'controller-v1.py', 'prepare-v1.py', 'proof-v1.py', 'guide-v1.md')",
     "('worker-v2.py', 'controller-v2.py', 'prepare-v2.py', 'proof-v2.py', 'guide-v2.md', 'worker-v1.py', 'controller-v1.py', 'prepare-v1.py', 'proof-v1.py')"),
    ("proof_path = HERE / (PREFIX + 'proof-v1.json')", "proof_path = HERE / (PREFIX + 'proof-v2.json')"),
    ("    plan['source_sha256'] = registry", "    registry[str(worker.pristine.AP)] = worker.sha(worker.pristine.AP)\n    plan['source_sha256'] = registry"),
    ("schema='default_off_continuous_combined_mount_successor_v1'", "schema='default_off_continuous_combined_mount_successor_v2'")))
exec(compile(_scope_source, __file__ + ':whole_failed_V1_prepare_scope_inverse', 'exec'), globals())
