"""Focused V2 proof: actual earned training identity versus separate ledger."""
import hashlib
import importlib.util
from pathlib import Path

_scope_here = Path(__file__).resolve().parent
_scope_prefix = 'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-mount-fix-'
_scope_path = _scope_here / (_scope_prefix + 'proof-v1.py')
_scope_raw = _scope_path.read_text()
if hashlib.sha256(_scope_raw.encode()).hexdigest() != '935253d7e191c23114b1a5a822406285050f35187f9151817cf650af3c6ab008':
    raise ValueError('Frozen insufficient V1 proof source')
_scope_spec = importlib.util.spec_from_file_location('scope_proof_exact_seams', _scope_here / 'sft31-current-ten-minute-sustained-resume-20261010-installer-v1.py')
_scope_seams = importlib.util.module_from_spec(_scope_spec); _scope_spec.loader.exec_module(_scope_seams)
_scope_source = _scope_seams.change(_scope_raw, (
    ("prepare = load(HERE / (PREFIX + 'prepare-v1.py'),", "prepare = load(HERE / (PREFIX + 'prepare-v2.py'),"),
    ("controller = load(HERE / (PREFIX + 'controller-v1.py'),", "controller = load(HERE / (PREFIX + 'controller-v2.py'),"),
    ("    legacy_identity = worker._mount_pinned(worker._mount_refs['old_ledger'])['checkpoint_identity']",
     "    earned_path = worker.pristine.AP\n    earned = worker.read(earned_path)\n    frozen_plan = worker.read(HERE / (OLD + 'prepare-integration-v2.json'))\n    assert worker.sha(earned_path) == '05efe89e9c9497c188a1b497dece9275968fd5700c8085b62953bab5b05c1750'\n    assert earned['default_off'] is False and earned['dispatch_allowed'] is True\n    legacy_identity = earned['checkpoint_identity']\n    assert legacy_identity == frozen_plan['checkpoint_identity']\n    assert legacy_identity != worker._mount_pinned(worker._mount_refs['old_ledger'])['checkpoint_identity']"),
    ("PREFIX + 'worker-v1.py' in controller.controller_source(plan)", "PREFIX + 'worker-v2.py' in controller.controller_source(plan)"),
    ("('worker-v1.py', 'controller-v1.py', 'prepare-v1.py',\n        'proof-v1.py', 'guide-v1.md', 'ledger-v1.json')",
     "('worker-v2.py', 'controller-v2.py', 'prepare-v2.py',\n        'proof-v2.py', 'guide-v2.md', 'ledger-v2.json', 'worker-v1.py', 'controller-v1.py', 'prepare-v1.py', 'proof-v1.py')"),
    ("schema='continuous_combined_mount_source_proof_v1'", "schema='continuous_combined_mount_source_proof_v2'"),
    ("reviewed_source_sha256=pins", "reviewed_source_sha256={**pins, str(earned_path): worker.sha(earned_path)}"),
    ("worker.write(HERE / (PREFIX + 'proof-v1.json'), receipt)", "worker.write(HERE / (PREFIX + 'proof-v2.json'), receipt)")))
exec(compile(_scope_source, __file__ + ':whole_insufficient_V1_proof_scope_inverse', 'exec'), globals())
