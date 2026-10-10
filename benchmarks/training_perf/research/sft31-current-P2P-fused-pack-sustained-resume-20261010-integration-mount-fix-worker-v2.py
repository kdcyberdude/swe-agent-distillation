"""Default-off V2: retain distinct earned training and ledger identity scopes."""
import hashlib
import importlib.util
from pathlib import Path

_scope_here = Path(__file__).resolve().parent
_scope_prefix = 'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-mount-fix-'
_scope_path = _scope_here / (_scope_prefix + 'worker-v1.py')
_scope_raw = _scope_path.read_text()
if hashlib.sha256(_scope_raw.encode()).hexdigest() != 'df2849565d932ca2bd3b3cd70b76c03b7b1c6e8947348dff069f938680d51767':
    raise ValueError('Frozen failed V1 scope control')
_scope_spec = importlib.util.spec_from_file_location('frozen_mount_scope_control', _scope_path)
_scope_old = importlib.util.module_from_spec(_scope_spec); _scope_spec.loader.exec_module(_scope_old)
_scope_source = _scope_old.seams.change(_scope_raw, (
    ("(PREFIX + 'ledger-v1.json')", "(PREFIX + 'ledger-v2.json')"),
    ("    expected = {**identity, 'stat': fresh['current_stat']}",
     "    training_path = _mount_here / (_mount_old + 'prepare-integration-v2.json')\n    require(sha(training_path) == 'e87a1a41509fda2196f89914334989e7143b574abc1143c508a9f5f2befeb4f7', 'Frozen earned training identity')\n    training_identity = read(training_path)['checkpoint_identity']\n    require(all(training_identity[key] == identity[key] for key in ('path', 'stat', 'bytes', 'header_sha256', 'full_sha256')), 'Shared training/ledger byte identity; separate exact scopes')\n    expected = {**training_identity, 'stat': fresh['current_stat']}\n    expected_ledger = {**identity, 'stat': fresh['current_stat']}"),
    ("new == {**ledger, 'checkpoint_identity': expected}", "new == {**ledger, 'checkpoint_identity': expected_ledger}"),
    ("require(earned_identity == identity,", "require(earned_identity == training_identity,"),
    ("    (\"f'prepare-{mode}-v2.json'\", \"f'prepare-{mode}-v1.json'\"),\n", '    # Keep original V2 preparation suffix.\n'),
    ("    (\"f'admitted-{mode}-v2.json'\", \"f'admitted-{mode}-v1.json'\"),\n", '    # Keep original V2 admission suffix.\n'),
    ("    (\"PREFIX + 'controller-v2.py'\", \"PREFIX + 'controller-v1.py'\"),\n", '    # Keep original V2 controller suffix.\n')))
exec(compile(_scope_source, __file__ + ':whole_failed_V1_scope_inverse', 'exec'), globals())
