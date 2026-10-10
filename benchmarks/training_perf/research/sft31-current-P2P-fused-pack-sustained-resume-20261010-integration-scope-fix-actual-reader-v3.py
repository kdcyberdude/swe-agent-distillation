"""Default-off scope-fix successor of the frozen, unexecuted mount V2 reader."""
import hashlib
from pathlib import Path

_scope_here = Path(__file__).resolve().parent
_scope_mount_prefix = 'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-mount-fix-'
_scope_prefix = 'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-scope-fix-'
_scope_path = _scope_here / (_scope_mount_prefix + 'actual-reader-v2.py')
_scope_sha = 'de82d465f6357399a4ad0c6cd209b660e4a0e7b58eca5a410ce655137e363d77'
_scope_raw = _scope_path.read_bytes()
if hashlib.sha256(_scope_raw).hexdigest() != _scope_sha:
    raise ValueError('Frozen unexecuted mount V2 reader')
_scope_source = _scope_raw.decode()


def _scope_prepared_workload(meta):
    previous = meta.read(_scope_here / (_scope_mount_prefix + 'prepare-integration-v2.json'),
                        {'sha256': '463ab9e905a8927d782e042f575cd3a859bb9138bf13ca0666339179cdfa7ff5'})
    current = meta.read(_scope_here / (_scope_prefix + 'prepare-integration-v3.json'),
                       {'sha256': 'ae42917e67a7a2fed8ccaa70f56329451c05ac10196753fb500c6f00ee5744f7'})
    reviewed_metadata_changes = {'future_queue_schema', 'held_commands', 'job_label', 'prepared_utc',
        'root_binding', 'schema', 'source_check', 'source_preparation_verification', 'source_sha256'}
    if set(current) != set(previous) or any(current[key] != value for key, value in previous.items()
                                            if key not in reviewed_metadata_changes):
        raise ValueError('No new protected fields: original math/corpus/objective/mount contract exact')


_scope_seams = (
    ("PREFIX = '" + _scope_mount_prefix + "'", "PREFIX = '" + _scope_prefix + "'"),
    ('1e3b4a2210e698b7e3a4189229c081d309aeec1cfebf98f4776702769d19a23d',
     '76a6fbf51eeb3b3ed1b40da2509de671fbc0bb86766a6b7672d35a04e14603fd'),
    ('c8ee574a95e01637be11ab50be4dfe2e4c2cc7b8c12ddbdb789ecec132c8af44',
     'ade7734a297c8b1f20d92d80a6038ef566f9c66ca7e1b42a47ef26b21700c0c6'),
    ('sft31_current_P2P_fused_pack_integration_mount_fix_resume_20261010_v2',
     'sft31_current_P2P_fused_pack_integration_scope_fix_resume_20261010_v3'),
    ('actual-reader-failure-v2.json', 'actual-reader-failure-v3.json'),
    ("str(H / (PREFIX + 'ledger-v2.json'))", "str(H / (_scope_mount_prefix + 'ledger-v2.json'))"),
    ("    model = Path(fresh['model_path']).stat()",
     "    _scope_prepared_workload(meta)\n    model = Path(fresh['model_path']).stat()"),
    ("source = source.replace(name + '-v1.py', name + '-v2.py')",
     "source = source.replace(name + '-v1.py', name + '-v3.py')"),
    ("source = source.replace(name + '-v1.json', name + '-v2.json')",
     "source = source.replace(name + '-v1.json', name + '-v3.json')"),
    ("source = source.replace('prepare-{mode}-v1.json', 'prepare-{mode}-v2.json')",
     "source = source.replace('prepare-{mode}-v1.json', 'prepare-{mode}-v3.json')"),
    ("gate_path = H / (PREFIX + 'actual-finite-gate-v2.json')",
     "gate_path = H / (PREFIX + 'actual-finite-gate-v3.json')"),
    ('mount_fixed_original6_reader_failure_v1', 'scope_fixed_original6_reader_failure_v3'),
    ('    previous = sys.dont_write_bytecode\n    sys.dont_write_bytecode = True',
     "    previous = sys.dont_write_bytecode\n    previous_prefix = sys.pycache_prefix\n    sys.dont_write_bytecode = True\n    sys.pycache_prefix = str(H / (PREFIX + 'NEVER_CREATED_SOURCE_PYC'))"),
    ('        sys.dont_write_bytecode = previous',
     '        sys.dont_write_bytecode = previous\n        sys.pycache_prefix = previous_prefix'),
    ('    reader._provider_bytes = len(raw)',
     '    reader._provider_bytes = len(raw) + len(_scope_raw)'),
)
for _before, _after in _scope_seams:
    if _scope_source.count(_before) != 1:
        raise ValueError('One exact scope reader seam: ' + _before[:80])
    _scope_source = _scope_source.replace(_before, _after, 1)
_scope_inverse = _scope_source
for _before, _after in reversed(_scope_seams):
    if _scope_inverse.count(_after) != 1:
        raise ValueError('One exact scope reader inverse seam')
    _scope_inverse = _scope_inverse.replace(_after, _before, 1)
if _scope_inverse != _scope_raw.decode():
    raise ValueError('Whole frozen mount V2 reader inverse')
exec(compile(_scope_source, __file__ + ':whole_frozen_mount_V2_reader_inverse', 'exec'), globals())
