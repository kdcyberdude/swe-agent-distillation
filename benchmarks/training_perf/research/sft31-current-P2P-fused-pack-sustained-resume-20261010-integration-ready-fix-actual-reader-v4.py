"""Default-off readiness-fix successor; frozen original-six V3 reader is retained."""
import hashlib
from pathlib import Path

_ready_here = Path(__file__).resolve().parent
_ready_old = 'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-scope-fix-'
_ready_prefix = 'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-ready-fix-'
_ready_path = _ready_here / (_ready_old + 'actual-reader-v3.py')
_ready_sha = '1085e05497f1a2fa6bc9e89b0e7cd39580fef8348ef0d67365e3170630ea3759'
_ready_raw = _ready_path.read_bytes()
if hashlib.sha256(_ready_raw).hexdigest() != _ready_sha:
    raise ValueError('Frozen unexecuted original-six V3 reader')
_ready_source = _ready_raw.decode()
_ready_seams = (
    (_ready_old, _ready_prefix),
    ('76a6fbf51eeb3b3ed1b40da2509de671fbc0bb86766a6b7672d35a04e14603fd',
     'bc585bb093fcb2146c28e7a6a8a7832a9a14c560a0cd23555e7736a9bc60b645'),
    ('ade7734a297c8b1f20d92d80a6038ef566f9c66ca7e1b42a47ef26b21700c0c6',
     '4d509ec3f8b1fcd005bffd4e21e99b96abddc27260a0f6d46680790056c66a05'),
    ('ae42917e67a7a2fed8ccaa70f56329451c05ac10196753fb500c6f00ee5744f7',
     '45448ec94c84e1c4bd9358da57d144bca1076ebcf15602910c6e7013967df320'),
    ('prepare-integration-v3.json', 'prepare-integration-v4.json'),
    ('sft31_current_P2P_fused_pack_integration_scope_fix_resume_20261010_v3',
     'sft31_current_P2P_fused_pack_integration_ready_fix_resume_20261010_v4'),
    ('actual-reader-failure-v3.json', 'actual-reader-failure-v4.json'),
    ("name + '-v3.py'", "name + '-v4.py'"),
    ("name + '-v3.json'", "name + '-v4.json'"),
    ("'prepare-{mode}-v3.json'", "'prepare-{mode}-v4.json'"),
    ('actual-finite-gate-v3.json', 'actual-finite-gate-v4.json'),
    ('scope_fixed_original6_reader_failure_v3', 'ready_fixed_original6_reader_failure_v4'),
    ('len(raw) + len(_scope_raw)', 'len(raw) + len(_scope_raw) + len(_ready_raw)'),
)
for _before, _after in _ready_seams:
    if _ready_source.count(_before) != 1:
        raise ValueError('One exact readiness reader seam: ' + _before[:80])
    _ready_source = _ready_source.replace(_before, _after, 1)
_ready_inverse = _ready_source
for _before, _after in reversed(_ready_seams):
    if _ready_inverse.count(_after) != 1:
        raise ValueError('One exact readiness reader inverse seam')
    _ready_inverse = _ready_inverse.replace(_after, _before, 1)
if _ready_inverse != _ready_raw.decode():
    raise ValueError('Whole frozen original-six V3 reader inverse')
exec(compile(_ready_source, __file__ + ':whole_frozen_original6_V3_reader_inverse', 'exec'), globals())
