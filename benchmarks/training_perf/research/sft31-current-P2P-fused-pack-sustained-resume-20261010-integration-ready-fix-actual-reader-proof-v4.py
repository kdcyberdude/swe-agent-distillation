"""Thin prepared source proof for the original-six readiness-fix V4 reader."""
import hashlib
from pathlib import Path

_ready_proof_here = Path(__file__).resolve().parent
_ready_proof_old = 'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-scope-fix-'
_ready_proof_prefix = 'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-ready-fix-'
_ready_proof_path = _ready_proof_here / (_ready_proof_old + 'actual-reader-proof-v3.py')
_ready_proof_sha = '03d069a63244218fa60681e5a370236ed2c43c61c98ddd5a91c555319cc952bf'
_ready_proof_raw = _ready_proof_path.read_bytes()
if hashlib.sha256(_ready_proof_raw).hexdigest() != _ready_proof_sha:
    raise ValueError('Frozen unexecuted V3 reader source preparation proof')
_ready_proof_source = _ready_proof_raw.decode()
_ready_proof_seams = (
    (_ready_proof_old, _ready_proof_prefix),
    ('actual-reader-v3.py', 'actual-reader-v4.py'),
    ('actual-reader-preparation-v3.json', 'actual-reader-preparation-v4.json'),
    ('prepare-integration-v3.json', 'prepare-integration-v4.json'),
    ('sft31_current_P2P_fused_pack_integration_scope_fix_resume_20261010_v3',
     'sft31_current_P2P_fused_pack_integration_ready_fix_resume_20261010_v4'),
    ('scope_fixed_original6_actual_reader_source_preparation_v3',
     'ready_fixed_original6_actual_reader_source_preparation_v4'),
    ("        frozen_mount_reader=dict(path=str(wrapper._scope_path), sha256=wrapper._scope_sha),",
     "        frozen_mount_reader=dict(path=str(wrapper._scope_path), sha256=wrapper._scope_sha),\\n        frozen_original6_V3_reader=dict(path=str(wrapper._ready_path), sha256=wrapper._ready_sha),"),
)
for _before, _after in _ready_proof_seams:
    if _ready_proof_source.count(_before) != 1:
        raise ValueError('One exact readiness proof seam: ' + _before[:80])
    _ready_proof_source = _ready_proof_source.replace(_before, _after, 1)
_ready_proof_inverse = _ready_proof_source
for _before, _after in reversed(_ready_proof_seams):
    if _ready_proof_inverse.count(_after) != 1:
        raise ValueError('One exact readiness proof inverse seam')
    _ready_proof_inverse = _ready_proof_inverse.replace(_after, _before, 1)
if _ready_proof_inverse != _ready_proof_raw.decode():
    raise ValueError('Whole frozen V3 reader proof inverse')
exec(compile(_ready_proof_source, __file__ + ':whole_frozen_V3_reader_proof_inverse', 'exec'), globals())
