"""Thin preparation proof successor; actual closure and finite pass stay unexecuted."""
import hashlib
from pathlib import Path

_proof_here = Path(__file__).resolve().parent
_proof_old_prefix = 'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-mount-fix-'
_proof_prefix = 'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-scope-fix-'
_proof_path = _proof_here / (_proof_old_prefix + 'actual-reader-proof-v2.py')
_proof_raw = _proof_path.read_bytes()
if hashlib.sha256(_proof_raw).hexdigest() != '998db530f086bdaddf45ed7ac6139c9f707b277c3b6c887f4f30c3f5e65a7a62':
    raise ValueError('Frozen unexecuted mount V2 reader preparation proof')
_proof_source = _proof_raw.decode()
_proof_seams = (
    (_proof_old_prefix, _proof_prefix),
    ('actual-reader-v2.py', 'actual-reader-v3.py'),
    ('actual-reader-preparation-v2.json', 'actual-reader-preparation-v3.json'),
    ('prepare-integration-v2.json', 'prepare-integration-v3.json'),
    ('sft31_current_P2P_fused_pack_integration_mount_fix_resume_20261010_v2',
     'sft31_current_P2P_fused_pack_integration_scope_fix_resume_20261010_v3'),
    ('mount_fixed_original6_actual_reader_source_preparation_v1',
     'scope_fixed_original6_actual_reader_source_preparation_v3'),
    ('    reader = wrapper.load()',
     "    sys.dont_write_bytecode = True\n    sys.pycache_prefix = str(H / (PREFIX + 'NEVER_CREATED_PREPARATION_PYC'))\n    reader = wrapper.load()"),
    ('        base_reader=dict(path=str(wrapper.BASE), sha256=wrapper.BASE_SHA),',
     "        base_reader=dict(path=str(wrapper.BASE), sha256=wrapper.BASE_SHA),\n        frozen_mount_reader=dict(path=str(wrapper._scope_path), sha256=wrapper._scope_sha),\n        frozen_preparation_proof=dict(path=str(_proof_path), sha256=hashlib.sha256(_proof_raw).hexdigest()),\n        preserved_mount_ledger=str(H / (_proof_old_prefix + 'ledger-v2.json')),\n        no_new_protected_plan_fields=True,"),
    ('    print(json.dumps(report, indent=2))',
     "    print(json.dumps({key:report[key] for key in ('passed','source_provider_bytes','prepared_metadata_bytes','wall_seconds','peak_RSS_bytes')}))"),
)
for _before, _after in _proof_seams:
    if _proof_source.count(_before) != 1:
        raise ValueError('One exact proof successor seam: ' + _before[:80])
    _proof_source = _proof_source.replace(_before, _after, 1)
_proof_inverse = _proof_source
for _before, _after in reversed(_proof_seams):
    if _proof_inverse.count(_after) != 1:
        raise ValueError('One exact proof inverse seam')
    _proof_inverse = _proof_inverse.replace(_after, _before, 1)
if _proof_inverse != _proof_raw.decode():
    raise ValueError('Whole frozen preparation proof inverse')
exec(compile(_proof_source, __file__ + ':whole_frozen_preparation_proof_inverse', 'exec'), globals())
