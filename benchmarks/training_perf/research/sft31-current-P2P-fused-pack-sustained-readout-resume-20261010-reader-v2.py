"""Held SR V2: canonical rank-local identity and complete root review before source phases."""
import ast
import hashlib
from pathlib import Path

_v2_here = Path(__file__).resolve().parent
_v2_prefix = 'sft31-current-P2P-fused-pack-sustained-readout-resume-20261010-'
_v2_path = _v2_here / (_v2_prefix + 'reader-v1.py')
_v2_raw = _v2_path.read_text()
if hashlib.sha256(_v2_raw.encode()).hexdigest() != '511308411eb1fa1eea65bf08de7c01f3ec09f97d91a5eb562db3c4b430f551cd':
    raise ValueError('Frozen superseded SR V1 source')

_v2_contract = '''def root_review_contract(review, meta):
    required = {'GPU_AP', 'GPU_MF', 'GPU_source_admission', 'source_review_passed',
        'root_authorized_after_C0', 'leases_released', 'cost', 'job_label', 'reader',
        'lease_provider', 'state_descriptor_provider'}
    require(type(review) is dict and required <= set(review),
            'Complete inherited root review before source/archive/finite phases')
    providers = {
        'lease_provider': dict(path=str(H / 'sft31-current-raw-resident-original6-training-readout-resume-20261009-reader-v1.py'),
            bytes=25120, sha256='3abb16c149a6959de6c1d02ffb2cc0bbbb4442a527798b4a6ed0a07756cba181'),
        'state_descriptor_provider': dict(path=str(H / 'sft31-current-GPU-accum-original6-resume-20261010-runtime-reader-v1.py'),
            bytes=24635, sha256='9c4edcecd3103ff670f43fad603aac11991601f8dadddca2f1d92be3ff162a59')}
    for key, expected in providers.items():
        require(review[key] == expected, 'Exact inherited root provider: ' + key)
        meta.pinned(expected)


'''
_v2_dynamic = '''    seams.extend((
        ("TP + 'runtime-reader-v4.py': '362fb5fdba6074ad6e91e2a3f795f28198311b21a2c57a2a3fab5dc25310dbe9'",
         "TP + 'runtime-reader-v5.py': 'cad06fa5a794eece013851ed2bbaa080b34f7b4267c359cdee45ce8089883a58'"),
        ("original = pinned_source(TP + 'runtime-reader-v4.py')", "original = pinned_source(TP + 'runtime-reader-v5.py')"),
        ("runtime.__file__ = str(H / (TP + 'runtime-reader-v4.py'))", "runtime.__file__ = str(H / (TP + 'runtime-reader-v5.py'))"),
        ('    meta = runtime.Metadata(); review = meta.read(ROOT_REVIEW)',
         '    meta = runtime.Metadata(); review = meta.read(ROOT_REVIEW)\\n    _root_review_contract(review, meta)'),
    ))
    return change(source, seams)'''
_v2_seams = (
    ('def frozen_provider():', _v2_contract + 'def frozen_provider():'),
    ('    return change(source, seams)', _v2_dynamic),
    (".replace('-v3.json', '-v1.json')", ".replace('-v3.json', '-v2.json')"),
    ('    reader._prepared_workload = prepared_workload',
     '    reader._prepared_workload = prepared_workload\n    reader._root_review_contract = root_review_contract'),
    ("('actual-finite-gate-v3.json', 'actual-finite-gate-v1.json')", "('actual-finite-gate-v3.json', 'actual-finite-gate-v2.json')"),
    ("('scope_fixed_original6_reader_failure_v3', 'sustained_actualN_reader_failure_v1')",
     "('scope_fixed_original6_reader_failure_v3', 'sustained_actualN_reader_failure_v2')"),
    ("'FAILURE': H / (PREFIX + 'actual-reader-failure-v1.json')", "'FAILURE': H / (PREFIX + 'actual-reader-failure-v2.json')"),
)
_v2_source = _v2_raw
for _before, _after in _v2_seams:
    if _v2_source.count(_before) != 1:
        raise ValueError('One exact SR V2 source seam: ' + _before[:80])
    _v2_source = _v2_source.replace(_before, _after, 1)
_v2_inverse = _v2_source
for _before, _after in reversed(_v2_seams):
    if _v2_inverse.count(_after) != 1:
        raise ValueError('One exact SR V2 source inverse')
    _v2_inverse = _v2_inverse.replace(_after, _before, 1)
if _v2_inverse != _v2_raw:
    raise ValueError('Whole frozen SR V1 source inverse')
ast.parse(_v2_source)
exec(compile(_v2_source, __file__ + ':whole_frozen_SRV1_source_inverse', 'exec'), globals())
