"""Held integration-only V3 namespace successor; immutable source-only preparation."""
import hashlib
from pathlib import Path

_v3_here = Path(__file__).resolve().parent
_v3_prefix = 'sft31-current-gate-up-base-cache-resume-20261010-'
_v3_path = _v3_here / (_v3_prefix + 'prepare-v2.py')
_v3_raw = _v3_path.read_bytes()
assert hashlib.sha256(_v3_raw).hexdigest() == 'ef96602527991e43c5b8ae3e81c889266946d08ef643fcec180dc9dab214daef', 'Frozen V2 preparation provider'
_v3_original = _v3_raw.decode()
_v3_source = _v3_original
_v3_changes = (
    ('worker-v2.py', 'worker-v3.py'), ('controller-v2.py', 'controller-v3.py'),
    ('prepare-v2.py', 'prepare-v3.py'), ('integration-proof-v2.py', 'integration-proof-v3.py'),
    ('integration-proof-v2.json', 'integration-proof-v3.json'), ('guide-v2.md', 'guide-v3.md'),
    ('default_off_original_six_exact_input_gate_up_cache_learner_v2', 'default_off_original_six_exact_input_gate_up_cache_learner_v3'),
    ('sft31_current_gate_up_base_cache_integration_resume_20261010_v2', 'sft31_current_gate_up_base_cache_integration_resume_20261010_v3'),
    ('queue-manifest-integration-v2.json', 'queue-manifest-integration-v3.json'))
for _before, _after in _v3_changes:
    assert _v3_source.count(_before) >= 1 and _after not in _v3_source
    _v3_source = _v3_source.replace(_before, _after)
_v3_inverse = _v3_source
for _before, _after in reversed(_v3_changes):
    _v3_inverse = _v3_inverse.replace(_after, _before)
assert _v3_inverse == _v3_original, 'Whole V2 preparation inverse; names only'
exec(compile(_v3_source, __file__ + ':whole_V2_prepare_name_inverse', 'exec'), globals())
