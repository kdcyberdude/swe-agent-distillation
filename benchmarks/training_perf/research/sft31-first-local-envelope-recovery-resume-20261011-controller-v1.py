"""Default-off immutable envelope successor; original observer arithmetic unchanged."""
import hashlib
from pathlib import Path
HERE = Path(__file__).resolve().parent
_provider = HERE/'sft31-placement-replay-first-local-divergence-prep-resume-20261011-controller-v1.py'
_raw = _provider.read_bytes()
if hashlib.sha256(_raw).hexdigest() != '185c21340202564d5b638e68c53493a5a4bd0bba9e4f84ef2629f0174b2a755a':
    raise ValueError('Exact immutable first-local source')
_original_alias = _raw.decode()
_changes = (('sft31-placement-replay-first-local-divergence-prep-resume-20261011-','sft31-first-local-envelope-recovery-resume-20261011-'),)
_alias_source = _original_alias
for _before, _after in _changes:
    if _alias_source.count(_before) < 1 or _after in _alias_source:
        raise ValueError('Exact outer-plan handoff or owned source identity seam')
    _alias_source = _alias_source.replace(_before, _after)
_alias_inverse = _alias_source
for _before, _after in reversed(_changes):
    _alias_inverse = _alias_inverse.replace(_after, _before)
if _alias_inverse != _original_alias:
    raise ValueError('Whole frozen source inverse')
exec(compile(_alias_source, __file__+':outer_plan_envelope_inverse', 'exec'), globals())
