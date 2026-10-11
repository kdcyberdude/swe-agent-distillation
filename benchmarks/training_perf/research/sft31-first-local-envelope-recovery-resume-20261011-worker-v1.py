"""Default-off immutable envelope successor; original observer arithmetic unchanged."""
import hashlib
from pathlib import Path
HERE = Path(__file__).resolve().parent
_provider = HERE/'sft31-placement-replay-first-local-divergence-prep-resume-20261011-worker-v1.py'
_raw = _provider.read_bytes()
if hashlib.sha256(_raw).hexdigest() != '6e361f5ad2ed98b5c49eb9c1b5f74be3eabeceaa46f374aa731bc2f17b71127d':
    raise ValueError('Exact immutable first-local source')
_original_alias = _raw.decode()
_changes = (('sft31-placement-replay-first-local-divergence-prep-resume-20261011-','sft31-first-local-envelope-recovery-resume-20261011-'), ("_changes = ((_OLD_PREFIX, _NEW_PREFIX),", "_changes = ((\"capture = capture_module.Capture(arm, earned, output, example)\", \"capture = capture_module.Capture(arm, plan, output, example)\"), (_OLD_PREFIX, _NEW_PREFIX),"))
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
