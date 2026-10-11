"""Existing genuine Adam1 controller, attention snapshot postcheck identities only."""
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD = 'sft31-first-local-envelope-recovery-resume-20261011-'
PREFIX = 'sft31-current-first-local-attention-reference-resume-20261011-'
_provider = HERE / (OLD + 'controller-v1.py')
_raw = _provider.read_bytes()
if hashlib.sha256(_raw).hexdigest() != '5e7b94c812f7334664b971178eadffb068ae9df3d9823b742b70c5b3716690ef':
    raise ValueError('Exact frozen first-local controller provider')
_scope = {'__name__':'frozen_attention_capture_controller', '__file__':str(_provider)}
exec(compile(_raw, str(_provider), 'exec'), _scope)
_original = _scope['_source']
_changes = ((OLD, PREFIX), ("rank{i}.first-local.json", "rank{i}.attention.json"),
    ('FIRST_LOCAL_DIVERGENCE_CAPTURE_ADAM1_COMPLETED_ALL_QUALIFICATION_HELD',
     'FIRST_LOCAL_ATTENTION_CAPTURE_ADAM1_COMPLETED_ALL_QUALIFICATION_HELD'))
_compiled = _original
for _before, _after in _changes:
    if _compiled.count(_before) < 1 or _after in _compiled:
        raise ValueError('Exact capture controller identity/postcheck seam')
    _compiled = _compiled.replace(_before, _after)
_inverse = _compiled
for _before, _after in reversed(_changes): _inverse = _inverse.replace(_after, _before)
if _inverse != _original: raise ValueError('Whole inherited controller inverse')
exec(compile(_compiled, __file__ + ':attention_snapshot_identity_only', 'exec'), globals())
