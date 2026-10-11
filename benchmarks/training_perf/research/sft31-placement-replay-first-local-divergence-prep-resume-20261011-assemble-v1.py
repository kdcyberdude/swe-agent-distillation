"""Default-off create-only root assembly; new observer envelope and identities only."""
import hashlib
from pathlib import Path
HERE = Path(__file__).resolve().parent
_provider = HERE/'sft31-placement-replay-numerical-endpoint-recovery-resume-20261011-assemble-v1.py'
_raw = _provider.read_bytes()
if hashlib.sha256(_raw).hexdigest() != 'bd40e4273dee11c3a450ed2ec1109cf537166aee7b3f9f341567ef0eea3bc0ba':
    raise ValueError('Exact successful endpoint assembly')
_scope = {'__name__': 'observer_assembly_source', '__file__': str(_provider)}
exec(compile(_raw, str(_provider), 'exec'), _scope)
_original = _scope['_alias_source']
_changes = (
    ('sft31-placement-replay-numerical-endpoint-recovery-resume-20261011-',
     'sft31-placement-replay-first-local-divergence-prep-resume-20261011-'),
    ('Capture original warm/reset Adam1 incoming220 local LoRA gradients before native FSDP reshuffle/copy/cast. ',
     'Observe original example4 layer0/1 q/v X/base output/Z/immediate G_B through original warm/reset Adam1. '),
    ('example-aligned paired numerical analysis is a later predeclared CPU decision.',
     'Same-input FP32 operation localization is a later separately admitted CPU/GPU decision.'))
_source = _original
for _before, _after in _changes:
    if _source.count(_before) != 1 or _after in _source:
        raise ValueError('One exact observer assembly seam')
    _source = _source.replace(_before, _after, 1)
_inverse = _source
for _before, _after in reversed(_changes):
    _inverse = _inverse.replace(_after, _before, 1)
if _inverse != _original:
    raise ValueError('Whole root source/cost/authority/manifest assembly inverse')
exec(compile(_source, __file__+':observer_root_assembly_inverse', 'exec'), globals())
