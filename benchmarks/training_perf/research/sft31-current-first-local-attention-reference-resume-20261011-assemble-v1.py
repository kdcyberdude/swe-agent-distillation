"""Default-off root-only create-only assembly; inherited admission guards exact."""
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD = 'sft31-first-local-envelope-recovery-resume-20261011-'
PREFIX = 'sft31-current-first-local-attention-reference-resume-20261011-'
_provider = HERE / (OLD+'assemble-v1.py')
_raw = _provider.read_bytes()
if hashlib.sha256(_raw).hexdigest() != '95b58ddb64f773f06c69341ddb6bc69cd1d01f8a3bfd17baf0a3de81af8c603e':
    raise ValueError('Exact frozen root assembly provider')
_scope = {'__name__':'frozen_attention_capture_assembly','__file__':str(_provider)}
exec(compile(_raw,str(_provider),'exec'),_scope)
_original = _scope['_source']
_changes = ((OLD,PREFIX),
    ('Observe original example4 layer0/1 q/v X/base output/Z/immediate G_B through original warm/reset Adam1. ',
     'Observe original example4 layer0/1 actual attention replay QKV/Y and same-saved-QKV gO/gQ/gK/gV through original warm/reset Adam1. '))
_compiled = _original
for _before,_after in _changes:
    if _compiled.count(_before)<1 or _after in _compiled: raise ValueError('Exact root identity/decision seam')
    _compiled = _compiled.replace(_before,_after)
_inverse = _compiled
for _before,_after in reversed(_changes): _inverse = _inverse.replace(_after,_before)
if _inverse != _original: raise ValueError('Whole root assembly inverse; all source/cost/owner/admission guards retained')
exec(compile(_compiled,__file__+':identity_decision_only','exec'),globals())
