"""Immutable operation V1 successor: private math-thread setup and queue output only."""
import hashlib
from pathlib import Path

_here=Path(__file__).resolve().parent
_provider=_here/'sft31-current-first-local-attention-reference-resume-20261011-operation-v1.py'
_raw=_provider.read_bytes()
if hashlib.sha256(_raw).hexdigest()!='d7c329ad2e809587b7bb5bdc6a25db0b2e0b95dd7dfbf940abf60248971a97a2':
    raise ValueError('Exact frozen attention operation V1')
_original=_raw.decode()
_changes=(("PREP = HERE / (PREFIX + 'preparation-v1.json')",
    "PREP = HERE / 'sft31-current-first-local-attention-operation-root-prep-resume-20261011-operation-preparation-v2.json'"),
    ('def run(path, digest, output):\n    plan, capture = admission(path,digest,output)',
     "def run(path, digest, output):\n    os.environ['NUMEXPR_NUM_THREADS'] = '1'\n    plan, capture = admission(path,digest,output)"),
    ('    output = Path(output); report = dict(',
     '    output = Path(output); output.mkdir(mode=0o700, exist_ok=False); report = dict('))
_compiled=_original
for _before,_after in _changes:
    if _compiled.count(_before)!=1 or _after in _compiled:raise ValueError('Exact queue-entry repair seam')
    _compiled=_compiled.replace(_before,_after,1)
_inverse=_compiled
for _before,_after in reversed(_changes):_inverse=_inverse.replace(_after,_before,1)
if _inverse!=_original:raise ValueError('Whole original operation inverse; all tensor/reference/admission predicates unchanged')
exec(compile(_compiled,__file__+':private_math_thread_and_create_only_output_inverse','exec'),globals())
