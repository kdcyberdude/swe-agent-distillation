"""Only PREP/AP identity aliases over the exact frozen capture V2 worker."""
import hashlib
from pathlib import Path

_root_here=Path(__file__).resolve().parent
_root_prefix='sft31-placement-replay-numerical-root-dispatch-prep-resume-20261011-'
_capture_path=_root_here/'sft31-placement-replay-numerical-capture-next-resume-20261011-worker-v2.py'
_capture_raw=_capture_path.read_bytes()
if hashlib.sha256(_capture_raw).hexdigest()!='f957c6fe0208dcf9be472deee45afc8d09dc42853d3b27fb0da64aaa45cf99ce':
    raise ValueError('Exact frozen capture V2 worker')
_capture_original=_capture_raw.decode()
_identity_changes=(
    ("PREP = HERE / (PREFIX + 'preparation-v2.json')", "PREP = HERE / '"+_root_prefix+"preparation-v1.json'"),
    ("APS = {arm: HERE / (PREFIX + 'admitted-' + arm + '-v2.json') for arm in ('control', 'candidate')}",
     "APS = {arm: HERE / ('"+_root_prefix+"admitted-' + arm + '-v1.json') for arm in ('control', 'candidate')}"))
_compiled=_capture_original
for _before,_after in _identity_changes:
    if _compiled.count(_before)!=1 or _after in _compiled:raise ValueError('Exact root identity alias')
    _compiled=_compiled.replace(_before,_after,1)
_inverse=_compiled
for _before,_after in reversed(_identity_changes):_inverse=_inverse.replace(_after,_before,1)
if _inverse!=_capture_original:raise ValueError('Whole capture V2 source inverse; root paths only')
exec(compile(_compiled,__file__+':frozen_capture_V2_root_identity_inverse','exec'),globals())
