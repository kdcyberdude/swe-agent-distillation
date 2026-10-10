"""Default-off numerical endpoint recovery; warm parent API only, original capture unchanged."""
import hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent
_PREFIX='sft31-placement-replay-numerical-endpoint-recovery-resume-20261011-'
_CAPTURE=HERE/'sft31-placement-replay-numerical-capture-next-resume-20261011-worker-v2.py'
_original=_CAPTURE.read_bytes()
if hashlib.sha256(_original).hexdigest()!='f957c6fe0208dcf9be472deee45afc8d09dc42853d3b27fb0da64aaa45cf99ce':raise ValueError('Exact capture V2 source')
_original=_original.decode()
_before="    complete, account = original_complete, original_account"
_after=_before+"\n    require(issubclass(parent_class,native_class) and list(inspect.signature(native_class.complete).parameters)==['self','step','row'] and list(inspect.signature(parent_class.complete).parameters)==['self','step','row'], 'Exact native and parent two-argument warm API')\n    require(complete.count('return super().complete(0, row, {}, {})')==1, 'One native four-argument cohort delegation')\n    complete=complete.replace('return super().complete(0, row, {}, {})','return super().complete(0, row)',1)"
_inverse_before="    require(inverse_complete == original_complete and inverse_account == original_account,"
_inverse_after="    inverse_complete=inverse_complete.replace('return super().complete(0, row)','return super().complete(0, row, {}, {})',1)\n"+_inverse_before
_changes=(("PREP = HERE / (PREFIX + 'preparation-v2.json')", "PREP = HERE / '"+_PREFIX+"preparation-v1.json'"),
("APS = {arm: HERE / (PREFIX + 'admitted-' + arm + '-v2.json') for arm in ('control', 'candidate')}","APS = {arm: HERE / ('"+_PREFIX+"admitted-' + arm + '-v1.json') for arm in ('control', 'candidate')}"),
(_before,_after),(_inverse_before,_inverse_after))
_compiled=_original
for _a,_b in _changes:
    if _compiled.count(_a)!=1 or _b in _compiled:raise ValueError('One endpoint recovery source seam')
    _compiled=_compiled.replace(_a,_b,1)
_inverse=_compiled
for _a,_b in reversed(_changes):_inverse=_inverse.replace(_b,_a,1)
if _inverse!=_original:raise ValueError('Whole capture V2 inverse; parent warm delegation and owned identities only')
exec(compile(_compiled,__file__+':endpoint_parent_warm_API_inverse','exec'),globals())
