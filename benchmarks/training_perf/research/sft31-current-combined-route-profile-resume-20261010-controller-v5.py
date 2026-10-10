"""Private V5 identity and256MiB stat/hash guard; original controller validation exact."""
import hashlib
from pathlib import Path

_here5=Path(__file__).resolve().parent
_prefix5='sft31-current-combined-route-profile-resume-20261010-'
_path5=_here5/(_prefix5+'controller-v4.py');_raw5=_path5.read_bytes()
if hashlib.sha256(_raw5).hexdigest()!='dd8f953601ea17fed4ed97be8126f2d41bf6e3e355aaeb5e99ec04b8838abe03':
    raise ValueError('Frozen V4 diagnostic controller')
_tail5="exec(compile(_source4,__file__+':exact_V3_controller_identity_inverse','exec'),globals())\n"
if _raw5.decode().count(_tail5)!=1:raise ValueError('Original V4 controller bootstrap final entry')
_bootstrap5={'__file__':str(_path5),'__name__':'private_V4_controller_budget_bootstrap'}
exec(compile(_raw5.decode().replace(_tail5,'',1),str(_path5)+':definition_bootstrap_only','exec'),_bootstrap5)
_original5=_bootstrap5['_source4'];_source5=_original5
_changes5=(
    ('    # Original Ready V4 worker load identity already matches owned V4.\n',
     '    ("worker = load(HERE / (PREFIX + \'worker-v4.py\'),","worker = load(HERE / (PREFIX + \'worker-v5.py\'),"),\n'),
    ('    # Original Ready V4 source owner identity already matches owned V4.\n',
     '    ("(worker.CB + \'worker-v1.py\', PREFIX + \'worker-v4.py\')","(worker.CB + \'worker-v1.py\', PREFIX + \'worker-v5.py\')"),\n'),
    ('Per-rank128MiB profiler artifacts','Per-rank288MiB profiler artifacts'))
for _before5,_after5 in _changes5:
    if _source5.count(_before5)!=1 or _after5 in _source5:raise ValueError('One exact V5 controller identity/budget label seam')
    _source5=_source5.replace(_before5,_after5,1)
_inverse5=_source5
for _before5,_after5 in reversed(_changes5):_inverse5=_inverse5.replace(_after5,_before5,1)
if _inverse5!=_original5:raise ValueError('Whole V4 controller identity/budget inverse')
exec(compile(_source5,__file__+':exact_V4_controller_budget_identity_inverse','exec'),globals())
