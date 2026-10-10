"""Private V4 worker identity; exact diagnostic V3 controller behavior."""
import hashlib
from pathlib import Path

_here4=Path(__file__).resolve().parent
_prefix4='sft31-current-combined-route-profile-resume-20261010-'
_path4=_here4/(_prefix4+'controller-v3.py');_raw4=_path4.read_bytes()
if hashlib.sha256(_raw4).hexdigest()!='33cde1a89a3d8eb234dddf607633457435a7b2c63e41813e3f23dd56406b3f31':
    raise ValueError('Frozen original V3 diagnostic controller')
_tail4="exec(compile(_source3,__file__+':exact_V2_controller_identity_inverse','exec'),globals())\n"
if _raw4.decode().count(_tail4)!=1:raise ValueError('One V3 controller bootstrap final entry')
_bootstrap4={'__file__':str(_path4),'__name__':'private_V3_controller_identity_bootstrap'}
exec(compile(_raw4.decode().replace(_tail4,'',1),str(_path4)+':definition_bootstrap_only','exec'),_bootstrap4)
_original4=_bootstrap4['_source3'];_source4=_original4
_changes4=(("    (\"worker = load(HERE / (PREFIX + 'worker-v4.py'),\",\"worker = load(HERE / (PREFIX + 'worker-v3.py'),\"),\n","    # Original Ready V4 worker load identity already matches owned V4.\n"),
    ("    (\"(worker.CB + 'worker-v1.py', PREFIX + 'worker-v4.py')\",\"(worker.CB + 'worker-v1.py', PREFIX + 'worker-v3.py')\"),\n","    # Original Ready V4 source owner identity already matches owned V4.\n"))
for _before4,_after4 in _changes4:
    if _source4.count(_before4)!=1 or _after4 in _source4:raise ValueError('One exact V4 controller worker identity seam')
    _source4=_source4.replace(_before4,_after4,1)
_inverse4=_source4
for _before4,_after4 in reversed(_changes4):_inverse4=_inverse4.replace(_after4,_before4,1)
if _inverse4!=_original4:raise ValueError('Whole V3 diagnostic controller identity inverse')
exec(compile(_source4,__file__+':exact_V3_controller_identity_inverse','exec'),globals())
