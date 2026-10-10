"""Immutable V3 controller identity; V2 diagnostic guards remain exact."""
import hashlib
from pathlib import Path

_here=Path(__file__).resolve().parent
_prefix='sft31-current-combined-route-profile-resume-20261010-'
_path=_here/(_prefix+'controller-v2.py')
if hashlib.sha256(_path.read_bytes()).hexdigest()!='7da637be6cadf5643c0ca4616e5e0256382adf4f4573a848e6ae66dbfaab577f':
    raise ValueError('Frozen V2 diagnostic controller')
_original3=_path.read_text();_source3=_original3
_changes3=(
    ("worker = load(HERE / (PREFIX + 'worker-v2.py'),","worker = load(HERE / (PREFIX + 'worker-v3.py'),"),
    ("(worker.CB + 'worker-v1.py', PREFIX + 'worker-v2.py')","(worker.CB + 'worker-v1.py', PREFIX + 'worker-v3.py')"))
for _before3,_after3 in _changes3:
    if _source3.count(_before3)!=1 or _after3 in _source3:raise ValueError('One exact owned controller identity seam')
    _source3=_source3.replace(_before3,_after3,1)
_inverse3=_source3
for _before3,_after3 in reversed(_changes3):_inverse3=_inverse3.replace(_after3,_before3,1)
if _inverse3!=_original3:raise ValueError('Complete V2 controller inverse')
exec(compile(_source3,__file__+':exact_V2_controller_identity_inverse','exec'),globals())
