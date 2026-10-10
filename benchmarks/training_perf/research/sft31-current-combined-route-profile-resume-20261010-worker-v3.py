"""Immutable V3 identity successor; profiler V2 behavior remains exact."""
import hashlib
from pathlib import Path

_here=Path(__file__).resolve().parent
_prefix='sft31-current-combined-route-profile-resume-20261010-'
_path=_here/(_prefix+'worker-v2.py')
if hashlib.sha256(_path.read_bytes()).hexdigest()!='0445194b6e5eecde75dab3105a2626e85d11528bca201d67e7ceb42f34c9dbf1':
    raise ValueError('Frozen V2 diagnostic/source-registry control')
_original3=_path.read_text();_source3=_original3
_changes3=(
    ("f'prepare-{mode}-v2.json'","f'prepare-{mode}-v3.json'"),
    ("f'admitted-{mode}-v2.json'","f'admitted-{mode}-v3.json'"),
    ("PREFIX + 'controller-v2.py'","PREFIX + 'controller-v3.py'"))
for _before3,_after3 in _changes3:
    if _source3.count(_before3)!=1 or _after3 in _source3:raise ValueError('One exact owned identity seam')
    _source3=_source3.replace(_before3,_after3,1)
_inverse3=_source3
for _before3,_after3 in reversed(_changes3):_inverse3=_inverse3.replace(_after3,_before3,1)
if _inverse3!=_original3:raise ValueError('Complete V2 behavior inverse')
exec(compile(_source3,__file__+':exact_V2_profile_identity_inverse','exec'),globals())
