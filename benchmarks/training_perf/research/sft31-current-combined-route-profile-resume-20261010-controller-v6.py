"""V6 caps and identities; both inherited whole-output guards reconciled before entry."""
import hashlib
from pathlib import Path

_here6=Path(__file__).resolve().parent
_prefix6='sft31-current-combined-route-profile-resume-20261010-'
_path6=_here6/(_prefix6+'controller-v5.py');_raw6=_path6.read_bytes()
if hashlib.sha256(_raw6).hexdigest()!='0114e9be81ba07bd6108c34f14c011024ba88302696600b54831057bebc1955b':
    raise ValueError('Frozen V5 whole-output failure control')
_tail6="exec(compile(_source5,__file__+':exact_V4_controller_budget_identity_inverse','exec'),globals())\n"
if _raw6.decode().count(_tail6)!=1:raise ValueError('Original V5 controller bootstrap final entry')
_bootstrap6={'__file__':str(_path6),'__name__':'private_V5_controller_cap_bootstrap'}
exec(compile(_raw6.decode().replace(_tail6,'',1),str(_path6)+':definition_bootstrap_only','exec'),_bootstrap6)
_original6=_bootstrap6['_source5'];_source6=_original6
_guard_insertion6=("    return worker.seams.change(source, (\n",
    "    return worker.seams.change(source, (\n        (\"<=1*2**30,'Bounded1GiB retained update1 artifacts'\",\"<=8*2**30,'Bounded8GiB retained original6 diagnostic artifacts'\"),\n        (\"<=1*2**30,'Bounded1GiB final update1 artifacts'\",\"<=8*2**30,'Bounded8GiB final original6 diagnostic artifacts'\"),\n")
_changes6=(("worker = load(HERE / (PREFIX + 'worker-v5.py'),","worker = load(HERE / (PREFIX + 'worker-v6.py'),"),
    ("(worker.CB + 'worker-v1.py', PREFIX + 'worker-v5.py')","(worker.CB + 'worker-v1.py', PREFIX + 'worker-v6.py')"),
    ('Per-rank288MiB profiler artifacts','Per-rank1088MiB profiler artifacts'),
    ("exec(compile(_source,__file__+':whole_original_controller_profile_inverse','exec'),globals())",
     "_source=_ready.worker.seams.change(_source,(_guard_insertion6,))\nexec(compile(_source,__file__+':whole_original_controller_profile_inverse','exec'),globals())"))
for _before6,_after6 in _changes6:
    if _source6.count(_before6)!=1 or _after6 in _source6:raise ValueError('One exact V6 controller identity/cap seam')
    _source6=_source6.replace(_before6,_after6,1)
_inverse6=_source6
for _before6,_after6 in reversed(_changes6):_inverse6=_inverse6.replace(_after6,_before6,1)
if _inverse6!=_original6:raise ValueError('Whole V5 controller identity and whole-output guard inverse')
exec(compile(_source6,__file__+':exact_V5_controller_caps_identity_inverse','exec'),globals())
