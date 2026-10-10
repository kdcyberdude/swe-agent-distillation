"""Final bounded full-update diagnostic trial; original V5 source and failure path exact."""
import hashlib
from pathlib import Path
from types import ModuleType

_here6=Path(__file__).resolve().parent
_prefix6='sft31-current-combined-route-profile-resume-20261010-'
_path6=_here6/(_prefix6+'worker-v5.py');_raw6=_path6.read_bytes()
if hashlib.sha256(_raw6).hexdigest()!='81f7378305bdad2188655a20fadd83552375a06e9623cba2a10d3b54ae5a1568':
    raise ValueError('Frozen V5 failed256MiB capture control')
_tail6="exec(compile(_source5,__file__+':exact_V4_budget_retention_inverse','exec'),globals())\n"
if _raw6.decode().count(_tail6)!=1:raise ValueError('Original V5 bootstrap final entry')
_bootstrap6={'__file__':str(_path6),'__name__':'private_V5_bounded_capture_bootstrap'}
exec(compile(_raw6.decode().replace(_tail6,'',1),str(_path6)+':definition_bootstrap_only','exec'),_bootstrap6)


def _private_tools6():
    base=_bootstrap6['_private_tools5']();original=base.changed_source;source=original
    changes=(('TRACE_CAP=256*2**20','TRACE_CAP=1024*2**20'),('ARTIFACT_CAP=288*2**20','ARTIFACT_CAP=1088*2**20'))
    for before,after in changes:
        if source.count(before)!=1 or after in source:raise ValueError('One exact final bounded capture cap seam')
        source=source.replace(before,after,1)
    inverse=source
    for before,after in reversed(changes):inverse=inverse.replace(after,before,1)
    if inverse!=original:raise ValueError('Whole V5 source tools budget inverse')
    module=ModuleType('private_native_activity_budget_tools6');module.__file__=base.__file__
    exec(compile(source,str(Path(__file__).resolve())+':private_V5_budget_inverse','exec'),module.__dict__)
    module.original_source=base.original_source;module.changed_source=source;module.activity_changes=base.activity_changes
    module.budget_original_source=original;module.budget_changes=changes
    return module


_original6=_bootstrap6['_source5'];_source6=_original6
_changes6=(("f'prepare-{mode}-v5.json'","f'prepare-{mode}-v6.json'"),
    ("f'admitted-{mode}-v5.json'","f'admitted-{mode}-v6.json'"),
    ("PREFIX + 'controller-v5.py'","PREFIX + 'controller-v6.py'"),
    ('_v1=_private_tools5()','_v1=_private_tools6()'),
    ('trace_cap_bytes_per_rank=TRACE_CAP,artifact_cap_bytes_per_rank=ARTIFACT_CAP,',
     'trace_cap_bytes_per_rank=TRACE_CAP,artifact_cap_bytes_per_rank=ARTIFACT_CAP,controller_output_cap_bytes=8*2**30,'),
    ('Native profiler trace256MiB cap exceeded','Native profiler trace1GiB cap exceeded'),
    ('Exact profiler artifact288MiB cap per rank','Exact profiler artifact1088MiB cap per rank'))
for _before6,_after6 in _changes6:
    if _source6.count(_before6)!=1 or _after6 in _source6:raise ValueError('One exact V6 cap/identity seam: '+_before6[:90])
    _source6=_source6.replace(_before6,_after6,1)
_inverse6=_source6
for _before6,_after6 in reversed(_changes6):_inverse6=_inverse6.replace(_after6,_before6,1)
if _inverse6!=_original6:raise ValueError('Whole V5 cap/identity inverse')
_compat_ref4=_bootstrap6['_compat_ref4'];_screen_ref5=_bootstrap6['_screen_ref5']
_cpu4,_cuda4=_bootstrap6['_cpu4'],_bootstrap6['_cuda4']
exec(compile(_source6,__file__+':exact_V5_caps_identity_inverse','exec'),globals())
