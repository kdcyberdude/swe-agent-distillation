"""Default-off256MiB Adam1 capture; native categories and complete-update source exact."""
import hashlib
from pathlib import Path
from types import ModuleType

_here5=Path(__file__).resolve().parent
_prefix5='sft31-current-combined-route-profile-resume-20261010-'
_screen_ref5=dict(path=str(_here5/(_prefix5+'partial-trace-size-screen-v1.json')),bytes=25600,
    sha256='b9d95ca43a6f33711556dab03aa63d8c865dc000dc6366607642adcdcf45a31a')
_path5=_here5/(_prefix5+'worker-v4.py');_raw5=_path5.read_bytes()
if hashlib.sha256(_raw5).hexdigest()!='d16ea98634c587d654ac936f211ab638bc70af9ddab301b5d5a61a2ac57844af':
    raise ValueError('Frozen V4 failed64MiB capture control')
_tail5="exec(compile(_source4,__file__+':exact_V3_native_activity_instrumentation_inverse','exec'),globals())\n"
if _raw5.decode().count(_tail5)!=1:raise ValueError('Original V4 bootstrap final entry')
_bootstrap5={'__file__':str(_path5),'__name__':'private_V4_bounded_capture_bootstrap'}
exec(compile(_raw5.decode().replace(_tail5,'',1),str(_path5)+':definition_bootstrap_only','exec'),_bootstrap5)


def _private_tools5():
    base=_bootstrap5['_private_tools4']();original=base.changed_source;source=original
    changes=(('TRACE_CAP=64*2**20','TRACE_CAP=256*2**20'),('ARTIFACT_CAP=128*2**20','ARTIFACT_CAP=288*2**20'))
    for before,after in changes:
        if source.count(before)!=1 or after in source:raise ValueError('One exact capture budget seam')
        source=source.replace(before,after,1)
    inverse=source
    for before,after in reversed(changes):inverse=inverse.replace(after,before,1)
    if inverse!=original:raise ValueError('Whole V4 source tools budget inverse')
    module=ModuleType('private_native_activity_budget_tools5');module.__file__=base.__file__
    exec(compile(source,str(Path(__file__).resolve())+':private_V4_budget_inverse','exec'),module.__dict__)
    module.original_source=base.original_source;module.changed_source=source;module.activity_changes=base.activity_changes
    module.budget_original_source=original;module.budget_changes=changes
    return module


_original5=_bootstrap5['_source4'];_source5=_original5
_changes5=(
    ('    # Original Ready V4 PREP identity already matches owned V4.\n',
     '    ("f\'prepare-{mode}-v4.json\'","f\'prepare-{mode}-v5.json\'"),\n'),
    ('    # Original Ready V4 AP identity already matches owned V4.\n',
     '    ("f\'admitted-{mode}-v4.json\'","f\'admitted-{mode}-v5.json\'"),\n'),
    ('    # Original Ready V4 controller identity already matches owned V4.\n',
     '    ("PREFIX + \'controller-v4.py\'","PREFIX + \'controller-v5.py\'"),\n'),
    ('_v1=_private_tools4()','_v1=_private_tools5()'),
    ("_profile_refs['native_activity_filter_compatibility']=_compat_ref4",
     "_profile_refs['native_activity_filter_compatibility']=_compat_ref4\n_profile_refs['retained_partial_trace_size_screen']=_screen_ref5"),
    ("'Exact native activity parser compatibility PASS')",
     "'Exact native activity parser compatibility PASS')\n    require(records['retained_partial_trace_size_screen']['passed'] and records['retained_partial_trace_size_screen']['size_category_screen_only'], 'Exact retained failed-trace size evidence; no fit or correlation claim')"),
    ("Native profiler trace64MiB cap exceeded","Native profiler trace256MiB cap exceeded"),
    ('Exact profiler artifact128MiB cap per rank','Exact profiler artifact288MiB cap per rank'))

for _before5,_after5 in _changes5:
    if _source5.count(_before5)!=1 or _after5 in _source5:raise ValueError('One exact V5 budget/identity/retention seam: '+_before5[:90])
    _source5=_source5.replace(_before5,_after5,1)
_inverse5=_source5
for _before5,_after5 in reversed(_changes5):_inverse5=_inverse5.replace(_after5,_before5,1)
if _inverse5!=_original5:raise ValueError('Whole V4 budget identity inverse')
_compat_ref4=_bootstrap5['_compat_ref4']
_cpu4,_cuda4=_bootstrap5['_cpu4'],_bootstrap5['_cuda4']
exec(compile(_source5,__file__+':exact_V4_budget_retention_inverse','exec'),globals())
