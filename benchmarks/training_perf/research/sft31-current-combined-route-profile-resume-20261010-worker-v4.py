"""Private supported native activity groups; original V3 is an immutable control."""
import hashlib
from pathlib import Path
from types import ModuleType

_here4=Path(__file__).resolve().parent
_prefix4='sft31-current-combined-route-profile-resume-20261010-'
_cpu4=['USER_ANNOTATION','EXTERNAL_CORRELATION']
_cuda4=['CONCURRENT_KERNEL','GPU_MEMCPY','GPU_MEMSET','CUDA_RUNTIME','CUDA_DRIVER','GPU_USER_ANNOTATION','OVERHEAD']
_compat_ref4=dict(path=str(_here4/(_prefix4+'activity-filter-CPU-compatibility-v1.json')),bytes=11084,
    sha256='10300ac49784997d7313694f05a3fc3b60e5cdf35a7ab0ed070efe212e9b1e03')


def _private_tools4():
    path=_here4/(_prefix4+'worker-v1.py');raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!='788ebbf343dbfd38cfdc6c60413b5323fedc2bff6059f1c2397b3a3f30e59179':
        raise ValueError('Frozen original diagnostic source tools')
    original=raw.decode();source=original
    changes=(("CPU_ACTIVITIES=['user_annotation']",'CPU_ACTIVITIES='+repr(_cpu4)),
        ("CUDA_ACTIVITIES=['kernel','gpu_memcpy','gpu_memset','external_correlation','cuda_runtime',\n    'cuda_driver','gpu_user_annotation','cuda_sync','cuda_event','overhead']",'CUDA_ACTIVITIES='+repr(_cuda4)),
        ('capture_overload_names=False)','capture_overload_names=False,enable_cuda_sync_events=True)'))
    for before,after in changes:
        if source.count(before)!=1 or after in source:raise ValueError('One exact native activity instrumentation seam')
        source=source.replace(before,after,1)
    inverse=source
    for before,after in reversed(changes):inverse=inverse.replace(after,before,1)
    if inverse!=original:raise ValueError('Whole original diagnostic tools inverse')
    module=ModuleType('private_supported_native_activity_tools4');module.__file__=str(path)
    exec(compile(source,str(Path(__file__).resolve())+':private_original_tools_native_activity_inverse','exec'),module.__dict__)
    module.original_source=original;module.changed_source=source;module.activity_changes=changes
    return module


_path4=_here4/(_prefix4+'worker-v3.py');_raw4=_path4.read_bytes()
if hashlib.sha256(_raw4).hexdigest()!='168649915e990a9dc82430f74e0aff36fabae5893252a8ffce2052dcd9d36531':
    raise ValueError('Frozen V3 failed native-filter control')
_tail4="exec(compile(_source3,__file__+':exact_V2_profile_identity_inverse','exec'),globals())\n"
if _raw4.decode().count(_tail4)!=1:raise ValueError('Original V3 bootstrap final entry')
_bootstrap4={'__file__':str(_path4),'__name__':'private_V3_source_identity_bootstrap'}
exec(compile(_raw4.decode().replace(_tail4,'',1),str(_path4)+':definition_bootstrap_only','exec'),_bootstrap4)
_original4=_bootstrap4['_source3'];_source4=_original4
_changes4=(("    (\"f'prepare-{mode}-v4.json'\",\"f'prepare-{mode}-v3.json'\"),\n","    # Original Ready V4 PREP identity already matches owned V4.\n"),
    ("    (\"f'admitted-{mode}-v4.json'\",\"f'admitted-{mode}-v3.json'\"),\n","    # Original Ready V4 AP identity already matches owned V4.\n"),
    ("    (\"PREFIX + 'controller-v4.py'\",\"PREFIX + 'controller-v3.py'\"),\n","    # Original Ready V4 controller identity already matches owned V4.\n"),
    ("_v1=load(HERE/(PREFIX+'worker-v1.py'),'frozen_combined_profile_source_tools')","_v1=_private_tools4()"),
    ("PROFILE_NEW_FIELDS={'combined_profile','combined_profile_prerequisites','expected_profile_counts'}",
     "PROFILE_NEW_FIELDS={'combined_profile','combined_profile_prerequisites','expected_profile_counts'}\n_profile_refs['native_activity_filter_compatibility']=_compat_ref4"),
    ('sparse_calibration_required=True,calibration_trace_cap_bytes=256*1024,',
     'native_cuda_sync_events=True,cuda_event_native_filter_collected=False,\n        sparse_calibration_required=True,calibration_trace_cap_bytes=256*1024,'),
    ("'Frozen source prerequisite PASS')","'Frozen source prerequisite PASS')\n    require(records['native_activity_filter_compatibility']['passed'], 'Exact native activity parser compatibility PASS')"))
for _before4,_after4 in _changes4:
    if _source4.count(_before4)!=1 or _after4 in _source4:raise ValueError('One exact V4 source/prerequisite instrumentation seam: '+_before4[:90])
    _source4=_source4.replace(_before4,_after4,1)
_inverse4=_source4
for _before4,_after4 in reversed(_changes4):_inverse4=_inverse4.replace(_after4,_before4,1)
if _inverse4!=_original4:raise ValueError('Whole V3 identity/native-group/prerequisite source inverse')
exec(compile(_source4,__file__+':exact_V3_native_activity_instrumentation_inverse','exec'),globals())
