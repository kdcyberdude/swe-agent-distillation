"""Default-off workspace dispatch successor; frozen mathematical sources unchanged."""
import hashlib
from pathlib import Path
_alias_path=Path(__file__).resolve().parent/'sft31-placement-replay-numerical-root-dispatch-prep-resume-20261011-assemble-v1.py'
_alias_raw=_alias_path.read_bytes()
if hashlib.sha256(_alias_raw).hexdigest()!='d6cd2764469f2dc0397c1a5b39b7f4db2a90db64c905e5034f757a6dc6d91ed8':raise ValueError('Exact frozen root dispatch predecessor')
_alias_original=_alias_raw.decode()
_alias_changes=(('sft31-placement-replay-numerical-root-dispatch-prep-resume-20261011-', 'sft31-placement-replay-numerical-root-dispatch-workspace-resume-20261011-'), ("return dict(label=plan['job_label'],kind='diagnostic',diagnostic_timing=True,", "return dict(label=plan['job_label'],kind='diagnostic',diagnostic_timing=True,\n        environment={'CUBLAS_WORKSPACE_CONFIG':':4096:8'},"), ("    queue=load(HERE.parent/'gpu_queue.py','pure_original_queue_manifest_validation')", "    require(job.get('environment')=={'CUBLAS_WORKSPACE_CONFIG':':4096:8'},'Exact inherited pre-CUDA centered workspace')\n    queue=load(HERE.parent/'gpu_queue.py','pure_original_queue_manifest_validation')"))
_alias_source=_alias_original
for _before,_after in _alias_changes:
    if _alias_source.count(_before)!=1 or _after in _alias_source:raise ValueError('Exact workspace identity/environment seam')
    _alias_source=_alias_source.replace(_before,_after,1)
_alias_inverse=_alias_source
for _before,_after in reversed(_alias_changes):_alias_inverse=_alias_inverse.replace(_after,_before,1)
if _alias_inverse!=_alias_original:raise ValueError('Whole predecessor inverse')
exec(compile(_alias_source,__file__+':exact_workspace_dispatch_inverse','exec'),globals())
