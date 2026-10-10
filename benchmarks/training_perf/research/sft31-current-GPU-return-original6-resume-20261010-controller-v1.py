"""Default-off exact G original6 private CUDA-return binding."""
import hashlib
from pathlib import Path
ENTRY = Path(__file__).resolve()
ORIGINAL = ENTRY.parent / 'sft31-current-GPU-accum-original6-resume-20261010-controller-v1.py'
EXPECTED_SHA = '4ef3aff4117ed8c809debff8ee506087b84c5c257f43152d63745fac1ecf9d68'
SEAMS = [('PREFIX = "sft31-current-GPU-accum-original6-resume-20261010-"', 'PREFIX = "sft31-current-GPU-return-original6-resume-20261010-"', 1), ('sft31-current-GPU-accum-original6-resume-20261010-entry-v1.py', 'sft31-current-GPU-return-original6-resume-20261010-entry-v1.py', 1), ("'GPU-accum-original6-backward-rank'", "'GPU-return-original6-backward-rank'", 1), ('GPU_ACCUM_ORIGINAL6_COMPLETED_PENDING_FRESH_CPU_STATE_AND_TERMINAL_EQUIVALENCE', 'GPU_RETURN_ORIGINAL6_COMPLETED_PENDING_FRESH_CPU_STATE_AND_QUALITY', 1), ("original_final_CPU_casts_preserved':True", "original_final_CPU_casts_preserved':False", 1), ('and final original CPU casts', 'and final CUDA K/V BF16 casts', 1), ('Fresh finite/state/terminal byte equivalence to the earned replica32 terminal is required before pilot reuse; new pilot, controlled fulltraining performance, sustained use and hardware limits are not inferred.', 'New CUDA final cast cohort needs fresh finite/state/terminal and appropriate quality joins; no automatic pilot or controlled performance inheritance.', 1)]
_extra_namespace = {}
_source = ORIGINAL.read_text()
if hashlib.sha256(_source.encode()).hexdigest() != EXPECTED_SHA:
    raise ValueError("Frozen original6 source changed")
_rendered = _source
for before, after, count in SEAMS:
    if _rendered.count(before) != count:
        raise ValueError("Unique private original6 seam")
    _rendered = _rendered.replace(before, after, count)
_inverse = _rendered
for before, after, count in reversed(SEAMS):
    if _inverse.count(after) != count:
        raise ValueError("Unique private original6 inverse seam")
    _inverse = _inverse.replace(after, before, count)
if _inverse != _source:
    raise ValueError("Complete original6 source inverse")
_namespace = {"__name__": "private_GPU_return_original6", "__file__": str(ENTRY), **_extra_namespace}
exec(compile(_rendered, str(ENTRY)+":private_source", "exec"), _namespace)
globals().update({key:value for key,value in _namespace.items() if not key.startswith("__")})
if __name__ == "__main__":
    main()
