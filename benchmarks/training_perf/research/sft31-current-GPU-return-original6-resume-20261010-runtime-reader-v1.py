"""Default-off private original6 scalar reader; no tensor values or quality reuse."""
import hashlib
from pathlib import Path

ENTRY = Path(__file__).resolve()
ORIGINAL = ENTRY.parent / 'sft31-current-GPU-accum-original6-resume-20261010-runtime-reader-v1.py'
EXPECTED_SHA = '9c4edcecd3103ff670f43fad603aac11991601f8dadddca2f1d92be3ff162a59'
SEAMS = [
    ('sft31-current-GPU-accum-original6-resume-20261010-',
     'sft31-current-GPU-return-original6-resume-20261010-', 1),
    ('"CPU": 44', '"CPU": 47', 1),
    ('os.sched_getaffinity(0) == {44}', 'os.sched_getaffinity(0) == {47}', 1),
    ('Root CPU44 one thread, no CUDA', 'Root CPU47 one thread, no CUDA', 1),
    ('GPU_ACCUM_ORIGINAL6_COMPLETED_PENDING_FRESH_CPU_STATE_AND_TERMINAL_EQUIVALENCE',
     'GPU_RETURN_ORIGINAL6_COMPLETED_PENDING_FRESH_CPU_STATE_AND_QUALITY', 1),
    ("and summary['original_final_CPU_casts_preserved']",
     "and summary['original_final_CPU_casts_preserved'] is False", 1),
    ("f'GPU-accum-original6-ready-rank", "f'GPU-return-original6-ready-rank", 1),
    ("f'GPU-accum-original6-grouped-binding-rank", "f'GPU-return-original6-grouped-binding-rank", 1),
    ("f'GPU-accum-original6-backward-rank", "f'GPU-return-original6-backward-rank", 1),
    ("proof['training_source_sha256']", "proof['tensor_training_body_sha256']", 1),
    ("and strict['source_inverse']['complete_accumulators_staged_to_CPU_before_original_final_casts']",
     "and strict['source_inverse']['complete_accumulators_staged_to_CPU_before_original_final_casts'] is False", 1),
    ("plan['GPU_accum_original6']['candidate']['path']", "plan['GPU_return_original6']['candidate']['path']", 1),
    ('CLOSED_GPU_ACCUM_ORIGINAL6_RUNTIME_FAILURE_QUALIFICATION_UNKNOWN',
     'CLOSED_GPU_RETURN_ORIGINAL6_RUNTIME_FAILURE_QUALIFICATION_UNKNOWN', 1),
    ('CLOSED_GPU_ACCUM_ORIGINAL6_METADATA_RUNTIME_PASS_TENSOR_INTEGRITY_PENDING',
     'CLOSED_GPU_RETURN_ORIGINAL6_METADATA_RUNTIME_PASS_TENSOR_INTEGRITY_PENDING', 1),
    ('GPU_ACCUM_ORIGINAL6_METADATA_CLOSURE_HELD', 'GPU_RETURN_ORIGINAL6_METADATA_CLOSURE_HELD', 1),
    ('GPU_accum_original6_metadata_runtime_closure_v1', 'GPU_return_original6_metadata_runtime_closure_v1', 1),
]
_source = ORIGINAL.read_text()
if hashlib.sha256(_source.encode()).hexdigest() != EXPECTED_SHA:
    raise ValueError('Frozen original6 reader changed')
_rendered = _source
for _before, _after, _count in SEAMS:
    if _rendered.count(_before) != _count:
        raise ValueError('Unique private reader seam: ' + _before)
    _rendered = _rendered.replace(_before, _after, _count)
_inverse = _rendered
for _before, _after, _count in reversed(SEAMS):
    if _inverse.count(_after) != _count:
        raise ValueError('Unique private reader inverse: ' + _after)
    _inverse = _inverse.replace(_after, _before, _count)
if _inverse != _source:
    raise ValueError('Complete private reader inverse failed')
_namespace = {'__name__': 'private_GPU_return_original6_reader', '__file__': str(ENTRY)}
exec(compile(_rendered, str(ENTRY) + ':private_source', 'exec'), _namespace)
globals().update({key: value for key, value in _namespace.items() if not key.startswith('__')})
if __name__ == '__main__':
    main()
