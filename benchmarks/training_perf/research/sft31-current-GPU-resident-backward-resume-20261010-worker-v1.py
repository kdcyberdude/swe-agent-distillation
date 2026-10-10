"""Default-off current-G CUDA-resident attention gradient-return operation."""
import hashlib
from pathlib import Path

ENTRY = Path(__file__).resolve()
ORIGINAL = ENTRY.parent / 'sft31-current-attention-native-order-replicas-GPU-accum-resume-20261010-worker-v1.py'
EXPECTED_SHA = "86395cfc3df5f629e50f3ed1c165b699ee1c65cdb67d5cfea9faf71b57a14461"
SEAMS = [('PREFIX = "sft31-current-attention-native-order-replicas-GPU-accum-resume-20261010-"', 'PREFIX = "sft31-current-GPU-resident-backward-resume-20261010-"', 1), ('ORIGINAL_CANDIDATE = HERE / "sft31-current-attention-native-order-replicas-resume-20261010-candidate-v1.py"', 'ORIGINAL_CANDIDATE = HERE / "sft31-current-attention-native-order-replicas-GPU-accum-resume-20261010-candidate-v1.py"', 1), ('Bounded R32 CPU/GPU accumulation screen', 'Bounded R32 GPU-resident gradient-return screen', 1), ('dict(head_chunk=32, accumulator_device=accumulator,', "dict(head_chunk=32, accumulator_device='gpu', completed_gradient_staging_device=accumulator,", 1), ('CPU_accumulator_pair_diagnostic', 'CPU_staged_return_pair_diagnostic', 1), ('CPU_accumulator_SHA256', 'CPU_staged_return_SHA256', 2), ('exact_CPU_accumulator', 'exact_CPU_staged_return', 1), ('ACTUAL_SM89_R32_GPU_ACCUMULATION_SCREEN_COMPLETE_ALL_QUALIFICATION_HELD', 'ACTUAL_SM89_R32_GPU_RESIDENT_RETURN_SCREEN_COMPLETE_ALL_QUALIFICATION_HELD', 1), ('Both arms use earned R32 backward and unchanged native forward. GPU arm preserves reverse FP32 add order;', 'Both arms use current G GPU-accumulated R32 backward and native forward;', 1), ('completed accumulators stage to CPU once before original final CPU casts/return.', 'control stages gradients to CPU; candidate casts K/V on CUDA and retains CUDA returns.', 1), ('CPU-versus-GPU arithmetic and old absolute/zero-row failures remain held.', 'Changed cast device and old absolute/zero errors remain held; reverse add order unchanged.', 1), ("output / 'GPU-accum-screen.json'", "output / 'GPU-resident-return-screen.json'", 1), ('backend._accumulator_device = accumulator', 'backend._accumulator_device = "gpu"\n    backend._gradient_return_stage = accumulator', 1), ('complete_accumulators_staged_to_CPU_before_original_final_casts=True)', 'complete_accumulators_staged_to_CPU_before_original_final_casts=backend._gradient_return_stage == "cpu")', 1), ('final CPU casts retained. No qualification.', 'only control final CPU casts; candidate CUDA casts require numerical gates. No qualification.', 1)]
_source = ORIGINAL.read_text()
if hashlib.sha256(_source.encode()).hexdigest() != EXPECTED_SHA:
    raise ValueError("Frozen GPU-accum worker source changed")
_rendered = _source
for _before, _after, _count in SEAMS:
    if _rendered.count(_before) != _count:
        raise ValueError("Private worker seam count changed")
    _rendered = _rendered.replace(_before, _after, _count)
_inverse = _rendered
for _before, _after, _count in reversed(SEAMS):
    if _inverse.count(_after) != _count:
        raise ValueError("Private worker inverse seam count changed")
    _inverse = _inverse.replace(_after, _before, _count)
if _inverse != _source:
    raise ValueError("Complete private worker inverse failed")
_namespace = {"__name__": __name__, "__file__": str(ENTRY)}
exec(compile(_rendered, str(ENTRY) + ":private_GPU_resident_return", "exec"), _namespace)
globals().update({key: value for key, value in _namespace.items() if not key.startswith("__")})
