"""Default-off exact G original6 private CUDA-return binding."""
import hashlib
from pathlib import Path
ENTRY = Path(__file__).resolve()
ORIGINAL = ENTRY.parent / 'sft31-current-GPU-accum-original6-resume-20261010-entry-v1.py'
EXPECTED_SHA = 'd33e48f320abaa236362492ef2faab4091d9c390d96bb94a49cf1d211b8aef34'
SEAMS = [('PREFIX = "sft31-current-GPU-accum-original6-resume-20261010-"', 'PREFIX = "sft31-current-GPU-return-original6-resume-20261010-"', 1), ('STRICT_HELPER = HERE / (PREFIX + "installer-v1.py")', 'STRICT_HELPER = HERE / "sft31-current-GPU-resident-backward-resume-20261010-installer-v1.py"', 1), ('refs = [root["one_gate_prerequisite"], root["init_memory_prerequisite"], root["GPU_accum_update1_prerequisite"], root["GPU_accum_update1_tensor_integrity"]]', 'refs = [root["one_gate_prerequisite"], root["init_memory_prerequisite"], root["GPU_accum_update1_prerequisite"], root["GPU_accum_update1_tensor_integrity"], *root["GPU_return_architecture_prerequisites"].values()]', 1), ('    gpu_accum_architecture_gates(plan)\n', '    gpu_accum_architecture_gates(plan)\n    _gpu_return_architecture_gates(plan, pinned_record, require, sha)\n', 1), ('original final CPU casts, absolute accuracy, pilot and speed qualification held', 'CUDA final K/V BF16 casts; absolute accuracy, pilot and speed qualification held', 1), ('f"GPU-accum-original6-grouped-binding-rank', 'f"GPU-return-original6-grouped-binding-rank', 1), ('f"GPU-accum-original6-backward-rank', 'f"GPU-return-original6-backward-rank', 1), ('f"GPU-accum-original6-ready-rank', 'f"GPU-return-original6-ready-rank', 1)]
import importlib.util
_GATE_PATH = ENTRY.parent / 'sft31-current-GPU-return-original6-resume-20261010-gates-v1.py'
_gate_spec = importlib.util.spec_from_file_location("private_return_two_card_gates", _GATE_PATH)
_gate_module = importlib.util.module_from_spec(_gate_spec)
_gate_spec.loader.exec_module(_gate_module)
_extra_namespace = {"_gpu_return_architecture_gates": _gate_module.validate}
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
