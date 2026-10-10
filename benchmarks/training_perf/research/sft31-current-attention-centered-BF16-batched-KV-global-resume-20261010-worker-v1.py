"""Default-off exact global batched-KV successor of a frozen manual runner."""
from pathlib import Path as _SourcePath
import hashlib as _source_hashlib

_SOURCE = _SourcePath(__file__).resolve().parent / "sft31-current-attention-centered-BF16-global-resume-20261010-worker-v1.py"
_SOURCE_SHA = "156bb17a9eb4cb53af219d71586cc254e07e2bc28c71c75f758e0a4ab0d2a53a"
_SOURCE_SEAMS = [('PREFIX = "sft31-current-attention-centered-BF16-global-resume-20261010-"', 'PREFIX = "sft31-current-attention-centered-BF16-batched-KV-global-resume-20261010-"'), ('CANDIDATE = HERE / (PREFIX + "candidate-v1.py")', 'CANDIDATE = HERE / "sft31-current-attention-centered-BF16-batched-KV-resume-20261010-candidate-v1.py"'), ('EXPECTED_LEDGER = dict(forward_mm=48, backward_mm=576, FP32_output_mm=624,\n    BF16_input_mm=624, analytic_one_key_rows=64, KV_group_adds=224, outer_KV_adds=32)', 'EXPECTED_LEDGER = dict(forward_mm=48, backward_mm=64, FP32_output_mm=112,\n    BF16_input_mm=112, analytic_one_key_rows=64, KV_group_adds=224, outer_KV_adds=32,\n    forward_bmm=0, backward_bmm=64, FP32_output_bmm=64, BF16_input_bmm=64)'), ('.create(_runtime_torch, enabled=True)', '.create(_runtime_torch, scope="global", enabled=True)'), ('624 BF16 mm/FP32 outputs and restoration', '112 BF16 mm and64 BF16 bmm/FP32 outputs and restoration'), ('Actual manual BF16 inputs/FP32 outputs and 624 mm for two operations', 'Actual manual BF16 inputs/FP32 outputs and112 mm plus64 bmm for two operations'), ('require(sha(CANDIDATE) == "66c6a508fc2287390a1063c6da097b294feb8003294fafa560c73b7d90639dfa"', 'require(sha(CANDIDATE) == "4b5ba94380cba1dbff79c668dfc920b293fde56bc652c150bc6116e1acbac921"'), ('ACTUAL_GLOBAL_CENTERED_BF16_MANUAL_OPERATION_SCREEN_COMPLETE_ALL_QUALIFICATION_HELD', 'ACTUAL_GLOBAL_CENTERED_BF16_BATCHED_KV_MANUAL_OPERATION_SCREEN_COMPLETE_ALL_QUALIFICATION_HELD'), ("implementation='manual_centered_BF16_mm'", "implementation='manual_centered_BF16_batched_KV_bmm'"), ("output / 'centered-BF16-manual-screen.json'", "output / 'centered-BF16-batched-KV-manual-screen.json'")]
_payload = _SOURCE.read_bytes()
if _source_hashlib.sha256(_payload).hexdigest() != _SOURCE_SHA:
    raise ValueError("Frozen global manual-runner ancestor")
_rendered = _payload.decode()
for _before, _after in _SOURCE_SEAMS:
    if _rendered.count(_before) != 1:
        raise ValueError("One exact global batched-KV runner seam")
    _rendered = _rendered.replace(_before, _after)
_inverse = _rendered
for _before, _after in reversed(_SOURCE_SEAMS):
    if _inverse.count(_after) != 1:
        raise ValueError("One exact global batched-KV runner inverse")
    _inverse = _inverse.replace(_after, _before)
if _inverse != _payload.decode():
    raise ValueError("Whole global batched-KV runner inverse")
# Execute in this actual module namespace: Scope/factories/callbacks share globals.
exec(compile(_rendered, str(_SourcePath(__file__)) + ":owned_batched_KV_runner", "exec"), globals())
