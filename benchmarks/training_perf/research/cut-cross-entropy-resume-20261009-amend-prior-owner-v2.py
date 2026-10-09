"""Append earned existing FULL60 owner evidence; preserve the original audit."""
import hashlib
import json
import os
from pathlib import Path
import resource
import time

HERE = Path(__file__).parent
PREFIX = "cut-cross-entropy-resume-20261009-"
started = time.monotonic()
assert os.sched_getaffinity(0) == {46} and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
assert resource.getrlimit(resource.RLIMIT_AS)[0] <= 128*2**20


def read(name):
    path = HERE/name
    data = path.read_bytes()
    assert len(data) <= 2**20
    return json.loads(data), {"path": str(path), "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}


result, prior = read(PREFIX+"applicability-decision-v1.json")
phase, phase_pin = read("sft31-packed-full-owner-short-v1-phase-decision.json")
full, full_pin = read("sft31-packed-layer-owner-full-v1-actual-readout.json")
assert full["status"] == "FULL60_STORAGE_LIFETIME_SHORT_SCREEN_EXECUTED"
assert phase["status"] == "SHORT_SCREEN_NOT_SELECTED_FOR_SPEED_PROMOTION"
assert phase["observed"]["warmup_represented_weight_checks"] == 2460
assert phase["observed"]["measured_weight_collectives_per_rank"] == 60
before = result["unused_dense_forward_followup"]["prior_evidence"]
after = ("Backward-only gate and two-layer owner trials exist. A subsequent FULL60 compressed-owner short pair also ran: "
    "2460 represented-weight checks,360 measured gathers and zero measured full-weight D2H checks; "
    "41.001->42.007s loop (2.45% slower),8.71% less board energy,1.40-1.51GB higher allocated peaks. "
    "It retains dense local shards and adds compressed storage; gradient diagnostics differ and quality remains unmeasured. "
    "Later one-ahead two-layer gain0.41-1.49% did not earn a full-model repeat. This prior route is not LoRA-only residency "
    "or GPU-derived effective BF16 weights from original INT4/scales. Avoid repeating that existing owner integration.")
result["unused_dense_forward_followup"]["prior_evidence"] = after
result["unused_dense_forward_followup"]["FULL60_earned_observation"] = phase["observed"]
result["amendment"] = {"reason": "Expanded scoped source archaeology found actual FULL60 trial beyond the original CPU draft/two-layer evidence",
    "prior_audit": prior, "prior_evidence": [phase_pin, full_pin], "only_replaced_field": "unused_dense_forward_followup.prior_evidence",
    "old_value": before, "inverse": "Replace the field with old_value and remove FULL60_earned_observation/amendment/v2 receipt to recover original decision structure; all CCE/objective/resource/numerical criteria unchanged"}
result["v2_CPU_receipt"] = {"cpu": 46, "math_threads": 1, "CUDA_VISIBLE_DEVICES": "", "AS_bytes": resource.getrlimit(resource.RLIMIT_AS)[0],
    "VmHWM_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024, "wall_seconds": time.monotonic()-started,
    "scope": "Small retained metadata only; no framework/GPU/model/tensor/trace payload or queue action"}
path = HERE/(PREFIX+"applicability-decision-v2.json")
with path.open("x") as stream:
    json.dump(result, stream, indent=2)
    stream.write("\n")
print(json.dumps({"path": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "CPU": result["v2_CPU_receipt"]}))
