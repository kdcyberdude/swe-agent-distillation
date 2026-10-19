import hashlib

import pytest

from benchmarks.training_perf import large_sft_partitioned_global_probe as module


def test_proof_admission_keeps_original_policy_and_fails_closed_on_source_or_update(tmp_path):
    source=tmp_path/'source.py';source.write_text('source')
    plan=dict(mode='operation_only',updates=0,layer=59,physical_gpu=2,worker_seconds=240,
        GPU_cap_bytes=12*2**30,host_cap_bytes=12*2**30,
        original_FP64_policy=module.capture.PREDECLARED_POLICY,
        additional_FP64_KV_groups=[3],zero_incoming=True,
        source_sha256={str(source):hashlib.sha256(source.read_bytes()).hexdigest()})
    assert module.validate_plan(plan) is plan
    with pytest.raises(ValueError,match='Fixed bounded'):module.validate_plan({**plan,'updates':1})
    with pytest.raises(ValueError,match='Fixed bounded'):module.validate_plan({**plan,'original_FP64_policy':{}})
    source.write_text('changed')
    with pytest.raises(ValueError,match='Pinned source'):module.validate_plan(plan)
