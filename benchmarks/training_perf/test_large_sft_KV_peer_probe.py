import hashlib
import json

import pytest

from benchmarks.training_perf import large_sft_KV_peer_probe as module


def test_peer_proof_admission_requires_pair_tail_policy_and_closed_partition(tmp_path):
    receipt=tmp_path/'admission.json';receipt.write_text(json.dumps(dict(same_card_partition_admitted=True)))
    digest=hashlib.sha256(receipt.read_bytes()).hexdigest()
    plan=dict(mode='peer_operation_only',updates=0,physical_pair=[4,0],lengths=module.LENGTHS,
        worker_seconds=480,GPU_cap_bytes=12*2**30,host_cap_bytes=24*2**30,
        original_FP64_policy=module.capture.PREDECLARED_POLICY,additional_FP64_KV_groups=[3],warm_timing_repeats=2,
        source_sha256={str(receipt):digest},same_card_admission=dict(path=str(receipt),sha256=digest))
    assert module.validate_plan(plan) is plan
    for changed in [dict(physical_pair=[4,5]),dict(lengths=[32212]),dict(updates=1),dict(original_FP64_policy={})]:
        with pytest.raises(ValueError,match='Bounded actual4/0'):module.validate_plan({**plan,**changed})
    receipt.write_text(json.dumps(dict(same_card_partition_admitted=False)))
    digest=hashlib.sha256(receipt.read_bytes()).hexdigest()
    plan.update(source_sha256={str(receipt):digest},same_card_admission=dict(path=str(receipt),sha256=digest))
    with pytest.raises(ValueError,match='Closed same-card'):module.validate_plan(plan)
