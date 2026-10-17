import hashlib

import pytest

from benchmarks.training_perf import large_sft_shared_token_slots_probe as module


def test_copy_canary_rejects_changed_source_geometry_updates_and_memory(tmp_path):
    source=tmp_path/'source.py';source.write_text('source')
    plan=dict(mode='copy_only',updates=0,physical_gpu=2,physical_slots=2,documents=6,
        worker_seconds=240,GPU_cap_bytes=12*2**30,host_cap_bytes=12*2**30,
        host_width=59136,tokens_per_slot=1024,tail_tokens=468,root_width=5376,
        source_sha256={str(source):hashlib.sha256(source.read_bytes()).hexdigest()})
    assert module.validate_plan(plan) is plan
    for key,value in [('updates',1),('host_width',10752),('GPU_cap_bytes',13*2**30),('physical_gpu',6)]:
        with pytest.raises(AssertionError):module.validate_plan({**plan,key:value})
    source.write_text('changed')
    with pytest.raises(AssertionError):module.validate_plan(plan)
