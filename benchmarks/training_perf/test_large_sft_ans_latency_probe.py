import pytest

from benchmarks.training_perf import large_sft_ans_latency_probe as probe


def test_declared_ANS_configuration_keeps_all_word_and_real_packet_checks():
    source = probe.source()
    assert source.count('execution_policy=nvcomp.ExecutionPolicy.LATENCY') == 2
    assert "assert torch.equal(actual, words)" in source
    assert "torch.equal(actual, expected.view(torch.int16))" in source
    assert "logical_bytes(torch, buffer)" in source
    assert "measure(encode, device)" in source and "measure(decode, device)" in source
    plan = dict(physical_gpus=[3,0], GPU_UUIDs=['uuid']*6, worker_seconds=180,
        host_bound_GiB=12, GPU_bound_GiB=6, repetitions=5, updates=0,
        nvcomp_version='6.0.0.12', cases=[dict(rows=n, gate_up={}, down={}) for n in (1024,1024,468)],
        ANS_chunk_bytes=1048576, ANS_execution_policy='LATENCY')
    assert probe.validate(plan) is plan
    for changed in (dict(ANS_chunk_bytes=2**30), dict(ANS_execution_policy='unknown')):
        with pytest.raises(AssertionError):
            probe.validate({**plan, **changed})
