import pytest

from benchmarks.training_perf import large_sft_ans_planes_probe as probe


def test_planes_are_timed_and_retained_until_their_consumers_complete():
    source = probe.source()
    encode = source[source.index('                def encode():'):source.index('                compact, timing_encode')]
    decode = source[source.index('                def decode():'):source.index('                decoded, timing_decode')]
    assert encode.index('_planes.pack') < encode.index('codec.encode')
    assert 'temporaries=(encoded, buffers, views, plane_parts, arrays, source)' in encode
    assert '_planes.unpack' in decode and 'temporaries=(decoded, buffers)' in decode
    assert "assert torch.equal(actual, words)" in source
    assert "torch.equal(actual, expected.view(torch.int16))" in source
    plan = dict(physical_gpus=[3,0], GPU_UUIDs=['uuid']*6, worker_seconds=180,
        host_bound_GiB=12, GPU_bound_GiB=6, repetitions=5, updates=0,
        nvcomp_version='6.0.0.12', cases=[dict(rows=n, gate_up={}, down={}) for n in (1024,1024,468)],
        ANS_chunk_bytes=262144, ANS_execution_policy='LATENCY', ANS_data_type='|u1',
        ANS_transform='sign_mantissa_exponent_planes')
    assert probe.validate(plan) is plan
    for changed in (dict(ANS_chunk_bytes=1048576), dict(ANS_transform='unknown'), dict(ANS_data_type='<f2')):
        with pytest.raises(AssertionError):
            probe.validate({**plan, **changed})
