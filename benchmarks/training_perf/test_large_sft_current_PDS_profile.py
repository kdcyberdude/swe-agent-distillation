import pytest

from benchmarks.training_perf import large_sft_current_PDS_profile as profile


def test_fixed_profile_targets_and_caps_checked_before_external_process(monkeypatch):
    plan=dict(physical_gpu=3,worker_seconds=120,GPU_GiB=12,host_GiB=24,
        worker_script=str(profile.ART/'research_sources/large_sft50_profile_current_PDS_v1.py'),
        profiler=dict(path='/home/kd/.local/opt/nvidia/nsight-compute/2026.3.1/ncu',sha256='expected'),source_sha256={'/local/source':'expected'})
    checked=[];monkeypatch.setattr(profile,'sha',lambda path:checked.append(path) or 'expected')
    profile.validate(plan);assert checked==['/local/source','/home/kd/.local/opt/nvidia/nsight-compute/2026.3.1/ncu']
    for key,value in [('physical_gpu',6),('GPU_GiB',16),('worker_script','/tmp/arbitrary.py'),
            ('profiler',dict(path='/tmp/arbitrary',sha256='expected'))]:
        with pytest.raises(AssertionError):profile.validate({**plan,key:value})
    assert checked==['/local/source','/home/kd/.local/opt/nvidia/nsight-compute/2026.3.1/ncu']
