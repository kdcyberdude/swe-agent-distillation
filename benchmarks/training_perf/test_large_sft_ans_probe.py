import pytest

from benchmarks.training_perf.large_sft_ans_probe import validate


def test_screen_rejects_unbounded_resources_and_changed_inputs():
    plan = dict(physical_gpus=[3, 0], GPU_UUIDs=['uuid']*6,
        worker_seconds=180, host_bound_GiB=12, GPU_bound_GiB=6,
        repetitions=5, updates=0, nvcomp_version='6.0.0.12',
        cases=[dict(rows=n, gate_up={}, down={}) for n in (1024, 1024, 468)])
    assert validate(plan) is plan
    for change in (dict(physical_gpus=[3, 6]), dict(worker_seconds=181),
                   dict(host_bound_GiB=13), dict(GPU_bound_GiB=7), dict(updates=1),
                   dict(repetitions=500), dict(nvcomp_version='latest'),
                   dict(cases=[dict(rows=1024, gate_up={}, down={})]*3)):
        with pytest.raises(AssertionError):
            validate({**plan, **change})
