import pytest
from benchmarks.training_perf.restart_20261019_retained import large_sft50_cache33_quality_source as source


def test_all_four_retained_workflows_only_change_declared_producer_and_output_paths():
    for name in source.PINS:
        changed=source.retarget(name);compile(changed,name,'exec');inverse=changed
        for before,after in reversed(source.SEAMS[name]):inverse=inverse.replace(after,before)
        assert inverse==(source.HERE/name).read_text()
        assert source.NATIVE[1] in changed and source.NATIVE[0] not in changed
    for name in ('large_sft50_prepare_native_long_seed7_v1.py','large_sft50_prepare_long_eval_seed7_v1.py'):
        text=source.retarget(name);assert source.CANDIDATE[1] in text and source.PROOF[1] in text
        assert '*quality_sources()' in text
        constraint="proof['updates'] in (12,13)" if 'prepare_native' in name else 'updates in (12,13)'
        assert constraint in text


def test_mutated_legacy_source_is_rejected_before_any_workflow_executes(monkeypatch):
    name=next(iter(source.PINS));monkeypatch.setitem(source.PINS,name,'0'*64)
    with pytest.raises(AssertionError,match='source changed'):source.retarget(name)


def test_native_runtime_and_quality_budgets_remain_original():
    native=source.retarget('large_sft50_prepare_native_long_seed7_v1.py')
    score=source.retarget('large_sft50_prepare_long_eval_seed7_v1.py')
    assert 'worker_seconds=3300,controller_seconds=3360' in native and 'host_GiB=64' in native
    assert 'worker_seconds=600,controller_seconds=630,queue_seconds=660' in score
    assert "updates=0" in score and "reader.quality.POLICY" in score
