from copy import deepcopy
import inspect
import pytest
from benchmarks.training_perf import large_sft_fresh_GPU4_down_probe as probe
from benchmarks.training_perf import test_large_sft_fresh_VJP_probe as fixtures


def test_same_native_candidate_oracle_timing_and_resources_for_new_down_geometry():
    for name,changes in probe.SEAMS.items():
        actual=probe.seams.source(getattr(probe.parent,name),changes)
        for before,after in reversed(changes):actual=actual.replace(after,before,1)
        assert actual==inspect.getsource(getattr(probe.parent,name))
    assert probe.run.__code__ is probe.parent.run.__code__
    assert probe.run.__globals__['validate_plan'] is probe.validate_plan
    assert probe.run.__globals__['summarize'] is probe.summarize
    assert probe.run.__globals__['metrics'] is probe.parent.metrics
    assert probe.TILES is probe.parent.TILES and probe.POLICY is probe.parent.POLICY


def test_gate_up_geometry_or_wrong_incoming_cannot_admit_down_vjp():
    rows=[dict(descriptor=dict(stem=stem,shape=[5376,21504]),shape=[1024,5376],source_stride=[5376,1],
        represented_dtype='BF16',finite=True,nonzero=True,frozen_weights_exported=False,
        actual_compute=dict(repetition=0,phase='B',document=0,start=30720,end=31744)) for stem in sorted(probe.expected_stems())]
    assert probe.validate_cases(rows) is rows
    for kind in ('shape','layout','measured','missing'):
        bad=deepcopy(rows)
        if kind=='shape':bad[0]['descriptor']['shape']=[21504,5376]
        if kind=='layout':bad[0]['source_stride']=[1,1024]
        if kind=='measured':bad[0]['actual_compute']['repetition']=1
        if kind=='missing':bad.pop()
        with pytest.raises(AssertionError):probe.validate_cases(bad)


def test_all_seven_cases_and_tail_prefixes_keep_original_zero_and_outlier_limits(monkeypatch):
    monkeypatch.setattr(fixtures,'probe',probe);rows=fixtures.rows()
    plan=dict(minimum_speedup=1.05,maximum_single_case_cost_ratio=1.05,remaining_seconds_to50=.43)
    assert probe.summarize(rows,plan)['passed']
    for row in rows:
        for item in row['candidates']:item['tail_checks'][0]['FP64']['relative_L2']=.0051
    result=probe.summarize(rows,plan)
    assert not result['passed'] and not result['model_loop_gain_proven'] and result['tail_timing_credit']==0
