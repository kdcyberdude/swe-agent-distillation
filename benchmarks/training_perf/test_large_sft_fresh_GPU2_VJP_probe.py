from copy import deepcopy
import inspect

import pytest

from benchmarks.training_perf import large_sft_fresh_GPU2_VJP_probe as probe
from benchmarks.training_perf import test_large_sft_fresh_VJP_probe as fixtures


def test_only_case_identity_device_and_single_tile_change_in_original_oracle():
    for name,changes in probe.SEAMS.items():
        actual=probe.source(getattr(probe.parent,name),changes)
        for before,after in reversed(changes):actual=actual.replace(after,before,1)
        assert actual==inspect.getsource(getattr(probe.parent,name))
    assert probe.TILES==((64,128,32),) and probe.POLICY is probe.parent.POLICY
    assert probe.run.__globals__['metrics'] is probe.parent.metrics
    assert probe.run.__globals__['parent'].timed is probe.parent.parent.timed
    assert probe.run.__globals__['validate_plan'] is probe.validate_plan
    assert probe.closed_operation.__globals__['summarize'] is probe.summarize


def test_nineteen_actual_gpu2_cases_keep_original_shape_layout_and_model_state_gates(monkeypatch):
    monkeypatch.setattr(fixtures,'probe',probe)
    rows=fixtures.cases();assert len(rows)==19 and probe.validate_cases(rows) is rows
    for kind in ('GPU4_stem','measured_incoming','transposed_layout','missing'):
        bad=deepcopy(rows)
        if kind=='GPU4_stem':bad[0]['descriptor']['stem']='model.language_model.layers.47.mlp.gate_proj'
        if kind=='measured_incoming':bad[0]['actual_compute']['repetition']=1
        if kind=='transposed_layout':bad[0]['source_stride']=[1,1024]
        if kind=='missing':bad.pop()
        with pytest.raises(AssertionError):probe.validate_cases(bad)


def test_original_fp64_zero_case_regression_and_tail_penalties_remain_mandatory(monkeypatch):
    monkeypatch.setattr(fixtures,'probe',probe)
    plan=dict(minimum_speedup=1.05,maximum_single_case_cost_ratio=1.05,remaining_seconds_to50=.87)
    rows=fixtures.rows();assert probe.summarize(rows,plan)['passed']
    for kind in ('native','candidate','tail','zero','slow_case','tail_cost'):
        bad=deepcopy(rows)
        if kind=='native':bad[0]['native_FP64']['finite']=False
        if kind=='candidate':bad[0]['candidates'][0]['FP64']['relative_L2']=.0051
        if kind=='tail':bad[0]['candidates'][0]['tail_checks'][-1]['FP64']['significant_outlier_count']=1
        if kind=='zero':bad[0]['candidates'][0]['zero_pass']=False
        if kind=='slow_case':bad[0]['candidates'][0]['timing']=dict(seconds=[.0022]*5,median_seconds=.0022)
        if kind=='tail_cost':
            for row in bad:
                for tail in row['candidates'][0]['tail_checks']:tail['timing']=dict(seconds=[.1]*5,median_seconds=.1)
        assert not probe.summarize(bad,plan)['passed']
