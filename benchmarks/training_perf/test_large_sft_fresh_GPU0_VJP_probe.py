from copy import deepcopy
import inspect
import pytest
from benchmarks.training_perf import large_sft_fresh_GPU0_VJP_probe as probe
from benchmarks.training_perf import test_large_sft_fresh_VJP_probe as fixtures


def test_same_complete_oracle_and_cost_source_with_explicit_cross_card_operand_scope():
    for name,changes in probe.SEAMS.items():
        actual=probe.gpu2.source(getattr(probe.parent,name),changes)
        for before,after in reversed(changes):actual=actual.replace(after,before,1)
        assert actual==inspect.getsource(getattr(probe.parent,name))
    assert probe.TILES==probe.parent.TILES and len(probe.TILES)==3
    assert probe.POLICY is probe.parent.POLICY and probe.TAILS is probe.parent.TAILS
    assert probe.run.__globals__['validate_plan'] is probe.validate_plan
    assert probe.run.__globals__['metrics'] is probe.parent.metrics
    assert 'UUIDS[0]' in probe.gpu2.source(probe.parent.run,probe.SEAMS['run'])
    assert "report['rank']==2" in probe.gpu2.source(probe.parent.validate_plan,probe.SEAMS['validate_plan'])


def test_original_nineteen_inputs_cannot_be_relabelled_as_target_gpu0_capture(monkeypatch):
    monkeypatch.setattr(fixtures,'probe',probe);rows=fixtures.cases()
    assert len(rows)==19 and probe.validate_cases(rows) is rows
    rows[0]['actual_compute']['repetition']=1
    with pytest.raises(AssertionError):probe.validate_cases(rows)
    monkeypatch.setattr(probe,'closed_operation',lambda _:dict(passed=True))
    result=probe.closed('unused')
    assert result['physical_gpu']==0 and result['operand_capture_physical_gpu']==2
    assert not result['operands_are_actual_target_GPU0_inputs'] and not result['all_target_layer_inputs_qualified']


def test_each_tile_must_pass_original_accuracy_outlier_and_tail_penalties(monkeypatch):
    monkeypatch.setattr(fixtures,'probe',probe);rows=fixtures.rows()
    plan=dict(minimum_speedup=1.05,maximum_single_case_cost_ratio=1.05,remaining_seconds_to50=.43)
    assert probe.summarize(rows,plan)['passed']
    for row in rows:
        for item in row['candidates']:item['tail_checks'][-1]['FP64']['significant_outlier_count']=1
    assert not probe.summarize(rows,plan)['passed']
    rows=fixtures.rows()
    for row in rows:
        for item in row['candidates']:
            for tail in item['tail_checks']:tail['timing']=dict(seconds=[.1]*5,median_seconds=.1)
    result=probe.summarize(rows,plan)
    assert not result['passed'] and result['tail_timing_credit']==0 and not result['model_loop_gain_proven']
