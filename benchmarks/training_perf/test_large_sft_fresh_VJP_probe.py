from copy import deepcopy
import json

import pytest

from benchmarks.training_perf import large_sft_fresh_VJP_probe as probe


def cases():
    rows=[]
    for stem in sorted(probe.expected_stems()):
        n=16384 if '.self_attn.' in stem else 21504
        rows.append(dict(descriptor=dict(stem=stem,shape=[n,5376]),shape=[1024,n],source_stride=[n,1],
            represented_dtype='BF16',finite=True,nonzero=True,frozen_weights_exported=False,
            actual_compute=dict(repetition=0,phase='B',document=0,start=30720,end=31744)))
    return rows


def rows():
    metric=dict(finite=True,relative_L2=.001,max_representation_excess_over_RMS=.001,significant_outlier_count=0)
    timing=lambda value:dict(seconds=[value]*5,median_seconds=value)
    tail=lambda:[dict(rows=size,FP64=dict(metric),zero_pass=True,timing=timing(.001)) for size in probe.TAILS]
    return [dict(stem=case['descriptor']['stem'],native_FP64=dict(metric),native_zero_pass=True,native_tail_checks=tail(),
        native_timing=timing(.002),candidates=[dict(tile=list(tile),FP64=dict(metric),zero_pass=True,
            tail_checks=tail(),timing=timing(.0015)) for tile in probe.TILES]) for case in cases()]


def test_actual_case_contract_rejects_wrong_layer_shape_layout_or_model_state():
    original=cases();assert probe.validate_cases(original) is original
    for kind in ('stem','shape','stride','state'):
        bad=deepcopy(original)
        if kind=='stem':bad[0]['descriptor']['stem']='model.language_model.layers.0.mlp.up_proj'
        if kind=='shape':bad[0]['shape'][0]=512
        if kind=='stride':bad[0]['source_stride'][0]+=1
        if kind=='state':bad[0]['actual_compute']['repetition']=1
        with pytest.raises(AssertionError):probe.validate_cases(bad)


def test_original_full_coordinate_limits_and_zero_checks_gate_every_tile():
    plan=dict(minimum_speedup=1.05,maximum_single_case_cost_ratio=1.05,remaining_seconds_to50=.485)
    original=rows();result=probe.summarize(original,plan)
    assert result['passed'] and all(tile['shortlisted'] for tile in result['tiles'])
    assert not result['model_loop_gain_proven'] and result['tail_timing_credit']==0
    for kind in ('tail_outlier','full_L2','zero','native'):
        bad=deepcopy(original)
        for row in bad:
            for candidate in row['candidates']:
                if kind=='tail_outlier':candidate['tail_checks'][-1]['FP64']['significant_outlier_count']=1
                if kind=='full_L2':candidate['FP64']['relative_L2']=.0051
                if kind=='zero':candidate['zero_pass']=False
        if kind=='native':bad[0]['native_FP64']['finite']=False
        assert not probe.summarize(bad,plan)['passed']


def test_timing_cannot_qualify_missing_cases_compilation_or_a_single_case_regression():
    plan=dict(minimum_speedup=1.05,maximum_single_case_cost_ratio=1.05,remaining_seconds_to50=.485)
    bad=rows();bad.pop()
    with pytest.raises(AssertionError):probe.summarize(bad,plan)
    bad=rows();bad[0]['candidates'][0]['tile']=[8,8,8]
    with pytest.raises(AssertionError):probe.summarize(bad,plan)
    bad=rows()
    for candidate in bad[0]['candidates']:candidate['timing']=dict(seconds=[.0022]*5,median_seconds=.0022)
    result=probe.summarize(bad,plan)
    assert not result['passed'] and all(tile['worst_single_case_cost_ratio']>1.05 for tile in result['tiles'])
    with pytest.raises(AssertionError):probe.cost(dict(seconds=[.001]*5,median_seconds=.002))


def test_nonfinite_accuracy_failures_remain_serializable_and_cannot_pass():
    metric=dict(finite=False,relative_L2=float('nan'),max_representation_excess_over_RMS=float('inf'),significant_outlier_count=1)
    clean=probe.json_safe(metric);json.dumps(clean,allow_nan=False)
    assert clean['relative_L2']=='nan' and clean['max_representation_excess_over_RMS']=='inf'
    assert not probe.metric_passed(clean)


def test_tail_regressions_are_charged_and_tail_speedups_add_no_credit():
    plan=dict(minimum_speedup=1.05,maximum_single_case_cost_ratio=1.05,remaining_seconds_to50=.485)
    bad=rows()
    for row in bad:
        for candidate in row['candidates']:
            for tail in candidate['tail_checks']:tail['timing']=dict(seconds=[.02]*5,median_seconds=.02)
    result=probe.summarize(bad,plan)
    assert not result['passed'] and all(tile['conditional_serialized_full_packet_seconds_saved']>0 for tile in result['tiles'])
    fast=rows()
    for row in fast:
        for candidate in row['candidates']:
            for tail in candidate['tail_checks']:tail['timing']=dict(seconds=[.0001]*5,median_seconds=.0001)
    result=probe.summarize(fast,plan)
    assert all(tile['conditional_gain_after_tail_penalties']==tile['conditional_serialized_full_packet_seconds_saved'] for tile in result['tiles'])
