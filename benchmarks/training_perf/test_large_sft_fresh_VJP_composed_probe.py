from copy import deepcopy
import pytest
from benchmarks.training_perf import large_sft_fresh_VJP_composed_probe as probe


def cases():
    rows=[]
    for stem in sorted(probe.parent.expected_stems()|probe.down.expected_stems()):
        shape=[5376,21504] if '.down_proj' in stem else [16384 if '.self_attn.' in stem else 21504,5376]
        rows.append(dict(descriptor=dict(stem=stem,shape=shape),shape=[1024,shape[0]],source_stride=[shape[0],1],
            represented_dtype='BF16',finite=True,nonzero=True,frozen_weights_exported=False,
            actual_compute=dict(repetition=0,phase='B',document=0,start=30720,end=31744)))
    return rows


def measured(seconds):
    metric=dict(finite=True,relative_L2=.001,max_representation_excess_over_RMS=.001,significant_outlier_count=0)
    timing=lambda value:dict(seconds=[value]*5,median_seconds=value)
    return dict(complete=True,FP64=metric,zero_pass=True,timing=timing(seconds),
        tail_checks=[dict(rows=size,FP64=dict(metric),zero_pass=True,timing=timing(.001)) for size in probe.TAILS])


def rows():
    values=[]
    for capture in cases():
        shape=probe.geometry(capture);candidates=[]
        for config in probe.launches.CONFIGS:
            seconds=.0012
            if config=='original64_s3':seconds=.0009 if shape=='5376x21504' else .001
            if config=='64x128_s4':seconds=.0008 if shape=='21504x5376' else .001
            candidates.append(dict(config=config,**measured(seconds)))
        values.append(dict(capture=capture,geometry=shape,control_name=probe.control_name(capture),
            native_Torch=measured(.002),control=measured(.001),candidates=candidates))
    return values


PLAN=dict(minimum_speedup=1.05,maximum_single_case_cost_ratio=1.05,remaining_seconds_to50=.4244)


def test_exact_23_actual_case_domains_and_current_dispatch_are_required():
    original=cases();assert probe.validate_cases(original) is original
    for kind in ('missing','shape','measured'):
        bad=deepcopy(original)
        if kind=='missing':bad.pop()
        if kind=='shape':bad[0]['descriptor']['shape']=[21504,5376]
        if kind=='measured':bad[0]['actual_compute']['repetition']=1
        with pytest.raises(AssertionError):probe.validate_cases(bad)
    bad=rows();bad[0]['control_name']='torch' if bad[0]['control_name']!='torch' else 'original64_s3'
    with pytest.raises(AssertionError):probe.summarize(bad,PLAN)


def test_composed_gain_is_marginal_to_current_dispatcher_not_old_torch_cost():
    original=rows();result=probe.summarize(original,PLAN)
    assert result['passed'] and result['fixed_dispatch_by_geometry']=={
        '21504x5376':'64x128_s4','16384x5376':'current','5376x21504':'original64_s3'}
    assert result['conditional_marginal_gain_after_tail_penalties']==pytest.approx(.651)
    for row in original:row['native_Torch']['timing']=dict(seconds=[100.]*5,median_seconds=100.)
    assert probe.summarize(original,PLAN)['conditional_marginal_gain_after_tail_penalties']==result['conditional_marginal_gain_after_tail_penalties']
    assert result['tail_timing_credit']==0 and not result['model_loop_gain_proven'] and not result['conditional_timing_sum_is_hardware_bound']


@pytest.mark.parametrize('kind',('native','control','candidate_tail','candidate_zero','case_regression'))
def test_original_arithmetic_zero_and_individual_regression_limits_remain_mandatory(kind):
    bad=rows();row=next(row for row in bad if row['geometry']=='21504x5376')
    candidate=next(item for item in row['candidates'] if item['config']=='64x128_s4')
    if kind=='native':row['native_Torch']['FP64']['relative_L2']=.0051
    if kind=='control':row['control']['FP64']['significant_outlier_count']=1
    if kind=='candidate_tail':candidate['tail_checks'][-1]['FP64']['significant_outlier_count']=1
    if kind=='candidate_zero':candidate['zero_pass']=False
    if kind=='case_regression':candidate['timing']=dict(seconds=[.001051]*5,median_seconds=.001051)
    assert not probe.summarize(bad,PLAN)['passed']


def test_positive_tail_gains_add_no_credit_and_regressions_can_block_composition():
    original=rows();expected=probe.summarize(original,PLAN)['conditional_marginal_gain_after_tail_penalties']
    for row in original:
        for item in row['candidates']:
            for tail in item['tail_checks']:tail['timing']=dict(seconds=[.00001]*5,median_seconds=.00001)
    assert probe.summarize(original,PLAN)['conditional_marginal_gain_after_tail_penalties']==expected
    for row in original:
        if row['geometry']=='21504x5376':
            for item in row['candidates']:
                if item['config']=='64x128_s4':
                    for tail in item['tail_checks']:tail['timing']=dict(seconds=[.01]*5,median_seconds=.01)
    assert not probe.summarize(original,PLAN)['passed']
