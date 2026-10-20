from copy import deepcopy
import pytest
from benchmarks.training_perf import large_sft_host_MLP_codec_probe as probe


def sample():
    def timing(value):return dict(total_seconds=[value]*5,down_read_seconds=[value/4]*5)
    rows=[]
    for layer in probe.LAYERS:
        rows.append(dict(layer=layer,words_exact=True,raw=timing(.01),packed=timing(.007),tail_rows=list(probe.TAILS),
            tails=[dict(rows=size,words_exact=True,raw=timing(.004),packed=timing(.003)) for size in probe.TAILS]))
    plan=dict(minimum_speedup=1.05,maximum_single_case_cost_ratio=1.05,maximum_down_read_cost_ratio=1.05,remaining_seconds_to50=1.8989299986663326)
    return rows,plan,dict(all65536_BF16_bit_patterns=True,zero=True)


def test_raw_fallback_always_fits_original_slot_and_does_not_expand_it():
    assert probe.storage_mode(128,127)=='encoded'
    assert probe.storage_mode(128,128)==probe.storage_mode(128,129)=='raw'
    for values in ((0,1),(128,0),(128.,100),(True,1)):
        with pytest.raises(AssertionError):probe.storage_mode(*values)


def test_summary_conserves_packet_count_and_never_credits_positive_tail_gain():
    rows,plan,edges=sample();result=probe.summarize(rows,plan,edges)
    assert result['passed'] and result['conditional_full_packet_gain_seconds']==pytest.approx(2.79)
    assert result['negative_tail_penalty_seconds']==result['positive_tail_timing_credit']==0
    assert not result['model_loop_gain_proven'] and not result['conditional_gain_is_hardware_bound'] and not result['model_lifetimes_qualified']
    rows[0]['tails'][0]['packed']['total_seconds']=[.005]*5
    result=probe.summarize(rows,plan,edges)
    assert result['negative_tail_penalty_seconds']==pytest.approx(-.001)
    assert result['conditional_gain_after_tail_penalties']==pytest.approx(2.789)


def test_exactness_and_each_independent_cost_gate_can_reject():
    for change in ('words','edge','speed','worst','down','gap'):
        rows,plan,edges=sample()
        if change=='words':rows[0]['tails'][0]['words_exact']=False
        if change=='edge':edges['all65536_BF16_bit_patterns']=False
        if change=='speed':plan['minimum_speedup']=1.5
        if change=='worst':rows[0]['packed']['total_seconds']=[.011]*5
        if change=='down':rows[0]['tails'][0]['packed']['down_read_seconds']=[.0011]*5
        if change=='gap':plan['remaining_seconds_to50']=2.8
        assert not probe.summarize(rows,plan,edges)['passed'],change


def test_summary_rejects_missing_shapes_edges_and_invalid_timing_samples():
    for change in ('layer','tail','edges','samples','nonfinite'):
        rows,plan,edges=sample()
        if change=='layer':rows.pop()
        if change=='tail':rows[0]['tails'].pop()
        if change=='edges':edges.clear()
        if change=='samples':rows[0]['raw']['total_seconds'].pop()
        if change=='nonfinite':rows[0]['raw']['total_seconds'][0]=float('nan')
        with pytest.raises(AssertionError):probe.summarize(rows,plan,edges)


def test_admission_pins_actual_closed_capture_and_original_no_update_bounds(monkeypatch):
    root=probe.base.ROOT
    cases=[dict(layer=layer,document=0,start=0,end=1024,reset_warmup_only=True,original_raw_host_cache=True,
        actual_compute=dict(phase='F',repetition=0),frozen_weights_exported=False,
        fields={name:dict(shape=[1,1024,width],dtype='torch.bfloat16') for name,width in probe.FIELDS},
        path=str(root/f'captured-{layer}'),sha256='closed') for layer in probe.LAYERS]
    capture=dict(passed=True,all5_actual_GPU2_raw_host_MLP_records_retained=True,capture_excluded_from_performance_promotion=True,
        all_original_per_update_finite_Adam_SHA_change_replica_and_gradient_file_checks_retained=True,host_MLP_inputs=cases)
    failure=dict(MFU_qualified=False,partial_training=dict(additional_average_saving_needed_seconds=1.9))
    monkeypatch.setattr(probe.base,'sha',lambda path:'closed')
    monkeypatch.setattr(probe.base,'read',lambda path:capture if path=='capture' else failure)
    plan=dict(physical_gpu=2,worker_seconds=120,GPU_cap_bytes=8*2**30,host_bound_GiB=8,updates=0,tail_prefix_rows=list(probe.TAILS),
        minimum_speedup=1.05,maximum_single_case_cost_ratio=1.05,maximum_down_read_cost_ratio=1.05,
        source_sha256={row['path']:'closed' for row in cases},capture_readout=dict(path='capture',sha256='closed'),
        failed_sustained=dict(path='failure',sha256='closed'),remaining_seconds_to50=1.9)
    assert probe.validate_plan(plan)==cases
    for key,value in [('physical_gpu',6),('worker_seconds',121),('GPU_cap_bytes',9*2**30),('host_bound_GiB',9),('updates',1),('remaining_seconds_to50',.1)]:
        with pytest.raises(AssertionError):probe.validate_plan({**plan,key:value})
    changed=deepcopy(cases);changed[0]['fields']['down']['shape'][1]=1023
    with pytest.raises(AssertionError):probe.validate_cases(changed)
    changed=deepcopy(cases);changed[0]['path']='/alex/outside-source-pins'
    with pytest.raises(AssertionError):probe.validate_cases(changed)
