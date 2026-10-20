import copy
import pytest
from benchmarks.training_perf import large_sft_fresh_long_job_comparison as reader


def endpoint(seed=7,mfu=50.2):
    start=1_000_000_000;stop=start+600_000_000_000;updates=12
    energy=dict(start_ns=start,end_ns=stop,boundary_brackets_complete=True)
    minutes=[dict(start_ns=start+i*60_000_000_000,end_ns=start+(i+1)*60_000_000_000,boundary_brackets_complete=True) for i in range(10)]
    counters=[dict(gpu=rank,integrity_passed=True,windows=[dict(full_window_counter_coverage=True) for _ in range(11)]) for rank in range(6)]
    work=dict(interval=dict(MFU_percent=mfu,useful_FLOPs=mfu/100*600*1124.1e12),
        windows=[dict(MFU_percent=mfu-.5) for _ in range(10)],hardware_dense_BF16_TFLOPs=1124.1,useful_FLOPs_per_update=29661715347275776,
        conservative_interval_above50=mfu>50)
    coverage=dict(measured_updates=updates,packet_bounds=2310*updates,native_operation_bounds=23046*updates,
        exact_natural_native_operation_coverage=True,extra_helper_or_replay_work_credited=False)
    performance=dict(passed=True,seed=seed,updates=updates,actual_GPU_execution_source_and_all_update_diagnostics_verified=True,
        all6_same600_DRAM_PCIe_energy_and_ten_windows_verified=True,
        measurement=dict(common600=dict(start_ns=start,end_ns=stop),operation_coverage=coverage,useful_work=work,energy600=energy,
            energy_minutes=minutes,counters=counters,conservative_measured_MFU_above50=mfu>50))
    paired=dict(passed=True,seed=seed,updates=updates,matched_seed_and_actual_longer_update_identity_verified=True,longer_heldout_endpoint_passed=True,
        paired_heldout=dict(policy=copy.deepcopy(reader.quality.POLICY),passed=True,repositories=23,target_tokens=2850,
            delta_nats_per_target=0.,upper_one_sided_95pct=.005))
    return performance,paired


def test_original_average_milestone_reports_all_minute_values_without_changing_the_criterion():
    report=reader.validate_endpoint(*endpoint(),7)
    assert report['conservative600_above50'] and report['all_ten_minutes_reported'] and not report['all_ten_minutes_above50']


def test_second_seed_quality_does_not_rewrite_a_lower_throughput_result():
    report=reader.validate_endpoint(*endpoint(11,49.9),11)
    assert report['conservative600_MFU_percent']==49.9 and not report['conservative600_above50']
    with pytest.raises(AssertionError,match='Canonical'):reader.validate_endpoint(*endpoint(7,49.9),7)


@pytest.mark.parametrize('defect',['quality_margin','counter_coverage','actual_steps','hardware_denominator'])
def test_joint_endpoint_fails_closed_on_mismatched_or_incomplete_evidence(defect):
    performance,paired=endpoint()
    if defect=='quality_margin':paired['paired_heldout']['upper_one_sided_95pct']=.0101
    elif defect=='counter_coverage':performance['measurement']['counters'][2]['windows'][5]['full_window_counter_coverage']=False
    elif defect=='actual_steps':paired['updates']=13
    else:performance['measurement']['useful_work']['hardware_dense_BF16_TFLOPs']=1000.
    with pytest.raises(AssertionError):reader.validate_endpoint(performance,paired,7)


def test_whole_job_comparison_includes_separate_candidate_scoring_and_conservative_energy():
    def cost(seconds,low,high):return dict(queue_execution_seconds=seconds,whole_job=dict(energy=dict(boundary_brackets_complete=True,joules_lower=low,joules_upper=high)))
    result=reader.compare_costs([cost(800,1000,1100),cost(60,100,110)],cost(3000,4000,4100))
    assert result['candidate_execution_seconds']==860 and result['candidate_joules_upper']==1210
    assert result['speedup']==3000/860 and result['energy_saving_fraction_lower']==1-1210/4000
    assert result['whole_job_execution_faster'] and result['whole_job_energy_upper_below_native_lower']
    with pytest.raises(AssertionError):reader.compare_costs([cost(800,1000,1100)],cost(3000,4000,4100))
