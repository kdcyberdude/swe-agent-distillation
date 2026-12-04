"""Exact accepted-step work windows; preserve the original call bounds and peak."""
from inference_31b_native_bounds import bounds as call_bounds
from inference_31b_step_work import bounds as step_bounds

PEAK=1124100000000000
SECOND=1000000000


def window(entries,starts,finishes,ledger,begin_ns,end_ns):
    assert type(begin_ns) is type(end_ns) is int and begin_ns<end_ns
    work=step_bounds(entries,begin_ns,end_ns)
    old=call_bounds(starts,finishes,ledger,begin_ns/SECOND,end_ns/SECOND)
    assert old['useful_FLOPs_lower']<=work['useful_FLOPs_lower']<=work['useful_FLOPs_upper_completed_API']<=old['useful_FLOPs_upper']
    duration=end_ns-begin_ns
    return dict(begin_monotonic_ns=begin_ns,end_monotonic_ns=end_ns,seconds=duration/SECOND,
        step_work_bounds=work,old_call_work_bounds=old,
        MFU_lower_pct=100*work['useful_FLOPs_lower']*SECOND/(PEAK*duration),
        MFU_upper_completed_API_pct=100*work['useful_FLOPs_upper_completed_API']*SECOND/(PEAK*duration),
        strict_lower_above_50=2*work['useful_FLOPs_lower']*SECOND>PEAK*duration,
        credited_prefill_tokens_per_full_wall_second=work['credited_prefill_tokens']*SECOND/duration,
        credited_decode_queries_excluding_first_per_full_wall_second=work['credited_decode_queries']*SECOND/duration,
        old_call_bounds_contain_step_bounds=True)


def sustained600(entries,starts,finishes,ledger,begin_ns,end_ns):
    assert type(begin_ns) is type(end_ns) is int and end_ns-begin_ns==600*SECOND
    total=window(entries,starts,finishes,ledger,begin_ns,end_ns)
    minutes=[dict(minute=i+1,**window(entries,starts,finishes,ledger,
        begin_ns+i*60*SECOND,begin_ns+(i+1)*60*SECOND)) for i in range(10)]
    # A step crossing a minute boundary earns no lower credit in either
    # minute. Its completed-API upper work can appear in both; never prorate.
    assert sum(row['step_work_bounds']['useful_FLOPs_lower'] for row in minutes)<=total['step_work_bounds']['useful_FLOPs_lower']
    assert total['step_work_bounds']['useful_FLOPs_upper_completed_API']<=sum(row['step_work_bounds']['useful_FLOPs_upper_completed_API'] for row in minutes)
    return dict(**total,minute_windows=minutes,
        all_ten_lower_bounds_above_50=all(row['strict_lower_above_50'] for row in minutes),
        accepted_work_600_and_all_ten_lower_bounds_above_50=total['strict_lower_above_50'] and all(row['strict_lower_above_50'] for row in minutes),
        hardware_coverage_qualified=False,native_task_quality_qualified=False,full_quality_qualified=False,
        near32K_qualified=False,final_goal_complete=False,
        scope='Work accounting only, using independently reconstructed completed API steps. '
            'Caller must establish actual continuous postwarm600s, exact native API/token/FLOP/clock '
            'conservation, same-window hardware/power/energy/DRAM/PCIe and whole-job/quality/near32K '
            'evidence separately. Strict50 uses integer FLOPs and the unchanged1124.1TF/s peak. '
            'Upper bound covers completed APIs only; it excludes unknown unfinished/cancelled work. '
            'Only whole contained dispatch-to-commit steps earn lower credit; no boundary prorating.')
