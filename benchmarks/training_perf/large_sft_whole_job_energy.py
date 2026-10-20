"""Conservative cumulative-energy bounds through complete controller work.

Original traces can stop before a final endpoint is bracketed. A post-receipt
NVML sample supplies an upper bracket; any intervening unrelated board work
widens the upper bound and is never subtracted or credited as a saving.
"""
import math
import time

try:
    from . import large_sft_readout as energy
except ImportError:
    import large_sft_readout as energy


def end_upper(launch,summary):
    start=launch['job_start_ns'];seconds=summary['seconds']
    assert type(start) is int and start>0 and math.isfinite(seconds) and seconds>0
    assert summary['passed'] and not summary['energy_capture_error'] and all(code==0 for code in summary['exit_codes'])
    # Original controller sets began before creating EnergyTrace and job_start.
    # Therefore job_start + (summary_time - began) >= summary_time, after all
    # trainer work and collector finalization. Keep the extra setup conservatism.
    return start+math.ceil(seconds*1e9)


def snapshot(uuids):
    import pynvml as nv
    assert len(uuids)==len(set(uuids))==6
    nv.nvmlInit();records=[]
    for rank,uuid in enumerate(uuids):
        handle=nv.nvmlDeviceGetHandleByUUID(uuid)
        actual=nv.nvmlDeviceGetUUID(handle)
        if isinstance(actual,bytes):actual=actual.decode()
        assert actual.lower()==uuid.lower()
        before=time.monotonic_ns();value=nv.nvmlDeviceGetTotalEnergyConsumption(handle);after=time.monotonic_ns()
        assert type(value) is int and value>=0 and before<=after
        records.append(dict(gpu=rank,uuid=uuid,before_ns=before,after_ns=after,millijoules=value))
    return records


def interval(launch,summary,uuids,records,tail):
    stop=end_upper(launch,summary);start=launch['job_start_ns']
    assert [row['gpu'] for row in tail]==list(range(6))
    assert [row['uuid'] for row in tail]==uuids and all(row['before_ns']>=stop for row in tail)
    samples=energy.energy_samples([*records,*tail],uuids)
    result=energy.energy_interval(samples,start,stop)
    assert result['boundary_brackets_complete']
    return dict(start_ns=start,end_upper_ns=stop,seconds=(stop-start)/1e9,energy=result,
        covers_all_work_executed_by_this_controller_before_summary=True,
        unrelated_work_in_post_receipt_bracket_only_widens_upper_bound=True,
        complete_queue_wall_time_is_separate=True,actual_runtime_and_quality_qualified=False,scope=__doc__)
