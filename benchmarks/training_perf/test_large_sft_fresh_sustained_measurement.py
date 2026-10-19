from copy import deepcopy
from types import SimpleNamespace

import pytest

from benchmarks.training_perf import large_sft_fresh_sustained_measurement as candidate
from benchmarks.training_perf.test_large_sft_token_useful_work import spec

STAGES=[[2,0,9],[0,9,21],[3,21,29],[1,29,41],[4,41,48],[5,48,60]]
UUIDS=[f'GPU-CPU-fixture-{rank}' for rank in range(6)]


def trajectories():
    result=[]
    for rank in range(6):
        rows=[dict(repetition=0,warmup=True,start_monotonic_seconds=50.,stop_monotonic_seconds=75.)]
        rows.extend(dict(repetition=rep,warmup=False,start_monotonic_seconds=100.+50*(rep-1),
            stop_monotonic_seconds=100.+50*rep) for rep in range(1,13))
        result.append(dict(rank=rank,optimizer_steps=12,complete=True,cleanup_complete=True,rows=rows,sustained_common_coverage=[]))
    for rep in range(1,13):
        proof=candidate.progress.common_interval([dict(rank=rank,repetition=rep,first_update_start=100.,
            completed_update_stop=100.+50*rep) for rank in range(6)])
        for rank in result:rank['sustained_common_coverage'].append(dict(proof))
    return result


def energy_records(stop=800):
    return [dict(gpu=rank,uuid=UUIDS[rank],before_ns=second*10**9,after_ns=second*10**9,millijoules=second*1000)
        for second in range(stop+1) for rank in range(6)]


def counters(directory,rank,uuid,start):
    assert directory.name==f'gpu{rank}' and start==100*10**9
    return dict(gpu=rank,UUID=uuid,integrity_passed=True,
        windows=[dict(index=index,seconds=60.,full_window_counter_coverage=True) for index in range(10)]+
        [dict(index=None,seconds=600.,full_window_counter_coverage=True)])


def test_common600_requires_every_rank_exact_history_and_first_completed_crossing():
    original=trajectories();assert candidate.common_start(original)==(12,100*10**9)
    for kind in ('duplicate_rank','missing_row','wrong_history','short_rank','late_stop','nonfinite'):
        bad=deepcopy(original)
        if kind=='duplicate_rank':bad[-1]['rank']=0
        if kind=='missing_row':bad[-1]['rows'].pop()
        if kind=='wrong_history':bad[2]['sustained_common_coverage'][0]['common_postwarm_seconds']+=1
        if kind=='short_rank':bad[3]['rows'][-1]['stop_monotonic_seconds']=699.9
        if kind=='nonfinite':bad[3]['rows'][-1]['stop_monotonic_seconds']=float('inf')
        if kind=='late_stop':
            for rank in bad:
                rank['optimizer_steps']=13
                rank['rows'].append(dict(repetition=13,warmup=False,start_monotonic_seconds=700.,stop_monotonic_seconds=750.))
                rank['sustained_common_coverage'].append({})
        with pytest.raises(AssertionError):candidate.common_start(bad)


def test_hardware_joins_exact_same600_and_all_ten_windows_without_interpolation(monkeypatch,tmp_path):
    monkeypatch.setattr(candidate.base,'load',lambda *a:SimpleNamespace(counter_windows=counters))
    report,_=candidate.hardware(tmp_path,UUIDS,100*10**9,energy_records())
    assert report['energy600']['seconds']==600 and report['energy600']['joules_lower']==report['energy600']['joules_upper']==3600
    assert len(report['energy_minutes'])==10 and len(report['counters'])==6
    for kind in ('coverage','missing_minute','wrong_GPU'):
        def broken(directory,rank,uuid,start):
            row=counters(directory,rank,uuid,start)
            if rank==3:
                if kind=='coverage':row['windows'][4]['full_window_counter_coverage']=False
                if kind=='missing_minute':row['windows'].pop(4)
                if kind=='wrong_GPU':row['gpu']=4
            return row
        monkeypatch.setattr(candidate.base,'load',lambda *a:SimpleNamespace(counter_windows=broken))
        with pytest.raises(AssertionError):candidate.hardware(tmp_path,UUIDS,100*10**9,energy_records())
    with pytest.raises(AssertionError):candidate.hardware(tmp_path,UUIDS,100*10**9,energy_records(stop=699))


def test_all_276552_completed_operations_conserve_work_and_do_not_claim_gpu_or_quality(monkeypatch,tmp_path):
    results=trajectories()
    for rank,first,last in STAGES:
        identities=[]
        for doc,total in enumerate(candidate.work.TOKENS):
            for phase in ('forward','backward'):
                for start in range(0,total,1024):
                    identities.append(dict(rank=rank,layer=first,document=doc,phase=phase,start=start,end=min(start+1024,total)))
            if last==60:identities.append(dict(rank=rank,layer=60,document=doc,phase='head',start=0,end=total))
        rows=[]
        for rep in range(1,13):
            for index,row in enumerate(identities):
                before=100.+50*(rep-1)+49.8*index/len(identities)
                rows.append({**row,'repetition':rep,'enqueue_before_monotonic_seconds':before,'completion_observed_monotonic_seconds':before+.001})
        results[rank]['packet_completion']=dict(rank=rank,packet_samples=rows,observed_operations=len(rows),
            coverage_monotonic_seconds=[99.,701.],all_events_observed_and_observer_thread_closed=True,
            CPU_lower_before_enqueue_and_upper_after_CUDA_query=True,actual_GPU_execution_verified=False)
    metadata=spec();metadata['header_sha256']='CPU-fixture-only'
    monkeypatch.setattr(candidate.work.ledger,'checkpoint_spec',lambda p:metadata)
    monkeypatch.setattr(candidate.base,'load',lambda *a:SimpleNamespace(counter_windows=counters))
    examples=[dict(input_ids=[0]*total,loss_start=total-target) for total,target in zip(candidate.work.TOKENS,(436,1396,47,44,40,64))]
    plan=dict(mode='sustained',minimum_seconds=600,seed=7,token_stages=STAGES,GPU_UUIDs=UUIDS,
        operation=dict(actual_tokens=list(candidate.work.TOKENS),global_target_tokens=2027),
        checkpoint_identity=dict(path='CPU-fixture-only',header_sha256='CPU-fixture-only'))
    report=candidate.measure(plan,results,examples,dict(job_start_ns=25*10**9),tmp_path,energy_records())
    assert report['operation_coverage']['native_operation_bounds']==276552
    assert report['useful_work']['interval']['useful_FLOPs']==12*candidate.work.ledger.FLOPS
    assert report['conservative_measured_MFU_above50'] and report['same_window_counters_and_energy_complete']
    assert len(report['useful_work']['windows'])==10 and report['useful_work']['hardware_dense_BF16_TFLOPs']==1124.1
    assert report['endpoints']['job_start_to_training_endpoint']['seconds']==675
    assert not any(report[key] for key in ('MFU_qualified','training_quality_qualified','actual_GPU_execution_and_source_qualified','arithmetic_qualified'))
    with pytest.raises(AssertionError):candidate.measure({**plan,'checkpoint_identity':dict(path='CPU-fixture-only',header_sha256='changed')},
        results,examples,dict(job_start_ns=25*10**9),tmp_path,energy_records())
    results[2]['packet_completion'],results[4]['packet_completion']=results[4]['packet_completion'],results[2]['packet_completion']
    with pytest.raises(AssertionError):candidate.measure(plan,results,examples,dict(job_start_ns=25*10**9),tmp_path,energy_records())
