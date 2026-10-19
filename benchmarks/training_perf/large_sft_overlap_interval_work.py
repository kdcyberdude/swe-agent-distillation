"""Conservative useful-work windows for the six-document overlap recipe.

Credit a native layer/head operation only when its entire timing bound lies
inside a window. CPU enqueue-before and CUDA-completion-observed-after times
avoid assumptions about GPU/CPU clock conversion. Supplying those bounds is
not proof that GPU execution occurred; runtime/source/counter evidence is still
required. Replay, padding and partial boundary operations receive no credit.
"""
import math

try:
    from . import large_sft_token_useful_work as ledger
except ImportError:
    import large_sft_token_useful_work as ledger

TOKENS=(32140,32101,32212,32142,32078,32157)
FIELDS=('rank','layer','document','phase','start','end')
PEAK=1124.1e12


def native_operations(spec,examples,stages):
    assert tuple(len(row['input_ids']) for row in examples)==TOKENS
    assert sum(len(row['input_ids'])-row['loss_start'] for row in examples)==2027
    canonical=ledger.cohort(spec,examples,stages)
    owners={layer:rank for rank,first,last in stages for layer in range(first,last)}
    operations={}
    for document,example in enumerate(examples):
        total=len(example['input_ids'])
        for layer in range(60):
            for start in range(0,total,1024):
                end=min(total,start+1024);work=ledger.layer_work(spec,layer,total,start,end)
                for phase in ('forward','backward'):
                    key=(owners[layer],layer,document,phase,start,end)
                    assert key not in operations;operations[key]=work[phase]
        # Layer60 identifies the selected LM head, not another decoder.
        operations[owners[59],60,document,'head',0,total]=4*(total-example['loss_start'])*spec['vocab']*spec['hidden']
    assert len(operations)==23046 and sum(operations.values())==canonical['useful_FLOPs_per_update']==ledger.FLOPS
    return operations


def checked_bounds(operations,samples):
    assert operations and all(type(value) is int and value>0 for value in operations.values())
    seen=set();updates={};rows=[]
    for sample in samples:
        repetition=sample['repetition'];assert type(repetition) is int and repetition>0,'Warmup receives no measured work credit'
        key=tuple(sample[name] for name in FIELDS)
        assert all(type(sample[name]) is int for name in FIELDS if name!='phase')
        assert key in operations,'Unknown, padded or replay operation'
        identity=(repetition,key);assert identity not in seen,'Duplicate native operation';seen.add(identity)
        first=sample['enqueue_before_monotonic_seconds'];last=sample['completion_observed_monotonic_seconds']
        assert math.isfinite(first) and math.isfinite(last) and 0<=first<last,'Invalid completion bounds'
        rows.append((repetition,key,first,last));updates[repetition]=updates.get(repetition,0)+1
    assert updates and sorted(updates)==list(range(1,max(updates)+1))
    assert all(count==len(operations) for count in updates.values()),'Every measured update must contain every native operation exactly once'
    return rows


def credit(operations,bounds,start,stop):
    assert math.isfinite(start) and math.isfinite(stop) and 0<=start<stop
    whole=[key for _,key,first,last in bounds if start<=first and last<=stop]
    crossing=sum(first<stop and last>start and not(start<=first and last<=stop) for _,_,first,last in bounds)
    return dict(start_monotonic_seconds=start,stop_monotonic_seconds=stop,
        useful_FLOPs=sum(operations[key] for key in whole),whole_native_operations=len(whole),
        intersecting_boundary_operations_excluded=crossing)


def ten_minute_windows(operations,samples,coverage,start):
    assert sum(operations.values())==ledger.FLOPS and {key[0] for key in operations}==set(range(6))
    assert set(coverage)==set(range(6)) and math.isfinite(start) and start>=0
    for first,last in coverage.values():
        assert math.isfinite(first) and math.isfinite(last) and first<=start and last>=start+600,'All six timing records must cover the same600seconds'
    bounds=checked_bounds(operations,samples)
    interval=credit(operations,bounds,start,start+600)
    windows=[credit(operations,bounds,start+60*minute,start+60*(minute+1)) for minute in range(10)]
    interval['MFU_percent']=100*interval['useful_FLOPs']/(600*PEAK)
    for window in windows:window['MFU_percent']=100*window['useful_FLOPs']/(60*PEAK)
    assert sum(row['useful_FLOPs'] for row in windows)<=interval['useful_FLOPs']
    return dict(interval=interval,windows=windows,hardware_dense_BF16_TFLOPs=PEAK/1e12,
        useful_FLOPs_per_update=ledger.FLOPS,complete_measured_updates=max(row[0] for row in bounds),
        work_crossing_internal_minute_boundaries_excluded=interval['useful_FLOPs']-sum(row['useful_FLOPs'] for row in windows),
        all_ten_conservative_work_windows_above50=all(row['MFU_percent']>50 for row in windows),
        conservative_interval_above50=interval['MFU_percent']>50,
        assumes_supplied_CPU_lower_and_completed_CUDA_upper_bounds=True,
        actual_GPU_execution_verified=False,counters_energy_quality_verified=False,MFU_qualified=False)
