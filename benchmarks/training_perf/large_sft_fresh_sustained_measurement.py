"""CPU measurement join for the bounded fresh common600 worker.

Use complete native-operation bounds, original counter integrity/clock gates and
bracketed cumulative energy. Runtime/source/arithmetic and matched quality must
be audited separately; this helper never declares the MFU goal qualified.
"""
import math
from pathlib import Path

try:
    from . import large_sft_current_packet_completion as completion
    from . import large_sft_overlap_interval_work as work
    from . import large_sft_sustained_progress as progress
    from . import large_sft_readout as energy
    from . import large_sft_run as base
except ImportError:
    import large_sft_current_packet_completion as completion
    import large_sft_overlap_interval_work as work
    import large_sft_sustained_progress as progress
    import large_sft_readout as energy
    import large_sft_run as base


def common_start(results):
    assert [result['rank'] for result in results]==list(range(6))
    updates=results[0]['optimizer_steps'];assert type(updates) is int and 1<=updates<=progress.MAX_UPDATES
    for result in results:
        rows=result['rows']
        assert result['complete'] and result['cleanup_complete'] and result['optimizer_steps']==updates
        assert len(rows)==updates+1 and len(result['sustained_common_coverage'])==updates
        assert all(row['repetition']==index and row['warmup']==(index==0) for index,row in enumerate(rows))
        assert all(math.isfinite(row[key]) for row in rows for key in ('start_monotonic_seconds','stop_monotonic_seconds'))
        assert all(0<=row['start_monotonic_seconds']<row['stop_monotonic_seconds'] for row in rows)
        assert all(a['stop_monotonic_seconds']<=b['start_monotonic_seconds'] for a,b in zip(rows,rows[1:]))
    for repetition in range(1,updates+1):
        records=[dict(rank=result['rank'],repetition=repetition,
            first_update_start=result['rows'][1]['start_monotonic_seconds'],
            completed_update_stop=result['rows'][repetition]['stop_monotonic_seconds']) for result in results]
        proof=progress.common_interval(records)
        assert all(result['sustained_common_coverage'][repetition-1]==proof for result in results)
        assert proof['all6_cover_same600_seconds']==(repetition==updates),'Stop at the first completed common600 interval'
    start_ns=math.ceil(proof['start_monotonic_seconds']*1e9)
    assert (start_ns+600_000_000_000)/1e9<=proof['stop_monotonic_seconds']
    return updates,start_ns


def hardware(output,uuids,start_ns,records):
    assert len(uuids)==len(set(uuids))==6
    samples=energy.energy_samples(records,uuids)
    whole=energy.energy_interval(samples,start_ns,start_ns+600_000_000_000)
    minutes=[energy.energy_interval(samples,start_ns+index*60_000_000_000,start_ns+(index+1)*60_000_000_000) for index in range(10)]
    assert whole['boundary_brackets_complete'] and all(row['boundary_brackets_complete'] for row in minutes)
    counters=base.load(base.RESEARCH/'baseline32k-large-SFT600-observer-query600-readout-v1.py','fresh_sustained_original_counter_gates')
    values=[counters.counter_windows(Path(output)/'pm'/f'gpu{rank}',rank,uuid,start_ns) for rank,uuid in enumerate(uuids)]
    for rank,value in enumerate(values):
        assert value['gpu']==rank and value['UUID']==uuids[rank] and value['integrity_passed']
        rows=value['windows'];assert len(rows)==11
        assert [row['index'] for row in rows]==[*range(10),None]
        assert [row['seconds'] for row in rows]==[60.]*10+[600.]
        assert all(row['full_window_counter_coverage'] for row in rows)
    return dict(energy600=whole,energy_minutes=minutes,counters=values),samples


def measure(plan,results,examples,launch,output,energy_records):
    assert plan['mode']=='sustained' and plan['minimum_seconds']==600 and plan['seed'] in (7,11)
    assert plan['operation']['actual_tokens']==list(work.TOKENS) and plan['operation']['global_target_tokens']==2027
    assert plan['token_stages']==[[2,0,9],[0,9,21],[3,21,29],[1,29,41],[4,41,48],[5,48,60]]
    updates,start_ns=common_start(results);stages=plan['token_stages']
    spec=work.ledger.checkpoint_spec(plan['checkpoint_identity']['path'])
    assert spec['header_sha256']==plan['checkpoint_identity']['header_sha256']
    operations=work.native_operations(spec,examples,stages)
    proofs=[result['packet_completion'] for result in results]
    assert [proof['rank'] for proof in proofs]==list(range(6))
    coverage=completion.check_coverage(proofs,stages);assert coverage['measured_updates']==updates
    samples=[];intervals={}
    for result,proof in zip(results,proofs,strict=True):
        rank=result['rank'];rows=result['rows'];first,last=proof['coverage_monotonic_seconds']
        assert math.isfinite(first) and math.isfinite(last) and first>=0
        assert first<=rows[1]['start_monotonic_seconds']<rows[-1]['stop_monotonic_seconds']<=last
        intervals[rank]=(rows[1]['start_monotonic_seconds'],rows[-1]['stop_monotonic_seconds'])
        for sample in proof['packet_samples']:
            row=rows[sample['repetition']]
            assert row['start_monotonic_seconds']<=sample['enqueue_before_monotonic_seconds']<row['stop_monotonic_seconds']
            assert sample['completion_observed_monotonic_seconds']<=last
        samples.extend(completion.expand(proof['packet_samples'],stages))
    measured=work.ten_minute_windows(operations,samples,intervals,start_ns/1e9)
    actual_hardware,energy_samples=hardware(output,plan['GPU_UUIDs'],start_ns,energy_records)
    return dict(schema='large_sft_fresh_sustained_measurement_v1',common600=dict(start_ns=start_ns,end_ns=start_ns+600_000_000_000),
        operation_coverage=coverage,useful_work=measured,**actual_hardware,
        endpoints=energy.endpoint_intervals([result['rows'] for result in results],launch,energy_samples),
        conservative_measured_MFU_above50=measured['conservative_interval_above50'],
        all_ten_minute_windows_reported=True,same_window_counters_and_energy_complete=True,
        actual_GPU_execution_and_source_qualified=False,arithmetic_qualified=False,training_quality_qualified=False,MFU_qualified=False,scope=__doc__)
