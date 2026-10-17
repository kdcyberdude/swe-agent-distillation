"""Audit closed token-pipeline pilots; never infer600s or native quality.

The measured-loop clock includes between-update reporting and synchronization.
Count the canonical six full documents once per update, regardless of stage
ownership, cache storage or replay work. Unneeded recomputation adds no FLOPs.
"""
import argparse
import json
from pathlib import Path

try:
    from . import large_sft_run as base
    from . import large_sft_token_pipeline_schedule as schedule
    from . import large_sft_softmax_stats_cache as statistics
except ImportError:
    import large_sft_run as base
    import large_sft_token_pipeline_schedule as schedule
    import large_sft_softmax_stats_cache as statistics

FLOPS=29661715347275776
PEAK=1124.1e12
TOKENS=[32140,32101,32212,32142,32078,32157]


def validate_results(plan,results):
    assert len(results)==6 and [r['rank'] for r in results]==list(range(6))
    assert plan['diagnostic_worker_version']==2
    assert plan['operation']['actual_tokens']==TOKENS and plan['operation']['global_target_tokens']==2027
    assert plan['token_stages']==[list(row) for row in schedule.STAGES]
    assert plan['token_GPU_MLP']==list(schedule.GPU_MLP) and plan['norm_native_reductions'] is False
    assert len({r['initial_adapter_sha256'] for r in results})==1,'Different initial adapters across ranks'
    clocks=[]
    for rank,result in enumerate(results):
        assert result['complete'] and result['cleanup_complete'] and result['optimizer_steps']==2
        identity=result['checkpoint_identity_verified'];expected=plan['checkpoint_identity']
        assert identity['stat']==expected['stat'] and identity['header_sha256']==expected['header_sha256']
        assert 0<identity['header_bytes']<=2**20 and identity['header_bytes']+8<=expected['bytes']
        cap=(28 if rank in (0,1,5) else 23)*2**30
        assert result['allocator_cap_bytes']==cap
        assert result['peak_GPU_allocated_bytes']<=cap and result['peak_GPU_reserved_bytes']<=cap
        assert len(result['rows'])==3
        _,first,last=next(row for row in schedule.STAGES if row[0]==rank)
        closed=result['prepared_weights_after_close']
        assert closed['layers']==list(range(first,last)) and closed['closed'] and not closed['failed']
        assert closed['prepared_bytes']==closed['entries']==0 and closed['misses']>0 and closed['hits']>0
        assert result['raw_owner_closed'] is True
        for repetition,row in enumerate(result['rows']):
            assert row['repetition']==repetition and row['warmup']==(repetition==0)
            assert row['all6_full_documents'] and row['global_target_tokens']==2027
            reference=plan['reference_gradient_norms'][repetition]
            assert row['reference_grad_norm']==reference and abs(row['adapter_grad_norm']-reference)/reference<=.05
            sync=row['original_gradient_reduction']
            assert sync['gradient_allreduces']==sync['presence_allreduces']==1
            assert sync['parameters']==220 and sync['world_size']==sync['gradient_divisor']==6
            assert sync['loss_world_size_scale']==6
            assert sync['globally_unused']==0 and sync['per_rank_call_average'] is False
            assert len(row['documents'])==6
            for document,record in enumerate(row['documents']):
                assert record['document']==document
                layers=record['execution']['layers']
                assert [layer['index'] for layer in layers]==list(range(first,last))
                for layer in layers:
                    assert layer['replay_calls']==layer['skipped_attention_replays']==layer['attention_calls']==32
                    assert layer['native_projection_checks']==dict(O=0,gate=0,up=0,down=0)
                    assert layer['projection_reuses']==dict(O=32,gate=32,up=32,down=32)
                    cache=layer['value_cache']
                    assert cache['total_tokens']==TOKENS[document] and cache['capacity_tokens']==32212
                    assert cache['closed'] and cache['raw_BF16'] and cache['copy_events']==64
                    assert cache['puts']==cache['prefetches']==cache['takes']==32
                    GPU_MLP=layer['index'] in schedule.GPU_MLP
                    assert cache['GPU_MLP_capacity_bytes']==(32212*48384*2 if GPU_MLP else 0)
                    width=10752 if GPU_MLP else 59136
                    assert cache['host_capacity_bytes']==32212*width*2
                    assert cache['host_useful_bytes']==TOKENS[document]*width*2
                    if layer['index']%6==5:
                        control,stream=layer['global_statistics']
                        assert control['stored']==control['consumed']==0
                        assert stream['stored']==stream['consumed']==statistics.planes(TOKENS[document])*4
                        assert stream['warm_duplicates']==stream['remaining_entries']==stream['remaining_bytes']==0
            assert len(row['global_loss_contributions'])==(6 if rank==5 else 0)
        clocks.append((result['rows'][1]['start_monotonic_seconds'],result['rows'][2]['stop_monotonic_seconds']))
    for repetition in range(3):
        assert len({r['rows'][repetition]['adapter_grad_norm'] for r in results})==1
    seconds=max(stop for _,stop in clocks)-min(start for start,_ in clocks)
    assert seconds>0
    steps=[max(r['rows'][i]['stop_monotonic_seconds'] for r in results)
        -min(r['rows'][i]['start_monotonic_seconds'] for r in results) for i in (1,2)]
    assert all(step>0 for step in steps) and seconds>=sum(steps)
    return dict(measured_loop_seconds=seconds,updates=2,measured_loop_MFU_percent=100*2*FLOPS/(seconds*PEAK),
        complete_update_seconds=steps,mean_complete_update_seconds=sum(steps)/2,
        complete_update_MFU_percent=100*2*FLOPS/(sum(steps)*PEAK),
        includes_between_update_reporting_in_measured_loop=True,useful_FLOPs_per_update=FLOPS,
        unchanged_hardware_BF16_TFLOPs=PEAK/1e12,all6_full_documents_per_update=True,
        no_padding_or_independent_segment_credit=True)


def readout(directory):
    job=base.read(directory/'job.json');launch=base.read(directory/'launch.json');receipt=base.read(directory/'receipt.json')
    assert receipt['exit_code']==0 and receipt['reason']=='completed' and not receipt['timed_out']
    assert launch['gpus']==job['gpus']==list(range(6)) and launch['job_sha256']==base.sha(directory/'job.json')
    assert launch['source_sha256']==job['source_sha256']
    for name,digest in job['source_sha256'].items():assert base.sha(directory/'sources'/digest)==digest,name
    position=job['command'].index('--plan')+1;plan=base.read(job['command'][position])
    assert base.sha(job['command'][position])==job['source_sha256'][job['command'][position]]
    worker=directory/'worker';summary=base.read(worker/'summary.json')
    assert summary['passed'] and summary['peak_trainer_rss_bytes']<=208*2**30
    assert not summary['energy_capture_error'] and all(code==0 for code in summary['exit_codes'])
    result=validate_results(plan,[base.read(worker/f'rank{rank}.result.json') for rank in range(6)])
    return dict(schema='large_sft_token_pipeline_pilot_readout_v1',passed=True,**result,
        peak_trainer_rss_GiB=summary['peak_trainer_rss_bytes']/2**30,whole_queue_job_seconds=receipt['wall_seconds'],
        numerical_qualified=False,training_quality_qualified=False,sustained600s_qualified=False,
        scope='Short source/lease/cache/work/norm-trajectory/resource pilot. Native5update quality, matched NLL,600s/counters/energy and whole-job time to equivalent quality remain required.',
        records={name:dict(path=str(directory/file),sha256=base.sha(directory/file)) for name,file in
            dict(job='job.json',launch='launch.json',receipt='receipt.json',summary='worker/summary.json').items()})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job-directory',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();args.output.write_text(json.dumps(readout(args.job_directory.resolve()),indent=2)+'\n')
