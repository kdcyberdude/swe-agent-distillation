"""Closed diagnostic readout; CPU relay waits are not measured transfer time."""
import argparse
import json
import math
from pathlib import Path
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_fresh_GPU2_wait_model as model
    from . import large_sft_fresh_GPU4_VJP_readout as pilot
except ImportError:
    import large_sft_fresh_GPU2_wait_model as model
    import large_sft_fresh_GPU4_VJP_readout as pilot

base=model.base
checked_model=SimpleNamespace(**{**vars(model.pilot),'validate_plan':pilot.closed_validate})
closed_validate=FunctionType(model.validate_plan.__code__,{**model.validate_plan.__globals__,'pilot':checked_model},'validate_plan')
reader_model=SimpleNamespace(**{**vars(model),'parent':pilot.reader_model.parent,'validate_plan':closed_validate})
validate_results=FunctionType(pilot.validate_results.__code__,{**pilot.validate_results.__globals__,'model':reader_model},'validate_results')
read_model=FunctionType(pilot.read_model.__code__,{**pilot.read_model.__globals__,'validate_results':validate_results},'closed')
read_pilot=FunctionType(pilot.closed.__code__,{**pilot.closed.__globals__,'read_model':read_model},'closed')


def request_waits(results,compiled):
    assert [r['rank'] for r in results]==list(range(6))
    summaries=[];total=0
    for rank,result in enumerate(results):
        stage=compiled['gpus'].index(rank)
        expected={(row['kind']=='recv',row['message'],row['peer'],row['start'],row['end'],
            compiled['messages'][row['message']]['phase'],compiled['messages'][row['message']]['document'])
            for row in compiled['programs'][stage] if row['kind'] in ('recv','send')}
        rows=result['host_relay_request_waits'];assert len(rows)==3*len(expected)
        for repetition in range(3):
            selected=[r for r in rows if r['repetition']==repetition]
            assert len(selected)==len(expected)
            assert {(r['receive'],r['message'],r['peer'],r['start'],r['end'],r['phase'],r['document']) for r in selected}==expected
            assert all(math.isfinite(r['CPU_start_monotonic_seconds']) and math.isfinite(r['CPU_stop_monotonic_seconds'])
                and 0<r['CPU_start_monotonic_seconds']<r['CPU_stop_monotonic_seconds'] for r in selected)
            assert all(a['CPU_stop_monotonic_seconds']<=b['CPU_start_monotonic_seconds'] for a,b in zip(selected,selected[1:]))
            summaries.append(dict(rank=rank,repetition=repetition,requests=len(selected),
                CPU_wait_seconds=sum(r['CPU_stop_monotonic_seconds']-r['CPU_start_monotonic_seconds'] for r in selected),
                receive_CPU_wait_seconds=sum(r['CPU_stop_monotonic_seconds']-r['CPU_start_monotonic_seconds'] for r in selected if r['receive']),
                CPU_wait_includes_upstream_compute_and_copy_dependencies=True,physical_transfer_time_proven=False))
        total+=len(rows)
    assert total==6*len(compiled['messages'])
    return summaries


def captures(results):
    cases=[]
    for rank,result in enumerate(results):
        proof=result['actual_GPU2_VJP_inputs']
        assert proof['reset_warmup_only'] and not proof['measured_update_capture'] and not proof['frozen_weights_exported']
        rows=proof['cases'];assert {r['descriptor']['stem'] for r in rows}==(model.STEMS if rank==2 else set())
        assert len(rows)==(19 if rank==2 else 0)
        for row in rows:
            assert base.sha(row['path'])==row['sha256'] and row['finite'] and row['nonzero'] and not row['frozen_weights_exported']
            width=16384 if row['descriptor']['stem'].endswith('.q_proj') else 21504
            assert row['shape']==[1024,width] and row['source_stride']==[width,1] and row['represented_dtype']=='BF16'
            compute=row['actual_compute']
            assert compute['repetition']==0 and compute['document']==0 and compute['phase']=='B'
            assert (compute['start'],compute['end'])==(30720,31744)
            cases.append(row)
    assert len(cases)==19
    return cases


def closed(directory):
    directory=Path(directory);report=read_pilot(directory)
    job=base.read(directory/'job.json');plan=base.read(job['command'][job['command'].index('--plan')+1])
    compiled,_=model.relay.parent.parent.programs(plan)
    results=[base.read(directory/'worker'/f'rank{rank}.result.json') for rank in range(6)]
    return {**report,'schema':'large_sft_fresh_GPU2_wait_diagnostic_v1','scope':__doc__,
        'all_rank_request_wait_summaries':request_waits(results,compiled),'actual_GPU2_VJP_inputs':captures(results),
        'all_actual_update_and_lifetime_checks_retained':True,'timing_excluded_from_speed_promotion':True,
        'physical_transfer_time_proven':False,'MFU_qualified':False,'training_quality_qualified':False}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--closed',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();report=closed(args.closed)
    with args.output.open('x') as file:file.write(json.dumps(report,indent=2,allow_nan=False)+'\n')
