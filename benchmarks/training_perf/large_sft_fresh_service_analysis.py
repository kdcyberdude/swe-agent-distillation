"""Audit measured packet spans and replay the fixed compute dependency graph.

The conditional replay sets transfer, head, reset and optimizer service to zero.
Measured packet spans include in-call waits and enqueue gaps. This is neither
a hardware bound nor a measured scheduling speedup.
"""
import argparse
from collections import deque
import hashlib
import json
import math
from pathlib import Path


def fixed_order(programs,costs):
    tasks={tuple(row['task']) for rows in programs for row in rows if row['kind']=='compute'}
    assert len(tasks)==sum(row['kind']=='compute' for rows in programs for row in rows)==len(costs)
    assert tasks==set(costs) and all(math.isfinite(v) and v>0 for v in costs.values())
    parents={task:set() for task in tasks};children={task:[] for task in tasks}
    for stage,rows in enumerate(programs):
        previous=None
        for row in rows:
            if row['kind']!='compute':continue
            task=tuple(row['task']);phase,doc,owner,chunk=task;assert owner==stage
            if previous is not None:parents[task].add(previous)
            peer=stage-1 if phase=='F' else stage+1
            if 0<=peer<len(programs):parents[task].add((phase,doc,peer,chunk))
            previous=task
    remaining={task:len(p) for task,p in parents.items()}
    for task,dependencies in parents.items():
        for parent in dependencies:
            assert parent in tasks;children[parent].append(task)
    ready=deque(sorted(task for task,n in remaining.items() if n==0));finish={};cause={}
    while ready:
        task=ready.popleft();dependencies=parents[task]
        parent=max(sorted(dependencies),key=lambda p:finish[p]) if dependencies else None
        cause[task]=parent;finish[task]=(finish[parent] if parent else 0.)+costs[task]
        for child in sorted(children[task]):
            remaining[child]-=1
            if remaining[child]==0:ready.append(child)
    assert len(finish)==len(tasks),'Fixed compute order has a dependency cycle'
    final=max(sorted(tasks),key=lambda task:finish[task]);path=[];task=final
    while task is not None:path.append(task);task=cause[task]
    path.reverse();assert math.isclose(sum(costs[t] for t in path),finish[final],rel_tol=1e-12)
    return dict(seconds=finish[final],path=[list(t) for t in path],
        path_seconds_by_stage=[sum(costs[t] for t in path if t[2]==stage) for stage in range(len(programs))])


def packets(profile,program,stage,lengths):
    samples=profile['samples'];costs={};totals={phase:0. for phase in ('forward','backward','reset','head')}
    actual=[]
    for row in samples:
        phase=row['phase'];seconds=row['CUDA_stream_span_seconds']
        assert phase in totals and math.isfinite(seconds) and seconds>=0
        assert row['CPU_stop_monotonic_seconds']>=row['CPU_start_monotonic_seconds']
        totals[phase]+=seconds
        if phase not in ('forward','backward'):continue
        doc=row['document'];start=row['start'];end=row['end']
        assert doc in range(6) and start%1024==0 and end==min(start+1024,lengths[doc]) and seconds>0
        task=('F' if phase=='forward' else 'B',doc,stage,start//1024)
        assert task not in costs,'Duplicate packet cost';costs[task]=seconds;actual.append(task)
    expected=[tuple(row['task']) for row in program if row['kind']=='compute']
    assert actual==expected and len(costs)==384,'Measured packet sequence differs from the executed program'
    assert profile['counts']=={phase:sum(row['phase']==phase for row in samples) for phase in totals}
    assert profile['counts']['forward']==profile['counts']['backward']==192
    return costs,totals


def analyze(results,compiled):
    assert [r['rank'] for r in results]==list(range(6))
    records=[]
    for repetition in (1,2):
        costs={};stages=[]
        step=max(r['rows'][repetition]['stop_monotonic_seconds'] for r in results)-min(r['rows'][repetition]['start_monotonic_seconds'] for r in results)
        assert math.isfinite(step) and step>0
        for stage,gpu in enumerate(compiled['gpus']):
            result=results[gpu];profile=result['stage_service_profiles'][repetition]
            assert result['complete'] and profile['repetition']==repetition
            values,totals=packets(profile,compiled['programs'][stage],stage,compiled['lengths']);costs.update(values)
            span=sum(totals.values());assert 0<span<=step+.25
            stages.append(dict(stage=stage,physical_gpu=gpu,seconds_by_phase=totals,
                all_stage_spans_seconds=span,seconds_outside_stage_spans=step-span,
                decoder_packet_spans_seconds=totals['forward']+totals['backward']))
        assert len(costs)==2304
        records.append(dict(repetition=repetition,observed_complete_update_seconds=step,stage_spans=stages,
            conditional_fixed_order_compute_graph=fixed_order(compiled['programs'],costs)))
    return dict(schema='large_sft_fresh_service_analysis_v1',measured_forward_backward_packets=4608,records=records,
        transfer_head_reset_optimizer_costs_zero_only_in_conditional_replay=True,
        actual_packet_spans_are_kernel_only=False,hardware_bound_claimed=False,measured_scheduling_speedup=False,
        MFU_qualified=False,scope=__doc__)


def read(path):return json.loads(Path(path).read_text())
def sha(path):
    with Path(path).open('rb') as file:return hashlib.file_digest(file,'sha256').hexdigest()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--closed',type=Path,required=True)
    parser.add_argument('--model-readout',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    proof=read(args.model_readout);assert proof['passed'] and proof['full_model_memory_admitted_for_this_short_run']
    job_path=args.closed/'job.json';launch_path=args.closed/'launch.json';receipt_path=args.closed/'receipt.json'
    job=read(job_path);launch=read(launch_path);receipt=read(receipt_path)
    assert receipt['reason']=='completed' and receipt['exit_code']==0 and not receipt['timed_out']
    assert launch['job_sha256']==sha(job_path) and launch['source_sha256']==job['source_sha256']
    assert job['gpus']==launch['gpus']==receipt['gpus']==list(range(6))
    plan_path=job['command'][job['command'].index('--plan')+1]
    assert sha(plan_path)==job['source_sha256'][plan_path]
    plan=read(plan_path);reference=plan['overlap_wire_programs'];assert sha(reference['path'])==reference['sha256']
    compiled=read(reference['path'])['records'][1]['compiled']
    paths=[args.closed/'worker'/f'rank{gpu}.result.json' for gpu in range(6)]
    result=analyze([read(path) for path in paths],compiled)
    result['source_sha256']={str(path):sha(path) for path in [Path(__file__).resolve(),args.model_readout,
        job_path,launch_path,receipt_path,Path(plan_path),Path(reference['path']),*paths]}
    with args.output.open('x') as file:file.write(json.dumps(result,indent=2,allow_nan=False)+'\n')
