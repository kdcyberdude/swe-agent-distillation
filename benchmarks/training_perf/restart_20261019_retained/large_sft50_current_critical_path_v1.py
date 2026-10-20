"""Replay all12 retained updates with unchanged conditional dependency accounting."""
import argparse,json,sys
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015'
sys.path.insert(0,str(R));sys.path.insert(0,str(H))
from benchmarks.training_perf import large_sft_fresh_service_analysis as audit
D=A.parent/'gpu_queue/jobs/large-sft50-cache33-isolatedCPU-sustained-seed7-20261020-v4'
PLAN=A/'large-sft50-cache33-isolatedCPU-sustained-seed7-20261020-v4.plan.json'
def read(path):return json.loads(Path(path).read_text())
def ref(path):return dict(path=str(path),sha256=audit.sha(path))
def write(path,value):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    with Path(path).open('x') as file:file.write(json.dumps(value,indent=2,allow_nan=False)+'\n')


def analyze(output):
    assert read(D/'receipt.json')['exit_code']==0
    proof=read(A/'cache33_sustained_seed7_readout_v4.json');assert proof['passed']
    plan=read(PLAN);program_ref=plan['overlap_wire_programs'];assert audit.sha(program_ref['path'])==program_ref['sha256']
    compiled=read(program_ref['path'])['records'][1]['compiled']
    results=[read(D/f'worker/rank{rank}.result.json') for rank in range(6)];rows=[]
    for repetition in range(1,13):
        costs={}
        for stage,rank in enumerate(compiled['gpus']):
            result=results[rank];assert result['rank']==rank and result['complete']
            profile=result['stage_service_profiles'][repetition];assert profile['repetition']==repetition
            values,_=audit.packets(profile,compiled['programs'][stage],stage,compiled['lengths']);costs.update(values)
        control=audit.fixed_order(compiled['programs'],costs);cases=[]
        for cards in [(rank,) for rank in range(6)]+[(1,5)]:
            modified={task:seconds-(.5/192 if task[0]=='B' and compiled['gpus'][task[2]] in cards else 0.) for task,seconds in costs.items()}
            candidate=audit.fixed_order(compiled['programs'],modified)
            assert candidate['seconds']<=control['seconds']
            cases.append(dict(physical_GPUs=list(cards),artificial_backward_service_reduction_seconds_per_card=.5,
                conditional_graph_seconds=candidate['seconds'],conditional_reduction_seconds=control['seconds']-candidate['seconds']))
        measured=max(result['rows'][repetition]['stop_monotonic_seconds'] for result in results)-min(result['rows'][repetition]['start_monotonic_seconds'] for result in results)
        rows.append(dict(repetition=repetition,observed_complete_update_seconds=measured,conditional_graph_seconds=control['seconds'],
            conditional_path_seconds_by_physical_GPU={str(rank):control['path_seconds_by_stage'][stage] for stage,rank in enumerate(compiled['gpus'])},scenarios=cases))
    paths=[Path(__file__),Path(audit.__file__),PLAN,D/'receipt.json',A/'cache33_sustained_seed7_readout_v4.json',Path(program_ref['path']),
        *(D/f'worker/rank{rank}.result.json' for rank in range(6))]
    report=dict(schema='large_sft_current_critical_path_v1',complete=True,passed=True,updates=12,packet_spans_checked=12*2304,records=rows,
        transfer_head_reset_optimizer_service_set_to_zero_only_in_conditional_graph=True,actual_packet_spans_include_enqueue_gaps_and_waits=True,
        artificial_service_reductions_are_measured_optimizations=False,hardware_bound_claimed=False,source_sha256={str(path):audit.sha(path) for path in paths},
        MFU_qualified=False,training_quality_qualified=False)
    write(output,report)


def enqueue():
    from benchmarks.training_perf import gpu_queue as queue
    label='large-sft50-current-critical-path-CPU-20261020-v2';directory=queue.DEFAULT_QUEUE/'jobs'/label
    assert not directory.exists()
    program_ref=read(PLAN)['overlap_wire_programs'];paths=[Path(__file__),Path(audit.__file__),PLAN,D/'receipt.json',
        A/'cache33_sustained_seed7_readout_v4.json',Path(program_ref['path']),*(D/f'worker/rank{rank}.result.json' for rank in range(6))]
    why='One1CPU2GiB120s analysis of all27648 retained measured packet spans, using unchanged tested fixed-order graph/packet validators. Replay all12 actual update timings, then subtract artificial.5s backward service perGPU and GPUs1+5 to rank conditional critical-path sensitivity. Real packet spans include waits; wire/head/reset/optimizer are zero only in the graph. This is a ranking diagnostic, not a hardware limit or a measured speedup. NoGPU work, arithmetic changes or training-quality claims. Preserve FIFO; no CPU competition with a controlled six-GPU job.'
    job=dict(label=label,kind='cpu',gpus=[],cpu_threads=1,worker_threads=1,max_ram_gib=2,timeout_seconds=120,
        command=[str(R/'benchmarks/.venv/bin/python'),str(Path(__file__)),'--output','{output}/result.json'],source_sha256={str(path):audit.sha(path) for path in paths},decision=why)
    queue.validate(job);manifest=A/(label+'.manifest.json');write(manifest,job)
    queue.enqueue(queue.DEFAULT_QUEUE,job)
    print(json.dumps(dict(enqueued=True,label=label,FIFO_preserved=True)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--enqueue',action='store_true');parser.add_argument('--output',type=Path);args=parser.parse_args()
    if args.enqueue:enqueue()
    else:assert args.output is not None;analyze(args.output)
