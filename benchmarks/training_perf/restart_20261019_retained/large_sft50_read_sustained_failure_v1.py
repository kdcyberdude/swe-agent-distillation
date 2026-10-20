"""Retain the first local isolation failure and unqualified completed work."""
import hashlib,json,math
from datetime import datetime,timezone
from pathlib import Path
import sys
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015';Q=A.parent/'gpu_queue/jobs'
sys.path.insert(0,str(R));from benchmarks.training_perf import large_sft_fresh_service_analysis as service
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    with Path(p).open('rb') as file:return hashlib.file_digest(file,'sha256').hexdigest()
def ref(p):return dict(path=str(p),sha256=sha(p))
archive=A/'research_sources'/Path(__file__).name
with archive.open('xb') as file:file.write(Path(__file__).read_bytes())
directory=Q/'large-sft50-async-sustained-seed7-20261020-v1';output=directory/'worker'
receipt=read(directory/'receipt.json');summary=read(output/'summary.json');job=read(directory/'job.json')
assert receipt['exit_code']==1 and not receipt['timed_out'] and summary['error']=='AssertionError: Counter collector exited early'
plan=read(job['command'][job['command'].index('--plan')+1]);wire=plan['overlap_wire_programs'];assert sha(wire['path'])==wire['sha256']
compiled=read(wire['path'])['records'][1]['compiled'];results=[read(output/f'rank{rank}.result.json') for rank in range(6)]
updates=len(results[0]['rows'])-1;assert updates==10 and all(len(r['rows'])==updates+1 and not r['complete'] and not r.get('error') for r in results)
start=min(r['rows'][1]['start_monotonic_seconds'] for r in results);stop=max(r['rows'][-1]['stop_monotonic_seconds'] for r in results)
seconds=stop-start;FLOPS=29661715347275776;PEAK=1124.1e12
collectors=[];errors=[]
for rank in range(6):
    path=output/'pm'/f'gpu{rank}/capture.jsonl';last=None;first=None;observations=0
    with path.open() as file:
        for line in file:
            row=json.loads(line);kind=row.get('type')
            if kind=='resources':
                if first is None:first=row
                last=row
            elif kind=='sample_observation':observations+=1
            elif kind in ('unexpected_owner','error'):errors.append(dict(rank=rank,record=row))
    collectors.append(dict(rank=rank,source=ref(path),samples=observations,CPU_seconds=last['process_cpu_seconds'],
        collector_elapsed_seconds=(last['monotonic_ns']-first['monotonic_ns'])/1e9,peak_RSS_bytes=last['peak_rss_bytes'],threads=last['process_thread_count']))
assert len(errors)==2 and all(row['rank']==0 for row in errors)
assert errors[0]['record']['type']=='unexpected_owner' and errors[0]['record']['pid']==7872 and errors[0]['record']['owner_type']=='G'
steps=[]
for repetition in range(1,updates+1):
    costs={};stages=[]
    for stage,rank in enumerate(compiled['gpus']):
        profile=results[rank]['stage_service_profiles'][repetition]
        values,totals=service.packets(profile,compiled['programs'][stage],stage,compiled['lengths']);costs.update(values)
        stages.append(dict(rank=rank,seconds_by_phase=totals,decoder_packet_span_seconds=totals['forward']+totals['backward']))
    duration=max(r['rows'][repetition]['stop_monotonic_seconds'] for r in results)-min(r['rows'][repetition]['start_monotonic_seconds'] for r in results)
    steps.append(dict(repetition=repetition,complete_update_seconds=duration,stages=stages,conditional_fixed_graph=service.fixed_order(compiled['programs'],costs)))
report=dict(schema='large_sft_first_sustained_local_failure_v1',utc=datetime.now(timezone.utc).isoformat(),source=ref(archive),
    job=ref(directory/'job.json'),receipt=ref(directory/'receipt.json'),summary=ref(output/'summary.json'),counter_first_local_failure=errors,
    owner_inspection=dict(PID=7872,command='python3 -s main.py --fast --use-sage-attention --port 7006 --reserve-vram 2 --preview-method latent2rgb',
        cgroup='/system.slice/start_luxe_gpu_stack.service',CUDA_VISIBLE_DEVICES='6',
        interpretation='CollectorobservedanewgraphicsowneronphysicalGPU0. ProcessbelongselsewheretoGPU6ComfyUIservice;CUDA_VISIBLE_DEVICES=6wasverifiedread-only. ThisdoesnotproveCUDAcomputeonGPU0. Cannotclaimdevicecounterisolation;originalguardcorrectlyfailed. Unrelatedservicewasnotstopped/reconfiguredorwhitelisted.'),
    partial_training=dict(completed_measured_updates=updates,measured_interval_seconds=seconds,
        unqualified_loop_MFU_percent=100*updates*FLOPS/(seconds*PEAK),original50_update_limit_seconds=FLOPS/(.5*PEAK),
        observed_average_update_seconds=seconds/updates,additional_average_saving_needed_seconds=seconds/updates-FLOPS/(.5*PEAK),
        global_norms_by_update=[results[0]['rows'][i]['adapter_grad_norm'] for i in range(updates+1)],
        all_final_state_and_diagnostic_closure_checks_completed=False,common600_completed=False,
        peak_trainer_RSS_GiB=summary['peak_trainer_rss_bytes']/2**30,steps=steps),
    collectors=collectors,clock_snapshot=ref(A/'sustained_seed7_clock_snapshot_v1.json'),
    performance_scope='CUDApacketspansincludein-callwaits/CPUenqueuegaps;conditionalfixedgraphzerosnondecoderworkandisnotahardwareboundormeasuredgain. Partial10updatesarenot600secondsandcounterimageswerenotfinalized;noqualifiedDRAM/PCIe/energyclaim.',
    successor_chain=ref(A/'long_quality_chain_seed7_terminal_v1.json'),native_quality_GPU_jobs_started=False,
    decision='DoNOTwhitelist7872orretconcollectorvalidity. Preservefailedjobandallpartialgradient/source/counterbytes. Existingshort50.30doesnotestablishsustainedgoal. Partial48percentalsoindicatesperformancegap;cheapestnextprogressisboundedactualGPU2hostMLPfieldcaptureandlosslesscopy/codec-costscreenbeforeanotherchanged-modelpilot. CPU-onlyreadoutrepaircannotmakeamissing600window. UnrelatedserviceandGPU6remainexcluded;respectnewcurrentFIFOowner.',
    MFU_qualified=False,training_quality_qualified=False,goal_completed=False)
path=A/'async_sustained_seed7_first_failure_v1.json'
with path.open('x') as file:file.write(json.dumps(report,indent=2,allow_nan=False)+'\n')
print(json.dumps(dict(report=ref(path),first_local_failure=errors,partial_updates=updates,unqualified_MFU=report['partial_training']['unqualified_loop_MFU_percent'],additional_update_gap=report['partial_training']['additional_average_saving_needed_seconds'])))
