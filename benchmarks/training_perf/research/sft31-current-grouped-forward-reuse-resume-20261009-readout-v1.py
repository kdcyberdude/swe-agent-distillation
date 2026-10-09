"""Default-off CPU receipt/byte/lifetime readout; no tensor or framework imports."""
import argparse
from datetime import datetime,timezone
import importlib.util
import json
import os
from pathlib import Path
import resource
import signal
import time

HERE=Path(__file__).resolve().parent
PREFIX='sft31-current-grouped-forward-reuse-resume-20261009-'
worker=HERE/(PREFIX+'worker-v1.py')
spec=importlib.util.spec_from_file_location('held_onegroup_source',worker);basis=importlib.util.module_from_spec(spec);spec.loader.exec_module(basis)
require,read,sha,write=basis.require,basis.read,basis.sha,basis.write
PREP,AP=(HERE/(PREFIX+x+'-v1.json') for x in ('CPU-preparation','CPU-admitted-plan'))
GPU_AP=HERE/(PREFIX+'admitted-plan-v1.json')
GPU_MF=HERE/(PREFIX+'manifest-admitted-v1.json')
JOB=basis.ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/basis.LABEL


def main():
    cli=argparse.ArgumentParser();cli.add_argument('--run',action='store_true');cli.add_argument('--plan',type=Path);cli.add_argument('--output',type=Path);a=cli.parse_args()
    if not a.run:print('{"default_off":true,"framework_imports":0,"GPU_calls":0,"tensor_reads":0}');return
    require(a.plan==AP and a.output and not a.output.exists(),'Exact CPU route/append-only result')
    began=time.monotonic();resource.setrlimit(resource.RLIMIT_AS,(512*2**20,512*2**20));signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('CPU60s')));signal.alarm(60)
    require(sorted(os.sched_getaffinity(0))==[44] and all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')),'CPU44/math1')
    prep,plan=read(PREP),read(AP);require(prep['default_off'] is True and prep['dispatch_allowed'] is False and plan['default_off'] is False and plan['dispatch_allowed'] is True and set(plan)==set(prep)|{'root_source_admission','operation_pin'},'Explicit root CPU admission')
    require(all(plan[k]==v for k,v in prep.items() if k not in ('default_off','dispatch_allowed','source_sha256')),'Protected CPU scopes/cost/output')
    require(a.output==Path(plan['expected_result']),'Exact protected CPU result path')
    root=plan['root_source_admission'];operation_pin=plan['operation_pin'];require(operation_pin==dict(path=str(GPU_AP),sha256=sha(GPU_AP)) and sha(root['path'])==root['sha256'],'Actual GPU AP/root pins')
    require(plan['source_sha256']=={**prep['source_sha256'],str(PREP):sha(PREP),str(GPU_AP):operation_pin['sha256'],root['path']:root['sha256']},'Exact CPU source closure')
    for p,digest in plan['source_sha256'].items():require(sha(p)==digest,'CPU source pin '+p)
    gpu,mf,job,launch,receipt=(read(p) for p in (GPU_AP,GPU_MF,JOB/'job.json',JOB/'launch.json',JOB/'receipt.json'))
    require(job==mf and job['source_sha256']=={**gpu['source_sha256'],str(GPU_AP):sha(GPU_AP)}==launch['source_sha256'] and launch['job_sha256']==sha(GPU_MF),'Actual closed GPU AP/manifest/source join')
    require(receipt['exit_code']==0 and receipt['timed_out'] is False and receipt.get('resource_violation') is None and receipt['reason']=='completed'
        and job['gpus']==launch['gpus']==receipt['gpus']==[1] and job['max_ram_gib']==4 and job['max_gpu_memory_mib']=={'1':2048} and job['timeout_seconds']==90,'C0 bounded GPU1 closure')
    command=[str(JOB/'worker') if x=='{output}' else x for x in job['command']];require(launch['command']==receipt['command']==command,'Actual onegroup worker command')
    startup=read(JOB/'worker/pre-framework-startup.json');op=read(JOB/'worker/operation.json');cleanup=read(JOB/'worker/cleanup.json')
    require(startup['plan_sha256']==op['plan_sha256']==sha(GPU_AP) and startup['source_sha256']==gpu['source_sha256'] and len(startup['lease_FDs'])==2,'Actual source/plan and inherited LAB/GPU1 witness')
    expected=read(gpu['reference']['path'])['results']['control']['hashes'];expected={k:v for k,v in expected.items() if k.startswith(('4:mlp.gate_proj:','4:mlp.up_proj:'))}
    require([p['arm'] for p in op['proofs']]==['control','candidate'] and all(p['witnesses']==expected for p in op['proofs']),'Original represented forward/prepared witnesses in both arms')
    lifetime=op['CPU_layout_lifetime'];require(lifetime['maximum_CPU_layout_bytes']==130056192 and lifetime['maximum_entries']==1 and all(lifetime[k] is True for k in ('immutable_versions_unchanged','methods_restored','owned_cache_empty_after_close')),'Same immutable CPU group lifetime')
    require(cleanup==dict(flags_restored=True,original_methods_restored=True,GPU_CPU_cache_empty=True,arithmetic_failure_waiver=False)
        and op['original_native_source_unchanged'] is op['cache_arithmetic_unchanged'] is True
        and all(op[k] is False for k in ('complete_VJP_qualified','quality_qualified','performance_promotion','MFU_or_bandwidth_measured','structural_dense_owner_replaced')),'Honest forward-only scope and strict cleanup')
    cost=op['resources'];require(cost['actual_UUID'].removeprefix('GPU-')==gpu['target']['UUID'].removeprefix('GPU-') and cost['math_threads']==1 and 0<cost['whole_worker_seconds']<=60 and 0<cost['active_seconds']<=20 and cost['peak_allocated_bytes']<=1.75*2**30 and cost['peak_reserved_bytes']<=1.75*2**30,'Actual bounded operation resource receipt')
    performance=basis.assess(op['ABBA']) if len(op['ABBA'])==4 else None
    require(performance==op['performance'] and op['status']==('GROUPED_FORWARD_OPERATION_PENDING_CPU_READOUT' if performance else 'SLOW_CANDIDATE_STOPPED'),'Recomputed fixed ABBA decision')
    if performance is None:
        require([r['arm'] for r in op['ABBA']]==['control','candidate'] and op['ABBA'][1]['seconds']>=1.2*op['ABBA'][0]['seconds'],'Declared early slower stop')
        basis.assess(op['ABBA']+[op['ABBA'][1],op['ABBA'][0]])  # Predicate checks only; no incomplete-pair rate published.
    basis.assess(op['proofs']+[op['proofs'][1],op['proofs'][0]])  # Validate both proof ledgers independently of timing.
    result=dict(schema='current_grouped_forward_sibling_CPU_readout_v1',finished_utc=datetime.now(timezone.utc).isoformat(),operation=str(JOB),status='PROVISIONAL_GROUPED_FORWARD_REUSE_GAIN' if performance and performance['candidate_control_ratio']<1 else 'NO_GROUPED_FORWARD_REUSE_GAIN',forward_sibling_byte_lifetime_regression_passed=True,performance=performance,actual_operation=op,actual_GPU_receipt=receipt,qualification=dict(full_training_performance=False,numerical_fresh=False,pilot_training_quality=False,broader_quality=False,complete_VJP=False,MFU_or_DRAM_PCIe_utilization=False,physics_limit=False),next_gate='Promising same-tile sibling candidate requires actual training input identity/generation coverage, original matched gradient/state/performance qualification before best; no activation reuse across updates. Frozen-owner/VJP route remains separate.',evidence_SHA256={str(p):sha(p) for p in (GPU_AP,GPU_MF,JOB/'job.json',JOB/'launch.json',JOB/'receipt.json',JOB/'worker/pre-framework-startup.json',JOB/'worker/operation.json',JOB/'worker/cleanup.json')},resources=dict(CPU_affinity=[44],math_threads=1,AS_bytes=512*2**20,seconds=time.monotonic()-began,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,framework_GPU_tensor_payload_calls=0))
    write(a.output,result);signal.alarm(0)


if __name__=='__main__':main()
