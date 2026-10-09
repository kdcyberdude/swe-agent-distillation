"""Default-off one-rank collective scalar metadata extraction; no GPU calls."""
import argparse
import ast
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import re
import resource
import signal
import time

HERE=Path(__file__).parent.resolve();ROOT=HERE.parents[2]
STEM='sft31-record-param-comms-resume-20261009-'
PREP=HERE/(STEM+'preparation-v1.json');AP=HERE/(STEM+'admitted-plan-v1.json');OUTPUT=HERE/(STEM+'result-v1.json')
PARSER=HERE/'e2b_pointer_profile_readout_v2_resume_20261008.py'
RESULT=HERE/'sft31-native-packed-backward-resume-20261008-host-layout-critical-profile-rank0-result-v4.json'
TRACE=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/sft31_native_CPU_layout_critical_profile_resume_20261008_v3/worker/rank0.trace.json'
QUALIFIED='7565401e3326bec075edad579767bf8f8ff92b37c3fe0298faae9d4fb09d04af'


def require(ok,message):
    if not ok:raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def read(path):return json.loads(Path(path).read_text())


def scalar(value,depth=0):
    if depth>3:return False
    if value is None or type(value) in (bool,int):return True
    if type(value) is float:return math.isfinite(value)
    if type(value) is str:return len(value)<=4096
    if type(value) is list:return len(value)<=64 and all(scalar(v,depth+1) for v in value)
    if type(value) is dict:return len(value)<=64 and all(type(k) is str and len(k)<=128 and scalar(v,depth+1) for k,v in value.items())
    return False


def collect(events):
    rows=[];counts=Counter();total=0
    for event in events:
        total+=1;require(total<=2_000_000,'Original bounded complete trace event scope')
        if event.get('name')!='record_param_comms':continue
        require(len(rows)<512 and event.get('ph')=='X' and type(event.get('args')) is dict,'Bounded complete collective records')
        args={key:value for key,value in event['args'].items() if type(key) is str and len(key)<=128 and scalar(value)}
        row={key:event.get(key) for key in ('name','cat','ph','ts','dur','pid','tid')}
        require(scalar(row),'Finite bounded trace metadata');row['args']=args
        row['omitted_non_scalar_arg_keys']=sorted(set(event['args'])-set(args))
        require(len(json.dumps(row))<=65536,'Bounded one collective scalar record')
        rows.append(row);counts.update(args.keys())
    require(rows,'No actual collective metadata; retain failure instead of inferring sizes')
    return {'records':rows,'record_count':len(rows),'trace_events_streamed':total,'scalar_arg_key_record_counts':dict(counts)}


def run(plan):
    prep=read(PREP);require(set(plan)==set(prep)|{'root_source_admission'} and prep['default_off'] is True
        and prep['dispatch_allowed'] is False and plan['default_off'] is False and plan['dispatch_allowed'] is True,'Root CPU admission')
    require(all(plan[k]==v for k,v in prep.items() if k not in ('default_off','dispatch_allowed','source_sha256','actual')),'Protected one-rank extraction')
    actual=plan['actual'];require(set(actual)=={'result','job','receipt','producer_AP'} and actual['result']['path']==str(RESULT),'Actual rank0 earned scalar reader binding')
    extra={str(PREP):sha(PREP),plan['root_source_admission']['path']:plan['root_source_admission']['sha256']}
    for link in actual.values():require(set(link)=={'path','sha256'},'Exact link');extra[link['path']]=link['sha256']
    require(plan['source_sha256']=={**prep['source_sha256'],**extra},'Exact small metadata/source closure')
    for path,digest in plan['source_sha256'].items():require(sha(path)==digest,'Source/scalar identity changed')
    receipt=read(actual['receipt']['path']);job=read(actual['job']['path']);producer=read(actual['producer_AP']['path'])
    require(receipt['exit_code']==0 and not receipt['timed_out'] and receipt['reason']=='completed' and not receipt.get('resource_violation')
        and receipt['command']==job['command'] and job['gpus']==[] and job['kind']=='cpu','Earned source-bound CPU readout')
    cmd=job['command'];require(cmd[cmd.index('--rank')+1]=='0' and cmd[cmd.index('--phase')+1]=='trace'
        and cmd[cmd.index('--output')+1]==str(RESULT) and cmd[cmd.index('--qualified-sha')+1]==QUALIFIED
        and cmd[cmd.index('--plan')+1]==actual['producer_AP']['path']
        and job['source_sha256']=={**producer['source_sha256'],actual['producer_AP']['path']:actual['producer_AP']['sha256']},'Same original profile source scope')
    result=read(RESULT);require(result['status']=='QUALIFIED_SINGLE_RANK_COMPLETE_UPDATE_TRACE_ASSESSED'
        and result['rank']==0 and result['qualification_SHA']==QUALIFIED,'Qualified original complete-update rank0')
    require(TRACE.stat().st_size<=512*2**20 and sha(TRACE)==result['trace_SHA'],'Exact already-earned retained trace identity')
    provider=ast.parse(PARSER.read_text());node=next(n for n in provider.body if isinstance(n,ast.FunctionDef) and n.name=='trace_events')
    namespace={'Path':Path,'json':json,'re':re,'require':require}
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(PARSER),'exec'),namespace)
    collected=collect(namespace['trace_events'](TRACE))
    return {'status':'ONE_SOURCE_BOUND_COMPLETE_UPDATE_COLLECTIVE_SCALARS_EXTRACTED','rank':0,'trace_SHA':result['trace_SHA'],
        'qualification_SHA':QUALIFIED,'scalar_readout_SHA':actual['result']['sha256'],**collected,
        'strict95_original_gate_pass':result['source_profile']['coverage']['old_strict_same_thread_gate_pass'],
        'verified_flow95_original_gate_pass':result['source_profile']['coverage']['verified_alternative_gate_pass'],
        'scope':'Exact trace scalar args only. Missing/omitted metadata remains explicit; element count meanings require source review before logical-byte inference. Collective duration includes readiness/synchronization and is not PCIe wire or DRAM bandwidth. No model/tensor payload, framework import, new kernel or gate relaxation.',
        'hardware_limit_proven':False}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',action='store_true');parser.add_argument('--plan',type=Path);parser.add_argument('--output',type=Path);a=parser.parse_args()
    if not a.run:print('{"default_off":true,"GPU_calls":0,"trace_reads":0}');return
    require(a.plan==AP and a.output==OUTPUT and not OUTPUT.exists() and len(os.sched_getaffinity(0))==1
        and os.environ.get('CUDA_VISIBLE_DEVICES','')=='' and all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')),'Owned CPU1/math1 emptyCUDA fresh output')
    resource.setrlimit(resource.RLIMIT_AS,(256*2**20,256*2**20));signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Collective metadata110s')));signal.alarm(110)
    started=time.monotonic();result=run(read(a.plan));result['CPU']={'affinity':sorted(os.sched_getaffinity(0)),'seconds':time.monotonic()-started,
        'VmHWM_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'AS_bytes':resource.getrlimit(resource.RLIMIT_AS)[0],'GPU_calls':0,'framework_imports':0}
    require(result['CPU']['VmHWM_bytes']<=256*2**20 and len(json.dumps(result))<=2*2**20,'Original extraction memory/disk bounds')
    with OUTPUT.open('x') as stream:json.dump(result,stream,indent=2,allow_nan=False);stream.write('\n')
    print(result['status'])


if __name__=='__main__':main()
