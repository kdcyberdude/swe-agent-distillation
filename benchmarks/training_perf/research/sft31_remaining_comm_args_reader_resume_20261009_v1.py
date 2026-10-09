"""Held ranks1–5 reuse exact earned scalar extractor plus trace clock metadata."""
import argparse
import ast
import hashlib
import inspect
import json
import os
from pathlib import Path
import re
import resource
import signal
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
STEM = 'sft31-remaining-comm-args-resume-20261009-'
ORIGINAL = HERE / 'sft31_record_param_comms_reader_resume_20261009_v1.py'
ORIGINAL_SHA = '01e2ca85146d4a200d52841e1ef22f04f72154f1632bf0e3a850b8a2c56063af'


def require(ok, message):
    if not ok: raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def route(rank):
    require(rank in range(1,6), 'Only remaining ranks1–5; reuse existing rank0 receipt')
    prefix = STEM + f'rank{rank}-'
    return HERE/(prefix+'preparation-v1.json'), HERE/(prefix+'admitted-plan-v1.json'), HERE/(prefix+'result-v1.json')


def source_namespace(rank):
    import sft31_record_param_comms_reader_resume_20261009_v1 as old
    require(sha(ORIGINAL)==ORIGINAL_SHA, 'Exact original C0 rank0 extractor')
    source=inspect.getsource(old.run)
    pairs=[("cmd[cmd.index('--rank')+1]=='0'", "cmd[cmd.index('--rank')+1]==str(RANK)"),
        ("result['rank']==0", "result['rank']==RANK"), ("'rank':0", "'rank':RANK")]
    changed=source
    for before,after in pairs:
        require(changed.count(before)==1,'Exact rank-only reader seam');changed=changed.replace(before,after,1)
    restored=changed
    for before,after in reversed(pairs):restored=restored.replace(after,before,1)
    require(restored==source,'Original actual/source/trace/scalar/resource gates inverse')
    prep,ap,out=route(rank);plan=json.loads(prep.read_text())
    ns={**vars(old),'RANK':rank,'PREP':prep,'AP':ap,'OUTPUT':out,
        'RESULT':Path(plan['actual']['result']['path']),
        'TRACE':ROOT/f'benchmarks/results/training_perf/gpu_queue/jobs/sft31_native_CPU_layout_critical_profile_resume_20261008_v3/worker/rank{rank}.trace.json'}
    exec(compile(changed,__file__+':original_rank_only_inverse','exec'),ns)
    return ns


def clock_metadata(trace):
    """Only scalar top-level metadata outside traceEvents, never inferred offsets."""
    with trace.open('r') as stream:
        header=''
        while True:
            block=stream.read(1<<20);require(block,'Missing traceEvents header')
            header+=block;match=re.search(r'"traceEvents"\s*:\s*\[',header)
            if match:header=header[:match.start()];break
            require(len(header)<=8<<20,'Original bounded clock metadata header')
    with trace.open('rb') as stream:
        stream.seek(max(0,trace.stat().st_size-(1<<20)));tail=stream.read(1<<20).decode('utf-8')
    # Only the final array/object terminator's following top-level fields qualify.
    trailer=re.search(r'\]\s*,\s*("(?:traceName|displayTimeUnit|baseTimeNanoseconds|schemaVersion)".*)\}\s*$',tail,re.S)
    text=header+'\n'+(trailer.group(1) if trailer else '')
    rows={}
    for key in ('baseTimeNanoseconds','displayTimeUnit','schemaVersion','traceName'):
        values=re.findall(r'"'+key+r'"\s*:\s*("(?:[^"\\]|\\.)*"|-?\d+)',text)
        require(len(values)<=1,'Ambiguous top-level clock metadata')
        if values:rows[key]=json.loads(values[0])
    return {'actual_top_level_scalar_fields':rows,'absent_fields':[key for key in
        ('baseTimeNanoseconds','displayTimeUnit','schemaVersion','traceName') if key not in rows],
        'timestamp_units':'Chrome X events use microseconds; ts retained without clock normalization.',
        'clock_alignment_assessed':False,'meaning':'Host entry/end only. No GPU-ready time, NCCL launch completion or shared-clock offset inferred. Missing baseTime remains explicit.'}


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',action='store_true');p.add_argument('--rank',type=int,choices=range(1,6))
    p.add_argument('--plan',type=Path);p.add_argument('--output',type=Path);a=p.parse_args()
    if not a.run:
        print('{"default_off":true,"GPU_calls":0,"trace_reads":0}');return
    prep,ap,out=route(a.rank)
    require(a.plan==ap and a.output==out and not out.exists() and len(os.sched_getaffinity(0))==1
        and os.environ.get('CUDA_VISIBLE_DEVICES','')=='' and all(os.environ.get(k)=='1' for k in
        ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')),'Owned CPU1/math1 emptyCUDA fresh output')
    resource.setrlimit(resource.RLIMIT_AS,(256*2**20,256*2**20))
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Remaining collective110s')));signal.alarm(110)
    started=time.monotonic();ns=source_namespace(a.rank);result=ns['run'](json.loads(ap.read_text()))
    result['trace_clock_metadata']=clock_metadata(ns['TRACE'])
    result['host_entry_semantics']='Each exact record_param_comms ts/dur is a CPU event interval. External id/Seq/PG/rank/count/dtype remain untouched; these intervals are not GPU readiness or transport duration.'
    result['CPU']={'affinity':sorted(os.sched_getaffinity(0)),'seconds':time.monotonic()-started,
        'VmHWM_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'AS_bytes':resource.getrlimit(resource.RLIMIT_AS)[0],
        'GPU_calls':0,'framework_imports':0}
    require(result['CPU']['VmHWM_bytes']<=256*2**20 and len(json.dumps(result))<=2*2**20,'Original memory/disk budget')
    with out.open('x') as stream:json.dump(result,stream,indent=2,allow_nan=False);stream.write('\n')
    print(result['status'])


if __name__=='__main__':main()
