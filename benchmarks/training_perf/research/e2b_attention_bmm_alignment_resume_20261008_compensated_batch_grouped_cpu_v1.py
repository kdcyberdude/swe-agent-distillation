"""Default-off single-CPU bounded launcher for the actual grouped operation audit."""
import argparse
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time

import e2b_attention_bmm_alignment_resume_20261008_compensated_batch_grouped_readout_v1 as reader

original,HERE,ROOT = reader.original,reader.HERE,reader.ROOT
PREFIX = 'e2b-attention-bmm-alignment-resume-20261008-compensated-batch-grouped-CPU-'
PREP = HERE/(PREFIX+'preparation-v1.json')


def plan_contract(prep,plan):
    original.require(prep['default_off'] is True and prep['dispatch_allowed'] is False and prep['actual_GPU_inputs'] is None
        and plan['default_off'] is False and plan['dispatch_allowed'] is True and plan['hold_reason'] is None
        and set(plan)-set(prep) == {'root_source_admission'},'Explicit root CPU/source/resource admission')
    for key,value in prep.items():
        if key not in ('default_off','dispatch_allowed','hold_reason','source_sha256','actual_GPU_inputs'):
            original.require(plan[key] == value,'Protected CPU audit contract: '+key)
    original.require(all(plan['source_sha256'].get(p) == h for p,h in prep['source_sha256'].items()),'No prepared source omitted')
    inputs = plan['actual_GPU_inputs']
    original.require(isinstance(inputs,dict) and set(inputs) == {'receipt','launch','operation_result','compiled_metadata'},'Actual closed GPU inputs required')
    for key,suffix in (('receipt','receipt.json'),('launch','launch.json'),('operation_result','worker/operation-result.json'),
                       ('compiled_metadata','worker/compiled-kernel-metadata.json')):
        link = inputs[key]
        original.require(set(link) == {'path','sha256'} and link['path'] == str(reader.JOB/suffix)
            and plan['source_sha256'].get(link['path']) == link['sha256'],'Exact actual CPU input pin')
    link = plan['root_source_admission']
    original.require(set(link) == {'path','sha256'} and plan['source_sha256'].get(link['path']) == link['sha256'],'Pinned root CPU review')


def run(plan_path,output):
    began = time.monotonic()
    resource.setrlimit(resource.RLIMIT_AS,(2**30,2**30))
    signal.signal(signal.SIGALRM,lambda *_: (_ for _ in ()).throw(TimeoutError('Grouped strict CPU audit120s')))
    signal.setitimer(signal.ITIMER_REAL,120)
    plan = original.read(plan_path)
    plan_contract(original.read(PREP),plan)
    original.require(len(os.sched_getaffinity(0)) == 1 and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
        and all(os.environ.get(k) == '1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')),'One queue-assigned CPU/math1/emptyCUDA')
    executable = plan['executable']
    original.require(Path(sys.executable).resolve() == Path(executable['path']).resolve()
        and original.sha(executable['path']) == executable['sha256'],'Pinned executable venv')
    for path,digest in plan['source_sha256'].items():original.require(original.sha(path) == digest,'Frozen CPU audit source/input')
    receipt = original.read(plan['actual_GPU_inputs']['receipt']['path'])
    runtime = original.read(plan['actual_GPU_inputs']['operation_result']['path'])
    original.require(receipt['exit_code'] == 0 and receipt['reason'] == 'completed' and receipt['timed_out'] is False
        and runtime['completed'] is True and runtime['error'] is None,'Actual successful GPU closure before audit')
    original.require(not output.exists(),'Fresh CPU output required')
    output.mkdir()
    original.write(output/'executed-plan.json',plan)
    inventory = reader.worker.prior.prior.capture.guard_owned_modules(plan)
    error = None
    try:
        reader.assess(output/'readout-result.json')
    except BaseException as exc:
        error = dict(type=type(exc).__name__,message=str(exc))
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
        hwm = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
        original.write(output/'CPU-worker-receipt.json',dict(schema='e2b_attention_grouped_CPU_worker_receipt_v1',
            error=error,completed=error is None,CPU_affinity=sorted(os.sched_getaffinity(0)),CUDA_VISIBLE_DEVICES='',
            math_threads=1,AS_limit_bytes=resource.getrlimit(resource.RLIMIT_AS)[0],peak_RSS_bytes=hwm,
            wall_seconds=time.monotonic()-began,worker_sha256=original.sha(__file__),plan_sha256=original.sha(plan_path),
            own_source_inventory_before=inventory,own_source_inventory_after=reader.worker.prior.prior.capture.guard_owned_modules(plan),
            GPU_calls=0,framework_imports=any(n in sys.modules for n in ('torch','numpy','triton')),new_F64_contractions=0,F64_array_reads=0))
        original.require(hwm <= 300*2**20 and time.monotonic()-began <= 120,'CPU audit resource cap')
        original.require(all(n not in sys.modules for n in ('torch','numpy','triton')),'Stdlib CPU audit only')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',action='store_true')
    parser.add_argument('--plan',type=Path)
    parser.add_argument('--output',type=Path)
    args = parser.parse_args()
    if not args.run:print('{"dispatch_allowed":false,"framework_GPU_HTTP_calls":0}')
    else:
        original.require(args.plan and args.output,'Exact admitted CPU plan/fresh output required')
        run(args.plan,args.output)
