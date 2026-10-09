"""Default-off bounded launcher for the frozen independent NumPy CPU reader."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import time

HERE = Path(__file__).resolve().parent
PREP = HERE/'e2b-attention-bmm-alignment-resume-20261008-compensated-batch-CPU-reader-preparation-v1.json'


def require(value,message):
    if not value:raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def read(path):return json.loads(Path(path).read_text())


def write(path,value):
    with Path(path).open('x') as stream:json.dump(value,stream,indent=2,allow_nan=False)


def contract(prep,plan):
    require(prep['default_off'] is True and prep['dispatch_allowed'] is False and plan['default_off'] is False
        and plan['dispatch_allowed'] is True and plan['hold_reason'] is None
        and set(plan)-set(prep) == {'root_source_admission','actual_GPU_inputs'},'Explicit late actual-input CPU admission')
    for key,value in prep.items():
        if key not in ('default_off','dispatch_allowed','hold_reason','source_sha256'):require(plan[key] == value,'Protected CPU reader contract '+key)
    require(all(plan['source_sha256'].get(p) == h for p,h in prep['source_sha256'].items()),'Prepared CPU source omitted')
    require(set(plan['actual_GPU_inputs']) == {'receipt','launch','operation_result','compiled_metadata','outputs'},'Complete actual GPU input binding')
    links = [plan['root_source_admission'],*[plan['actual_GPU_inputs'][key] for key in ('receipt','launch','operation_result','compiled_metadata')],
             *plan['actual_GPU_inputs']['outputs'].values()]
    for link in links:require(set(link) == {'path','sha256'} and plan['source_sha256'].get(link['path']) == link['sha256'],'Actual inputs and root review source-pinned')


def run(plan_path,output):
    began = time.monotonic()
    resource.setrlimit(resource.RLIMIT_AS,(2*2**30,2*2**30))
    prep,plan = read(PREP),read(plan_path)
    contract(prep,plan)
    require(len(os.sched_getaffinity(0)) == 1 and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
        and all(os.environ.get(k) == '1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')),'OneCPU/math1/emptyCUDA')
    require(not output.exists(),'Fresh CPU output required')
    output.mkdir()
    write(output/'executed-plan.json',plan)
    links = plan['actual_GPU_inputs']
    for key in ('receipt','launch','operation_result','compiled_metadata'):
        require(sha(links[key]['path']) == links[key]['sha256'],'Actual closed GPU input changed')
    receipt,runtime = read(links['receipt']['path']),read(links['operation_result']['path'])
    require(receipt['exit_code'] == 0 and receipt['reason'] == 'completed' and not receipt['timed_out']
        and not receipt.get('resource_violation') and runtime['completed'] is True and runtime['error'] is None,'Actual GPU closure first')
    outputs = {row['name']+'-'+arm:{k:artifact[k] for k in ('path','sha256')}
               for row in runtime['cases'] for arm,artifact in row['retained_BF16_outputs'].items()}
    require(links['outputs'] == outputs and len(outputs) == 4,'All four actual native/candidate output bindings')
    for link in outputs.values():require(sha(link['path']) == link['sha256'],'Exact retained output bytes')
    reader = plan['reader']
    require(sha(reader['path']) == reader['sha256'] and sha(plan['executable']['path']) == plan['executable']['sha256'],'Frozen reader and pinned venv')
    command = [plan['executable']['path'],reader['path'],'--output',str(output/'readout-result.json')]
    try:
        completed = subprocess.run(command,capture_output=True,text=True,timeout=120)
        code,stdout,stderr = completed.returncode,completed.stdout,completed.stderr
    except subprocess.TimeoutExpired as exc:
        code,stdout,stderr = 124,str(exc.stdout),str(exc.stderr)
    hwm = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss*1024
    write(output/'CPU-reader-receipt.json',dict(command=command,exit_code=code,stdout=stdout[-8192:],stderr=stderr[-8192:],
        CPU_affinity=sorted(os.sched_getaffinity(0)),CUDA_VISIBLE_DEVICES='',math_threads=1,AS_limit_bytes=2*2**30,
        child_peak_RSS_bytes=hwm,worker_seconds=time.monotonic()-began,reader_sha256=reader['sha256'],
        plan_sha256=sha(plan_path),independent_output_and_reference_metrics=True,
        exhaustive_sequential_control_JIT_variant_coverage=False,
        compiled_scope='Both fixed head-grid candidate handles plus last sequential control handle per operation; all four retained records independently hashed.'))
    require(hwm <= 512*2**20 and time.monotonic()-began <= 145,'Bounded complete CPU worker')
    if code:raise SystemExit(code)
    result = read(output/'readout-result.json')
    require(result['independent_full_array_recompute'] is True and result['CPU_reference_GEMMs'] == 0,'Independent original head metrics, zero reference GEMMs')
    print(json.dumps(dict(status=result['status'],all16_actual_head_case_gates_pass=result['all16_actual_head_case_gates_pass'],
        child_peak_RSS_bytes=hwm,worker_seconds=time.monotonic()-began)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',action='store_true')
    parser.add_argument('--plan',type=Path)
    parser.add_argument('--output',type=Path)
    args = parser.parse_args()
    if not args.run:print('{"dispatch_allowed":false,"framework_GPU_HTTP_calls":0}')
    else:
        require(args.plan and args.output,'Exact CPU plan and output required')
        run(args.plan,args.output)
