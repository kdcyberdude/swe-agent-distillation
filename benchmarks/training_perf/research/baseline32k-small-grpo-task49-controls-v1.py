"""Held TRAIN49 original reset/reference/empty controls; no actor or GPU work."""
import argparse
import ast
import hashlib
import importlib.util
import inspect
from pathlib import Path

HERE=Path(__file__).resolve().parent
SOURCE=HERE/'baseline32k-small-grpo-task47-controls-v1.py'
SOURCE_SHA='b9eb94a2ed91da8b780f87c843c72f26a8ce7bb9af9500c6ab2c204ad35b1edd'
if hashlib.sha256(SOURCE.read_bytes()).hexdigest()!=SOURCE_SHA:raise ValueError('Frozen literal original controls')
spec=importlib.util.spec_from_file_location('_literal_original_controls48',SOURCE)
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
PREP=HERE/'baseline32k-small-grpo-task49-continuation-readiness-PREP-v1.json'
BOUNDS=dict(old.BOUNDS,pytest_command_seconds=120)
original='\n'.join(inspect.getsource(getattr(old,name)) for name in ('gate','work','controls'))
budget_before="        result=original_command(command,cwd=cwd,timeout=min(timeout or 45,45,max(1,deadline-time.monotonic())))"
budget_after="""        pytest=command[:2]==['docker','exec'] and 'python' in command and command[command.index('python')+1:command.index('python')+3]==['-m','pytest']
        limit=120 if pytest else 45
        try:
            result=original_command(command,cwd=cwd,timeout=min(timeout or limit,limit,max(1,deadline-time.monotonic())))
        except subprocess.TimeoutExpired as error:
            for name,value in (('stdout',error.stdout),('stderr',error.stderr)):
                text=value.decode('utf-8',errors='replace') if isinstance(value,bytes) else value or ''
                (output/('timed-out-command.'+name+'.txt')).write_text(text[:2**20])
            write(output/'timed-out-command.json',dict(command=command,timeout_seconds=error.timeout,
                native_return_code=None,original_verification_result_earned=False,pytest=pytest))
            raise"""
EDITS=[('task47','task49'),('TASK47','TASK49'),('requests_7328','fastapi_11355'),('==47','==49'),('task_number=47','task_number=49'),
    ('benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-large-SFT600-original-query600-v1/receipt.json',
     'benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-small-grpo-TRAIN47-fullcycle-v12/receipt.json'),
    ('repos/psf/requests/git/commits/','repos/fastapi/fastapi/git/commits/'),
    (budget_before,budget_after)]
revised=original;counts=[]
for before,after in EDITS:
    count=revised.count(before)
    if not count or after in revised:raise ValueError('Exact one-task controls route changed: '+before)
    counts.append(count);revised=revised.replace(before,after)
inverse=revised
for (before,after),count in reversed(list(zip(EDITS,counts))):
    if inverse.count(after)!=count:raise ValueError('Original controls inverse count')
    inverse=inverse.replace(after,before)
if inverse!=original:raise ValueError('Original reset/grader/cleanup inverse failed')
scope=dict(vars(old),__file__=__file__,PREP=PREP,BOUNDS=BOUNDS)
exec(compile(ast.parse(revised),str(SOURCE)+':TRAIN49 metadata and bounded pytest','exec'),scope)
gate,work,controls=(scope[name] for name in ('gate','work','controls'))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--controls',action='store_true');mode.add_argument('--worker',action='store_true')
    parser.add_argument('--output',type=Path);parser.add_argument('--after-receipt');parser.add_argument('--after-receipt-sha256')
    args=parser.parse_args()
    if not args.controls and not args.worker:print('{"default_off":true,"original_controls_source_inverse":true,"GPU_Docker_framework_network_calls":0}')
    else:
        old.require(args.output is not None and args.after_receipt and args.after_receipt_sha256,'Root-coordinated owned output and actual Task47 closure')
        (controls if args.controls else work)(args)
